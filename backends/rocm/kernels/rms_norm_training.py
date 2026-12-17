"""HIP row normalization: register-cached statistics and a two-stage VJP.

RMSNorm and LayerNorm share row geometry, vector I/O and affine reduction.
The training tape saves FP32 row statistics, not a normalized activation.
"""

from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad


_DTYPES = ('float16', 'bfloat16', 'float32')
_HEADER = r'''#include <hip/hip_runtime.h>
#include "core/executor.h"

namespace jittor {
template <typename T, int N> struct alignas(N * sizeof(T) < 16 ? N * sizeof(T) : 16) HipNormPack {
    T value[N];
};

template <int N, typename T>
__device__ static HipNormPack<T, N> hip_norm_load(const T* p) {
    return *reinterpret_cast<const HipNormPack<T, N>*>(p);
}

template <int N, typename T>
__device__ __forceinline__ static HipNormPack<T, N> hip_norm_affine_load(const T* p) {
    // A sliced affine vector need not share the activation's alignment.
    // Fall back only for that load, retaining packed x/dy/y/dx I/O.
    if (N == 1 || (reinterpret_cast<uintptr_t>(p) & (alignof(HipNormPack<T, N>) - 1)) == 0)
        return hip_norm_load<N>(p);
    HipNormPack<T, N> v;
    #pragma unroll
    for (int i = 0; i < N; ++i) v.value[i] = p[i];
    return v;
}

template <int N, typename T>
__device__ static void hip_norm_store(T* p, HipNormPack<T, N> v) {
    *reinterpret_cast<HipNormPack<T, N>*>(p) = v;
    return;
}

template <int Group, bool Max = false>
__device__ static float hip_row_reduce(float v, float* scratch) {
    const int wave = warpSize;
    const int lane = threadIdx.x % wave;
    for (int d = wave / 2; d; d >>= 1) {
        float other = __shfl_xor(v, d, wave);
        v = Max ? fmaxf(v, other) : v + other;
    }
    if (Group == wave) return v;
    if (!lane) scratch[threadIdx.x / wave] = v;
    __syncthreads();
    const int first = (threadIdx.x / Group) * (Group / wave);
    v = scratch[first];
    #pragma unroll
    for (int w = 1; w < Group / wave; ++w)
        v = Max ? fmaxf(v, scratch[first + w]) : v + scratch[first + w];
    __syncthreads();
    return v;
}

// The centered VJP needs two row sums. Exchange both in one LDS round
// trip when more than one hardware wave participates in a row.
template <int Group>
__device__ __forceinline__ static float2 hip_row_reduce_pair(float2 v, float2* scratch) {
    const int wave = warpSize;
    for (int d = wave / 2; d; d >>= 1) {
        v.x += __shfl_xor(v.x, d, wave);
        v.y += __shfl_xor(v.y, d, wave);
    }
    if (Group == wave) return v;
    if (threadIdx.x % wave == 0) scratch[threadIdx.x / wave] = v;
    __syncthreads();
    const int first = (threadIdx.x / Group) * (Group / wave);
    v = scratch[first];
    #pragma unroll
    for (int w = 1; w < Group / wave; ++w) {
        const float2 other = scratch[first + w];
        v.x += other.x;
        v.y += other.y;
    }
    __syncthreads();
    return v;
}
'''


def _valid_epsilon(eps):
    return type(eps) in (int, float) and 2.0**-126 <= eps < 3.402823466e38


def _row_contract(x, eps):
    from jittor._runtime.amp_context import torch_autocast_active
    return (isinstance(x, jt.Var) and dtype_name(x.dtype) in _DTYPES
            and x.ndim > 0 and 0 < x.shape[-1] <= 8192
            and 0 < x.numel() // x.shape[-1] <= 2147483647
            and (not jt.flags.amp_reg or torch_autocast_active()) and _valid_epsilon(eps))


def _affine_contract(x, value, dtypes):
    return (isinstance(value, jt.Var) and dtype_name(value.dtype) in dtypes
            and tuple(value.shape) == (x.shape[-1],))


def _residual_contract(x, residual):
    return (isinstance(residual, jt.Var) and residual.dtype == x.dtype
            and tuple(residual.shape) == tuple(x.shape))


def _dense(value):
    if value is None or value._storage_is_contiguous():
        return value
    return value.contiguous()


def _geometry(width, rows, pack):
    # Four independent rows per workgroup when the register tile is small.
    if width <= (4 * 64 * pack if pack > 1 else 1024):
        return 64, 4 if rows >= 128 else 1
    return 256, 1


def _large_fp32_layer_rows(x, width, rows, pack):
    # On gfx928, distributing medium FP32 rows over more waves reduces
    # the live per-lane tile. Only use that schedule for large batches of
    # vectorizable rows, where the additional block reductions pay off.
    if (pack != 4 or dtype_name(x.dtype) != 'float32'
            or rows < 8192 or not 512 < width <= 1024):
        return False
    backend, device = jt.core.dispatch_context([x])
    if backend != 'rocm' or device < 0:
        return False
    from .triton_causal import _device_arch
    return _device_arch(device) == 'gfx928'


def _pack_size(x, width):
    pack = 4 if dtype_name(x.dtype) == 'float32' else 8
    return pack if width % pack == 0 else 1


def _ptrs(names, prefix, const=False):
    qualifier = 'const ' if const else ''
    return ', '.join(f'{qualifier}{prefix}{i}_type* {name}' for i, name in enumerate(names))


def _args(count, prefix):
    return ', '.join(f'{prefix}{i}_p' for i in range(count))


def _launch(kernel, grid, group, groups, pack, args, aligned):
    def call(n):
        return f'{kernel}<{n}><<<{grid}, {group * groups}>>>({args});'
    if pack == 1:
        return call(1)
    addresses = ' | '.join(f'(size_t){p}' for p in aligned)
    return f'if ((({addresses}) & 15u) == 0) {call(pack)} else {call(1)}'


@lru_cache(maxsize=384)
def _forward_source(width, group, groups, pack, centered, residual, weight, bias,
                    stats, round_norm, modulated, one_plus, mixed, multihead):
    ins = ['x'] + (['residual'] if residual else [])
    ins += (['weight'] if weight else []) + (['bias'] if bias else [])
    outs = ['y'] + (['total'] if residual else [])
    outs += (['mean', 'rstd'] if stats and centered else ['rstd'] if stats else [])
    signature = _ptrs(ins, 'in', True) + ', ' + _ptrs(outs, 'out')
    args = _args(len(ins), 'in') + ', ' + _args(len(outs), 'out')
    residual_load = '''auto rv = hip_norm_load<N>(residual + base + col);
                #pragma unroll
                for (int k = 0; k < N; ++k)
                    v.value[k] = in0_type(float(v.value[k]) + float(rv.value[k]));
                hip_norm_store(total + base + col, v);''' if residual else ''
    # Center around the first element to retain small variation on offset rows.
    anchor = 'float(x[base])' if not residual else 'float(in0_type(float(x[base]) + float(residual[base])))'
    center = f'''float anchor = {group} == warpSize
            ? __shfl(active && tid == 0 ? float(cache[0].value[0]) : 0.0f, 0, warpSize)
            : (active ? {anchor} : 0.0f);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < items; ++i) {{
            int col = (tid + i * {group}) * N;
            if (active && col < {width}) {{
                #pragma unroll
                for (int k = 0; k < N; ++k) sum += float(cache[i].value[k]) - anchor;
            }}
        }}
        float mu = hip_row_reduce<{group}>(sum, scratch) / {width}.0f;
    ''' if centered else 'float anchor = 0.0f, mu = 0.0f;'
    # Like the unfused inference LayerNorm, recover finite extreme rows by
    # rescaling in FP32. All rows in a block must participate in the LDS
    # reductions on devices where a row spans multiple hardware waves.
    eps_scale = 'eps = eps / magnitude;' if multihead else 'eps = (eps / magnitude) / magnitude;'
    rec_mean = f'''float sum2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < items; ++i) {{
                int col = (tid + i * {group}) * N;
                if (do_scale && col < width) {{
                    #pragma unroll
                    for (int k = 0; k < N; ++k) sum2 += float(cache[i].value[k]) / divisor;
                }}
            }}
            float m = hip_row_reduce<{group}>(sum2, scratch) / width;''' if centered else 'float m = 0.0f;'
    recovery = f'''
        float divisor = 1.0f;
        bool do_scale = false;
        bool recover = active && (!isfinite(mu) || !isfinite(sq));
        if ({group} == warpSize ? recover : __syncthreads_or(recover)) {{
            float magnitude = 0.0f;
            #pragma unroll
            for (int i = 0; i < items; ++i) {{
                int col = (tid + i * {group}) * N;
                if (active && col < width) {{
                    #pragma unroll
                    for (int k = 0; k < N; ++k)
                        magnitude = fmaxf(magnitude, fabsf(float(cache[i].value[k])));
                }}
            }}
            magnitude = hip_row_reduce<{group}, true>(magnitude, scratch);
            do_scale = recover && isfinite(magnitude) && magnitude > 0.0f;
            if (do_scale) {{
                divisor = magnitude;
                anchor = 0.0f;
                {eps_scale}
            }}
            {rec_mean}
            float sq2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < items; ++i) {{
                int col = (tid + i * {group}) * N;
                if (do_scale && col < width) {{
                    #pragma unroll
                    for (int k = 0; k < N; ++k) {{
                        float d = float(cache[i].value[k]) / divisor - m;
                        sq2 += d * d;
                    }}
                }}
            }}
            sq2 = hip_row_reduce<{group}>(sq2, scratch);
            if (do_scale) {{ mu = m; sq = sq2; }}
        }}
    '''
    value = 'float(cache[i].value[k])'
    scaled_value = f'(do_scale ? {value} / divisor : {value})'
    inv = ('float norm = sqrtf(sq);\n        float r = scale / (norm < eps ? eps : norm);' if multihead
           else f'float r = rsqrtf(sq / {width}.0f + eps);')
    norm = (f'{scaled_value} * float(wv.value[k]) * r' if multihead else 'd * r')
    affine_load = '' if modulated else (
        ('auto wv = hip_norm_affine_load<N>(weight + col);' if weight else '') +
        ('auto bv = hip_norm_affine_load<N>(bias + col);' if bias else ''))
    if modulated:
        arithmetic = 'float' if mixed else 'in0_type'
        factor = ('1.0f + scale_value' if one_plus else 'scale_value')
        epilogue = f'''float scale_value = float(weight[col + k]);
                float gain = float({arithmetic}({factor}));
                float h = float({arithmetic}(d * r));
                float product = float({arithmetic}(h * gain));
                result.value[k] = out0_type(product + float(bias[col + k]));'''
    else:
        if round_norm and weight:
            norm = f'float(in0_type({norm}))'
        if weight and not multihead:
            scale_expr = '(1.0f + float(wv.value[k]))' if one_plus else 'float(wv.value[k])'
            norm = f'({norm}) * {scale_expr}'
        if bias:
            norm = f'({norm}) + float(bv.value[k])'
        epilogue = f'result.value[k] = out0_type({norm});'
    offsets = ('weight += (row % heads) * width;' if multihead else
               'weight += (row / repeat) * sw; bias += (row / repeat) * sb;' if modulated else '')
    save = ''
    if stats:
        save = ('if (!tid) { rstd[row] = do_scale ? -(r / divisor) : r; '
                + ('mean[row] = do_scale ? (mu * r) : mu; ' if centered else '') + '}')
    src = f'''
    template <int N>
    __global__ static void __launch_bounds__({group * groups}) hip_{'modulated_layer' if modulated else 'layer' if centered else 'rms'}_norm_forward(
            {signature}, long long rows, float eps, float scale, int heads,
            long long repeat, long long sw, long long sb) {{
        constexpr int width = {width};
        constexpr int items = (width / N + {group} - 1) / {group};
        const int tid = threadIdx.x % {group};
        const long long row = (long long)blockIdx.x * {groups} + threadIdx.x / {group};
        const bool active = row < rows;
        const long long base = row * width;
        __shared__ float scratch[{group * groups // 32}];
        HipNormPack<in0_type, N> cache[items];
        #pragma unroll
        for (int i = 0; i < items; ++i) {{
            int col = (tid + i * {group}) * N;
            if (active && col < width) {{
                auto v = hip_norm_load<N>(x + base + col);
                {residual_load}
                cache[i] = v;
            }}
        }}
        {center}
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < items; ++i) {{
            int col = (tid + i * {group}) * N;
            if (active && col < width) {{
                #pragma unroll
                for (int k = 0; k < N; ++k) {{
                    float d = (float(cache[i].value[k]) - anchor) - mu;
                    sq += d * d;
                }}
            }}
        }}
        sq = hip_row_reduce<{group}>(sq, scratch);
        {recovery}
        {inv}
        if (!active) return;
        {save}
        {offsets}
        #pragma unroll
        for (int i = 0; i < items; ++i) {{
            int col = (tid + i * {group}) * N;
            if (col < width) {{
                HipNormPack<out0_type, N> result;
                {affine_load}
                #pragma unroll
                for (int k = 0; k < N; ++k) {{
                    float d = ({scaled_value} - anchor) - mu;
                    {epilogue}
                }}
                hip_norm_store(y + base + col, result);
            }}
        }}
        return;
    }}
    '''
    header, src = _HEADER + src + '\n}\n', f'long long rows = in0->num / {width};\n'
    name = 'hip_' + ('modulated_layer' if modulated else 'layer' if centered else 'rms') + '_norm_forward'
    if modulated:
        # Modulation operands can be pitched views of larger dense tensors.
        src += '''const auto* w = in1_p + (long long)data["scale_offset"];
        const auto* b = in2_p + (long long)data["shift_offset"];
        '''
        args = 'in0_p, w, b, out0_p'
    launch_args = (args + ', rows, float(data["eps"]), float(data["scale"]), int(data["heads"]), '
                   '(long long)data["repeat"], (long long)data["sw"], (long long)data["sb"]')
    aligned = ['in0_p', 'out0_p'] + (['in1_p', 'out1_p'] if residual else [])
    src += _launch(name, f'(rows + {groups} - 1) / {groups}', group, groups, pack, launch_args, aligned)
    return header, src + '\nCHECK(hipGetLastError() == hipSuccess);'


def _forward(x, weight, bias, residual, eps, *, centered=False, stats=False,
             round_norm=False, output_dtype=None, modulation=None, multihead=None,
             one_plus=False):
    width = int(x.shape[-1])
    rows = x.numel() // width
    pack = _pack_size(x, width)
    group, groups = _geometry(width, rows, pack)
    if (centered and stats and residual is not None and weight is not None and bias is not None
            and _large_fp32_layer_rows(x, width, rows, pack)):
        group, groups = 256, 2
    data = dict(eps=float(eps), scale=0.0, heads=0, repeat=1, sw=width, sb=width)
    mixed = False
    if modulation is not None:
        data.update(modulation)
        one_plus, mixed = data.pop('one_plus'), data.pop('mixed')
    if multihead is not None:
        data['heads'], data['scale'] = multihead
    header, source = _forward_source(width, group, groups, pack, centered, residual is not None,
                                     weight is not None, bias is not None, stats, round_norm,
                                     modulation is not None, one_plus, mixed, multihead is not None)
    inputs = [_dense(v) for v in (x, residual, weight, bias) if v is not None]
    shapes, dtypes = [x.shape], [output_dtype or x.dtype]
    if residual is not None:
        shapes.append(x.shape)
        dtypes.append(x.dtype)
    if stats:
        nstats = 2 if centered else 1
        shapes += [(rows,)] * nstats
        dtypes += ['float32'] * nstats
    return jt.code(shapes, dtypes, inputs, cuda_header=header, cuda_src=source, data=data, backend='rocm')


@lru_cache(maxsize=512)
def _backward_source(width, group, groups, pack, centered, weight, round_norm,
                     need_x, need_w, need_b, extra, has_parts):
    ins = ['x', 'dy', 'rstd'] + (['mean'] if centered else [])
    ins += (['weight'] if weight else []) + (['extra'] if extra else [])
    outs = (['dx'] if need_x else []) + (['dw'] if need_w else []) + (['db'] if need_b else [])
    dx_type = 'out0_type' if need_x else 'in0_type'
    grid = 'parts' if has_parts else '((rows + %s - 1) / %s)' % (groups, groups)
    affine = [name for name, needed in [('w', need_w), ('b', need_b)] if needed]
    partial_param = ', float* partial' if has_parts else ''
    partial_arg = ', partial' if has_parts else ''
    scaled = 'd * float(wv.value[k])' if weight else 'd'
    if round_norm and weight:
        scaled = f'float(in0_type({scaled}))'
    center = 'float(x[base])' if centered and (need_x or need_w) else '0.0f'
    mean = 'mean[row]' if centered else '0.0f'
    accum = ''
    if need_x or need_w:
        accum += ('float h = scaled_row ? (float(vx.value[k]) * r - mu)'
                  ' : (((float(vx.value[k]) - anchor) - mu) * r);\n                    ')
    if need_x:
        accum += f'''float g = {scaled};
                    xhat[i][k] = h;
                    weighted[i][k] = g;
                    cross += g * h;
                    {"sum += g;" if centered else ""}
                    '''
    if need_w:
        h_w = 'float(in0_type(h))' if round_norm else 'h'
        accum += f'aw[i][k] += d * {h_w};\n                    '
    if need_b:
        accum += 'ab[i][k] += d;'
    scratch_type = 'float2' if centered and need_x else 'float'
    dx_store = ''
    if need_x:
        add = ' + float(er.value[k])' if extra else ''
        load = 'auto er = hip_norm_load<N>(extra + base + col);' if extra else ''
        reduce = (f'''const float2 reduced = hip_row_reduce_pair<{group}>(float2{{cross, sum}}, scratch);
            cross = reduced.x / width;
            sum = reduced.y / width;''' if centered else
            f'cross = hip_row_reduce<{group}>(cross, scratch) / width;')
        dx_store = f'''
            {reduce}
            #pragma unroll
            for (int i = 0; i < items; ++i) {{
                int col = (tid + i * {group}) * N;
                if (active && col < width) {{
                    HipNormPack<{dx_type}, N> result;
                    {load}
                    #pragma unroll
                    for (int k = 0; k < N; ++k) {{
                        float dxv = r * (weighted[i][k] - sum - xhat[i][k] * cross);
                        result.value[k] = {dx_type}(float(in0_type(dxv)){add});
                    }}
                    hip_norm_store(dx + base + col, result);
                }}
            }}'''
    # Workgroup-uniform loop (including tail rows) for 32-lane HIP devices,
    # where a 64-thread row uses the shared-memory reduction instead.
    src = f'''
    template <int N>
    __global__ static void __launch_bounds__({group * groups}) hip_{'layer' if centered else 'rms'}_norm_backward(
            {_ptrs(ins, 'in', True)}{', out0_type* dx' if need_x else ''}{partial_param}, long long rows) {{
        constexpr int width = {width};
        constexpr int items = (width / N + {group} - 1) / {group};
        const int tid = threadIdx.x % {group}, slot = threadIdx.x / {group};
        __shared__ {scratch_type} scratch[{group * groups // 32}];
        {''.join(f'float a{a}[items][N] = {{}}; ' for a in affine)}
        for (long long first = (long long)blockIdx.x * {groups}; first < rows;
             first += (long long)gridDim.x * {groups}) {{
            const long long row = first + slot;
            const bool active = row < rows;
            const long long base = row * width;
            const float raw_r = active ? rstd[row] : 0.0f;
            const bool scaled_row = raw_r < 0.0f;
            const float r = scaled_row ? -raw_r : raw_r;
            const float anchor = active && !scaled_row ? {center} : 0.0f;
            const float mu = active ? {mean} : 0.0f;
            float xhat[items][N], weighted[items][N];
            float cross = 0.0f, sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < items; ++i) {{
                int col = (tid + i * {group}) * N;
                if (active && col < width) {{
                    {'auto vx = hip_norm_load<N>(x + base + col);' if need_x or need_w else ''}
                    auto vd = hip_norm_load<N>(dy + base + col);
                    {'auto wv = hip_norm_affine_load<N>(weight + col);' if weight and need_x else ''}
                    #pragma unroll
                    for (int k = 0; k < N; ++k) {{
                        float d = float(vd.value[k]);
                        {accum}
                    }}
                }}
            }}
            {dx_store}
            {'break;' if not has_parts else ''}
        }}
    '''
    if has_parts and groups > 1:
        src += f'__shared__ float fold[{groups}][{width}];\n'
    for i, a in enumerate(affine):
        scratch_addr = f'partial[((long long){i} * gridDim.x + blockIdx.x) * width + col'
        target = 'fold[slot][col + k]' if groups > 1 else scratch_addr + ' + k]'
        src += f'''
        #pragma unroll
        for (int i = 0; i < items; ++i) {{
            int col = (tid + i * {group}) * N;
            if (col < width) {{
                #pragma unroll
                for (int k = 0; k < N; ++k) {target} = a{a}[i][k];
            }}
        }}'''
        if groups > 1:
            src += f'''
        __syncthreads();
        for (int col = threadIdx.x; col < width; col += blockDim.x) {{
            float v = 0.0f;
            #pragma unroll
            for (int s = 0; s < {groups}; ++s) v += fold[s][col];
            {scratch_addr}] = v;
        }}
        __syncthreads();'''
    src += '\nreturn;\n}\n'
    if has_parts:
        # Coalesced reads from the partials, then sum the eight row groups.
        finish_out = ', '.join(f'out{int(need_x) + i}_type* d{a}' for i, a in enumerate(affine))
        src += f'''
    __global__ static void __launch_bounds__(256) hip_norm_affine_finish(const float* partial, int parts, {finish_out}) {{
        constexpr int width = {width};
        const int col = blockIdx.x * 32 + threadIdx.x;
        const int t = threadIdx.y;
        __shared__ float fold[{len(affine)}][8][32];
        #pragma unroll
        for (int a = 0; a < {len(affine)}; ++a) {{
            float sum = 0.0f;
            if (col < width)
                for (int i = t; i < parts; i += 8)
                    sum += partial[((long long)a * parts + i) * width + col];
            fold[a][t][threadIdx.x] = sum;
        }}
        __syncthreads();
        if (t || col >= width) return;
        '''
        for i, a in enumerate(affine):
            src += f'''
        float sum_{a} = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum_{a} += fold[{i}][j][threadIdx.x];
        d{a}[col] = out{int(need_x) + i}_type(sum_{a});'''
        src += '\nreturn;\n}\n'
    header, src = _HEADER + src + '\n}\n', f'long long rows = in0->num / {width};\n'
    if has_parts:
        src += f'''const int parts = (int)data["parts"];
        auto scratch = runtime_executor().alloc_temp(sizeof(float) * (size_t)parts * {width * len(affine)});
        float* partial = static_cast<float*>(scratch.ptr);
        '''
    name = 'hip_' + ('layer' if centered else 'rms') + '_norm_backward'
    args = _args(len(ins), 'in') + (', out0_p' if need_x else '') + partial_arg + ', rows'
    aligned = ['in0_p', 'in1_p'] + (['out0_p'] if need_x else [])
    if extra:
        aligned.append(f'in{len(ins) - 1}_p')
    src += _launch(name, grid, group, groups, pack, args, aligned)
    if has_parts:
        args = ', '.join(f'out{int(need_x) + i}_p' for i in range(len(affine)))
        src += f'\nhip_norm_affine_finish<<<{(width + 31) // 32}, dim3(32, 8)>>>(partial, parts, {args});'
    return header, src + '\nCHECK(hipGetLastError() == hipSuccess);'


class _RowBackward(jt.Function):
    def __init__(self, eps, centered, round_norm, needs):
        self.eps = eps
        self.centered = centered
        self.round_norm = round_norm
        self.needs = needs

    def execute(self, x, dy, weight, extra, rstd, mean, bias_dtype):
        self.saved = x, dy, weight, extra
        need_x, need_w, need_b = self.needs
        width = int(x.shape[-1])
        rows = x.numel() // width
        # The packed instantiation uses the same element count for every
        # load/store; use scalar I/O for a mixed-width incoming gradient.
        pack = _pack_size(x, width) if dy.dtype == x.dtype and (extra is None or extra.dtype == x.dtype) else 1
        group, groups = _geometry(width, rows, pack)
        part_limit = 240 if group == 64 else 480
        if (self.centered and need_x and need_w and need_b
                and _large_fp32_layer_rows(x, width, rows, pack)):
            # Two rows per block halve the LDS footprint of the affine
            # fold. Keep the partial grid bounded; a wider grid increases
            # affine reduction traffic without improving the row VJP.
            group, groups, part_limit = 128, 2, 240
        parts = min(part_limit, (rows + groups - 1) // groups) if need_w or need_b else 0
        header, source = _backward_source(width, group, groups, pack, self.centered, weight is not None,
                                          self.round_norm, need_x, need_w, need_b, extra is not None, bool(parts))
        inputs = [_dense(v) for v in (x, dy, rstd, mean, weight, extra) if v is not None]
        shapes = ([x.shape] if need_x else []) + [(width,)] * (need_w + need_b)
        dtypes = ([x.dtype] if need_x else []) + ([weight.dtype] if need_w else [])
        if need_b:
            dtypes.append(bias_dtype)
        data = {'parts': int(parts)} if parts else {}
        return jt.code(shapes, dtypes, inputs, cuda_header=header, cuda_src=source, data=data, backend='rocm')

    def grad(self, *seeds):
        # Differentiate the closed-form row VJP only when a higher derivative
        # reaches this tape; never differentiate saved (detached) statistics.
        x, dy, weight, extra = self.saved
        seeds = iter(seeds)
        u, a, b = (next(seeds) if need else None for need in self.needs)
        with jt.enable_grad(), jt.flag_scope(amp_reg=0):
            wide = x.float32()
            def avg(v):
                return v.mean(-1, keepdims=True)
            def center(v):
                return v - avg(v) if self.centered else v
            if self.centered:
                shifted = wide - wide[..., :1]
                cx = shifted - avg(shifted)
            else:
                cx = wide
            r = (avg(cx.sqr()) + self.eps).rsqrt()
            h = cx * r
            def project(v):
                return r * (center(v) - h * avg(v * h))
            def rounded(v):
                return v.cast(x.dtype).float32() if self.round_norm else v
            d = dy.float32()
            gx = gd = gw = ge = None
            if u is not None:
                u = u.float32()
                g = rounded(d * weight.float32()) if weight is not None else d
                uh, gh = avg(u * h), avg(g * h)
                gx = project(-r * (u * gh + g * uh)) - r.sqr() * h * avg(u * (center(g) - h * gh))
                t = project(u)
                gd = rounded(t) * weight.float32() if weight is not None else t
                if weight is not None and weight.requires_grad:
                    gw = (rounded(t) * d).reshape(-1, x.shape[-1]).sum(0).cast(weight.dtype)
                if extra is not None:
                    ge = u.cast(extra.dtype)
            if a is not None:
                term = project(rounded(d * a.float32()))
                gx = term if gx is None else gx + term
                term = rounded(h) * a.float32()
                gd = term if gd is None else gd + term
            if b is not None:
                term = b.float32().broadcast(dy.shape)
                gd = term if gd is None else gd + term
        return (gx.cast(x.dtype) if gx is not None else None,
                gd.cast(dy.dtype) if gd is not None else None, gw, ge, None, None, None)


class _RowTraining(jt.Function):
    def __init__(self, eps, *, centered=False, round_norm=False, output_dtype=None):
        self.eps = eps
        self.centered = centered
        self.round_norm = round_norm
        self.output_dtype = output_dtype

    def execute(self, x, weight, bias, residual):
        y, *saved = _forward(x, weight, bias, residual, self.eps, centered=self.centered,
                             stats=True, round_norm=self.round_norm, output_dtype=self.output_dtype)
        total = saved.pop(0) if residual is not None else None
        self.inputs = x, weight, bias, residual
        self.total = total
        self.rstd = saved[-1].stop_grad()
        self.mean = saved[0].stop_grad() if self.centered else None
        return (y, total) if residual is not None else y

    def grad(self, dy, extra=None):
        x, weight, bias, residual = self.inputs
        need_x = x.requires_grad
        need_r = residual is not None and residual.requires_grad
        need_w = weight is not None and weight.requires_grad
        need_b = bias is not None and bias.requires_grad
        if dy is None:
            return extra if need_x else None, None, None, extra if need_r else None
        # The fused forward saved the rounded sum. Give it the derivative of
        # ordinary addition without recomputing the sum on first backward.
        value = x
        if residual is not None:
            value = (_SavedAdd.apply(x, residual, self.total)
                     if need_x or need_r else self.total)
        needs = need_x or need_r, need_w, need_b
        with jt.flag_scope(amp_reg=0):
            grads = iter(_RowBackward(self.eps, self.centered, self.round_norm, needs)(
                value, dy, weight, extra if needs[0] else None, self.rstd, self.mean,
                bias.dtype if need_b else None))
        dx, dw, db = (next(grads) if need else None for need in needs)
        return dx if need_x else None, dw, db, dx if need_r else None


class _SavedAdd(jt.Function):
    def execute(self, x, residual, total):
        return total

    def grad(self, seed):
        return seed, seed, None


def _supports(x, weight, eps, *, single_round):
    return (_row_contract(x, eps) and _output_requires_grad(x, weight)
            and (weight is None or _affine_contract(x, weight,
                 (dtype_name(x.dtype), 'float32') if single_round else (dtype_name(x.dtype),))))


def supports_training(x, weight, epsilon=1e-6):
    return _supports(x, weight, epsilon, single_round=False)


def supports_single_round_training(x, weight, epsilon=1e-6):
    return _supports(x, weight, epsilon, single_round=True)


def supports_add_training(x, residual, weight, epsilon=1e-6):
    return (_row_contract(x, epsilon) and _residual_contract(x, residual)
            and _output_requires_grad(x, residual, weight)
            and (weight is None or _affine_contract(x, weight, (dtype_name(x.dtype),))))


def _plain_training(x, weight, epsilon, round_norm):
    return _RowTraining(float(epsilon), round_norm=round_norm)(x, weight, None, None)


def training(x, weight, epsilon=1e-6):
    return _plain_training(x, weight, epsilon, True)


def single_round_training(x, weight, epsilon=1e-6):
    return _plain_training(x, weight, epsilon, False)


def add_training(x, residual, weight, epsilon=1e-6):
    y, total = _RowTraining(float(epsilon), round_norm=True)(x, weight, None, residual)
    if not _output_requires_grad(x, residual):
        total.stop_grad()
    return y, total
