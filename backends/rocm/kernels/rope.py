"""Vectorized inference rotary embeddings for native ROCm."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor.backends.cuda.kernels.nn.rope_cuda import (
    _interleaved_offset, _interleaved_rope_contract, _interleaved_rope_storage,
    _partial_rotary_embedding_contract, _rotary_embedding_contract,
)

from .pointwise import _HEADER

_PACK = r'''
namespace jittor {
template<class T, int N> struct RopeVector { T lanes[N]; };

template<int N, class T>
__device__ __forceinline__ RopeVector<T, N> rope_read(const T* p) {
    RopeVector<T, N> a;
    if constexpr (N * sizeof(T) == 16) {
        const uint4 bits = *reinterpret_cast<const uint4*>(p);
        __builtin_memcpy(&a, &bits, 16);
    } else if constexpr (N * sizeof(T) == 32) {
        const uint4 lo = reinterpret_cast<const uint4*>(p)[0];
        const uint4 hi = reinterpret_cast<const uint4*>(p)[1];
        __builtin_memcpy(a.lanes, &lo, 16);
        __builtin_memcpy(a.lanes + N / 2, &hi, 16);
    } else {
        #pragma unroll
        for (int k = 0; k < N; ++k) a.lanes[k] = p[k];
    }
    return a;
}

template<int N, class T>
__device__ __forceinline__ void rope_write(T* p, const RopeVector<T, N>& a) {
    if constexpr (N * sizeof(T) == 16) {
        uint4 bits;
        __builtin_memcpy(&bits, &a, 16);
        *reinterpret_cast<uint4*>(p) = bits;
    } else {
        #pragma unroll
        for (int k = 0; k < N; ++k) p[k] = a.lanes[k];
    }
}

template<class T> __device__ __forceinline__ T rope_mul_add(T x, T c, T a, T s, bool neg) {
    const float p = __fmul_rn(float(x), float(c));
    const float q = __fmul_rn(neg ? -float(a) : float(a), float(s));
    // The split-half expression exposes both products at the public dtype.
    return T(__fadd_rn(float(T(p)), float(T(q))));
}
}
'''


def _alignment(count):
    return ' | '.join(f'reinterpret_cast<uintptr_t>(in{i}_p)' for i in range(count))


@lru_cache(maxsize=128)
def _concat_source(shape, prefix, layouts, factors):
    _, heads, length, width = shape
    half = width // 2
    (p_strides, p_off), (x_strides, x_off) = layouts
    vector_condition = ' && '.join(f'{s} % lanes == 0' for s in
                                   (half, p_off, x_off, *p_strides[:3], *x_strides[:3]))
    header = f'''
namespace jittor {{
using T = out0_type;
template<int N> __global__ static void hip_neox_rope_concat(
        const T* p, const T* x, const T* c, const T* s, T* y, int64_t n) {{
    const int64_t stride = int64_t(blockDim.x) * gridDim.x;
    for (int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * N; i < n; i += stride * N) {{
        const int64_t row = i / {half}, j = i % {half};
        T* dst = y + row * {width} + j;
        const int64_t token = row % {length};
        const int64_t head = row / {length} % {heads}, batch = row / {length * heads};
        if (token < {prefix}) {{
            const T* src = p + {p_off}LL + batch * {p_strides[0]}LL
                + head * {p_strides[1]}LL + token * {p_strides[2]}LL + j;
            rope_write(dst, rope_read<N>(src));
            rope_write(dst + {half}, rope_read<N>(src + {half}));
            continue;
        }}
        const int64_t t = token - {prefix};
        const T* src = x + {x_off}LL + batch * {x_strides[0]}LL
            + head * {x_strides[1]}LL + t * {x_strides[2]}LL + j;
        const int64_t cs = (batch * {int(factors[0] > 1) * factors[1] * factors[2]}LL
            + head * {int(factors[1] > 1) * factors[2]}LL + t * {int(factors[2] > 1)}) * {width} + j;
        const auto lo = rope_read<N>(src), hi = rope_read<N>(src + {half});
        const auto c0 = rope_read<N>(c + cs), c1 = rope_read<N>(c + cs + {half});
        const auto s0 = rope_read<N>(s + cs), s1 = rope_read<N>(s + cs + {half});
        RopeVector<T, N> y0, y1;
        #pragma unroll
        for (int k = 0; k < N; ++k) {{
            y0.lanes[k] = rope_mul_add(lo.lanes[k], c0.lanes[k], hi.lanes[k], s0.lanes[k], true);
            y1.lanes[k] = rope_mul_add(hi.lanes[k], c1.lanes[k], lo.lanes[k], s1.lanes[k], false);
        }}
        rope_write(dst, y0);
        rope_write(dst + {half}, y1);
    }}
}}
}}
'''
    launch = f'''
constexpr int threads = 128, lanes = 16 / sizeof(out0_type);
const int64_t n = out0->num / 2;
if (n) {{
    const uintptr_t ptrs = {_alignment(4)} | reinterpret_cast<uintptr_t>(out0_p);
    if ((ptrs & 15) == 0 && {vector_condition}) {{
        const auto blocks = std::min<int64_t>((n / lanes + threads - 1) / threads, 65535);
        hip_neox_rope_concat<lanes><<<blocks, threads>>>(in0_p, in1_p, in2_p, in3_p, out0_p, n);
    }} else {{
        const auto blocks = std::min<int64_t>((n + threads - 1) / threads, 65535);
        hip_neox_rope_concat<1><<<blocks, threads>>>(in0_p, in1_p, in2_p, in3_p, out0_p, n);
    }}
    CHECK(hipGetLastError() == hipSuccess);
}}
'''
    return _HEADER + _PACK + header, launch


@lru_cache(maxsize=64)
def _neox_core_source(width, float32, seq_major, b, h, l):
    # The C++ helper takes one source string, and its CodeOp only hoists
    # functions starting with __device__/__global__. Use the proven CUDA
    # source generation for this backend-neutral layout and rounding contract.
    from jittor.backends.cuda.kernels.nn.rope_cuda import _neox_rope_source
    return _neox_rope_source(width, float32, seq_major, b, h, l).replace(
        'cudaGetLastError()', 'hipGetLastError()')


def neox(x, cos, sin):
    if jt.flags.amp_reg:
        return None
    out = jt.core._neox_rope(x, cos, sin, _neox_core_source)
    if out is not None and jt.flags.keep_graph == 2:
        _, c, s = out._inputs()
        operands = x, c, s
        out._jt_pending_neox_rope = out.var_ptr, operands, tuple(
            t._saved_storage_version() for t in operands)
    return out


def neox_concat(prefix, rotated):
    tag = getattr(rotated, '_jt_pending_neox_rope', None)
    if tag is None or rotated.is_finished or rotated.var_ptr != tag[0] or jt.flags.amp_reg:
        return None
    _, operands, versions = tag
    x, c, s = operands
    if (prefix.ndim != 4 or prefix.dtype != x.dtype or prefix.shape[:2] != x.shape[:2]
            or prefix.shape[-1] != x.shape[-1] or not prefix.numel()
            or _output_requires_grad(prefix, *operands)
            or tuple(t._saved_storage_version() for t in operands) != versions):
        return None
    views = [_interleaved_rope_storage(t) for t in (prefix, x)]
    if any(v is None for v in views):
        return None
    bases, strides, offsets = zip(*views)
    layouts = tuple((stride or tuple(t._storage_strides()), off)
                    for t, stride, off in zip((prefix, x), strides, offsets))
    factors = (1,) * (4 - c.ndim) + tuple(c.shape)
    shape = (*x.shape[:2], prefix.shape[2] + x.shape[2], x.shape[3])
    header, launch = _concat_source(shape, prefix.shape[2], layouts, factors)
    return _stop_grad_outputs(jt.code(shape, x.dtype, [*bases, c, s], backend='rocm',
                                      cuda_header=header, cuda_src=launch))


@lru_cache(maxsize=128)
def _interleaved_source(shape, strides, offset, freq_strides, pairs, lanes):
    width = shape[-1]
    x_pos = _interleaved_offset(shape, strides, offset) if strides else 'i'
    ci, si = (_interleaved_offset(shape, fs) for fs in freq_strides)
    # Factors of mixed dtype still have aligned 16-byte pieces. FP32 factors
    # paired with eight BF16 values are read as two independent packs.
    condition = all(s % lanes == 0 for s in (width, offset, *strides[:-1]))
    compute = (r'''
            const float c0 = float(c.lanes[k]), s1 = float(s.lanes[k + 1]);
            const float ac = float(in1_type(__fmul_rn(a, c0)));
            const float bs = float(in1_type(__fmul_rn(b, s1)));
            const float as = float(in1_type(__fmul_rn(a, s1)));
            const float bc = float(in1_type(__fmul_rn(b, c0)));
            o.lanes[k] = T(__fsub_rn(ac, bs));
            o.lanes[k + 1] = T(__fadd_rn(as, bc));
        ''' if pairs else r'''
            o.lanes[k] = T(__fadd_rn(__fmul_rn(a, float(c.lanes[k])), __fmul_rn(-b, float(s.lanes[k]))));
            o.lanes[k + 1] = T(__fadd_rn(__fmul_rn(b, float(c.lanes[k + 1])), __fmul_rn(a, float(s.lanes[k + 1]))));
        ''')
    header = f'''
namespace jittor {{
using T = in0_type;
template<int N> __global__ static void hip_interleaved_rope(
        const T* x, const in1_type* cos, const in2_type* sin, T* y, int64_t n) {{
    const int64_t stride = int64_t(blockDim.x) * gridDim.x;
    for (int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * N; i < n; i += stride * N) {{
        const int64_t row = i / {width}, col = i % {width};
        const auto a0 = rope_read<N>(x + ({x_pos}));
        const auto c = rope_read<N>(cos + ({ci})), s = rope_read<N>(sin + ({si}));
        RopeVector<T, N> o;
        #pragma unroll
        for (int k = 0; k < N; k += 2) {{
            const float a = float(a0.lanes[k]), b = float(a0.lanes[k + 1]);
            {compute}
        }}
        rope_write(y + i, o);
    }}
}}
}}
'''
    launch = f'''
constexpr int threads = 128, lanes = {lanes};
const int64_t n = out0->num;
const uintptr_t ptrs = {_alignment(3)} | reinterpret_cast<uintptr_t>(out0_p);
if ({int(condition)} && (ptrs & 15) == 0) {{
    const auto blocks = std::min<int64_t>((n / lanes + threads - 1) / threads, 65535);
    hip_interleaved_rope<lanes><<<blocks, threads>>>(in0_p, in1_p, in2_p, out0_p, n);
}} else {{
    const auto blocks = std::min<int64_t>((n / 2 + threads - 1) / threads, 65535);
    hip_interleaved_rope<2><<<blocks, threads>>>(in0_p, in1_p, in2_p, out0_p, n);
}}
CHECK(hipGetLastError() == hipSuccess);
'''
    return _HEADER + _PACK + header, launch


def interleaved(x, cos, sin, *, pair_coefficients=False):
    contract = _interleaved_rope_contract(x, cos, sin, pair_coefficients)
    if contract is None:
        return None
    (base, strides, offset), freq_strides = contract
    lanes = 4 if dtype_name(x.dtype) == 'float32' else 8
    header, launch = _interleaved_source(tuple(x.shape), strides, offset, freq_strides,
                                          pair_coefficients, lanes)
    return _stop_grad_outputs(jt.code(x.shape, x.dtype, [base, cos, sin], backend='rocm',
                                      cuda_header=header, cuda_src=launch))


@lru_cache(maxsize=128)
def _indexed_source(width, span, length, prefix, table_width, cache_rows=0, q_pitch=0, k_pitch=0):
    indexed = cache_rows != 0
    half = span // 2
    pairs = 'in1_p, in2_p, in3_p' if indexed else 'in0_p, in1_p, in2_p, in3_p'
    more_args = ', const in0_type* positions, IndexFault* fault' if indexed else ''
    extra = ', in0_p, device_index_fault()' if indexed else ''
    inputs = ('const T* q, const T* k, const T* cache' if indexed
              else 'const T* q, const T* k, const T* cos, const T* sin')
    index = f'''
        const int64_t token = i / (key ? {k_pitch} : {q_pitch});
        const int64_t row = bounded_index(int64_t(positions[token]), {cache_rows}, 0, fault);
        const int64_t cs = row * {table_width} + dim % {half};
        const auto c = rope_read<N>(cache + cs), s = rope_read<N>(cache + cs + {half});
    ''' if indexed else f'''
        const int64_t token = (i / {width}) % {length};
        if (token < {prefix}) {{ rope_write(out + i, a); continue; }}
        const int64_t cs = (token - {prefix}) * {table_width} + dim;
        const auto c = rope_read<N>(cos + cs), s = rope_read<N>(sin + cs);
    '''
    op = ('sizeof(T) == 4 ? '
          '(dim < span_half ? fmaf(float(a.lanes[j]), float(c.lanes[j]), '
          '-float(b.lanes[j]) * float(s.lanes[j])) : '
          'fmaf(float(b.lanes[j]), float(s.lanes[j]), float(a.lanes[j]) * float(c.lanes[j]))) : '
          'float(rope_mul_add(a.lanes[j], c.lanes[j], b.lanes[j], s.lanes[j], dim < span_half))'
          if indexed else 'float(rope_mul_add(a.lanes[j], c.lanes[j], b.lanes[j], s.lanes[j], dim < span_half))')
    kernel = 'hip_indexed_rotary_embedding' if indexed else 'hip_partial_rotary_embedding'
    header = f'''
namespace jittor {{
using T = out0_type;
template<int N> __global__ static void {kernel}({inputs}, T* q_out, T* k_out,
        int64_t q_count, int64_t count{more_args}) {{
    constexpr int span_half = {half};
    const int64_t stride = int64_t(blockDim.x) * gridDim.x;
    for (int64_t idx = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * N;
         idx < count; idx += stride * N) {{
        const bool key = idx >= q_count;
        const int64_t i = key ? idx - q_count : idx;
        const T* x = key ? k : q;
        T* out = key ? k_out : q_out;
        const auto a = rope_read<N>(x + i);
        const int dim = i % {width};
        if (dim >= {span}) {{ rope_write(out + i, a); continue; }}
        {index}
        const auto b = rope_read<N>(x + i + (dim < span_half ? span_half : -span_half));
        RopeVector<T, N> value;
        #pragma unroll
        for (int j = 0; j < N; ++j) value.lanes[j] = T({op});
        rope_write(out + i, value);
    }}
}}
}}
'''
    launch = f'''
constexpr int threads = 128, lanes = 16 / sizeof(out0_type);
const int64_t q_count = out0->num, count = q_count + out1->num;
if (count) {{
    const uintptr_t ptrs = {_alignment(4)} | reinterpret_cast<uintptr_t>(out0_p)
        | reinterpret_cast<uintptr_t>(out1_p);
    if ((ptrs & 15) == 0 && {width} % lanes == 0 && {half} % lanes == 0 && {table_width} % lanes == 0) {{
        int blocks = std::min<int64_t>((count / lanes + threads - 1) / threads, 65535);
        {kernel}<lanes><<<blocks, threads>>>({pairs}, out0_p, out1_p, q_count, count{extra});
    }} else {{
        int blocks = std::min<int64_t>((count + threads - 1) / threads, 65535);
        {kernel}<1><<<blocks, threads>>>({pairs}, out0_p, out1_p, q_count, count{extra});
    }}
    CHECK(hipGetLastError() == hipSuccess);
}}
'''
    bounds = '#include <ops/composite/index_bounds.h>\n' if indexed else ''
    return _HEADER + bounds + _PACK + header, launch


def rotary(positions, q, k, cache, *, head_size, rotary_dim, is_neox_style):
    info = _rotary_embedding_contract(positions, q, k, cache, head_size=head_size,
                                     rotary_dim=rotary_dim, is_neox_style=is_neox_style)
    inputs = [positions, q, k, cache]
    if info is None or jt.flags.amp_reg or not all(t._storage_is_contiguous() for t in inputs):
        return None
    q_shape, k_shape, cache_shape, width, span = info
    if not q_shape[1] or not k_shape[1]:
        return None
    header, launch = _indexed_source(width, span, 0, 0, cache_shape[1], cache_shape[0],
                                     q_shape[1], k_shape[1])
    return tuple(_stop_grad_outputs(jt.code([q.shape, k.shape], [q.dtype, k.dtype], inputs,
                                           cuda_header=header, cuda_src=launch, backend='rocm')))


def partial(q, k, cos, sin, *, prefix_tokens, rotary_dim=None):
    info = _partial_rotary_embedding_contract(q, k, cos, sin, prefix_tokens=prefix_tokens,
                                              rotary_dim=rotary_dim)
    inputs = [q, k, cos, sin]
    if (info is None or not q.numel() or jt.flags.amp_reg
            or not all(t._storage_is_contiguous() for t in inputs)):
        return None
    width, length, prefix, span, table_width = info
    header, launch = _indexed_source(width, span, length, prefix, table_width)
    return tuple(_stop_grad_outputs(jt.code([q.shape, k.shape], [q.dtype, k.dtype], inputs,
                                           cuda_header=header, cuda_src=launch, backend='rocm')))
