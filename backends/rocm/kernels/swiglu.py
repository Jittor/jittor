"""HIP gated activations for packed rows, pitched views and dense pairs."""
from functools import lru_cache

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs

from .pointwise import _HEADER, _MATH, dense


@lru_cache(maxsize=256)
def _source(kind, mode, width, pitch, offset):
    # A width of 1 with pitch 0 denotes two independent dense operands.
    packed = pitch != 0
    backward = mode == 'backward'
    helper, activation, slope = _MATH[kind]
    val_arg = '' if packed else ', const in1_type* value'
    dy_arg = f', const in{1 if packed else 2}_type* dy' if backward else ''
    dup_arg = ', out1_type* __restrict__ dup' if backward and not packed else ''
    val_launch = '' if packed else ', in1_p'
    dy_launch = f', in{1 if packed else 2}_p' if backward else ''
    dup_launch = ', out1_p' if backward and not packed else ''
    value = f'x + base + {width}' if packed else 'value + i'
    gate_out = f'y + base' if backward and packed else 'y + i'
    other_out = f'y + base + {width}' if packed else 'dup + i'
    extra = ', T dy, T& dv' if backward else ''
    setup = ''
    if backward and kind == 'silu':
        # Keep division (rather than replacing it with multiplication by a
        # reciprocal): the activation is rounded before computing d(up).
        helper = ''
        setup = 'const float denominator = 1.0f + expf(-v);'
        activation = 'v / denominator'
        slope = 's * (1.0f + v * (1.0f - s))'
        setup += '\n    const float s = 1.0f / denominator;'
    if backward:
        math = f'dv = T(float(dy) * activated);\n    return T(float(T(float(dy) * w)) * ({slope}));'
    else:
        math = 'return T(activated * w);'
    # Scalar and vector paths call the same rounding-preserving element op.
    dy_vec = 'const uint4 d = *reinterpret_cast<const uint4*>(dy + i);' if backward else ''
    other_pack = 'uint4 other;' if backward else ''
    dy_lane = ', reinterpret_cast<const in0_type*>(&d)[j], reinterpret_cast<in0_type*>(&other)[j]' if backward else ''
    other_store = f'*reinterpret_cast<uint4*>({other_out}) = other;' if backward else ''
    dy_scalar = f', dy[i], *({other_out})' if backward else ''
    extra_align = ''.join(f' | reinterpret_cast<uintptr_t>({arg.strip(", ")})'
                          for arg in (val_launch, dy_launch, dup_launch) if arg)
    base = f'{offset}LL + (i / {width}) * {pitch} + i % {width}' if packed else 'i'
    vector_condition = (f'{width} % lanes == 0 && {pitch} % lanes == 0 && {offset} % lanes == 0'
                        if packed else 'true')
    kernel = 'hip_swiglu_' + mode if kind == 'silu' else 'hip_gelu_and_mul'
    header = f'''
namespace jittor {{
{helper}
using T = in0_type;
constexpr int gated_threads = 128;
__device__ __forceinline__ static T gated_value(T gate, T up{extra}) {{
    const float v = float(gate), w = float(up);
    {setup}
    const float activated = float(T({activation}));
    {math}
}}

template<int lanes>
__global__ static void __launch_bounds__(gated_threads) {kernel}(
        const T* x{val_arg}{dy_arg}, T* __restrict__ y{dup_arg}, int64_t n) {{
    const int64_t start = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    const int64_t packs = n / lanes;
    for (int64_t p = start; p < packs; p += stride) {{
        const int64_t i = p * lanes;
        const int64_t base = {base};
        if constexpr (lanes == 1) {{
            *({gate_out}) = gated_value(x[base], *({value}){dy_scalar});
        }} else {{
            const uint4 g = *reinterpret_cast<const uint4*>(x + base);
            const uint4 v = *reinterpret_cast<const uint4*>({value});
            {dy_vec}
            uint4 result;
            {other_pack}
            #pragma unroll
            for (int j = 0; j < lanes; ++j) {{
                reinterpret_cast<T*>(&result)[j] = gated_value(
                    reinterpret_cast<const T*>(&g)[j], reinterpret_cast<const T*>(&v)[j]{dy_lane});
            }}
            *reinterpret_cast<uint4*>({gate_out}) = result;
            {other_store}
        }}
    }}
    const int64_t i = packs * lanes + start;
    if (i < n) {{
        const int64_t base = {base};
        *({gate_out}) = gated_value(x[base], *({value}){dy_scalar});
    }}
    return;
}}
}}
'''
    launch = f'''
const int64_t n = {'in1->num' if packed and backward else 'out0->num'};
constexpr int threads = gated_threads, lanes = 16 / sizeof(in0_type);
const uintptr_t addresses = reinterpret_cast<uintptr_t>(in0_p)
    | reinterpret_cast<uintptr_t>(out0_p){extra_align};
if (n >= lanes && ({vector_condition}) && (addresses & 15) == 0) {{
    const auto blocks = std::min<int64_t>((n / lanes + threads - 1) / threads, 65535);
    {kernel}<lanes><<<blocks, threads>>>(in0_p{val_launch}{dy_launch}, out0_p{dup_launch}, n);
}} else if (n) {{
    const auto blocks = std::min<int64_t>((n + threads - 1) / threads, 65535);
    {kernel}<1><<<blocks, threads>>>(in0_p{val_launch}{dy_launch}, out0_p{dup_launch}, n);
}}
CHECK(hipGetLastError() == hipSuccess);
'''
    return _HEADER + header, launch


def _run(kind, x, value, layout, dy=None):
    shape, width, pitch, offset = layout
    inputs = [x] if value is None else [x, value]
    if dy is None:
        dtype = x.dtype
    else:
        dy = dy.cast(x.dtype)
        inputs.append(dy if dy._storage_is_contiguous() else dy.contiguous())
        shape = x.shape if value is None else [x.shape, value.shape]
        dtype = x.dtype if value is None else [x.dtype, value.dtype]
    header, launch = _source(kind, 'forward' if dy is None else 'backward', width, pitch, offset)
    return jt.code(shape, dtype, inputs, cuda_header=header, cuda_src=launch, backend='rocm')


class _SwiGLUGradient(jt.Function):
    def execute(self, x, value, dy, layout):
        self.saved = x, value, dy, layout
        return _run('silu', x, value, layout, dy)

    def grad(self, dg, dv=None):
        x, value, dy, layout = self.saved
        width = layout[1]
        gate, up = (x[..., :width], x[..., width:]) if value is None else (x, value)
        if value is None and dg is not None:
            dg, dv = dg[..., :width], dg[..., width:]
        g, u, d = gate.float32(), up.float32(), dy.float32()
        s = g.sigmoid()
        slope = s * (1. + g * (1. - s))
        curvature = s * (1. - s) * (2. + g * (1. - 2. * s))
        activated = (g * s).cast(x.dtype).float32()
        gg, gu, gd = jt.zeros_like(g), jt.zeros_like(u), jt.zeros_like(d)
        if dg is not None:
            seed = dg.float32()
            scaled_dy = (d * u).cast(x.dtype).float32()
            gg = seed * scaled_dy * curvature
            ds = (seed * slope).cast(x.dtype).float32()
            gu = ds * d
            gd = ds * u
        if dv is not None:
            seed = dv.float32()
            gg = gg + (seed * d).cast(x.dtype).float32() * slope
            gd = gd + seed * activated
        gg = gg.cast(x.dtype)
        if value is None:
            return jt.concat([gg, gu.cast(x.dtype)], -1), None, gd.cast(dy.dtype), None
        return gg, (gu.cast(value.dtype) if dg is not None else None), gd.cast(dy.dtype), None


class _SwiGLU(jt.Function):
    def execute(self, x, value, layout):
        self.saved = x, value, layout
        return _run('silu', x, value, layout)

    def grad(self, dy):
        x, value, layout = self.saved
        grad = _SwiGLUGradient.apply(x, value, dy, layout)
        return (grad, None, None) if value is None else (*grad, None)


def supports_packed(x):
    return dense(x) and x.ndim and x.shape[-1] % 2 == 0


def packed(x):
    width = x.shape[-1] // 2
    layout = tuple(x.shape[:-1]) + (width,), width, width * 2, 0
    if _output_requires_grad(x):
        return _SwiGLU.apply(x, None, layout)
    return _stop_grad_outputs(_run('silu', x, None, layout))


def _adjacent(gate, value):
    # Reuse the backend-neutral storage validation of the CUDA split contract.
    from jittor.backends.cuda.kernels.nn.swiglu_cuda import _adjacent_gate_slices
    return _adjacent_gate_slices(gate, value)


def split(gate, value, *, kind='silu', allow_dense=True):
    from jittor._runtime.amp_context import torch_autocast_active
    if ((jt.flags.amp_reg and not torch_autocast_active()) or gate.dtype != value.dtype or gate.shape != value.shape
            or not gate.numel()):
        return None
    training = _output_requires_grad(gate, value)
    if not training:
        adjacent = _adjacent(gate, value)
        if adjacent is not None:
            base, *layout = adjacent
            return _stop_grad_outputs(_run(kind, base, None, tuple(layout)))
    if not allow_dense or not dense(gate) or not dense(value):
        return None
    layout = tuple(gate.shape), 1, 0, 0
    if training:
        return _SwiGLU.apply(gate, value, layout) if kind == 'silu' else None
    return _stop_grad_outputs(_run(kind, gate, value, layout))


def gelu_and_mul(gate, value, *, dense_gate):
    from jittor._runtime.amp_context import torch_autocast_active
    if _output_requires_grad(gate, value) or (jt.flags.amp_reg and not torch_autocast_active()):
        return None
    gate = gate._input(0) if gate._is_pending_contiguous() else gate
    value = value._input(0) if value._is_pending_contiguous() else value
    return split(gate, value, kind='gelu_tanh', allow_dense=dense_gate)
