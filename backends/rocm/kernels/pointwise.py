"""Dense HIP activation kernels, with FP32 opmath and 16-byte transactions."""
from functools import lru_cache
from math import isfinite
from struct import pack, unpack

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.amp_context import torch_autocast_active
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs

_DTYPES = ('float16', 'bfloat16', 'float32')
_HEADER = '#include <hip/hip_runtime.h>\n#include <algorithm>\n#include <cstdint>\n'


def dense(x):
    return (isinstance(x, jt.Var) and (not jt.flags.amp_reg or torch_autocast_active())
            and dtype_name(x.dtype) in _DTYPES and x.numel() > 0
            and x._storage_is_contiguous())


# The scalar tail is covered by the same launch. The partial pack is always
# owned by exactly one thread, and an unaligned view uses only scalar loads.
@lru_cache(maxsize=128)
def _source(kind, derivative):
    name, *params = kind
    helper, forward, slope = _MATH[name]
    if params:
        helper = helper.format(beta=params[0], threshold=params[1])
    args = 'const in0_type* x, ' + ('const in1_type* dy, ' if derivative else '')
    operands = 'in0_p, ' + ('in1_p, ' if derivative else '')
    load = 'const uint4 g = reinterpret_cast<const uint4*>(dy)[p];' if derivative else ''
    grad = 'float(reinterpret_cast<const in1_type*>(&g)[j]) * ' if derivative else ''
    tail_grad = 'float(dy[i]) * ' if derivative else ''
    alignment = ' | reinterpret_cast<uintptr_t>(in1_p)' if derivative else ''
    formula = slope if derivative else forward
    kernel = f'hip_{name}_{"backward" if derivative else "forward"}'
    header = f'''
namespace jittor {{
{helper}
__device__ __forceinline__ static float activation_value(float v) {{ return {formula}; }}

template<bool vectorized>
__global__ static void {kernel}({args}out0_type* y, int64_t n) {{
    constexpr int lanes = 16 / sizeof(in0_type);
    const int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(blockDim.x) * gridDim.x;
    int64_t tail = 0;
    if constexpr (vectorized) {{
        const int64_t packs = n / lanes;
        for (int64_t p = tid; p < packs; p += stride) {{
            const uint4 a = reinterpret_cast<const uint4*>(x)[p];
            {load}
            uint4 result;
            #pragma unroll
            for (int j = 0; j < lanes; ++j) {{
                const float v = float(reinterpret_cast<const in0_type*>(&a)[j]);
                reinterpret_cast<out0_type*>(&result)[j] = out0_type({grad}activation_value(v));
            }}
            reinterpret_cast<uint4*>(y)[p] = result;
        }}
        tail = packs * lanes;
    }}
    for (int64_t i = tail + tid; i < n; i += stride)
        y[i] = out0_type({tail_grad}activation_value(float(x[i])));
}}
}}
'''
    launch = f'''
const int64_t n = out0->num;
constexpr int threads = 128;
constexpr int lanes = 16 / sizeof(in0_type);
const uintptr_t addresses = reinterpret_cast<uintptr_t>(in0_p)
    | reinterpret_cast<uintptr_t>(out0_p){alignment};
if (n >= lanes && (addresses & 15) == 0) {{
    const auto blocks = std::min<int64_t>((n / lanes + threads - 1) / threads, 65535);
    {kernel}<true><<<blocks, threads>>>({operands}out0_p, n);
}} else if (n) {{
    const auto blocks = std::min<int64_t>((n + threads - 1) / threads, 65535);
    {kernel}<false><<<blocks, threads>>>({operands}out0_p, n);
}}
CHECK(hipGetLastError() == hipSuccess);
'''
    return _HEADER + header, launch


_SILU_MATH = r'''
__device__ __forceinline__ static float silu_sigmoid(float v) {
    return 1.0f / (1.0f + expf(-v));
}
__device__ __forceinline__ static float silu_slope(float v) {
    const float s = silu_sigmoid(v);
    return s * (1.0f + v * (1.0f - s));
}
'''
_GELU_TANH_MATH = r'''
__device__ __forceinline__ static float gelu_tanh(float v) {
    const float z = 0.7978845608028654f * (v + 0.044715f * (v * v * v));
    // The nonpositive exponent cannot overflow. Keep the rounded tanh
    // before adding one, rather than replacing the CDF with a sigmoid.
    const float e = __expf(-2.0f * fabsf(z));
    return copysignf(fmaf(-2.0f * e, __frcp_rn(1.0f + e), 1.0f), z);
}
__device__ __forceinline__ static float gelu_tanh_slope(float v) {
    const float t = gelu_tanh(v);
    const float dz = 0.7978845608028654f + 0.10703222430381376f * (v * v);
    return 0.5f * (1.0f + t) + (0.5f * v) * ((1.0f - t * t) * dz);
}
'''
_MATH = {
    'silu': (_SILU_MATH, 'v / (1.0f + expf(-v))', 'silu_slope(v)'),
    'gelu_tanh': (_GELU_TANH_MATH, '(0.5f * v) * (1.0f + gelu_tanh(v))', 'gelu_tanh_slope(v)'),
    'gelu_exact': ('', '(0.5f * v) * (1.0f + erff(v * 0.7071067811865476f))',
                   '0.5f * (1.0f + erff(v * 0.7071067811865476f))'
                   ' + v * (0.3989422804014327f * expf(-0.5f * v * v))'),
    'softplus': (r'''
constexpr float activation_beta = {beta}f, activation_threshold = {threshold}f;
__device__ __forceinline__ static float softplus_value(float v) {{
    const float z = v * activation_beta;
    if (z > activation_threshold) return v;
    // Stable even when the user sets a threshold above log(FLT_MAX).
    const float nonlinear = z > 0.0f ? z + log1pf(expf(-z)) : log1pf(expf(z));
    return nonlinear / activation_beta;
}}
__device__ __forceinline__ static float softplus_slope(float v) {{
    const float z = v * activation_beta;
    if (z > activation_threshold) return 1.0f;
    const float e = expf(-fabsf(z));
    return (z >= 0.0f ? 1.0f : e) / (1.0f + e);
}}
''', 'softplus_value(v)', 'softplus_slope(v)'),
}


def _code(x, kind, dy=None):
    inputs = [x]
    if dy is not None:
        dy = dy.cast(x.dtype)
        inputs.append(dy if dy._storage_is_contiguous() else dy.contiguous())
    header, launch = _source(kind, dy is not None)
    return jt.code(x.shape, x.dtype, inputs, cuda_header=header,
                   cuda_src=launch, backend='rocm')


def _slope(x, kind):
    # Keep this expression connected to the saved input for double backward
    # and beyond; _ActivationGradient is the only opaque first-order VJP.
    name, *params = kind
    v = x
    if name == 'silu':
        s = v.sigmoid()
        return s * (1. + v * (1. - s))
    if name == 'softplus':
        beta, threshold = params
        z = v * beta
        negative = z < 0.
        e = jt.exp(jt.ternary(negative, z, -z))
        s = jt.ternary(negative, e, 1.) / (1. + e)
        return jt.ternary(z > threshold, 1., s)
    if name == 'gelu_exact':
        return 0.5 * (1. + jt.erf(v * 0.7071067811865476)) + v * (
            0.3989422804014327 * jt.exp(-0.5 * v * v))
    t = jt.tanh(0.7978845608028654 * (v + 0.044715 * (v * v * v)))
    return 0.5 * (1. + t) + (0.5 * v) * ((1. - t * t) * (
        0.7978845608028654 + 0.10703222430381376 * (v * v)))


class _ActivationGradient(jt.Function):
    def execute(self, x, dy, kind):
        self.saved = x, dy, kind
        return _code(x, kind, dy)

    def grad(self, seed):
        x, dy, kind = self.saved
        with jt.enable_grad():
            v = x.float32()
            slope = _slope(v, kind)
            d_dy = (seed.float32() * slope).cast(dy.dtype)
            d_x = None
            if not x.is_stop_grad():
                curvature = jt.grad(slope.sum(), v, retain_graph=True)
                d_x = (curvature * seed.float32() * dy.float32()).cast(x.dtype)
        return d_x, d_dy, None


class _Activation(jt.Function):
    def execute(self, x, kind):
        self.saved = x, kind
        return _code(x, kind)

    def grad(self, dy):
        x, kind = self.saved
        return _ActivationGradient.apply(x, dy, kind), None


def activation(x, kind):
    if _output_requires_grad(x):
        return _Activation.apply(x, kind)
    return _stop_grad_outputs(_code(x, kind))


def supports_silu(x, inplace=False):
    return not inplace and dense(x) and _output_requires_grad(x)


def silu(x, inplace=False):
    out = activation(x, ('silu',))
    # Offer an unexecuted SiLU to the Torch multiply fusion. The frontend
    # checks versions and retained hooks before replacing it.
    out._jt_silu_operand = (x, x.var_ptr, x._saved_storage_version(),
                            out.var_ptr, out._saved_storage_version())
    return out


def _softplus_params(beta, threshold):
    try:
        b, t = (unpack('f', pack('f', float(v)))[0] for v in (beta, threshold))
    except (TypeError, ValueError, OverflowError):
        return None
    return (b, t) if b != 0. and isfinite(b) and isfinite(t) else None


def supports_softplus(x, beta=1., threshold=20.):
    return dense(x) and _softplus_params(beta, threshold) is not None


def softplus(x, beta=1., threshold=20.):
    return activation(x, ('softplus', *_softplus_params(beta, threshold)))
