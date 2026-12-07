"""Single-round, low-precision inference GELU on HIP."""
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs

from .pointwise import activation, dense


def supported(x, approximate='none'):
    return (isinstance(x,jt.Var) and approximate == 'tanh'
            and dtype_name(x.dtype) in ('float16','bfloat16')
            and not jt.flags.amp_reg and not _output_requires_grad(x)
            and x._storage_is_contiguous() and x.numel()>0)


_HEADER = r'''
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
namespace jittor {
constexpr unsigned gelu_alignment = 16;
}
'''
_SOURCE = r'''
__device__ __forceinline__ static out0_type gelu_value(in0_type value) {
    const float v = float(value);
    const float z = 0.7978845608028654f * (v + 0.044715f * (v * v * v));
    // Evaluate tanh with a native exp and reciprocal. Round tanh before
    // adding 1, just like the scalar expression (not a sigmoid rewrite).
    // The nonpositive exponent cannot overflow, even for infinite inputs.
    const float e = __expf(-2.0f * fabsf(z));
    const float cdf = copysignf(fmaf(-2.0f * e, __frcp_rn(1.0f + e), 1.0f), z);
    return out0_type((0.5f * v) * (1.0f + cdf));
}

__global__ static void hip_gelu(const in0_type* x, out0_type* y, long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = gelu_value(x[i]);
}

__global__ static void hip_gelu_vector(const in0_type* x, out0_type* y, unsigned n) {
    constexpr unsigned gelu_pack = gelu_alignment / sizeof(in0_type);
    const unsigned stride = gridDim.x * blockDim.x;
    const unsigned start = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned packs = n / gelu_pack;
    for (unsigned i = start; i < packs; i += stride) {
        const uint4 input = reinterpret_cast<const uint4*>(x)[i];
        uint4 output;
        const auto* values = reinterpret_cast<const in0_type*>(&input);
        auto* result = reinterpret_cast<out0_type*>(&output);
        #pragma unroll
        for (unsigned lane = 0; lane < gelu_pack; ++lane) result[lane] = gelu_value(values[lane]);
        reinterpret_cast<uint4*>(y)[i] = output;
    }
    const unsigned tail = packs * gelu_pack;
    if (start < n - tail) y[tail + start] = gelu_value(x[tail + start]);
}

const long long n = in0->num;
const auto addresses = reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(out0_p);
// Large aligned tensors give each block enough packs to amortize vector setup.
if (n >= (1 << 20) && n <= std::numeric_limits<unsigned>::max()
    && (addresses & (gelu_alignment - 1)) == 0) {
    constexpr unsigned threads = 128;
    constexpr unsigned elements_per_block = threads * gelu_alignment / sizeof(in0_type);
    const auto blocks = std::min<long long>((n + elements_per_block - 1) / elements_per_block, 65535);
    hip_gelu_vector<<<blocks, threads>>>(in0_p, out0_p, n);
} else if (n) {
    const auto blocks = std::min<long long>((n + 255) / 256, 65535);
    hip_gelu<<<blocks, 256>>>(in0_p, out0_p, n);
}
CHECK(hipGetLastError()==hipSuccess);
'''


def gelu(x, approximate='none'):
    if not supported(x,approximate):
        return None
    return _stop_grad_outputs(jt.code(x.shape,x.dtype,[x],cuda_header=_HEADER,
        cuda_src=_SOURCE,backend='rocm'))


def supports_training(x, approximate='none'):
    # Inference probes this training provider before its own provider. The
    # grad-mode check is cheap and avoids dtype/layout queries on every
    # inference call. Keep the dense check for grad-enabled inputs.
    return (approximate in ('none', 'tanh') and not jt.flags.no_grad
            and dense(x) and _output_requires_grad(x))


def gelu_training(x, approximate='none'):
    return activation(x, ('gelu_tanh' if approximate == 'tanh' else 'gelu_exact',))
