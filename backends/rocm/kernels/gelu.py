"""Single-round, low-precision inference GELU on HIP."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs

from .pointwise import activation, dense, _GELU_TANH_MATH


def supported(x, approximate='none'):
    from jittor._runtime.amp_context import torch_autocast_active
    return (isinstance(x,jt.Var) and approximate == 'tanh'
            and dtype_name(x.dtype) in ('float16','bfloat16')
            and (not jt.flags.amp_reg or torch_autocast_active()) and not _output_requires_grad(x)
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
_SOURCE = _GELU_TANH_MATH + r'''
__device__ __forceinline__ static out0_type gelu_value(in0_type value) {
    const float v = float(value);
    return out0_type((0.5f * v) * (1.0f + gelu_tanh(v)));
}

__global__ static void __launch_bounds__(256) hip_gelu(const in0_type* x, out0_type* y, long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = gelu_value(x[i]);
    return;
}

__global__ static void __launch_bounds__(256) hip_gelu_vector(
        const in0_type* __restrict__ x, out0_type* __restrict__ y, unsigned n) {
    constexpr unsigned gelu_pack = gelu_alignment / sizeof(in0_type);
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned packs = n / gelu_pack;
    if (i < packs) {
        alignas(16) in0_type values[gelu_pack];
        alignas(16) out0_type result[gelu_pack];
        __builtin_memcpy(values, __builtin_assume_aligned(x + i * gelu_pack, 16), 16);
        #pragma unroll
        for (unsigned lane = 0; lane < gelu_pack; ++lane) result[lane] = gelu_value(values[lane]);
        __builtin_memcpy(__builtin_assume_aligned(y + i * gelu_pack, 16), result, 16);
    } else {
        const unsigned tail = packs * gelu_pack;
        const unsigned lane = i - packs;
        if (lane < n - tail) y[tail + lane] = gelu_value(x[tail + lane]);
    }
    return;
}

const long long n = in0->num;
const auto addresses = reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(out0_p);
// Large aligned tensors give each block enough packs to amortize vector setup.
if (n >= (1 << 20) && n <= std::numeric_limits<unsigned>::max()
    && (addresses & (gelu_alignment - 1)) == 0) {
    constexpr unsigned threads = 256;
    constexpr unsigned lanes = gelu_alignment / sizeof(in0_type);
    // Exactly one pack per thread; only the final partial pack uses scalar lanes.
    // A 32-bit element count needs fewer than 2^22 blocks even with the tail.
    const long long work = n / lanes + n % lanes;
    hip_gelu_vector<<<(work + threads - 1) / threads, threads>>>(in0_p, out0_p, n);
} else if (n) {
    const auto blocks = std::min<long long>((n + 255) / 256, 65535);
    hip_gelu<<<blocks, 256>>>(in0_p, out0_p, n);
}
CHECK(hipGetLastError()==hipSuccess);
'''


@lru_cache(maxsize=1)
def _inference_kernel():
    return jt.compile_code(cuda_header=_HEADER, cuda_src=_SOURCE, backend='rocm')


def gelu(x, approximate='none'):
    if not supported(x, approximate):
        return None
    if jt.code is jt._native_code:
        result = jt.core._rocm_eager_gelu(x, True)
        if result is not None:
            return result
    return _stop_grad_outputs(_inference_kernel()(x.shape, x.dtype, [x]))


def supports_training(x, approximate='none'):
    # Inference probes this training provider before its own provider. The
    # grad-mode check is cheap and avoids dtype/layout queries on every
    # inference call. Keep the dense check for grad-enabled inputs.
    return (approximate in ('none', 'tanh') and not jt.flags.no_grad
            and dense(x) and _output_requires_grad(x))


def gelu_training(x, approximate='none'):
    return activation(x, ('gelu_tanh' if approximate == 'tanh' else 'gelu_exact',))
