"""FP32 inclusive scan for ordered affine composition on ROCm."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


_HEADER = r'''
#include <hip/hip_runtime.h>
namespace jittor {
constexpr int affine_lanes = 32;

__device__ static void compose_affine_prefix(float* scale, float* bias, int dst, int src) {
    const float right_scale = scale[dst];
    scale[dst] = __fmul_rn(scale[src], right_scale);
    bias[dst] = __fadd_rn(__fmul_rn(right_scale, bias[src]), bias[dst]);
}

__global__ static void affine_prefix_rows(const float* in_scale, const float* in_bias,
    float* out_scale, float* out_bias, unsigned rows, unsigned length, unsigned inner) {
    extern __shared__ float storage[];
    const unsigned tile_size = length * affine_lanes;
    float* scale = storage;
    float* bias = storage + tile_size;
    for (unsigned i = threadIdx.x; i < tile_size; i += blockDim.x) {
        const unsigned lane = i % affine_lanes;
        const unsigned time = i / affine_lanes;
        const unsigned row = blockIdx.x * affine_lanes + lane;
        if (row < rows) {
            const unsigned pos = (row / inner * length + time) * inner + row % inner;
            scale[i] = in_scale[pos];
            bias[i] = in_bias[pos];
        } else {
            scale[i] = 1.0f;
            bias[i] = 0.0f;
        }
    }
    __syncthreads();

    // Form adjacent pair aggregates and then fill the intervening prefixes.
    // Each level uses the same group ordering as the tensor prefix tree.
    unsigned half = 1;
    for (; half * 2 <= length; half *= 2) {
        unsigned active = length / (half * 2) * affine_lanes;
        for (unsigned i = threadIdx.x; i < active; i += blockDim.x) {
            const unsigned dst = ((i / affine_lanes + 1) * 2 * half - 1) * affine_lanes + i % affine_lanes;
            compose_affine_prefix(scale, bias, dst, dst - half * affine_lanes);
        }
        __syncthreads();
    }
    for (; half > 0; half /= 2) {
        unsigned branches = length / half;
        unsigned active = (branches - 1) / 2 * affine_lanes;
        for (unsigned i = threadIdx.x; i < active; i += blockDim.x) {
            const unsigned dst = ((2 * (i / affine_lanes + 1) + 1) * half - 1) * affine_lanes + i % affine_lanes;
            compose_affine_prefix(scale, bias, dst, dst - half * affine_lanes);
        }
        __syncthreads();
    }
    for (unsigned i = threadIdx.x; i < tile_size; i += blockDim.x) {
        const unsigned lane = i % affine_lanes;
        const unsigned time = i / affine_lanes;
        const unsigned row = blockIdx.x * affine_lanes + lane;
        if (row < rows) {
            const unsigned pos = (row / inner * length + time) * inner + row % inner;
            out_scale[pos] = scale[i];
            out_bias[pos] = bias[i];
        }
    }
}
}
'''


@lru_cache(maxsize=16)
def _source(dim):
    return f'''
const unsigned length = in0->shape[{dim}];
unsigned inner = 1;
for (unsigned i = {dim}+1; i < in0->shape.size(); ++i)
    inner *= in0->shape[i];
const unsigned rows = in0->num / length;
const unsigned blocks = (rows + affine_lanes - 1) / affine_lanes;
affine_prefix_rows<<<blocks, 256, 2 * affine_lanes * length * sizeof(float)>>>(
    in0_p, in1_p, out0_p, out1_p, rows, length, inner);
CHECK(hipGetLastError() == hipSuccess);
'''



def affine_scan(scale, bias, dim):
    if (jt.flags.amp_reg or not jt.compiler.has_rocm
            or scale.shape != bias.shape
            or dtype_name(scale.dtype) != 'float32' or bias.dtype != scale.dtype
            or not 0 <= dim < scale.ndim or not 2 <= scale.shape[dim] <= 128
            or not 0 < scale.numel() <= 2147483647
            or not scale._storage_is_contiguous() or not bias._storage_is_contiguous()
            or scale._storage_offset() or bias._storage_offset()
            or _output_requires_grad(scale, bias)):
        return None
    backend, device = jt.core.dispatch_context([scale, bias])
    if backend != 'rocm' or device != jt.current_device():
        return None
    outputs = jt.code([scale.shape, bias.shape], [scale.dtype, bias.dtype],
                      [scale, bias], backend='rocm', cuda_header=_HEADER, cuda_src=_source(dim))
    return tuple(_stop_grad_outputs(outputs))
