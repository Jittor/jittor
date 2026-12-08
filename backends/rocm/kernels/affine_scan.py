"""FP32 inclusive scan for ordered affine composition on ROCm."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


_HEADER = r'''
#include <hip/hip_runtime.h>
namespace jittor {

__device__ static void compose_affine_prefix(float* scale, float* bias, int dst, int src) {
    const float right_scale = scale[dst];
    scale[dst] = __fmul_rn(scale[src], right_scale);
    bias[dst] = __fadd_rn(__fmul_rn(right_scale, bias[src]), bias[dst]);
}

template<unsigned affine_lanes, unsigned pack = 1>
__global__ __launch_bounds__(256) static void affine_prefix_rows(const float* in_scale, const float* in_bias,
    float* out_scale, float* out_bias, unsigned rows, unsigned length, unsigned inner) {
    extern __shared__ __align__(16) float storage[];
    const unsigned tile_size = length * affine_lanes;
    float* scale = storage;
    float* bias = storage + tile_size;
    for (unsigned i = threadIdx.x * pack; i < tile_size; i += blockDim.x * pack) {
        const unsigned lane = i % affine_lanes;
        const unsigned time = i / affine_lanes;
        const unsigned row = blockIdx.x * affine_lanes + lane;
        if (row < rows) {
            const unsigned pos = (row / inner * length + time) * inner + row % inner;
            if constexpr (pack == 4) {
                *reinterpret_cast<float4*>(scale + i) = *reinterpret_cast<const float4*>(in_scale + pos);
                *reinterpret_cast<float4*>(bias + i) = *reinterpret_cast<const float4*>(in_bias + pos);
            } else {
                scale[i] = in_scale[pos];
                bias[i] = in_bias[pos];
            }
        } else {
            #pragma unroll
            for (unsigned j = 0; j < pack; ++j) {
                scale[i + j] = 1.0f;
                bias[i + j] = 0.0f;
            }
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
    // No destination exists until the third branch. Starting there
    // avoids full workgroup barriers that would not publish any updates.
    while (half > 1 && length / half < 3) half /= 2;
    for (; half > 0; half /= 2) {
        unsigned branches = length / half;
        unsigned active = (branches - 1) / 2 * affine_lanes;
        for (unsigned i = threadIdx.x; i < active; i += blockDim.x) {
            const unsigned dst = ((2 * (i / affine_lanes + 1) + 1) * half - 1) * affine_lanes + i % affine_lanes;
            compose_affine_prefix(scale, bias, dst, dst - half * affine_lanes);
        }
        __syncthreads();
    }
    for (unsigned i = threadIdx.x * pack; i < tile_size; i += blockDim.x * pack) {
        const unsigned lane = i % affine_lanes;
        const unsigned time = i / affine_lanes;
        const unsigned row = blockIdx.x * affine_lanes + lane;
        if (row < rows) {
            const unsigned pos = (row / inner * length + time) * inner + row % inner;
            if constexpr (pack == 4) {
                *reinterpret_cast<float4*>(out_scale + pos) = *reinterpret_cast<const float4*>(scale + i);
                *reinterpret_cast<float4*>(out_bias + pos) = *reinterpret_cast<const float4*>(bias + i);
            } else {
                out_scale[pos] = scale[i];
                out_bias[pos] = bias[i];
            }
        }
    }
    return;
}
}
'''


@lru_cache(maxsize=16)
def _source(dim, narrow_tile):
    return f'''
const unsigned length = in0->shape[{dim}];
unsigned inner = 1;
for (unsigned i = {dim}+1; i < in0->shape.size(); ++i)
    inner *= in0->shape[i];
const unsigned rows = in0->num / length;
// Narrower row tiles for medium-length scans reduce LDS per block
// while aligning each tile with the contiguous inner dimension.
if ({'true' if narrow_tile else 'false'} && length > 32 && length <= 64 && inner % 16 == 0 && rows >= 4096) {{
    const auto addresses = reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)
        | reinterpret_cast<uintptr_t>(out0_p) | reinterpret_cast<uintptr_t>(out1_p);
    if ((addresses & 15) == 0)
        affine_prefix_rows<16, 4><<<(rows+15)/16, 256, 2 * 16 * length * sizeof(float)>>>(
            in0_p, in1_p, out0_p, out1_p, rows, length, inner);
    else
        affine_prefix_rows<16><<<(rows+15)/16, 256, 2 * 16 * length * sizeof(float)>>>(
            in0_p, in1_p, out0_p, out1_p, rows, length, inner);
}} else {{
    affine_prefix_rows<32><<<(rows+31)/32, 256, 2 * 32 * length * sizeof(float)>>>(
        in0_p, in1_p, out0_p, out1_p, rows, length, inner);
}}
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
    from .triton_causal import _device_arch
    outputs = jt.code([scale.shape, bias.shape], [scale.dtype, bias.dtype],
                      [scale, bias], backend='rocm', cuda_header=_HEADER,
                      cuda_src=_source(dim, _device_arch(device) == 'gfx928'))
    return tuple(_stop_grad_outputs(outputs))
