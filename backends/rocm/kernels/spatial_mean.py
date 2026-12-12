"""Dense narrow NCHW spatial mean, with FP32 accumulation on HIP."""

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


def supported(x, keepdim=False):
    if (not isinstance(x, jt.Var) or x.ndim != 4 or jt.flags.amp_reg
            or dtype_name(x.dtype) not in ('float16', 'bfloat16')
            or _output_requires_grad(x) or not x._storage_is_contiguous()):
        return False
    n, c, h, w = x.shape
    return (min(n, c, h, w) > 0 and n * c >= 16 and 32 <= h * w <= 16384
            and x.numel() <= 2147483647)


# Logical groups of 32 work on wave32 and wave64 devices. Short rows share a
# block, while a full block folds each larger row. Every lane participates in
# the subgroup shuffle (also in the partial last block).
_SOURCE = r'''
__global__ __launch_bounds__(256) static void spatial_mean_wave(const in0_type* x, out0_type* y,
        int rows, int width, float rcount) {
    const int lane=threadIdx.x%32, group=threadIdx.x/32;
    const int row=blockIdx.x*8+group;
    float v=0.f;
    if (row<rows) {
        for (int i=lane; i<width; i+=32) v+=float(x[row*width+i])*rcount;
    }
    for (int offset=16; offset; offset>>=1) v+=__shfl_down(v,offset,32);
    if (lane==0 && row<rows) y[row]=out0_type(v);
    return;
}
__global__ __launch_bounds__(256) static void spatial_mean_block(const in0_type* x, out0_type* y,
        int width, float rcount) {
    const int row=blockIdx.x, tid=threadIdx.x, lane=tid%32, group=tid/32;
    float v=0.f;
    for (int i=tid; i<width; i+=256) v+=float(x[row*width+i])*rcount;
    for (int offset=16; offset; offset>>=1) v+=__shfl_down(v,offset,32);
    __shared__ float sums[8];
    if (lane==0) sums[group]=v;
    __syncthreads();
    if (tid==0) y[row]=out0_type(((sums[0]+sums[1])+(sums[2]+sums[3]))
        +((sums[4]+sums[5])+(sums[6]+sums[7])));
    return;
}
const int rows=in0->shape[0]*in0->shape[1], width=in0->shape[2]*in0->shape[3];
// Generic mean accumulates pre-scaled FP32 elements. Keep this order: a
// sum-then-divide can overflow on finite BF16 inputs near FLT_MAX.
const float rcount=float(1.0/width);
if (width<=256) spatial_mean_wave<<<(rows+7)/8,256>>>(in0_p,out0_p,rows,width,rcount);
else spatial_mean_block<<<rows,256>>>(in0_p,out0_p,width,rcount);
CHECK(hipGetLastError()==hipSuccess);
'''


def spatial_mean(x, keepdim=False):
    n, c, _, _ = x.shape
    shape = (n, c, 1, 1) if keepdim else (n, c)
    # The existing non-AMP narrow mean accumulates in FP32 and casts back to
    # its input dtype. Do that once, at the final store, not in a second op.
    return _stop_grad_outputs(jt.code(shape, x.dtype, [x],
        cuda_header='#include <hip/hip_runtime.h>', cuda_src=_SOURCE))
