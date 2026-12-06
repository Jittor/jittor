"""Native HIP inference softmax with FP32 accumulation."""

from functools import lru_cache
from math import prod

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


def supported(x, log=False, zero_all_neg_inf=False, dim=-1):
    if not isinstance(x, jt.Var) or not x.ndim or not isinstance(dim, int):
        return False
    if log or zero_all_neg_inf:
        return False
    dtype = dtype_name(x.dtype)
    if dtype not in ('float32', 'float16', 'bfloat16') or jt.flags.amp_reg or _output_requires_grad(x):
        return False
    if dim < 0:
        dim += x.ndim
    if dim != x.ndim - 1:
        # The last-axis kernel maps waves across the reduction dimension.
        # Instead map independent trailing elements to adjacent lanes for a
        # short interior axis with enough coalesced output parallelism.
        return (dtype == 'float32' and 0 <= dim < x.ndim - 1
                and 2 <= x.shape[dim] <= 32 and prod(x.shape[dim + 1:]) >= 32
                and (1 << 17) <= x.numel() <= 2147483647
                and x._storage_is_contiguous() and not x._storage_offset())
    width = x.shape[-1]
    return 0 < width <= 8192 and 0 <= x.numel() // width <= 2147483647


# HIP supports 32-lane shuffle subgroups on both wave32 and wave64 devices.
_HEADER = r'''
#include <hip/hip_runtime.h>
__device__ static float hip_softmax_group_max(float value) {
    for (int offset=16; offset; offset>>=1)
        value=fmaxf(value,__shfl_down(value,offset,32));
    return value;
}
__device__ static float hip_softmax_group_sum(float value) {
    for (int offset=16; offset; offset>>=1)
        value+=__shfl_down(value,offset,32);
    return value;
}
'''


@lru_cache(maxsize=128)
def _small_source(items):
    # Eight independent short rows per block avoid a block-wide reduction.
    return r'''
 __global__ static void hip_softmax_small(const in0_type* x,out0_type* y,int width,long long rows) {
    const int lane=threadIdx.x%%32;
    const long long row=(long long)blockIdx.x*8+threadIdx.x/32;
    if(row>=rows)return;
    const long long base=row*width;
    float values[%(items)d];
    float maxval=-INFINITY;
    #pragma unroll
    for(int i=0;i<%(items)d;i++) {
        const int col=lane+i*32;
        float v=col<width?float(x[base+col]):-INFINITY;
        values[i]=v;maxval=fmaxf(maxval,v);
    }
    const float maximum=__shfl(hip_softmax_group_max(maxval),0,32);
    float total=0.f;
    #pragma unroll
    for(int i=0;i<%(items)d;i++) {values[i]=expf(values[i]-maximum);total+=values[i];}
    const float denom=__shfl(hip_softmax_group_sum(total),0,32);
    #pragma unroll
    for(int i=0;i<%(items)d;i++) {
        const int col=lane+i*32;
        if(col<width)y[base+col]=out0_type(values[i]/denom);
    }
 }
 const int width=in0->shape[in0->shape.size()-1];
 const long long rows=in0->num/width;
 if(rows) {hip_softmax_small<<<(rows+7)/8,256>>>(in0_p,out0_p,width,rows);CHECK(hipGetLastError()==hipSuccess);}
 ''' % {'items': items}


@lru_cache(maxsize=128)
def _source(items, kernel_only=False):
    # Long rows use all 256 threads and reduce each 32-lane subgroup first.
    kernel = r'''
 __global__ static void hip_softmax(const in0_type* x,out0_type* y,int width) {
    const long long base=(long long)blockIdx.x*width;
    const int tid=threadIdx.x,lane=tid%%32,group=tid/32;
    __shared__ float maxima[8],sums[8];
    float values[%(items)d];
    float maxval=-INFINITY;
    #pragma unroll
    for(int i=0;i<%(items)d;i++) {
        const int col=tid+i*256;
        float v=col<width?float(x[base+col]):-INFINITY;
        values[i]=v;maxval=fmaxf(maxval,v);
    }
    maxval=hip_softmax_group_max(maxval);
    if(lane==0)maxima[group]=maxval;
    __syncthreads();
    if(group==0) {
        float m=hip_softmax_group_max(lane<8?maxima[lane]:-INFINITY);
        if(lane==0)maxima[0]=m;
    }
    __syncthreads();
    const float maximum=maxima[0];
    float total=0.f;
    #pragma unroll
    for(int i=0;i<%(items)d;i++) {values[i]=expf(values[i]-maximum);total+=values[i];}
    total=hip_softmax_group_sum(total);
    if(lane==0)sums[group]=total;
    __syncthreads();
    if(group==0) {
        float s=hip_softmax_group_sum(lane<8?sums[lane]:0.f);
        if(lane==0)sums[0]=s;
    }
    __syncthreads();
    const float denom=sums[0];
    #pragma unroll
    for(int i=0;i<%(items)d;i++) {
        const int col=tid+i*256;
        if(col<width)y[base+col]=out0_type(values[i]/denom);
    }
 }
 ''' % {'items': items}
    if kernel_only:
        return kernel
    return kernel + r'''
 const int width=in0->shape[in0->shape.size()-1];
 const long long rows=in0->num/width;
 if(rows) {hip_softmax<<<rows,256>>>(in0_p,out0_p,width);CHECK(hipGetLastError()==hipSuccess);}
 '''


_WIDE_HEADER = _HEADER + r'''
#include <cstdint>
namespace jittor {
template<class T> struct alignas(4) HipSoftmaxPair { T values[2]; };
}
'''


@lru_cache(maxsize=32)
def _wide_source(pairs_per_thread, threads):
    scalar_source = _source(pairs_per_thread * threads // 128, kernel_only=True)
    vector_source = r'''
 __global__ static void hip_softmax_wide(const in0_type* x, out0_type* y, int width) {
    constexpr int threads = %(threads)d;
    constexpr int groups = threads / 32;
    constexpr int pairs = %(pairs)d;
    using Pair = HipSoftmaxPair<in0_type>;
    const long long base = (long long)blockIdx.x * (width / 2);
    const auto* input = reinterpret_cast<const Pair*>(x) + base;
    auto* output = reinterpret_cast<Pair*>(y) + base;
    const int tid = threadIdx.x, lane = tid %% 32, group = tid / 32;
    __shared__ float maxima[groups], sums[groups];
    float values[pairs][2];
    float maximum = -INFINITY;
    #pragma unroll
    for (int i = 0; i < pairs; ++i) {
        const Pair item = input[i * threads + tid];
        values[i][0] = float(item.values[0]);
        values[i][1] = float(item.values[1]);
        maximum = fmaxf(maximum, fmaxf(values[i][0], values[i][1]));
    }
    maximum = hip_softmax_group_max(maximum);
    if (lane == 0) maxima[group] = maximum;
    __syncthreads();
    // Every group reads the small array of partial reductions. A second
    // block barrier for broadcasting a leader's reduction is unnecessary.
    maximum = maxima[0];
    #pragma unroll
    for (int i = 1; i < groups; ++i) maximum = fmaxf(maximum, maxima[i]);
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < pairs; ++i) {
        values[i][0] = expf(values[i][0] - maximum);
        values[i][1] = expf(values[i][1] - maximum);
        sum += values[i][0];
        sum += values[i][1];
    }
    sum = hip_softmax_group_sum(sum);
    if (lane == 0) sums[group] = sum;
    __syncthreads();
    sum = sums[0];
    #pragma unroll
    for (int i = 1; i < groups; ++i) sum += sums[i];
    const float inverse = 1.f / sum;
    #pragma unroll
    for (int i = 0; i < pairs; ++i) {
        output[i * threads + tid] = Pair{{out0_type(values[i][0] * inverse),
                                         out0_type(values[i][1] * inverse)}};
    }
 }
 const int width=in0->shape[in0->shape.size()-1];
 const long long rows=in0->num/width;
 if (rows) {
     const auto addresses = reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(out0_p);
     if ((addresses & 3) == 0 && width == 2 * %(threads)d * %(pairs)d)
         hip_softmax_wide<<<rows, %(threads)d>>>(in0_p, out0_p, width);
     else
         hip_softmax<<<rows, 256>>>(in0_p, out0_p, width);
     CHECK(hipGetLastError() == hipSuccess);
 }
 ''' % dict(pairs=pairs_per_thread, threads=threads)
    return scalar_source + vector_source


@lru_cache(maxsize=128)
def _interior_source(axis, width):
    return r'''
__global__ static void hip_spatial_softmax_infer(const float* x,float* y,unsigned rows,unsigned inner) {
    constexpr int width = %(width)d;
    const unsigned n = rows*inner;
    for(unsigned u=blockIdx.x*blockDim.x+threadIdx.x;u<n;u+=gridDim.x*blockDim.x){
        const unsigned base=u/inner*inner*width+u%%inner;
        float z[width], maximum=-INFINITY;
        #pragma unroll
        for(int k=0;k<width;k++){z[k]=x[base+k*inner];maximum=fmaxf(maximum,z[k]);}
        float sum=0.f;
        #pragma unroll
        for(int k=0;k<width;k++){z[k]=expf(z[k]-maximum);sum+=z[k];}
        #pragma unroll
        for(int k=0;k<width;k++) y[base+k*inner]=z[k]/sum;
    }
}
unsigned inner=1;
for(int i=%(axis)d+1;i<in0->shape.size();++i)inner*=in0->shape[i];
const unsigned rows=in0->num/(inner*%(width)d);
const unsigned lanes=rows*inner;
hip_spatial_softmax_infer<<<std::min(4096u,(lanes+255)/256),256>>>(in0_p,out0_p,rows,inner);
CHECK(hipGetLastError()==hipSuccess);
''' % dict(axis=axis,width=width)


def softmax(x, log=False, zero_all_neg_inf=False, dim=-1):
    if not supported(x, log=log, zero_all_neg_inf=zero_all_neg_inf, dim=dim):
        return None
    if dim < 0:
        dim += x.ndim
    if dim != x.ndim - 1:
        return _stop_grad_outputs(jt.code(x.shape, x.dtype, [x], cuda_header=_HEADER,
                                         cuda_src=_interior_source(dim, int(x.shape[dim])),
                                         backend='rocm'))
    width = int(x.shape[-1])
    threads = 128 if width <= 2048 else 256
    if (width >= 2048 and width % (2 * threads) == 0 and x.numel() // width >= 256
            and dtype_name(x.dtype) in ('float16', 'bfloat16') and x._storage_is_contiguous()):
        source = _wide_source(width // (2 * threads), threads)
        header = _WIDE_HEADER
    else:
        source = (_small_source((width + 31) // 32) if width <= 256
                  else _source((width + 255) // 256))
        header = _HEADER
    return _stop_grad_outputs(jt.code(x.shape, x.dtype, [x], cuda_header=header, cuda_src=source))
