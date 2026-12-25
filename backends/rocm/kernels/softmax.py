"""Native HIP row softmax with FP32 accumulation."""

from functools import lru_cache
from math import prod

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.amp_context import torch_autocast_active
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


def supported(x, log=False, zero_all_neg_inf=False, dim=-1):
    if not isinstance(x, jt.Var) or not x.ndim or not isinstance(dim, int):
        return False
    if log:
        return False
    dtype = dtype_name(x.dtype)
    if dtype not in ('float32', 'float16', 'bfloat16') or (jt.flags.amp_reg and not torch_autocast_active()):
        return False
    if dim < 0:
        dim += x.ndim
    if dim != x.ndim - 1:
        # The last-axis kernel maps waves across the reduction dimension.
        # Instead map independent trailing elements to adjacent lanes for a
        # short interior axis with enough coalesced output parallelism.
        return (not zero_all_neg_inf and not _output_requires_grad(x)
                and dtype == 'float32' and 0 <= dim < x.ndim - 1
                and 2 <= x.shape[dim] <= 32 and prod(x.shape[dim + 1:]) >= 32
                and (1 << 17) <= x.numel() <= 2147483647
                and x._storage_is_contiguous() and not x._storage_offset())
    width = x.shape[-1]
    return 0 < width <= 2147483647 and 0 <= x.numel() // width <= 2147483647


# HIP supports 32-lane shuffle subgroups on both wave32 and wave64 devices.
_HEADER = r'''
#include <hip/hip_runtime.h>
// Using a zero shift for a row with maximum -inf makes all -inf
// entries exponentiate to zero. NaNs still propagate through the sum
// (fmaxf alone ignores NaNs), including rows with only NaN and -inf.
__device__ static float hip_softmax_shift(float maximum, bool zero_neg_inf) {
    return zero_neg_inf && maximum == -INFINITY ? 0.f : maximum;
}
__device__ static float hip_softmax_inverse(float sum, bool zero_neg_inf) {
    return zero_neg_inf && sum == 0.f ? 0.f : __frcp_rn(sum);
}
__device__ static float hip_softmax_group_max(float value, int group=32) {
    for (int offset=group/2; offset; offset>>=1)
        value=fmaxf(value,__shfl_down(value,offset,group));
    return value;
}
__device__ static float hip_softmax_group_sum(float value, int group=32) {
    for (int offset=group/2; offset; offset>>=1)
        value+=__shfl_down(value,offset,group);
    return value;
}
'''


@lru_cache(maxsize=128)
def _small_source(items, zero_all_neg_inf=False):
    # A full hardware wave reduces the shuffle and register pressure of
    # medium rows on wave64; keep logical half waves for very short rows.
    return r'''
 __global__ __launch_bounds__(256) static void hip_softmax_small(const in0_type* x,out0_type* y,int width,long long rows) {
    const int group=%(items)d>=4?warpSize:32;
    const int per_thread=(%(items)d*32+group-1)/group;
    const int lane=threadIdx.x%%group;
    const long long row=(long long)blockIdx.x*(256/group)+threadIdx.x/group;
    if(row>=rows)return;
    const long long base=row*width;
    float values[%(items)d];
    float maxval=-INFINITY;
    #pragma unroll
    for(int i=0;i<per_thread;i++) {
        const int col=lane+i*group;
        float v=col<width?float(x[base+col]):-INFINITY;
        values[i]=v;maxval=fmaxf(maxval,v);
    }
    const float maximum=hip_softmax_shift(__shfl(hip_softmax_group_max(maxval,group),0,group), %(zero)d);
    float total=0.f;
    #pragma unroll
    for(int i=0;i<per_thread;i++) {values[i]=expf(values[i]-maximum);total+=values[i];}
    const float inverse=hip_softmax_inverse(__shfl(hip_softmax_group_sum(total,group),0,group), %(zero)d);
    #pragma unroll
    for(int i=0;i<per_thread;i++) {
        const int col=lane+i*group;
        if(col<width)y[base+col]=out0_type(values[i]*inverse);
    }
    return;
 }
 const int width=in0->shape[in0->shape.size()-1];
 const long long rows=in0->num/width;
 // On wave32 this conservatively overlaunches; out-of-range rows exit.
 constexpr int rows_per_block=%(items)d>=4?4:8;
 if(rows) {hip_softmax_small<<<(rows+rows_per_block-1)/rows_per_block,256>>>(in0_p,out0_p,width,rows);CHECK(hipGetLastError()==hipSuccess);}
 ''' % {'items': items, 'zero': int(zero_all_neg_inf)}


@lru_cache(maxsize=128)
def _source(items, kernel_only=False, zero_all_neg_inf=False):
    # Long rows use all 256 threads and reduce each 32-lane subgroup first.
    kernel = r'''
 __global__ __launch_bounds__(256) static void hip_softmax(const in0_type* x,out0_type* y,int width) {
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
    const float maximum=hip_softmax_shift(maxima[0], %(zero)d);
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
    const float inverse=hip_softmax_inverse(sums[0], %(zero)d);
    #pragma unroll
    for(int i=0;i<%(items)d;i++) {
        const int col=tid+i*256;
        if(col<width)y[base+col]=out0_type(values[i]*inverse);
    }
    return;
 }
 ''' % {'items': items, 'zero': int(zero_all_neg_inf)}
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
template<class T, int N> struct alignas(N*sizeof(T)) HipSoftmaxPack { T values[N]; };
}
'''


@lru_cache(maxsize=32)
def _wide_source(packs_per_thread, threads, pack_size, zero_all_neg_inf=False):
    scalar_source = _source((packs_per_thread * threads * pack_size + 255) // 256, kernel_only=True,
                            zero_all_neg_inf=zero_all_neg_inf)
    vector_source = r'''
 __global__ __launch_bounds__(%(threads)d) static void hip_softmax_wide(const in0_type* x, out0_type* y, int width) {
    constexpr int threads = %(threads)d;
    const int wave = warpSize, groups = threads / wave;
    constexpr int packs = %(packs)d;
    constexpr int pack_size = %(pack_size)d;
    using Pack = HipSoftmaxPack<in0_type, pack_size>;
    const long long base = (long long)blockIdx.x * (width / pack_size);
    const auto* input = reinterpret_cast<const Pack*>(x) + base;
    auto* output = reinterpret_cast<Pack*>(y) + base;
    const int tid = threadIdx.x, lane = tid %% wave, group = tid / wave;
    __shared__ float maxima[threads / 32], sums[threads / 32];
    float values[packs][pack_size];
    float maximum = -INFINITY;
    #pragma unroll
    for (int i = 0; i < packs; ++i) {
        const Pack item = input[i * threads + tid];
        #pragma unroll
        for (int k = 0; k < pack_size; ++k) {
            values[i][k] = float(item.values[k]);
            maximum = fmaxf(maximum, values[i][k]);
        }
    }
    for (int d = wave / 2; d; d >>= 1)
        maximum = fmaxf(maximum, __shfl_down(maximum, d, wave));
    if (lane == 0) maxima[group] = maximum;
    __syncthreads();
    // Every group reads the small array of partial reductions. A second
    // block barrier for broadcasting a leader's reduction is unnecessary.
    maximum = maxima[0];
    #pragma unroll
    for (int i = 1; i < groups; ++i) maximum = fmaxf(maximum, maxima[i]);
    maximum = hip_softmax_shift(maximum, %(zero)d);
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < packs; ++i) {
        #pragma unroll
        for (int k = 0; k < pack_size; ++k) {
            values[i][k] = expf(values[i][k] - maximum);
            sum += values[i][k];
        }
    }
    for (int d = wave / 2; d; d >>= 1)
        sum += __shfl_down(sum, d, wave);
    if (lane == 0) sums[group] = sum;
    __syncthreads();
    sum = sums[0];
    #pragma unroll
    for (int i = 1; i < groups; ++i) sum += sums[i];
    const float inverse = hip_softmax_inverse(sum, %(zero)d);
    #pragma unroll
    for (int i = 0; i < packs; ++i) {
        Pack result;
        #pragma unroll
        for (int k = 0; k < pack_size; ++k) result.values[k] = out0_type(values[i][k] * inverse);
        output[i * threads + tid] = result;
    }
    return;
 }
 const int width=in0->shape[in0->shape.size()-1];
 const long long rows=in0->num/width;
 if (rows) {
     const auto addresses = reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(out0_p);
     if ((addresses & (%(pack_size)d * sizeof(in0_type) - 1)) == 0
         && width == %(pack_size)d * %(threads)d * %(packs)d)
         hip_softmax_wide<<<rows, %(threads)d>>>(in0_p, out0_p, width);
     else
         hip_softmax<<<rows, 256>>>(in0_p, out0_p, width);
     CHECK(hipGetLastError() == hipSuccess);
 }
 ''' % dict(packs=packs_per_thread, threads=threads, pack_size=pack_size, zero=int(zero_all_neg_inf))
    return scalar_source + vector_source


@lru_cache(maxsize=128)
def _interior_source(axis, width):
    return r'''
__global__ __launch_bounds__(256) static void hip_spatial_softmax_infer(const float* x,float* y,unsigned rows,unsigned inner) {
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
        const float inverse=__frcp_rn(sum);
        #pragma unroll
        for(int k=0;k<width;k++) y[base+k*inner]=z[k]*inverse;
    }
    return;
}
unsigned inner=1;
for(int i=%(axis)d+1;i<in0->shape.size();++i)inner*=in0->shape[i];
const unsigned rows=in0->num/(inner*%(width)d);
const unsigned lanes=rows*inner;
hip_spatial_softmax_infer<<<std::min(4096u,(lanes+255)/256),256>>>(in0_p,out0_p,rows,inner);
CHECK(hipGetLastError()==hipSuccess);
''' % dict(axis=axis,width=width)


def _forward(x, zero_all_neg_inf):
    width = int(x.shape[-1])
    threads = 128 if width <= 2048 else 256
    if width > 8192:
        source, header = _streaming_source(zero_all_neg_inf), _HEADER
    elif (width >= 512 and width % (2 * threads) == 0 and x.numel() // width >= 256
            and x._storage_is_contiguous()):
        # Use a full 16-byte transaction where the row tiles evenly; narrower
        # packs retain coalescing for widths not divisible by the full tile.
        preferred = 4 if dtype_name(x.dtype) == 'float32' else 8
        pack_size = preferred if width % (preferred * threads) == 0 else 2
        source = _wide_source(width // (pack_size * threads), threads, pack_size, zero_all_neg_inf)
        header = _WIDE_HEADER
    else:
        source = (_small_source((width + 31) // 32, zero_all_neg_inf) if width <= 256
                  else _source((width + 255) // 256, zero_all_neg_inf=zero_all_neg_inf))
        header = _HEADER
    return jt.code(x.shape, x.dtype, [x], cuda_header=header, cuda_src=source, backend='rocm')


@lru_cache(maxsize=2)
def _streaming_source(zero_all_neg_inf):
    # Avoid growing the per-thread register allocation with the width.
    return r'''
__global__ __launch_bounds__(256) static void hip_softmax_stream(const in0_type* x, out0_type* y, int width) {
    const long long base = (long long)blockIdx.x * width;
    const int tid=threadIdx.x, lane=tid%32, group=tid/32;
    __shared__ float maxima[8], sums[8];
    float maximum=-INFINITY;
    for(long long col=tid; col<width; col+=256)
        maximum=fmaxf(maximum,float(x[base+col]));
    maximum=hip_softmax_group_max(maximum);
    if(lane==0) maxima[group]=maximum;
    __syncthreads();
    maximum=maxima[0];
    #pragma unroll
    for(int i=1;i<8;++i) maximum=fmaxf(maximum,maxima[i]);
    maximum=hip_softmax_shift(maximum, @ZERO@);
    float total=0.f;
    for(long long col=tid; col<width; col+=256)
        total+=expf(float(x[base+col])-maximum);
    total=hip_softmax_group_sum(total);
    if(lane==0) sums[group]=total;
    __syncthreads();
    total=sums[0];
    #pragma unroll
    for(int i=1;i<8;++i) total+=sums[i];
    const float inverse=hip_softmax_inverse(total,@ZERO@);
    for(long long col=tid; col<width; col+=256)
        y[base+col]=out0_type(expf(float(x[base+col])-maximum)*inverse);
    return;
}
const int width=in0->shape[in0->shape.size()-1];
const long long rows=in0->num/width;
if(rows) {hip_softmax_stream<<<rows,256>>>(in0_p,out0_p,width);CHECK(hipGetLastError()==hipSuccess);}
'''.replace('@ZERO@', str(int(zero_all_neg_inf)))


@lru_cache(maxsize=8)
def _backward_source_bucket(bucket):
    # Bucket by wave/block geometry only and read `width` at runtime so
    # variable-length batches do not recompile a kernel per exact width.
    small = bucket < 2
    group = (32 if bucket == 0 else 'warpSize') if small else 256
    return r'''
__global__ __launch_bounds__(256) static void hip_softmax_grad(const in0_type* y, const in1_type* dy,
                                                             out0_type* dx,int width,long long rows) {
    const int group=@GROUP@, lane=threadIdx.x%group;
    const long long row=(long long)blockIdx.x*(256/group)+threadIdx.x/group;
    if(row>=rows)return;
    const long long base=row*width;
    float sum=0.f;
    for(long long col=lane;col<width;col+=group)
        sum+=float(y[base+col])*float(dy[base+col]);
    @REDUCE@
    for(long long col=lane;col<width;col+=group)
        dx[base+col]=out0_type(float(y[base+col])*(float(dy[base+col])-sum));
    return;
}
const int width=in0->shape[in0->shape.size()-1];
const long long rows=in0->num/width;
if(rows) {hip_softmax_grad<<<(rows+@ROWS@-1)/@ROWS@,256>>>(in0_p,in1_p,out0_p,width,rows);CHECK(hipGetLastError()==hipSuccess);}
'''.replace('@GROUP@', str(group)).replace('@ROWS@', str(8 if group == 32 else 4 if small else 1)).replace('@REDUCE@',
        'sum=__shfl(hip_softmax_group_sum(sum,group),0,group);' if small else r'''
    __shared__ float partial[8];
    int wave=warpSize, sublane=lane%wave;
    sum=hip_softmax_group_sum(sum,wave);
    if(sublane==0) partial[lane/wave]=sum;
    __syncthreads();
    sum=partial[0];
    #pragma unroll
    for(int i=1;i<256/wave;++i) sum+=partial[i];
''')


def _backward_source(width):
    bucket = 0 if width <= 96 else (1 if width <= 256 else 2)
    return _backward_source_bucket(bucket)


class _SoftmaxGradient(jt.Function):
    def execute(self, x, y, dy, zero_all_neg_inf):
        self.saved = x, dy, zero_all_neg_inf
        return jt.code(y.shape, y.dtype, [y, dy], cuda_header=_HEADER,
                       cuda_src=_backward_source(int(y.shape[-1])), backend='rocm')

    def grad(self, seed):
        x, dy, zero_all_neg_inf = self.saved
        # Recompute a differentiable probability for higher derivatives.
        y = _Softmax.apply(x, zero_all_neg_inf).float32()
        g, h = dy.float32(), seed.float32()
        s = (y * g).sum(-1, keepdims=True)
        t = (y * h).sum(-1, keepdims=True)
        v = h * (g - s) - g * t
        return (y * (v - (y * v).sum(-1, keepdims=True))).cast(x.dtype), None, (y * (h - t)).cast(dy.dtype), None


class _Softmax(jt.Function):
    def execute(self, x, zero_all_neg_inf):
        y = _forward(x, zero_all_neg_inf)
        self.saved = x, y, zero_all_neg_inf
        return y

    def grad(self, dy):
        x, y, zero_all_neg_inf = self.saved
        return _SoftmaxGradient.apply(x, y, dy, zero_all_neg_inf), None


def softmax(x, log=False, zero_all_neg_inf=False, dim=-1):
    if not supported(x, log=log, zero_all_neg_inf=zero_all_neg_inf, dim=dim):
        return None
    if dim % x.ndim != x.ndim - 1:
        return _stop_grad_outputs(jt.code(x.shape, x.dtype, [x], cuda_header=_HEADER,
                                         cuda_src=_interior_source(dim % x.ndim, int(x.shape[dim])),
                                         backend='rocm'))
    if jt.flags.no_grad and not x.is_finished:
        from .softmax_bias_fusion import try_softmax_bias
        fused = try_softmax_bias(x, zero_all_neg_inf)
        if fused is not None:
            return _stop_grad_outputs(fused)
    if x.shape[-1] > 8192 and not zero_all_neg_inf:
        from . import loss_rows
        if loss_rows.supports_wide_softmax(x, zero_all_neg_inf=zero_all_neg_inf):
            return loss_rows.wide_softmax(x)
    if _output_requires_grad(x):
        return _Softmax.apply(x, zero_all_neg_inf)
    if jt.code is jt._native_code:
        result = jt.core._rocm_eager_softmax(x, dim, bool(zero_all_neg_inf))
        if result is not None:
            return result
    return _stop_grad_outputs(_forward(x, zero_all_neg_inf))
