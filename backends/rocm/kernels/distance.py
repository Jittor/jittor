"""HIP Euclidean distances for dense inference operands and broadcast batches."""
from functools import lru_cache
from math import prod

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


_INT32_MAX = (1 << 31) - 1
_INT64_MAX = (1 << 63) - 1


def _native_double(device):
    from jittor._runtime.backend_libraries import get_library
    probe = getattr(get_library('hipblas'), 'rocm_volume_has_fp64', None)
    return probe is not None and probe(device)


def _geometry(x, y):
    if (not isinstance(x, jt.Var) or not isinstance(y, jt.Var) or min(x.ndim, y.ndim) < 2
            or jt.flags.amp_reg or _output_requires_grad(x, y) or x.dtype != y.dtype
            or dtype_name(x.dtype) not in ('float32', 'float64')
            or not x._storage_is_contiguous() or not y._storage_is_contiguous()):
        return None
    points, dim = x.shape[-2:]
    keys, other_dim = y.shape[-2:]
    if dim != other_dim or min(points, dim, keys) <= 0 or not x.numel() or not y.numel():
        return None
    a, b = tuple(x.shape[:-2]), tuple(y.shape[:-2])
    broadcast = a != b
    if broadcast:
        rank = max(len(a), len(b))
        a = (1,) * (rank-len(a)) + a
        b = (1,) * (rank-len(b)) + b
        if any(i != j and i != 1 and j != 1 for i, j in zip(a, b)):
            return None
        batch = tuple(max(i, j) for i, j in zip(a, b))
        pairs = prod(batch)*points*keys
    else:
        batch = a
        pairs = x.numel() // dim * keys
    dtype = dtype_name(x.dtype)
    max_elements = max(pairs, x.numel(), y.numel())
    if (max_elements > _INT64_MAX // (8 if dtype == 'float64' else 4)
            or pairs * dim < 8192):
        return None
    backend, device = jt.core.dispatch_context([x, y])
    if backend != 'rocm' or device != jt.current_device():
        return None
    if dtype == 'float64' and not _native_double(device):
        return None
    return batch + (points, keys), broadcast, max_elements > _INT32_MAX


def supported(x, y):
    return _geometry(x, y) is not None


_HEADER = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>
namespace jittor {
__device__ __forceinline__ static float cdist_abs(float v) { return fabsf(v); }
__device__ __forceinline__ static double cdist_abs(double v) { return fabs(v); }
__device__ __forceinline__ static float cdist_max(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ static double cdist_max(double a, double b) { return fmax(a, b); }
__device__ __forceinline__ static float cdist_sqrt(float v) { return sqrtf(v); }
__device__ __forceinline__ static double cdist_sqrt(double v) { return sqrt(v); }

template<class I> struct CdistEqualBatches {
    __device__ void offsets(I batch, I& xb, I& yb) const { xb=batch; yb=batch; }
};
// Singleton axes consume no descriptor entries. A non-singleton axis must
// at least double the output size, which is bounded by the addressable bytes.
template<class I> struct CdistBatches {
    static constexpr int max_rank = sizeof(I) == 4 ? 30 : 60;
    int rank;
    I shape[max_rank], xs[max_rank], ys[max_rank];
    __device__ void offsets(I batch, I& xb, I& yb) const {
        xb=0; yb=0;
        for(int axis=0;axis<rank;++axis) {
            I coord=batch%shape[axis]; batch/=shape[axis];
            xb+=coord*xs[axis]; yb+=coord*ys[axis];
        }
    }
};

// Each lane evaluates four query vectors against a single key. Populate the
// same compiled module with all short widths so dynamic widths reuse it.
template<int D,class T,class I,class B>
__device__ static void cdist_short_tile(const T* x,const T* y,T* out,I p,I r,
                                        I batch,I first,I key,B desc) {
    if(key>=r) return;
    I xb,yb; desc.offsets(batch,xb,yb);
    T ys[D];
    #pragma unroll
    for(int d=0;d<D;++d) ys[d]=y[(yb*r+key)*D+d];
    #pragma unroll
    for(int q=0;q<4;++q) if(first+q<p) {
        T sum=0, max_abs=0;
        #pragma unroll
        for(int d=0;d<D;++d) {
            T delta=x[(xb*p+first+q)*D+d]-ys[d];
            max_abs=cdist_max(max_abs,cdist_abs(delta));
            sum+=delta*delta;
        }
        T dist=cdist_sqrt(sum);
        if((!isfinite(sum) || sum==T(0)) && isfinite(max_abs) && max_abs>T(0)) {
            T scaled=0;
            #pragma unroll
            for(int d=0;d<D;++d) {
                T s=(x[(xb*p+first+q)*D+d]-ys[d])/max_abs;
                scaled+=s*s;
            }
            dist=max_abs*cdist_sqrt(scaled);
        }
        out[(batch*p+first+q)*r+key]=dist;
    }
}

template<int D,class T,class I,class B>
__global__ static void hip_cdist_short(const T* x,const T* y,T* out,I p,I r,B desc) {
    cdist_short_tile<D>(x,y,out,p,r,I(blockIdx.z),I(blockIdx.y)*4,
                        I(blockIdx.x)*blockDim.x+threadIdx.x,desc);
}

template<int D,class T,class I,class B>
__global__ static void hip_cdist_short_flat(const T* x,const T* y,T* out,I p,I r,
                                            I tiles,I key_tiles,I blocks,B desc) {
    for(I block=blockIdx.x;block<blocks;block+=gridDim.x) {
        const I key=(block%key_tiles)*blockDim.x+threadIdx.x;
        const I row_tile=block/key_tiles;
        cdist_short_tile<D>(x,y,out,p,r,row_tile/tiles,row_tile%tiles*4,key,desc);
    }
}

// Four consecutive keys per lane permit aligned 16-byte loads and stores
// even for odd feature widths. Keep two query rows in a tile: the key
// registers are reused without sacrificing parallelism or occupancy.
template<int D>
__global__ __launch_bounds__(128) static void hip_cdist_packed(
        const float* x,const float* y,float* out,uint32_t p,uint32_t r) {
    const uint32_t first=blockIdx.y*2, batch=blockIdx.z;
    const uint32_t key_tiles=(r+511)/512;
    for(uint32_t bx=blockIdx.x;bx<key_tiles;bx+=gridDim.x) {
        const uint32_t key=(bx*128+threadIdx.x)*4;
        if(key<r) {
            float ys[4*D];
            const float* yp=y+(uint64_t(batch)*r+key)*D;
            __builtin_memcpy(ys,__builtin_assume_aligned(yp,16),sizeof(ys));
            #pragma unroll
            for(int q=0;q<2;++q) if(first+q<p) {
                float sum[4]={}, max_abs[4]={};
                #pragma unroll
                for(int d=0;d<D;++d) {
                    const float v=x[(uint64_t(batch)*p+first+q)*D+d];
                    #pragma unroll
                    for(int k=0;k<4;++k) {
                        const float delta=v-ys[k*D+d];
                        max_abs[k]=fmaxf(max_abs[k],fabsf(delta));
                        sum[k]+=delta*delta;
                    }
                }
                #pragma unroll
                for(int k=0;k<4;++k) {
                    float dist=sqrtf(sum[k]);
                    if((!isfinite(sum[k]) || sum[k]==0.f) && isfinite(max_abs[k]) && max_abs[k]>0.f) {
                        float scaled=0.f;
                        #pragma unroll
                        for(int d=0;d<D;++d) {
                            const float s=(x[(uint64_t(batch)*p+first+q)*D+d]-ys[k*D+d])/max_abs[k];
                            scaled+=s*s;
                        }
                        dist=max_abs[k]*sqrtf(scaled);
                    }
                    sum[k]=dist;
                }
                __builtin_memcpy(__builtin_assume_aligned(out+(uint64_t(batch)*p+first+q)*r+key,16),sum,16);
            }
        }
    }
    return;
}

template<class T,class I,class B>
__global__ static void hip_cdist_wide(const T* x,const T* y,T* out,I pairs,
                                      I p,I r,I dim,B desc) {
    constexpr int width=32;
    const I step=I(gridDim.x)*(blockDim.x/width);
    for(I pair=I(blockIdx.x)*(blockDim.x/width)+threadIdx.x/width;pair<pairs;pair+=step) {
        const int lane=threadIdx.x%width;
        const I key=pair%r, point=(pair/r)%p, batch=(pair/r)/p;
        I xb,yb; desc.offsets(batch,xb,yb);
        const auto* xp=x+(xb*p+point)*dim;
        const auto* yp=y+(yb*r+key)*dim;
        T sum=0, max_abs=0;
        for(I i=lane;i<dim;i+=width) {
            T delta=xp[i]-yp[i];
            max_abs=cdist_max(max_abs,cdist_abs(delta));
            sum+=delta*delta;
        }
        for(int shift=width/2;shift;shift/=2) sum+=__shfl_xor(sum,shift,width);
        T dist=cdist_sqrt(sum);
        if(!isfinite(sum) || sum==T(0)) {
            for(int shift=width/2;shift;shift/=2)
                max_abs=cdist_max(max_abs,__shfl_xor(max_abs,shift,width));
            if(isfinite(max_abs) && max_abs>T(0)) {
                T scaled=0;
                for(I i=lane;i<dim;i+=width) {
                    T s=(xp[i]-yp[i])/max_abs;
                    scaled+=s*s;
                }
                for(int shift=width/2;shift;shift/=2) scaled+=__shfl_xor(scaled,shift,width);
                dist=max_abs*cdist_sqrt(scaled);
            }
        }
        if(!lane) out[pair]=dist;
    }
}
}
'''


@lru_cache(maxsize=8)
def _source(broadcast, wide_index, fp32):
    desc = r'''
    CdistBatches<Index> desc{};
    int ax=in0->shape.size()-3, ay=in1->shape.size()-3;
    Index sx=1, sy=1;
    while(ax>=0 || ay>=0) {
        Index nx=ax>=0 ? in0->shape[ax] : 1, ny=ay>=0 ? in1->shape[ay] : 1;
        Index n=std::max(nx,ny);
        if(n>1) {
            CHECK(desc.rank<desc.max_rank);
            int k=desc.rank++;
            desc.shape[k]=n; desc.xs[k]=nx==1 ? 0 : sx; desc.ys[k]=ny==1 ? 0 : sy;
        }
        sx*=nx; sy*=ny; --ax; --ay;
    }
    ''' if broadcast else 'CdistEqualBatches<Index> desc;'
    short_cases = '\n'.join(
        f'case {d}: hip_cdist_short<{d}><<<grid,128>>>(in0_p,in1_p,out0_p,p,r,desc); break;'
        for d in range(1, 17))
    flat_cases = '\n'.join(
        f'case {d}: hip_cdist_short_flat<{d}><<<grid,128>>>(in0_p,in1_p,out0_p,p,r,tiles,key_tiles,blocks,desc); break;'
        for d in range(1, 17))
    packed = ''
    if fp32 and not broadcast and not wide_index:
        packed_cases = '\n'.join(
            f'case {d}: hip_cdist_packed<{d}><<<grid,128>>>(in0_p,in1_p,out0_p,p,r); break;'
            for d in range(1, 9))
        packed = r'''
    if(dim<=8 && r%%4==0 && pairs>=262144 && r>=128 && (p+1)/2<=65535 && batch<=65535
            && (reinterpret_cast<uintptr_t>(in1_p)&15)==0
            && (reinterpret_cast<uintptr_t>(out0_p)&15)==0) {
        dim3 grid(std::min<uint32_t>(65535u,(r+511)/512),(p+1)/2,batch);
        switch(dim) { %s }
    } else
    ''' % packed_cases
    return r'''
    using Index = %s;
    Index p=in0->shape[in0->shape.size()-2], r=in1->shape[in1->shape.size()-2];
    Index dim=in0->shape[in0->shape.size()-1];
    Index pairs=out0->num, batch=pairs/(p*r), tiles=(p+3)/4, key_tiles=(r+127)/128;
    %s
    %s if(dim<=16 && key_tiles<=65535 && tiles<=65535 && batch<=65535) {
        dim3 grid(key_tiles,tiles,batch);
        switch(dim) { %s }
    } else if(dim<=16) {
        Index blocks=batch*tiles*key_tiles;
        unsigned grid=std::min(Index(65535),blocks);
        switch(dim) { %s }
    } else {
        unsigned grid=std::min(Index(65535),(pairs+3)/4);
        hip_cdist_wide<<<grid,128>>>(in0_p,in1_p,out0_p,pairs,p,r,dim,desc);
    }
    CHECK(hipGetLastError()==hipSuccess);
    ''' % ('uint64_t' if wide_index else 'uint32_t', desc, packed, short_cases, flat_cases)


def cdist_l2(x, y):
    geometry = _geometry(x, y)
    if geometry is None:
        return None
    shape, broadcast, wide_index = geometry
    return _stop_grad_outputs(jt.code(shape, x.dtype, [x, y], backend='rocm',
                                      cuda_header=_HEADER, cuda_src=_source(broadcast, wide_index, dtype_name(x.dtype) == 'float32')))
