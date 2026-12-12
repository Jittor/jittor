#include "conv3d_direct.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <algorithm>

namespace jittor {
namespace {
using I = int64_t;
using G = HipConv3dGeometry;
constexpr int block_size = 256;

__device__ inline I volume(const I s[3]) { return I(s[0])*s[1]*s[2]; }
__device__ inline void unpack(I i, const I s[3], I& z, I& y, I& x) {
    x = i % s[2]; i /= s[2]; y = i % s[1]; z = i/s[1];
}
__device__ inline I at(const I s[3], I z, I y, I x) { return (z*s[1]+y)*s[2]+x; }
__device__ inline bool inside(I i, I lim) { return i >= 0 && i < lim; }

// One lane owns each output element. The data adjoint gathers its contributors
// instead of atomically scattering many low-precision partial sums.
template<class T, class Acc, bool backward>
__global__ void volume_conv(const T* input, const T* weight, T* result, G g, I count) {
    const I cg = g.ic/g.groups, kg = g.oc/g.groups;
    const I* from = backward ? g.out : g.in;
    const I* to = backward ? g.in : g.out;
    const I nfrom = backward ? g.oc : g.ic, nto = backward ? g.ic : g.oc;
    const I fg = backward ? kg : cg, tg = backward ? cg : kg;
    const I vs = volume(from), vt = volume(to), vk = volume(g.kernel);
    for (I i=I(blockIdx.x)*blockDim.x+threadIdx.x; i<count; i+=I(gridDim.x)*blockDim.x) {
        const I plane = i/vt;
        const I n = plane/nto, c = plane%nto, group=c/tg;
        I z,y,x; unpack(i%vt,to,z,y,x);
        Acc sum = 0;
        for (I d=0; d<g.kernel[0]; ++d) {
            I iz = backward ? z+g.pad[0]-I(d)*g.dilation[0] : z*g.stride[0]-g.pad[0]+I(d)*g.dilation[0];
            if (backward) { if (iz<0 || iz%g.stride[0]) continue; iz/=g.stride[0]; }
            if (!inside(iz,from[0])) continue;
            for (I h=0; h<g.kernel[1]; ++h) {
                I iy = backward ? y+g.pad[1]-I(h)*g.dilation[1] : y*g.stride[1]-g.pad[1]+I(h)*g.dilation[1];
                if (backward) { if (iy<0 || iy%g.stride[1]) continue; iy/=g.stride[1]; }
                if (!inside(iy,from[1])) continue;
                for (I w=0; w<g.kernel[2]; ++w) {
                    I ix = backward ? x+g.pad[2]-I(w)*g.dilation[2] : x*g.stride[2]-g.pad[2]+I(w)*g.dilation[2];
                    if (backward) { if (ix<0 || ix%g.stride[2]) continue; ix/=g.stride[2]; }
                    if (!inside(ix,from[2])) continue;
                    I p=(I(n)*nfrom+group*fg)*vs+at(from,iz,iy,ix);
                    const I k=at(g.kernel,d,h,w);
                    I f=(backward ? I(group*kg)*cg+(c%cg) : I(c)*cg)*vk+k;
                    for (I j=0; j<fg; ++j) {
                        sum += Acc(input[p])*Acc(weight[f]);
                        p += vs; f += backward ? cg*vk : vk;
                    }
                }
            }
        }
        result[i]=T(sum);
    }
    return;
}

// A workgroup reduces the complete batch and spatial domain for one weight.
// This bounds temporary storage to block-local FP32 (FP64 for double).
template<class T, class Acc>
__global__ void weight_conv(const T* dy, const T* x, T* dw, G g, I count) {
    const I cg=g.ic/g.groups, kg=g.oc/g.groups;
    const I vi=volume(g.in), vo=volume(g.out), vk=volume(g.kernel);
    const I domain=I(g.n)*vo;
    __shared__ Acc partial[block_size];
    for (I f=blockIdx.x; f<count; f+=gridDim.x) {
        const I plane=f/vk;
        const I oc=plane/cg, ic=oc/kg*cg+plane%cg;
        I kd,kh,kw; unpack(f%vk,g.kernel,kd,kh,kw);
        Acc sum=0;
        for (I j=threadIdx.x; j<domain; j+=blockDim.x) {
            const I n=j/vo, spatial=j%vo;
            I z,y,col; unpack(spatial,g.out,z,y,col);
            z=z*g.stride[0]-g.pad[0]+kd*g.dilation[0];
            y=y*g.stride[1]-g.pad[1]+kh*g.dilation[1];
            col=col*g.stride[2]-g.pad[2]+kw*g.dilation[2];
            if (inside(z,g.in[0]) && inside(y,g.in[1]) && inside(col,g.in[2]))
                sum+=Acc(dy[(n*g.oc+oc)*vo+spatial])*Acc(x[(n*g.ic+ic)*vi+at(g.in,z,y,col)]);
        }
        partial[threadIdx.x]=sum;
        __syncthreads();
        for (int step=block_size/2; step; step/=2) {
            if (threadIdx.x<step) partial[threadIdx.x]+=partial[threadIdx.x+step];
            __syncthreads();
        }
        if (!threadIdx.x) dw[f]=T(partial[0]);
        __syncthreads();
    }
    return;
}

// A depthwise pointwise filter is a channelwise product. This also avoids
// repeated spatial division for single-channel tensors exceeding 2^31 elements.
template<class T,class Acc>
__global__ void pointwise(const T* x,const T* w,T* y,I count,I channels,I spatial) {
    for (I i=I(blockIdx.x)*blockDim.x+threadIdx.x; i<count; i+=I(gridDim.x)*blockDim.x) {
        const I channel=channels==1 ? 0 : (i/spatial)%channels;
        y[i]=T(Acc(x[i])*Acc(w[channel]));
    }
    return;
}

template<class T,class Acc>
hipError_t launch(const void* aa,const void* bb,void* rr,const G& g,int dir,I count,hipStream_t stream) {
    auto* a=static_cast<const T*>(aa); auto* b=static_cast<const T*>(bb); auto* r=static_cast<T*>(rr);
    if (dir==2) {
        weight_conv<T,Acc><<<int(std::min<I>(count,65535)),block_size,0,stream>>>(a,b,r,g,count);
    } else {
        const int grid=int(std::min<I>((count-1)/block_size+1,65535));
        bool channelwise=g.ic==g.oc && g.ic==g.groups;
        for (int i=0; i<3; ++i)
            channelwise &= g.kernel[i]==1 && g.stride[i]==1 && g.pad[i]==0 && g.in[i]==g.out[i];
        if (channelwise) {
            const I spatial=g.in[0]*g.in[1]*g.in[2];
            pointwise<T,Acc><<<grid,block_size,0,stream>>>(a,b,r,count,g.ic,spatial);
        } else if (dir==0) volume_conv<T,Acc,false><<<grid,block_size,0,stream>>>(a,b,r,g,count);
        else volume_conv<T,Acc,true><<<grid,block_size,0,stream>>>(a,b,r,g,count);
    }
    return hipGetLastError();
}
} // namespace

hipError_t hip_conv3d_direct(const void* a,const void* b,void* result,const G& g,int direction,
    HipConv3dType dtype,I count,hipStream_t stream) {
    if (count==0) return hipSuccess;
    switch(dtype) {
        case HipConv3dType::F16: return launch<__half,float>(a,b,result,g,direction,count,stream);
        case HipConv3dType::BF16: return launch<hip_bfloat16,float>(a,b,result,g,direction,count,stream);
        case HipConv3dType::F32: return launch<float,float>(a,b,result,g,direction,count,stream);
        case HipConv3dType::F64: return launch<double,double>(a,b,result,g,direction,count,stream);
    }
    return hipErrorInvalidValue;
}
} // namespace jittor
