// Specialized, first-order inference operator for a single cached 14:2 GQA token.
// All sizes other than the KV sequence length are checked by the Python caller.
#include <cuda_fp16.h>
namespace jt_cached_gqa_896 {
using H=__half;
__device__ inline float warp_sum(float x){
    #pragma unroll
    for(int s=16;s;s/=2)x+=__shfl_down_sync(0xffffffff,x,s);
    return x;
}
__device__ inline float warp_max(float x){
    #pragma unroll
    for(int s=16;s;s/=2)x=fmaxf(x,__shfl_down_sync(0xffffffff,x,s));
    return x;
}
__device__ inline H h(float x){return __float2half_rn(x);}
__device__ inline float f(H x){return __half2float(x);}

__global__ void rms(const H*x,const H*res,const H*w,H*out,H*saved){
    int i=threadIdx.x,lane=i&31,warp=i>>5;
    __shared__ float sums[32];
    H v=res?h(f(x[i])+f(res[i])):x[i];
    if(res)saved[i]=v;
    float norm=warp_sum(f(v)*f(v));
    if(!lane)sums[warp]=norm;
    __syncthreads();
    if(!warp){
        norm=warp_sum(lane<28?sums[lane]:0.f);
        if(!lane)sums[0]=rsqrtf(norm/896.0f+1.e-6f);
    }
    __syncthreads();
    out[i]=h(f(h(f(v)*sums[0]))*f(w[i]));
}
// Four elements per vector, four warps per block. Accumulate in FP32.
template<int D>
__device__ inline float dot(const H*x,const H*w) {
    float a=0,b=0,c=0,d=0;
    const int lane=threadIdx.x&31;
    #pragma unroll 4
    for(int i=lane;i<D/4;i+=32){
        uint2 u=reinterpret_cast<const uint2*>(x)[i];
        uint2 v=reinterpret_cast<const uint2*>(w)[i];
        a=fmaf(f(__ushort_as_half(u.x&65535)),f(__ushort_as_half(v.x&65535)),a);
        b=fmaf(f(__ushort_as_half(u.x>>16)),f(__ushort_as_half(v.x>>16)),b);
        c=fmaf(f(__ushort_as_half(u.y&65535)),f(__ushort_as_half(v.y&65535)),c);
        d=fmaf(f(__ushort_as_half(u.y>>16)),f(__ushort_as_half(v.y>>16)),d);
    }
    return warp_sum((a+b)+(c+d));
}
__global__ void qkv(const H*x,const H*qw,const H*qb,const H*kw,const H*kb,
                    const H*vw,const H*vb,H*out) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    int j=row<896?row:((row-896)&127);
    const H*w=row<896?qw:row<1024?kw:vw;
    const H*b=row<896?qb:row<1024?kb:vb;
    float v=dot<896>(x,w+j*896);
    if(!(threadIdx.x&31))out[row]=h(v+f(b[j]));
}
__global__ void append(const H*pk,const H*pv,H*keys,H*vals,const H*qkv,
                       const H*cost,const H*sint,H*q,int n){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<1024){
        int col=i%64;
        float other=f(qkv[i^32])*(col<32?-1.0f:1.0f);
        H rot=h(f(h(f(qkv[i])*f(cost[col])))+f(h(other*f(sint[col]))));
        if(i<896)q[i]=rot;
        else{
            int pos=((i-896)/64*n+n-1)*64+col;
            keys[pos]=rot;
            vals[pos]=qkv[i+128];
        }
    }
    int old=(n-1)*64;
    if(i<2*old){int j=i+(i>=old?64:0);keys[j]=pk[i];vals[j]=pv[i];}
}
__global__ void qk(const H*q,const H*k,H*score,int n){
    int head=blockIdx.y,t=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31;
    if(t>=n)return;
    const H*a=q+head*64;
    const H*b=k+((head/7)*n+t)*64;
    float d=warp_sum(f(a[lane])*f(b[lane])+f(a[lane+32])*f(b[lane+32]));
    if(!lane)score[head*1280+t]=h(f(h(d))*0.125f);
}
__global__ void probability(H*score,int n){
    int t=threadIdx.x,lane=t&31,warp=t/32;
    H*a=score+blockIdx.x*1280;
    __shared__ float buf[8],maximum,inv;
    float mx=-__int_as_float(0x7f800000),p[5];
    #pragma unroll
    for(int i=0;i<5;i++){
        int j=t+i*256;
        p[i]=j<n?f(a[j]):-__int_as_float(0x7f800000);
        mx=fmaxf(mx,p[i]);
    }
    mx=warp_max(mx);
    if(!lane)buf[warp]=mx;
    __syncthreads();
    if(!warp){mx=warp_max(lane<8?buf[lane]:-__int_as_float(0x7f800000));if(!lane)maximum=mx;}
    __syncthreads();
    float sum=0;
    #pragma unroll
    for(int i=0;i<5;i++){p[i]=expf(p[i]-maximum);sum+=p[i];}
    sum=warp_sum(sum);
    if(!lane)buf[warp]=sum;
    __syncthreads();
    if(!warp){sum=warp_sum(lane<8?buf[lane]:0.f);if(!lane)inv=1.f/sum;}
    __syncthreads();
    #pragma unroll
    for(int i=0;i<5;i++){int j=t+i*256;if(j<n)a[j]=h(p[i]*inv);}
}
__global__ void attention(const H*score,const H*v,H*out,int n){
    int head=blockIdx.y,group=blockIdx.x,t=threadIdx.x&31;
    int col=group*16+(threadIdx.x>>5);
    const H*vals=v+(head/7)*n*64+col;
    float a=0.f;
    for(int i=t;i<n;i+=32)a=fmaf(f(score[head*1280+i]),f(vals[i*64]),a);
    a=warp_sum(a);
    if(!t)out[head*64+col]=h(a);
}
template<int D>
__global__ void linear(const H*x,const H*w,const H*res,H*out){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    float val=dot<D>(x,w+i*D);
    if(!(threadIdx.x&31))out[i]=res?h(f(h(val))+f(res[i])):h(val);
}
__global__ void mlp(const H*x,const H*gate,const H*up,H*y){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    float a=dot<896>(x,gate+i*896);
    float b=dot<896>(x,up+i*896);
    if(!(threadIdx.x&31)){
        a=f(h(a));
        y[i]=h(f(h(a/(1.f+expf(-a))))*f(h(b)));
    }
}
}
