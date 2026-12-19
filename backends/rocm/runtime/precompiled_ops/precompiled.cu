#include "precompiled_registration.h"
#include "runtime/cuda_fast_ops.h" // shared math operation IDs, not CUDA symbols
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#define JIT_cuda
#include "type/floor_divide_compute.h"
#include "type/minmax_compute.h"
#undef JIT_cuda
#include <type_traits>
#include <limits>

namespace jittor {
namespace {
using K = RocmPrecompiledKind;
using U = FastUnaryOp;
using B = FastBinaryOp;
constexpr int FP = 0, Half = 1, BF = 2, I32 = 3, I64 = 4, Bool = 5, U8 = 6;

template<class T> constexpr bool floating = std::is_same_v<T,float> ||
    std::is_same_v<T,__half> || std::is_same_v<T,hip_bfloat16>;
template<class T> using Math = std::conditional_t<floating<T>, float, T>;

template<class T> __device__ inline Math<T> widen(T x) { return Math<T>(x); }

template<int Op, class T>
__device__ inline float unary(float x) {
    switch (U(Op)) {
        case U::Exp: return expf(x);
        case U::Log: return logf(x);
        case U::Log1p: return log1pf(x);
        case U::Sqrt: return sqrtf(x);
        case U::Abs: return fabsf(x);
        case U::Neg: return -x;
        case U::Sin: return sinf(x);
        case U::Cos: return cosf(x);
        case U::Tan: return tanf(x);
        case U::Tanh: return tanhf(x);
        case U::Sigmoid:
            if constexpr (std::is_same_v<T,__half>) return 1.f / (1.f + expf(_min(-x,30.f)));
            else return 1.f / (1.f + expf(-x));
        case U::Relu: return x > 0.f ? x : 0.f;
        case U::Erf: return erff(x);
        case U::Floor: return floorf(x);
        case U::Ceil: return ceilf(x);
        case U::Round: return rintf(x);
        case U::Asin: return asinf(x);
        case U::Acos: return acosf(x);
        case U::Atan: return atanf(x);
        case U::Sinh: return sinhf(x);
        case U::Cosh: return coshf(x);
        case U::Asinh: return asinhf(x);
        case U::Acosh: return acoshf(x);
        case U::Atanh: return atanhf(x);
        case U::Erfinv: return erfinvf(x);
        default: return x;
    }
}

template<int Op, class T>
__device__ inline T eval_unary(T x) {
    if constexpr (std::is_same_v<T,__half>) {
        if constexpr (U(Op) == U::Exp) return ::hexp(x);
        if constexpr (U(Op) == U::Log) return ::hlog(x);
        if constexpr (U(Op) == U::Sqrt) return ::hsqrt(x);
    }
    return T(unary<Op,T>(widen(x)));
}

template<int Op> __device__ inline float binary(float a, float b) {
    switch (B(Op)) {
        case B::Add: return a + b;
        case B::Sub: return a - b;
        case B::Mul: return a * b;
        case B::Div: return a / b;
        case B::Maximum: return _max(a,b);
        case B::Minimum: return _min(a,b);
        case B::Pow:
            if (a < 0.f && isfinite(b) && floorf(b) == b)
                return powf(-a,b) * (fmodf(b,2.f) != 0.f ? -1.f : 1.f);
            return powf(a,b);
        case B::FloorDiv: return _floor_divide_float(a,b);
        case B::Fmod: return fmodf(a,b);
        case B::Remainder: return _floor_mod_float(a,b);
        default: return a;
    }
}

template<K Kind, int Op, class T, class O>
__device__ inline O apply(T x, T y) {
    if constexpr (Kind == K::UnaryFp) return O(eval_unary<Op>(x));
    else {
        auto a = widen(x), b = widen(y);
        if constexpr (Kind == K::BinaryFp) return O(binary<Op>(a,b));
        else if constexpr (Kind == K::Predicate) {
            if constexpr (Op == 0) return isnan(a);
            if constexpr (Op == 1) return isinf(a);
            return isfinite(a);
        } else if constexpr (Kind == K::Compare) {
            if constexpr (Op == 0) return a == b;
            if constexpr (Op == 1) return a != b;
            if constexpr (Op == 2) return a < b;
            if constexpr (Op == 3) return a <= b;
            if constexpr (Op == 4) return a > b;
            return a >= b;
        } else if constexpr (Op == 9) return !a;
        else if constexpr (Op == 6) return bool(a) && bool(b);
        else if constexpr (Op == 7) return bool(a) || bool(b);
        else if constexpr (Op == 8) return bool(a) != bool(b);
        else if constexpr (Op == 5) {
            if constexpr (std::is_same_v<T,bool>) return !a;
            else return O(~a);
        } else if constexpr (Op == 0) return O(a & b);
        else if constexpr (Op == 1) return O(a | b);
        else if constexpr (Op == 2) return O(a ^ b);
        else if constexpr (Op == 3) return O(a << b);
        else return O(a >> b);
    }
}

template<class T, int N> struct alignas(sizeof(T)*N) Pack { T v[N]; };
template<class T, int N>
__device__ inline Pack<T,N> load(const T* p, int64_t i, bool scalar) {
    if (!scalar) return *reinterpret_cast<const Pack<T,N>*>(p+i);
    Pack<T,N> result;
    T value = *p;
    #pragma unroll
    for (int j=0; j<N; ++j) result.v[j] = value;
    return result;
}

template<K Kind, int Op, class T, class O, int N>
__global__ __launch_bounds__(256) void elementwise(const T* a, const T* b, O* out,
        int64_t n, int scalar_mask) {
    constexpr bool binary_op = Kind == K::BinaryFp || Kind == K::Compare || Kind == K::BitwiseBinary;
    for (int64_t i=(int64_t(blockIdx.x)*256+threadIdx.x)*N; i<n; i+=int64_t(gridDim.x)*256*N) {
        if (i+N <= n) {
            auto x = load<T,N>(a,i,scalar_mask&1);
            Pack<T,N> y{};
            if constexpr (binary_op) y = load<T,N>(b,i,scalar_mask&2);
            Pack<O,N> result;
            #pragma unroll
            for (int j=0; j<N; ++j) result.v[j] = apply<Kind,Op,T,O>(x.v[j],y.v[j]);
            *reinterpret_cast<Pack<O,N>*>(out+i) = result;
        } else {
            for (int j=0; j<n-i; ++j) {
                T y{};
                if constexpr (binary_op) y = b[(scalar_mask&2) ? 0 : i+j];
                out[i+j] = apply<Kind,Op,T,O>(a[(scalar_mask&1) ? 0 : i+j],y);
            }
        }
    }
    return;
}

// Select copies rather than converts branch storage (including NaN payloads).
template<class T, int N>
__global__ __launch_bounds__(256) void where_kernel(const uint8_t* cond, const T* a,
        const T* b, T* out, int64_t n, int scalar_mask) {
    for (int64_t i=(int64_t(blockIdx.x)*256+threadIdx.x)*N; i<n; i+=int64_t(gridDim.x)*256*N) {
        if (i+N <= n) {
            auto c=load<uint8_t,N>(cond,i,scalar_mask&1);
            auto x=load<T,N>(a,i,scalar_mask&2), y=load<T,N>(b,i,scalar_mask&4);
            Pack<T,N> result;
            #pragma unroll
            for (int j=0; j<N; ++j) result.v[j] = c.v[j] ? x.v[j] : y.v[j];
            *reinterpret_cast<Pack<T,N>*>(out+i)=result;
        } else {
            for (int j=0; j<n-i; ++j)
                out[i+j] = cond[(scalar_mask&1)?0:i+j] ? a[(scalar_mask&2)?0:i+j] : b[(scalar_mask&4)?0:i+j];
        }
    }
    return;
}

inline int blocks(int64_t n) { return int(n > 65536 ? 65536 : n); }
inline bool aligned(const void* p, int bytes) { return !(reinterpret_cast<uintptr_t>(p)&(bytes-1)); }

template<K Kind, int Op, class T, class O=T, bool Vector=true>
void launch_elementwise(const RocmPrecompiledCall& d, hipStream_t stream) {
    constexpr int N=16/(sizeof(T)>sizeof(O)?sizeof(T):sizeof(O));
    auto a=static_cast<const T*>(d.a), b=static_cast<const T*>(d.b);
    auto out=static_cast<O*>(d.out);
    if constexpr (Vector) {
        if (d.n>=N && aligned(a,sizeof(T)*N) && aligned(b,sizeof(T)*N) && aligned(out,sizeof(O)*N)) {
            elementwise<Kind,Op,T,O,N><<<blocks((d.n+256*N-1)/(256*N)),256,0,stream>>>(a,b,out,d.n,d.extra);
            return;
        }
    }
    elementwise<Kind,Op,T,O,1><<<blocks((d.n+255)/256),256,0,stream>>>(a,b,out,d.n,d.extra);
    return;
}

template<class T> void launch_where(const RocmPrecompiledCall& d, hipStream_t stream) {
    constexpr int N=16/sizeof(T);
    auto cond=static_cast<const uint8_t*>(d.a);
    auto a=static_cast<const T*>(d.b), b=static_cast<const T*>(d.c);
    auto out=static_cast<T*>(d.out);
    if (d.n>=N && aligned(cond,N) && aligned(a,16) && aligned(b,16) && aligned(out,16))
        where_kernel<T,N><<<blocks((d.n+256*N-1)/(256*N)),256,0,stream>>>(cond,a,b,out,d.n,int(d.inner));
    else
        where_kernel<T,1><<<blocks((d.n+255)/256),256,0,stream>>>(cond,a,b,out,d.n,int(d.inner));
    return;
}

template<int Op, class A> __device__ inline A identity() {
    if constexpr (Op==2) return std::numeric_limits<A>::has_infinity ? -std::numeric_limits<A>::infinity() : std::numeric_limits<A>::lowest();
    if constexpr (Op==3) return std::numeric_limits<A>::has_infinity ? std::numeric_limits<A>::infinity() : std::numeric_limits<A>::max();
    if constexpr (Op==4 || Op==6) return A(1);
    return A(0);
}
template<int Op, class A> __device__ inline A combine(A a,A b) {
    if constexpr (Op==2) return _max(a,b);
    else if constexpr (Op==3) return _min(a,b);
    else if constexpr (Op==4) {
        if constexpr (std::is_integral_v<A>) return A(std::make_unsigned_t<A>(a)*std::make_unsigned_t<A>(b));
        else return a*b;
    } else if constexpr (Op==5) return a||b;
    else if constexpr (Op==6) return a&&b;
    else if constexpr (std::is_integral_v<A>) return A(std::make_unsigned_t<A>(a)+std::make_unsigned_t<A>(b));
    else return a+b;
}

template<class T, class A, int Op> __device__ inline A reduction_value(T x) {
    if constexpr (Op==5 || Op==6) return A(bool(widen(x)));
    else return A(widen(x));
}

__device__ inline void twosum_add(float& s, float& c, float v) {
#pragma clang fp contract(off)
    const float t = s + v;
    if (isfinite(t)) {
        const float err = fabsf(s) >= fabsf(v) ? ((s - t) + v) : ((v - t) + s);
        const float y = c + err;
        const float sn = t + y;
        c = (t - sn) + y;
        s = sn;
    } else {
        s = t;
        c = 0.f;
    }
}

template<int Op>
__device__ inline void combine_ordered_minmax(float& a_val, int64_t& a_idx,
                                              float b_val, int64_t b_idx) {
    if (b_idx < 0) return;
    if (a_idx < 0) {
        a_val = b_val;
        a_idx = b_idx;
        return;
    }
    if (a_idx > b_idx) {
        const float tv = a_val; a_val = b_val; b_val = tv;
        const int64_t ti = a_idx; a_idx = b_idx; b_idx = ti;
    }
    const bool keep_a = Op == 2 ? ((a_val > b_val) | (a_val != a_val))
                                : ((a_val < b_val) | (a_val != a_val));
    if (!keep_a) {
        a_val = b_val;
        a_idx = b_idx;
    }
}

template<class T, class O, class A, int Op>
__global__ __launch_bounds__(256) void reduce_rows(const T* x,O* out,int64_t rows,int64_t width) {
    const int lane=threadIdx.x%warpSize, wave=threadIdx.x/warpSize;
    const int waves=256/warpSize;
    for (int64_t row=int64_t(blockIdx.x)*waves+wave; row<rows; row+=int64_t(gridDim.x)*waves) {
        if constexpr (std::is_same_v<A, float> && (Op==0 || Op==1)) {
            float acc=0.f, comp=0.f;
            for (int64_t i=lane; i<width; i+=warpSize)
                twosum_add(acc, comp, reduction_value<T,A,Op>(x[row*width+i]));
            for (int offset=warpSize/2; offset; offset>>=1) {
                const float other_acc=__shfl_down(acc,offset);
                const float other_comp=__shfl_down(comp,offset);
                twosum_add(acc, comp, other_acc);
                twosum_add(acc, comp, other_comp);
            }
            if (!lane) {
                float res=acc+comp;
                if constexpr (Op==1) res/=float(width);
                out[row]=O(res);
            }
        } else if constexpr (floating<T> && (Op==2 || Op==3)) {
            float acc=identity<Op,float>();
            int64_t idx=-1;
            for (int64_t i=lane; i<width; i+=warpSize) {
                const float v=reduction_value<T,float,Op>(x[row*width+i]);
                const bool keep=Op==2 ? ((acc>v)|(acc!=acc)) : ((acc<v)|(acc!=acc));
                if (!keep) { acc=v; idx=i; }
            }
            for (int offset=warpSize/2; offset; offset>>=1) {
                const float other_acc=__shfl_down(acc,offset);
                const int64_t other_idx=__shfl_down(idx,offset);
                combine_ordered_minmax<Op>(acc, idx, other_acc, other_idx);
            }
            if (!lane) out[row]=O(acc);
        } else {
            A acc=identity<Op,A>();
            for (int64_t i=lane; i<width; i+=warpSize)
                acc=combine<Op>(acc,reduction_value<T,A,Op>(x[row*width+i]));
            for (int offset=warpSize/2; offset; offset>>=1)
                acc=combine<Op>(acc,A(__shfl_down(acc,offset)));
            if (!lane) {
                if constexpr (Op==1) acc/=A(width);
                out[row]=O(acc);
            }
        }
    }
    return;
}

// Adjacent lanes read adjacent inner elements; each wave's output tile is
// independent. Avoid transposes and temporary storage during capture.
template<class T, class O, class A, int Op>
__global__ __launch_bounds__(256) void reduce_strided(const T* x,O* out,int64_t n,int64_t width,int64_t inner) {
    for (int64_t i=int64_t(blockIdx.x)*256+threadIdx.x;i<n*inner;i+=int64_t(gridDim.x)*256) {
        const int64_t base=(i/inner)*width*inner+i%inner;
        if constexpr (std::is_same_v<A, float> && (Op==0 || Op==1)) {
            float acc=0.f, comp=0.f;
            for (int64_t k=0;k<width;++k)
                twosum_add(acc, comp, reduction_value<T,A,Op>(x[base+k*inner]));
            float res=acc+comp;
            if constexpr (Op==1) res/=float(width);
            out[i]=O(res);
        } else {
            A acc=identity<Op,A>();
            for (int64_t k=0;k<width;++k) acc=combine<Op>(acc,reduction_value<T,A,Op>(x[base+k*inner]));
            if constexpr (Op==1) acc/=A(width);
            out[i]=O(acc);
        }
    }
    return;
}

template<class T,class O,class A,int Op>
void launch_reduce(const RocmPrecompiledCall& d,hipStream_t stream) {
    auto x=static_cast<const T*>(d.a); auto out=static_cast<O*>(d.out);
    if (d.kind==K::ReduceStrided)
        reduce_strided<T,O,A,Op><<<blocks((d.n*d.inner+255)/256),256,0,stream>>>(x,out,d.n,d.width,d.inner);
    else
        reduce_rows<T,O,A,Op><<<blocks((d.n+3)/4),256,0,stream>>>(x,out,d.n,d.width);
    return;
}

#define ELEMENT(KIND, CODE, OUT, VEC) case int(CODE): launch_elementwise<K::KIND,int(CODE),T,OUT,VEC>(d,stream); break
#define UNARY(CODE, VEC) ELEMENT(UnaryFp,U::CODE,T,VEC)
#define BINARY(CODE, VEC) ELEMENT(BinaryFp,B::CODE,T,VEC)

template<class T> int dispatch_typed(const RocmPrecompiledCall& d,hipStream_t stream) {
    switch (d.kind) {
        case K::UnaryFp:
            if constexpr (floating<T>) {
                switch (d.op) {
                    UNARY(Exp,true); UNARY(Log,true); UNARY(Log1p,false); UNARY(Sqrt,true);
                    UNARY(Abs,true); UNARY(Neg,true); UNARY(Sin,false); UNARY(Cos,false);
                    UNARY(Tan,false); UNARY(Tanh,true); UNARY(Sigmoid,true); UNARY(Relu,true);
                    UNARY(Erf,false); UNARY(Floor,true); UNARY(Ceil,true); UNARY(Round,true);
                    UNARY(Asin,false); UNARY(Acos,false); UNARY(Atan,false); UNARY(Sinh,false);
                    UNARY(Cosh,false); UNARY(Asinh,false); UNARY(Acosh,false); UNARY(Atanh,false);
                    UNARY(Erfinv,false);
                    default: return hipErrorInvalidValue;
                }
            } else return hipErrorInvalidValue;
            break;
        case K::BinaryFp:
            if constexpr (floating<T>) {
                switch (d.op) {
                    BINARY(Add,true); BINARY(Sub,true); BINARY(Mul,true); BINARY(Div,true);
                    BINARY(Maximum,true); BINARY(Minimum,true); BINARY(Pow,false);
                    BINARY(FloorDiv,false); BINARY(Fmod,false); BINARY(Remainder,false);
                    default: return hipErrorInvalidValue;
                }
            } else return hipErrorInvalidValue;
            break;
        case K::Predicate:
            if constexpr (floating<T>) {
                switch (d.op) {
                    ELEMENT(Predicate,0,uint8_t,true); ELEMENT(Predicate,1,uint8_t,true); ELEMENT(Predicate,2,uint8_t,true);
                    default: return hipErrorInvalidValue;
                }
            } else return hipErrorInvalidValue;
            break;
        case K::Compare:
            switch (d.op) {
                ELEMENT(Compare,0,uint8_t,true); ELEMENT(Compare,1,uint8_t,true);
                ELEMENT(Compare,2,uint8_t,true); ELEMENT(Compare,3,uint8_t,true);
                ELEMENT(Compare,4,uint8_t,true); ELEMENT(Compare,5,uint8_t,true);
                default: return hipErrorInvalidValue;
            }
            break;
        case K::BitwiseUnary:
            if (d.op==9) launch_elementwise<K::BitwiseUnary,9,T,uint8_t>(d,stream);
            else if constexpr (!floating<T>) launch_elementwise<K::BitwiseUnary,5,T,T>(d,stream);
            else return hipErrorInvalidValue;
            break;
        case K::BitwiseBinary:
            switch (d.op) {
                ELEMENT(BitwiseBinary,6,uint8_t,true); ELEMENT(BitwiseBinary,7,uint8_t,true); ELEMENT(BitwiseBinary,8,uint8_t,true);
                default:
                    if constexpr (!floating<T>) {
                        switch (d.op) {
                            ELEMENT(BitwiseBinary,0,T,true); ELEMENT(BitwiseBinary,1,T,true); ELEMENT(BitwiseBinary,2,T,true);
                            case 3: case 4:
                                if constexpr (!std::is_same_v<T,bool>) {
                                    if (d.op==3) launch_elementwise<K::BitwiseBinary,3,T>(d,stream);
                                    else launch_elementwise<K::BitwiseBinary,4,T>(d,stream);
                                } else return hipErrorInvalidValue;
                                break;
                            default: return hipErrorInvalidValue;
                        }
                    } else return hipErrorInvalidValue;
            }
            break;
        case K::ReduceLastdim: case K::ReduceStrided: case K::ReduceProd:
            if (d.kind==K::ReduceProd) {
                if constexpr (!std::is_same_v<T,bool>) launch_reduce<T,T,Math<T>,4>(d,stream);
                else return hipErrorInvalidValue;
            } else switch (d.op) {
                case 0:
                    if constexpr (floating<T>) launch_reduce<T,T,float,0>(d,stream);
                    else if constexpr (!std::is_same_v<T,bool>) {
                        if (d.extra) launch_reduce<T,int64_t,int64_t,0>(d,stream);
                        else launch_reduce<T,T,T,0>(d,stream);
                    } else return hipErrorInvalidValue;
                    break;
                case 1:
                    if constexpr (floating<T>) launch_reduce<T,T,float,1>(d,stream);
                    else return hipErrorInvalidValue;
                    break;
                case 2: launch_reduce<T,T,Math<T>,2>(d,stream); break;
                case 3: launch_reduce<T,T,Math<T>,3>(d,stream); break;
                case 5: launch_reduce<T,uint8_t,int,5>(d,stream); break;
                case 6: launch_reduce<T,uint8_t,int,6>(d,stream); break;
                case 7: launch_reduce<T,int64_t,int64_t,7>(d,stream); break;
                default: return hipErrorInvalidValue;
            }
            break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
#undef ELEMENT
#undef UNARY
#undef BINARY
} // namespace

int rocm_precompiled_dispatch(const RocmPrecompiledCall& d,void* stream_ptr) {
    if (d.n<=0) return hipSuccess;
    auto stream=reinterpret_cast<hipStream_t>(stream_ptr);
    if (d.kind==K::Where) {
        switch(d.extra) {
            case 1: launch_where<uint8_t>(d,stream); break;
            case 2: launch_where<uint16_t>(d,stream); break;
            case 4: launch_where<uint32_t>(d,stream); break;
            case 8: launch_where<uint64_t>(d,stream); break;
            default: return hipErrorInvalidValue;
        }
        return hipGetLastError();
    }
    switch(d.dtype) {
        case FP: return dispatch_typed<float>(d,stream);
        case Half: return dispatch_typed<__half>(d,stream);
        case BF: return dispatch_typed<hip_bfloat16>(d,stream);
        case I32: return dispatch_typed<int32_t>(d,stream);
        case I64: return dispatch_typed<int64_t>(d,stream);
        case Bool: return dispatch_typed<bool>(d,stream);
        case U8: return dispatch_typed<uint8_t>(d,stream);
        default: return hipErrorInvalidValue;
    }
}
} // namespace jittor
