// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled Tier-0 CUDA meta-operator kernels (strict IEEE math).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include "core/common.h"
#include "helper_cuda.h"
#include "runtime/device.h"
#include "runtime/tier0_ops.h"
#include "stream_compat.h"
#include "type/philox_compute.h"

namespace jittor {
namespace {

// Active compute stream for precompiled Tier-0 kernels: honors any active
// `torch.cuda.Stream` on the current device (unless graph capture or a PTDS
// relay is active) with a single TLS check on the default-stream hot path.
static inline cudaStream_t tier0_stream() {
    if (!backend_compute_stream_has_active_user_stream())
        return cudaStreamPerThread;
    int d = current_device();
    return cuda_compute_stream(d >= 0 ? d : 0);
}

__device__ __forceinline__ uint32_t t0_udiv(uint32_t n, uint32_t d, uint32_t recip) {
    uint32_t q = __umulhi(n, recip);
    return q + (n - q * d >= d);
}

__device__ __forceinline__ uint32_t t0_umod(uint32_t n, uint32_t d, uint32_t recip) {
    uint32_t q = __umulhi(n, recip);
    uint32_t r = n - q * d;
    return r >= d ? r - d : r;
}

__device__ __forceinline__ int32_t t0_offset(int32_t idx, const T0ShapeMeta& meta,
                                             const int32_t* stride) {
    const uint32_t uidx = static_cast<uint32_t>(idx);
    int32_t off = 0;
    const int32_t rank = meta.rank;
    for (int32_t d = 0; d < rank; ++d) {
        if (stride[d] == 0) continue;
        uint32_t c;
        if (rank == 1) c = uidx;
        else if (d == 0) c = t0_udiv(uidx, static_cast<uint32_t>(meta.above[0]), meta.above_recip[0]);
        else if (d == rank - 1) c = t0_umod(uidx, static_cast<uint32_t>(meta.shape[d]), meta.shape_recip[d]);
        else {
            uint32_t q = t0_udiv(uidx, static_cast<uint32_t>(meta.above[d]), meta.above_recip[d]);
            c = t0_umod(q, static_cast<uint32_t>(meta.shape[d]), meta.shape_recip[d]);
        }
        off += static_cast<int32_t>(c) * stride[d];
    }
    return off;
}

__device__ __forceinline__ float t0_load_f32(const void* p, int32_t idx, T0DType dt) {
    switch (dt) {
        case T0DType::F32:  return static_cast<const float*>(p)[idx];
        case T0DType::F64:  return static_cast<float>(static_cast<const double*>(p)[idx]);
        case T0DType::F16:  return __half2float(static_cast<const __half*>(p)[idx]);
        case T0DType::BF16: return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[idx]);
        case T0DType::I32:  return static_cast<float>(static_cast<const int32_t*>(p)[idx]);
        case T0DType::I64:  return static_cast<float>(static_cast<const int64_t*>(p)[idx]);
        case T0DType::I8:   return static_cast<float>(static_cast<const int8_t*>(p)[idx]);
        case T0DType::U8:   return static_cast<float>(static_cast<const uint8_t*>(p)[idx]);
        case T0DType::BOOL: return static_cast<const uint8_t*>(p)[idx] ? 1.0f : 0.0f;
        default: return 0.0f;
    }
}

__device__ __forceinline__ double t0_load_f64(const void* p, int32_t idx, T0DType dt) {
    switch (dt) {
        case T0DType::F64:  return static_cast<const double*>(p)[idx];
        case T0DType::F32:  return static_cast<double>(static_cast<const float*>(p)[idx]);
        case T0DType::F16:  return static_cast<double>(__half2float(static_cast<const __half*>(p)[idx]));
        case T0DType::BF16: return static_cast<double>(__bfloat162float(static_cast<const __nv_bfloat16*>(p)[idx]));
        case T0DType::I32:  return static_cast<double>(static_cast<const int32_t*>(p)[idx]);
        case T0DType::I64:  return static_cast<double>(static_cast<const int64_t*>(p)[idx]);
        case T0DType::I8:   return static_cast<double>(static_cast<const int8_t*>(p)[idx]);
        case T0DType::U8:   return static_cast<double>(static_cast<const uint8_t*>(p)[idx]);
        case T0DType::BOOL: return static_cast<const uint8_t*>(p)[idx] ? 1.0 : 0.0;
        default: return 0.0;
    }
}

__device__ __forceinline__ int64_t t0_load_i64(const void* p, int32_t idx, T0DType dt) {
    switch (dt) {
        case T0DType::I64:  return static_cast<const int64_t*>(p)[idx];
        case T0DType::I32:  return static_cast<int64_t>(static_cast<const int32_t*>(p)[idx]);
        case T0DType::I8:   return static_cast<int64_t>(static_cast<const int8_t*>(p)[idx]);
        case T0DType::U8:   return static_cast<int64_t>(static_cast<const uint8_t*>(p)[idx]);
        case T0DType::BOOL: return static_cast<const uint8_t*>(p)[idx] ? 1LL : 0LL;
        case T0DType::F32:  return static_cast<int64_t>(static_cast<const float*>(p)[idx]);
        case T0DType::F64:  return static_cast<int64_t>(static_cast<const double*>(p)[idx]);
        case T0DType::F16:  return static_cast<int64_t>(__half2float(static_cast<const __half*>(p)[idx]));
        case T0DType::BF16: return static_cast<int64_t>(__bfloat162float(static_cast<const __nv_bfloat16*>(p)[idx]));
        default: return 0LL;
    }
}

__device__ __forceinline__ bool t0_load_bool(const void* p, int32_t idx, T0DType dt) {
    switch (dt) {
        case T0DType::BOOL: return static_cast<const uint8_t*>(p)[idx] != 0;
        case T0DType::I8:   return static_cast<const int8_t*>(p)[idx] != 0;
        case T0DType::U8:   return static_cast<const uint8_t*>(p)[idx] != 0;
        case T0DType::I32:  return static_cast<const int32_t*>(p)[idx] != 0;
        case T0DType::I64:  return static_cast<const int64_t*>(p)[idx] != 0;
        case T0DType::F32:  return static_cast<const float*>(p)[idx] != 0.0f;
        case T0DType::F64:  return static_cast<const double*>(p)[idx] != 0.0;
        case T0DType::F16:  return __half2float(static_cast<const __half*>(p)[idx]) != 0.0f;
        case T0DType::BF16: return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[idx]) != 0.0f;
        default: return false;
    }
}

__device__ __forceinline__ void t0_store_f32(void* p, int32_t idx, T0DType dt, float v) {
    switch (dt) {
        case T0DType::F32:  static_cast<float*>(p)[idx] = v; break;
        case T0DType::F64:  static_cast<double*>(p)[idx] = static_cast<double>(v); break;
        case T0DType::F16:  static_cast<__half*>(p)[idx] = __float2half_rn(v); break;
        case T0DType::BF16: static_cast<__nv_bfloat16*>(p)[idx] = __float2bfloat16_rn(v); break;
        case T0DType::I32:  static_cast<int32_t*>(p)[idx] = static_cast<int32_t>(v); break;
        case T0DType::I64:  static_cast<int64_t*>(p)[idx] = static_cast<int64_t>(v); break;
        case T0DType::I8:   static_cast<int8_t*>(p)[idx] = static_cast<int8_t>(v); break;
        case T0DType::U8:   static_cast<uint8_t*>(p)[idx] = static_cast<uint8_t>(static_cast<int64_t>(v)); break;
        case T0DType::BOOL: static_cast<uint8_t*>(p)[idx] = (v != 0.0f) ? 1 : 0; break;
        default: break;
    }
}

__device__ __forceinline__ void t0_store_f64(void* p, int32_t idx, T0DType dt, double v) {
    switch (dt) {
        case T0DType::F64:  static_cast<double*>(p)[idx] = v; break;
        case T0DType::F32:  static_cast<float*>(p)[idx] = static_cast<float>(v); break;
        case T0DType::F16:  static_cast<__half*>(p)[idx] = __float2half_rn(static_cast<float>(v)); break;
        case T0DType::BF16: static_cast<__nv_bfloat16*>(p)[idx] = __float2bfloat16_rn(static_cast<float>(v)); break;
        case T0DType::I32:  static_cast<int32_t*>(p)[idx] = static_cast<int32_t>(v); break;
        case T0DType::I64:  static_cast<int64_t*>(p)[idx] = static_cast<int64_t>(v); break;
        case T0DType::I8:   static_cast<int8_t*>(p)[idx] = static_cast<int8_t>(v); break;
        case T0DType::U8:   static_cast<uint8_t*>(p)[idx] = static_cast<uint8_t>(static_cast<int64_t>(v)); break;
        case T0DType::BOOL: static_cast<uint8_t*>(p)[idx] = (v != 0.0) ? 1 : 0; break;
        default: break;
    }
}

__device__ __forceinline__ void t0_store_i64(void* p, int32_t idx, T0DType dt, int64_t v) {
    switch (dt) {
        case T0DType::I64:  static_cast<int64_t*>(p)[idx] = v; break;
        case T0DType::I32:  static_cast<int32_t*>(p)[idx] = static_cast<int32_t>(v); break;
        case T0DType::I8:   static_cast<int8_t*>(p)[idx] = static_cast<int8_t>(v); break;
        case T0DType::U8:   static_cast<uint8_t*>(p)[idx] = static_cast<uint8_t>(v); break;
        case T0DType::BOOL: static_cast<uint8_t*>(p)[idx] = (v != 0) ? 1 : 0; break;
        case T0DType::F32:  static_cast<float*>(p)[idx] = static_cast<float>(v); break;
        case T0DType::F64:  static_cast<double*>(p)[idx] = static_cast<double>(v); break;
        case T0DType::F16:  static_cast<__half*>(p)[idx] = __float2half_rn(static_cast<float>(v)); break;
        case T0DType::BF16: static_cast<__nv_bfloat16*>(p)[idx] = __float2bfloat16_rn(static_cast<float>(v)); break;
        default: break;
    }
}

__device__ __forceinline__ float t0_max_f32(float a, float b) { return ((a > b) | (a != a)) ? a : b; }
__device__ __forceinline__ float t0_min_f32(float a, float b) { return ((a < b) | (a != a)) ? a : b; }
__device__ __forceinline__ double t0_max_f64(double a, double b) { return ((a > b) | (a != a)) ? a : b; }
__device__ __forceinline__ double t0_min_f64(double a, double b) { return ((a < b) | (a != a)) ? a : b; }

__device__ __forceinline__ int64_t t0_pow_int_i64(int64_t base, int64_t exp) {
    if (exp == 0LL) return 1LL;
    if (base == 1LL) return 1LL;
    if (base == -1LL) return (exp & 1LL) ? -1LL : 1LL;
    if (exp < 0LL) return 0LL;
    if (base == 0LL) return 0LL;
    uint64_t res = 1ULL;
    uint64_t b = static_cast<uint64_t>(base);
    uint64_t e = static_cast<uint64_t>(exp);
    while (e > 0ULL) {
        if (e & 1ULL) res *= b;
        e >>= 1;
        if (e > 0ULL) b *= b;
    }
    return static_cast<int64_t>(res);
}
__device__ __forceinline__ float t0_signed_pow_f32(float x, float y) {
    if (y == 2.0f) return x * x;
    if (y == 1.0f) return x;
    if (y == 0.0f) return 1.0f;
    if (y == 3.0f) return (x * x) * x;
    if (y == -1.0f) return 1.0f / x;
    if (x < 0.0f && ::floorf(y) == y)
        return ::powf(-x, y) * (::fmodf(y, 2.0f) != 0.0f ? -1.0f : 1.0f);
    return ::powf(x, y);
}
__device__ __forceinline__ float t0_signed_pow_f32_i64(float x, int64_t y) {
    if (y == 2LL) return x * x;
    if (y == 1LL) return x;
    if (y == 0LL) return 1.0f;
    if (y == 3LL) return (x * x) * x;
    if (y == -1LL) return 1.0f / x;
    const bool odd = (y & 1LL) != 0LL;
    if (x == 0.0f) {
        const bool neg = (::signbit(x) != 0) && odd;
        if (y < 0LL) return neg ? -CUDART_INF_F : CUDART_INF_F;
        return neg ? -0.0f : 0.0f;
    }
    if (x < 0.0f) {
        float r = ::powf(-x, static_cast<float>(y));
        return odd ? -r : r;
    }
    return ::powf(x, static_cast<float>(y));
}
__device__ __forceinline__ double t0_signed_pow_f64(double x, double y) {
    if (y == 2.0) return x * x;
    if (y == 1.0) return x;
    if (y == 0.0) return 1.0;
    if (y == 3.0) return (x * x) * x;
    if (y == -1.0) return 1.0 / x;
    if (x < 0.0 && ::floor(y) == y)
        return ::pow(-x, y) * (::fmod(y, 2.0) != 0.0 ? -1.0 : 1.0);
    return ::pow(x, y);
}
__device__ __forceinline__ double t0_signed_pow_f64_i64(double x, int64_t y) {
    if (y == 2LL) return x * x;
    if (y == 1LL) return x;
    if (y == 0LL) return 1.0;
    if (y == 3LL) return (x * x) * x;
    if (y == -1LL) return 1.0 / x;
    const bool odd = (y & 1LL) != 0LL;
    if (x == 0.0) {
        const bool neg = (::signbit(x) != 0) && odd;
        if (y < 0LL) return neg ? -CUDART_INF : CUDART_INF;
        return neg ? -0.0 : 0.0;
    }
    if (x < 0.0) {
        double r = ::pow(-x, static_cast<double>(y));
        return odd ? -r : r;
    }
    return ::pow(x, static_cast<double>(y));
}

__device__ __forceinline__ float t0_floor_div_f32(float x, float y) {
    if (y == 0.0f) return x / y;
    float mod = ::fmodf(x, y);
    float div = (x - mod) / y;
    if (mod != 0.0f && ((y < 0.0f) != (mod < 0.0f))) div -= 1.0f;
    if (div == 0.0f) return ::copysignf(0.0f, x / y);
    float fd = ::floorf(div);
    if (div - fd > 0.5f) fd += 1.0f;
    return fd;
}
__device__ __forceinline__ double t0_floor_div_f64(double x, double y) {
    if (y == 0.0) return x / y;
    double mod = ::fmod(x, y);
    double div = (x - mod) / y;
    if (mod != 0.0 && ((y < 0.0) != (mod < 0.0))) div -= 1.0;
    if (div == 0.0) return ::copysign(0.0, x / y);
    double fd = ::floor(div);
    if (div - fd > 0.5) fd += 1.0;
    return fd;
}
__device__ __forceinline__ float t0_floor_mod_f32(float x, float y) {
    float mod = ::fmodf(x, y);
    if (y == 0.0f) return mod;
    if (mod != 0.0f) { if ((y < 0.0f) != (mod < 0.0f)) mod += y; }
    else mod = ::copysignf(0.0f, y);
    return mod;
}
__device__ __forceinline__ double t0_floor_mod_f64(double x, double y) {
    double mod = ::fmod(x, y);
    if (y == 0.0) return mod;
    if (mod != 0.0) { if ((y < 0.0) != (mod < 0.0)) mod += y; }
    else mod = ::copysign(0.0, y);
    return mod;
}

template <class T>
__device__ __forceinline__ T t0_floor_div_signed(T x, T y) {
    if (y == 0) return 0;
    if (y == T(-1)) {
        typedef typename std::make_unsigned<T>::type U;
        return T(U(0) - U(x));
    }
    T q = x / y, r = x % y;
    return q - T(r != 0 && ((r < 0) != (y < 0)));
}

template <class T>
__device__ __forceinline__ T t0_floor_mod_signed(T x, T y) {
    if (y == 0 || y == T(-1)) return 0;
    T r = x % y;
    return r + T(r != 0 && ((r < 0) != (y < 0))) * y;
}

__device__ __forceinline__ bool t0_is_float(T0DType dt) {
    return dt == T0DType::F32 || dt == T0DType::F64 || dt == T0DType::F16 || dt == T0DType::BF16;
}

__device__ __forceinline__ float t0_apply_unary_f32(T0UnaryOp op, float x, T0DType ty) {
    switch (op) {
        case T0UnaryOp::Cast:
        case T0UnaryOp::Conj:     return x;
        case T0UnaryOp::Abs:      return ::fabsf(x);
        case T0UnaryOp::Negative: return -x;
        case T0UnaryOp::Relu:     return x < 0.0f ? 0.0f : x;
        case T0UnaryOp::Exp:      return ::expf(x);
        case T0UnaryOp::Log:      return ::logf(x);
        case T0UnaryOp::Log1p:    return ::log1pf(x);
        case T0UnaryOp::Sqrt:     return ::sqrtf(x);
        case T0UnaryOp::Round:    return ::rintf(x);
        case T0UnaryOp::Floor:    return ::floorf(x);
        case T0UnaryOp::Ceil:     return ::ceilf(x);
        case T0UnaryOp::RoundInt: return ::roundf(x);
        case T0UnaryOp::FloorInt: return ::floorf(x);
        case T0UnaryOp::CeilInt:  return ::ceilf(x);
        case T0UnaryOp::Sin:      return ::sinf(x);
        case T0UnaryOp::Asin:     return ::asinf(x);
        case T0UnaryOp::Sinh:     return ::sinhf(x);
        case T0UnaryOp::Asinh:    return ::asinhf(x);
        case T0UnaryOp::Cos:      return ::cosf(x);
        case T0UnaryOp::Acos:     return ::acosf(x);
        case T0UnaryOp::Cosh:     return ::coshf(x);
        case T0UnaryOp::Acosh:    return ::acoshf(x);
        case T0UnaryOp::Tan:      return ::tanf(x);
        case T0UnaryOp::Atan:     return ::atanf(x);
        case T0UnaryOp::Tanh:     return ::tanhf(x);
        case T0UnaryOp::Atanh:    return ::atanhf(x);
        case T0UnaryOp::Sigmoid: {
            return 1.0f / (1.0f + ::expf(-x));
        }
        case T0UnaryOp::Erf:      return ::erff(x);
        case T0UnaryOp::Erfinv:   return ::erfinvf(x);
        default: return x;
    }
}

__device__ __forceinline__ double t0_apply_unary_f64(T0UnaryOp op, double x) {
    switch (op) {
        case T0UnaryOp::Cast:
        case T0UnaryOp::Conj:     return x;
        case T0UnaryOp::Abs:      return ::fabs(x);
        case T0UnaryOp::Negative: return -x;
        case T0UnaryOp::Relu:     return x < 0.0 ? 0.0 : x;
        case T0UnaryOp::Exp:      return ::exp(x);
        case T0UnaryOp::Log:      return ::log(x);
        case T0UnaryOp::Log1p:    return ::log1p(x);
        case T0UnaryOp::Sqrt:     return ::sqrt(x);
        case T0UnaryOp::Round:    return ::rint(x);
        case T0UnaryOp::Floor:    return ::floor(x);
        case T0UnaryOp::Ceil:     return ::ceil(x);
        case T0UnaryOp::RoundInt: return ::round(x);
        case T0UnaryOp::FloorInt: return ::floor(x);
        case T0UnaryOp::CeilInt:  return ::ceil(x);
        case T0UnaryOp::Sin:      return ::sin(x);
        case T0UnaryOp::Asin:     return ::asin(x);
        case T0UnaryOp::Sinh:     return ::sinh(x);
        case T0UnaryOp::Asinh:    return ::asinh(x);
        case T0UnaryOp::Cos:      return ::cos(x);
        case T0UnaryOp::Acos:     return ::acos(x);
        case T0UnaryOp::Cosh:     return ::cosh(x);
        case T0UnaryOp::Acosh:    return ::acosh(x);
        case T0UnaryOp::Tan:      return ::tan(x);
        case T0UnaryOp::Atan:     return ::atan(x);
        case T0UnaryOp::Tanh:     return ::tanh(x);
        case T0UnaryOp::Atanh:    return ::atanh(x);
        case T0UnaryOp::Sigmoid:  return 1.0 / (1.0 + ::exp(-x));
        case T0UnaryOp::Erf:      return ::erf(x);
        case T0UnaryOp::Erfinv:   return ::erfinv(x);
        default: return x;
    }
}

__global__ void k_fill_scalar(void* dst, int dsize, uint64_t raw_bytes, int32_t count) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < count; i += stride) {
        switch (dsize) {
            case 1: static_cast<uint8_t*>(dst)[i] = static_cast<uint8_t>(raw_bytes); break;
            case 2: static_cast<uint16_t*>(dst)[i] = static_cast<uint16_t>(raw_bytes); break;
            case 4: static_cast<uint32_t*>(dst)[i] = static_cast<uint32_t>(raw_bytes); break;
            case 8: static_cast<uint64_t*>(dst)[i] = raw_bytes; break;
        }
    }
}

__global__ void k_unary_f32_contig(T0UnaryOp op, const float* x, float* y, int32_t num) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < num; i += stride) {
        y[i] = t0_apply_unary_f32(op, x[i], T0DType::F32);
    }
}

__global__ void k_unary_generic(T0UnaryOp op, T0DType tx, T0DType ty,
                                const void* x, void* y, T0ShapeMeta meta) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i64 = tid; i64 < meta.num; i64 += stride) {
        const int32_t i = static_cast<int32_t>(i64);
        int32_t xi = meta.xstrided ? t0_offset(i, meta, meta.xstride) : i;
        if (op == T0UnaryOp::LogicalNot) {
            static_cast<uint8_t*>(y)[i] = t0_load_bool(x, xi, tx) ? 0 : 1;
        } else if (op == T0UnaryOp::BitwiseNot) {
            if (ty == T0DType::BOOL) {
                static_cast<uint8_t*>(y)[i] = t0_load_bool(x, xi, tx) ? 0 : 1;
            } else {
                t0_store_i64(y, i, ty, ~t0_load_i64(x, xi, tx));
            }
        } else if (op == T0UnaryOp::Cast && ty == T0DType::BOOL) {
            static_cast<uint8_t*>(y)[i] = t0_load_bool(x, xi, tx) ? 1 : 0;
        } else if (ty == T0DType::F64 || (op == T0UnaryOp::Cast && tx == T0DType::F64)) {
            t0_store_f64(y, i, ty, t0_apply_unary_f64(op, t0_load_f64(x, xi, tx)));
        } else if (t0_is_float(ty) || op == T0UnaryOp::RoundInt || op == T0UnaryOp::FloorInt || op == T0UnaryOp::CeilInt) {
            t0_store_f32(y, i, ty, t0_apply_unary_f32(op, t0_load_f32(x, xi, tx), ty));
        } else {
            int64_t v = t0_load_i64(x, xi, tx);
            if (op == T0UnaryOp::Abs) v = (v < 0) ? (int64_t)(0ULL - (uint64_t)v) : v;
            else if (op == T0UnaryOp::Negative) v = (int64_t)(0ULL - (uint64_t)v);
            else if (op == T0UnaryOp::Relu) v = (v > 0) ? v : 0;
            t0_store_i64(y, i, ty, v);
        }
    }
}

__global__ void k_binary_f32_contig(T0BinaryOp op, const float* x, const float* y, float* z, int32_t num) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < num; i += stride) {
        float a = x[i], b = y[i], r = 0.0f;
        switch (op) {
            case T0BinaryOp::Add:         r = a + b; break;
            case T0BinaryOp::Subtract:    r = a - b; break;
            case T0BinaryOp::Multiply:    r = a * b; break;
            case T0BinaryOp::Divide:      r = a / b; break;
            case T0BinaryOp::FloorDivide: r = t0_floor_div_f32(a, b); break;
            case T0BinaryOp::Mod:         r = t0_floor_mod_f32(a, b); break;
            case T0BinaryOp::Fmod:        r = ::fmodf(a, b); break;
            case T0BinaryOp::Pow:         r = t0_signed_pow_f32(a, b); break;
            case T0BinaryOp::Maximum:     r = t0_max_f32(a, b); break;
            case T0BinaryOp::Minimum:     r = t0_min_f32(a, b); break;
            default: break;
        }
        z[i] = r;
    }
}

__global__ void k_binary_generic(T0BinaryOp op, T0DType tx, T0DType ty, T0DType tz,
                                 const void* x, const void* y, void* z, T0ShapeMeta meta) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i64 = tid; i64 < meta.num; i64 += stride) {
        const int32_t i = static_cast<int32_t>(i64);
        int32_t xi = meta.xstrided ? t0_offset(i, meta, meta.xstride) : i;
        int32_t yi = meta.ystrided ? t0_offset(i, meta, meta.ystride) : i;

        if (op == T0BinaryOp::LogicalAnd || op == T0BinaryOp::LogicalOr || op == T0BinaryOp::LogicalXor) {
            bool a = t0_load_bool(x, xi, tx);
            bool b = t0_load_bool(y, yi, ty);
            bool r = (op == T0BinaryOp::LogicalAnd) ? (a && b)
                   : (op == T0BinaryOp::LogicalOr)  ? (a || b) : (a != b);
            static_cast<uint8_t*>(z)[i] = r ? 1 : 0;
            continue;
        }
        if (op == T0BinaryOp::Less || op == T0BinaryOp::LessEqual ||
            op == T0BinaryOp::Greater || op == T0BinaryOp::GreaterEqual ||
            op == T0BinaryOp::Equal || op == T0BinaryOp::NotEqual) {
            bool r = false;
            if (tx == T0DType::F64 || ty == T0DType::F64) {
                double a = t0_load_f64(x, xi, tx), b = t0_load_f64(y, yi, ty);
                switch (op) {
                    case T0BinaryOp::Less:         r = a < b; break;
                    case T0BinaryOp::LessEqual:    r = a <= b; break;
                    case T0BinaryOp::Greater:      r = a > b; break;
                    case T0BinaryOp::GreaterEqual: r = a >= b; break;
                    case T0BinaryOp::Equal:        r = a == b; break;
                    case T0BinaryOp::NotEqual:     r = a != b; break;
                    default: break;
                }
            } else if (t0_is_float(tx) || t0_is_float(ty)) {
                float a = t0_load_f32(x, xi, tx), b = t0_load_f32(y, yi, ty);
                switch (op) {
                    case T0BinaryOp::Less:         r = a < b; break;
                    case T0BinaryOp::LessEqual:    r = a <= b; break;
                    case T0BinaryOp::Greater:      r = a > b; break;
                    case T0BinaryOp::GreaterEqual: r = a >= b; break;
                    case T0BinaryOp::Equal:        r = a == b; break;
                    case T0BinaryOp::NotEqual:     r = a != b; break;
                    default: break;
                }
            } else {
                int64_t a = t0_load_i64(x, xi, tx), b = t0_load_i64(y, yi, ty);
                switch (op) {
                    case T0BinaryOp::Less:         r = a < b; break;
                    case T0BinaryOp::LessEqual:    r = a <= b; break;
                    case T0BinaryOp::Greater:      r = a > b; break;
                    case T0BinaryOp::GreaterEqual: r = a >= b; break;
                    case T0BinaryOp::Equal:        r = a == b; break;
                    case T0BinaryOp::NotEqual:     r = a != b; break;
                    default: break;
                }
            }
            static_cast<uint8_t*>(z)[i] = r ? 1 : 0;
            continue;
        }

        if (tz == T0DType::F64) {
            double a = t0_load_f64(x, xi, tx), b = t0_load_f64(y, yi, ty), r = 0.0;
            switch (op) {
                case T0BinaryOp::Add:         r = a + b; break;
                case T0BinaryOp::Subtract:    r = a - b; break;
                case T0BinaryOp::Multiply:    r = a * b; break;
                case T0BinaryOp::Divide:      r = a / b; break;
                case T0BinaryOp::FloorDivide: r = t0_floor_div_f64(a, b); break;
                case T0BinaryOp::Mod:         r = t0_floor_mod_f64(a, b); break;
                case T0BinaryOp::Fmod:        r = ::fmod(a, b); break;
                case T0BinaryOp::Pow:         r = t0_is_float(ty) ? t0_signed_pow_f64(a, b) : t0_signed_pow_f64_i64(a, t0_load_i64(y, yi, ty)); break;
                case T0BinaryOp::Maximum:     r = t0_max_f64(a, b); break;
                case T0BinaryOp::Minimum:     r = t0_min_f64(a, b); break;
                default: break;
            }
            static_cast<double*>(z)[i] = r;
        } else if (t0_is_float(tz)) {
            float a = t0_load_f32(x, xi, tx), b = t0_load_f32(y, yi, ty), r = 0.0f;
            switch (op) {
                case T0BinaryOp::Add:         r = a + b; break;
                case T0BinaryOp::Subtract:    r = a - b; break;
                case T0BinaryOp::Multiply:    r = a * b; break;
                case T0BinaryOp::Divide:      r = a / b; break;
                case T0BinaryOp::FloorDivide: r = t0_floor_div_f32(a, b); break;
                case T0BinaryOp::Mod:         r = t0_floor_mod_f32(a, b); break;
                case T0BinaryOp::Fmod:        r = ::fmodf(a, b); break;
                case T0BinaryOp::Pow:         r = t0_is_float(ty) ? t0_signed_pow_f32(a, b) : t0_signed_pow_f32_i64(a, t0_load_i64(y, yi, ty)); break;
                case T0BinaryOp::Maximum:     r = t0_max_f32(a, b); break;
                case T0BinaryOp::Minimum:     r = t0_min_f32(a, b); break;
                default: break;
            }
            t0_store_f32(z, i, tz, r);
        } else if (tz == T0DType::I32) {
            int32_t a = static_cast<int32_t>(t0_load_i64(x, xi, tx));
            int32_t b = static_cast<int32_t>(t0_load_i64(y, yi, ty));
            int32_t r = 0;
            switch (op) {
                case T0BinaryOp::Add:         r = a + b; break;
                case T0BinaryOp::Subtract:    r = a - b; break;
                case T0BinaryOp::Multiply:    r = a * b; break;
                case T0BinaryOp::FloorDivide: r = t0_floor_div_signed<int32_t>(a, b); break;
                case T0BinaryOp::Mod:         r = t0_floor_mod_signed<int32_t>(a, b); break;
                case T0BinaryOp::Fmod:        r = (b == 0 || b == -1) ? 0 : (a % b); break;
                case T0BinaryOp::Pow:         r = static_cast<int32_t>(t0_pow_int_i64(t0_load_i64(x, xi, tx), t0_load_i64(y, yi, ty))); break;
                case T0BinaryOp::Maximum:     r = a > b ? a : b; break;
                case T0BinaryOp::Minimum:     r = a < b ? a : b; break;
                case T0BinaryOp::BitwiseAnd:  r = a & b; break;
                case T0BinaryOp::BitwiseOr:   r = a | b; break;
                case T0BinaryOp::BitwiseXor:  r = a ^ b; break;
                case T0BinaryOp::LeftShift:   r = a << b; break;
                case T0BinaryOp::RightShift:  r = a >> b; break;
                default: break;
            }
            static_cast<int32_t*>(z)[i] = r;
        } else if (tz == T0DType::I64) {
            int64_t a = t0_load_i64(x, xi, tx);
            int64_t b = t0_load_i64(y, yi, ty);
            int64_t r = 0;
            switch (op) {
                case T0BinaryOp::Add:         r = a + b; break;
                case T0BinaryOp::Subtract:    r = a - b; break;
                case T0BinaryOp::Multiply:    r = a * b; break;
                case T0BinaryOp::FloorDivide: r = t0_floor_div_signed<int64_t>(a, b); break;
                case T0BinaryOp::Mod:         r = t0_floor_mod_signed<int64_t>(a, b); break;
                case T0BinaryOp::Fmod:        r = (b == 0 || b == -1) ? 0 : (a % b); break;
                case T0BinaryOp::Pow:         r = t0_pow_int_i64(a, b); break;
                case T0BinaryOp::Maximum:     r = a > b ? a : b; break;
                case T0BinaryOp::Minimum:     r = a < b ? a : b; break;
                case T0BinaryOp::BitwiseAnd:  r = a & b; break;
                case T0BinaryOp::BitwiseOr:   r = a | b; break;
                case T0BinaryOp::BitwiseXor:  r = a ^ b; break;
                case T0BinaryOp::LeftShift:   r = a << b; break;
                case T0BinaryOp::RightShift:  r = a >> b; break;
                default: break;
            }
            static_cast<int64_t*>(z)[i] = r;
        } else if (tz == T0DType::BOOL) {
            bool a = t0_load_bool(x, xi, tx);
            bool b = t0_load_bool(y, yi, ty);
            bool r = false;
            switch (op) {
                case T0BinaryOp::Add:
                case T0BinaryOp::BitwiseOr:
                case T0BinaryOp::Maximum:     r = a || b; break;
                case T0BinaryOp::Multiply:
                case T0BinaryOp::BitwiseAnd:
                case T0BinaryOp::Minimum:     r = a && b; break;
                case T0BinaryOp::BitwiseXor:
                case T0BinaryOp::Subtract:    r = a != b; break;
                default: r = false; break;
            }
            static_cast<uint8_t*>(z)[i] = r ? 1 : 0;
        } else {
            // I8 or U8
            int32_t a = static_cast<int32_t>(t0_load_i64(x, xi, tx));
            int32_t b = static_cast<int32_t>(t0_load_i64(y, yi, ty));
            int32_t r = 0;
            switch (op) {
                case T0BinaryOp::Add:         r = a + b; break;
                case T0BinaryOp::Subtract:    r = a - b; break;
                case T0BinaryOp::Multiply:    r = a * b; break;
                case T0BinaryOp::FloorDivide:
                    if (tz == T0DType::I8) r = t0_floor_div_signed<int8_t>((int8_t)a, (int8_t)b);
                    else r = (b == 0) ? 0 : ((uint8_t)a / (uint8_t)b);
                    break;
                case T0BinaryOp::Mod:
                    if (tz == T0DType::I8) r = t0_floor_mod_signed<int8_t>((int8_t)a, (int8_t)b);
                    else r = (b == 0) ? 0 : ((uint8_t)a % (uint8_t)b);
                    break;
                case T0BinaryOp::Fmod:
                    if (tz == T0DType::I8) r = (b == 0 || (int8_t)b == -1) ? 0 : ((int8_t)a % (int8_t)b);
                    else r = (b == 0) ? 0 : ((uint8_t)a % (uint8_t)b);
                    break;
                case T0BinaryOp::Pow:         r = static_cast<int32_t>(t0_pow_int_i64(t0_load_i64(x, xi, tx), t0_load_i64(y, yi, ty))); break;
                case T0BinaryOp::Maximum:     r = a > b ? a : b; break;
                case T0BinaryOp::Minimum:     r = a < b ? a : b; break;
                case T0BinaryOp::BitwiseAnd:  r = a & b; break;
                case T0BinaryOp::BitwiseOr:   r = a | b; break;
                case T0BinaryOp::BitwiseXor:  r = a ^ b; break;
                case T0BinaryOp::LeftShift:   r = a << b; break;
                case T0BinaryOp::RightShift:  r = (tz == T0DType::I8) ? ((int8_t)a >> b) : ((uint8_t)a >> b); break;
                default: break;
            }
            t0_store_i64(z, i, tz, r);
        }
    }
}

__global__ void k_ternary_generic(T0DType tc, T0DType tx, T0DType ty, T0DType tz,
                                  const void* cond, const void* x, const void* y, void* z,
                                  T0ShapeMeta meta) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i64 = tid; i64 < meta.num; i64 += stride) {
        const int32_t i = static_cast<int32_t>(i64);
        int32_t ci = meta.cstrided ? t0_offset(i, meta, meta.cstride) : i;
        int32_t xi = meta.xstrided ? t0_offset(i, meta, meta.xstride) : i;
        int32_t yi = meta.ystrided ? t0_offset(i, meta, meta.ystride) : i;
        bool c = t0_load_bool(cond, ci, tc);
        if (tz == T0DType::F64) {
            static_cast<double*>(z)[i] = c ? t0_load_f64(x, xi, tx) : t0_load_f64(y, yi, ty);
        } else if (t0_is_float(tz)) {
            t0_store_f32(z, i, tz, c ? t0_load_f32(x, xi, tx) : t0_load_f32(y, yi, ty));
        } else if (tz == T0DType::BOOL) {
            static_cast<uint8_t*>(z)[i] = (c ? t0_load_bool(x, xi, tx) : t0_load_bool(y, yi, ty)) ? 1 : 0;
        } else {
            t0_store_i64(z, i, tz, c ? t0_load_i64(x, xi, tx) : t0_load_i64(y, yi, ty));
        }
    }
}

__global__ void k_broadcast_generic(T0DType tx, const void* x, void* z, T0ShapeMeta meta) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i64 = tid; i64 < meta.num; i64 += stride) {
        const int32_t i = static_cast<int32_t>(i64);
        int32_t xi = meta.xstrided ? t0_offset(i, meta, meta.xstride) : 0;
        switch (tx) {
            case T0DType::BOOL:
            case T0DType::I8:
            case T0DType::U8:
                static_cast<uint8_t*>(z)[i] = static_cast<const uint8_t*>(x)[xi]; break;
            case T0DType::F16:
            case T0DType::BF16:
                static_cast<uint16_t*>(z)[i] = static_cast<const uint16_t*>(x)[xi]; break;
            case T0DType::F32:
            case T0DType::I32:
                static_cast<uint32_t*>(z)[i] = static_cast<const uint32_t*>(x)[xi]; break;
            case T0DType::F64:
            case T0DType::I64:
                static_cast<uint64_t*>(z)[i] = static_cast<const uint64_t*>(x)[xi]; break;
            default: break;
        }
    }
}

__device__ __forceinline__ int32_t t0_red_base_offset(int32_t out_idx, const T0ReduceMeta& m) {
    const uint32_t uidx = static_cast<uint32_t>(out_idx);
    int32_t off = 0;
    for (int32_t d = 0; d < m.out_rank; ++d) {
        if (m.out_xstride[d] == 0) continue;
        uint32_t c;
        if (m.out_rank == 1) c = uidx;
        else if (d == 0) c = t0_udiv(uidx, static_cast<uint32_t>(m.out_above[0]), m.out_above_recip[0]);
        else if (d == m.out_rank - 1) c = t0_umod(uidx, static_cast<uint32_t>(m.out_shape[d]), m.out_shape_recip[d]);
        else {
            uint32_t q = t0_udiv(uidx, static_cast<uint32_t>(m.out_above[d]), m.out_above_recip[d]);
            c = t0_umod(q, static_cast<uint32_t>(m.out_shape[d]), m.out_shape_recip[d]);
        }
        off += static_cast<int32_t>(c) * m.out_xstride[d];
    }
    return off;
}

__device__ __forceinline__ int32_t t0_red_step_offset(int32_t red_idx, const T0ReduceMeta& m) {
    if (m.red_rank == 1) return red_idx * m.red_xstride[0];
    const uint32_t uidx = static_cast<uint32_t>(red_idx);
    int32_t off = 0;
    for (int32_t d = 0; d < m.red_rank; ++d) {
        if (m.red_xstride[d] == 0) continue;
        uint32_t c;
        if (d == 0) c = t0_udiv(uidx, static_cast<uint32_t>(m.red_above[0]), m.red_above_recip[0]);
        else if (d == m.red_rank - 1) c = t0_umod(uidx, static_cast<uint32_t>(m.red_shape[d]), m.red_shape_recip[d]);
        else {
            uint32_t q = t0_udiv(uidx, static_cast<uint32_t>(m.red_above[d]), m.red_above_recip[d]);
            c = t0_umod(q, static_cast<uint32_t>(m.red_shape[d]), m.red_shape_recip[d]);
        }
        off += static_cast<int32_t>(c) * m.red_xstride[d];
    }
    return off;
}

__device__ __forceinline__ double t0_reduce_init_f64(T0ReduceOp op) {
    switch (op) {
        case T0ReduceOp::Add:
        case T0ReduceOp::Mean:     return 0.0;
        case T0ReduceOp::Multiply: return 1.0;
        case T0ReduceOp::Maximum:  return -CUDART_INF;
        case T0ReduceOp::Minimum:  return CUDART_INF;
        default: return 0.0;
    }
}

__device__ __forceinline__ double t0_reduce_combine_f64(T0ReduceOp op, double a, double b) {
    switch (op) {
        case T0ReduceOp::Add:
        case T0ReduceOp::Mean:     return a + b;
        case T0ReduceOp::Multiply: return a * b;
        case T0ReduceOp::Maximum:  return t0_max_f64(a, b);
        case T0ReduceOp::Minimum:  return t0_min_f64(a, b);
        default: return a;
    }
}

__device__ __forceinline__ int64_t t0_reduce_init_i64(T0ReduceOp op, T0DType ty) {
    switch (op) {
        case T0ReduceOp::Add:
        case T0ReduceOp::LogicalOr:
        case T0ReduceOp::LogicalXor:
        case T0ReduceOp::BitwiseOr:
        case T0ReduceOp::BitwiseXor: return 0LL;
        case T0ReduceOp::Multiply:
        case T0ReduceOp::LogicalAnd: return 1LL;
        case T0ReduceOp::BitwiseAnd: return -1LL;
        case T0ReduceOp::Maximum:
            if (ty == T0DType::I8) return -128LL;
            if (ty == T0DType::U8 || ty == T0DType::BOOL) return 0LL;
            if (ty == T0DType::I32) return -2147483648LL;
            return (-9223372036854775807LL - 1LL);
        case T0ReduceOp::Minimum:
            if (ty == T0DType::I8) return 127LL;
            if (ty == T0DType::U8) return 255LL;
            if (ty == T0DType::BOOL) return 1LL;
            if (ty == T0DType::I32) return 2147483647LL;
            return 9223372036854775807LL;
        default: return 0LL;
    }
}

__device__ __forceinline__ int64_t t0_reduce_combine_i64(T0ReduceOp op, int64_t a, int64_t b) {
    switch (op) {
        case T0ReduceOp::Add:        return (int64_t)((uint64_t)a + (uint64_t)b);
        case T0ReduceOp::Multiply:   return (int64_t)((uint64_t)a * (uint64_t)b);
        case T0ReduceOp::Maximum:    return a > b ? a : b;
        case T0ReduceOp::Minimum:    return a < b ? a : b;
        case T0ReduceOp::LogicalAnd: return (a && b) ? 1LL : 0LL;
        case T0ReduceOp::LogicalOr:  return (a || b) ? 1LL : 0LL;
        case T0ReduceOp::LogicalXor: return ((a != 0) != (b != 0)) ? 1LL : 0LL;
        case T0ReduceOp::BitwiseAnd: return a & b;
        case T0ReduceOp::BitwiseOr:  return a | b;
        case T0ReduceOp::BitwiseXor: return a ^ b;
        default: return a;
    }
}

__device__ __forceinline__ float t0_reduce_init_f32(T0ReduceOp op) {
    switch (op) {
        case T0ReduceOp::Add:
        case T0ReduceOp::Mean:     return 0.0f;
        case T0ReduceOp::Multiply: return 1.0f;
        case T0ReduceOp::Maximum:  return -CUDART_INF_F;
        case T0ReduceOp::Minimum:  return CUDART_INF_F;
        default:                   return 0.0f;
    }
}

__device__ __forceinline__ float t0_reduce_combine_f32(T0ReduceOp op, float a, float b) {
    switch (op) {
        case T0ReduceOp::Add:
        case T0ReduceOp::Mean:     return a + b;
        case T0ReduceOp::Multiply: return a * b;
        case T0ReduceOp::Maximum:  return t0_max_f32(a, b);
        case T0ReduceOp::Minimum:  return t0_min_f32(a, b);
        default:                   return a;
    }
}

// Native FP32 block-parallel reduction using warp shuffles (1 __syncthreads
// instead of 8 and FP32 throughput instead of 1/64-rate FP64 on consumer GPUs).
__global__ void k_reduce_block_f32(T0ReduceOp op, const float* __restrict__ x,
                                   float* __restrict__ y, T0ReduceMeta m) {
    __shared__ float s_warp[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t out_idx64 = blockIdx.x; out_idx64 < m.out_num; out_idx64 += gridDim.x) {
        const int32_t out_idx = static_cast<int32_t>(out_idx64);
        if (m.red_num == 0) {
            if (tid == 0) {
                y[out_idx] = (op == T0ReduceOp::Mean) ? ::nanf("") : t0_reduce_init_f32(op);
            }
            continue;
        }
        const int32_t base = t0_red_base_offset(out_idx, m);
        float acc = t0_reduce_init_f32(op);
        for (int64_t r64 = tid; r64 < m.red_num; r64 += blockDim.x) {
            acc = t0_reduce_combine_f32(op, acc, x[base + t0_red_step_offset(static_cast<int32_t>(r64), m)]);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            acc = t0_reduce_combine_f32(op, acc, __shfl_down_sync(0xffffffffu, acc, d));
        }
        if (lane == 0) s_warp[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_warp[lane] : t0_reduce_init_f32(op);
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                v = t0_reduce_combine_f32(op, v, __shfl_down_sync(0xffffffffu, v, d));
            }
            if (lane == 0) {
                if (op == T0ReduceOp::Mean) v /= (float)m.red_num;
                y[out_idx] = v;
            }
        }
        __syncthreads();
    }
}

__global__ void k_reduce_thread_f32(T0ReduceOp op, const float* __restrict__ x,
                                    float* __restrict__ y, T0ReduceMeta m) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t out_idx64 = tid; out_idx64 < m.out_num; out_idx64 += stride) {
        const int32_t out_idx = static_cast<int32_t>(out_idx64);
        if (m.red_num == 0) {
            y[out_idx] = (op == T0ReduceOp::Mean) ? ::nanf("") : t0_reduce_init_f32(op);
            continue;
        }
        int32_t base = t0_red_base_offset(out_idx, m);
        float acc = t0_reduce_init_f32(op);
        for (int32_t r = 0; r < m.red_num; ++r) {
            acc = t0_reduce_combine_f32(op, acc, x[base + t0_red_step_offset(r, m)]);
        }
        if (op == T0ReduceOp::Mean) acc /= (float)m.red_num;
        y[out_idx] = acc;
    }
}

// Block-parallel reduction: 1 block of 256 threads per output slot (loops over out_idx if > gridDim.x).
__global__ void k_reduce_block(T0ReduceOp op, T0DType tx, T0DType ty,
                               const void* x, void* y, T0ReduceMeta m) {
    const bool is_logical = (op == T0ReduceOp::LogicalAnd || op == T0ReduceOp::LogicalOr || op == T0ReduceOp::LogicalXor);
    const bool use_float = !is_logical && t0_is_float(ty);

    __shared__ double s_f64[256];
    __shared__ int64_t s_i64[256];
    const int tid = threadIdx.x;

    for (int64_t out_idx64 = blockIdx.x; out_idx64 < m.out_num; out_idx64 += gridDim.x) {
        const int32_t out_idx = static_cast<int32_t>(out_idx64);
        if (m.red_num == 0) {
            if (tid == 0) {
                if (op == T0ReduceOp::Mean) {
                    t0_store_f64(y, out_idx, ty, (double)::nanf(""));
                } else if (use_float) {
                    t0_store_f64(y, out_idx, ty, t0_reduce_init_f64(op));
                } else {
                    t0_store_i64(y, out_idx, ty, t0_reduce_init_i64(op, ty));
                }
            }
            __syncthreads();
            continue;
        }
        const int32_t base = t0_red_base_offset(out_idx, m);
        if (use_float) {
            double acc = t0_reduce_init_f64(op);
            for (int64_t r64 = tid; r64 < m.red_num; r64 += blockDim.x) {
                const int32_t r = static_cast<int32_t>(r64);
                double v = t0_load_f64(x, base + t0_red_step_offset(r, m), tx);
                acc = t0_reduce_combine_f64(op, acc, v);
                if (op == T0ReduceOp::Multiply && ty == T0DType::F16) {
                    acc = (double)__half2float(__float2half_rn((float)acc));
                } else if (op == T0ReduceOp::Multiply && ty == T0DType::BF16) {
                    acc = (double)__bfloat162float(__float2bfloat16_rn((float)acc));
                }
            }
            s_f64[tid] = acc;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) {
                    double v = t0_reduce_combine_f64(op, s_f64[tid], s_f64[tid + s]);
                    if (op == T0ReduceOp::Multiply && ty == T0DType::F16)
                        v = (double)__half2float(__float2half_rn((float)v));
                    else if (op == T0ReduceOp::Multiply && ty == T0DType::BF16)
                        v = (double)__bfloat162float(__float2bfloat16_rn((float)v));
                    s_f64[tid] = v;
                }
                __syncthreads();
            }
            if (tid == 0) {
                double res = s_f64[0];
                if (op == T0ReduceOp::Mean) res /= (double)m.red_num;
                t0_store_f64(y, out_idx, ty, res);
            }
        } else {
            int64_t acc = t0_reduce_init_i64(op, ty);
            for (int64_t r64 = tid; r64 < m.red_num; r64 += blockDim.x) {
                int32_t off = base + t0_red_step_offset(static_cast<int32_t>(r64), m);
                int64_t v = is_logical ? (t0_load_bool(x, off, tx) ? 1LL : 0LL) : t0_load_i64(x, off, tx);
                acc = t0_reduce_combine_i64(op, acc, v);
            }
            s_i64[tid] = acc;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) s_i64[tid] = t0_reduce_combine_i64(op, s_i64[tid], s_i64[tid + s]);
                __syncthreads();
            }
            if (tid == 0) {
                t0_store_i64(y, out_idx, ty, s_i64[0]);
            }
        }
        __syncthreads();
    }
}

// One-thread-per-output reduction for large out_num with small red_num.
__global__ void k_reduce_thread(T0ReduceOp op, T0DType tx, T0DType ty,
                                const void* x, void* y, T0ReduceMeta m) {
    const bool is_logical = (op == T0ReduceOp::LogicalAnd || op == T0ReduceOp::LogicalOr || op == T0ReduceOp::LogicalXor);
    const bool use_float = !is_logical && t0_is_float(ty);
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t out_idx64 = tid; out_idx64 < m.out_num; out_idx64 += stride) {
        const int32_t out_idx = static_cast<int32_t>(out_idx64);
        if (m.red_num == 0) {
            if (op == T0ReduceOp::Mean) t0_store_f64(y, out_idx, ty, (double)::nanf(""));
            else if (use_float) t0_store_f64(y, out_idx, ty, t0_reduce_init_f64(op));
            else t0_store_i64(y, out_idx, ty, t0_reduce_init_i64(op, ty));
            continue;
        }
        int32_t base = t0_red_base_offset(out_idx, m);
        if (use_float) {
            double acc = t0_reduce_init_f64(op);
            for (int32_t r = 0; r < m.red_num; ++r) {
                double v = t0_load_f64(x, base + t0_red_step_offset(r, m), tx);
                acc = t0_reduce_combine_f64(op, acc, v);
                if (op == T0ReduceOp::Multiply && ty == T0DType::F16)
                    acc = (double)__half2float(__float2half_rn((float)acc));
                else if (op == T0ReduceOp::Multiply && ty == T0DType::BF16)
                    acc = (double)__bfloat162float(__float2bfloat16_rn((float)acc));
            }
            if (op == T0ReduceOp::Mean) acc /= (double)m.red_num;
            t0_store_f64(y, out_idx, ty, acc);
        } else {
            int64_t acc = t0_reduce_init_i64(op, ty);
            for (int32_t r = 0; r < m.red_num; ++r) {
                int32_t off = base + t0_red_step_offset(r, m);
                int64_t v = is_logical ? (t0_load_bool(x, off, tx) ? 1LL : 0LL) : t0_load_i64(x, off, tx);
                acc = t0_reduce_combine_i64(op, acc, v);
            }
            t0_store_i64(y, out_idx, ty, acc);
        }
    }
}

__device__ __forceinline__ float t0_apply_binary_f32(T0BinaryOp op, float a, float b) {
    switch (op) {
        case T0BinaryOp::Add:         return a + b;
        case T0BinaryOp::Subtract:    return a - b;
        case T0BinaryOp::Multiply:    return a * b;
        case T0BinaryOp::Divide:      return a / b;
        case T0BinaryOp::FloorDivide: return t0_floor_div_f32(a, b);
        case T0BinaryOp::Mod:         return t0_floor_mod_f32(a, b);
        case T0BinaryOp::Fmod:        return ::fmodf(a, b);
        case T0BinaryOp::Pow:         return t0_signed_pow_f32(a, b);
        case T0BinaryOp::Maximum:     return t0_max_f32(a, b);
        case T0BinaryOp::Minimum:     return t0_min_f32(a, b);
        default:                      return 0.0f;
    }
}

template <T0DType DT>
struct T0VecTraits;

template <>
struct T0VecTraits<T0DType::F32> {
    using Elem = float;
    using Vec = float4;
    using BoolVec = uchar4;
    static constexpr int V = 4;
    __device__ __forceinline__ static float to_f32(float v) { return v; }
    __device__ __forceinline__ static float from_f32(float v) { return v; }
};

template <>
struct T0VecTraits<T0DType::F16> {
    using Elem = __half;
    using Vec = uint4;
    using BoolVec = uint2;
    static constexpr int V = 8;
    __device__ __forceinline__ static float to_f32(__half v) { return __half2float(v); }
    __device__ __forceinline__ static __half from_f32(float v) { return __float2half_rn(v); }
};

template <>
struct T0VecTraits<T0DType::BF16> {
    using Elem = __nv_bfloat16;
    using Vec = uint4;
    using BoolVec = uint2;
    static constexpr int V = 8;
    __device__ __forceinline__ static float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from_f32(float v) { return __float2bfloat16_rn(v); }
};

__device__ __forceinline__ uint4 t0_splat_u4(int dsize, uint64_t raw_bytes) {
    uint32_t w0 = 0, w1 = 0;
    if (dsize == 1) {
        uint32_t b = static_cast<uint32_t>(raw_bytes & 0xffu);
        w0 = b | (b << 8) | (b << 16) | (b << 24);
        w1 = w0;
    } else if (dsize == 2) {
        uint32_t h = static_cast<uint32_t>(raw_bytes & 0xffffu);
        w0 = h | (h << 16);
        w1 = w0;
    } else if (dsize == 4) {
        w0 = static_cast<uint32_t>(raw_bytes & 0xffffffffu);
        w1 = w0;
    } else {
        w0 = static_cast<uint32_t>(raw_bytes & 0xffffffffu);
        w1 = static_cast<uint32_t>(raw_bytes >> 32);
    }
    return make_uint4(w0, w1, w0, w1);
}

__global__ void __launch_bounds__(256) k_fill_scalar_vec16(void* dst, int dsize, uint64_t raw_bytes,
                                                           int32_t count, int32_t vec_num) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4 packed = t0_splat_u4(dsize, raw_bytes);
    uint4* dst_v = static_cast<uint4*>(dst);
    for (int64_t vi = tid; vi < vec_num; vi += stride) {
        dst_v[vi] = packed;
    }
    const int64_t elems_per_vec = 16 / dsize;
    const int64_t tail_start = static_cast<int64_t>(vec_num) * elems_per_vec;
    const int64_t remaining = static_cast<int64_t>(count) - tail_start;
    for (int64_t t = tid; t < remaining; t += stride) {
        const int64_t i = tail_start + t;
        switch (dsize) {
            case 1: static_cast<uint8_t*>(dst)[i] = static_cast<uint8_t>(raw_bytes); break;
            case 2: static_cast<uint16_t*>(dst)[i] = static_cast<uint16_t>(raw_bytes); break;
            case 4: static_cast<uint32_t*>(dst)[i] = static_cast<uint32_t>(raw_bytes); break;
            case 8: static_cast<uint64_t*>(dst)[i] = raw_bytes; break;
        }
    }
}

template <T0DType DT>
__global__ void __launch_bounds__(256) k_unary_vec(T0UnaryOp op,
                                                   const typename T0VecTraits<DT>::Elem* x,
                                                   typename T0VecTraits<DT>::Elem* y,
                                                   int32_t num, int32_t vec_num) {
    using Tr = T0VecTraits<DT>;
    using Elem = typename Tr::Elem;
    using Vec = typename Tr::Vec;
    constexpr int V = Tr::V;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t vi = tid; vi < vec_num; vi += stride) {
        Vec xv = reinterpret_cast<const Vec*>(x)[vi];
        Vec yv;
        const Elem* xe = reinterpret_cast<const Elem*>(&xv);
        Elem* ye = reinterpret_cast<Elem*>(&yv);
        #pragma unroll
        for (int k = 0; k < V; ++k) {
            ye[k] = Tr::from_f32(t0_apply_unary_f32(op, Tr::to_f32(xe[k]), DT));
        }
        reinterpret_cast<Vec*>(y)[vi] = yv;
    }
    const int64_t tail_start = static_cast<int64_t>(vec_num) * V;
    const int64_t remaining = static_cast<int64_t>(num) - tail_start;
    for (int64_t t = tid; t < remaining; t += stride) {
        const int64_t i = tail_start + t;
        y[i] = Tr::from_f32(t0_apply_unary_f32(op, Tr::to_f32(x[i]), DT));
    }
}

template <T0DType DT>
__global__ void __launch_bounds__(256) k_binary_vec_contig(T0BinaryOp op,
                                                           const typename T0VecTraits<DT>::Elem* x,
                                                           const typename T0VecTraits<DT>::Elem* y,
                                                           typename T0VecTraits<DT>::Elem* z,
                                                           int32_t num, int32_t vec_num) {
    using Tr = T0VecTraits<DT>;
    using Elem = typename Tr::Elem;
    using Vec = typename Tr::Vec;
    constexpr int V = Tr::V;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t vi = tid; vi < vec_num; vi += stride) {
        Vec xv = reinterpret_cast<const Vec*>(x)[vi];
        Vec yv = reinterpret_cast<const Vec*>(y)[vi];
        Vec zv;
        const Elem* xe = reinterpret_cast<const Elem*>(&xv);
        const Elem* ye = reinterpret_cast<const Elem*>(&yv);
        Elem* ze = reinterpret_cast<Elem*>(&zv);
        #pragma unroll
        for (int k = 0; k < V; ++k) {
            ze[k] = Tr::from_f32(t0_apply_binary_f32(op, Tr::to_f32(xe[k]), Tr::to_f32(ye[k])));
        }
        reinterpret_cast<Vec*>(z)[vi] = zv;
    }
    const int64_t tail_start = static_cast<int64_t>(vec_num) * V;
    const int64_t remaining = static_cast<int64_t>(num) - tail_start;
    for (int64_t t = tid; t < remaining; t += stride) {
        const int64_t i = tail_start + t;
        z[i] = Tr::from_f32(t0_apply_binary_f32(op, Tr::to_f32(x[i]), Tr::to_f32(y[i])));
    }
}

// `SWAP == false`: `a` is x (contiguous), `b` is y (scalar/bcast/inner-contig).
// `SWAP == true`:  `a` is y (contiguous), `b` is x (scalar/bcast/inner-contig).
// `B_MODE`: 1 = scalar (b[0]), 2 = inner-broadcast (1 scalar per pack), 3 = inner-contig (16B Vec load).
template <T0DType DT, int B_MODE, bool SWAP>
__global__ void __launch_bounds__(256) k_binary_vec_bcast(T0BinaryOp op,
                                                          const typename T0VecTraits<DT>::Elem* a,
                                                          const typename T0VecTraits<DT>::Elem* b,
                                                          typename T0VecTraits<DT>::Elem* z,
                                                          T0ShapeMeta meta, int32_t vec_num) {
    using Tr = T0VecTraits<DT>;
    using Elem = typename Tr::Elem;
    using Vec = typename Tr::Vec;
    constexpr int V = Tr::V;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int32_t* bstride = SWAP ? meta.xstride : meta.ystride;

    float scalar_b = 0.0f;
    if constexpr (B_MODE == 1) {
        scalar_b = Tr::to_f32(b[0]);
    }

    for (int64_t vi = tid; vi < vec_num; vi += stride) {
        const int32_t i = static_cast<int32_t>(vi * V);
        Vec av = reinterpret_cast<const Vec*>(a)[vi];
        const Elem* ae = reinterpret_cast<const Elem*>(&av);
        Vec zv;
        Elem* ze = reinterpret_cast<Elem*>(&zv);

        if constexpr (B_MODE == 1) {
            #pragma unroll
            for (int k = 0; k < V; ++k) {
                float af = Tr::to_f32(ae[k]);
                float r = SWAP ? t0_apply_binary_f32(op, scalar_b, af)
                               : t0_apply_binary_f32(op, af, scalar_b);
                ze[k] = Tr::from_f32(r);
            }
        } else if constexpr (B_MODE == 2) {
            const int32_t bi = t0_offset(i, meta, bstride);
            const float bf = Tr::to_f32(b[bi]);
            #pragma unroll
            for (int k = 0; k < V; ++k) {
                float af = Tr::to_f32(ae[k]);
                float r = SWAP ? t0_apply_binary_f32(op, bf, af)
                               : t0_apply_binary_f32(op, af, bf);
                ze[k] = Tr::from_f32(r);
            }
        } else {
            const int32_t bi = t0_offset(i, meta, bstride);
            Vec bv = *reinterpret_cast<const Vec*>(b + bi);
            const Elem* be = reinterpret_cast<const Elem*>(&bv);
            #pragma unroll
            for (int k = 0; k < V; ++k) {
                float af = Tr::to_f32(ae[k]);
                float bf = Tr::to_f32(be[k]);
                float r = SWAP ? t0_apply_binary_f32(op, bf, af)
                               : t0_apply_binary_f32(op, af, bf);
                ze[k] = Tr::from_f32(r);
            }
        }
        reinterpret_cast<Vec*>(z)[vi] = zv;
    }

    const int64_t tail_start = static_cast<int64_t>(vec_num) * V;
    const int64_t remaining = static_cast<int64_t>(meta.num) - tail_start;
    for (int64_t t = tid; t < remaining; t += stride) {
        const int32_t i = static_cast<int32_t>(tail_start + t);
        float af = Tr::to_f32(a[i]);
        float bf = (B_MODE == 1) ? scalar_b : Tr::to_f32(b[t0_offset(i, meta, bstride)]);
        float r = SWAP ? t0_apply_binary_f32(op, bf, af)
                       : t0_apply_binary_f32(op, af, bf);
        z[i] = Tr::from_f32(r);
    }
}

// Mode per operand: 0 = contig, 1 = scalar, 2 = inner-broadcast, 3 = inner-contig.
template <T0DType DT>
__global__ void __launch_bounds__(256) k_ternary_vec(const uint8_t* cond,
                                                     const typename T0VecTraits<DT>::Elem* x,
                                                     const typename T0VecTraits<DT>::Elem* y,
                                                     typename T0VecTraits<DT>::Elem* z,
                                                     T0ShapeMeta meta, int32_t vec_num,
                                                     uint8_t cmode, uint8_t xmode, uint8_t ymode) {
    using Tr = T0VecTraits<DT>;
    using Elem = typename Tr::Elem;
    using Vec = typename Tr::Vec;
    using BVec = typename Tr::BoolVec;
    constexpr int V = Tr::V;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    uint8_t c_sc = (cmode == 1) ? cond[0] : 0;
    Elem x_sc{};
    Elem y_sc{};
    if (xmode == 1) x_sc = x[0];
    if (ymode == 1) y_sc = y[0];

    for (int64_t vi = tid; vi < vec_num; vi += stride) {
        const int32_t i = static_cast<int32_t>(vi * V);
        BVec cv{};
        uint8_t c_val = c_sc;
        if (cmode == 0) cv = reinterpret_cast<const BVec*>(cond)[vi];
        else if (cmode == 2) c_val = cond[t0_offset(i, meta, meta.cstride)];
        else if (cmode == 3) cv = *reinterpret_cast<const BVec*>(cond + t0_offset(i, meta, meta.cstride));
        const uint8_t* ce = reinterpret_cast<const uint8_t*>(&cv);

        Vec xv{};
        Elem x_val = x_sc;
        if (xmode == 0) xv = reinterpret_cast<const Vec*>(x)[vi];
        else if (xmode == 2) x_val = x[t0_offset(i, meta, meta.xstride)];
        else if (xmode == 3) xv = *reinterpret_cast<const Vec*>(x + t0_offset(i, meta, meta.xstride));
        const Elem* xe = reinterpret_cast<const Elem*>(&xv);

        Vec yv{};
        Elem y_val = y_sc;
        if (ymode == 0) yv = reinterpret_cast<const Vec*>(y)[vi];
        else if (ymode == 2) y_val = y[t0_offset(i, meta, meta.ystride)];
        else if (ymode == 3) yv = *reinterpret_cast<const Vec*>(y + t0_offset(i, meta, meta.ystride));
        const Elem* ye = reinterpret_cast<const Elem*>(&yv);

        Vec zv;
        Elem* ze = reinterpret_cast<Elem*>(&zv);
        #pragma unroll
        for (int k = 0; k < V; ++k) {
            bool c = (cmode == 0 || cmode == 3) ? (ce[k] != 0) : (c_val != 0);
            Elem xv_k = (xmode == 0 || xmode == 3) ? xe[k] : x_val;
            Elem yv_k = (ymode == 0 || ymode == 3) ? ye[k] : y_val;
            ze[k] = c ? xv_k : yv_k;
        }
        reinterpret_cast<Vec*>(z)[vi] = zv;
    }

    const int64_t tail_start = static_cast<int64_t>(vec_num) * V;
    const int64_t remaining = static_cast<int64_t>(meta.num) - tail_start;
    for (int64_t t = tid; t < remaining; t += stride) {
        const int32_t i = static_cast<int32_t>(tail_start + t);
        int32_t ci = meta.cstrided ? t0_offset(i, meta, meta.cstride) : i;
        int32_t xi = meta.xstrided ? t0_offset(i, meta, meta.xstride) : i;
        int32_t yi = meta.ystrided ? t0_offset(i, meta, meta.ystride) : i;
        z[i] = (cond[ci] != 0) ? x[xi] : y[yi];
    }
}

// Vectorized broadcast for 1/2/4/8-byte elements.
// `X_MODE`: 1 = scalar (x[0]), 2 = inner-broadcast (splat x[xi]), 3 = inner-contig (uint4 copy).
template <int DSIZE, int X_MODE>
__global__ void __launch_bounds__(256) k_broadcast_vec16(const void* x, void* z,
                                                         T0ShapeMeta meta, int32_t vec_num) {
    constexpr int V = 16 / DSIZE;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    auto read_raw = [](const void* ptr, int32_t idx) -> uint64_t {
        if constexpr (DSIZE == 1) return static_cast<const uint8_t*>(ptr)[idx];
        else if constexpr (DSIZE == 2) return static_cast<const uint16_t*>(ptr)[idx];
        else if constexpr (DSIZE == 4) return static_cast<const uint32_t*>(ptr)[idx];
        else return static_cast<const uint64_t*>(ptr)[idx];
    };
    auto write_raw = [](void* ptr, int32_t idx, uint64_t val) {
        if constexpr (DSIZE == 1) static_cast<uint8_t*>(ptr)[idx] = static_cast<uint8_t>(val);
        else if constexpr (DSIZE == 2) static_cast<uint16_t*>(ptr)[idx] = static_cast<uint16_t>(val);
        else if constexpr (DSIZE == 4) static_cast<uint32_t*>(ptr)[idx] = static_cast<uint32_t>(val);
        else static_cast<uint64_t*>(ptr)[idx] = val;
    };

    uint64_t sc_raw = 0;
    uint4 sc_pack{};
    if constexpr (X_MODE == 1) {
        sc_raw = read_raw(x, 0);
        sc_pack = t0_splat_u4(DSIZE, sc_raw);
    }

    uint4* zv = static_cast<uint4*>(z);
    for (int64_t vi = tid; vi < vec_num; vi += stride) {
        if constexpr (X_MODE == 1) {
            zv[vi] = sc_pack;
        } else if constexpr (X_MODE == 2) {
            const int32_t xi = t0_offset(static_cast<int32_t>(vi * V), meta, meta.xstride);
            zv[vi] = t0_splat_u4(DSIZE, read_raw(x, xi));
        } else {
            const int32_t xi = t0_offset(static_cast<int32_t>(vi * V), meta, meta.xstride);
            const char* xp = static_cast<const char*>(x) + static_cast<size_t>(xi) * DSIZE;
            zv[vi] = *reinterpret_cast<const uint4*>(xp);
        }
    }

    const int64_t tail_start = static_cast<int64_t>(vec_num) * V;
    const int64_t remaining = static_cast<int64_t>(meta.num) - tail_start;
    for (int64_t t = tid; t < remaining; t += stride) {
        const int32_t i = static_cast<int32_t>(tail_start + t);
        uint64_t v = (X_MODE == 1) ? sc_raw : read_raw(x, meta.xstrided ? t0_offset(i, meta, meta.xstride) : 0);
        write_raw(z, i, v);
    }
}

// Fast FP16/BF16 warp-shuffle block reduction (for Add/Mean/Max/Min).
// Both FP16 and BF16 Add/Mean accumulate in double to match baseline strict-math
// precision and prevent BF16 FP32 overflow -> (+inf)+(-inf)=NaN on finite
// large-magnitude inputs, while Maximum/Minimum accumulate in float.
template <bool IS_BF16, typename AccT>
__global__ void __launch_bounds__(256) k_reduce_block_half(T0ReduceOp op,
                                                           const void* __restrict__ x_void,
                                                           void* __restrict__ y_void,
                                                           T0ReduceMeta m) {
    using Elem = typename std::conditional<IS_BF16, __nv_bfloat16, __half>::type;
    const Elem* __restrict__ x = static_cast<const Elem*>(x_void);
    Elem* __restrict__ y = static_cast<Elem*>(y_void);
    auto load_acc = [](Elem v) -> AccT {
        float fv;
        if constexpr (IS_BF16) fv = __bfloat162float(v);
        else fv = __half2float(v);
        return static_cast<AccT>(fv);
    };
    auto store_acc = [](AccT v) -> Elem {
        float fv = static_cast<float>(v);
        if constexpr (IS_BF16) return __float2bfloat16_rn(fv);
        else return __float2half_rn(fv);
    };
    auto init_acc = [](T0ReduceOp rop) -> AccT {
        if constexpr (std::is_same<AccT, double>::value) return t0_reduce_init_f64(rop);
        else return t0_reduce_init_f32(rop);
    };
    auto combine_acc = [](T0ReduceOp rop, AccT a, AccT b) -> AccT {
        if constexpr (std::is_same<AccT, double>::value) return t0_reduce_combine_f64(rop, a, b);
        else return t0_reduce_combine_f32(rop, a, b);
    };

    __shared__ AccT s_warp[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool contig_red = (m.red_rank == 1 && m.red_xstride[0] == 1);

    for (int64_t out_idx64 = blockIdx.x; out_idx64 < m.out_num; out_idx64 += gridDim.x) {
        const int32_t out_idx = static_cast<int32_t>(out_idx64);
        if (m.red_num == 0) {
            if (tid == 0) {
                y[out_idx] = store_acc((op == T0ReduceOp::Mean) ? static_cast<AccT>(::nanf("")) : init_acc(op));
            }
            continue;
        }
        const int32_t base = t0_red_base_offset(out_idx, m);
        AccT acc = init_acc(op);
        if (contig_red) {
            const Elem* row = x + base;
            for (int64_t r64 = tid; r64 < m.red_num; r64 += blockDim.x) {
                acc = combine_acc(op, acc, load_acc(row[r64]));
            }
        } else {
            for (int64_t r64 = tid; r64 < m.red_num; r64 += blockDim.x) {
                acc = combine_acc(op, acc, load_acc(x[base + t0_red_step_offset(static_cast<int32_t>(r64), m)]));
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            acc = combine_acc(op, acc, __shfl_down_sync(0xffffffffu, acc, d));
        }
        if (lane == 0) s_warp[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            AccT v = (lane < 8) ? s_warp[lane] : init_acc(op);
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                v = combine_acc(op, v, __shfl_down_sync(0xffffffffu, v, d));
            }
            if (lane == 0) {
                if (op == T0ReduceOp::Mean) v /= static_cast<AccT>(m.red_num);
                y[out_idx] = store_acc(v);
            }
        }
        __syncthreads();
    }
}

static inline int choose_blocks(int64_t num) {
    if (num <= 0) return 1;
    int64_t b = (num + 255LL) / 256LL;
    if (b < 1) b = 1;
    if (b > 65535LL) b = 65535LL;
    return static_cast<int>(b);
}

static inline bool t0_ptr_aligned(const void* ptr, size_t align_bytes) {
    return (reinterpret_cast<uintptr_t>(ptr) & (align_bytes - 1u)) == 0;
}

// Classify an operand for V-element vectorization:
//   0 = contiguous (aligned to V * elem_bytes)
//   1 = scalar broadcast (all strides == 0)
//   2 = inner-broadcast (stride[inner] == 0, trailing zero-stride span % V == 0)
//   3 = inner-contiguous broadcast (stride[inner] == 1, contig_span % V == 0,
//       active outer strides % V == 0, pointer aligned to V * elem_bytes)
//  -1 = incompatible with V-element vectorization
static inline int t0_classify_operand(const T0ShapeMeta& meta, const int32_t* stride,
                                      uint8_t is_strided, const void* ptr,
                                      size_t elem_bytes, int V) {
    const size_t align_bytes = elem_bytes * static_cast<size_t>(V);
    if (!is_strided) {
        return t0_ptr_aligned(ptr, align_bytes) ? 0 : -1;
    }
    if (meta.rank <= 0) return -1;
    const int inner = meta.rank - 1;
    bool all_zero = true;
    for (int d = 0; d < meta.rank; ++d) {
        if (stride[d] != 0) { all_zero = false; break; }
    }
    if (all_zero) return 1;
    if (stride[inner] == 0) {
        int d_last = -1;
        for (int d = inner - 1; d >= 0; --d) {
            if (stride[d] != 0) { d_last = d; break; }
        }
        int64_t trailing_span = 1;
        for (int d = d_last + 1; d <= inner; ++d) trailing_span *= static_cast<int64_t>(meta.shape[d]);
        return (trailing_span % V == 0) ? 2 : -1;
    }
    if (stride[inner] == 1) {
        if (!t0_ptr_aligned(ptr, align_bytes)) return -1;
        int d_contig = inner;
        int64_t contig_span = static_cast<int64_t>(meta.shape[inner]);
        while (d_contig > 0 && stride[d_contig - 1] == contig_span) {
            --d_contig;
            contig_span *= static_cast<int64_t>(meta.shape[d_contig]);
        }
        if (contig_span % V != 0) return -1;
        for (int d = 0; d < d_contig; ++d) {
            if (stride[d] != 0 && (stride[d] % V) != 0) return -1;
        }
        return 3;
    }
    return -1;
}

template <T0DType DT>
static inline void launch_tier0_binary_vec_typed(T0BinaryOp op, const void* x, const void* y,
                                                 void* z, const T0ShapeMeta& meta) {
    using Tr = T0VecTraits<DT>;
    using Elem = typename Tr::Elem;
    constexpr int V = Tr::V;
    const cudaStream_t stream = tier0_stream();
    if (meta.num >= V && t0_ptr_aligned(z, 16)) {
        const int xm = t0_classify_operand(meta, meta.xstride, meta.xstrided, x, sizeof(Elem), V);
        const int ym = t0_classify_operand(meta, meta.ystride, meta.ystrided, y, sizeof(Elem), V);
        const int32_t vec_num = meta.num / V;
        const int blocks = choose_blocks(vec_num);
        if (xm == 0 && ym == 0) {
            k_binary_vec_contig<DT><<<blocks, 256, 0, stream>>>(
                op, static_cast<const Elem*>(x), static_cast<const Elem*>(y),
                static_cast<Elem*>(z), meta.num, vec_num);
            return;
        }
        if (xm == 0 && ym >= 1) {
            if (ym == 1) {
                k_binary_vec_bcast<DT, 1, false><<<blocks, 256, 0, stream>>>(
                    op, static_cast<const Elem*>(x), static_cast<const Elem*>(y),
                    static_cast<Elem*>(z), meta, vec_num);
            } else if (ym == 2) {
                k_binary_vec_bcast<DT, 2, false><<<blocks, 256, 0, stream>>>(
                    op, static_cast<const Elem*>(x), static_cast<const Elem*>(y),
                    static_cast<Elem*>(z), meta, vec_num);
            } else {
                k_binary_vec_bcast<DT, 3, false><<<blocks, 256, 0, stream>>>(
                    op, static_cast<const Elem*>(x), static_cast<const Elem*>(y),
                    static_cast<Elem*>(z), meta, vec_num);
            }
            return;
        }
        if (ym == 0 && xm >= 1) {
            if (xm == 1) {
                k_binary_vec_bcast<DT, 1, true><<<blocks, 256, 0, stream>>>(
                    op, static_cast<const Elem*>(y), static_cast<const Elem*>(x),
                    static_cast<Elem*>(z), meta, vec_num);
            } else if (xm == 2) {
                k_binary_vec_bcast<DT, 2, true><<<blocks, 256, 0, stream>>>(
                    op, static_cast<const Elem*>(y), static_cast<const Elem*>(x),
                    static_cast<Elem*>(z), meta, vec_num);
            } else {
                k_binary_vec_bcast<DT, 3, true><<<blocks, 256, 0, stream>>>(
                    op, static_cast<const Elem*>(y), static_cast<const Elem*>(x),
                    static_cast<Elem*>(z), meta, vec_num);
            }
            return;
        }
    }
    const int blocks = choose_blocks(meta.num);
    if constexpr (DT == T0DType::F32) {
        if (!meta.xstrided && !meta.ystrided) {
            k_binary_f32_contig<<<blocks, 256, 0, stream>>>(
                op, static_cast<const float*>(x), static_cast<const float*>(y),
                static_cast<float*>(z), meta.num);
            return;
        }
    }
    k_binary_generic<<<blocks, 256, 0, stream>>>(op, DT, DT, DT, x, y, z, meta);
}

template <T0DType DT>
static inline bool try_launch_tier0_ternary_vec(const void* cond, const void* x, const void* y,
                                                void* z, const T0ShapeMeta& meta) {
    using Tr = T0VecTraits<DT>;
    using Elem = typename Tr::Elem;
    constexpr int V = Tr::V;
    if (meta.num < V || !t0_ptr_aligned(z, 16)) return false;
    const int cm = t0_classify_operand(meta, meta.cstride, meta.cstrided, cond, 1, V);
    const int xm = t0_classify_operand(meta, meta.xstride, meta.xstrided, x, sizeof(Elem), V);
    const int ym = t0_classify_operand(meta, meta.ystride, meta.ystrided, y, sizeof(Elem), V);
    if (cm < 0 || xm < 0 || ym < 0) return false;
    const int32_t vec_num = meta.num / V;
    k_ternary_vec<DT><<<choose_blocks(vec_num), 256, 0, tier0_stream()>>>(
        static_cast<const uint8_t*>(cond), static_cast<const Elem*>(x),
        static_cast<const Elem*>(y), static_cast<Elem*>(z), meta, vec_num,
        static_cast<uint8_t>(cm), static_cast<uint8_t>(xm), static_cast<uint8_t>(ym));
    return true;
}

template <int DSIZE>
static inline bool try_launch_tier0_broadcast_vec(const void* x, void* z, const T0ShapeMeta& meta) {
    constexpr int V = 16 / DSIZE;
    if (meta.num < V || !t0_ptr_aligned(z, 16)) return false;
    int xm;
    if (!meta.xstrided) {
        xm = 1; // Tier-0 broadcast convention: !xstrided means 1-element scalar x[0].
    } else {
        xm = t0_classify_operand(meta, meta.xstride, 1, x, DSIZE, V);
    }
    if (xm < 1) return false;
    const int32_t vec_num = meta.num / V;
    const int blocks = choose_blocks(vec_num);
    const cudaStream_t stream = tier0_stream();
    if (xm == 1) {
        k_broadcast_vec16<DSIZE, 1><<<blocks, 256, 0, stream>>>(x, z, meta, vec_num);
    } else if (xm == 2) {
        k_broadcast_vec16<DSIZE, 2><<<blocks, 256, 0, stream>>>(x, z, meta, vec_num);
    } else {
        k_broadcast_vec16<DSIZE, 3><<<blocks, 256, 0, stream>>>(x, z, meta, vec_num);
    }
    return true;
}

static_assert(sizeof(T0ReindexMeta) <= 2048, "T0ReindexMeta must fit safely in CUDA kernel params");

__global__ void k_philox(T0DType ty, void* y, T0PhiloxMeta meta) {
    int32_t stride = gridDim.x * blockDim.x;
    for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < meta.num; i += stride) {
        uint64_t idx = static_cast<uint64_t>(i);
        if (meta.dist == 0) {
            if (ty == T0DType::F64) {
                static_cast<double*>(y)[i] = philox_uniform_f64(meta.seed, meta.offset, idx);
            } else if (ty == T0DType::F16) {
                static_cast<__half*>(y)[i] = __float2half_rn(philox_uniform_f16_f32(meta.seed, meta.offset, idx));
            } else if (ty == T0DType::BF16) {
                static_cast<__nv_bfloat16*>(y)[i] = __float2bfloat16_rn(philox_uniform_bf16_f32(meta.seed, meta.offset, idx));
            } else {
                t0_store_f32(y, i, ty, philox_uniform_f32(meta.seed, meta.offset, idx));
            }
        } else if (meta.dist == 1) {
            if (ty == T0DType::F64) {
                static_cast<double*>(y)[i] = philox_normal_f64(meta.seed, meta.offset, idx);
            } else {
                t0_store_f32(y, i, ty, philox_normal_f32(meta.seed, meta.offset, idx));
            }
        } else {
            int v = philox_bernoulli_i32(meta.seed, meta.offset, idx, meta.param);
            t0_store_i64(y, i, ty, static_cast<int64_t>(v));
        }
    }
}

__global__ void k_reindex_affine(T0DType tx, const void* x, void* y, T0ReindexMeta meta) {
    int32_t stride = gridDim.x * blockDim.x;
    for (int32_t yid = blockIdx.x * blockDim.x + threadIdx.x; yid < meta.y_num; yid += stride) {
        int32_t coord[T0ReindexMeta::kMaxRank];
        const uint32_t uidx = static_cast<uint32_t>(yid);
        for (int32_t d = 0; d < meta.y_rank; ++d) {
            uint32_t c;
            if (meta.y_rank == 1) c = uidx;
            else if (d == 0) c = t0_udiv(uidx, static_cast<uint32_t>(meta.y_above[0]), meta.y_above_recip[0]);
            else if (d == meta.y_rank - 1) c = t0_umod(uidx, static_cast<uint32_t>(meta.y_shape[d]), meta.y_shape_recip[d]);
            else {
                uint32_t q = t0_udiv(uidx, static_cast<uint32_t>(meta.y_above[d]), meta.y_above_recip[d]);
                c = t0_umod(q, static_cast<uint32_t>(meta.y_shape[d]), meta.y_shape_recip[d]);
            }
            coord[d] = static_cast<int32_t>(c);
        }
        bool overflow = false;
        int64_t xid = 0;
        for (int32_t s = 0; s < meta.x_rank; ++s) {
            int64_t ix = meta.idx_const[s];
            for (int32_t d = 0; d < meta.y_rank; ++d)
                ix += meta.idx_coeff[s][d] * static_cast<int64_t>(coord[d]);
            if (meta.wrap_neg && ix < 0) ix += static_cast<int64_t>(meta.x_shape[s]);
            if (ix < 0 || ix >= static_cast<int64_t>(meta.x_shape[s])) {
                overflow = true;
                break;
            }
            xid += ix * static_cast<int64_t>(meta.x_stride[s]);
        }
        for (int32_t c = 0; !overflow && c < meta.num_conds; ++c) {
            int64_t val = meta.cond_const[c];
            for (int32_t d = 0; d < meta.y_rank; ++d)
                val += meta.cond_coeff[c][d] * static_cast<int64_t>(coord[d]);
            switch (meta.cond_op[c]) {
                case 0: overflow = (val < 0); break;
                case 1: overflow = (val <= 0); break;
                case 2: overflow = (val > 0); break;
                case 3: overflow = (val >= 0); break;
                case 4: overflow = (val == 0); break;
                case 5: overflow = (val != 0); break;
                default: break;
            }
        }
        if (overflow) {
            t0_store_f64(y, yid, tx, meta.overflow_value);
        } else {
            int32_t xi = static_cast<int32_t>(xid);
            switch (tx) {
                case T0DType::BOOL:
                case T0DType::I8:
                case T0DType::U8:
                    static_cast<uint8_t*>(y)[yid] = static_cast<const uint8_t*>(x)[xi]; break;
                case T0DType::F16:
                case T0DType::BF16:
                    static_cast<uint16_t*>(y)[yid] = static_cast<const uint16_t*>(x)[xi]; break;
                case T0DType::F32:
                case T0DType::I32:
                    static_cast<uint32_t*>(y)[yid] = static_cast<const uint32_t*>(x)[xi]; break;
                case T0DType::F64:
                case T0DType::I64:
                    static_cast<uint64_t*>(y)[yid] = static_cast<const uint64_t*>(x)[xi]; break;
                default: break;
            }
        }
    }
}

} // namespace

void cuda_tier0_fill_scalar(void* dst, int dsize, uint64_t raw_bytes, int32_t count) {
    if (count <= 0) return;
    const cudaStream_t stream = tier0_stream();
    if ((dsize == 1 || dsize == 2 || dsize == 4 || dsize == 8) && t0_ptr_aligned(dst, 16)) {
        const int elems_per_vec = 16 / dsize;
        if (count >= elems_per_vec) {
            const int32_t vec_num = count / elems_per_vec;
            k_fill_scalar_vec16<<<choose_blocks(vec_num), 256, 0, stream>>>(
                dst, dsize, raw_bytes, count, vec_num);
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    k_fill_scalar<<<choose_blocks(count), 256, 0, stream>>>(dst, dsize, raw_bytes, count);
    checkCudaErrors(cudaGetLastError());
}

void cuda_tier0_unary(T0UnaryOp op, T0DType tx, T0DType ty,
                      const void* x, void* y, const T0ShapeMeta& meta) {
    if (meta.num <= 0) return;
    const cudaStream_t stream = tier0_stream();
    if (!meta.xstrided && tx == ty &&
        op != T0UnaryOp::LogicalNot && op != T0UnaryOp::BitwiseNot) {
        if (tx == T0DType::F32) {
            const int32_t vec_num = (meta.num >= 4 && t0_ptr_aligned(x, 16) && t0_ptr_aligned(y, 16))
                ? (meta.num / 4) : 0;
            const int blocks = choose_blocks(vec_num > 0 ? vec_num : meta.num);
            k_unary_vec<T0DType::F32><<<blocks, 256, 0, stream>>>(
                op, static_cast<const float*>(x), static_cast<float*>(y), meta.num, vec_num);
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if (tx == T0DType::F16) {
            const int32_t vec_num = (meta.num >= 8 && t0_ptr_aligned(x, 16) && t0_ptr_aligned(y, 16))
                ? (meta.num / 8) : 0;
            const int blocks = choose_blocks(vec_num > 0 ? vec_num : meta.num);
            k_unary_vec<T0DType::F16><<<blocks, 256, 0, stream>>>(
                op, static_cast<const __half*>(x), static_cast<__half*>(y), meta.num, vec_num);
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if (tx == T0DType::BF16) {
            const int32_t vec_num = (meta.num >= 8 && t0_ptr_aligned(x, 16) && t0_ptr_aligned(y, 16))
                ? (meta.num / 8) : 0;
            const int blocks = choose_blocks(vec_num > 0 ? vec_num : meta.num);
            k_unary_vec<T0DType::BF16><<<blocks, 256, 0, stream>>>(
                op, static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(y), meta.num, vec_num);
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    k_unary_generic<<<choose_blocks(meta.num), 256, 0, stream>>>(op, tx, ty, x, y, meta);
    checkCudaErrors(cudaGetLastError());
}

void cuda_tier0_binary(T0BinaryOp op, T0DType tx, T0DType ty, T0DType tz,
                       const void* x, const void* y, void* z, const T0ShapeMeta& meta) {
    if (meta.num <= 0) return;
    if (tx == ty && ty == tz && op >= T0BinaryOp::Add && op <= T0BinaryOp::Minimum) {
        if (tz == T0DType::F32) {
            launch_tier0_binary_vec_typed<T0DType::F32>(op, x, y, z, meta);
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if (tz == T0DType::F16) {
            launch_tier0_binary_vec_typed<T0DType::F16>(op, x, y, z, meta);
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if (tz == T0DType::BF16) {
            launch_tier0_binary_vec_typed<T0DType::BF16>(op, x, y, z, meta);
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    k_binary_generic<<<choose_blocks(meta.num), 256, 0, tier0_stream()>>>(op, tx, ty, tz, x, y, z, meta);
    checkCudaErrors(cudaGetLastError());
}

void cuda_tier0_ternary(T0DType tc, T0DType tx, T0DType ty, T0DType tz,
                        const void* cond, const void* x, const void* y, void* z,
                        const T0ShapeMeta& meta) {
    if (meta.num <= 0) return;
    if (tc == T0DType::BOOL && tx == ty && ty == tz) {
        if (tz == T0DType::F32 && try_launch_tier0_ternary_vec<T0DType::F32>(cond, x, y, z, meta)) {
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if (tz == T0DType::F16 && try_launch_tier0_ternary_vec<T0DType::F16>(cond, x, y, z, meta)) {
            checkCudaErrors(cudaGetLastError());
            return;
        }
        if (tz == T0DType::BF16 && try_launch_tier0_ternary_vec<T0DType::BF16>(cond, x, y, z, meta)) {
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    k_ternary_generic<<<choose_blocks(meta.num), 256, 0, tier0_stream()>>>(
        tc, tx, ty, tz, cond, x, y, z, meta);
    checkCudaErrors(cudaGetLastError());
}

void cuda_tier0_broadcast(T0DType tx, const void* x, void* z, const T0ShapeMeta& meta) {
    if (meta.num <= 0) return;
    bool launched = false;
    switch (tx) {
        case T0DType::BOOL:
        case T0DType::I8:
        case T0DType::U8:
            launched = try_launch_tier0_broadcast_vec<1>(x, z, meta);
            break;
        case T0DType::F16:
        case T0DType::BF16:
            launched = try_launch_tier0_broadcast_vec<2>(x, z, meta);
            break;
        case T0DType::F32:
        case T0DType::I32:
            launched = try_launch_tier0_broadcast_vec<4>(x, z, meta);
            break;
        case T0DType::F64:
        case T0DType::I64:
            launched = try_launch_tier0_broadcast_vec<8>(x, z, meta);
            break;
        default:
            break;
    }
    if (!launched) {
        k_broadcast_generic<<<choose_blocks(meta.num), 256, 0, tier0_stream()>>>(tx, x, z, meta);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_tier0_reduce(T0ReduceOp op, T0DType tx, T0DType ty,
                       const void* x, void* y, const T0ReduceMeta& meta) {
    if (meta.out_num <= 0) return;
    const cudaStream_t stream = tier0_stream();
    const bool is_f32_arith = (tx == T0DType::F32 && ty == T0DType::F32 &&
        (op == T0ReduceOp::Add || op == T0ReduceOp::Mean ||
         op == T0ReduceOp::Multiply || op == T0ReduceOp::Maximum ||
         op == T0ReduceOp::Minimum));
    const bool is_half_warp_arith = (tx == ty && (tx == T0DType::F16 || tx == T0DType::BF16) &&
        (op == T0ReduceOp::Add || op == T0ReduceOp::Mean ||
         op == T0ReduceOp::Maximum || op == T0ReduceOp::Minimum));
    if (meta.red_num >= 16 || meta.out_num < 1024) {
        int blocks = std::min<int>(meta.out_num, 65535);
        if (is_f32_arith) {
            k_reduce_block_f32<<<blocks, 256, 0, stream>>>(
                op, static_cast<const float*>(x), static_cast<float*>(y), meta);
        } else if (is_half_warp_arith) {
            if (tx == T0DType::BF16) {
                if (op == T0ReduceOp::Add || op == T0ReduceOp::Mean) {
                    k_reduce_block_half<true, double><<<blocks, 256, 0, stream>>>(op, x, y, meta);
                } else {
                    k_reduce_block_half<true, float><<<blocks, 256, 0, stream>>>(op, x, y, meta);
                }
            } else {
                if (op == T0ReduceOp::Add || op == T0ReduceOp::Mean) {
                    k_reduce_block_half<false, double><<<blocks, 256, 0, stream>>>(op, x, y, meta);
                } else {
                    k_reduce_block_half<false, float><<<blocks, 256, 0, stream>>>(op, x, y, meta);
                }
            }
        } else {
            k_reduce_block<<<blocks, 256, 0, stream>>>(op, tx, ty, x, y, meta);
        }
    } else {
        if (is_f32_arith) {
            k_reduce_thread_f32<<<choose_blocks(meta.out_num), 256, 0, stream>>>(
                op, static_cast<const float*>(x), static_cast<float*>(y), meta);
        } else {
            k_reduce_thread<<<choose_blocks(meta.out_num), 256, 0, stream>>>(op, tx, ty, x, y, meta);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_tier0_philox(T0DType ty, void* y, const T0PhiloxMeta& meta) {
    if (meta.num <= 0) return;
    k_philox<<<choose_blocks(meta.num), 256, 0, tier0_stream()>>>(ty, y, meta);
    checkCudaErrors(cudaGetLastError());
}

void cuda_tier0_reindex_affine(T0DType tx, const void* x, void* y,
                               const T0ReindexMeta& meta) {
    if (meta.y_num <= 0) return;
    k_reindex_affine<<<choose_blocks(meta.y_num), 256, 0, tier0_stream()>>>(tx, x, y, meta);
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
