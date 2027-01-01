// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Shared strict-IEEE FP32 elementwise math helpers for fast_ops/*.cu.
#pragma once

#include "common.cuh"

namespace jittor {
namespace fast_ops_detail {

__device__ __forceinline__ float f_signed_powf(float x, float y) {
    if (y == 2.0f) return x * x;
    if (y == 1.0f) return x;
    if (y == 0.0f) return 1.0f;
    if (y == 3.0f) return (x * x) * x;
    if (y == -1.0f) return 1.0f / x;
    if (x < 0.0f && ::floorf(y) == y)
        return ::powf(-x, y) * (::fmodf(y, 2.0f) != 0.0f ? -1.0f : 1.0f);
    return ::powf(x, y);
}

__device__ __forceinline__ float f_floor_div_f32(float x, float y) {
    if (y == 0.0f) return x / y;
    float mod = ::fmodf(x, y);
    float div = (x - mod) / y;
    if (mod != 0.0f && ((y < 0.0f) != (mod < 0.0f))) div -= 1.0f;
    if (div == 0.0f) return ::copysignf(0.0f, x / y);
    float fd = ::floorf(div);
    if (div - fd > 0.5f) fd += 1.0f;
    return fd;
}

__device__ __forceinline__ float f_floor_mod_f32(float x, float y) {
    float mod = ::fmodf(x, y);
    if (y == 0.0f) return mod;
    if (mod != 0.0f) {
        if ((y < 0.0f) != (mod < 0.0f)) mod += y;
    } else {
        mod = ::copysignf(0.0f, y);
    }
    return mod;
}

__device__ __forceinline__ float f_digamma_f32(float x) {
    constexpr float PSI_10 = 2.25175258906672110764f;
    if (x == 0.0f) return ::copysignf(CUDART_INF_F, -x);
    bool x_is_int = (x == ::truncf(x));
    if (x < 0.0f) {
        if (x_is_int) return ::nanf("");
        float q = 0.0f;
        float r = ::modff(x, &q);
        float pi_over_tan = 3.14159265358979323846f / ::tanf(3.14159265358979323846f * r);
        return f_digamma_f32(1.0f - x) - pi_over_tan;
    }
    float result = 0.0f;
    while (x < 10.0f) {
        result -= 1.0f / x;
        x += 1.0f;
    }
    if (x == 10.0f) return result + PSI_10;
    static constexpr float A[7] = {
         8.33333333333333333333e-2f,
        -2.10927960927960927961e-2f,
         7.57575757575757575758e-3f,
        -4.16666666666666666667e-3f,
         3.96825396825396825397e-3f,
        -8.33333333333333333333e-3f,
         8.33333333333333333333e-2f,
    };
    float y = 0.0f;
    if (x < 1.0e17f) {
        float z = 1.0f / (x * x);
        float p = A[0];
        #pragma unroll
        for (int i = 1; i <= 6; ++i) p = p * z + A[i];
        y = z * p;
    }
    return result + ::logf(x) - (0.5f / x) - y;
}

__device__ __forceinline__ float f_trigamma_f32(float x) {
    if (::isnan(x)) return x;
    if (x <= 0.0f) {
        if (x == ::truncf(x)) return CUDART_INF_F;
        float q = 0.0f;
        float r = ::modff(x, &q);
        float s = ::sinf(3.14159265358979323846f * r);
        return (9.86960440108935861883f / (s * s)) - f_trigamma_f32(1.0f - x);
    }
    float result = 0.0f;
    while (x < 8.0f) {
        result += 1.0f / (x * x);
        x += 1.0f;
    }
    float inv = 1.0f / x;
    float inv2 = inv * inv;
    // Asymptotic expansion: 1/x + 1/(2x^2) + 1/(6x^3) - 1/(30x^5) + 1/(42x^7) - 1/(30x^9)
    float poly = 1.0f + inv * (0.5f + inv * (
        0.16666666666666666f + inv2 * (
        -0.03333333333333333f + inv2 * (
        0.023809523809523808f - inv2 * 0.03333333333333333f))));
    return result + inv * poly;
}

__device__ __forceinline__ float gelu_tanh_value(float x) {
    const float cubic = x * x * x;
    return ::tanhf(0.7978845608028654f * ::fmaf(0.044715f, cubic, x));
}

template <int OP>
__device__ __forceinline__ float apply_unary_f32(float x, float p0, float p1, int flags) {
    switch (OP) {
        case (int)FastUnaryOp::Exp:         return ::expf(x);
        case (int)FastUnaryOp::Log:         return ::logf(x);
        case (int)FastUnaryOp::Log1p:       return ::log1pf(x);
        case (int)FastUnaryOp::Log2:        return ::log2f(x);
        case (int)FastUnaryOp::Exp2:        return ::exp2f(x);
        case (int)FastUnaryOp::Expm1:       return ::expm1f(x);
        case (int)FastUnaryOp::Sqrt:        return ::sqrtf(x);
        case (int)FastUnaryOp::Rsqrt:       return ::rsqrtf(x);
        case (int)FastUnaryOp::Reciprocal:  return 1.0f / x;
        case (int)FastUnaryOp::Abs:         return ::fabsf(x);
        case (int)FastUnaryOp::Neg:         return -x;
        case (int)FastUnaryOp::Sin:         return ::sinf(x);
        case (int)FastUnaryOp::Cos:         return ::cosf(x);
        case (int)FastUnaryOp::Tan:         return ::tanf(x);
        case (int)FastUnaryOp::Tanh:        return ::tanhf(x);
        case (int)FastUnaryOp::Sigmoid:     return 1.0f / (1.0f + ::expf(-x));
        case (int)FastUnaryOp::Relu:        return x < 0.0f ? 0.0f : x;
        case (int)FastUnaryOp::Erf:         return ::erff(x);
        case (int)FastUnaryOp::Floor:       return ::floorf(x);
        case (int)FastUnaryOp::Ceil:        return ::ceilf(x);
        case (int)FastUnaryOp::Round:       return ::rintf(x);
        case (int)FastUnaryOp::Trunc:       return ::truncf(x);
        case (int)FastUnaryOp::Sign:        return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
        case (int)FastUnaryOp::Deg2Rad:     return x * 0.017453292519943295f;
        case (int)FastUnaryOp::Rad2Deg:     return x * 57.29577951308232f;
        case (int)FastUnaryOp::Lgamma:      return ::lgammaf(x);
        case (int)FastUnaryOp::Digamma:     return f_digamma_f32(x);
        case (int)FastUnaryOp::Clamp: {
            if (::isnan(x)) return x;
            float v = x;
            if ((flags & 1) && v < p0) v = p0;
            if ((flags & 2) && v > p1) v = p1;
            return v;
        }
        case (int)FastUnaryOp::Hardswish: {
            if (::isnan(x)) return x;
            if (x <= -3.0f) return 0.0f;
            if (x >= 3.0f) return x;
            return x * (x + 3.0f) * (1.0f / 6.0f);
        }
        case (int)FastUnaryOp::Hardsigmoid: {
            if (::isnan(x)) return x;
            if (x <= -3.0f) return 0.0f;
            if (x >= 3.0f) return 1.0f;
            return (x + 3.0f) * (1.0f / 6.0f);
        }
        case (int)FastUnaryOp::Hardtanh: {
            if (::isnan(x)) return x;
            if (::isnan(p0)) return p0;
            if (::isnan(p1)) return p1;
            return x < p0 ? p0 : (x > p1 ? p1 : x);
        }
        case (int)FastUnaryOp::Elu:         return x > 0.0f ? x : p0 * ::expm1f(x);
        case (int)FastUnaryOp::Celu:        return x > 0.0f ? x : p0 * ::expm1f(x / p0);
        case (int)FastUnaryOp::Selu: {
            const float a = 1.6732632423543772848170429916717f;
            const float s = 1.0507009873554804934193349852946f;
            return x > 0.0f ? (s * x) : (s * a * ::expm1f(x));
        }
        case (int)FastUnaryOp::Softplus: {
            float bx = p0 * x;
            return bx > p1 ? x : (::log1pf(::expf(bx)) / p0);
        }
        case (int)FastUnaryOp::Mish: {
            float sp = x > 20.0f ? x : ::log1pf(::expf(x));
            return x * ::tanhf(sp);
        }
        case (int)FastUnaryOp::Logsigmoid: {
            float m = x < 0.0f ? x : 0.0f;
            return m - ::log1pf(::expf(-::fabsf(x)));
        }
        case (int)FastUnaryOp::Gelu:        return 0.5f * x * (1.0f + ::erff(x * 0.7071067811865476f));
        case (int)FastUnaryOp::GeluTanh: {
            return (0.5f * x) * (1.0f + gelu_tanh_value(x));
        }
        case (int)FastUnaryOp::Silu:        return x / (1.0f + ::expf(-x));
        case (int)FastUnaryOp::LeakyRelu:   return x >= 0.0f ? x : p0 * x;
        case (int)FastUnaryOp::Asin:        return ::asinf(x);
        case (int)FastUnaryOp::Acos:        return ::acosf(x);
        case (int)FastUnaryOp::Atan:        return ::atanf(x);
        case (int)FastUnaryOp::Sinh:        return ::sinhf(x);
        case (int)FastUnaryOp::Cosh:        return ::coshf(x);
        case (int)FastUnaryOp::Asinh:       return ::asinhf(x);
        case (int)FastUnaryOp::Acosh:       return ::acoshf(x);
        case (int)FastUnaryOp::Atanh:       return ::atanhf(x);
        case (int)FastUnaryOp::Erfinv:      return ::erfinvf(x);
        case (int)FastUnaryOp::Tanhshrink:  return x - ::tanhf(x);
        case (int)FastUnaryOp::Square:      return x * x;
        case (int)FastUnaryOp::Softsign:    return x / (1.0f + ::fabsf(x));
        case (int)FastUnaryOp::Trigamma:    return f_trigamma_f32(x);
        default:                            return x;
    }
}

template <int OP>
__device__ __forceinline__ float apply_binary_f32(float a, float b) {
    switch (OP) {
        case (int)FastBinaryOp::GeluTanhBackward: {
            const float t = gelu_tanh_value(a);
            const float sech2 = ::fmaf(-t, t, 1.0f);
            const float d_inner = 0.7978845608028654f * ::fmaf(3.0f * 0.044715f, a * a, 1.0f);
            return b * (0.5f * a * sech2 * d_inner + 0.5f * (1.0f + t));
        }
        case (int)FastBinaryOp::Pow:       return f_signed_powf(a, b);
        case (int)FastBinaryOp::Atan2:     return ::atan2f(a, b);
        case (int)FastBinaryOp::Add:       return a + b;
        case (int)FastBinaryOp::Sub:       return a - b;
        case (int)FastBinaryOp::Mul:       return a * b;
        case (int)FastBinaryOp::Div:       return a / b;
        case (int)FastBinaryOp::Maximum:   return (::isnan(a) || ::isnan(b)) ? ::nanf("") : (a > b ? a : b);
        case (int)FastBinaryOp::Minimum:   return (::isnan(a) || ::isnan(b)) ? ::nanf("") : (a < b ? a : b);
        case (int)FastBinaryOp::Hypot:     return ::hypotf(a, b);
        case (int)FastBinaryOp::LogAddExp: {
            if (::isnan(a) || ::isnan(b)) return ::nanf("");
            if (a == b && ::isinf(a)) return a;
            float m = ::fmaxf(a, b);
            float d = ::fabsf(a - b);
            return m + ::log1pf(::expf(-d));
        }
        case (int)FastBinaryOp::FloorDiv:  return f_floor_div_f32(a, b);
        case (int)FastBinaryOp::Fmod:      return ::fmodf(a, b);
        case (int)FastBinaryOp::Remainder: return f_floor_mod_f32(a, b);
        default: return a;
    }
}

} // namespace fast_ops_detail
} // namespace jittor
