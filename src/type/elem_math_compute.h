// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// Maintainers: Jittor core maintainers.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <cmath>
#include <limits>
#include <type_traits>
#include "core/common.h"
#include "type/fp_class_compute.h"

// Shared IEEE-compliant elementwise math helpers for CPU, CUDA/HIP JIT
// kernels, and Tier-0 meta-op execution.
//
// NaN/Inf classification uses `_fp_isnan`/`_fp_isinf` (integer bit tests from
// `type/fp_class_compute.h`) so fast-math / `-ffinite-math-only` cannot fold
// away special-value guards.

namespace jittor {

#if defined(JIT_cuda) && !defined(IS_ACL)
#define JT_ELEM_MATH_HD __host__ __device__
#else
#define JT_ELEM_MATH_HD
#endif

JT_ELEM_MATH_HD inline float _sign(float x) {
    if (_fp_isnan(x)) return x;
    return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}

JT_ELEM_MATH_HD inline double _sign(double x) {
    if (_fp_isnan(x)) return x;
    return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
}

JT_ELEM_MATH_HD inline bool _sign(bool x) {
    return x;
}

template <typename T,
          typename std::enable_if<std::is_integral<T>::value && std::is_signed<T>::value, int>::type = 0>
JT_ELEM_MATH_HD inline T _sign(T x) {
    return static_cast<T>((x > T(0)) - (x < T(0)));
}

template <typename T,
          typename std::enable_if<std::is_integral<T>::value && std::is_unsigned<T>::value && !std::is_same<T, bool>::value, int>::type = 0>
JT_ELEM_MATH_HD inline T _sign(T x) {
    return static_cast<T>(x > T(0));
}

JT_ELEM_MATH_HD inline float _hypot(float a, float b) {
    if (_fp_isinf(a) || _fp_isinf(b)) {
#ifdef __CUDA_ARCH__
        return __uint_as_float(0x7f800000u);
#else
        return std::numeric_limits<float>::infinity();
#endif
    }
#ifdef __CUDA_ARCH__
    return ::hypotf(a, b);
#else
    return std::hypot(a, b);
#endif
}

JT_ELEM_MATH_HD inline double _hypot(double a, double b) {
    if (_fp_isinf(a) || _fp_isinf(b)) {
#ifdef __CUDA_ARCH__
        return __longlong_as_double(0x7ff0000000000000ll);
#else
        return std::numeric_limits<double>::infinity();
#endif
    }
#ifdef __CUDA_ARCH__
    return ::hypot(a, b);
#else
    return std::hypot(a, b);
#endif
}

JT_ELEM_MATH_HD inline float _logaddexp(float a, float b) {
    if (_fp_isnan(a) || _fp_isnan(b)) return a + b;
    if (a == b) {
        if (_fp_isinf(a)) return a;
        return a + 0.6931471805599453094172f;
    }
    float m = (a > b) ? a : b;
    float d = (a > b) ? (b - a) : (a - b);
#ifdef __CUDA_ARCH__
    return m + ::log1pf(::expf(d));
#else
    return m + std::log1p(std::exp(d));
#endif
}

JT_ELEM_MATH_HD inline double _logaddexp(double a, double b) {
    if (_fp_isnan(a) || _fp_isnan(b)) return a + b;
    if (a == b) {
        if (_fp_isinf(a)) return a;
        return a + 0.693147180559945309417232121458176568;
    }
    double m = (a > b) ? a : b;
    double d = (a > b) ? (b - a) : (a - b);
#ifdef __CUDA_ARCH__
    return m + ::log1p(::exp(d));
#else
    return m + std::log1p(std::exp(d));
#endif
}

JT_ELEM_MATH_HD inline float _xlogy(float x, float y) {
    if (_fp_isnan(y)) return y;
    if (x == 0.0f) return 0.0f;
#ifdef __CUDA_ARCH__
    return x * ::logf(y);
#else
    return x * std::log(y);
#endif
}

JT_ELEM_MATH_HD inline double _xlogy(double x, double y) {
    if (_fp_isnan(y)) return y;
    if (x == 0.0) return 0.0;
#ifdef __CUDA_ARCH__
    return x * ::log(y);
#else
    return x * std::log(y);
#endif
}

#undef JT_ELEM_MATH_HD

} // namespace jittor
