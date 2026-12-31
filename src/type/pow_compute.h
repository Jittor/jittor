// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <cmath>
#include <limits>
#include <type_traits>
#include "core/common.h"

// Sign-aware & precision-preserving pow helpers for CUDA and CPU codegen.
// CUDA's ::pow (especially under --use_fast_math) returns NaN for a negative
// base x even when the exponent y is integer-valued. Integral outputs use
// exact uint64 modular binary exponentiation so Tier-0 and Tier-1 match bit-
// for-bit (e.g. int64(3)**34, int64(2**53+1)**1, and odd parity above 2^53).
//
// CUDA `_signed_pow*` stays strictly under `#ifdef JIT_cuda` while CPU uses
// distinct `_cpu_pow_as` under `#ifndef JIT_cuda`, so a host unit mistakenly
// handed the CUDA op table still fails to compile rather than silently passing.

namespace jittor {

#ifdef JIT_cuda
#define JT_POW_QUAL inline __device__
#else
#define JT_POW_QUAL inline
#endif

JT_POW_QUAL uint64 _pow_int_core_u64(uint64 b, uint64 e, bool base_neg1, bool exp_neg) {
    if (e == 0ULL) return 1ULL;
    if (b == 1ULL) return 1ULL;
    if (base_neg1) return (e & 1ULL) ? static_cast<uint64>(-1LL) : 1ULL;
    if (exp_neg) return 0ULL;
    if (b == 0ULL) return 0ULL;
    uint64 res = 1ULL;
    while (e > 0ULL) {
        if (e & 1ULL) res *= b;
        e >>= 1;
        if (e > 0ULL) b *= b;
    }
    return res;
}

template <typename T, typename std::enable_if<std::is_integral<T>::value && std::is_signed<T>::value, int>::type = 0>
JT_POW_QUAL uint64 _pow_int_to_u64(T v) { return static_cast<uint64>(static_cast<int64>(v)); }
template <typename T, typename std::enable_if<std::is_integral<T>::value && std::is_unsigned<T>::value, int>::type = 0>
JT_POW_QUAL uint64 _pow_int_to_u64(T v) { return static_cast<uint64>(v); }

template <typename T, typename std::enable_if<std::is_integral<T>::value && std::is_signed<T>::value, int>::type = 0>
JT_POW_QUAL bool _pow_int_is_neg1(T v) { return static_cast<int64>(v) == -1LL; }
template <typename T, typename std::enable_if<std::is_integral<T>::value && std::is_unsigned<T>::value, int>::type = 0>
JT_POW_QUAL bool _pow_int_is_neg1(T) { return false; }

template <typename T, typename std::enable_if<std::is_integral<T>::value && std::is_signed<T>::value, int>::type = 0>
JT_POW_QUAL bool _pow_int_is_neg(T v) { return static_cast<int64>(v) < 0LL; }
template <typename T, typename std::enable_if<std::is_integral<T>::value && std::is_unsigned<T>::value, int>::type = 0>
JT_POW_QUAL bool _pow_int_is_neg(T) { return false; }

template <typename Tz>
JT_POW_QUAL Tz _pow_int_cast_out(uint64 r) { return static_cast<Tz>(r); }
template <>
JT_POW_QUAL bool _pow_int_cast_out<bool>(uint64 r) { return r != 0ULL; }

template <typename T, typename std::enable_if<std::is_arithmetic<T>::value, int>::type = 0>
JT_POW_QUAL double _pow_to_f64(T v) { return static_cast<double>(v); }
template <typename T, typename std::enable_if<!std::is_arithmetic<T>::value, int>::type = 0>
JT_POW_QUAL double _pow_to_f64(T v) { return static_cast<double>(static_cast<float>(v)); }

#ifdef JIT_cuda

inline __device__ float _signed_pow_f32_f32(float x, float y) {
    if (y == 2.0f) return x * x;
    if (y == 1.0f) return x;
    if (y == 0.0f) return 1.0f;
    if (y == 3.0f) return (x * x) * x;
    if (y == -1.0f) return 1.0f / x;
    if (x < 0.0f && ::floorf(y) == y)
        return ::powf(-x, y) * (::fmodf(y, 2.0f) != 0.0f ? -1.0f : 1.0f);
    return ::powf(x, y);
}

inline __device__ float _signed_pow_f32_i64(float x, int64 y) {
    if (y == 2) return x * x;
    if (y == 1) return x;
    if (y == 0) return 1.0f;
    if (y == 3) return (x * x) * x;
    if (y == -1) return 1.0f / x;
    const bool odd = (y & 1) != 0;
    if (x == 0.0f) {
        const bool neg = ::signbit(x) && odd;
        if (y < 0) return neg ? -INFINITY : INFINITY;
        return neg ? -0.0f : 0.0f;
    }
    if (x < 0.0f) {
        float r = ::powf(-x, static_cast<float>(y));
        return odd ? -r : r;
    }
    return ::powf(x, static_cast<float>(y));
}

inline __device__ float _signed_pow_f32_u64(float x, uint64 y) {
    if (y == 2u) return x * x;
    if (y == 1u) return x;
    if (y == 0u) return 1.0f;
    if (y == 3u) return (x * x) * x;
    const bool odd = (y & 1u) != 0u;
    if (x == 0.0f)
        return (::signbit(x) && odd) ? -0.0f : 0.0f;
    if (x < 0.0f) {
        float r = ::powf(-x, static_cast<float>(y));
        return odd ? -r : r;
    }
    return ::powf(x, static_cast<float>(y));
}

inline __device__ double _signed_pow_f64_f64(double x, double y) {
    if (y == 2.0) return x * x;
    if (y == 1.0) return x;
    if (y == 0.0) return 1.0;
    if (y == 3.0) return (x * x) * x;
    if (y == -1.0) return 1.0 / x;
    if (x < 0.0 && ::floor(y) == y)
        return ::pow(-x, y) * (::fmod(y, 2.0) != 0.0 ? -1.0 : 1.0);
    return ::pow(x, y);
}

inline __device__ double _signed_pow_f64_i64(double x, int64 y) {
    if (y == 2) return x * x;
    if (y == 1) return x;
    if (y == 0) return 1.0;
    if (y == 3) return (x * x) * x;
    if (y == -1) return 1.0 / x;
    const bool odd = (y & 1) != 0;
    if (x == 0.0) {
        const bool neg = ::signbit(x) && odd;
        if (y < 0) return neg ? -static_cast<double>(INFINITY) : static_cast<double>(INFINITY);
        return neg ? -0.0 : 0.0;
    }
    if (x < 0.0) {
        double r = ::pow(-x, static_cast<double>(y));
        return odd ? -r : r;
    }
    return ::pow(x, static_cast<double>(y));
}

inline __device__ double _signed_pow_f64_u64(double x, uint64 y) {
    if (y == 2u) return x * x;
    if (y == 1u) return x;
    if (y == 0u) return 1.0;
    if (y == 3u) return (x * x) * x;
    const bool odd = (y & 1u) != 0u;
    if (x == 0.0)
        return (::signbit(x) && odd) ? -0.0 : 0.0;
    if (x < 0.0) {
        double r = ::pow(-x, static_cast<double>(y));
        return odd ? -r : r;
    }
    return ::pow(x, static_cast<double>(y));
}

template <typename Ty, typename std::enable_if<std::is_integral<Ty>::value && std::is_signed<Ty>::value, int>::type = 0>
inline __device__ float _signed_pow_f32_dispatch(float x, Ty y) {
    return _signed_pow_f32_i64(x, static_cast<int64>(y));
}
template <typename Ty, typename std::enable_if<std::is_integral<Ty>::value && std::is_unsigned<Ty>::value, int>::type = 0>
inline __device__ float _signed_pow_f32_dispatch(float x, Ty y) {
    return _signed_pow_f32_u64(x, static_cast<uint64>(y));
}
template <typename Ty, typename std::enable_if<!std::is_integral<Ty>::value, int>::type = 0>
inline __device__ float _signed_pow_f32_dispatch(float x, Ty y) {
    return _signed_pow_f32_f32(x, static_cast<float>(y));
}

template <typename Ty, typename std::enable_if<std::is_integral<Ty>::value && std::is_signed<Ty>::value, int>::type = 0>
inline __device__ double _signed_pow_f64_dispatch(double x, Ty y) {
    return _signed_pow_f64_i64(x, static_cast<int64>(y));
}
template <typename Ty, typename std::enable_if<std::is_integral<Ty>::value && std::is_unsigned<Ty>::value, int>::type = 0>
inline __device__ double _signed_pow_f64_dispatch(double x, Ty y) {
    return _signed_pow_f64_u64(x, static_cast<uint64>(y));
}
template <typename Ty, typename std::enable_if<!std::is_integral<Ty>::value, int>::type = 0>
inline __device__ double _signed_pow_f64_dispatch(double x, Ty y) {
    return _signed_pow_f64_f64(x, _pow_to_f64(y));
}

// Output-type-aware CUDA entry point:
// - integral Tz with integral inputs: exact uint64 modular binary exponentiation
// - float32 Tz: pure FP32 computation (avoids 1/64-rate FP64 pow on consumer GPUs)
// - float64 Tz: full FP64 computation with exact integral-exponent parity
template <typename Tz, bool IsInt = std::is_integral<Tz>::value>
struct _SignedPowTyped {
    template <typename Tx, typename Ty>
    static inline __device__ Tz eval(Tx x, Ty y) {
        return static_cast<Tz>(_signed_pow_f64_dispatch(_pow_to_f64(x), y));
    }
};

template <typename Tz>
struct _SignedPowTyped<Tz, true> {
    template <typename Tx, typename Ty,
              typename std::enable_if<std::is_integral<Tx>::value && std::is_integral<Ty>::value, int>::type = 0>
    static inline __device__ Tz eval(Tx x, Ty y) {
        return _pow_int_cast_out<Tz>(_pow_int_core_u64(
            _pow_int_to_u64(x), _pow_int_to_u64(y),
            _pow_int_is_neg1(x), _pow_int_is_neg(y)));
    }
    template <typename Tx, typename Ty,
              typename std::enable_if<!(std::is_integral<Tx>::value && std::is_integral<Ty>::value), int>::type = 0>
    static inline __device__ Tz eval(Tx x, Ty y) {
        return static_cast<Tz>(_signed_pow_f64_dispatch(_pow_to_f64(x), y));
    }
};

template <>
struct _SignedPowTyped<float, false> {
    template <typename Tx, typename Ty>
    static inline __device__ float eval(Tx x, Ty y) {
        return _signed_pow_f32_dispatch(static_cast<float>(x), y);
    }
};

template <typename Tz, typename Tx, typename Ty>
inline __device__ Tz _signed_pow_as(Tx x, Ty y) {
    return _SignedPowTyped<Tz>::eval(x, y);
}

inline __device__ float _signed_pow(float x, float y) {
    return _signed_pow_f32_f32(x, y);
}

template <typename Tx, typename Ty>
inline __device__ double _signed_pow(Tx x_in, Ty y_in) {
    return _signed_pow_f64_dispatch(_pow_to_f64(x_in), y_in);
}

#else

inline float _cpu_pow_f32_i64(float x, int64 y) {
    if (y == 2) return x * x;
    if (y == 1) return x;
    if (y == 0) return 1.0f;
    if (y == 3) return (x * x) * x;
    if (y == -1) return 1.0f / x;
    const bool odd = (y & 1) != 0;
    if (x == 0.0f) {
        const bool neg = std::signbit(x) && odd;
        if (y < 0) return neg ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
        return neg ? -0.0f : 0.0f;
    }
    if (x < 0.0f) {
        float r = std::pow(-x, static_cast<float>(y));
        return odd ? -r : r;
    }
    return std::pow(x, static_cast<float>(y));
}

inline float _cpu_pow_f32_u64(float x, uint64 y) {
    if (y == 2u) return x * x;
    if (y == 1u) return x;
    if (y == 0u) return 1.0f;
    if (y == 3u) return (x * x) * x;
    const bool odd = (y & 1u) != 0u;
    if (x == 0.0f)
        return (std::signbit(x) && odd) ? -0.0f : 0.0f;
    if (x < 0.0f) {
        float r = std::pow(-x, static_cast<float>(y));
        return odd ? -r : r;
    }
    return std::pow(x, static_cast<float>(y));
}

inline double _cpu_pow_f64_i64(double x, int64 y) {
    if (y == 2) return x * x;
    if (y == 1) return x;
    if (y == 0) return 1.0;
    if (y == 3) return (x * x) * x;
    if (y == -1) return 1.0 / x;
    const bool odd = (y & 1) != 0;
    if (x == 0.0) {
        const bool neg = std::signbit(x) && odd;
        if (y < 0) return neg ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
        return neg ? -0.0 : 0.0;
    }
    if (x < 0.0) {
        double r = std::pow(-x, static_cast<double>(y));
        return odd ? -r : r;
    }
    return std::pow(x, static_cast<double>(y));
}

inline double _cpu_pow_f64_u64(double x, uint64 y) {
    if (y == 2u) return x * x;
    if (y == 1u) return x;
    if (y == 0u) return 1.0;
    if (y == 3u) return (x * x) * x;
    const bool odd = (y & 1u) != 0u;
    if (x == 0.0)
        return (std::signbit(x) && odd) ? -0.0 : 0.0;
    if (x < 0.0) {
        double r = std::pow(-x, static_cast<double>(y));
        return odd ? -r : r;
    }
    return std::pow(x, static_cast<double>(y));
}

template <typename Ty, typename std::enable_if<std::is_integral<Ty>::value && std::is_signed<Ty>::value, int>::type = 0>
inline float _cpu_pow_f32_dispatch(float x, Ty y) {
    return _cpu_pow_f32_i64(x, static_cast<int64>(y));
}
template <typename Ty, typename std::enable_if<std::is_integral<Ty>::value && std::is_unsigned<Ty>::value, int>::type = 0>
inline float _cpu_pow_f32_dispatch(float x, Ty y) {
    return _cpu_pow_f32_u64(x, static_cast<uint64>(y));
}
template <typename Ty, typename std::enable_if<!std::is_integral<Ty>::value, int>::type = 0>
inline float _cpu_pow_f32_dispatch(float x, Ty y) {
    return std::pow(x, static_cast<float>(y));
}

template <typename Ty, typename std::enable_if<std::is_integral<Ty>::value && std::is_signed<Ty>::value, int>::type = 0>
inline double _cpu_pow_f64_dispatch(double x, Ty y) {
    return _cpu_pow_f64_i64(x, static_cast<int64>(y));
}
template <typename Ty, typename std::enable_if<std::is_integral<Ty>::value && std::is_unsigned<Ty>::value, int>::type = 0>
inline double _cpu_pow_f64_dispatch(double x, Ty y) {
    return _cpu_pow_f64_u64(x, static_cast<uint64>(y));
}
template <typename Ty, typename std::enable_if<!std::is_integral<Ty>::value, int>::type = 0>
inline double _cpu_pow_f64_dispatch(double x, Ty y) {
    return std::pow(x, _pow_to_f64(y));
}

template <typename Tz, bool IsInt = std::is_integral<Tz>::value>
struct _CpuPowTyped {
    // float32, float16, bfloat16
    template <typename Tx, typename Ty>
    static inline Tz eval(Tx x, Ty y) {
        return static_cast<Tz>(_cpu_pow_f32_dispatch(static_cast<float>(x), y));
    }
};

template <>
struct _CpuPowTyped<double, false> {
    template <typename Tx, typename Ty>
    static inline double eval(Tx x, Ty y) {
        return _cpu_pow_f64_dispatch(_pow_to_f64(x), y);
    }
};

template <typename Tz>
struct _CpuPowTyped<Tz, true> {
    template <typename Tx, typename Ty,
              typename std::enable_if<std::is_integral<Tx>::value && std::is_integral<Ty>::value, int>::type = 0>
    static inline Tz eval(Tx x, Ty y) {
        return _pow_int_cast_out<Tz>(_pow_int_core_u64(
            _pow_int_to_u64(x), _pow_int_to_u64(y),
            _pow_int_is_neg1(x), _pow_int_is_neg(y)));
    }
    template <typename Tx, typename Ty,
              typename std::enable_if<!(std::is_integral<Tx>::value && std::is_integral<Ty>::value), int>::type = 0>
    static inline Tz eval(Tx x, Ty y) {
        return static_cast<Tz>(_cpu_pow_f64_dispatch(_pow_to_f64(x), y));
    }
};

template <typename Tz, typename Tx, typename Ty>
inline Tz _cpu_pow_as(Tx x, Ty y) {
    return _CpuPowTyped<Tz>::eval(x, y);
}

#endif

#undef JT_POW_QUAL

} // jittor
