// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include <cmath>

namespace jittor {

// Native complex64 = a float32 (real, imag) pair (8 bytes, matches numpy complex64 /
// NPY_CFLOAT layout). Injected into generated kernels by ComplexOpType::post_pass when
// "complex64" appears in the source (mirrors type/fp16_compute.h).
#if defined(JIT_cuda) && !defined(IS_ACL)
#define JT_CPLX_HD __host__ __device__
#else
#define JT_CPLX_HD
#endif

inline JT_CPLX_HD bool jt_cplx_isfinite(float v) {
#ifdef __CUDA_ARCH__
    return isfinite(v);
#else
    return std::isfinite(v);
#endif
}
inline JT_CPLX_HD bool jt_cplx_isfinite(double v) {
#ifdef __CUDA_ARCH__
    return isfinite(v);
#else
    return std::isfinite(v);
#endif
}

struct complex64 {
    float real, imag;
    JT_CPLX_HD complex64() : real(0), imag(0) {}
    JT_CPLX_HD complex64(float r) : real(r), imag(0) {}
    JT_CPLX_HD complex64(float r, float i) : real(r), imag(i) {}
};

inline JT_CPLX_HD complex64 operator+(complex64 a, complex64 b) { return complex64(a.real+b.real, a.imag+b.imag); }
inline JT_CPLX_HD complex64 operator-(complex64 a, complex64 b) { return complex64(a.real-b.real, a.imag-b.imag); }
inline JT_CPLX_HD complex64 operator-(complex64 a) { return complex64(-a.real, -a.imag); }
inline JT_CPLX_HD complex64 operator*(complex64 a, complex64 b) {
    return complex64(a.real*b.real - a.imag*b.imag, a.real*b.imag + a.imag*b.real);
}
inline JT_CPLX_HD complex64 operator/(complex64 a, complex64 b) {
    // Scaled Smith's algorithm: prescale by exact powers of 2 when either
    // operand is near FLT_MAX or subnormal so neither numerator nor Smith's
    // denominator (b_hi + b_lo * r) can overflow or underflow for finite results.
    float ar = ::fabsf(a.real), ai = ::fabsf(a.imag);
    float br = ::fabsf(b.real), bi = ::fabsf(b.imag);
    float amax = ar >= ai ? ar : ai;
    float bmax = br >= bi ? br : bi;
    if (bmax == 0.0f) {  // b == 0: preserve unscaled 0/0 and x/0 semantics
        float d = b.real*b.real + b.imag*b.imag;
        return complex64((a.real*b.real + a.imag*b.imag)/d, (a.imag*b.real - a.real*b.imag)/d);
    }
    if (jt_cplx_isfinite(amax) && jt_cplx_isfinite(bmax)) {
        if (amax > 8.0e37f || bmax > 8.0e37f) {
            a.real *= 0.25f; a.imag *= 0.25f;
            b.real *= 0.25f; b.imag *= 0.25f;
            br *= 0.25f; bi *= 0.25f;
        } else if (bmax < 1.0e-30f && amax < 1.0e18f) {
            constexpr float up = 18446744073709551616.0f;  // 2^64
            a.real *= up; a.imag *= up;
            b.real *= up; b.imag *= up;
            br *= up; bi *= up;
        }
    }
    if (br >= bi) {
        float r = b.imag / b.real, d = b.real + b.imag*r;
        return complex64((a.real + a.imag*r)/d, (a.imag - a.real*r)/d);
    }
    float r = b.real / b.imag, d = b.imag + b.real*r;
    return complex64((a.real*r + a.imag)/d, (a.imag*r - a.real)/d);
}
inline JT_CPLX_HD bool operator==(complex64 a, complex64 b) { return a.real==b.real && a.imag==b.imag; }
inline JT_CPLX_HD bool operator!=(complex64 a, complex64 b) { return !(a==b); }
inline JT_CPLX_HD complex64 jt_conj(complex64 a) { return complex64(a.real, -a.imag); }
inline JT_CPLX_HD float jt_creal(complex64 a) { return a.real; }
// hypot, not the square root of a sum of squares, which overflows or
// underflows for components far from 1 although |z| is representable.
inline JT_CPLX_HD float jt_cabs(complex64 a) { return ::hypotf(a.real, a.imag); }

// Complex transcendentals (principal branches), matching numpy/torch. ::expf/::cosf/etc are
// __host__ __device__ under JIT_cuda (as is jt_cabs's ::hypotf), so these work on both backends.
inline JT_CPLX_HD complex64 jt_cexp(complex64 a) {
    float e = ::expf(a.real);
    return complex64(e*::cosf(a.imag), e*::sinf(a.imag));        // e^(a+bi)=e^a(cos b + i sin b)
}
inline JT_CPLX_HD complex64 jt_clog(complex64 a) {              // log z = ln|z| + i*arg z
    // Compute ln|z| = ln(m) + 0.5 * log1p((mn/m)^2) so finite components whose
    // hypot exceeds FLT_MAX (e.g. 3e38 + 3e38j) still yield a finite real part.
    float ax = ::fabsf(a.real), ay = ::fabsf(a.imag);
    float hi = ax >= ay ? ax : ay;
    float lo = ax >= ay ? ay : ax;
    float log_abs;
    if (hi == 0.0f) {
        log_abs = ::logf(0.0f);
    } else if (!jt_cplx_isfinite(hi)) {
        log_abs = ::logf(::hypotf(a.real, a.imag));
    } else {
        float r = lo / hi;
        log_abs = ::logf(hi) + 0.5f * ::log1pf(r * r);
    }
    return complex64(log_abs, ::atan2f(a.imag, a.real));
}
inline JT_CPLX_HD complex64 jt_csin(complex64 a) {
    return complex64(::sinf(a.real)*::coshf(a.imag), ::cosf(a.real)*::sinhf(a.imag));
}
inline JT_CPLX_HD complex64 jt_ccos(complex64 a) {
    return complex64(::cosf(a.real)*::coshf(a.imag), -::sinf(a.real)*::sinhf(a.imag));
}
inline JT_CPLX_HD complex64 jt_csqrt(complex64 a) {             // principal sqrt
    // Prescale by exact powers of 2 before hypot when inputs approach FLT_MAX
    // or subnormal range so hypot never overflows to Inf for finite inputs.
    float ax = ::fabsf(a.real), ay = ::fabsf(a.imag);
    if (ax == 0.0f && ay == 0.0f) return complex64(0.0f, 0.0f);
    float t;
    if (jt_cplx_isfinite(ax) && jt_cplx_isfinite(ay)) {
        if (ax > 8.0e37f || ay > 8.0e37f) {
            float sx = ax * 0.25f, sy = ay * 0.25f;
            float h = ::hypotf(sx, sy);
            t = 2.0f * ::sqrtf(0.5f * sx + 0.5f * h);
        } else if (ax < 1.0e-30f && ay < 1.0e-30f) {
            constexpr float up = 18446744073709551616.0f;       // 2^64
            constexpr float inv_sqrt_up = 2.3283064365386963e-10f; // 2^-32
            float sx = ax * up, sy = ay * up;
            float h = ::hypotf(sx, sy);
            t = inv_sqrt_up * ::sqrtf(0.5f * sx + 0.5f * h);
        } else {
            float h = ::hypotf(ax, ay);
            t = ::sqrtf(0.5f * ax + 0.5f * h);
        }
    } else {
        float h = ::hypotf(ax, ay);
        t = ::sqrtf(0.5f * ax + 0.5f * h);
    }
    float other = 0.5f * ay / t;
    float re = a.real >= 0 ? t : other;
    float im = a.real >= 0 ? other : t;
    return complex64(re, a.imag < 0 ? -im : im);
}

// Principal power z^w with torch's tensor-exponent semantics (std::pow): a
// zero base gives 0 for Re w > 0, inf+nanj for a real w < 0 and nan+nanj
// otherwise -- 0^0 included, which is exp(0 * log 0); any other base gives 1
// for w == 0. A small integer exponent is repeated multiplication (exact for
// Gaussian integers, unlike exp(w log z)); everything else is exp(w log z),
// with log's branch cut on the negative axis. torch's Python-scalar exponents
// 0 and 1 (ones, identity) are special-cased in `jittor.pow` instead, which is
// where a scalar exponent can still be told from a tensor one.
inline JT_CPLX_HD complex64 jt_cpow(complex64 a, complex64 b) {
    if (a.real == 0 && a.imag == 0) {
        if (b.real > 0) return complex64(0, 0);
        if (b.imag == 0 && b.real < 0) return complex64(INFINITY, NAN);
        return complex64(NAN, NAN);
    }
    if (b.real == 0 && b.imag == 0) return complex64(1, 0);
    if (b.imag == 0 && b.real == ::truncf(b.real) && ::fabsf(b.real) < 100) {
        int n = (int)b.real;
        int m = n < 0 ? -n : n;
        complex64 r(1, 0), p = a;
        while (m) {
            if (m & 1) r = r * p;
            m >>= 1;
            if (m) p = p * p;
        }
        return n < 0 ? complex64(1, 0) / r : r;
    }
    return jt_cexp(b * jt_clog(a));
}

// complex sum/reduce on CUDA needs an atomicAdd overload: decompose into independent
// real/imag float atomicAdds (sum is commutative per-component, so this is correct).
#if defined(JIT_cuda) && !defined(IS_ACL)
inline __device__ complex64 atomicAdd(complex64* addr, complex64 v) {
    // ::atomicAdd forces the global float overload (our complex64 atomicAdd would
    // otherwise hide it for unqualified lookup inside namespace jittor).
    return complex64(::atomicAdd(&addr->real, v.real), ::atomicAdd(&addr->imag, v.imag));
}
#endif

// Native complex128 = a float64 (real, imag) pair (16 bytes, matches numpy complex128 /
// NPY_CDOUBLE layout). Exact mirror of complex64 above, over double instead of float --
// kept as a plain duplicate (not a template) to match the rest of this file's style and
// keep ComplexOpType's string-keyed expression table dtype-name-agnostic (it substitutes
// whichever struct's operators the generated kernel's Tx/Ty picks).
struct complex128 {
    double real, imag;
    JT_CPLX_HD complex128() : real(0), imag(0) {}
    JT_CPLX_HD complex128(double r) : real(r), imag(0) {}
    JT_CPLX_HD complex128(double r, double i) : real(r), imag(i) {}
    // Widening, like float -> double: a complex64 value stored into a
    // complex128 tensor (setitem) needs it to compile at all.
    JT_CPLX_HD complex128(complex64 c) : real(c.real), imag(c.imag) {}
    // Narrowing only on request, the way torch casts an assigned value to
    // the target dtype.
    JT_CPLX_HD explicit operator complex64() const {
        return complex64((float)real, (float)imag);
    }
};

inline JT_CPLX_HD complex128 operator+(complex128 a, complex128 b) { return complex128(a.real+b.real, a.imag+b.imag); }
inline JT_CPLX_HD complex128 operator-(complex128 a, complex128 b) { return complex128(a.real-b.real, a.imag-b.imag); }
inline JT_CPLX_HD complex128 operator-(complex128 a) { return complex128(-a.real, -a.imag); }
inline JT_CPLX_HD complex128 operator*(complex128 a, complex128 b) {
    return complex128(a.real*b.real - a.imag*b.imag, a.real*b.imag + a.imag*b.real);
}
inline JT_CPLX_HD complex128 operator/(complex128 a, complex128 b) {
    // Scaled Smith's algorithm: prescale by exact powers of 2 when either
    // operand is near DBL_MAX or subnormal so neither numerator nor Smith's
    // denominator (b_hi + b_lo * r) can overflow or underflow for finite results.
    double ar = ::fabs(a.real), ai = ::fabs(a.imag);
    double br = ::fabs(b.real), bi = ::fabs(b.imag);
    double amax = ar >= ai ? ar : ai;
    double bmax = br >= bi ? br : bi;
    if (bmax == 0.0) {  // b == 0: preserve unscaled 0/0 and x/0 semantics
        double d = b.real*b.real + b.imag*b.imag;
        return complex128((a.real*b.real + a.imag*b.imag)/d, (a.imag*b.real - a.real*b.imag)/d);
    }
    if (jt_cplx_isfinite(amax) && jt_cplx_isfinite(bmax)) {
        if (amax > 4.0e307 || bmax > 4.0e307) {
            a.real *= 0.25; a.imag *= 0.25;
            b.real *= 0.25; b.imag *= 0.25;
            br *= 0.25; bi *= 0.25;
        } else if (bmax < 1.0e-290 && amax < 1.0e150) {
            constexpr double up = 1.3407807929942597e154;  // 2^512
            a.real *= up; a.imag *= up;
            b.real *= up; b.imag *= up;
            br *= up; bi *= up;
        }
    }
    if (br >= bi) {
        double r = b.imag / b.real, d = b.real + b.imag*r;
        return complex128((a.real + a.imag*r)/d, (a.imag - a.real*r)/d);
    }
    double r = b.real / b.imag, d = b.imag + b.real*r;
    return complex128((a.real*r + a.imag)/d, (a.imag*r - a.real)/d);
}
inline JT_CPLX_HD bool operator==(complex128 a, complex128 b) { return a.real==b.real && a.imag==b.imag; }
inline JT_CPLX_HD bool operator!=(complex128 a, complex128 b) { return !(a==b); }
inline JT_CPLX_HD complex128 jt_conj(complex128 a) { return complex128(a.real, -a.imag); }
inline JT_CPLX_HD double jt_creal(complex128 a) { return a.real; }
// hypot, not the square root of a sum of squares, which overflows or
// underflows for components far from 1 although |z| is representable.
inline JT_CPLX_HD double jt_cabs(complex128 a) { return ::hypot(a.real, a.imag); }

inline JT_CPLX_HD complex128 jt_cexp(complex128 a) {
    double e = ::exp(a.real);
    return complex128(e*::cos(a.imag), e*::sin(a.imag));
}
inline JT_CPLX_HD complex128 jt_clog(complex128 a) {
    double ax = ::fabs(a.real), ay = ::fabs(a.imag);
    double hi = ax >= ay ? ax : ay;
    double lo = ax >= ay ? ay : ax;
    double log_abs;
    if (hi == 0.0) {
        log_abs = ::log(0.0);
    } else if (!jt_cplx_isfinite(hi)) {
        log_abs = ::log(::hypot(a.real, a.imag));
    } else {
        double r = lo / hi;
        log_abs = ::log(hi) + 0.5 * ::log1p(r * r);
    }
    return complex128(log_abs, ::atan2(a.imag, a.real));
}
inline JT_CPLX_HD complex128 jt_csin(complex128 a) {
    return complex128(::sin(a.real)*::cosh(a.imag), ::cos(a.real)*::sinh(a.imag));
}
inline JT_CPLX_HD complex128 jt_ccos(complex128 a) {
    return complex128(::cos(a.real)*::cosh(a.imag), -::sin(a.real)*::sinh(a.imag));
}
inline JT_CPLX_HD complex128 jt_csqrt(complex128 a) {
    double ax = ::fabs(a.real), ay = ::fabs(a.imag);
    if (ax == 0.0 && ay == 0.0) return complex128(0.0, 0.0);
    double t;
    if (jt_cplx_isfinite(ax) && jt_cplx_isfinite(ay)) {
        if (ax > 4.0e307 || ay > 4.0e307) {
            double sx = ax * 0.25, sy = ay * 0.25;
            double h = ::hypot(sx, sy);
            t = 2.0 * ::sqrt(0.5 * sx + 0.5 * h);
        } else if (ax < 1.0e-290 && ay < 1.0e-290) {
            constexpr double up = 1.3407807929942597e154;        // 2^512
            constexpr double inv_sqrt_up = 8.636168555094445e-78; // 2^-256
            double sx = ax * up, sy = ay * up;
            double h = ::hypot(sx, sy);
            t = inv_sqrt_up * ::sqrt(0.5 * sx + 0.5 * h);
        } else {
            double h = ::hypot(ax, ay);
            t = ::sqrt(0.5 * ax + 0.5 * h);
        }
    } else {
        double h = ::hypot(ax, ay);
        t = ::sqrt(0.5 * ax + 0.5 * h);
    }
    double other = 0.5 * ay / t;
    double re = a.real >= 0 ? t : other;
    double im = a.real >= 0 ? other : t;
    return complex128(re, a.imag < 0 ? -im : im);
}

// As the complex64 jt_cpow above.
inline JT_CPLX_HD complex128 jt_cpow(complex128 a, complex128 b) {
    if (a.real == 0 && a.imag == 0) {
        if (b.real > 0) return complex128(0, 0);
        if (b.imag == 0 && b.real < 0) return complex128(INFINITY, NAN);
        return complex128(NAN, NAN);
    }
    if (b.real == 0 && b.imag == 0) return complex128(1, 0);
    if (b.imag == 0 && b.real == ::trunc(b.real) && ::fabs(b.real) < 100) {
        int n = (int)b.real;
        int m = n < 0 ? -n : n;
        complex128 r(1, 0), p = a;
        while (m) {
            if (m & 1) r = r * p;
            m >>= 1;
            if (m) p = p * p;
        }
        return n < 0 ? complex128(1, 0) / r : r;
    }
    return jt_cexp(b * jt_clog(a));
}

// double atomicAdd needs compute capability >= 6.0, already assumed by this
// project's maintained CUDA baseline.
#if defined(JIT_cuda) && !defined(IS_ACL)
inline __device__ complex128 atomicAdd(complex128* addr, complex128 v) {
    return complex128(::atomicAdd(&addr->real, v.real), ::atomicAdd(&addr->imag, v.imag));
}
#endif

// Explicit precision-cast helpers between the two complex widths (used by
// ComplexOpType's "cast" codegen instead of an implicit converting
// constructor, so complex64 and complex128 don't need to know about each
// other's existence/order in this file).
inline JT_CPLX_HD complex128 jt_c64_to_c128(complex64 a) { return complex128((double)a.real, (double)a.imag); }
inline JT_CPLX_HD complex64 jt_c128_to_c64(complex128 a) { return complex64((float)a.real, (float)a.imag); }

}
