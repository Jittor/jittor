// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#ifdef IS_ROCM
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "type/rocm_bfloat16.h"
#else
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#endif
#include <cstdint>
#include "core/common.h"

// CUDA and HIP have no atomicAdd(long long*, long long) (only int / unsigned int /
// unsigned long long int). int64 reduce.add / scatter-add over an int64 Var
// (e.g. attention_mask.sum(-1) on int64, common in HF/verl) emits a raw
// atomicAdd(int64*, int64) and fails to COMPILE. Provide a GLOBAL overload
// (NOT inside namespace jittor -- that would hide CUDA's builtin atomicAdd
// overloads for float/int) that adds via the unsigned-64 reinterpretation;
// two's-complement add gives the same low-64 bit pattern signed/unsigned.
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ inline long long atomicAdd(long long* a, long long b) {
    return (long long)atomicAdd((unsigned long long int*)a, (unsigned long long int)b);
}
#endif

#ifdef IS_ROCM
// jittor::bfloat16 has no native atomicAdd overload on all supported HIP SDKs.
// Update its packed halfword with a 32-bit CAS, preserving the adjacent value.
template<int op>
__device__ inline jittor::bfloat16 rocm_bf16_atomic_update(jittor::bfloat16* address, jittor::bfloat16 value) {
    auto* base = reinterpret_cast<unsigned int*>(reinterpret_cast<size_t>(address) & ~size_t(3));
    unsigned int shift = (reinterpret_cast<size_t>(address) & 3) * 8;
    unsigned int mask = 0xffffu << shift;
    unsigned int old = atomicCAS(base, 0u, 0u), assumed;
    jittor::bfloat16 current;
    do {
        assumed = old;
        current.data = (assumed & mask) >> shift;
        float a = float(current), b = float(value);
        float next = op == 0 ? a + b : op == 1 ? a * b :
            (a != a ? a : (b != b ? b : (op == 2 ? (a > b ? a : b) : (a < b ? a : b))));
        jittor::bfloat16 converted(next);
        unsigned int merged = (assumed & ~mask) | (unsigned(converted.data) << shift);
        old = atomicCAS(base, assumed, merged);
    } while (old != assumed);
    return current;
}

__device__ inline jittor::bfloat16 atomicAdd(jittor::bfloat16* a, jittor::bfloat16 b) {
    return rocm_bf16_atomic_update<0>(a, b);
}

template<int op>
__device__ inline __half rocm_fp16_atomic_update(__half* address, __half value) {
    auto* base = reinterpret_cast<unsigned int*>(reinterpret_cast<size_t>(address) & ~size_t(3));
    unsigned int shift = (reinterpret_cast<size_t>(address) & 3) * 8;
    unsigned int mask = 0xffffu << shift;
    unsigned int old = atomicCAS(base, 0u, 0u), assumed;
    __half current;
    do {
        assumed = old;
        unsigned short cur_bits = static_cast<unsigned short>((assumed & mask) >> shift);
        current = __ushort_as_half(cur_bits);
        float a = __half2float(current), b = __half2float(value);
        float next = op == 0 ? a + b : op == 1 ? a * b :
            (a != a ? a : (b != b ? b : (op == 2 ? (a > b ? a : b) : (a < b ? a : b))));
        __half converted = (op >= 2 && a != a) ? current :
                           (op >= 2 && b != b) ? value : __float2half(next);
        unsigned int merged = (assumed & ~mask) | (unsigned(__half_as_ushort(converted)) << shift);
        old = atomicCAS(base, assumed, merged);
    } while (old != assumed);
    return current;
}
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
// CUDA only exposes integer atomics for 32/64-bit words. Update one packed
// byte/halfword with a 32-bit CAS so native narrow reductions can keep their
// input dtype instead of relying on a caller-side promotion.
template<class T, int op>
__device__ inline T cuda_atomic_narrow_rmw(T* address, T val) {
    unsigned int* base = (unsigned int*)((size_t)address & ~(size_t)0x3);
    unsigned int shift = (((size_t)address) & 0x3) * 8;
    unsigned int value_mask = (1u << (sizeof(T) * 8)) - 1u;
    unsigned int mask = value_mask << shift;
    unsigned int old = atomicCAS(base, 0u, 0u);
    unsigned int assumed;
    do {
        assumed = old;
        T current = (T)((assumed & mask) >> shift);
        T next = op == 0 ? (T)(current + val) :
                 op == 1 ? (T)((unsigned int)current * (unsigned int)val) :
                 op == 2 ? (val > current ? val : current) :
                 op == 3 ? (val < current ? val : current) :
                 op == 4 ? (T)(current | val) :
                 op == 5 ? (T)(current & val) :
                           (T)(current ^ val);
        unsigned int merged = (assumed & ~mask)
            | ((((unsigned int)next) & value_mask) << shift);
        old = atomicCAS(base, assumed, merged);
    } while (old != assumed);
    return (T)((assumed & mask) >> shift);
}

__device__ inline unsigned char atomicAdd(unsigned char* a, unsigned char b) {
    return cuda_atomic_narrow_rmw<unsigned char, 0>(a, b);
}
__device__ inline signed char atomicAdd(signed char* a, signed char b) {
    return cuda_atomic_narrow_rmw<signed char, 0>(a, b);
}
__device__ inline short atomicAdd(short* a, short b) {
    return cuda_atomic_narrow_rmw<short, 0>(a, b);
}
#ifdef __HIPCC__
__device__ inline unsigned short atomicAdd(unsigned short* a, unsigned short b) {
    return cuda_atomic_narrow_rmw<unsigned short, 0>(a, b);
}
#endif

// CUDA exposes atomicOr/atomicAnd/atomicXor only for 32/64-bit words, but the
// parallel and atomic-tuner passes lower a narrow `a = a || b` (bool
// semantics) or `a = a | b` reduction to `atomicOr(&a, bool(b))`. With no
// matching overload nvcc rejects the generated fused operator with
//   error: no instance of overloaded function "atomicOr" matches the argument
//   list -- argument types are: (jittor::uint8 *, jittor::uint8)
// which is how a uint8/bool `any()` reduction fails to COMPILE on CUDA. The
// narrow forms go through the same 32-bit CAS helper the narrow atomicAdd
// above uses; the op codes are 4=or, 5=and, 6=xor.
__device__ inline unsigned char atomicOr(unsigned char* a, unsigned char b) {
    return cuda_atomic_narrow_rmw<unsigned char, 4>(a, b);
}
__device__ inline unsigned char atomicAnd(unsigned char* a, unsigned char b) {
    return cuda_atomic_narrow_rmw<unsigned char, 5>(a, b);
}
__device__ inline unsigned char atomicXor(unsigned char* a, unsigned char b) {
    return cuda_atomic_narrow_rmw<unsigned char, 6>(a, b);
}
__device__ inline signed char atomicOr(signed char* a, signed char b) {
    return cuda_atomic_narrow_rmw<signed char, 4>(a, b);
}
__device__ inline signed char atomicAnd(signed char* a, signed char b) {
    return cuda_atomic_narrow_rmw<signed char, 5>(a, b);
}
__device__ inline signed char atomicXor(signed char* a, signed char b) {
    return cuda_atomic_narrow_rmw<signed char, 6>(a, b);
}
// A bool result of `any`/`all` (parallel_pass.cc: `a=bool(a||b)`). Every
// thread of the reduction meets at the one output, so the CAS loop above would
// serialise all of them on its word. A bool is stored as 0 or 1, which turns
// both into one 32-bit atomic on the word holding it: OR true sets the
// byte's low bit, AND false clears the byte, and the neighbouring bytes see
// an OR with 0 or an AND with ones. OR false and AND true change nothing, and
// a value that is already the answer needs no write.
__device__ inline bool atomicOr(bool* a, bool b) {
    bool current = *(volatile bool*)a;
    if (!b || current) return current;
    unsigned int* base = (unsigned int*)((size_t)a & ~(size_t)0x3);
    unsigned int shift = (((size_t)a) & 0x3) * 8;
    return (atomicOr(base, 1u << shift) >> shift) & 0xffu;
}
__device__ inline bool atomicAnd(bool* a, bool b) {
    bool current = *(volatile bool*)a;
    if (b || !current) return current;
    unsigned int* base = (unsigned int*)((size_t)a & ~(size_t)0x3);
    unsigned int shift = (((size_t)a) & 0x3) * 8;
    return (atomicAnd(base, ~(0xffu << shift)) >> shift) & 0xffu;
}
// XOR with bool semantics. Only called when `b` is true -- an XOR with false
// changes nothing -- and then it toggles the byte's low bit, which is the same
// packed-word trick the other two use. A bool is stored 0 or 1, so toggling
// that bit is `a ^ b`.
__device__ inline bool atomicXor(bool* a, bool b) {
    if (!b) return *(volatile bool*)a;
    unsigned int* base = (unsigned int*)((size_t)a & ~(size_t)0x3);
    unsigned int shift = (((size_t)a) & 0x3) * 8;
    return (atomicXor(base, 1u << shift) >> shift) & 0xffu;
}

// 16-bit words. short and unsigned short reach the same `a = a && b` /
// `a = a & b` lowerings as the 8-bit forms above, and CUDA has no
// `atomicAnd(short*, short)` either, so int16/uint16 logical and bitwise
// reductions failed to COMPILE. `cuda_atomic_narrow_rmw` already handles a
// 2-byte field.
__device__ inline short atomicOr(short* a, short b) {
    return cuda_atomic_narrow_rmw<short, 4>(a, b);
}
__device__ inline short atomicAnd(short* a, short b) {
    return cuda_atomic_narrow_rmw<short, 5>(a, b);
}
__device__ inline short atomicXor(short* a, short b) {
    return cuda_atomic_narrow_rmw<short, 6>(a, b);
}
__device__ inline unsigned short atomicOr(unsigned short* a, unsigned short b) {
    return cuda_atomic_narrow_rmw<unsigned short, 4>(a, b);
}
__device__ inline unsigned short atomicAnd(unsigned short* a, unsigned short b) {
    return cuda_atomic_narrow_rmw<unsigned short, 5>(a, b);
}
__device__ inline unsigned short atomicXor(unsigned short* a, unsigned short b) {
    return cuda_atomic_narrow_rmw<unsigned short, 6>(a, b);
}

// `uint64` is `unsigned long` on LP64, which is a different type from the
// `unsigned long long` CUDA's 64-bit atomics take. The pointer does not
// convert, so a uint64 logical or bitwise reduction failed to COMPILE while
// int64 (`long long`) worked. Delegate to the 64-bit word atomic; the LP64
// guard keeps the delegation from applying where `unsigned long` is 32-bit.
#if (defined(__LP64__) || defined(_LP64)) && !defined(__HIPCC__)
__device__ inline unsigned long atomicOr(unsigned long* a, unsigned long b) {
    return (unsigned long)atomicOr((unsigned long long*)a,
                                   (unsigned long long)b);
}
__device__ inline unsigned long atomicAnd(unsigned long* a, unsigned long b) {
    return (unsigned long)atomicAnd((unsigned long long*)a,
                                    (unsigned long long)b);
}
__device__ inline unsigned long atomicXor(unsigned long* a, unsigned long b) {
    return (unsigned long)atomicXor((unsigned long long*)a,
                                    (unsigned long long)b);
}
#endif
#ifdef __HIPCC__
__device__ inline long long atomicOr(long long* a, long long b) {
    return (long long)atomicOr((unsigned long long*)a, (unsigned long long)b);
}
__device__ inline long long atomicAnd(long long* a, long long b) {
    return (long long)atomicAnd((unsigned long long*)a, (unsigned long long)b);
}
__device__ inline long long atomicXor(long long* a, long long b) {
    return (long long)atomicXor((unsigned long long*)a, (unsigned long long)b);
}
#endif
#endif

namespace jittor {

#ifdef IS_ROCM
__device__ inline bfloat16 cuda_atomic_mul(bfloat16* a, bfloat16 b) {
    return rocm_bf16_atomic_update<1>(a, b);
}
__device__ inline bfloat16 cuda_atomic_max(bfloat16* a, bfloat16 b) {
    return rocm_bf16_atomic_update<2>(a, b);
}
__device__ inline bfloat16 cuda_atomic_min(bfloat16* a, bfloat16 b) {
    return rocm_bf16_atomic_update<3>(a, b);
}
__device__ inline bfloat16 cuda_atomic_max_rmw(bfloat16* a, bfloat16 b) {
    return rocm_bf16_atomic_update<2>(a, b);
}
__device__ inline bfloat16 cuda_atomic_min_rmw(bfloat16* a, bfloat16 b) {
    return rocm_bf16_atomic_update<3>(a, b);
}
#endif

__device__ inline static int floatToOrderedInt(float floatVal) {
    int intVal = __float_as_int( floatVal );
    return (intVal >= 0 ) ? intVal : intVal ^ 0x7FFFFFFF;
}
__device__ inline static float orderedIntToFloat(int intVal) {
    return __int_as_float((intVal >= 0) ? intVal : intVal ^ 0x7FFFFFFF);
}

__global__ inline static void fix_float_kernel(float* x, int64_t num) {
    int64_t tid = static_cast<int64_t>(threadIdx.x)
        + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    int64_t tnum = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < num; i += tnum)
        x[i] = orderedIntToFloat(__float_as_int(x[i]));
}


__device__ inline static long long floatToOrderedInt(double floatVal) {
    long long intVal = __double_as_longlong( floatVal );
    return (intVal >= 0 ) ? intVal : intVal ^ 0x7FFFFFFFFFFFFFFF;
}
__device__ inline static double orderedIntToFloat(long long intVal) {
    return __longlong_as_double((intVal >= 0) ? intVal : intVal ^ 0x7FFFFFFFFFFFFFFF);
}

__global__ inline static void fix_float_kernel(double* x, int64_t num) {
    int64_t tid = static_cast<int64_t>(threadIdx.x)
        + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    int64_t tnum = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < num; i += tnum)
        x[i] = orderedIntToFloat(__double_as_longlong(x[i]));
}

template<class T>
inline static void fix_float(T* x, int64_t num) {
    if (num <= 0) return;
    int64_t blocks = (num - 1) / 1024 + 1;
    unsigned int grid = static_cast<unsigned int>(blocks < 256 ? blocks : 256);
    fix_float_kernel<<<grid, 1024>>>(x, num);
}

// A NaN has to win these whichever sign it carries, and the ordered-int
// encoding does not give that for free. floatToOrderedInt is monotone on real
// numbers, and it puts a *positive* NaN above +inf (so atomicMax keeps one and
// atomicMin drops it) and a *negative* NaN below -inf (so atomicMin keeps one
// and atomicMax drops it). Measured: with the kernel body already NaN correct,
// `jt.max` over an array holding -nan still returned 1.0 and `jt.min` over one
// holding +nan did the same, at every size that reaches the atomic.
//
// So a NaN is encoded as the extreme key of the operation instead of its own
// ordered value: 0x7FFFFFFF is the largest key atomicMax can be given and
// decodes to a NaN, 0x80000000 the smallest for atomicMin and decodes to one
// too. Any NaN therefore beats every real number in either direction, and a
// NaN already in the accumulator is never displaced because nothing can
// outrank the extreme. The decode is unchanged, so float_atomic_fix_pass and
// fix_float() keep working exactly as before.
__device__ inline static int orderedIntForMax(float v) {
    return (v != v) ? (int)0x7FFFFFFF : floatToOrderedInt(v);
}
__device__ inline static int orderedIntForMin(float v) {
    return (v != v) ? (int)0x80000000 : floatToOrderedInt(v);
}
__device__ inline static long long orderedIntForMax(double v) {
    return (v != v) ? (long long)0x7FFFFFFFFFFFFFFFLL : floatToOrderedInt(v);
}
__device__ inline static long long orderedIntForMin(double v) {
    return (v != v) ? (long long)0x8000000000000000LL : floatToOrderedInt(v);
}

template<class T> __device__
T cuda_atomic_max(T* a, T b) {
    return atomicMax(a, b);
}

template<> __device__
inline float cuda_atomic_max(float* a, float b) {
    return orderedIntToFloat(atomicMax((int *)a, orderedIntForMax(b)));
}

#ifndef NO_ATOMIC64
template<> __device__
inline double cuda_atomic_max(double* a, double b) {
    return orderedIntToFloat(atomicMax((long long *)a, orderedIntForMax(b)));
}
#endif

template<class T> __device__
T cuda_atomic_min(T* a, T b) {
    return atomicMin(a, b);
}

template<> __device__
inline float cuda_atomic_min(float* a, float b) {
    return orderedIntToFloat(atomicMin((int *)a, orderedIntForMin(b)));
}

#ifndef NO_ATOMIC64
template<> __device__
inline double cuda_atomic_min(double* a, double b) {
    return orderedIntToFloat(atomicMin((long long *)a, orderedIntForMin(b)));
}
#endif

template<> __device__ inline uint8 cuda_atomic_max(uint8* address, uint8 val) {
    return ::cuda_atomic_narrow_rmw<uint8, 2>(address, val);
}
template<> __device__ inline uint8 cuda_atomic_min(uint8* address, uint8 val) {
    return ::cuda_atomic_narrow_rmw<uint8, 3>(address, val);
}
#ifdef IS_ROCM
template<> __device__ inline uint16 cuda_atomic_max(uint16* address, uint16 val) {
    return ::cuda_atomic_narrow_rmw<uint16, 2>(address, val);
}
template<> __device__ inline uint16 cuda_atomic_min(uint16* address, uint16 val) {
    return ::cuda_atomic_narrow_rmw<uint16, 3>(address, val);
}
#endif

// narrow-int 8/16-bit atomicMax/Min via 32-bit CAS (CUDA has no char/short atomics).
// Needed for reduce.maximum/minimum over int8/int16 on CUDA (e.g. bool() on an int8
// tensor inside model.generate -> reduce.maximum<int8>). Read the enclosing aligned
// 32-bit word, splice the byte/half (sign-correct), atomicCAS. Verified vs numpy.
template<> __device__ inline int8 cuda_atomic_max(int8* address, int8 val) {
    unsigned int* base=(unsigned int*)((size_t)address & ~(size_t)0x3);
    unsigned int shift=(((size_t)address)&0x3)*8;
    unsigned int mask=((unsigned int)(0xFFu))<<shift;
    unsigned int old=*base, assumed;
    do { assumed=old;
        int8 cur=(int8)(unsigned char)((assumed&mask)>>shift);
        int8 nv = val > cur ? val : cur;
        unsigned int merged=(assumed&~mask)|(((unsigned int)(unsigned char)nv&(unsigned int)(0xFFu))<<shift);
        old=atomicCAS(base,assumed,merged);
    } while(assumed!=old);
    return (int8)(unsigned char)((assumed&mask)>>shift); }
template<> __device__ inline int8 cuda_atomic_min(int8* address, int8 val) {
    unsigned int* base=(unsigned int*)((size_t)address & ~(size_t)0x3);
    unsigned int shift=(((size_t)address)&0x3)*8;
    unsigned int mask=((unsigned int)(0xFFu))<<shift;
    unsigned int old=*base, assumed;
    do { assumed=old;
        int8 cur=(int8)(unsigned char)((assumed&mask)>>shift);
        int8 nv = val < cur ? val : cur;
        unsigned int merged=(assumed&~mask)|(((unsigned int)(unsigned char)nv&(unsigned int)(0xFFu))<<shift);
        old=atomicCAS(base,assumed,merged);
    } while(assumed!=old);
    return (int8)(unsigned char)((assumed&mask)>>shift); }
template<> __device__ inline int16 cuda_atomic_max(int16* address, int16 val) {
    unsigned int* base=(unsigned int*)((size_t)address & ~(size_t)0x3);
    unsigned int shift=(((size_t)address)&0x3)*8;
    unsigned int mask=((unsigned int)(0xFFFFu))<<shift;
    unsigned int old=*base, assumed;
    do { assumed=old;
        int16 cur=(int16)(unsigned short)((assumed&mask)>>shift);
        int16 nv = val > cur ? val : cur;
        unsigned int merged=(assumed&~mask)|(((unsigned int)(unsigned short)nv&(unsigned int)(0xFFFFu))<<shift);
        old=atomicCAS(base,assumed,merged);
    } while(assumed!=old);
    return (int16)(unsigned short)((assumed&mask)>>shift); }
template<> __device__ inline int16 cuda_atomic_min(int16* address, int16 val) {
    unsigned int* base=(unsigned int*)((size_t)address & ~(size_t)0x3);
    unsigned int shift=(((size_t)address)&0x3)*8;
    unsigned int mask=((unsigned int)(0xFFFFu))<<shift;
    unsigned int old=*base, assumed;
    do { assumed=old;
        int16 cur=(int16)(unsigned short)((assumed&mask)>>shift);
        int16 nv = val < cur ? val : cur;
        unsigned int merged=(assumed&~mask)|(((unsigned int)(unsigned short)nv&(unsigned int)(0xFFFFu))<<shift);
        old=atomicCAS(base,assumed,merged);
    } while(assumed!=old);
    return (int16)(unsigned short)((assumed&mask)>>shift); }

template <class T> struct int_mapper {
    typedef T src;
    typedef T target;
    inline static __device__ target to_int(src a) { return a; }
    inline static __device__ target* to_intp(src* a) { return a; }
    inline static __device__ src from_int(target a) { return a; }
};

template <> struct int_mapper<float> {
    typedef float src;
    typedef int target;
    inline static __device__ target to_int(src a) { return __float_as_int(a); }
    inline static __device__ target* to_intp(src* a) { return (target*)a; }
    inline static __device__ src from_int(target a) { return __int_as_float(a); }
};

template <> struct int_mapper<__half> {
    typedef __half src;
    typedef unsigned short target;
    inline static __device__ target to_int(src a) { return __half_as_ushort(a); }
    inline static __device__ target* to_intp(src* a) { return (target*)a; }
    inline static __device__ src from_int(target a) { return __ushort_as_half(a); }
};
#if CUDA_ARCH >= 800
template <> struct int_mapper<__nv_bfloat16> {
    typedef __nv_bfloat16 src;
    typedef unsigned short target;
    inline static __device__ target to_int(src a) { return __bfloat16_as_ushort(a); }
    inline static __device__ target* to_intp(src* a) { return (target*)a; }
    inline static __device__ src from_int(target a) { return __ushort_as_bfloat16(a); }
};
#endif

template <> struct int_mapper<double> {
    typedef double src;
    // `unsigned long long int`, not `long long`: the 64-bit `atomicCAS` takes
    // the unsigned type and CUDA has no signed overload, exactly as the int64
    // note further down says. With the signed typedef, `cuda_atomic_mul<double>`
    // did not compile at all -- `prod()` over a float64 Var on CUDA failed in
    // nvcc with "no instance of overloaded function atomicCAS matches the
    // argument list", not at runtime.
    typedef unsigned long long int target;
    inline static __device__ target to_int(src a) { return (target)__double_as_longlong(a); }
    inline static __device__ target* to_intp(src* a) { return (target*)a; }
    inline static __device__ src from_int(target a) { return __longlong_as_double((long long)a); }
};

#ifdef JT_CPLX_HD
template <> struct int_mapper<jittor::complex64> {
    typedef jittor::complex64 src;
    typedef unsigned long long int target;
    inline static __device__ target to_int(src a) {
        unsigned int r = __float_as_uint(a.real);
        unsigned int i = __float_as_uint(a.imag);
        return ((target)i << 32) | (target)r;
    }
    inline static __device__ target* to_intp(src* a) { return (target*)a; }
    inline static __device__ src from_int(target a) {
        return src(__uint_as_float((unsigned int)(a & 0xffffffffull)),
                   __uint_as_float((unsigned int)(a >> 32)));
    }
};
#endif

template<class T> __device__
T cuda_atomic_mul(T* a, T b) {
    auto old_f = *a;
    auto old = int_mapper<T>::to_int(old_f);
    auto a_i = int_mapper<T>::to_intp(a);
    while (1) {
        auto assume = old;
        old = atomicCAS(a_i, assume, int_mapper<T>::to_int(old_f*b));
        old_f = int_mapper<T>::from_int(old);
        if (assume==old) break;
    }
    return old_f;
}

template<> __device__ inline uint8 cuda_atomic_mul(uint8* a, uint8 b) {
    return ::cuda_atomic_narrow_rmw<uint8, 1>(a, b);
}
template<> __device__ inline int8 cuda_atomic_mul(int8* a, int8 b) {
    return ::cuda_atomic_narrow_rmw<int8, 1>(a, b);
}
template<> __device__ inline int16 cuda_atomic_mul(int16* a, int16 b) {
    return ::cuda_atomic_narrow_rmw<int16, 1>(a, b);
}

#ifdef IS_ROCM
template<> __device__ inline uint16 cuda_atomic_mul(uint16* a, uint16 b) {
    return ::cuda_atomic_narrow_rmw<uint16, 1>(a, b);
}
template<> __device__ inline __half cuda_atomic_mul(__half* a, __half b) {
    return rocm_fp16_atomic_update<1>(a, b);
}
#else
// Self-contained bf16 multiply atomic. The generic cuda_atomic_mul template
// relies on int_mapper<__nv_bfloat16>, which is gated behind `#if CUDA_ARCH>=800`
// (a macro nvcc does not define) and is therefore compiled out, so the template
// fails to instantiate for bf16. This non-template overload is an exact match
// (preferred over the template) and uses __CUDA_ARCH__ directly.
__device__
inline __nv_bfloat16 cuda_atomic_mul(__nv_bfloat16* a, __nv_bfloat16 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto a_i = (unsigned short*)a;
    unsigned short old = __bfloat16_as_ushort(*a);
    while (1) {
        __nv_bfloat16 old_f = __ushort_as_bfloat16(old);
        auto assume = old;
        old = atomicCAS(a_i, assume,
            __bfloat16_as_ushort(__float2bfloat16(__bfloat162float(old_f) * __bfloat162float(b))));
        if (assume==old) break;
    }
    return __ushort_as_bfloat16(old);
#else
    __nv_bfloat16 old = *a; *a = __float2bfloat16(__bfloat162float(old) * __bfloat162float(b)); return old;
#endif
}
#endif

// Self-contained int64 multiply atomic. The generic cuda_atomic_mul template
// instantiates int_mapper<T> (undefined for `long long`) and calls
// atomicCAS(long long*, ...) (no such CUDA overload -- only int / unsigned int /
// unsigned long long int exist), so `prod()`/scatter-multiply over an int64 Var
// fails to COMPILE. Needed because torch metadata like image_grid_thw is int64
// and `.prod()` runs on it. This non-template overload is an exact match
// (preferred over the template) and CASes on the unsigned-64 reinterpretation;
// two's-complement multiply gives the same low-64 bit pattern for signed/unsigned.
__device__
inline long long cuda_atomic_mul(long long* a, long long b) {
    auto a_i = (unsigned long long int*)a;
    unsigned long long int old = *a_i;
    while (1) {
        long long old_f = (long long)old;
        auto assume = old;
        old = atomicCAS(a_i, assume, (unsigned long long int)(old_f * b));
        if (assume==old) break;
    }
    return (long long)old;
}

// Self-contained half/bf16 max and min atomics. These four used to be
// `template<>` specialisations of `cuda_atomic_max`/`min` behind
// `#if CUDA_ARCH >= 800` -- and `CUDA_ARCH` is not a macro nvcc defines, which
// the `_rmw` family below and `cuda_atomic_mul(__nv_bfloat16*)` above both say
// in as many words. The block was compiled out, every call landed on the
// generic template's `atomicMax`/`atomicMin`, and nvcc answered "no instance of
// overloaded function atomicMax matches the argument list: (jittor::float16 *,
// jittor::float16)". So a float16 or bfloat16 `max`/`min` *reduction* on CUDA
// did not compile at all.
//
// It stayed invisible because `reduce_dtype_infer` widened a half reduce's
// output to float32 before the kernel was ever requested, so the half kernel
// was never built -- the wrong dtype was hiding a missing kernel. Ask for the
// dtype torch returns and the compile error is what comes back.
//
// Non-template overloads, like `cuda_atomic_mul(__nv_bfloat16*)`: an exact
// match is preferred over the template, so there is nothing left to specialise
// into the wrong place. `__CUDA_ARCH__` goes *inside* the body, which is the
// only form that works -- nvcc parses the file once per device arch and once
// for the host, and a specialisation that exists in some of those passes and
// not others is an ODR problem waiting to happen.
//
// The buffer holds raw IEEE values, not the ordered-int encoding the float and
// double overloads above need: `float_atomic_fix_pass.cc` returns early for
// these two dtypes ("float16 use atomicCAS, because no float16 atomicMax"), so
// a CAS loop on the raw bits is what it is expecting to find.
__device__
inline __half cuda_atomic_max(__half* a, __half b) {
#ifdef IS_ROCM
    return rocm_fp16_atomic_update<2>(a, b);
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    auto a_i = (unsigned short*)a;
    unsigned short old = __half_as_ushort(*a);
    while (1) {
        float o = __half2float(__ushort_as_half(old));
        float v = __half2float(b);
        // `shared_reduce_max`'s rule, written out for the same reason it is:
        // this header is compiled where `JIT_cuda` is not defined, and
        // `type/minmax_compute.h` is `__host__ __device__` only under it. A
        // NaN on either side wins, which is what NumPy, torch 2.13 and
        // `jittor::_max` all do.
        float want = (o != o) ? o : ((v != v) ? v : (o > v ? o : v));
        __half want_h = __float2half(want);
        auto assume = old;
        if (__half_as_ushort(want_h) == old) break;
        old = atomicCAS(a_i, assume, __half_as_ushort(want_h));
        if (assume==old) break;
    }
    return __ushort_as_half(old);
#else
    __half old = *a;
    float o = __half2float(old), v = __half2float(b);
    if (!(o != o) && ((v != v) || !(o > v))) *a = b;
    return old;
#endif
#endif
}

__device__
inline __half cuda_atomic_min(__half* a, __half b) {
#ifdef IS_ROCM
    return rocm_fp16_atomic_update<3>(a, b);
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    auto a_i = (unsigned short*)a;
    unsigned short old = __half_as_ushort(*a);
    while (1) {
        float o = __half2float(__ushort_as_half(old));
        float v = __half2float(b);
        // `shared_reduce_min`'s rule, written out for the same reason it is:
        // this header is compiled where `JIT_cuda` is not defined, and
        // `type/minmax_compute.h` is `__host__ __device__` only under it. A
        // NaN on either side wins, which is what NumPy, torch 2.13 and
        // `jittor::_min` all do.
        float want = (o != o) ? o : ((v != v) ? v : (o < v ? o : v));
        __half want_h = __float2half(want);
        auto assume = old;
        if (__half_as_ushort(want_h) == old) break;
        old = atomicCAS(a_i, assume, __half_as_ushort(want_h));
        if (assume==old) break;
    }
    return __ushort_as_half(old);
#else
    __half old = *a;
    float o = __half2float(old), v = __half2float(b);
    if (!(o != o) && ((v != v) || !(o < v))) *a = b;
    return old;
#endif
#endif
}

#ifndef IS_ROCM
__device__
inline __nv_bfloat16 cuda_atomic_max(__nv_bfloat16* a, __nv_bfloat16 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto a_i = (unsigned short*)a;
    unsigned short old = __bfloat16_as_ushort(*a);
    while (1) {
        float o = __bfloat162float(__ushort_as_bfloat16(old));
        float v = __bfloat162float(b);
        // `shared_reduce_max`'s rule, written out for the same reason it is:
        // this header is compiled where `JIT_cuda` is not defined, and
        // `type/minmax_compute.h` is `__host__ __device__` only under it. A
        // NaN on either side wins, which is what NumPy, torch 2.13 and
        // `jittor::_max` all do.
        float want = (o != o) ? o : ((v != v) ? v : (o > v ? o : v));
        __nv_bfloat16 want_h = __float2bfloat16(want);
        auto assume = old;
        if (__bfloat16_as_ushort(want_h) == old) break;
        old = atomicCAS(a_i, assume, __bfloat16_as_ushort(want_h));
        if (assume==old) break;
    }
    return __ushort_as_bfloat16(old);
#else
    __nv_bfloat16 old = *a;
    float o = __bfloat162float(old), v = __bfloat162float(b);
    if (!(o != o) && ((v != v) || !(o > v))) *a = b;
    return old;
#endif
}

__device__
inline __nv_bfloat16 cuda_atomic_min(__nv_bfloat16* a, __nv_bfloat16 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto a_i = (unsigned short*)a;
    unsigned short old = __bfloat16_as_ushort(*a);
    while (1) {
        float o = __bfloat162float(__ushort_as_bfloat16(old));
        float v = __bfloat162float(b);
        // `shared_reduce_min`'s rule, written out for the same reason it is:
        // this header is compiled where `JIT_cuda` is not defined, and
        // `type/minmax_compute.h` is `__host__ __device__` only under it. A
        // NaN on either side wins, which is what NumPy, torch 2.13 and
        // `jittor::_min` all do.
        float want = (o != o) ? o : ((v != v) ? v : (o < v ? o : v));
        __nv_bfloat16 want_h = __float2bfloat16(want);
        auto assume = old;
        if (__bfloat16_as_ushort(want_h) == old) break;
        old = atomicCAS(a_i, assume, __bfloat16_as_ushort(want_h));
        if (assume==old) break;
    }
    return __ushort_as_bfloat16(old);
#else
    __nv_bfloat16 old = *a;
    float o = __bfloat162float(old), v = __bfloat162float(b);
    if (!(o != o) && ((v != v) || !(o < v))) *a = b;
    return old;
#endif
}
#endif

// ---------------------------------------------------------------------------
// Self-contained raw-float atomic max/min (the "_rmw" family).
//
// IMPORTANT: these are intentionally DIFFERENT from cuda_atomic_max/min above.
// The cuda_atomic_max/min(float*/double*) overloads use the ORDERED-INT trick
// and only produce correct results when the whole buffer has been pre-encoded
// (floatToOrderedInt) and post-decoded (fix_float / float_atomic_fix_pass).
// That pass runs for reduce_op but NOT for setitem_op (whose output is a raw
// cudaMemcpyAsync copy of the input). Feeding a raw float buffer to the
// ordered-int overloads would corrupt it. The _rmw variants below operate on
// raw IEEE values via atomicCAS and need no encode/decode pass, so they are
// safe to call directly on setitem's raw output buffer.
//
// Do NOT route reduce_op through these; and do NOT change the ordered-int
// overloads above — float_atomic_fix_pass depends on them.
// ---------------------------------------------------------------------------

// Generic integral fallback (int32 / int64 etc.): native atomics are already
// correct on raw values.
template<class T> __device__
T cuda_atomic_max_rmw(T* a, T b) {
    return atomicMax(a, b);
}
template<class T> __device__
T cuda_atomic_min_rmw(T* a, T b) {
    return atomicMin(a, b);
}

// float: raw-value CAS loop (no ordered-int encoding).
template<> __device__
inline float cuda_atomic_max_rmw(float* a, float b) {
    auto old_f = *a;
    auto a_i = int_mapper<float>::to_intp(a);
    auto old = int_mapper<float>::to_int(old_f);
    while (1) {
        // NumPy's maximum, matching the CPU lowering: a NaN already in the
        // slot is sticky, and a NaN arriving replaces whatever is there.
        if (old_f != old_f) break;
        if (b == b && !(b > old_f)) break;
        auto assume = old;
        old = atomicCAS(a_i, assume, int_mapper<float>::to_int(b));
        old_f = int_mapper<float>::from_int(old);
        if (assume==old) break;
    }
    return old_f;
}
template<> __device__
inline float cuda_atomic_min_rmw(float* a, float b) {
    auto old_f = *a;
    auto a_i = int_mapper<float>::to_intp(a);
    auto old = int_mapper<float>::to_int(old_f);
    while (1) {
        // NumPy's minimum, matching the CPU lowering: a NaN already in the
        // slot is sticky, and a NaN arriving replaces whatever is there.
        if (old_f != old_f) break;
        if (b == b && !(b < old_f)) break;
        auto assume = old;
        old = atomicCAS(a_i, assume, int_mapper<float>::to_int(b));
        old_f = int_mapper<float>::from_int(old);
        if (assume==old) break;
    }
    return old_f;
}

#ifndef NO_ATOMIC64
// double: 64-bit atomicCAS only has an unsigned-long-long overload, so reinterpret
// the bit pattern through ull (NOT the ordered-int encoding) and compare on the
// decoded double values.
template<> __device__
inline double cuda_atomic_max_rmw(double* a, double b) {
    auto a_i = (unsigned long long*)a;
    auto old = __double_as_longlong(*a);
    while (1) {
        double old_f = __longlong_as_double(old);
        if (old_f != old_f) break;
        if (b == b && !(b > old_f)) break;
        auto assume = old;
        old = (long long)atomicCAS(a_i, (unsigned long long)assume,
                                   (unsigned long long)__double_as_longlong(b));
        if (assume==old) break;
    }
    return __longlong_as_double(old);
}
template<> __device__
inline double cuda_atomic_min_rmw(double* a, double b) {
    auto a_i = (unsigned long long*)a;
    auto old = __double_as_longlong(*a);
    while (1) {
        double old_f = __longlong_as_double(old);
        if (old_f != old_f) break;
        if (b == b && !(b < old_f)) break;
        auto assume = old;
        old = (long long)atomicCAS(a_i, (unsigned long long)assume,
                                   (unsigned long long)__double_as_longlong(b));
        if (assume==old) break;
    }
    return __longlong_as_double(old);
}
#endif

// half / bf16: self-contained raw-value 16-bit CAS loop. These are now the same
// shape as the cuda_atomic_max/min(__half/__nv_bfloat16) overloads above -- the
// reason they had to be written out separately was that those were dead
// (`#if CUDA_ARCH >= 800`, a macro nvcc does not define), which is fixed.
// They stay separate because the _rmw family is called on setitem's raw output
// buffer, where no encode/decode pass runs; the note above this section says
// why that matters for float and double, and for these two dtypes the buffer is
// raw either way.
// atomicCAS(unsigned short*) needs sm_70+; on older arches fall back to a
// (non-atomic) RMW so the build still succeeds.
#ifdef IS_ROCM
template<> __device__ inline uint8 cuda_atomic_max_rmw(uint8* a, uint8 b) { return cuda_atomic_max(a, b); }
template<> __device__ inline uint8 cuda_atomic_min_rmw(uint8* a, uint8 b) { return cuda_atomic_min(a, b); }
template<> __device__ inline int8 cuda_atomic_max_rmw(int8* a, int8 b) { return cuda_atomic_max(a, b); }
template<> __device__ inline int8 cuda_atomic_min_rmw(int8* a, int8 b) { return cuda_atomic_min(a, b); }
template<> __device__ inline int16 cuda_atomic_max_rmw(int16* a, int16 b) { return cuda_atomic_max(a, b); }
template<> __device__ inline int16 cuda_atomic_min_rmw(int16* a, int16 b) { return cuda_atomic_min(a, b); }
template<> __device__ inline uint16 cuda_atomic_max_rmw(uint16* a, uint16 b) { return cuda_atomic_max(a, b); }
template<> __device__ inline uint16 cuda_atomic_min_rmw(uint16* a, uint16 b) { return cuda_atomic_min(a, b); }
#endif

template<> __device__
inline __half cuda_atomic_max_rmw(__half* a, __half b) {
#ifdef IS_ROCM
    return rocm_fp16_atomic_update<2>(a, b);
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    auto a_i = (unsigned short*)a;
    unsigned short old = __half_as_ushort(*a);
    while (1) {
        __half old_f = __ushort_as_half(old);
        if (!(__half2float(b) > __half2float(old_f))) break;
        auto assume = old;
        old = atomicCAS(a_i, assume, __half_as_ushort(b));
        if (assume==old) break;
    }
    return __ushort_as_half(old);
#else
    __half old = *a; if (__half2float(b) > __half2float(old)) *a = b; return old;
#endif
#endif
}
template<> __device__
inline __half cuda_atomic_min_rmw(__half* a, __half b) {
#ifdef IS_ROCM
    return rocm_fp16_atomic_update<3>(a, b);
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    auto a_i = (unsigned short*)a;
    unsigned short old = __half_as_ushort(*a);
    while (1) {
        __half old_f = __ushort_as_half(old);
        if (!(__half2float(b) < __half2float(old_f))) break;
        auto assume = old;
        old = atomicCAS(a_i, assume, __half_as_ushort(b));
        if (assume==old) break;
    }
    return __ushort_as_half(old);
#else
    __half old = *a; if (__half2float(b) < __half2float(old)) *a = b; return old;
#endif
#endif
}
#ifndef IS_ROCM
template<> __device__
inline __nv_bfloat16 cuda_atomic_max_rmw(__nv_bfloat16* a, __nv_bfloat16 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto a_i = (unsigned short*)a;
    unsigned short old = __bfloat16_as_ushort(*a);
    while (1) {
        __nv_bfloat16 old_f = __ushort_as_bfloat16(old);
        if (!(__bfloat162float(b) > __bfloat162float(old_f))) break;
        auto assume = old;
        old = atomicCAS(a_i, assume, __bfloat16_as_ushort(b));
        if (assume==old) break;
    }
    return __ushort_as_bfloat16(old);
#else
    __nv_bfloat16 old = *a; if (__bfloat162float(b) > __bfloat162float(old)) *a = b; return old;
#endif
}
template<> __device__
inline __nv_bfloat16 cuda_atomic_min_rmw(__nv_bfloat16* a, __nv_bfloat16 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto a_i = (unsigned short*)a;
    unsigned short old = __bfloat16_as_ushort(*a);
    while (1) {
        __nv_bfloat16 old_f = __ushort_as_bfloat16(old);
        if (!(__bfloat162float(b) < __bfloat162float(old_f))) break;
        auto assume = old;
        old = atomicCAS(a_i, assume, __bfloat16_as_ushort(b));
        if (assume==old) break;
    }
    return __ushort_as_bfloat16(old);
#else
    __nv_bfloat16 old = *a; if (__bfloat162float(b) < __bfloat162float(old)) *a = b; return old;
#endif
}
#endif

template<typename T>
__device__ inline T shared_reduce_add(T a, T b) {
    return a + b;
}

template<typename T>
__device__ inline T shared_reduce_mul(T a, T b) {
    return a * b;
}

// SharedReducePass replaces the per-thread atomic with a block-wide fold
// through these and one atomic from thread 0, so they are the same reduction
// as cuda_atomic_max/min above and have to answer NaN the same way. Written
// out rather than calling jittor::_max: this header is also compiled where
// JIT_cuda is not defined, and type/minmax_compute.h is __host__ __device__
// only under that macro.
template<typename T>
__device__ inline T shared_reduce_max(T a, T b) {
    if (a != a) return a;
    if (b != b) return b;
    return a > b ? a : b;
}

template<typename T>
__device__ inline T shared_reduce_min(T a, T b) {
    if (a != a) return a;
    if (b != b) return b;
    return a < b ? a : b;
}

template<typename T>
__device__ inline T shared_reduce_and(T a, T b) {
    return a & b;
}

template<typename T>
__device__ inline T shared_reduce_or(T a, T b) {
    return a | b;
}

template<typename T>
__device__ inline T shared_reduce_xor(T a, T b) {
    return a ^ b;
}


#ifndef IS_ROCM
template<typename T, T(*op)(T, T)>
__device__ inline void warpReduce(volatile T* sdata, int tid) {
    if (blockDim.x >= 64)
        sdata[tid] = op(sdata[tid], sdata[tid + 32]);
    sdata[tid] = op(sdata[tid], sdata[tid + 16]);
    sdata[tid] = op(sdata[tid], sdata[tid + 8]);
    sdata[tid] = op(sdata[tid], sdata[tid + 4]);
    sdata[tid] = op(sdata[tid], sdata[tid + 2]);
    sdata[tid] = op(sdata[tid], sdata[tid + 1]);
}
#endif

template<typename T, T(*op)(T, T)>
__device__ inline static T shared_reduce(T u) {
#ifdef IS_ROCM
    __shared__ T sdata[1024];

    int tid = threadIdx.x;
    int n = blockDim.x;

    sdata[tid] = u;
    __syncthreads();

    #pragma unroll
    for (int stride = 512; stride > 0; stride >>= 1) {
        if (n > stride && tid < stride && tid + stride < n) {
            sdata[tid] = u = op(u, sdata[tid + stride]);
        }
        __syncthreads();
    }

    T out = sdata[0];
    __syncthreads();
    return out;
#else
    // Fold in registers within each warp, exchange one value per warp through
    // shared memory, then let the first warp finish the block. SharedReducePass
    // launches a power-of-two block of 32..1024 threads for this helper.
    __shared__ T warp_values[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    unsigned mask = __activemask();

    for (int offset = 16; offset > 0; offset >>= 1) {
        T other = __shfl_down_sync(mask, u, offset);
        int source_lane = lane + offset;
        if (source_lane < 32 && (mask & (1u << source_lane)))
            u = op(u, other);
    }
    if (lane == 0)
        warp_values[warp] = u;
    __syncthreads();

    int warp_count = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        bool valid = lane < warp_count;
        unsigned warp_mask = __ballot_sync(__activemask(), valid);
        T block_value = valid ? warp_values[lane] : u;
        if (valid) {
            for (int offset = 16; offset > 0; offset >>= 1) {
                T other = __shfl_down_sync(warp_mask, block_value, offset);
                if (lane + offset < warp_count)
                    block_value = op(block_value, other);
            }
            if (lane == 0)
                warp_values[0] = block_value;
        }
    }
    __syncthreads();
    return warp_values[0];
#endif
}

} // jittor
