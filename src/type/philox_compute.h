// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// Maintainers: Jittor core maintainers.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <cmath>
#include <cstdint>

// Stateless counter-based Philox4x32-10 PRNG (Salmon et al., SC 2011) shared
// across CPU JIT, CUDA/HIP JIT, and CPU/CUDA Tier-0 execution.
//
// Zero host-only headers (<random>, etc.) so the exact same implementation
// compiles identically under g++, clang++, nvcc, and hipcc.

namespace jittor {

#if defined(__CUDACC__) || (defined(JIT_cuda) && !defined(IS_ACL))
#define JT_PHILOX_HD __host__ __device__
#else
#define JT_PHILOX_HD
#endif

JT_PHILOX_HD inline void philox4x32_10(
    uint64_t seed, uint64_t offset, uint64_t linear_idx,
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    uint32_t c0 = static_cast<uint32_t>(linear_idx);
    uint32_t c1 = static_cast<uint32_t>(linear_idx >> 32);
    uint32_t c2 = static_cast<uint32_t>(offset);
    uint32_t c3 = static_cast<uint32_t>(offset >> 32);
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    for (int round = 0; round < 10; ++round) {
        uint64_t p0 = 0xD2511F53ull * static_cast<uint64_t>(c0);
        uint64_t p1 = 0xCD9E8D57ull * static_cast<uint64_t>(c2);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    r0 = c0;
    r1 = c1;
    r2 = c2;
    r3 = c3;
}

// Canonical uniform float32 strictly in [0, 1).
JT_PHILOX_HD inline float philox_uniform_f32(
    uint64_t seed, uint64_t offset, uint64_t linear_idx) {
    uint32_t r0, r1, r2, r3;
    philox4x32_10(seed, offset, linear_idx, r0, r1, r2, r3);
    return static_cast<float>(r0 >> 8) * (1.0f / 16777216.0f);
}

// Uniform float32 clamped to the largest float16 value strictly < 1.0 (2047/2048)
// so round-to-nearest-even to float16 never rounds up to 1.0.
JT_PHILOX_HD inline float philox_uniform_f16_f32(
    uint64_t seed, uint64_t offset, uint64_t linear_idx) {
    float u = philox_uniform_f32(seed, offset, linear_idx);
    return u >= 0.99951171875f ? 0.99951171875f : u;
}

// Uniform float32 clamped to the largest bfloat16 value strictly < 1.0 (255/256)
// so round-to-nearest-even to bfloat16 never rounds up to 1.0.
JT_PHILOX_HD inline float philox_uniform_bf16_f32(
    uint64_t seed, uint64_t offset, uint64_t linear_idx) {
    float u = philox_uniform_f32(seed, offset, linear_idx);
    return u >= 0.99609375f ? 0.99609375f : u;
}

// Canonical 53-bit uniform float64 strictly in [0, 1).
JT_PHILOX_HD inline double philox_uniform_f64(
    uint64_t seed, uint64_t offset, uint64_t linear_idx) {
    uint32_t r0, r1, r2, r3;
    philox4x32_10(seed, offset, linear_idx, r0, r1, r2, r3);
    uint64_t bits53 = ((static_cast<uint64_t>(r0) << 32) | static_cast<uint64_t>(r1)) >> 11;
    return static_cast<double>(bits53) * (1.0 / 9007199254740992.0);
}

// Standard normal N(0, 1) float32 via Box-Muller with u1 in [2^-24, 1.0].
JT_PHILOX_HD inline float philox_normal_f32(
    uint64_t seed, uint64_t offset, uint64_t linear_idx) {
    uint32_t r0, r1, r2, r3;
    philox4x32_10(seed, offset, linear_idx, r0, r1, r2, r3);
    float u1 = (static_cast<float>(r0 >> 8) + 1.0f) * (1.0f / 16777216.0f);
    float u2 = static_cast<float>(r1 >> 8) * (1.0f / 16777216.0f);
    constexpr float kTwoPiF = 6.283185307179586476925286766559f;
#ifdef __CUDA_ARCH__
    return ::sqrtf(-2.0f * ::logf(u1)) * ::cosf(kTwoPiF * u2);
#else
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(kTwoPiF * u2);
#endif
}

// Standard normal N(0, 1) float64 via Box-Muller with u1 in [2^-53, 1.0].
JT_PHILOX_HD inline double philox_normal_f64(
    uint64_t seed, uint64_t offset, uint64_t linear_idx) {
    uint32_t r0, r1, r2, r3;
    philox4x32_10(seed, offset, linear_idx, r0, r1, r2, r3);
    uint64_t b1 = ((static_cast<uint64_t>(r0) << 32) | static_cast<uint64_t>(r1)) >> 11;
    uint64_t b2 = ((static_cast<uint64_t>(r2) << 32) | static_cast<uint64_t>(r3)) >> 11;
    double u1 = (static_cast<double>(b1) + 1.0) * (1.0 / 9007199254740992.0);
    double u2 = static_cast<double>(b2) * (1.0 / 9007199254740992.0);
    constexpr double kTwoPi = 6.283185307179586476925286766559;
#ifdef __CUDA_ARCH__
    return ::sqrt(-2.0 * ::log(u1)) * ::cos(kTwoPi * u2);
#else
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
#endif
}

// Bernoulli draw returning 1 iff uniform_f64 < p (clamped at p <= 0 -> 0, p >= 1 -> 1).
JT_PHILOX_HD inline int philox_bernoulli_i32(
    uint64_t seed, uint64_t offset, uint64_t linear_idx, double p) {
    if (p <= 0.0) return 0;
    if (p >= 1.0) return 1;
    return philox_uniform_f64(seed, offset, linear_idx) < p ? 1 : 0;
}

JT_PHILOX_HD inline float philox_bernoulli_f32(
    uint64_t seed, uint64_t offset, uint64_t linear_idx, double p) {
    return philox_bernoulli_i32(seed, offset, linear_idx, p) ? 1.0f : 0.0f;
}

#undef JT_PHILOX_HD

} // namespace jittor
