#include "random.h"
#include <hiprand/hiprand_kernel.h>

namespace jittor {
namespace {
__device__ __forceinline__ uint64_t mul64_hi(uint64_t a, uint64_t b) {
    return uint64_t((__uint128_t(a) * b) >> 64);
}

// Construct exact 53-bit IEEE-754 binary64 in [0.0, 1.0) using pure 64-bit
// integer ops so targets with hasDoubles == 0 (gfx928) never lower double to FP32.
__device__ __forceinline__ uint64_t uniform_f64_bits(uint32_t lo, uint32_t hi) {
    const uint64_t u = ((uint64_t(hi) << 32) | uint64_t(lo)) >> 11;
    if (!u) return 0ULL;
    const int lz = __clzll(static_cast<long long>(u)) - 11;
    const uint64_t mantissa = (u << lz) & 0x000fffffffffffffULL;
    return (uint64_t(1022 - lz) << 52) | mantissa;
}

__device__ __forceinline__ uint64_t recip_q63(uint64_t d) {
    const uint64_t d_hi = (d >> 32) + 1;
    uint64_t r = (d_hi >= (1ULL << 32)) ? (1ULL << 63) : (((1ULL << 63) / d_hi) << 32);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const uint64_t dr_q62 = uint64_t((__uint128_t(d) * r) >> 65);
        const uint64_t two_minus_q62 = (2ULL << 62) - dr_q62;
        r = uint64_t((__uint128_t(r) * two_minus_q62) >> 62);
    }
    return r;
}

__device__ __forceinline__ uint64_t isqrt_norm_q62(uint64_t sn) {
    const uint32_t top = uint32_t(sn >> 48);
    uint32_t rt = 256;
    rt = (rt + top / rt) >> 1;
    rt = (rt + top / rt) >> 1;
    rt = (rt + top / rt) >> 1;
    rt = (rt + top / rt) >> 1;
    uint64_t g = (uint64_t((1u << 30) / rt)) << 40;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint64_t g2_q60 = uint64_t((__uint128_t(g) * g) >> 64);
        const uint64_t sg2_q60 = mul64_hi(sn, g2_q60);
        const uint64_t three_minus_q60 = (3ULL << 60) - sg2_q60;
        g = uint64_t((__uint128_t(g) * three_minus_q60) >> 61);
    }
    return g;
}

__device__ __forceinline__ uint64_t pack_fixed_to_f64(bool neg, __uint128_t mag, int frac_bits) {
    if (mag == 0) return neg ? (1ULL << 63) : 0ULL;
    const uint64_t hi = uint64_t(mag >> 64), lo = uint64_t(mag);
    const int msb = hi ? (127 - __clzll(static_cast<long long>(hi)))
                       : (63 - __clzll(static_cast<long long>(lo)));
    int biased_exp = msb - frac_bits + 1023;
    if (biased_exp <= 0) return 0ULL;
    if (biased_exp >= 0x7ff) return (uint64_t(neg) << 63) | (0x7ffULL << 52);
    uint64_t sig;
    if (msb >= 55) {
        const int rshift = msb - 55;
        uint64_t sticky;
        if (rshift >= 64) {
            const uint64_t hi_mask = (rshift == 64) ? 0ULL : ((1ULL << (rshift - 64)) - 1);
            sticky = (lo != 0 || (hi & hi_mask) != 0) ? 1ULL : 0ULL;
            sig = (hi >> (rshift - 64)) | sticky;
        } else if (rshift > 0) {
            sticky = (lo & ((1ULL << rshift) - 1)) != 0 ? 1ULL : 0ULL;
            sig = uint64_t(mag >> rshift) | sticky;
        } else {
            sig = lo;
        }
    } else {
        sig = lo << (55 - msb);
    }
    const uint64_t rem = sig & 7ULL;
    sig >>= 3;
    if (rem > 4 || (rem == 4 && (sig & 1ULL))) {
        ++sig;
        if (sig >= (1ULL << 53)) { sig >>= 1; ++biased_exp; }
    }
    if (biased_exp >= 0x7ff) return (uint64_t(neg) << 63) | (0x7ffULL << 52);
    return (uint64_t(neg) << 63) | (uint64_t(biased_exp) << 52) | (sig & ((1ULL << 52) - 1));
}

// Pure 64-bit fixed-point Box-Muller generating a pair of full-53-bit IEEE-754
// binary64 standard normal variates from four 32-bit Philox words.
__device__ inline void normal_f64_pair_bits(uint32_t rx, uint32_t ry, uint32_t rz, uint32_t rw,
                                            uint64_t& out0, uint64_t& out1) {
    static constexpr uint64_t C_Q62[16] = {
        0x7c1f07c1f07c1f08ULL, 0x7507507507507507ULL, 0x6eb3e45306eb3e45ULL, 0x6906906906906907ULL,
        0x63e7063e7063e706ULL, 0x5f417d05f417d05fULL, 0x5b05b05b05b05b06ULL, 0x572620ae4c415c99ULL,
        0x5397829cbc14e5e1ULL, 0x5050505050505050ULL, 0x4d4873ecade304d5ULL, 0x4a7904a7904a7905ULL,
        0x47dc11f7047dc11fULL, 0x456c797dd49c3411ULL, 0x4325c53ef368eb04ULL, 0x4104104104104104ULL
    };
    static constexpr uint64_t LNC_Q62[16] = {
        0x2a645c4d0cf0ae66ULL, 0x26a0515b3b190b84ULL, 0x2311dc81e4794cc5ULL, 0x1fb358af7a488430ULL,
        0x1c7ff9c74554c924ULL, 0x1973a3431356adcfULL, 0x168ac83e9c6a141aULL, 0x13c25277333183b5ULL,
        0x11178e8227e47bdeULL, 0x0e881bf932af3dacULL, 0x0c11e0b2a8d1e0deULL, 0x09b2fe580ac80b18ULL,
        0x0769c9d8e111a894ULL, 0x0534c457481fab17ULL, 0x0312954293f66867ULL, 0x0102056589358475ULL
    };
    const uint64_t m1 = (uint64_t(ry) << 32) | uint64_t(rx);
    int lz;
    uint64_t f_q63;
    if (m1 == 0) {
        lz = 64;
        f_q63 = 1ULL << 62;
    } else {
        lz = __clzll(static_cast<long long>(m1));
        if (lz == 0) {
            f_q63 = (m1 >> 1) + (m1 & 1ULL);
            if (f_q63 == (1ULL << 63)) f_q63 = (1ULL << 63) - 1;
        } else {
            f_q63 = ((m1 << lz) >> 1) | (1ULL << (lz - 1));
        }
    }
    const int k = int((f_q63 >> 58) & 15);
    const uint64_t xp_q62 = uint64_t((__uint128_t(f_q63) * C_Q62[k]) >> 63);
    const int64_t num_q62 = int64_t(1ULL << 62) - int64_t(xp_q62);
    const uint64_t den_q62 = (1ULL << 62) + xp_q62;
    const bool y_neg = num_q62 < 0;
    const uint64_t abs_num = uint64_t(y_neg ? -num_q62 : num_q62);
    const bool den_lt = den_q62 < (1ULL << 63);
    const uint64_t den_norm = den_lt ? (den_q62 << 1) : den_q62;
    const uint64_t inv_den = recip_q63(den_norm);
    const uint64_t y_q62 = uint64_t((__uint128_t(abs_num) * inv_den) >> (den_lt ? 64 : 65));
    const uint64_t y2_q62 = uint64_t((__uint128_t(y_q62) * y_q62) >> 62);
    uint64_t p_q62 = 0x05d1745d1745d174ULL;
    p_q62 = 0x071c71c71c71c71cULL + uint64_t((__uint128_t(p_q62) * y2_q62) >> 62);
    p_q62 = 0x0924924924924925ULL + uint64_t((__uint128_t(p_q62) * y2_q62) >> 62);
    p_q62 = 0x0ccccccccccccccdULL + uint64_t((__uint128_t(p_q62) * y2_q62) >> 62);
    p_q62 = 0x1555555555555555ULL + uint64_t((__uint128_t(p_q62) * y2_q62) >> 62);
    p_q62 = (1ULL << 62) + uint64_t((__uint128_t(p_q62) * y2_q62) >> 62);
    const uint64_t two_yp_q62 = uint64_t((__uint128_t(y_q62) * p_q62) >> 61);
    const int64_t neg_ln_xp_q62 = y_neg ? -int64_t(two_yp_q62) : int64_t(two_yp_q62);
    const int64_t neg_ln_x_q62 = int64_t(LNC_Q62[k]) + neg_ln_xp_q62;
    const __uint128_t neg_ln_u1_q62 = __uint128_t(uint64_t(lz)) * 0x2c5c85fdf473de6bULL
                                    + __uint128_t(uint64_t(neg_ln_x_q62 > 0 ? neg_ln_x_q62 : 0));
    const uint64_t s_q56 = uint64_t(neg_ln_u1_q62 >> 5);

    uint64_t r_q56 = 0;
    if (s_q56 > 0) {
        const int slz = __clzll(static_cast<long long>(s_q56));
        int shift = slz;
        if ((56 + shift) & 1) --shift;
        const uint64_t sn = s_q56 << shift;
        const uint64_t isq_q62 = isqrt_norm_q62(sn);
        const uint64_t root_q63 = uint64_t((__uint128_t(sn) * isq_q62) >> 63);
        const int rs = 3 + (shift >> 1);
        r_q56 = (rs >= 0) ? (root_q63 >> rs) : (root_q63 << (-rs));
    }

    const uint64_t m2 = (uint64_t(rw) << 32) | uint64_t(rz);
    const int octant = int(m2 >> 61);
    uint64_t frac = m2 << 3;
    if (octant & 1) frac = ~frac;
    const uint64_t theta_q64 = mul64_hi(frac, 0xc90fdaa22168c235ULL);
    const uint64_t t2_q64 = mul64_hi(theta_q64, theta_q64);

    static constexpr int64_t SIN_COEFF_Q62[9] = {
         int64_t(1ULL << 62),
        -int64_t(0x2aaaaaaaaaaaaaabULL >> 2),
         int64_t(0x0222222222222222ULL >> 2),
        -int64_t(0x000d00d00d00d00dULL >> 2),
         int64_t(0x00002e3bc74aad8eULL >> 2),
        -int64_t(0x0000006b99159fd5ULL >> 2),
         int64_t(0x00000000b092309dULL >> 2),
        -int64_t(0x0000000000d73f9fULL >> 2),
         int64_t(0x000000000000ca96ULL >> 2),
    };
    static constexpr int64_t COS_COEFF_Q62[9] = {
         int64_t(1ULL << 62),
        -int64_t(0x8000000000000000ULL >> 2),
         int64_t(0x0aaaaaaaaaaaaaabULL >> 2),
        -int64_t(0x005b05b05b05b05bULL >> 2),
         int64_t(0x0001a01a01a01a02ULL >> 2),
        -int64_t(0x0000049f93edde28ULL >> 2),
         int64_t(0x00000008f76c77fcULL >> 2),
        -int64_t(0x000000000c9cba54ULL >> 2),
         int64_t(0x00000000000d73faULL >> 2),
    };
    int64_t sin_acc = SIN_COEFF_Q62[8];
    int64_t cos_acc = COS_COEFF_Q62[8];
    #pragma unroll
    for (int i = 7; i >= 0; --i) {
        sin_acc = SIN_COEFF_Q62[i] + int64_t((__int128(sin_acc) * __int128(__uint128_t(t2_q64))) >> 64);
        cos_acc = COS_COEFF_Q62[i] + int64_t((__int128(cos_acc) * __int128(__uint128_t(t2_q64))) >> 64);
    }
    const uint64_t s_val_q62 = mul64_hi(uint64_t(sin_acc), theta_q64);
    const uint64_t c_val_q62 = uint64_t(cos_acc);

    const bool swap_cs = ((octant + 1) & 2) != 0;
    const uint64_t cos_mag_q62 = swap_cs ? s_val_q62 : c_val_q62;
    const uint64_t sin_mag_q62 = swap_cs ? c_val_q62 : s_val_q62;
    const bool cos_neg = (octant >= 2 && octant <= 5);
    const bool sin_neg = (octant >= 4);

    out0 = pack_fixed_to_f64(cos_neg, __uint128_t(r_q56) * cos_mag_q62, 56 + 62);
    out1 = pack_fixed_to_f64(sin_neg, __uint128_t(r_q56) * sin_mag_q62, 56 + 62);
}

template<bool NORMAL>
__global__ __launch_bounds__(256) void generate_f32(float* output, int64_t count,
                                                    uint64_t seed, uint64_t offset) {
    constexpr int RAW = NORMAL ? 2 : 1;
    const int64_t units = NORMAL ? (count + 1) / 2 : count;
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (first < units) {
        hiprandStatePhilox4_32_10_t state;
        hiprand_init(seed, 0, offset + first * RAW, &state);
        if constexpr (NORMAL) {
            const float2 value = hiprand_normal2(&state);
            output[2 * first] = value.x;
            if (2 * first + 1 < count) output[2 * first + 1] = value.y;
        } else {
            output[first] = static_cast<float>(hiprand(&state) >> 8) * 0x1.0p-24f;
        }
    }
    return;
}

template<bool NORMAL>
__global__ __launch_bounds__(256) void generate_f64(uint64_t* output, int64_t count,
                                                    uint64_t seed, uint64_t offset) {
    const int64_t units = (count + 1) / 2;
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (first < units) {
        hiprandStatePhilox4_32_10_t state;
        hiprand_init(seed, 0, offset + first * 4, &state);
        const uint4 raw = hiprand4(&state);
        uint64_t b0, b1;
        if constexpr (NORMAL) {
            normal_f64_pair_bits(raw.x, raw.y, raw.z, raw.w, b0, b1);
        } else {
            b0 = uniform_f64_bits(raw.x, raw.y);
            b1 = uniform_f64_bits(raw.z, raw.w);
        }
        output[2 * first] = b0;
        if (2 * first + 1 < count) output[2 * first + 1] = b1;
    }
    return;
}
} // namespace

hipError_t hiprand_generate(void* output, int64_t count, bool use_double, bool normal,
                           uint64_t seed, uint64_t offset, hipStream_t stream) {
    if (!count) return hipSuccess;
    const int64_t units = (normal || use_double) ? (count + 1) / 2 : count;
    const unsigned blocks = unsigned((units + 255) / 256);
    if (use_double) {
        auto* out64 = static_cast<uint64_t*>(output);
        if (normal) generate_f64<true><<<blocks, 256, 0, stream>>>(out64, count, seed, offset);
        else generate_f64<false><<<blocks, 256, 0, stream>>>(out64, count, seed, offset);
    } else {
        auto* out32 = static_cast<float*>(output);
        if (normal) generate_f32<true><<<blocks, 256, 0, stream>>>(out32, count, seed, offset);
        else generate_f32<false><<<blocks, 256, 0, stream>>>(out32, count, seed, offset);
    }
    return hipGetLastError();
}
} // namespace jittor
