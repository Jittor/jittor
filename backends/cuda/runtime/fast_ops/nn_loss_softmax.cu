// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled CUDA softmax (forward + backward) and multi-dtype loss kernels
// (smooth_l1, huber, bce, mse, l1, kl_div, bce_with_logits, cross_entropy, nll).
#include <type_traits>
#include "common.cuh"
#include "ops/composite/index_bounds.h"

namespace jittor {
using namespace fast_ops_detail;
namespace {

// ---- Vectorized 128-bit single-read warp softmax forward (width <= 1024) ----
template <int IS_LOG, int PER4>
__global__ __launch_bounds__(256) void k_softmax_warp_f32_vec4(
    const float* __restrict__ xp, float* __restrict__ yp, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const int w4 = static_cast<int>(width >> 2);
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const float4* xrow = reinterpret_cast<const float4*>(xp + row * width);
        float4* yrow = reinterpret_cast<float4*>(yp + row * width);
        float4 cache[PER4];
        float max_v = -CUDART_INF_F;
        auto upd = [&](float a) {
            max_v = (isnan(a) || isnan(max_v)) ? CUDART_NAN_F : (a > max_v ? a : max_v);
        };
        #pragma unroll
        for (int i = 0; i < PER4; ++i) {
            int j = lane + (i << 5);
            if (j < w4) {
                float4 v = xrow[j];
                cache[i] = v;
                upd(v.x); upd(v.y); upd(v.z); upd(v.w);
            }
        }
        max_v = warp_allmax_nan_f32(max_v);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < PER4; ++i) {
            int j = lane + (i << 5);
            if (j < w4) {
                float4 v = cache[i];
                if constexpr (IS_LOG) {
                    v.x -= max_v; v.y -= max_v; v.z -= max_v; v.w -= max_v;
                    cache[i] = v;
                    sum += ::expf(v.x) + ::expf(v.y) + ::expf(v.z) + ::expf(v.w);
                } else {
                    v.x = ::expf(v.x - max_v);
                    v.y = ::expf(v.y - max_v);
                    v.z = ::expf(v.z - max_v);
                    v.w = ::expf(v.w - max_v);
                    cache[i] = v;
                    sum += v.x + v.y + v.z + v.w;
                }
            }
        }
        sum = warp_allsum_f32(sum);
        if constexpr (IS_LOG) {
            float lse = ::logf(sum);
            #pragma unroll
            for (int i = 0; i < PER4; ++i) {
                int j = lane + (i << 5);
                if (j < w4) {
                    float4 v = cache[i];
                    yrow[j] = make_float4(v.x - lse, v.y - lse, v.z - lse, v.w - lse);
                }
            }
        } else {
            float inv = 1.0f / sum;
            #pragma unroll
            for (int i = 0; i < PER4; ++i) {
                int j = lane + (i << 5);
                if (j < w4) {
                    float4 v = cache[i];
                    yrow[j] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                }
            }
        }
    }
}

template <bool IS_BF16, int IS_LOG, int PER8>
__global__ __launch_bounds__(256) void k_softmax_warp_16f_vec8(
    const uint16_t* __restrict__ xp, uint16_t* __restrict__ yp, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const int w8 = static_cast<int>(width >> 3);
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const uint4* xrow = reinterpret_cast<const uint4*>(xp + row * width);
        uint4* yrow = reinterpret_cast<uint4*>(yp + row * width);
        float c0[PER8], c1[PER8], c2[PER8], c3[PER8], c4[PER8], c5[PER8], c6[PER8], c7[PER8];
        float max_v = -CUDART_INF_F;
        bool has_nan = false;
        #pragma unroll
        for (int i = 0; i < PER8; ++i) {
            int j = lane + (i << 5);
            if (j < w8) {
                uint4 v = xrow[j];
                unpack_pair_16f<IS_BF16>(v.x, c0[i], c1[i]);
                unpack_pair_16f<IS_BF16>(v.y, c2[i], c3[i]);
                unpack_pair_16f<IS_BF16>(v.z, c4[i], c5[i]);
                unpack_pair_16f<IS_BF16>(v.w, c6[i], c7[i]);
                has_nan |= isnan(c0[i]) | isnan(c1[i]) | isnan(c2[i]) | isnan(c3[i])
                         | isnan(c4[i]) | isnan(c5[i]) | isnan(c6[i]) | isnan(c7[i]);
                float m0 = fmaxf(fmaxf(c0[i], c1[i]), fmaxf(c2[i], c3[i]));
                float m1 = fmaxf(fmaxf(c4[i], c5[i]), fmaxf(c6[i], c7[i]));
                max_v = fmaxf(max_v, fmaxf(m0, m1));
            }
        }
        if (has_nan) max_v = CUDART_NAN_F;
        max_v = warp_allmax_nan_f32(max_v);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < PER8; ++i) {
            int j = lane + (i << 5);
            if (j < w8) {
                if constexpr (IS_LOG) {
                    c0[i] -= max_v; c1[i] -= max_v; c2[i] -= max_v; c3[i] -= max_v;
                    c4[i] -= max_v; c5[i] -= max_v; c6[i] -= max_v; c7[i] -= max_v;
                    sum += ::expf(c0[i]) + ::expf(c1[i]) + ::expf(c2[i]) + ::expf(c3[i])
                         + ::expf(c4[i]) + ::expf(c5[i]) + ::expf(c6[i]) + ::expf(c7[i]);
                } else {
                    c0[i] = ::expf(c0[i] - max_v); c1[i] = ::expf(c1[i] - max_v);
                    c2[i] = ::expf(c2[i] - max_v); c3[i] = ::expf(c3[i] - max_v);
                    c4[i] = ::expf(c4[i] - max_v); c5[i] = ::expf(c5[i] - max_v);
                    c6[i] = ::expf(c6[i] - max_v); c7[i] = ::expf(c7[i] - max_v);
                    sum += c0[i] + c1[i] + c2[i] + c3[i] + c4[i] + c5[i] + c6[i] + c7[i];
                }
            }
        }
        sum = warp_allsum_f32(sum);
        if constexpr (IS_LOG) {
            float lse = ::logf(sum);
            #pragma unroll
            for (int i = 0; i < PER8; ++i) {
                int j = lane + (i << 5);
                if (j < w8) {
                    yrow[j] = make_uint4(
                        pack_pair_16f<IS_BF16>(c0[i] - lse, c1[i] - lse),
                        pack_pair_16f<IS_BF16>(c2[i] - lse, c3[i] - lse),
                        pack_pair_16f<IS_BF16>(c4[i] - lse, c5[i] - lse),
                        pack_pair_16f<IS_BF16>(c6[i] - lse, c7[i] - lse));
                }
            }
        } else {
            float inv = 1.0f / sum;
            #pragma unroll
            for (int i = 0; i < PER8; ++i) {
                int j = lane + (i << 5);
                if (j < w8) {
                    yrow[j] = make_uint4(
                        pack_pair_16f<IS_BF16>(c0[i] * inv, c1[i] * inv),
                        pack_pair_16f<IS_BF16>(c2[i] * inv, c3[i] * inv),
                        pack_pair_16f<IS_BF16>(c4[i] * inv, c5[i] * inv),
                        pack_pair_16f<IS_BF16>(c6[i] * inv, c7[i] * inv));
                }
            }
        }
    }
}

template <int DTYPE, int IS_LOG>
__global__ __launch_bounds__(256) void k_softmax_warp(
    const void* __restrict__ xp, void* __restrict__ yp, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const int per = static_cast<int>((width + 31) >> 5);
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t base = row * width;
        float cache[16];
        float max_v = -CUDART_INF_F;
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            if (j < width) {
                float v = load_elem_f32<DTYPE>(xp, base + j);
                cache[i] = v;
                max_v = (isnan(v) || isnan(max_v)) ? CUDART_NAN_F : (v > max_v ? v : max_v);
            }
        }
        max_v = warp_allmax_nan_f32(max_v);
        float sum = 0.0f;
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            if (j < width) {
                float d = cache[i] - max_v;
                if constexpr (IS_LOG) {
                    cache[i] = d;
                    sum += ::expf(d);
                } else {
                    float e = ::expf(d);
                    cache[i] = e;
                    sum += e;
                }
            }
        }
        sum = warp_allsum_f32(sum);
        if constexpr (IS_LOG) {
            float lse = ::logf(sum);
            for (int i = 0; i < per; ++i) {
                int j = lane + (i << 5);
                if (j < width) store_elem_f32<DTYPE>(yp, base + j, cache[i] - lse);
            }
        } else {
            float inv = 1.0f / sum;
            for (int i = 0; i < per; ++i) {
                int j = lane + (i << 5);
                if (j < width) store_elem_f32<DTYPE>(yp, base + j, cache[i] * inv);
            }
        }
    }
}

__device__ __forceinline__ void ce_online_add1(float& m, float& s, float v) {
    if (isnan(v) || isnan(m) || v == CUDART_INF_F) {
        m = CUDART_NAN_F;
        s = CUDART_NAN_F;
        return;
    }
    if (v == -CUDART_INF_F) return;
    if (s == 0.0f) {
        m = v;
        s = 1.0f;
    } else if (v > m) {
        s = __fadd_rn(__fmul_rn(s, ::expf(__fsub_rn(m, v))), 1.0f);
        m = v;
    } else {
        s = __fadd_rn(s, ::expf(__fsub_rn(v, m)));
    }
}

__device__ __forceinline__ void ce_online_add4(float& m, float& s, float v0, float v1, float v2, float v3) {
    const bool any_nan = isnan(m) | isnan(v0) | isnan(v1) | isnan(v2) | isnan(v3);
    float lm = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    if (any_nan || lm == CUDART_INF_F) {
        m = CUDART_NAN_F;
        s = CUDART_NAN_F;
        return;
    }
    if (lm > -CUDART_INF_F) {
        if (lm > m) {
            s = (s == 0.0f) ? 0.0f : __fmul_rn(s, ::expf(__fsub_rn(m, lm)));
            m = lm;
        }
        float e01 = __fadd_rn(::expf(__fsub_rn(v0, m)), ::expf(__fsub_rn(v1, m)));
        float e23 = __fadd_rn(::expf(__fsub_rn(v2, m)), ::expf(__fsub_rn(v3, m)));
        s = __fadd_rn(s, __fadd_rn(e01, e23));
    }
}

__device__ __forceinline__ void ce_online_add8(
    float& m, float& s,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    const bool any_nan = isnan(m) | isnan(v0) | isnan(v1) | isnan(v2) | isnan(v3)
                       | isnan(v4) | isnan(v5) | isnan(v6) | isnan(v7);
    float lm0 = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    float lm1 = fmaxf(fmaxf(v4, v5), fmaxf(v6, v7));
    float lm = fmaxf(lm0, lm1);
    if (any_nan || lm == CUDART_INF_F) {
        m = CUDART_NAN_F;
        s = CUDART_NAN_F;
        return;
    }
    if (lm > -CUDART_INF_F) {
        if (lm > m) {
            s = (s == 0.0f) ? 0.0f : __fmul_rn(s, ::expf(__fsub_rn(m, lm)));
            m = lm;
        }
        float e01 = __fadd_rn(::expf(__fsub_rn(v0, m)), ::expf(__fsub_rn(v1, m)));
        float e23 = __fadd_rn(::expf(__fsub_rn(v2, m)), ::expf(__fsub_rn(v3, m)));
        float e45 = __fadd_rn(::expf(__fsub_rn(v4, m)), ::expf(__fsub_rn(v5, m)));
        float e67 = __fadd_rn(::expf(__fsub_rn(v6, m)), ::expf(__fsub_rn(v7, m)));
        s = __fadd_rn(s, __fadd_rn(__fadd_rn(e01, e23), __fadd_rn(e45, e67)));
    }
}

__device__ __forceinline__ void ce_online_merge(float& m, float& s, float om, float os) {
    if (isnan(m) || isnan(om)) {
        m = CUDART_NAN_F;
        s = CUDART_NAN_F;
        return;
    }
    if (os == 0.0f) return;
    if (s == 0.0f) {
        m = om;
        s = os;
        return;
    }
    if (m >= om) {
        s = __fadd_rn(s, __fmul_rn(os, ::expf(__fsub_rn(om, m))));
    } else {
        s = __fadd_rn(os, __fmul_rn(s, ::expf(__fsub_rn(m, om))));
        m = om;
    }
}

template <int DTYPE, int IS_LOG, int THREADS = 256>
__global__ __launch_bounds__(THREADS) void k_softmax_block(
    const void* __restrict__ xp, void* __restrict__ yp, int64_t rows, int64_t width
) {
    constexpr int NWARPS = THREADS >> 5;
    __shared__ float s_max_w[NWARPS];
    __shared__ float s_sum_w[NWARPS];
    __shared__ float s_max;
    __shared__ float s_scale;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * width;
        float m = -CUDART_INF_F;
        float s = 0.0f;
        if constexpr (DTYPE == 0) {
            const float* rx = static_cast<const float*>(xp) + base;
            if (is_aligned16(rx)) {
                int64_t c4 = width >> 2;
                const float4* rx4 = reinterpret_cast<const float4*>(rx);
                for (int64_t i = tid; i < c4; i += THREADS) {
                    float4 v = rx4[i];
                    ce_online_add4(m, s, v.x, v.y, v.z, v.w);
                }
                for (int64_t j = (c4 << 2) + tid; j < width; j += THREADS) {
                    ce_online_add1(m, s, rx[j]);
                }
            } else {
                for (int64_t j = tid; j < width; j += THREADS) ce_online_add1(m, s, rx[j]);
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint16_t* rx = static_cast<const uint16_t*>(xp) + base;
            if (is_aligned16(rx)) {
                int64_t c8 = width >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                for (int64_t i = tid; i < c8; i += THREADS) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                    unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                    unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                    unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                    ce_online_add8(m, s, f0, f1, f2, f3, f4, f5, f6, f7);
                }
                for (int64_t j = (c8 << 3) + tid; j < width; j += THREADS) {
                    ce_online_add1(m, s, load_elem_f32<DTYPE>(xp, base + j));
                }
            } else {
                for (int64_t j = tid; j < width; j += THREADS) {
                    ce_online_add1(m, s, load_elem_f32<DTYPE>(xp, base + j));
                }
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, m, d);
            float os = __shfl_down_sync(0xffffffffu, s, d);
            ce_online_merge(m, s, om, os);
        }
        if (lane == 0) {
            s_max_w[wid] = m;
            s_sum_w[wid] = s;
        }
        __syncthreads();
        if (wid == 0) {
            m = (lane < NWARPS) ? s_max_w[lane] : -CUDART_INF_F;
            s = (lane < NWARPS) ? s_sum_w[lane] : 0.0f;
            #pragma unroll
            for (int d = NWARPS >> 1; d > 0; d >>= 1) {
                float om = __shfl_down_sync(0xffffffffu, m, d);
                float os = __shfl_down_sync(0xffffffffu, s, d);
                ce_online_merge(m, s, om, os);
            }
            if (lane == 0) {
                if (s == 0.0f || isnan(m) || !isfinite(m)) {
                    s_max = CUDART_NAN_F;
                    s_scale = CUDART_NAN_F;
                } else {
                    s_max = m;
                    s_scale = IS_LOG ? ::logf(s) : (1.0f / s);
                }
            }
        }
        __syncthreads();
        const float row_max = s_max;
        const float scale = s_scale;
        if constexpr (DTYPE == 0) {
            const float* rx = static_cast<const float*>(xp) + base;
            float* ry = static_cast<float*>(yp) + base;
            if (is_aligned16(rx) && is_aligned16(ry)) {
                int64_t c4 = width >> 2;
                const float4* rx4 = reinterpret_cast<const float4*>(rx);
                float4* ry4 = reinterpret_cast<float4*>(ry);
                for (int64_t i = tid; i < c4; i += THREADS) {
                    float4 v = rx4[i];
                    if constexpr (IS_LOG) {
                        ry4[i] = make_float4(
                            (v.x - row_max) - scale, (v.y - row_max) - scale,
                            (v.z - row_max) - scale, (v.w - row_max) - scale);
                    } else {
                        ry4[i] = make_float4(
                            ::expf(v.x - row_max) * scale, ::expf(v.y - row_max) * scale,
                            ::expf(v.z - row_max) * scale, ::expf(v.w - row_max) * scale);
                    }
                }
                for (int64_t j = (c4 << 2) + tid; j < width; j += THREADS) {
                    float d = rx[j] - row_max;
                    ry[j] = IS_LOG ? (d - scale) : (::expf(d) * scale);
                }
            } else {
                for (int64_t j = tid; j < width; j += THREADS) {
                    float d = rx[j] - row_max;
                    ry[j] = IS_LOG ? (d - scale) : (::expf(d) * scale);
                }
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint16_t* rx = static_cast<const uint16_t*>(xp) + base;
            uint16_t* ry = static_cast<uint16_t*>(yp) + base;
            if (is_aligned16(rx) && is_aligned16(ry)) {
                int64_t c8 = width >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                uint4* ry8 = reinterpret_cast<uint4*>(ry);
                for (int64_t i = tid; i < c8; i += THREADS) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                    unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                    unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                    unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                    if constexpr (IS_LOG) {
                        ry8[i] = make_uint4(
                            pack_pair_16f<IS_BF16>((f0 - row_max) - scale, (f1 - row_max) - scale),
                            pack_pair_16f<IS_BF16>((f2 - row_max) - scale, (f3 - row_max) - scale),
                            pack_pair_16f<IS_BF16>((f4 - row_max) - scale, (f5 - row_max) - scale),
                            pack_pair_16f<IS_BF16>((f6 - row_max) - scale, (f7 - row_max) - scale));
                    } else {
                        ry8[i] = make_uint4(
                            pack_pair_16f<IS_BF16>(::expf(f0 - row_max) * scale, ::expf(f1 - row_max) * scale),
                            pack_pair_16f<IS_BF16>(::expf(f2 - row_max) * scale, ::expf(f3 - row_max) * scale),
                            pack_pair_16f<IS_BF16>(::expf(f4 - row_max) * scale, ::expf(f5 - row_max) * scale),
                            pack_pair_16f<IS_BF16>(::expf(f6 - row_max) * scale, ::expf(f7 - row_max) * scale));
                    }
                }
                for (int64_t j = (c8 << 3) + tid; j < width; j += THREADS) {
                    float d = load_elem_f32<DTYPE>(xp, base + j) - row_max;
                    float out_v = IS_LOG ? (d - scale) : (::expf(d) * scale);
                    store_elem_f32<DTYPE>(yp, base + j, out_v);
                }
            } else {
                for (int64_t j = tid; j < width; j += THREADS) {
                    float d = load_elem_f32<DTYPE>(xp, base + j) - row_max;
                    float out_v = IS_LOG ? (d - scale) : (::expf(d) * scale);
                    store_elem_f32<DTYPE>(yp, base + j, out_v);
                }
            }
        }
        __syncthreads();
    }
}

// A pack is always one aligned 128-bit transaction. Keep arithmetic in FP32.
template <int DTYPE>
struct SoftmaxPack {
    using Vec = typename std::conditional<DTYPE == 0, float4, uint4>::type;
    static constexpr int size = DTYPE == 0 ? 4 : 8;
    float v[size];

    __device__ __forceinline__ void load(const void* p, int64_t i) {
        Vec a = static_cast<const Vec*>(p)[i];
        if constexpr (DTYPE == 0) {
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        } else {
            unpack_pair_16f<DTYPE == 2>(a.x, v[0], v[1]);
            unpack_pair_16f<DTYPE == 2>(a.y, v[2], v[3]);
            unpack_pair_16f<DTYPE == 2>(a.z, v[4], v[5]);
            unpack_pair_16f<DTYPE == 2>(a.w, v[6], v[7]);
        }
    }

    __device__ __forceinline__ void store(void* p, int64_t i) const {
        if constexpr (DTYPE == 0) {
            static_cast<float4*>(p)[i] = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            static_cast<uint4*>(p)[i] = make_uint4(
                pack_pair_16f<DTYPE == 2>(v[0], v[1]), pack_pair_16f<DTYPE == 2>(v[2], v[3]),
                pack_pair_16f<DTYPE == 2>(v[4], v[5]), pack_pair_16f<DTYPE == 2>(v[6], v[7]));
        }
    }

    __device__ __forceinline__ float maximum(float m) const {
        // fmaxf can ignore NaN here: every element also goes into the sum,
        // where a single NaN poisons the entire row.
        #pragma unroll
        for (int k = 0; k < size; ++k) m = ::fmaxf(m, v[k]);
        return m;
    }

    template <bool LOG>
    __device__ __forceinline__ float shift(float m) {
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < size; ++k) {
            float d = __fsub_rn(v[k], m);
            float e = ::expf(d);
            s = __fadd_rn(s, e);
            v[k] = LOG ? d : e;
        }
        return s;
    }
};

// Each warp reads the same partials. Separate scratch for max and sum
// permits one barrier per reduction. The caller fences before row reuse.
template <bool MAX, int WARPS = 8>
__device__ __forceinline__ float softmax_reduce(float value, float* scratch) {
    int lane = threadIdx.x & 31;
    if constexpr (MAX) {
        #pragma unroll
        for (int i = 16; i; i >>= 1)
            value = ::fmaxf(value, __shfl_xor_sync(0xffffffffu, value, i));
    } else {
        value = warp_allsum_f32(value);
    }
    if (lane == 0) scratch[threadIdx.x >> 5] = value;
    __syncthreads();
    value = lane < WARPS ? scratch[lane] : (MAX ? -CUDART_INF_F : 0.f);
    #pragma unroll
    for (int i = WARPS / 2; i; i >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, value, i);
        value = MAX ? ::fmaxf(value, other) : value + other;
    }
    return __shfl_sync(0xffffffffu, value, 0);
}

// CACHE > 0 keeps a bounded row resident. CACHE == 0 streams longer
// rows and computes a local online normalizer per thread.
template <int DTYPE, bool IS_LOG, int CACHE, int THREADS = 256>
__global__ __launch_bounds__(THREADS) void k_softmax_vec(
    const void* __restrict__ x, void* __restrict__ y, int64_t rows, int64_t packs
) {
    using Pack = SoftmaxPack<DTYPE>;
    constexpr int WARPS = THREADS / 32;
    __shared__ float maxima[WARPS], sums[WARPS];
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * packs;
        Pack cache[CACHE > 0 ? CACHE : 1];
        float m = -CUDART_INF_F, sum = 0.f;
        if constexpr (CACHE > 0) {
            #pragma unroll
            for (int i = 0; i < CACHE; ++i) {
                int j = threadIdx.x + THREADS * i;
                if (j < packs) {
                    cache[i].load(x, base + j);
                    m = cache[i].maximum(m);
                }
            }
        } else {
            for (int64_t j = threadIdx.x; j < packs; j += THREADS) {
                Pack a;
                a.load(x, base + j);
                float next = a.maximum(m);
                // Leading all-masked packs contribute zero. Use a finite
                // shift there to avoid -inf - -inf while retaining NaNs.
                float shift = next == -CUDART_INF_F ? 0.f : next;
                sum = __fadd_rn(__fmul_rn(sum, ::expf(__fsub_rn(m, shift))),
                                a.template shift<false>(shift));
                m = next;
            }
        }
        float row_max = softmax_reduce<true, WARPS>(m, maxima);
        if constexpr (CACHE > 0) {
            #pragma unroll
            for (int i = 0; i < CACHE; ++i) {
                if (threadIdx.x + THREADS * i < packs)
                    sum = __fadd_rn(sum, cache[i].template shift<IS_LOG>(row_max));
            }
        } else {
            // An all -inf or +inf row intentionally yields NaN.
            sum = __fmul_rn(sum, ::expf(__fsub_rn(m, row_max)));
        }
        sum = softmax_reduce<false, WARPS>(sum, sums);
        float scale = IS_LOG ? ::logf(sum) : 1.f / sum;
        if constexpr (CACHE > 0) {
            #pragma unroll
            for (int i = 0; i < CACHE; ++i) {
                int j = threadIdx.x + THREADS * i;
                if (j < packs) {
                    #pragma unroll
                    for (int k = 0; k < Pack::size; ++k) {
                        float a = cache[i].v[k];
                        cache[i].v[k] = IS_LOG ? __fsub_rn(a, scale) : __fmul_rn(a, scale);
                    }
                    cache[i].store(y, base + j);
                }
            }
        } else {
            for (int64_t j = threadIdx.x; j < packs; j += THREADS) {
                Pack a;
                a.load(x, base + j);
                #pragma unroll
                for (int k = 0; k < Pack::size; ++k) {
                    float d = __fsub_rn(a.v[k], row_max);
                    a.v[k] = IS_LOG ? __fsub_rn(d, scale) : __fmul_rn(::expf(d), scale);
                }
                a.store(y, base + j);
            }
        }
        __syncthreads();
    }
}

template <int DTYPE, bool IS_LOG>
static void launch_softmax_vec(const void* x, void* y, int64_t rows, int64_t width) {
    int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
    int64_t packs = width / SoftmaxPack<DTYPE>::size;
    auto stream = fast_ops_stream();
    if (width > 4096)
        k_softmax_vec<DTYPE, IS_LOG, 0, 512><<<blocks, 512, 0, stream>>>(x, y, rows, packs);
    else if (packs <= 256)
        k_softmax_vec<DTYPE, IS_LOG, 1><<<blocks, 256, 0, stream>>>(x, y, rows, packs);
    else if (packs <= 512)
        k_softmax_vec<DTYPE, IS_LOG, 2><<<blocks, 256, 0, stream>>>(x, y, rows, packs);
    else if constexpr (DTYPE == 0)
        k_softmax_vec<DTYPE, IS_LOG, 4><<<blocks, 256, 0, stream>>>(x, y, rows, packs);
}

template <int DTYPE>
static void dispatch_softmax(const void* x, void* y, int64_t rows, int64_t width, int is_log) {
    if constexpr (DTYPE == 0) {
        if (width <= 1024 && (width & 3) == 0 && rows >= 8 && is_aligned16(x) && is_aligned16(y)) {
            int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
            const float* xf = static_cast<const float*>(x);
            float* yf = static_cast<float*>(y);
            int per4 = static_cast<int>(((width >> 2) + 31) >> 5);
            if (per4 <= 1) {
                if (is_log) k_softmax_warp_f32_vec4<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, rows, width);
                else        k_softmax_warp_f32_vec4<0, 1><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, rows, width);
            } else if (per4 == 2) {
                if (is_log) k_softmax_warp_f32_vec4<1, 2><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, rows, width);
                else        k_softmax_warp_f32_vec4<0, 2><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, rows, width);
            } else if (per4 <= 4) {
                if (is_log) k_softmax_warp_f32_vec4<1, 4><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, rows, width);
                else        k_softmax_warp_f32_vec4<0, 4><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, rows, width);
            } else {
                if (is_log) k_softmax_warp_f32_vec4<1, 8><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, rows, width);
                else        k_softmax_warp_f32_vec4<0, 8><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, rows, width);
            }
            return;
        }
    } else {
        constexpr bool IS_BF16 = (DTYPE == 2);
        if (width <= 1024 && (width & 7) == 0 && rows >= 8 && is_aligned16(x) && is_aligned16(y)) {
            int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
            const uint16_t* xh = static_cast<const uint16_t*>(x);
            uint16_t* yh = static_cast<uint16_t*>(y);
            int per8 = static_cast<int>(((width >> 3) + 31) >> 5);
            if (per8 <= 1) {
                if (is_log) k_softmax_warp_16f_vec8<IS_BF16, 1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, rows, width);
                else        k_softmax_warp_16f_vec8<IS_BF16, 0, 1><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, rows, width);
            } else if (per8 == 2) {
                if (is_log) k_softmax_warp_16f_vec8<IS_BF16, 1, 2><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, rows, width);
                else        k_softmax_warp_16f_vec8<IS_BF16, 0, 2><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, rows, width);
            } else {
                if (is_log) k_softmax_warp_16f_vec8<IS_BF16, 1, 4><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, rows, width);
                else        k_softmax_warp_16f_vec8<IS_BF16, 0, 4><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, rows, width);
            }
            return;
        }
    }
    if (width % SoftmaxPack<DTYPE>::size == 0 && is_aligned16(x) && is_aligned16(y)) {
        if (is_log) launch_softmax_vec<DTYPE, true>(x, y, rows, width);
        else        launch_softmax_vec<DTYPE, false>(x, y, rows, width);
        return;
    }
    if (width <= 512 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (is_log) k_softmax_warp<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, rows, width);
        else        k_softmax_warp<DTYPE, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, rows, width);
    } else if (width >= 4096) {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (is_log) k_softmax_block<DTYPE, 1, 512><<<blocks, 512, 0, fast_ops_stream()>>>(x, y, rows, width);
        else        k_softmax_block<DTYPE, 0, 512><<<blocks, 512, 0, fast_ops_stream()>>>(x, y, rows, width);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (is_log) k_softmax_block<DTYPE, 1, 256><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, rows, width);
        else        k_softmax_block<DTYPE, 0, 256><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, rows, width);
    }
}

// ---- Precompiled Softmax / LogSoftmax Backward (FP32/FP16/BF16) ----
template <int DTYPE, int IS_LOG>
__global__ __launch_bounds__(256) void k_softmax_bwd_warp(
    const void* __restrict__ yp, const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t base = row * width;
        float acc = 0.0f;
        if constexpr (DTYPE == 0) {
            if ((width & 3) == 0 && is_aligned16(yp) && is_aligned16(dyp)) {
                const float4* y4 = reinterpret_cast<const float4*>(static_cast<const float*>(yp) + base);
                const float4* dy4 = reinterpret_cast<const float4*>(static_cast<const float*>(dyp) + base);
                int64_t w4 = width >> 2;
                for (int64_t j = lane; j < w4; j += 32) {
                    float4 d = dy4[j];
                    if constexpr (IS_LOG) {
                        acc += (d.x + d.y) + (d.z + d.w);
                    } else {
                        float4 y = y4[j];
                        acc = ::fmaf(d.x, y.x, ::fmaf(d.y, y.y, ::fmaf(d.z, y.z, ::fmaf(d.w, y.w, acc))));
                    }
                }
            } else {
                const float* y = static_cast<const float*>(yp) + base;
                const float* dy = static_cast<const float*>(dyp) + base;
                for (int64_t j = lane; j < width; j += 32) {
                    acc = IS_LOG ? (acc + dy[j]) : ::fmaf(dy[j], y[j], acc);
                }
            }
        } else {
            for (int64_t j = lane; j < width; j += 32) {
                float d = load_elem_f32<DTYPE>(dyp, base + j);
                acc = IS_LOG ? (acc + d) : ::fmaf(d, load_elem_f32<DTYPE>(yp, base + j), acc);
            }
        }
        acc = warp_allsum_f32(acc);
        if constexpr (DTYPE == 0) {
            if ((width & 3) == 0 && is_aligned16(yp) && is_aligned16(dyp) && is_aligned16(dxp)) {
                const float4* y4 = reinterpret_cast<const float4*>(static_cast<const float*>(yp) + base);
                const float4* dy4 = reinterpret_cast<const float4*>(static_cast<const float*>(dyp) + base);
                float4* dx4 = reinterpret_cast<float4*>(static_cast<float*>(dxp) + base);
                int64_t w4 = width >> 2;
                for (int64_t j = lane; j < w4; j += 32) {
                    float4 y = y4[j];
                    float4 d = dy4[j];
                    if constexpr (IS_LOG) {
                        dx4[j] = make_float4(
                            d.x - ::expf(y.x) * acc, d.y - ::expf(y.y) * acc,
                            d.z - ::expf(y.z) * acc, d.w - ::expf(y.w) * acc);
                    } else {
                        dx4[j] = make_float4(
                            y.x * (d.x - acc), y.y * (d.y - acc),
                            y.z * (d.z - acc), y.w * (d.w - acc));
                    }
                }
            } else {
                const float* y = static_cast<const float*>(yp) + base;
                const float* dy = static_cast<const float*>(dyp) + base;
                float* dx = static_cast<float*>(dxp) + base;
                for (int64_t j = lane; j < width; j += 32) {
                    dx[j] = IS_LOG ? (dy[j] - ::expf(y[j]) * acc) : (y[j] * (dy[j] - acc));
                }
            }
        } else {
            for (int64_t j = lane; j < width; j += 32) {
                float y = load_elem_f32<DTYPE>(yp, base + j);
                float d = load_elem_f32<DTYPE>(dyp, base + j);
                float out_v = IS_LOG ? (d - ::expf(y) * acc) : (y * (d - acc));
                store_elem_f32<DTYPE>(dxp, base + j, out_v);
            }
        }
    }
}

template <int DTYPE, int IS_LOG>
__global__ void k_softmax_bwd_block(
    const void* __restrict__ yp, const void* __restrict__ dyp, void* __restrict__ dxp,
    int64_t rows, int64_t width
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * width;
        float acc = 0.0f;
        for (int64_t j = tid; j < width; j += 256) {
            float d = load_elem_f32<DTYPE>(dyp, base + j);
            acc = IS_LOG ? (acc + d) : ::fmaf(d, load_elem_f32<DTYPE>(yp, base + j), acc);
        }
        acc = warp_allsum_f32(acc);
        if (lane == 0) s[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s[lane] : 0.0f;
            v = warp_allsum_f32(v);
            if (lane == 0) s[0] = v;
        }
        __syncthreads();
        float row_acc = s[0];
        for (int64_t j = tid; j < width; j += 256) {
            float y = load_elem_f32<DTYPE>(yp, base + j);
            float d = load_elem_f32<DTYPE>(dyp, base + j);
            float out_v = IS_LOG ? (d - ::expf(y) * row_acc) : (y * (d - row_acc));
            store_elem_f32<DTYPE>(dxp, base + j, out_v);
        }
        __syncthreads();
    }
}

// CACHE == 0 uses two streaming passes. Otherwise unroll both loops so
// each saved output and upstream gradient is loaded exactly once.
template <int DTYPE, bool IS_LOG, int CACHE, bool WARP = false, int THREADS = 256>
__global__ __launch_bounds__(THREADS) void k_softmax_bwd_vec(
    const void* __restrict__ y, const void* __restrict__ dy, void* __restrict__ dx,
    int64_t rows, int64_t packs
) {
    using Pack = SoftmaxPack<DTYPE>;
    constexpr int step = WARP ? 32 : THREADS;
    constexpr int per_block = THREADS / step;
    const int tid = threadIdx.x % step;
    __shared__ float sums[THREADS / 32];
    for (int64_t row = int64_t(blockIdx.x) * per_block + threadIdx.x / step;
         row < rows; row += gridDim.x * per_block) {
        const int64_t base = row * packs;
        Pack saved[CACHE ? CACHE : 1], grad[CACHE ? CACHE : 1];
        float acc = 0.f;
        auto accumulate = [&](int64_t j, Pack& a, Pack& g) {
            g.load(dy, base + j);
            if constexpr (CACHE || !IS_LOG) a.load(y, base + j);
            #pragma unroll
            for (int k = 0; k < Pack::size; ++k)
                acc = IS_LOG ? acc + g.v[k] : ::fmaf(g.v[k], a.v[k], acc);
        };
        if constexpr (CACHE) {
            #pragma unroll
            for (int i = 0; i < CACHE; ++i) {
                int j = tid + i * step;
                if (j < packs) accumulate(j, saved[i], grad[i]);
            }
        } else {
            #pragma unroll 2
            for (int64_t j = tid; j < packs; j += step)
                accumulate(j, saved[0], grad[0]);
        }
        if constexpr (WARP) acc = warp_allsum_f32(acc);
        else acc = softmax_reduce<false, THREADS / 32>(acc, sums);

        auto write = [&](int64_t j, Pack& a, Pack& g) {
            if constexpr (!CACHE) {
                a.load(y, base + j);
                g.load(dy, base + j);
            }
            #pragma unroll
            for (int k = 0; k < Pack::size; ++k)
                g.v[k] = IS_LOG ? g.v[k] - ::expf(a.v[k]) * acc : a.v[k] * (g.v[k] - acc);
            g.store(dx, base + j);
        };
        if constexpr (CACHE) {
            #pragma unroll
            for (int i = 0; i < CACHE; ++i) {
                int j = tid + i * step;
                if (j < packs) write(j, saved[i], grad[i]);
            }
        } else {
            #pragma unroll 2
            for (int64_t j = tid; j < packs; j += step)
                write(j, saved[0], grad[0]);
        }
        if constexpr (!WARP) __syncthreads();
    }
}

template <int DTYPE, bool IS_LOG>
static void launch_softmax_bwd_vec(
    const void* y, const void* dy, void* dx, int64_t rows, int64_t width
) {
    int64_t packs = width / SoftmaxPack<DTYPE>::size;
    auto stream = fast_ops_stream();
    if constexpr (DTYPE != 0) {
        if (width <= 1024 && rows >= 8) {
            int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
            if (packs <= 32)
                k_softmax_bwd_vec<DTYPE, IS_LOG, 1, true><<<blocks, 256, 0, stream>>>(y, dy, dx, rows, packs);
            else if (packs <= 64)
                k_softmax_bwd_vec<DTYPE, IS_LOG, 2, true><<<blocks, 256, 0, stream>>>(y, dy, dx, rows, packs);
            else
                k_softmax_bwd_vec<DTYPE, IS_LOG, 4, true><<<blocks, 256, 0, stream>>>(y, dy, dx, rows, packs);
            return;
        }
    }
    int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
    if (width > 4096) {
        // More lanes shorten the FP32 dot product and keep more of both
        // inputs in cache between the two passes.
        constexpr int threads = DTYPE == 0 && !IS_LOG ? 1024 : 256;
        k_softmax_bwd_vec<DTYPE, IS_LOG, 0, false, threads>
            <<<blocks, threads, 0, stream>>>(y, dy, dx, rows, packs);
    } else if (packs <= 256)
        k_softmax_bwd_vec<DTYPE, IS_LOG, 1><<<blocks, 256, 0, stream>>>(y, dy, dx, rows, packs);
    else if (packs <= 512)
        k_softmax_bwd_vec<DTYPE, IS_LOG, 2><<<blocks, 256, 0, stream>>>(y, dy, dx, rows, packs);
    else if constexpr (DTYPE == 0)
        k_softmax_bwd_vec<DTYPE, IS_LOG, 4><<<blocks, 256, 0, stream>>>(y, dy, dx, rows, packs);
}

template <int DTYPE>
static void dispatch_softmax_bwd(
    const void* y, const void* dy, void* dx, int64_t rows, int64_t width, int is_log
) {
    // On RTX 4090 the scalar dot product wins as the three FP32 buffers
    // cross L2 capacity (72-96 MiB). Keep that path for this working set.
    const int64_t elements = rows * width;
    const bool prefer_scalar = DTYPE == 0 && !is_log && width > 4096
        && elements > 6 * 1024 * 1024 && elements <= 8 * 1024 * 1024;
    const bool vector_warp = DTYPE != 0 && width >= 256;
    if (!prefer_scalar && (vector_warp || width > 1024 || rows < 8)
            && width % SoftmaxPack<DTYPE>::size == 0 && is_aligned16(y) && is_aligned16(dy) && is_aligned16(dx)) {
        if (is_log) launch_softmax_bwd_vec<DTYPE, true>(y, dy, dx, rows, width);
        else        launch_softmax_bwd_vec<DTYPE, false>(y, dy, dx, rows, width);
        return;
    }
    if (width <= 1024 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (is_log) k_softmax_bwd_warp<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, rows, width);
        else        k_softmax_bwd_warp<DTYPE, 0><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, rows, width);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (is_log) k_softmax_bwd_block<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, rows, width);
        else        k_softmax_bwd_block<DTYPE, 0><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, rows, width);
    }
}


// ---- Strided Softmax / LogSoftmax Forward (outer-strided, transpose-tiled, and general) ----
static inline bool outer_strides_aligned(const FastStridedLayout& layout, int64_t align_elems) {
    int64_t mask = align_elems - 1;
    for (int i = 0; i < layout.ndim; ++i) {
        if ((layout.stride[i] & mask) != 0) return false;
    }
    return true;
}

template <int IS_LOG, int PER4>
__global__ __launch_bounds__(256) void k_softmax_warp_f32_vec4_strided(
    const float* __restrict__ xp, float* __restrict__ yp,
    FastStridedDesc outer_desc, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const int w4 = static_cast<int>(width >> 2);
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t x_base = strided_offset(row, outer_desc);
        const float4* xrow = reinterpret_cast<const float4*>(xp + x_base);
        float4* yrow = reinterpret_cast<float4*>(yp + row * width);
        float4 cache[PER4];
        float max_v = -CUDART_INF_F;
        auto upd = [&](float a) {
            max_v = (isnan(a) || isnan(max_v)) ? CUDART_NAN_F : (a > max_v ? a : max_v);
        };
        #pragma unroll
        for (int i = 0; i < PER4; ++i) {
            int j = lane + (i << 5);
            if (j < w4) {
                float4 v = xrow[j];
                cache[i] = v;
                upd(v.x); upd(v.y); upd(v.z); upd(v.w);
            }
        }
        max_v = warp_allmax_nan_f32(max_v);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < PER4; ++i) {
            int j = lane + (i << 5);
            if (j < w4) {
                float4 v = cache[i];
                if constexpr (IS_LOG) {
                    v.x -= max_v; v.y -= max_v; v.z -= max_v; v.w -= max_v;
                    cache[i] = v;
                    sum += ::expf(v.x) + ::expf(v.y) + ::expf(v.z) + ::expf(v.w);
                } else {
                    v.x = ::expf(v.x - max_v);
                    v.y = ::expf(v.y - max_v);
                    v.z = ::expf(v.z - max_v);
                    v.w = ::expf(v.w - max_v);
                    cache[i] = v;
                    sum += v.x + v.y + v.z + v.w;
                }
            }
        }
        sum = warp_allsum_f32(sum);
        if constexpr (IS_LOG) {
            float lse = ::logf(sum);
            #pragma unroll
            for (int i = 0; i < PER4; ++i) {
                int j = lane + (i << 5);
                if (j < w4) {
                    float4 v = cache[i];
                    yrow[j] = make_float4(v.x - lse, v.y - lse, v.z - lse, v.w - lse);
                }
            }
        } else {
            float inv = 1.0f / sum;
            #pragma unroll
            for (int i = 0; i < PER4; ++i) {
                int j = lane + (i << 5);
                if (j < w4) {
                    float4 v = cache[i];
                    yrow[j] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                }
            }
        }
    }
}

template <bool IS_BF16, int IS_LOG, int PER8>
__global__ __launch_bounds__(256) void k_softmax_warp_16f_vec8_strided(
    const uint16_t* __restrict__ xp, uint16_t* __restrict__ yp,
    FastStridedDesc outer_desc, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const int w8 = static_cast<int>(width >> 3);
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t x_base = strided_offset(row, outer_desc);
        const uint4* xrow = reinterpret_cast<const uint4*>(xp + x_base);
        uint4* yrow = reinterpret_cast<uint4*>(yp + row * width);
        float c0[PER8], c1[PER8], c2[PER8], c3[PER8], c4[PER8], c5[PER8], c6[PER8], c7[PER8];
        float max_v = -CUDART_INF_F;
        auto upd = [&](float a) {
            max_v = (isnan(a) || isnan(max_v)) ? CUDART_NAN_F : (a > max_v ? a : max_v);
        };
        #pragma unroll
        for (int i = 0; i < PER8; ++i) {
            int j = lane + (i << 5);
            if (j < w8) {
                uint4 v = xrow[j];
                unpack_pair_16f<IS_BF16>(v.x, c0[i], c1[i]);
                unpack_pair_16f<IS_BF16>(v.y, c2[i], c3[i]);
                unpack_pair_16f<IS_BF16>(v.z, c4[i], c5[i]);
                unpack_pair_16f<IS_BF16>(v.w, c6[i], c7[i]);
                upd(c0[i]); upd(c1[i]); upd(c2[i]); upd(c3[i]);
                upd(c4[i]); upd(c5[i]); upd(c6[i]); upd(c7[i]);
            }
        }
        max_v = warp_allmax_nan_f32(max_v);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < PER8; ++i) {
            int j = lane + (i << 5);
            if (j < w8) {
                if constexpr (IS_LOG) {
                    c0[i] -= max_v; c1[i] -= max_v; c2[i] -= max_v; c3[i] -= max_v;
                    c4[i] -= max_v; c5[i] -= max_v; c6[i] -= max_v; c7[i] -= max_v;
                    sum += ::expf(c0[i]) + ::expf(c1[i]) + ::expf(c2[i]) + ::expf(c3[i])
                         + ::expf(c4[i]) + ::expf(c5[i]) + ::expf(c6[i]) + ::expf(c7[i]);
                } else {
                    c0[i] = ::expf(c0[i] - max_v); c1[i] = ::expf(c1[i] - max_v);
                    c2[i] = ::expf(c2[i] - max_v); c3[i] = ::expf(c3[i] - max_v);
                    c4[i] = ::expf(c4[i] - max_v); c5[i] = ::expf(c5[i] - max_v);
                    c6[i] = ::expf(c6[i] - max_v); c7[i] = ::expf(c7[i] - max_v);
                    sum += c0[i] + c1[i] + c2[i] + c3[i] + c4[i] + c5[i] + c6[i] + c7[i];
                }
            }
        }
        sum = warp_allsum_f32(sum);
        if constexpr (IS_LOG) {
            float lse = ::logf(sum);
            #pragma unroll
            for (int i = 0; i < PER8; ++i) {
                int j = lane + (i << 5);
                if (j < w8) {
                    yrow[j] = make_uint4(
                        pack_pair_16f<IS_BF16>(c0[i] - lse, c1[i] - lse),
                        pack_pair_16f<IS_BF16>(c2[i] - lse, c3[i] - lse),
                        pack_pair_16f<IS_BF16>(c4[i] - lse, c5[i] - lse),
                        pack_pair_16f<IS_BF16>(c6[i] - lse, c7[i] - lse));
                }
            }
        } else {
            float inv = 1.0f / sum;
            #pragma unroll
            for (int i = 0; i < PER8; ++i) {
                int j = lane + (i << 5);
                if (j < w8) {
                    yrow[j] = make_uint4(
                        pack_pair_16f<IS_BF16>(c0[i] * inv, c1[i] * inv),
                        pack_pair_16f<IS_BF16>(c2[i] * inv, c3[i] * inv),
                        pack_pair_16f<IS_BF16>(c4[i] * inv, c5[i] * inv),
                        pack_pair_16f<IS_BF16>(c6[i] * inv, c7[i] * inv));
                }
            }
        }
    }
}

template <int DTYPE, int IS_LOG>
__global__ __launch_bounds__(256) void k_softmax_warp_strided(
    const void* __restrict__ xp, void* __restrict__ yp,
    FastStridedDesc outer_desc, int64_t rows, int64_t width, int64_t inner_stride
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const int per = static_cast<int>((width + 31) >> 5);
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t x_base = strided_offset(row, outer_desc);
        const int64_t y_base = row * width;
        float cache[16];
        float max_v = -CUDART_INF_F;
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            if (j < width) {
                float v = load_elem_f32<DTYPE>(xp, x_base + static_cast<int64_t>(j) * inner_stride);
                cache[i] = v;
                max_v = (isnan(v) || isnan(max_v)) ? CUDART_NAN_F : (v > max_v ? v : max_v);
            }
        }
        max_v = warp_allmax_nan_f32(max_v);
        float sum = 0.0f;
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            if (j < width) {
                float d = cache[i] - max_v;
                if constexpr (IS_LOG) {
                    cache[i] = d;
                    sum += ::expf(d);
                } else {
                    float e = ::expf(d);
                    cache[i] = e;
                    sum += e;
                }
            }
        }
        sum = warp_allsum_f32(sum);
        if constexpr (IS_LOG) {
            float lse = ::logf(sum);
            for (int i = 0; i < per; ++i) {
                int j = lane + (i << 5);
                if (j < width) store_elem_f32<DTYPE>(yp, y_base + j, cache[i] - lse);
            }
        } else {
            float inv = 1.0f / sum;
            for (int i = 0; i < per; ++i) {
                int j = lane + (i << 5);
                if (j < width) store_elem_f32<DTYPE>(yp, y_base + j, cache[i] * inv);
            }
        }
    }
}

__device__ __forceinline__ void neumaier_add_nonneg_f32(float& s, float& c, float x) {
    float t = __fadd_rn(s, x);
    if (!isfinite(t)) {
        s = t;
        c = 0.0f;
        return;
    }
    float err = (s >= x) ? __fadd_rn(__fsub_rn(s, t), x)
                         : __fadd_rn(__fsub_rn(x, t), s);
    c = __fadd_rn(c, err);
    s = t;
}

__device__ __forceinline__ void neumaier_add_f32(float& s, float& c, float x) {
    float t = __fadd_rn(s, x);
    if (!isfinite(t)) {
        s = t;
        c = 0.0f;
        return;
    }
    float err = (fabsf(s) >= fabsf(x)) ? __fadd_rn(__fsub_rn(s, t), x)
                                       : __fadd_rn(__fsub_rn(x, t), s);
    c = __fadd_rn(c, err);
    s = t;
}

template <int DTYPE, int IS_LOG, int THREADS = 256>
__global__ __launch_bounds__(THREADS) void k_softmax_block_strided(
    const void* __restrict__ xp, void* __restrict__ yp,
    FastStridedDesc outer_desc, int64_t rows, int64_t width, int64_t inner_stride
) {
    constexpr int NWARPS = THREADS >> 5;
    __shared__ float s_max_w[NWARPS];
    __shared__ float s_sum_w[NWARPS];
    __shared__ float s_max;
    __shared__ float s_scale;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t x_base = strided_offset(row, outer_desc);
        const int64_t y_base = row * width;
        float m = -CUDART_INF_F;
        float s = 0.0f;
        if (inner_stride == 1) {
            if constexpr (DTYPE == 0) {
                const float* rx = static_cast<const float*>(xp) + x_base;
                if (is_aligned16(rx)) {
                    int64_t c4 = width >> 2;
                    const float4* rx4 = reinterpret_cast<const float4*>(rx);
                    for (int64_t i = tid; i < c4; i += THREADS) {
                        float4 v = rx4[i];
                        ce_online_add4(m, s, v.x, v.y, v.z, v.w);
                    }
                    for (int64_t j = (c4 << 2) + tid; j < width; j += THREADS) {
                        ce_online_add1(m, s, rx[j]);
                    }
                } else {
                    for (int64_t j = tid; j < width; j += THREADS) ce_online_add1(m, s, rx[j]);
                }
            } else {
                constexpr bool IS_BF16 = (DTYPE == 2);
                const uint16_t* rx = static_cast<const uint16_t*>(xp) + x_base;
                if (is_aligned16(rx)) {
                    int64_t c8 = width >> 3;
                    const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                    for (int64_t i = tid; i < c8; i += THREADS) {
                        uint4 v = rx8[i];
                        float f0, f1, f2, f3, f4, f5, f6, f7;
                        unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                        unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                        unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                        unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                        ce_online_add8(m, s, f0, f1, f2, f3, f4, f5, f6, f7);
                    }
                    for (int64_t j = (c8 << 3) + tid; j < width; j += THREADS) {
                        ce_online_add1(m, s, load_elem_f32<DTYPE>(xp, x_base + j));
                    }
                } else {
                    for (int64_t j = tid; j < width; j += THREADS) {
                        ce_online_add1(m, s, load_elem_f32<DTYPE>(xp, x_base + j));
                    }
                }
            }
        } else {
            for (int64_t j = tid; j < width; j += THREADS) {
                ce_online_add1(m, s, load_elem_f32<DTYPE>(xp, x_base + j * inner_stride));
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, m, d);
            float os = __shfl_down_sync(0xffffffffu, s, d);
            ce_online_merge(m, s, om, os);
        }
        if (lane == 0) {
            s_max_w[wid] = m;
            s_sum_w[wid] = s;
        }
        __syncthreads();
        if (wid == 0) {
            m = (lane < NWARPS) ? s_max_w[lane] : -CUDART_INF_F;
            s = (lane < NWARPS) ? s_sum_w[lane] : 0.0f;
            #pragma unroll
            for (int d = NWARPS >> 1; d > 0; d >>= 1) {
                float om = __shfl_down_sync(0xffffffffu, m, d);
                float os = __shfl_down_sync(0xffffffffu, s, d);
                ce_online_merge(m, s, om, os);
            }
            if (lane == 0) {
                if (s == 0.0f || isnan(m) || !isfinite(m)) {
                    s_max = CUDART_NAN_F;
                    s_scale = CUDART_NAN_F;
                } else {
                    s_max = m;
                    s_scale = IS_LOG ? ::logf(s) : (1.0f / s);
                }
            }
        }
        __syncthreads();
        const float row_max = s_max;
        const float scale = s_scale;
        if (inner_stride == 1) {
            if constexpr (DTYPE == 0) {
                const float* rx = static_cast<const float*>(xp) + x_base;
                float* ry = static_cast<float*>(yp) + y_base;
                if (is_aligned16(rx) && is_aligned16(ry)) {
                    int64_t c4 = width >> 2;
                    const float4* rx4 = reinterpret_cast<const float4*>(rx);
                    float4* ry4 = reinterpret_cast<float4*>(ry);
                    for (int64_t i = tid; i < c4; i += THREADS) {
                        float4 v = rx4[i];
                        if constexpr (IS_LOG) {
                            ry4[i] = make_float4(
                                (v.x - row_max) - scale, (v.y - row_max) - scale,
                                (v.z - row_max) - scale, (v.w - row_max) - scale);
                        } else {
                            ry4[i] = make_float4(
                                ::expf(v.x - row_max) * scale, ::expf(v.y - row_max) * scale,
                                ::expf(v.z - row_max) * scale, ::expf(v.w - row_max) * scale);
                        }
                    }
                    for (int64_t j = (c4 << 2) + tid; j < width; j += THREADS) {
                        float d = rx[j] - row_max;
                        ry[j] = IS_LOG ? (d - scale) : (::expf(d) * scale);
                    }
                } else {
                    for (int64_t j = tid; j < width; j += THREADS) {
                        float d = rx[j] - row_max;
                        ry[j] = IS_LOG ? (d - scale) : (::expf(d) * scale);
                    }
                }
            } else {
                constexpr bool IS_BF16 = (DTYPE == 2);
                const uint16_t* rx = static_cast<const uint16_t*>(xp) + x_base;
                uint16_t* ry = static_cast<uint16_t*>(yp) + y_base;
                if (is_aligned16(rx) && is_aligned16(ry)) {
                    int64_t c8 = width >> 3;
                    const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                    uint4* ry8 = reinterpret_cast<uint4*>(ry);
                    for (int64_t i = tid; i < c8; i += THREADS) {
                        uint4 v = rx8[i];
                        float f0, f1, f2, f3, f4, f5, f6, f7;
                        unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                        unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                        unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                        unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                        if constexpr (IS_LOG) {
                            ry8[i] = make_uint4(
                                pack_pair_16f<IS_BF16>((f0 - row_max) - scale, (f1 - row_max) - scale),
                                pack_pair_16f<IS_BF16>((f2 - row_max) - scale, (f3 - row_max) - scale),
                                pack_pair_16f<IS_BF16>((f4 - row_max) - scale, (f5 - row_max) - scale),
                                pack_pair_16f<IS_BF16>((f6 - row_max) - scale, (f7 - row_max) - scale));
                        } else {
                            ry8[i] = make_uint4(
                                pack_pair_16f<IS_BF16>(::expf(f0 - row_max) * scale, ::expf(f1 - row_max) * scale),
                                pack_pair_16f<IS_BF16>(::expf(f2 - row_max) * scale, ::expf(f3 - row_max) * scale),
                                pack_pair_16f<IS_BF16>(::expf(f4 - row_max) * scale, ::expf(f5 - row_max) * scale),
                                pack_pair_16f<IS_BF16>(::expf(f6 - row_max) * scale, ::expf(f7 - row_max) * scale));
                        }
                    }
                    for (int64_t j = (c8 << 3) + tid; j < width; j += THREADS) {
                        float d = load_elem_f32<DTYPE>(xp, x_base + j) - row_max;
                        float out_v = IS_LOG ? (d - scale) : (::expf(d) * scale);
                        store_elem_f32<DTYPE>(yp, y_base + j, out_v);
                    }
                } else {
                    for (int64_t j = tid; j < width; j += THREADS) {
                        float d = load_elem_f32<DTYPE>(xp, x_base + j) - row_max;
                        float out_v = IS_LOG ? (d - scale) : (::expf(d) * scale);
                        store_elem_f32<DTYPE>(yp, y_base + j, out_v);
                    }
                }
            }
        } else {
            for (int64_t j = tid; j < width; j += THREADS) {
                float d = load_elem_f32<DTYPE>(xp, x_base + j * inner_stride) - row_max;
                float out_v = IS_LOG ? (d - scale) : (::expf(d) * scale);
                store_elem_f32<DTYPE>(yp, y_base + j, out_v);
            }
        }
        __syncthreads();
    }
}

// Coalesced 32x32 shared-memory tiled softmax when inner_stride != 1 and the
// innermost outer dim has unit stride (e.g., x.transpose(-2, -1)).
// Uses a fixed-max pass followed by a Neumaier-compensated FP32 sum pass so
// wide rows (including monotonically increasing logits or small exponential
// tails) retain full FP32 accuracy without online rescaling drift.
template <int DTYPE, int IS_LOG>
__global__ __launch_bounds__(256) void k_softmax_transpose_tiled(
    const void* __restrict__ xp, void* __restrict__ yp,
    FastStridedDesc batch_desc, int64_t B, int64_t R, int64_t width, int64_t inner_stride
) {
    __shared__ float sm_buf[8][33];
    __shared__ float sm_c[8][33];
    __shared__ float row_max[32];
    __shared__ float row_scale[32];
    __shared__ float tile[32][33];

    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..7
    const int64_t tiles_r = (R + 31) >> 5;
    const int64_t total_tiles = B * tiles_r;

    for (int64_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int64_t b = tile_id / tiles_r;
        const int64_t r_base = (tile_id - b * tiles_r) << 5;
        const int64_t r = r_base + tx;
        const int64_t batch_off = strided_offset(b, batch_desc);
        const int64_t row_in_base = batch_off + r;

        // Pass 1: exact per-row max (coalesced across tx = 0..31)
        float m = -CUDART_INF_F;
        if (r < R) {
            for (int64_t c = ty; c < width; c += 8) {
                float v = load_elem_f32<DTYPE>(xp, row_in_base + c * inner_stride);
                m = (isnan(v) || isnan(m)) ? CUDART_NAN_F : (v > m ? v : m);
            }
        }
        sm_buf[ty][tx] = m;
        __syncthreads();
        if (ty == 0) {
            float bm = sm_buf[0][tx];
            #pragma unroll
            for (int k = 1; k < 8; ++k) {
                float km = sm_buf[k][tx];
                bm = (isnan(bm) || isnan(km)) ? CUDART_NAN_F : (km > bm ? km : bm);
            }
            row_max[tx] = bm;
        }
        __syncthreads();

        // Pass 2: Neumaier-compensated sum of exp(v - row_max)
        const float rm = row_max[tx];
        float sum = 0.0f;
        float comp = 0.0f;
        if (r < R) {
            for (int64_t c = ty; c < width; c += 8) {
                float v = load_elem_f32<DTYPE>(xp, row_in_base + c * inner_stride);
                neumaier_add_nonneg_f32(sum, comp, ::expf(v - rm));
            }
        }
        sm_buf[ty][tx] = sum;
        sm_c[ty][tx] = comp;
        __syncthreads();
        if (ty == 0) {
            float bl = 0.0f;
            float bc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                neumaier_add_nonneg_f32(bl, bc, sm_buf[k][tx]);
                if (isfinite(bl)) {
                    neumaier_add_nonneg_f32(bl, bc, sm_c[k][tx]);
                }
            }
            float total_l = isfinite(bl) ? __fadd_rn(bl, bc) : bl;
            row_scale[tx] = IS_LOG ? ::logf(total_l) : (1.0f / total_l);
        }
        __syncthreads();

        const float rs = row_scale[tx];
        const int64_t b_out_base = b * R;
        for (int64_t c_tile = 0; c_tile < width; c_tile += 32) {
            #pragma unroll
            for (int k = 0; k < 32; k += 8) {
                const int c_local = k + ty;
                const int64_t c = c_tile + c_local;
                if (r < R && c < width) {
                    float v = load_elem_f32<DTYPE>(xp, row_in_base + c * inner_stride);
                    float d = v - rm;
                    tile[tx][c_local] = IS_LOG ? (d - rs) : (::expf(d) * rs);
                }
            }
            __syncthreads();
            const int64_t c_out = c_tile + tx;
            if (c_out < width) {
                #pragma unroll
                for (int k = 0; k < 32; k += 8) {
                    const int r_local = k + ty;
                    const int64_t r_out = r_base + r_local;
                    if (r_out < R) {
                        store_elem_f32<DTYPE>(yp, (b_out_base + r_out) * width + c_out, tile[r_local][tx]);
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int DTYPE>
static void dispatch_softmax_strided(
    const void* x, void* y, const FastStridedLayout& outer_layout,
    int64_t rows, int64_t width, int64_t inner_stride, int is_log
) {
    if (inner_stride == 1) {
        FastStridedDesc outer_desc = make_strided_desc(outer_layout, rows);
        if constexpr (DTYPE == 0) {
            if (width <= 1024 && (width & 3) == 0 && rows >= 8
                    && is_aligned16(x) && is_aligned16(y)
                    && outer_strides_aligned(outer_layout, 4)) {
                int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
                const float* xf = static_cast<const float*>(x);
                float* yf = static_cast<float*>(y);
                int per4 = static_cast<int>(((width >> 2) + 31) >> 5);
                if (per4 <= 1) {
                    if (is_log) k_softmax_warp_f32_vec4_strided<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, outer_desc, rows, width);
                    else        k_softmax_warp_f32_vec4_strided<0, 1><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, outer_desc, rows, width);
                } else if (per4 == 2) {
                    if (is_log) k_softmax_warp_f32_vec4_strided<1, 2><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, outer_desc, rows, width);
                    else        k_softmax_warp_f32_vec4_strided<0, 2><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, outer_desc, rows, width);
                } else if (per4 <= 4) {
                    if (is_log) k_softmax_warp_f32_vec4_strided<1, 4><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, outer_desc, rows, width);
                    else        k_softmax_warp_f32_vec4_strided<0, 4><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, outer_desc, rows, width);
                } else {
                    if (is_log) k_softmax_warp_f32_vec4_strided<1, 8><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, outer_desc, rows, width);
                    else        k_softmax_warp_f32_vec4_strided<0, 8><<<blocks, 256, 0, fast_ops_stream()>>>(xf, yf, outer_desc, rows, width);
                }
                return;
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            if (width <= 1024 && (width & 7) == 0 && rows >= 8
                    && is_aligned16(x) && is_aligned16(y)
                    && outer_strides_aligned(outer_layout, 8)) {
                int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
                const uint16_t* xh = static_cast<const uint16_t*>(x);
                uint16_t* yh = static_cast<uint16_t*>(y);
                int per8 = static_cast<int>(((width >> 3) + 31) >> 5);
                if (per8 <= 1) {
                    if (is_log) k_softmax_warp_16f_vec8_strided<IS_BF16, 1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, outer_desc, rows, width);
                    else        k_softmax_warp_16f_vec8_strided<IS_BF16, 0, 1><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, outer_desc, rows, width);
                } else if (per8 == 2) {
                    if (is_log) k_softmax_warp_16f_vec8_strided<IS_BF16, 1, 2><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, outer_desc, rows, width);
                    else        k_softmax_warp_16f_vec8_strided<IS_BF16, 0, 2><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, outer_desc, rows, width);
                } else {
                    if (is_log) k_softmax_warp_16f_vec8_strided<IS_BF16, 1, 4><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, outer_desc, rows, width);
                    else        k_softmax_warp_16f_vec8_strided<IS_BF16, 0, 4><<<blocks, 256, 0, fast_ops_stream()>>>(xh, yh, outer_desc, rows, width);
                }
                return;
            }
        }
        if (width <= 512 && rows >= 8) {
            int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
            if (is_log) k_softmax_warp_strided<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer_desc, rows, width, 1);
            else        k_softmax_warp_strided<DTYPE, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer_desc, rows, width, 1);
        } else if (width >= 4096) {
            int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
            if (is_log) k_softmax_block_strided<DTYPE, 1, 512><<<blocks, 512, 0, fast_ops_stream()>>>(x, y, outer_desc, rows, width, 1);
            else        k_softmax_block_strided<DTYPE, 0, 512><<<blocks, 512, 0, fast_ops_stream()>>>(x, y, outer_desc, rows, width, 1);
        } else {
            int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
            if (is_log) k_softmax_block_strided<DTYPE, 1, 256><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer_desc, rows, width, 1);
            else        k_softmax_block_strided<DTYPE, 0, 256><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer_desc, rows, width, 1);
        }
        return;
    }

    if (outer_layout.ndim >= 1
            && outer_layout.stride[outer_layout.ndim - 1] == 1
            && outer_layout.shape[outer_layout.ndim - 1] >= 4) {
        int64_t R = outer_layout.shape[outer_layout.ndim - 1];
        int64_t B = rows / R;
        FastStridedLayout batch_layout{};
        batch_layout.ndim = outer_layout.ndim - 1;
        for (int i = 0; i < batch_layout.ndim; ++i) {
            batch_layout.shape[i] = outer_layout.shape[i];
            batch_layout.stride[i] = outer_layout.stride[i];
        }
        FastStridedDesc batch_desc = make_strided_desc(batch_layout, B);
        int64_t total_tiles = B * ((R + 31) >> 5);
        int blocks = static_cast<int>(std::min<int64_t>(total_tiles, 65535));
        if (blocks < 1) blocks = 1;
        dim3 threads(32, 8);
        if (is_log) k_softmax_transpose_tiled<DTYPE, 1><<<blocks, threads, 0, fast_ops_stream()>>>(x, y, batch_desc, B, R, width, inner_stride);
        else        k_softmax_transpose_tiled<DTYPE, 0><<<blocks, threads, 0, fast_ops_stream()>>>(x, y, batch_desc, B, R, width, inner_stride);
        return;
    }

    FastStridedDesc outer_desc = make_strided_desc(outer_layout, rows);
    if (width <= 512 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (is_log) k_softmax_warp_strided<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer_desc, rows, width, inner_stride);
        else        k_softmax_warp_strided<DTYPE, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer_desc, rows, width, inner_stride);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (is_log) k_softmax_block_strided<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer_desc, rows, width, inner_stride);
        else        k_softmax_block_strided<DTYPE, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer_desc, rows, width, inner_stride);
    }
}

// ---- Strided Softmax / LogSoftmax Backward ----
template <int DTYPE, int IS_LOG>
__global__ __launch_bounds__(256) void k_softmax_bwd_warp_strided_inner1(
    const void* __restrict__ yp, const void* __restrict__ dyp, void* __restrict__ dxp,
    FastStridedDesc y_desc, FastStridedDesc dy_desc,
    int64_t rows, int64_t width, int vec4_ok
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t y_base = strided_offset(row, y_desc);
        const int64_t dy_base = strided_offset(row, dy_desc);
        const int64_t dx_base = row * width;
        float acc = 0.0f;
        if constexpr (DTYPE == 0) {
            if (vec4_ok) {
                const float4* y4 = reinterpret_cast<const float4*>(static_cast<const float*>(yp) + y_base);
                const float4* dy4 = reinterpret_cast<const float4*>(static_cast<const float*>(dyp) + dy_base);
                int64_t w4 = width >> 2;
                for (int64_t j = lane; j < w4; j += 32) {
                    float4 d = dy4[j];
                    if constexpr (IS_LOG) {
                        acc += (d.x + d.y) + (d.z + d.w);
                    } else {
                        float4 y = y4[j];
                        acc = ::fmaf(d.x, y.x, ::fmaf(d.y, y.y, ::fmaf(d.z, y.z, ::fmaf(d.w, y.w, acc))));
                    }
                }
            } else {
                const float* y = static_cast<const float*>(yp) + y_base;
                const float* dy = static_cast<const float*>(dyp) + dy_base;
                for (int64_t j = lane; j < width; j += 32) {
                    acc = IS_LOG ? (acc + dy[j]) : ::fmaf(dy[j], y[j], acc);
                }
            }
        } else {
            for (int64_t j = lane; j < width; j += 32) {
                float d = load_elem_f32<DTYPE>(dyp, dy_base + j);
                acc = IS_LOG ? (acc + d) : ::fmaf(d, load_elem_f32<DTYPE>(yp, y_base + j), acc);
            }
        }
        acc = warp_allsum_f32(acc);
        if constexpr (DTYPE == 0) {
            if (vec4_ok && is_aligned16(dxp)) {
                const float4* y4 = reinterpret_cast<const float4*>(static_cast<const float*>(yp) + y_base);
                const float4* dy4 = reinterpret_cast<const float4*>(static_cast<const float*>(dyp) + dy_base);
                float4* dx4 = reinterpret_cast<float4*>(static_cast<float*>(dxp) + dx_base);
                int64_t w4 = width >> 2;
                for (int64_t j = lane; j < w4; j += 32) {
                    float4 y = y4[j];
                    float4 d = dy4[j];
                    if constexpr (IS_LOG) {
                        dx4[j] = make_float4(
                            d.x - ::expf(y.x) * acc, d.y - ::expf(y.y) * acc,
                            d.z - ::expf(y.z) * acc, d.w - ::expf(y.w) * acc);
                    } else {
                        dx4[j] = make_float4(
                            y.x * (d.x - acc), y.y * (d.y - acc),
                            y.z * (d.z - acc), y.w * (d.w - acc));
                    }
                }
            } else {
                const float* y = static_cast<const float*>(yp) + y_base;
                const float* dy = static_cast<const float*>(dyp) + dy_base;
                float* dx = static_cast<float*>(dxp) + dx_base;
                for (int64_t j = lane; j < width; j += 32) {
                    dx[j] = IS_LOG ? (dy[j] - ::expf(y[j]) * acc) : (y[j] * (dy[j] - acc));
                }
            }
        } else {
            for (int64_t j = lane; j < width; j += 32) {
                float y = load_elem_f32<DTYPE>(yp, y_base + j);
                float d = load_elem_f32<DTYPE>(dyp, dy_base + j);
                float out_v = IS_LOG ? (d - ::expf(y) * acc) : (y * (d - acc));
                store_elem_f32<DTYPE>(dxp, dx_base + j, out_v);
            }
        }
    }
}

template <int DTYPE, int IS_LOG>
__global__ __launch_bounds__(256) void k_softmax_bwd_warp_strided_gen(
    const void* __restrict__ yp, const void* __restrict__ dyp, void* __restrict__ dxp,
    FastStridedDesc y_desc, int64_t y_inner_stride,
    FastStridedDesc dy_desc, int64_t dy_inner_stride,
    int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t y_base = strided_offset(row, y_desc);
        const int64_t dy_base = strided_offset(row, dy_desc);
        const int64_t dx_base = row * width;
        float acc = 0.0f;
        for (int64_t j = lane; j < width; j += 32) {
            float d = load_elem_f32<DTYPE>(dyp, dy_base + j * dy_inner_stride);
            acc = IS_LOG ? (acc + d) : ::fmaf(d, load_elem_f32<DTYPE>(yp, y_base + j * y_inner_stride), acc);
        }
        acc = warp_allsum_f32(acc);
        for (int64_t j = lane; j < width; j += 32) {
            float y = load_elem_f32<DTYPE>(yp, y_base + j * y_inner_stride);
            float d = load_elem_f32<DTYPE>(dyp, dy_base + j * dy_inner_stride);
            float out_v = IS_LOG ? (d - ::expf(y) * acc) : (y * (d - acc));
            store_elem_f32<DTYPE>(dxp, dx_base + j, out_v);
        }
    }
}

template <int DTYPE, int IS_LOG>
__global__ void k_softmax_bwd_block_strided(
    const void* __restrict__ yp, const void* __restrict__ dyp, void* __restrict__ dxp,
    FastStridedDesc y_desc, int64_t y_inner_stride,
    FastStridedDesc dy_desc, int64_t dy_inner_stride,
    int64_t rows, int64_t width
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t y_base = strided_offset(row, y_desc);
        const int64_t dy_base = strided_offset(row, dy_desc);
        const int64_t dx_base = row * width;
        float acc = 0.0f;
        for (int64_t j = tid; j < width; j += 256) {
            float d = load_elem_f32<DTYPE>(dyp, dy_base + j * dy_inner_stride);
            acc = IS_LOG ? (acc + d) : ::fmaf(d, load_elem_f32<DTYPE>(yp, y_base + j * y_inner_stride), acc);
        }
        acc = warp_allsum_f32(acc);
        if (lane == 0) s[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s[lane] : 0.0f;
            v = warp_allsum_f32(v);
            if (lane == 0) s[0] = v;
        }
        __syncthreads();
        float row_acc = s[0];
        for (int64_t j = tid; j < width; j += 256) {
            float y = load_elem_f32<DTYPE>(yp, y_base + j * y_inner_stride);
            float d = load_elem_f32<DTYPE>(dyp, dy_base + j * dy_inner_stride);
            float out_v = IS_LOG ? (d - ::expf(y) * row_acc) : (y * (d - row_acc));
            store_elem_f32<DTYPE>(dxp, dx_base + j, out_v);
        }
        __syncthreads();
    }
}

template <int DTYPE, int IS_LOG, bool Y_TRANS, bool DY_TRANS>
__global__ __launch_bounds__(256) void k_softmax_bwd_transpose_tiled(
    const void* __restrict__ yp, const void* __restrict__ dyp, void* __restrict__ dxp,
    FastStridedDesc y_batch_desc, int64_t y_row_s, int64_t y_col_s,
    FastStridedDesc dy_batch_desc, int64_t dy_row_s, int64_t dy_col_s,
    int64_t B, int64_t R, int64_t width
) {
    __shared__ float tile_y[32][33];
    __shared__ float tile_dy[32][33];
    __shared__ float sm_acc[8][33];
    __shared__ float sm_comp[8][33];
    __shared__ float row_acc[32];

    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..7
    const int64_t tiles_r = (R + 31) >> 5;
    const int64_t total_tiles = B * tiles_r;

    for (int64_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int64_t b = tile_id / tiles_r;
        const int64_t r_base = (tile_id - b * tiles_r) << 5;
        const int64_t y_b_off = strided_offset(b, y_batch_desc);
        const int64_t dy_b_off = strided_offset(b, dy_batch_desc);

        // Pass 1: accumulate per-row dot product / sum of dy with Neumaier compensation
        float acc = 0.0f;
        float acc_c = 0.0f;
        for (int64_t c_tile = 0; c_tile < width; c_tile += 32) {
            #pragma unroll
            for (int k = 0; k < 32; k += 8) {
                const int idx_k = k + ty;
                if constexpr (DY_TRANS) {
                    const int64_t r = r_base + tx;
                    const int64_t c = c_tile + idx_k;
                    if (r < R && c < width) {
                        tile_dy[tx][idx_k] = load_elem_f32<DTYPE>(dyp, dy_b_off + r + c * dy_col_s);
                    }
                } else {
                    const int64_t r = r_base + idx_k;
                    const int64_t c = c_tile + tx;
                    if (r < R && c < width) {
                        tile_dy[idx_k][tx] = load_elem_f32<DTYPE>(dyp, dy_b_off + r * dy_row_s + c);
                    }
                }
                if constexpr (!IS_LOG) {
                    if constexpr (Y_TRANS) {
                        const int64_t r = r_base + tx;
                        const int64_t c = c_tile + idx_k;
                        if (r < R && c < width) {
                            tile_y[tx][idx_k] = load_elem_f32<DTYPE>(yp, y_b_off + r + c * y_col_s);
                        }
                    } else {
                        const int64_t r = r_base + idx_k;
                        const int64_t c = c_tile + tx;
                        if (r < R && c < width) {
                            tile_y[idx_k][tx] = load_elem_f32<DTYPE>(yp, y_b_off + r * y_row_s + c);
                        }
                    }
                }
            }
            __syncthreads();
            const int64_t r = r_base + tx;
            if (r < R) {
                #pragma unroll
                for (int k = 0; k < 32; k += 8) {
                    const int c_local = k + ty;
                    if (c_tile + c_local < width) {
                        float dv = tile_dy[tx][c_local];
                        float term = IS_LOG ? dv : (dv * tile_y[tx][c_local]);
                        neumaier_add_f32(acc, acc_c, term);
                    }
                }
            }
            __syncthreads();
        }
        sm_acc[ty][tx] = acc;
        sm_comp[ty][tx] = acc_c;
        __syncthreads();
        if (ty == 0) {
            float sum = 0.0f;
            float sum_c = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                neumaier_add_f32(sum, sum_c, sm_acc[k][tx]);
                if (isfinite(sum)) {
                    neumaier_add_f32(sum, sum_c, sm_comp[k][tx]);
                }
            }
            row_acc[tx] = isfinite(sum) ? __fadd_rn(sum, sum_c) : sum;
        }
        __syncthreads();

        // Pass 2: compute dx and write coalesced
        const int64_t b_out_base = b * R;
        for (int64_t c_tile = 0; c_tile < width; c_tile += 32) {
            #pragma unroll
            for (int k = 0; k < 32; k += 8) {
                const int idx_k = k + ty;
                if constexpr (DY_TRANS) {
                    const int64_t r = r_base + tx;
                    const int64_t c = c_tile + idx_k;
                    if (r < R && c < width) {
                        tile_dy[tx][idx_k] = load_elem_f32<DTYPE>(dyp, dy_b_off + r + c * dy_col_s);
                    }
                } else {
                    const int64_t r = r_base + idx_k;
                    const int64_t c = c_tile + tx;
                    if (r < R && c < width) {
                        tile_dy[idx_k][tx] = load_elem_f32<DTYPE>(dyp, dy_b_off + r * dy_row_s + c);
                    }
                }
                if constexpr (Y_TRANS) {
                    const int64_t r = r_base + tx;
                    const int64_t c = c_tile + idx_k;
                    if (r < R && c < width) {
                        tile_y[tx][idx_k] = load_elem_f32<DTYPE>(yp, y_b_off + r + c * y_col_s);
                    }
                } else {
                    const int64_t r = r_base + idx_k;
                    const int64_t c = c_tile + tx;
                    if (r < R && c < width) {
                        tile_y[idx_k][tx] = load_elem_f32<DTYPE>(yp, y_b_off + r * y_row_s + c);
                    }
                }
            }
            __syncthreads();
            const int64_t c_out = c_tile + tx;
            if (c_out < width) {
                #pragma unroll
                for (int k = 0; k < 32; k += 8) {
                    const int r_local = k + ty;
                    const int64_t r_out = r_base + r_local;
                    if (r_out < R) {
                        float yv = tile_y[r_local][tx];
                        float dv = tile_dy[r_local][tx];
                        float ra = row_acc[r_local];
                        float out_v = IS_LOG ? (dv - ::expf(yv) * ra) : (yv * (dv - ra));
                        store_elem_f32<DTYPE>(dxp, (b_out_base + r_out) * width + c_out, out_v);
                    }
                }
            }
            __syncthreads();
        }
    }
}

static FastStridedLayout coalesce_1tensor_outer(
    int ndim, const int64_t* shape, const int64_t* strides
) {
    FastStridedLayout layout{};
    layout.ndim = 0;
    for (int i = 0; i < ndim; ++i) {
        int64_t sz = shape[i];
        int64_t st = strides[i];
        if (sz <= 1) continue;
        if (layout.ndim > 0) {
            int prev = layout.ndim - 1;
            bool st_ok = (st == 0) || (st <= INT64_MAX / sz);
            bool sh_ok = (layout.shape[prev] <= INT64_MAX / sz);
            if (st_ok && sh_ok && layout.stride[prev] == st * sz) {
                layout.shape[prev] *= sz;
                layout.stride[prev] = st;
                continue;
            }
        }
        layout.shape[layout.ndim] = sz;
        layout.stride[layout.ndim] = st;
        layout.ndim++;
    }
    return layout;
}

template <int DTYPE>
static void dispatch_softmax_bwd_strided(
    const void* y, const void* dy, void* dx,
    int outer_ndim, const int64_t* outer_shape,
    const int64_t* y_outer_strides, int64_t y_inner_stride,
    const int64_t* dy_outer_strides, int64_t dy_inner_stride,
    int64_t rows, int64_t width, int is_log
) {
    if (y_inner_stride == 1 && dy_inner_stride == 1) {
        FastStridedLayout y_layout = coalesce_1tensor_outer(outer_ndim, outer_shape, y_outer_strides);
        FastStridedLayout dy_layout = coalesce_1tensor_outer(outer_ndim, outer_shape, dy_outer_strides);
        FastStridedDesc y_desc = make_strided_desc(y_layout, rows);
        FastStridedDesc dy_desc = make_strided_desc(dy_layout, rows);
        if (width <= 1024 && rows >= 8) {
            int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
            int vec4_ok = (DTYPE == 0 && (width & 3) == 0
                && is_aligned16(y) && is_aligned16(dy)
                && outer_strides_aligned(y_layout, 4)
                && outer_strides_aligned(dy_layout, 4)) ? 1 : 0;
            if (is_log) k_softmax_bwd_warp_strided_inner1<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, y_desc, dy_desc, rows, width, vec4_ok);
            else        k_softmax_bwd_warp_strided_inner1<DTYPE, 0><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, y_desc, dy_desc, rows, width, vec4_ok);
        } else {
            int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
            if (is_log) k_softmax_bwd_block_strided<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, y_desc, 1, dy_desc, 1, rows, width);
            else        k_softmax_bwd_block_strided<DTYPE, 0><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, y_desc, 1, dy_desc, 1, rows, width);
        }
        return;
    }

    if (outer_ndim >= 1 && outer_shape[outer_ndim - 1] >= 4) {
        int64_t y_row_s = y_outer_strides[outer_ndim - 1];
        int64_t dy_row_s = dy_outer_strides[outer_ndim - 1];
        if ((y_inner_stride == 1 || y_row_s == 1) && (dy_inner_stride == 1 || dy_row_s == 1)) {
            int64_t R = outer_shape[outer_ndim - 1];
            int64_t B = rows / R;
            FastStridedLayout y_bl = coalesce_1tensor_outer(outer_ndim - 1, outer_shape, y_outer_strides);
            FastStridedLayout dy_bl = coalesce_1tensor_outer(outer_ndim - 1, outer_shape, dy_outer_strides);
            FastStridedDesc y_bd = make_strided_desc(y_bl, B);
            FastStridedDesc dy_bd = make_strided_desc(dy_bl, B);
            int64_t total_tiles = B * ((R + 31) >> 5);
            int blocks = static_cast<int>(std::min<int64_t>(total_tiles, 65535));
            if (blocks < 1) blocks = 1;
            dim3 threads(32, 8);
            bool y_tr = (y_inner_stride != 1);
            bool dy_tr = (dy_inner_stride != 1);
            if (!y_tr && dy_tr) {
                if (is_log) k_softmax_bwd_transpose_tiled<DTYPE, 1, false, true><<<blocks, threads, 0, fast_ops_stream()>>>(y, dy, dx, y_bd, y_row_s, y_inner_stride, dy_bd, dy_row_s, dy_inner_stride, B, R, width);
                else        k_softmax_bwd_transpose_tiled<DTYPE, 0, false, true><<<blocks, threads, 0, fast_ops_stream()>>>(y, dy, dx, y_bd, y_row_s, y_inner_stride, dy_bd, dy_row_s, dy_inner_stride, B, R, width);
            } else if (y_tr && !dy_tr) {
                if (is_log) k_softmax_bwd_transpose_tiled<DTYPE, 1, true, false><<<blocks, threads, 0, fast_ops_stream()>>>(y, dy, dx, y_bd, y_row_s, y_inner_stride, dy_bd, dy_row_s, dy_inner_stride, B, R, width);
                else        k_softmax_bwd_transpose_tiled<DTYPE, 0, true, false><<<blocks, threads, 0, fast_ops_stream()>>>(y, dy, dx, y_bd, y_row_s, y_inner_stride, dy_bd, dy_row_s, dy_inner_stride, B, R, width);
            } else {
                if (is_log) k_softmax_bwd_transpose_tiled<DTYPE, 1, true, true><<<blocks, threads, 0, fast_ops_stream()>>>(y, dy, dx, y_bd, y_row_s, y_inner_stride, dy_bd, dy_row_s, dy_inner_stride, B, R, width);
                else        k_softmax_bwd_transpose_tiled<DTYPE, 0, true, true><<<blocks, threads, 0, fast_ops_stream()>>>(y, dy, dx, y_bd, y_row_s, y_inner_stride, dy_bd, dy_row_s, dy_inner_stride, B, R, width);
            }
            return;
        }
    }

    FastStridedLayout y_layout = coalesce_1tensor_outer(outer_ndim, outer_shape, y_outer_strides);
    FastStridedLayout dy_layout = coalesce_1tensor_outer(outer_ndim, outer_shape, dy_outer_strides);
    FastStridedDesc y_desc = make_strided_desc(y_layout, rows);
    FastStridedDesc dy_desc = make_strided_desc(dy_layout, rows);
    if (width <= 1024 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (is_log) k_softmax_bwd_warp_strided_gen<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, y_desc, y_inner_stride, dy_desc, dy_inner_stride, rows, width);
        else        k_softmax_bwd_warp_strided_gen<DTYPE, 0><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, y_desc, y_inner_stride, dy_desc, dy_inner_stride, rows, width);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (is_log) k_softmax_bwd_block_strided<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, y_desc, y_inner_stride, dy_desc, dy_inner_stride, rows, width);
        else        k_softmax_bwd_block_strided<DTYPE, 0><<<blocks, 256, 0, fast_ops_stream()>>>(y, dy, dx, y_desc, y_inner_stride, dy_desc, dy_inner_stride, rows, width);
    }
}

// ---- Pointwise Losses (smooth_l1, huber, bce, mse, l1, kl_div, bce_with_logits) ----
template <int KIND>
__device__ __forceinline__ float eval_pointwise_loss(float x, float t, float param) {
    if constexpr (KIND == 0) {
        float d = ::fabsf(x - t);
        return (d < param) ? (0.5f * d * d / param) : (d - 0.5f * param);
    } else if constexpr (KIND == 1) {
        float d = ::fabsf(x - t);
        return (d < param) ? (0.5f * d * d) : (param * (d - 0.5f * param));
    } else if constexpr (KIND == 2) {
        if (isnan(x) || isnan(t)) return x + t;
        float li = ::logf(x > 1e-44f ? x : 1e-44f);
        if (li < -100.0f) li = -100.0f;
        float omx = 1.0f - x;
        float l1 = ::logf(omx > 1e-44f ? omx : 1e-44f);
        if (l1 < -100.0f) l1 = -100.0f;
        return -(t * li + (1.0f - t) * l1);
    } else if constexpr (KIND == 3) {
        float d = x - t;
        return d * d;
    } else if constexpr (KIND == 4) {
        return ::fabsf(x - t);
    } else if constexpr (KIND == 5) {
        float st = t > 1e-12f ? t : 1e-12f;
        return t * (::logf(st) - x);
    } else if constexpr (KIND == 6) {
        return ::expf(t) * (t - x);
    } else {
        // bce_with_logits (clamp only non-finite +/-inf for NaN safety, matching loss.py)
        float cx = ::isfinite(x) ? x : (x < 0.0f ? -50.0f : 50.0f);
        float max_val = (-cx > 0.0f) ? -cx : 0.0f;
        return (1.0f - t) * cx + max_val + ::log1pf(::expf(-::fabsf(cx)));
    }
}

template <int DTYPE, int KIND>
__global__ void k_pointwise_loss_elem(
    const void* __restrict__ x, const void* __restrict__ t, void* __restrict__ out,
    int64_t n, float param
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float vx = load_elem_f32<DTYPE>(x, i);
        float vt = load_elem_f32<DTYPE>(t, i);
        store_elem_f32<DTYPE>(out, i, eval_pointwise_loss<KIND>(vx, vt, param));
    }
}

template <int DTYPE, int KIND>
__global__ void k_pointwise_loss_reduce(
    const void* __restrict__ x, const void* __restrict__ t, float* __restrict__ part,
    int64_t n, float param
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        acc += eval_pointwise_loss<KIND>(
            load_elem_f32<DTYPE>(x, i), load_elem_f32<DTYPE>(t, i), param);
    }
    acc = warp_allsum_f32(acc);
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s[lane] : 0.0f;
        v = warp_allsum_f32(v);
        if (lane == 0) part[blockIdx.x] = v;
    }
}

template <int DTYPE>
__global__ void k_sum_finalize_scaled_t(
    const float* __restrict__ part, void* __restrict__ out, int n_blocks, float inv_scale
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;
    for (int i = tid; i < n_blocks; i += 256) acc += part[i];
    acc = warp_allsum_f32(acc);
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s[lane] : 0.0f;
        v = warp_allsum_f32(v);
        if (lane == 0) store_elem_f32<DTYPE>(out, 0, v * inv_scale);
    }
}

template <int DTYPE, int KIND>
static void dispatch_pointwise_loss(
    const void* x, const void* t, void* out, float* part_buf,
    int64_t n, int n_blocks, float param, int red_mode, int64_t batch_div
) {
    if (red_mode == 0) {
        k_pointwise_loss_elem<DTYPE, KIND><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(x, t, out, n, param);
    } else {
        k_pointwise_loss_reduce<DTYPE, KIND><<<n_blocks, 256, 0, fast_ops_stream()>>>(x, t, part_buf, n, param);
        float inv_scale = 1.0f;
        if (red_mode == 2) inv_scale = 1.0f / static_cast<float>(n);
        else if (red_mode == 3) inv_scale = 1.0f / static_cast<float>(batch_div > 0 ? batch_div : 1);
        k_sum_finalize_scaled_t<DTYPE><<<1, 256, 0, fast_ops_stream()>>>(part_buf, out, n_blocks, inv_scale);
    }
}

template <int DTYPE>
static void dispatch_pointwise_loss_kind(
    const void* x, const void* target, void* out, float* part_buf,
    int64_t n, int n_blocks, int loss_kind, float param, int red_mode, int64_t batch_div
) {
    switch (loss_kind) {
        case 0: dispatch_pointwise_loss<DTYPE, 0>(x, target, out, part_buf, n, n_blocks, param, red_mode, batch_div); break;
        case 1: dispatch_pointwise_loss<DTYPE, 1>(x, target, out, part_buf, n, n_blocks, param, red_mode, batch_div); break;
        case 2: dispatch_pointwise_loss<DTYPE, 2>(x, target, out, part_buf, n, n_blocks, param, red_mode, batch_div); break;
        case 3: dispatch_pointwise_loss<DTYPE, 3>(x, target, out, part_buf, n, n_blocks, param, red_mode, batch_div); break;
        case 4: dispatch_pointwise_loss<DTYPE, 4>(x, target, out, part_buf, n, n_blocks, param, red_mode, batch_div); break;
        case 5: dispatch_pointwise_loss<DTYPE, 5>(x, target, out, part_buf, n, n_blocks, param, red_mode, batch_div); break;
        case 6: dispatch_pointwise_loss<DTYPE, 6>(x, target, out, part_buf, n, n_blocks, param, red_mode, batch_div); break;
        case 7: dispatch_pointwise_loss<DTYPE, 7>(x, target, out, part_buf, n, n_blocks, param, red_mode, batch_div); break;
        default: break;
    }
}

// ---- Multi-dtype CrossEntropy & NLL Loss (FP16 / BF16) ----
template <int DTYPE, typename TType, int WRITE_F32>
__global__ void k_ce_fwd_t(
    const void* __restrict__ xp, const TType* __restrict__ tp,
    const void* __restrict__ wp, void* __restrict__ loss_out,
    float* __restrict__ rw_p, int64_t N, int64_t C,
    int has_ignore, int64_t ignore_idx, IndexFault* fault
) {
    __shared__ float s_buf[8];
    __shared__ float s_row_max;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        int64_t t = static_cast<int64_t>(tp[row]);
        if (has_ignore && t == ignore_idx) {
            if (tid == 0) {
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = 0.0f;
                else store_elem_f32<DTYPE>(loss_out, row, 0.0f);
                if (rw_p) rw_p[row] = 0.0f;
            }
            __syncthreads();
            continue;
        }
        if (t < 0 || t >= C) {
            if (tid == 0) {
                if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
                    fault->index = t;
                    fault->size = C;
                    __threadfence_system();
                    fault->dim = 1;
                    __threadfence_system();
                } else {
                    printf("[jittor] index %lld is out of bounds for dimension 1 with size %lld\n",
                           (long long)t, (long long)C);
                }
                __trap();
            }
            return;
        }
        const int64_t base = row * C;
        float m = -CUDART_INF_F;
        for (int64_t c = tid; c < C; c += 256) {
            float v = load_elem_f32<DTYPE>(xp, base + c);
            if (v > m) m = v;
        }
        m = warp_allmax_nan_f32(m);
        if (lane == 0) s_buf[wid] = m;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_buf[lane] : -CUDART_INF_F;
            v = warp_allmax_nan_f32(v);
            if (lane == 0) s_row_max = v;
        }
        __syncthreads();
        float row_max = s_row_max;

        float s = 0.0f;
        for (int64_t c = tid; c < C; c += 256) {
            s += ::expf(load_elem_f32<DTYPE>(xp, base + c) - row_max);
        }
        s = warp_allsum_f32(s);
        if (lane == 0) s_buf[wid] = s;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_buf[lane] : 0.0f;
            v = warp_allsum_f32(v);
            if (lane == 0) {
                float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
                float xt = load_elem_f32<DTYPE>(xp, base + t);
                float lv = (w == 0.0f) ? 0.0f : (::logf(v) - (xt - row_max)) * w;
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = lv;
                else store_elem_f32<DTYPE>(loss_out, row, lv);
                if (rw_p) rw_p[row] = w;
            }
        }
        __syncthreads();
    }
}

template <int DTYPE>
__global__ void k_loss_reduce_t(
    const float* __restrict__ losses, const float* __restrict__ weights,
    void* __restrict__ out_scalar, int64_t N, int is_mean
) {
    __shared__ float sl[8];
    __shared__ float sw[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float ls = 0.0f, ws = 0.0f;
    for (int64_t i = tid; i < N; i += 256) {
        ls += losses[i];
        ws += weights[i];
    }
    ls = warp_allsum_f32(ls);
    ws = warp_allsum_f32(ws);
    if (lane == 0) { sl[wid] = ls; sw[wid] = ws; }
    __syncthreads();
    if (wid == 0) {
        ls = (lane < 8) ? sl[lane] : 0.0f;
        ws = (lane < 8) ? sw[lane] : 0.0f;
        ls = warp_allsum_f32(ls);
        ws = warp_allsum_f32(ws);
        if (lane == 0) store_elem_f32<DTYPE>(out_scalar, 0, is_mean ? (ls / ws) : ls);
    }
}

__device__ __noinline__ void nll_trap_oob(int64_t t, int64_t C, IndexFault* fault) {
    if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
        fault->index = t;
        fault->size = C;
        __threadfence_system();
        fault->dim = 1;
        __threadfence_system();
    } else {
        printf("[jittor] index %lld is out of bounds for dimension 1 with size %lld\n",
               (long long)t, (long long)C);
    }
    __trap();
}

template <int DTYPE, typename TType>
__global__ __launch_bounds__(256) void k_nll_fwd_reduce_1blk(
    const void* __restrict__ xp, const TType* __restrict__ tp,
    const void* __restrict__ wp, void* __restrict__ out_scalar,
    int64_t N, int64_t C, int64_t ignore_idx, int is_mean, IndexFault* fault
) {
    __shared__ float sl[8];
    __shared__ float sw[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float ls = 0.0f;
    float ws = 0.0f;
    for (int64_t row = tid; row < N; row += 256) {
        int64_t t = static_cast<int64_t>(tp[row]);
        if (t == ignore_idx) continue;
        if (t < 0 || t >= C) {
            nll_trap_oob(t, C, fault);
            return;
        }
        float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
        if (w != 0.0f) {
            const float loss = __fmul_rn(-load_elem_f32<DTYPE>(xp, row * C + t), w);
            ls = __fadd_rn(ls, loss);
        }
        ws += w;
    }
    ls = warp_allsum_f32(ls);
    ws = warp_allsum_f32(ws);
    if (lane == 0) { sl[wid] = ls; sw[wid] = ws; }
    __syncthreads();
    if (wid == 0) {
        ls = (lane < 8) ? sl[lane] : 0.0f;
        ws = (lane < 8) ? sw[lane] : 0.0f;
        ls = warp_allsum_f32(ls);
        ws = warp_allsum_f32(ws);
        if (lane == 0) store_elem_f32<DTYPE>(out_scalar, 0, is_mean ? (ls / ws) : ls);
    }
}

template <int DTYPE, typename TType, int WRITE_F32>
__global__ void k_nll_fwd_t(
    const void* __restrict__ xp, const TType* __restrict__ tp,
    const void* __restrict__ wp, void* __restrict__ loss_out,
    float* __restrict__ rw_p, int64_t N, int64_t C,
    int64_t ignore_idx, IndexFault* fault
) {
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < N;
         row += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t t = static_cast<int64_t>(tp[row]);
        if (t == ignore_idx) {
            if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = 0.0f;
            else store_elem_f32<DTYPE>(loss_out, row, 0.0f);
            if (rw_p) rw_p[row] = 0.0f;
            continue;
        }
        if (t < 0 || t >= C) {
            if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
                fault->index = t;
                fault->size = C;
                __threadfence_system();
                fault->dim = 1;
                __threadfence_system();
            } else {
                printf("[jittor] index %lld is out of bounds for dimension 1 with size %lld\n",
                       (long long)t, (long long)C);
            }
            __trap();
            return;
        }
        float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
        float lv = (w == 0.0f) ? 0.0f : (-load_elem_f32<DTYPE>(xp, row * C + t) * w);
        if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = lv;
        else store_elem_f32<DTYPE>(loss_out, row, lv);
        if (rw_p) rw_p[row] = w;
    }
}

} // namespace

void cuda_fast_softmax(
    const void* x, void* y, int64_t rows, int64_t width, int is_log, int dtype_id
) {
    if (rows <= 0 || width <= 0) return;
    if (dtype_id == 0)      dispatch_softmax<0>(x, y, rows, width, is_log);
    else if (dtype_id == 1) dispatch_softmax<1>(x, y, rows, width, is_log);
    else if (dtype_id == 2) dispatch_softmax<2>(x, y, rows, width, is_log);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_softmax_bwd(
    const void* y, const void* dy, void* dx,
    int64_t rows, int64_t width, int is_log, int dtype_id
) {
    if (rows <= 0 || width <= 0) return;
    if (dtype_id == 0)      dispatch_softmax_bwd<0>(y, dy, dx, rows, width, is_log);
    else if (dtype_id == 1) dispatch_softmax_bwd<1>(y, dy, dx, rows, width, is_log);
    else if (dtype_id == 2) dispatch_softmax_bwd<2>(y, dy, dx, rows, width, is_log);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_softmax_strided(
    const void* x, void* y,
    const FastStridedLayout& outer_layout, int64_t rows, int64_t width,
    int64_t inner_stride, int is_log, int dtype_id
) {
    if (rows <= 0 || width <= 0) return;
    if (dtype_id == 0)      dispatch_softmax_strided<0>(x, y, outer_layout, rows, width, inner_stride, is_log);
    else if (dtype_id == 1) dispatch_softmax_strided<1>(x, y, outer_layout, rows, width, inner_stride, is_log);
    else if (dtype_id == 2) dispatch_softmax_strided<2>(x, y, outer_layout, rows, width, inner_stride, is_log);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_softmax_bwd_strided(
    const void* y, const void* dy, void* dx,
    int outer_ndim, const int64_t* outer_shape,
    const int64_t* y_outer_strides, int64_t y_inner_stride,
    const int64_t* dy_outer_strides, int64_t dy_inner_stride,
    int64_t rows, int64_t width, int is_log, int dtype_id
) {
    if (rows <= 0 || width <= 0) return;
    if (dtype_id == 0)      dispatch_softmax_bwd_strided<0>(y, dy, dx, outer_ndim, outer_shape, y_outer_strides, y_inner_stride, dy_outer_strides, dy_inner_stride, rows, width, is_log);
    else if (dtype_id == 1) dispatch_softmax_bwd_strided<1>(y, dy, dx, outer_ndim, outer_shape, y_outer_strides, y_inner_stride, dy_outer_strides, dy_inner_stride, rows, width, is_log);
    else if (dtype_id == 2) dispatch_softmax_bwd_strided<2>(y, dy, dx, outer_ndim, outer_shape, y_outer_strides, y_inner_stride, dy_outer_strides, dy_inner_stride, rows, width, is_log);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_pointwise_loss(
    const void* x, const void* target, void* out, float* part_buf,
    int64_t n, int n_blocks, int loss_kind, float param, int red_mode,
    int dtype_id, int64_t batch_div
) {
    if (n <= 0) return;
    if (dtype_id == 0)      dispatch_pointwise_loss_kind<0>(x, target, out, part_buf, n, n_blocks, loss_kind, param, red_mode, batch_div);
    else if (dtype_id == 1) dispatch_pointwise_loss_kind<1>(x, target, out, part_buf, n, n_blocks, loss_kind, param, red_mode, batch_div);
    else if (dtype_id == 2) dispatch_pointwise_loss_kind<2>(x, target, out, part_buf, n, n_blocks, loss_kind, param, red_mode, batch_div);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cross_entropy_t(
    const void* x, const void* target, int target_is_i64,
    const void* weight, void* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx,
    int red_mode, int dtype_id, IndexFault* fault
) {
    if (N <= 0 || C <= 0) return;
    cuda_fast_cross_entropy_fused_fwd(
        x, target, target_is_i64, weight, out,
        nullptr, temp_losses, temp_weights,
        N, C, has_ignore, ignore_idx, red_mode, dtype_id, /*out_f32=*/0, fault);
}

void cuda_fast_nll_loss_t(
    const void* x, const void* target, int target_is_i64,
    const void* weight, void* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int64_t ignore_idx,
    int red_mode, int dtype_id, IndexFault* fault
) {
    if (N <= 0 || C <= 0) return;
    if (dtype_id == 0) {
        cuda_fast_nll_loss_f32(
            static_cast<const float*>(x), target, target_is_i64,
            static_cast<const float*>(weight), static_cast<float*>(out),
            temp_losses, temp_weights, N, C, ignore_idx, red_mode, fault);
        return;
    }
    int blocks = grid_blocks(N);
    void* loss_dst = (red_mode == 0) ? out : static_cast<void*>(temp_losses);
    float* rw_dst = (red_mode == 0) ? nullptr : temp_weights;
    const int is_mean = (red_mode == 2) ? 1 : 0;
    if (dtype_id == 1) {
        if (red_mode == 0) {
            if (target_is_i64) k_nll_fwd_t<1, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int64_t*>(target), weight, loss_dst, rw_dst, N, C, ignore_idx, fault);
            else               k_nll_fwd_t<1, int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int32_t*>(target), weight, loss_dst, rw_dst, N, C, ignore_idx, fault);
        } else if (N <= 1024 || !temp_losses || !temp_weights) {
            if (target_is_i64) k_nll_fwd_reduce_1blk<1, int64_t><<<1, 256, 0, fast_ops_stream()>>>(x, static_cast<const int64_t*>(target), weight, out, N, C, ignore_idx, is_mean, fault);
            else               k_nll_fwd_reduce_1blk<1, int32_t><<<1, 256, 0, fast_ops_stream()>>>(x, static_cast<const int32_t*>(target), weight, out, N, C, ignore_idx, is_mean, fault);
        } else {
            if (target_is_i64) k_nll_fwd_t<1, int64_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int64_t*>(target), weight, loss_dst, rw_dst, N, C, ignore_idx, fault);
            else               k_nll_fwd_t<1, int32_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int32_t*>(target), weight, loss_dst, rw_dst, N, C, ignore_idx, fault);
            k_loss_reduce_t<1><<<1, 256, 0, fast_ops_stream()>>>(temp_losses, temp_weights, out, N, is_mean);
        }
    } else if (dtype_id == 2) {
        if (red_mode == 0) {
            if (target_is_i64) k_nll_fwd_t<2, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int64_t*>(target), weight, loss_dst, rw_dst, N, C, ignore_idx, fault);
            else               k_nll_fwd_t<2, int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int32_t*>(target), weight, loss_dst, rw_dst, N, C, ignore_idx, fault);
        } else if (N <= 1024 || !temp_losses || !temp_weights) {
            if (target_is_i64) k_nll_fwd_reduce_1blk<2, int64_t><<<1, 256, 0, fast_ops_stream()>>>(x, static_cast<const int64_t*>(target), weight, out, N, C, ignore_idx, is_mean, fault);
            else               k_nll_fwd_reduce_1blk<2, int32_t><<<1, 256, 0, fast_ops_stream()>>>(x, static_cast<const int32_t*>(target), weight, out, N, C, ignore_idx, is_mean, fault);
        } else {
            if (target_is_i64) k_nll_fwd_t<2, int64_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int64_t*>(target), weight, loss_dst, rw_dst, N, C, ignore_idx, fault);
            else               k_nll_fwd_t<2, int32_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int32_t*>(target), weight, loss_dst, rw_dst, N, C, ignore_idx, fault);
            k_loss_reduce_t<2><<<1, 256, 0, fast_ops_stream()>>>(temp_losses, temp_weights, out, N, is_mean);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

// ---- P1-2: Fused 1-pass Online CrossEntropy (Forward + Backward) ----
// Saves only [3*N + 1] floats (row_max, row_logsum, row_weight, total_weight) instead of
// materializing full (N, C) log_softmax and d_log_p tensors.
namespace {

__device__ __noinline__ void ce_trap_oob(int64_t t, int64_t C, IndexFault* fault) {
    if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
        fault->index = t;
        fault->size = C;
        __threadfence_system();
        fault->dim = 1;
        __threadfence_system();
    } else {
        printf("[jittor] index %lld is out of bounds for dimension 1 with size %lld\n",
               (long long)t, (long long)C);
    }
    __trap();
}

template <int DTYPE, typename TType, int WRITE_F32>
__global__ __launch_bounds__(256) void k_ce_fused_fwd_warp(
    const void* __restrict__ xp, const TType* __restrict__ tp,
    const void* __restrict__ wp, void* __restrict__ loss_out,
    float* __restrict__ saved_buf, float* __restrict__ rw_p,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx, IndexFault* fault
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * 8;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + wid; row < N; row += total_w) {
        const int64_t t = static_cast<int64_t>(tp[row]);
        if (has_ignore && t == ignore_idx) {
            if (lane == 0) {
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = 0.0f;
                else store_elem_f32<DTYPE>(loss_out, row, 0.0f);
                if (rw_p) rw_p[row] = 0.0f;
                if (saved_buf) {
                    saved_buf[row] = 0.0f;
                    saved_buf[N + row] = 0.0f;
                    saved_buf[2 * N + row] = 0.0f;
                }
            }
            continue;
        }
        if (t < 0 || t >= C) {
            if (lane == 0) ce_trap_oob(t, C, fault);
            return;
        }
        const int64_t base = row * C;
        float m = -CUDART_INF_F;
        float s = 0.0f;
        if constexpr (DTYPE == 0) {
            const float* rx = static_cast<const float*>(xp) + base;
            if (is_aligned16(rx)) {
                int64_t c4 = C >> 2;
                const float4* rx4 = reinterpret_cast<const float4*>(rx);
                for (int64_t i = lane; i < c4; i += 32) {
                    float4 v = rx4[i];
                    ce_online_add4(m, s, v.x, v.y, v.z, v.w);
                }
                for (int64_t c = (c4 << 2) + lane; c < C; c += 32) {
                    ce_online_add1(m, s, rx[c]);
                }
            } else {
                for (int64_t c = lane; c < C; c += 32) ce_online_add1(m, s, rx[c]);
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint16_t* rx = static_cast<const uint16_t*>(xp) + base;
            if (is_aligned16(rx)) {
                int64_t c8 = C >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                for (int64_t i = lane; i < c8; i += 32) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                    unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                    unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                    unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                    ce_online_add8(m, s, f0, f1, f2, f3, f4, f5, f6, f7);
                }
                for (int64_t c = (c8 << 3) + lane; c < C; c += 32) {
                    ce_online_add1(m, s, load_elem_f32<DTYPE>(xp, base + c));
                }
            } else {
                for (int64_t c = lane; c < C; c += 32) {
                    ce_online_add1(m, s, load_elem_f32<DTYPE>(xp, base + c));
                }
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, m, d);
            float os = __shfl_down_sync(0xffffffffu, s, d);
            ce_online_merge(m, s, om, os);
        }
        if (lane == 0) {
            float log_s = (s == 0.0f || isnan(m) || !isfinite(m)) ? CUDART_NAN_F : ::logf(s);
            if (isnan(log_s)) m = CUDART_NAN_F;
            float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
            float xt = load_elem_f32<DTYPE>(xp, base + t);
            float lv = (w == 0.0f) ? 0.0f : (log_s - (xt - m)) * w;
            if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = lv;
            else store_elem_f32<DTYPE>(loss_out, row, lv);
            if (rw_p) rw_p[row] = w;
            if (saved_buf) {
                saved_buf[row] = m;
                saved_buf[N + row] = log_s;
                saved_buf[2 * N + row] = w;
            }
        }
    }
}

template <int DTYPE, typename TType, int WRITE_F32, int THREADS = 256>
__global__ __launch_bounds__(THREADS) void k_ce_fused_fwd_block(
    const void* __restrict__ xp, const TType* __restrict__ tp,
    const void* __restrict__ wp, void* __restrict__ loss_out,
    float* __restrict__ saved_buf, float* __restrict__ rw_p,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx, IndexFault* fault
) {
    constexpr int NWARPS = THREADS >> 5;
    __shared__ float s_max[NWARPS];
    __shared__ float s_sum[NWARPS];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        const int64_t t = static_cast<int64_t>(tp[row]);
        if (has_ignore && t == ignore_idx) {
            if (tid == 0) {
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = 0.0f;
                else store_elem_f32<DTYPE>(loss_out, row, 0.0f);
                if (rw_p) rw_p[row] = 0.0f;
                if (saved_buf) {
                    saved_buf[row] = 0.0f;
                    saved_buf[N + row] = 0.0f;
                    saved_buf[2 * N + row] = 0.0f;
                }
            }
            continue;
        }
        if (t < 0 || t >= C) {
            if (tid == 0) ce_trap_oob(t, C, fault);
            return;
        }
        const int64_t base = row * C;
        float m = -CUDART_INF_F;
        float s = 0.0f;
        if constexpr (DTYPE == 0) {
            const float* rx = static_cast<const float*>(xp) + base;
            if (is_aligned16(rx)) {
                int64_t c4 = C >> 2;
                const float4* rx4 = reinterpret_cast<const float4*>(rx);
                for (int64_t i = tid; i < c4; i += THREADS) {
                    float4 v = rx4[i];
                    ce_online_add4(m, s, v.x, v.y, v.z, v.w);
                }
                for (int64_t c = (c4 << 2) + tid; c < C; c += THREADS) {
                    ce_online_add1(m, s, rx[c]);
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) ce_online_add1(m, s, rx[c]);
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint16_t* rx = static_cast<const uint16_t*>(xp) + base;
            if (is_aligned16(rx)) {
                int64_t c8 = C >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                for (int64_t i = tid; i < c8; i += THREADS) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                    unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                    unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                    unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                    ce_online_add8(m, s, f0, f1, f2, f3, f4, f5, f6, f7);
                }
                for (int64_t c = (c8 << 3) + tid; c < C; c += THREADS) {
                    ce_online_add1(m, s, load_elem_f32<DTYPE>(xp, base + c));
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) {
                    ce_online_add1(m, s, load_elem_f32<DTYPE>(xp, base + c));
                }
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, m, d);
            float os = __shfl_down_sync(0xffffffffu, s, d);
            ce_online_merge(m, s, om, os);
        }
        if (lane == 0) {
            s_max[wid] = m;
            s_sum[wid] = s;
        }
        __syncthreads();
        if (wid == 0) {
            m = (lane < NWARPS) ? s_max[lane] : -CUDART_INF_F;
            s = (lane < NWARPS) ? s_sum[lane] : 0.0f;
            #pragma unroll
            for (int d = NWARPS >> 1; d > 0; d >>= 1) {
                float om = __shfl_down_sync(0xffffffffu, m, d);
                float os = __shfl_down_sync(0xffffffffu, s, d);
                ce_online_merge(m, s, om, os);
            }
            if (lane == 0) {
                float log_s = (s == 0.0f || isnan(m) || !isfinite(m)) ? CUDART_NAN_F : ::logf(s);
                if (isnan(log_s)) m = CUDART_NAN_F;
                float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
                float xt = load_elem_f32<DTYPE>(xp, base + t);
                float lv = (w == 0.0f) ? 0.0f : (log_s - (xt - m)) * w;
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = lv;
                else store_elem_f32<DTYPE>(loss_out, row, lv);
                if (rw_p) rw_p[row] = w;
                if (saved_buf) {
                    saved_buf[row] = m;
                    saved_buf[N + row] = log_s;
                    saved_buf[2 * N + row] = w;
                }
            }
        }
        __syncthreads();
    }
}

// Register-cached 1-HBM-read 2-pass CE kernels: zero expf rescaling, zero online-merge expf.
template <int DTYPE, typename TType, int WRITE_F32, int VECS>
__global__ __launch_bounds__(256) void k_ce_fused_fwd_warp_reg(
    const void* __restrict__ xp, const TType* __restrict__ tp,
    const void* __restrict__ wp, void* __restrict__ loss_out,
    float* __restrict__ saved_buf, float* __restrict__ rw_p,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx, IndexFault* fault
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * 8;
    constexpr int VSHIFT = (DTYPE == 0) ? 2 : 3;
    const int64_t c_vec = C >> VSHIFT;
    const int64_t tail_base = c_vec << VSHIFT;
    const bool has_tail = (tail_base + lane) < C;

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + wid; row < N; row += total_w) {
        const int64_t t = static_cast<int64_t>(tp[row]);
        if (has_ignore && t == ignore_idx) {
            if (lane == 0) {
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = 0.0f;
                else store_elem_f32<DTYPE>(loss_out, row, 0.0f);
                if (rw_p) rw_p[row] = 0.0f;
                if (saved_buf) {
                    saved_buf[row] = 0.0f;
                    saved_buf[N + row] = 0.0f;
                    saved_buf[2 * N + row] = 0.0f;
                }
            }
            continue;
        }
        if (t < 0 || t >= C) {
            if (lane == 0) ce_trap_oob(t, C, fault);
            return;
        }
        const int64_t base = row * C;
        float m = -CUDART_INF_F;
        bool has_nan = false;
        float tail_v = -CUDART_INF_F;
        if (has_tail) {
            tail_v = load_elem_f32<DTYPE>(xp, base + tail_base + lane);
            has_nan |= isnan(tail_v);
            m = fmaxf(m, tail_v);
        }
        if constexpr (DTYPE == 0) {
            const float4* rx4 = reinterpret_cast<const float4*>(static_cast<const float*>(xp) + base);
            float4 cache[VECS];
            #pragma unroll
            for (int k = 0; k < VECS; ++k) {
                int64_t i = lane + (k << 5);
                if (i < c_vec) {
                    float4 v = rx4[i];
                    cache[k] = v;
                    has_nan |= isnan(v.x) | isnan(v.y) | isnan(v.z) | isnan(v.w);
                    m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
                }
            }
            if (has_nan) m = CUDART_NAN_F;
            m = warp_allmax_nan_f32(m);
            float s = 0.0f;
            if (!isnan(m) && isfinite(m)) {
                #pragma unroll
                for (int k = 0; k < VECS; ++k) {
                    int64_t i = lane + (k << 5);
                    if (i < c_vec) {
                        float4 v = cache[k];
                        s += ::expf(v.x - m) + ::expf(v.y - m) + ::expf(v.z - m) + ::expf(v.w - m);
                    }
                }
                if (has_tail) s += ::expf(tail_v - m);
                s = warp_allsum_f32(s);
            }
            if (lane == 0) {
                float log_s = (s == 0.0f || isnan(m) || !isfinite(m)) ? CUDART_NAN_F : ::logf(s);
                if (isnan(log_s)) m = CUDART_NAN_F;
                float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
                float xt = load_elem_f32<DTYPE>(xp, base + t);
                float lv = (w == 0.0f) ? 0.0f : (log_s - (xt - m)) * w;
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = lv;
                else store_elem_f32<DTYPE>(loss_out, row, lv);
                if (rw_p) rw_p[row] = w;
                if (saved_buf) {
                    saved_buf[row] = m;
                    saved_buf[N + row] = log_s;
                    saved_buf[2 * N + row] = w;
                }
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint4* rx8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(xp) + base);
            uint4 cache[VECS];
            #pragma unroll
            for (int k = 0; k < VECS; ++k) {
                int64_t i = lane + (k << 5);
                if (i < c_vec) {
                    uint4 v = rx8[i];
                    cache[k] = v;
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                    unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                    unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                    unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                    has_nan |= isnan(f0) | isnan(f1) | isnan(f2) | isnan(f3)
                             | isnan(f4) | isnan(f5) | isnan(f6) | isnan(f7);
                    float m0 = fmaxf(fmaxf(f0, f1), fmaxf(f2, f3));
                    float m1 = fmaxf(fmaxf(f4, f5), fmaxf(f6, f7));
                    m = fmaxf(m, fmaxf(m0, m1));
                }
            }
            if (has_nan) m = CUDART_NAN_F;
            m = warp_allmax_nan_f32(m);
            float s = 0.0f;
            if (!isnan(m) && isfinite(m)) {
                #pragma unroll
                for (int k = 0; k < VECS; ++k) {
                    int64_t i = lane + (k << 5);
                    if (i < c_vec) {
                        uint4 v = cache[k];
                        float f0, f1, f2, f3, f4, f5, f6, f7;
                        unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                        unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                        unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                        unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                        s += (::expf(f0 - m) + ::expf(f1 - m)) + (::expf(f2 - m) + ::expf(f3 - m))
                           + (::expf(f4 - m) + ::expf(f5 - m)) + (::expf(f6 - m) + ::expf(f7 - m));
                    }
                }
                if (has_tail) s += ::expf(tail_v - m);
                s = warp_allsum_f32(s);
            }
            if (lane == 0) {
                float log_s = (s == 0.0f || isnan(m) || !isfinite(m)) ? CUDART_NAN_F : ::logf(s);
                if (isnan(log_s)) m = CUDART_NAN_F;
                float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
                float xt = load_elem_f32<DTYPE>(xp, base + t);
                float lv = (w == 0.0f) ? 0.0f : (log_s - (xt - m)) * w;
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = lv;
                else store_elem_f32<DTYPE>(loss_out, row, lv);
                if (rw_p) rw_p[row] = w;
                if (saved_buf) {
                    saved_buf[row] = m;
                    saved_buf[N + row] = log_s;
                    saved_buf[2 * N + row] = w;
                }
            }
        }
    }
}

template <int DTYPE, typename TType, int WRITE_F32, int VECS>
__global__ __launch_bounds__(256) void k_ce_fused_fwd_block_reg(
    const void* __restrict__ xp, const TType* __restrict__ tp,
    const void* __restrict__ wp, void* __restrict__ loss_out,
    float* __restrict__ saved_buf, float* __restrict__ rw_p,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx, IndexFault* fault
) {
    __shared__ float s_buf[8];
    __shared__ float s_row_max;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int VSHIFT = (DTYPE == 0) ? 2 : 3;
    const int64_t c_vec = C >> VSHIFT;
    const int64_t tail_base = c_vec << VSHIFT;
    const bool has_tail = (tail_base + tid) < C;

    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        const int64_t t = static_cast<int64_t>(tp[row]);
        if (has_ignore && t == ignore_idx) {
            if (tid == 0) {
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = 0.0f;
                else store_elem_f32<DTYPE>(loss_out, row, 0.0f);
                if (rw_p) rw_p[row] = 0.0f;
                if (saved_buf) {
                    saved_buf[row] = 0.0f;
                    saved_buf[N + row] = 0.0f;
                    saved_buf[2 * N + row] = 0.0f;
                }
            }
            if (row + gridDim.x < N) __syncthreads();
            continue;
        }
        if (t < 0 || t >= C) {
            if (tid == 0) ce_trap_oob(t, C, fault);
            return;
        }
        const int64_t base = row * C;
        float m = -CUDART_INF_F;
        bool has_nan = false;
        float tail_v = -CUDART_INF_F;
        if (has_tail) {
            tail_v = load_elem_f32<DTYPE>(xp, base + tail_base + tid);
            has_nan |= isnan(tail_v);
            m = fmaxf(m, tail_v);
        }
        if constexpr (DTYPE == 0) {
            const float4* rx4 = reinterpret_cast<const float4*>(static_cast<const float*>(xp) + base);
            float4 cache[VECS];
            #pragma unroll
            for (int k = 0; k < VECS; ++k) {
                int64_t i = tid + (k << 8);
                if (i < c_vec) {
                    float4 v = rx4[i];
                    cache[k] = v;
                    has_nan |= isnan(v.x) | isnan(v.y) | isnan(v.z) | isnan(v.w);
                    m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
                }
            }
            if (has_nan) m = CUDART_NAN_F;
            m = warp_allmax_nan_f32(m);
            if (lane == 0) s_buf[wid] = m;
            __syncthreads();
            if (wid == 0) {
                float bm = (lane < 8) ? s_buf[lane] : -CUDART_INF_F;
                bm = warp_allmax_nan_f32(bm);
                if (lane == 0) s_row_max = bm;
            }
            __syncthreads();
            float rm = s_row_max;
            float s = 0.0f;
            if (!isnan(rm) && isfinite(rm)) {
                #pragma unroll
                for (int k = 0; k < VECS; ++k) {
                    int64_t i = tid + (k << 8);
                    if (i < c_vec) {
                        float4 v = cache[k];
                        s += ::expf(v.x - rm) + ::expf(v.y - rm) + ::expf(v.z - rm) + ::expf(v.w - rm);
                    }
                }
                if (has_tail) s += ::expf(tail_v - rm);
                s = warp_allsum_f32(s);
                if (lane == 0) s_buf[wid] = s;
                __syncthreads();
                if (wid == 0) {
                    float bs = (lane < 8) ? s_buf[lane] : 0.0f;
                    bs = warp_allsum_f32(bs);
                    if (lane == 0) {
                        float log_s = (bs == 0.0f) ? CUDART_NAN_F : ::logf(bs);
                        float out_m = isnan(log_s) ? CUDART_NAN_F : rm;
                        float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
                        float xt = load_elem_f32<DTYPE>(xp, base + t);
                        float lv = (w == 0.0f) ? 0.0f : (log_s - (xt - out_m)) * w;
                        if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = lv;
                        else store_elem_f32<DTYPE>(loss_out, row, lv);
                        if (rw_p) rw_p[row] = w;
                        if (saved_buf) {
                            saved_buf[row] = out_m;
                            saved_buf[N + row] = log_s;
                            saved_buf[2 * N + row] = w;
                        }
                    }
                }
            } else if (tid == 0) {
                float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
                float lv = (w == 0.0f) ? 0.0f : CUDART_NAN_F;
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = lv;
                else store_elem_f32<DTYPE>(loss_out, row, lv);
                if (rw_p) rw_p[row] = w;
                if (saved_buf) {
                    saved_buf[row] = CUDART_NAN_F;
                    saved_buf[N + row] = CUDART_NAN_F;
                    saved_buf[2 * N + row] = w;
                }
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint4* rx8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(xp) + base);
            uint4 cache[VECS];
            #pragma unroll
            for (int k = 0; k < VECS; ++k) {
                int64_t i = tid + (k << 8);
                if (i < c_vec) {
                    uint4 v = rx8[i];
                    cache[k] = v;
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                    unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                    unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                    unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                    has_nan |= isnan(f0) | isnan(f1) | isnan(f2) | isnan(f3)
                             | isnan(f4) | isnan(f5) | isnan(f6) | isnan(f7);
                    float m0 = fmaxf(fmaxf(f0, f1), fmaxf(f2, f3));
                    float m1 = fmaxf(fmaxf(f4, f5), fmaxf(f6, f7));
                    m = fmaxf(m, fmaxf(m0, m1));
                }
            }
            if (has_nan) m = CUDART_NAN_F;
            m = warp_allmax_nan_f32(m);
            if (lane == 0) s_buf[wid] = m;
            __syncthreads();
            if (wid == 0) {
                float bm = (lane < 8) ? s_buf[lane] : -CUDART_INF_F;
                bm = warp_allmax_nan_f32(bm);
                if (lane == 0) s_row_max = bm;
            }
            __syncthreads();
            float rm = s_row_max;
            float s = 0.0f;
            if (!isnan(rm) && isfinite(rm)) {
                #pragma unroll
                for (int k = 0; k < VECS; ++k) {
                    int64_t i = tid + (k << 8);
                    if (i < c_vec) {
                        uint4 v = cache[k];
                        float f0, f1, f2, f3, f4, f5, f6, f7;
                        unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                        unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                        unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                        unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                        s += (::expf(f0 - rm) + ::expf(f1 - rm)) + (::expf(f2 - rm) + ::expf(f3 - rm))
                           + (::expf(f4 - rm) + ::expf(f5 - rm)) + (::expf(f6 - rm) + ::expf(f7 - rm));
                    }
                }
                if (has_tail) s += ::expf(tail_v - rm);
                s = warp_allsum_f32(s);
                if (lane == 0) s_buf[wid] = s;
                __syncthreads();
                if (wid == 0) {
                    float bs = (lane < 8) ? s_buf[lane] : 0.0f;
                    bs = warp_allsum_f32(bs);
                    if (lane == 0) {
                        float log_s = (bs == 0.0f) ? CUDART_NAN_F : ::logf(bs);
                        float out_m = isnan(log_s) ? CUDART_NAN_F : rm;
                        float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
                        float xt = load_elem_f32<DTYPE>(xp, base + t);
                        float lv = (w == 0.0f) ? 0.0f : (log_s - (xt - out_m)) * w;
                        if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = lv;
                        else store_elem_f32<DTYPE>(loss_out, row, lv);
                        if (rw_p) rw_p[row] = w;
                        if (saved_buf) {
                            saved_buf[row] = out_m;
                            saved_buf[N + row] = log_s;
                            saved_buf[2 * N + row] = w;
                        }
                    }
                }
            } else if (tid == 0) {
                float w = wp ? load_elem_f32<DTYPE>(wp, t) : 1.0f;
                float lv = (w == 0.0f) ? 0.0f : CUDART_NAN_F;
                if constexpr (WRITE_F32) static_cast<float*>(loss_out)[row] = lv;
                else store_elem_f32<DTYPE>(loss_out, row, lv);
                if (rw_p) rw_p[row] = w;
                if (saved_buf) {
                    saved_buf[row] = CUDART_NAN_F;
                    saved_buf[N + row] = CUDART_NAN_F;
                    saved_buf[2 * N + row] = w;
                }
            }
        }
        if (row + gridDim.x < N) __syncthreads();
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_ce_fused_reduce_t(
    const float* __restrict__ losses, const float* __restrict__ weights,
    void* __restrict__ out_scalar, float* __restrict__ total_w_out,
    int64_t N, int is_mean
) {
    __shared__ float sl[8];
    __shared__ float sw[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float ls = 0.0f, ws = 0.0f;
    for (int64_t i = tid; i < N; i += 256) {
        ls += losses[i];
        ws += weights[i];
    }
    ls = warp_allsum_f32(ls);
    ws = warp_allsum_f32(ws);
    if (lane == 0) { sl[wid] = ls; sw[wid] = ws; }
    __syncthreads();
    if (wid == 0) {
        ls = (lane < 8) ? sl[lane] : 0.0f;
        ws = (lane < 8) ? sw[lane] : 0.0f;
        ls = warp_allsum_f32(ls);
        ws = warp_allsum_f32(ws);
        if (lane == 0) {
            if (total_w_out) total_w_out[0] = ws;
            store_elem_f32<DTYPE>(out_scalar, 0, is_mean ? (ls / ws) : ls);
        }
    }
}

template <int DTYPE, int DOUT_DT, typename TType, int WARP_MODE, int THREADS = 256>
__global__ __launch_bounds__(THREADS) void k_ce_fused_bwd(
    const void* __restrict__ xp, const TType* __restrict__ tp,
    const float* __restrict__ saved_buf, const void* __restrict__ dout,
    void* __restrict__ dxp, int64_t N, int64_t C, int red_mode
) {
    const int lane_or_tid = WARP_MODE ? (threadIdx.x & 31) : threadIdx.x;
    const int stride = WARP_MODE ? 32 : THREADS;
    const int64_t row_start = WARP_MODE ? (static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5))
                                        : static_cast<int64_t>(blockIdx.x);
    const int64_t row_step = WARP_MODE ? (static_cast<int64_t>(gridDim.x) * 8)
                                       : static_cast<int64_t>(gridDim.x);

    const float global_dl = (red_mode == 0) ? 0.0f : (
        (red_mode == 2) ? (load_elem_f32<DOUT_DT>(dout, 0) / saved_buf[3 * N])
                        : load_elem_f32<DOUT_DT>(dout, 0));

    for (int64_t row = row_start; row < N; row += row_step) {
        const float rw = saved_buf[2 * N + row];
        const int64_t base = row * C;
        if (rw == 0.0f) {
            if constexpr (DTYPE == 0) {
                float* rdx = static_cast<float*>(dxp) + base;
                if (is_aligned16(rdx)) {
                    int64_t c4 = C >> 2;
                    float4* rdx4 = reinterpret_cast<float4*>(rdx);
                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int64_t i = lane_or_tid; i < c4; i += stride) rdx4[i] = z4;
                    for (int64_t c = (c4 << 2) + lane_or_tid; c < C; c += stride) rdx[c] = 0.0f;
                } else {
                    for (int64_t c = lane_or_tid; c < C; c += stride) rdx[c] = 0.0f;
                }
            } else {
                uint16_t* rdx = static_cast<uint16_t*>(dxp) + base;
                if (is_aligned16(rdx)) {
                    int64_t c8 = C >> 3;
                    uint4* rdx8 = reinterpret_cast<uint4*>(rdx);
                    const uint4 z8 = make_uint4(0u, 0u, 0u, 0u);
                    for (int64_t i = lane_or_tid; i < c8; i += stride) rdx8[i] = z8;
                    for (int64_t c = (c8 << 3) + lane_or_tid; c < C; c += stride) rdx[c] = 0u;
                } else {
                    for (int64_t c = lane_or_tid; c < C; c += stride) rdx[c] = 0u;
                }
            }
            continue;
        }
        const float scale = ((red_mode == 0) ? load_elem_f32<DOUT_DT>(dout, row) : global_dl) * rw;
        const float m = saved_buf[row];
        const float log_s = saved_buf[N + row];
        const int64_t t = static_cast<int64_t>(tp[row]);

        if constexpr (DTYPE == 0) {
            const float* rx = static_cast<const float*>(xp) + base;
            float* rdx = static_cast<float*>(dxp) + base;
            if (is_aligned16(rx) && is_aligned16(rdx)) {
                int64_t c4 = C >> 2;
                const float4* rx4 = reinterpret_cast<const float4*>(rx);
                float4* rdx4 = reinterpret_cast<float4*>(rdx);
                for (int64_t i = lane_or_tid; i < c4; i += stride) {
                    float4 v = rx4[i];
                    float p0 = ::expf((v.x - m) - log_s);
                    float p1 = ::expf((v.y - m) - log_s);
                    float p2 = ::expf((v.z - m) - log_s);
                    float p3 = ::expf((v.w - m) - log_s);
                    int64_t c0 = i << 2;
                    if (t >= c0 && t < c0 + 4) {
                        int k = static_cast<int>(t - c0);
                        if (k == 0) p0 -= 1.0f;
                        else if (k == 1) p1 -= 1.0f;
                        else if (k == 2) p2 -= 1.0f;
                        else p3 -= 1.0f;
                    }
                    rdx4[i] = make_float4(p0 * scale, p1 * scale, p2 * scale, p3 * scale);
                }
                for (int64_t c = (c4 << 2) + lane_or_tid; c < C; c += stride) {
                    float p = ::expf((rx[c] - m) - log_s);
                    if (c == t) p -= 1.0f;
                    rdx[c] = p * scale;
                }
            } else {
                for (int64_t c = lane_or_tid; c < C; c += stride) {
                    float p = ::expf((rx[c] - m) - log_s);
                    if (c == t) p -= 1.0f;
                    rdx[c] = p * scale;
                }
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint16_t* rx = static_cast<const uint16_t*>(xp) + base;
            uint16_t* rdx = static_cast<uint16_t*>(dxp) + base;
            if (is_aligned16(rx) && is_aligned16(rdx)) {
                int64_t c8 = C >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                uint4* rdx8 = reinterpret_cast<uint4*>(rdx);
                for (int64_t i = lane_or_tid; i < c8; i += stride) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                    unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                    unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                    unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                    f0 = ::expf((f0 - m) - log_s); f1 = ::expf((f1 - m) - log_s);
                    f2 = ::expf((f2 - m) - log_s); f3 = ::expf((f3 - m) - log_s);
                    f4 = ::expf((f4 - m) - log_s); f5 = ::expf((f5 - m) - log_s);
                    f6 = ::expf((f6 - m) - log_s); f7 = ::expf((f7 - m) - log_s);
                    int64_t c0 = i << 3;
                    if (t >= c0 && t < c0 + 8) {
                        int k = static_cast<int>(t - c0);
                        if (k == 0) f0 -= 1.0f;
                        else if (k == 1) f1 -= 1.0f;
                        else if (k == 2) f2 -= 1.0f;
                        else if (k == 3) f3 -= 1.0f;
                        else if (k == 4) f4 -= 1.0f;
                        else if (k == 5) f5 -= 1.0f;
                        else if (k == 6) f6 -= 1.0f;
                        else f7 -= 1.0f;
                    }
                    uint4 o;
                    o.x = pack_pair_16f<IS_BF16>(f0 * scale, f1 * scale);
                    o.y = pack_pair_16f<IS_BF16>(f2 * scale, f3 * scale);
                    o.z = pack_pair_16f<IS_BF16>(f4 * scale, f5 * scale);
                    o.w = pack_pair_16f<IS_BF16>(f6 * scale, f7 * scale);
                    rdx8[i] = o;
                }
                for (int64_t c = (c8 << 3) + lane_or_tid; c < C; c += stride) {
                    float p = ::expf((load_elem_f32<DTYPE>(xp, base + c) - m) - log_s);
                    if (c == t) p -= 1.0f;
                    store_elem_f32<DTYPE>(dxp, base + c, p * scale);
                }
            } else {
                for (int64_t c = lane_or_tid; c < C; c += stride) {
                    float p = ::expf((load_elem_f32<DTYPE>(xp, base + c) - m) - log_s);
                    if (c == t) p -= 1.0f;
                    store_elem_f32<DTYPE>(dxp, base + c, p * scale);
                }
            }
        }
    }
}

template <int DTYPE, typename TType, int WRITE_F32>
static void launch_ce_fused_fwd_one(
    const void* x, const TType* target, const void* weight, void* loss_dst,
    float* saved_buf, float* rw_dst, int64_t N, int64_t C,
    int has_ignore, int64_t ignore_idx, IndexFault* fault
) {
    constexpr int VSIZE = (DTYPE == 0) ? 4 : 8;
    const bool row_aligned16 = is_aligned16(x) && (((C * (DTYPE == 0 ? 4 : 2)) & 15) == 0);
    const int64_t c_vec = C / VSIZE;
    const int64_t warp_lim = (DTYPE == 0) ? 512 : 1024;
    const int64_t blk_reg_lim = (DTYPE == 0) ? 4096 : 8192;
    cudaStream_t stream = fast_ops_stream();

    if (row_aligned16 && C <= warp_lim && N >= 4) {
        const int blocks = static_cast<int>(std::min<int64_t>((N + 7) / 8, 65535));
        if (c_vec <= 32) {
            k_ce_fused_fwd_warp_reg<DTYPE, TType, WRITE_F32, 1><<<blocks, 256, 0, stream>>>(
                x, target, weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
        } else if (c_vec <= 64) {
            k_ce_fused_fwd_warp_reg<DTYPE, TType, WRITE_F32, 2><<<blocks, 256, 0, stream>>>(
                x, target, weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
        } else {
            k_ce_fused_fwd_warp_reg<DTYPE, TType, WRITE_F32, 4><<<blocks, 256, 0, stream>>>(
                x, target, weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
        }
        return;
    }
    if (row_aligned16 && C <= blk_reg_lim) {
        const int blocks = static_cast<int>(std::min<int64_t>(N, 65535));
        if (c_vec <= 256) {
            k_ce_fused_fwd_block_reg<DTYPE, TType, WRITE_F32, 1><<<blocks, 256, 0, stream>>>(
                x, target, weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
        } else if (c_vec <= 512) {
            k_ce_fused_fwd_block_reg<DTYPE, TType, WRITE_F32, 2><<<blocks, 256, 0, stream>>>(
                x, target, weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
        } else {
            k_ce_fused_fwd_block_reg<DTYPE, TType, WRITE_F32, 4><<<blocks, 256, 0, stream>>>(
                x, target, weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
        }
        return;
    }
    const bool use_warp = (C <= 512 && N >= 4);
    const int blocks = use_warp
        ? static_cast<int>(std::min<int64_t>((N + 7) / 8, 65535))
        : static_cast<int>(std::min<int64_t>(N, 65535));
    if (use_warp) {
        k_ce_fused_fwd_warp<DTYPE, TType, WRITE_F32><<<blocks, 256, 0, stream>>>(
            x, target, weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
    } else if (C >= 4096) {
        k_ce_fused_fwd_block<DTYPE, TType, WRITE_F32, 512><<<blocks, 512, 0, stream>>>(
            x, target, weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
    } else {
        k_ce_fused_fwd_block<DTYPE, TType, WRITE_F32, 256><<<blocks, 256, 0, stream>>>(
            x, target, weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
    }
}

template <int DTYPE>
static void dispatch_ce_fused_fwd(
    const void* x, const void* target, int target_is_i64,
    const void* weight, void* out,
    float* saved_buf, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx,
    int red_mode, int out_f32, IndexFault* fault
) {
    void* loss_dst = (red_mode == 0) ? out : static_cast<void*>(temp_losses);
    float* rw_dst = (red_mode == 0) ? nullptr : temp_weights;
    if (red_mode == 0 && !out_f32) {
        if (target_is_i64) launch_ce_fused_fwd_one<DTYPE, int64_t, 0>(x, static_cast<const int64_t*>(target), weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
        else               launch_ce_fused_fwd_one<DTYPE, int32_t, 0>(x, static_cast<const int32_t*>(target), weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
    } else {
        if (target_is_i64) launch_ce_fused_fwd_one<DTYPE, int64_t, 1>(x, static_cast<const int64_t*>(target), weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
        else               launch_ce_fused_fwd_one<DTYPE, int32_t, 1>(x, static_cast<const int32_t*>(target), weight, loss_dst, saved_buf, rw_dst, N, C, has_ignore, ignore_idx, fault);
    }
    if (red_mode != 0) {
        float* total_w_dst = saved_buf ? (saved_buf + 3 * N) : nullptr;
        const float* reduce_w_src = saved_buf ? (saved_buf + 2 * N) : temp_weights;
        if (out_f32) {
            k_ce_fused_reduce_t<0><<<1, 256, 0, fast_ops_stream()>>>(
                temp_losses, reduce_w_src, out, total_w_dst, N, red_mode == 2 ? 1 : 0);
        } else {
            k_ce_fused_reduce_t<DTYPE><<<1, 256, 0, fast_ops_stream()>>>(
                temp_losses, reduce_w_src, out, total_w_dst, N, red_mode == 2 ? 1 : 0);
        }
    }
}

template <int DTYPE, int DOUT_DT>
static void dispatch_ce_fused_bwd_dt(
    const void* x, const void* target, int target_is_i64,
    const float* saved_buf, const void* dout, void* dx,
    int64_t N, int64_t C, int red_mode
) {
    const bool use_warp = (C <= 512 && N >= 4);
    const int blocks = use_warp
        ? static_cast<int>(std::min<int64_t>((N + 7) / 8, 65535))
        : static_cast<int>(std::min<int64_t>(N, 65535));
    if (use_warp) {
        if (target_is_i64) k_ce_fused_bwd<DTYPE, DOUT_DT, int64_t, 1, 256><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int64_t*>(target), saved_buf, dout, dx, N, C, red_mode);
        else               k_ce_fused_bwd<DTYPE, DOUT_DT, int32_t, 1, 256><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int32_t*>(target), saved_buf, dout, dx, N, C, red_mode);
    } else if (C >= 4096) {
        if (target_is_i64) k_ce_fused_bwd<DTYPE, DOUT_DT, int64_t, 0, 512><<<blocks, 512, 0, fast_ops_stream()>>>(x, static_cast<const int64_t*>(target), saved_buf, dout, dx, N, C, red_mode);
        else               k_ce_fused_bwd<DTYPE, DOUT_DT, int32_t, 0, 512><<<blocks, 512, 0, fast_ops_stream()>>>(x, static_cast<const int32_t*>(target), saved_buf, dout, dx, N, C, red_mode);
    } else {
        if (target_is_i64) k_ce_fused_bwd<DTYPE, DOUT_DT, int64_t, 0, 256><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int64_t*>(target), saved_buf, dout, dx, N, C, red_mode);
        else               k_ce_fused_bwd<DTYPE, DOUT_DT, int32_t, 0, 256><<<blocks, 256, 0, fast_ops_stream()>>>(x, static_cast<const int32_t*>(target), saved_buf, dout, dx, N, C, red_mode);
    }
}

template <int DTYPE>
static void dispatch_ce_fused_bwd(
    const void* x, const void* target, int target_is_i64,
    const float* saved_buf, const void* dout, int dout_dtype_id,
    void* dx, int64_t N, int64_t C, int red_mode
) {
    if (dout_dtype_id == 0)      dispatch_ce_fused_bwd_dt<DTYPE, 0>(x, target, target_is_i64, saved_buf, dout, dx, N, C, red_mode);
    else if (dout_dtype_id == 1) dispatch_ce_fused_bwd_dt<DTYPE, 1>(x, target, target_is_i64, saved_buf, dout, dx, N, C, red_mode);
    else if (dout_dtype_id == 2) dispatch_ce_fused_bwd_dt<DTYPE, 2>(x, target, target_is_i64, saved_buf, dout, dx, N, C, red_mode);
}

} // namespace

void cuda_fast_cross_entropy_fused_fwd(
    const void* x, const void* target, int target_is_i64,
    const void* weight, void* out,
    float* saved_buf, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx,
    int red_mode, int dtype_id, int out_f32, IndexFault* fault
) {
    if (N <= 0 || C <= 0) return;
    if (dtype_id == 0)      dispatch_ce_fused_fwd<0>(x, target, target_is_i64, weight, out, saved_buf, temp_losses, temp_weights, N, C, has_ignore, ignore_idx, red_mode, 1, fault);
    else if (dtype_id == 1) dispatch_ce_fused_fwd<1>(x, target, target_is_i64, weight, out, saved_buf, temp_losses, temp_weights, N, C, has_ignore, ignore_idx, red_mode, out_f32, fault);
    else if (dtype_id == 2) dispatch_ce_fused_fwd<2>(x, target, target_is_i64, weight, out, saved_buf, temp_losses, temp_weights, N, C, has_ignore, ignore_idx, red_mode, out_f32, fault);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cross_entropy_fused_bwd(
    const void* x, const void* target, int target_is_i64,
    const float* saved_buf, const void* dout, int dout_dtype_id,
    void* dx, int64_t N, int64_t C, int red_mode, int dtype_id
) {
    if (N <= 0 || C <= 0) return;
    if (dtype_id == 0)      dispatch_ce_fused_bwd<0>(x, target, target_is_i64, saved_buf, dout, dout_dtype_id, dx, N, C, red_mode);
    else if (dtype_id == 1) dispatch_ce_fused_bwd<1>(x, target, target_is_i64, saved_buf, dout, dout_dtype_id, dx, N, C, red_mode);
    else if (dtype_id == 2) dispatch_ce_fused_bwd<2>(x, target, target_is_i64, saved_buf, dout, dout_dtype_id, dx, N, C, red_mode);
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
