// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled CUDA GEMV, tiny-dim matmul/BMM, row-product, and SDPA decode kernels.
#include <atomic>
#include <mutex>
#include <new>
#include "common.cuh"
#include "cublas_row_product.h"
#include "mem/allocator.h"
#include "runtime/backend_streams.h"

namespace jittor {
using namespace fast_ops_detail;

bool cuda_fast_row_product_f32(
        const float* input, const float* weight, float* output,
        int64_t inner, int64_t columns, int64_t batches) {
    return batches == 1
        ? row_product::launch<float>(input, weight, nullptr, output, inner, columns)
        : row_product::launch<float, false, true>(
            input, weight, nullptr, output, inner, columns, batches);
}

bool cuda_fast_row_product_f32_supports(
        const float* input, const float* weight, int64_t inner, int64_t columns) {
    return row_product::supports(input, weight, inner, columns, 1);
}

namespace {

template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int M_CONST, int WARPS_PER_BLOCK>
__global__ void k_gemv_16f(
    const int4* __restrict__ a,
    const int4* __restrict__ b,
    const void* __restrict__ bias,
    void* __restrict__ c,
    int64_t N,
    int64_t K8
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int4* b_row = b + row * K8;
    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    #pragma unroll 4
    for (int64_t idx = lane; idx < K8; idx += 32) {
        int4 bv = __ldcs(b_row + idx);
        float b0, b1, b2, b3, b4, b5, b6, b7;
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.x), b0, b1);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.y), b2, b3);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.z), b4, b5);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.w), b6, b7);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            int4 av = __ldg(a + static_cast<int64_t>(m) * K8 + idx);
            float a0, a1, a2, a3, a4, a5, a6, a7;
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.x), a0, a1);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.y), a2, a3);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.z), a4, a5);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.w), a6, a7);
            acc[m] = ::fmaf(a0, b0, acc[m]);
            acc[m] = ::fmaf(a1, b1, acc[m]);
            acc[m] = ::fmaf(a2, b2, acc[m]);
            acc[m] = ::fmaf(a3, b3, acc[m]);
            acc[m] = ::fmaf(a4, b4, acc[m]);
            acc[m] = ::fmaf(a5, b5, acc[m]);
            acc[m] = ::fmaf(a6, b6, acc[m]);
            acc[m] = ::fmaf(a7, b7, acc[m]);
        }
    }

    float b_val = 0.0f;
    if constexpr (HAS_BIAS) {
        if (lane == 0) {
            uint16_t raw = __ldg(static_cast<const uint16_t*>(bias) + row);
            b_val = IS_BF16 ? bf16_bits_to_f32(raw) : fp16_bits_to_f32(raw);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffU, v, off);
        }
        if (lane == 0) {
            if constexpr (HAS_BIAS) v += b_val;
            int64_t out_idx = static_cast<int64_t>(m) * N + row;
            if constexpr (OUT_F32) {
                static_cast<float*>(c)[out_idx] = v;
            } else if constexpr (IS_BF16) {
                static_cast<uint16_t*>(c)[out_idx] = f32_to_bf16_bits(v);
            } else {
                static_cast<uint16_t*>(c)[out_idx] = f32_to_fp16_bits(v);
            }
        }
    }
}

// 2-warps-per-row split-K GEMV for M=1 with medium N (e.g. 1024..4096) and K >= 1024:
// increases SM occupancy and hides DRAM latency on wide GPUs (e.g. 128-SM sm_89).
template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int ROWS_PER_BLOCK>
__global__ void k_gemv_16f_m1_2w(
    const int4* __restrict__ a,
    const int4* __restrict__ b,
    const void* __restrict__ bias,
    void* __restrict__ c,
    int64_t N,
    int64_t K8
) {
    __shared__ float smem[ROWS_PER_BLOCK][2];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_row = warp_id >> 1;
    const int sub_warp = warp_id & 1;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK + local_row;

    float acc = 0.0f;
    if (row < N) {
        const int4* b_row = b + row * K8;
        #pragma unroll 4
        for (int64_t idx = sub_warp * 32 + lane; idx < K8; idx += 64) {
            int4 bv = __ldg(b_row + idx);
            int4 av = __ldg(a + idx);
            float b0, b1, b2, b3, b4, b5, b6, b7;
            float a0, a1, a2, a3, a4, a5, a6, a7;
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.x), b0, b1);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.y), b2, b3);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.z), b4, b5);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.w), b6, b7);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.x), a0, a1);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.y), a2, a3);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.z), a4, a5);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.w), a6, a7);
            acc = ::fmaf(a0, b0, acc);
            acc = ::fmaf(a1, b1, acc);
            acc = ::fmaf(a2, b2, acc);
            acc = ::fmaf(a3, b3, acc);
            acc = ::fmaf(a4, b4, acc);
            acc = ::fmaf(a5, b5, acc);
            acc = ::fmaf(a6, b6, acc);
            acc = ::fmaf(a7, b7, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffU, acc, off);
        }
        if (lane == 0) smem[local_row][sub_warp] = acc;
    }
    __syncthreads();
    if (row < N && sub_warp == 0 && lane == 0) {
        float v = smem[local_row][0] + smem[local_row][1];
        if constexpr (HAS_BIAS) {
            uint16_t raw = __ldg(static_cast<const uint16_t*>(bias) + row);
            v += IS_BF16 ? bf16_bits_to_f32(raw) : fp16_bits_to_f32(raw);
        }
        if constexpr (OUT_F32) {
            static_cast<float*>(c)[row] = v;
        } else if constexpr (IS_BF16) {
            static_cast<uint16_t*>(c)[row] = f32_to_bf16_bits(v);
        } else {
            static_cast<uint16_t*>(c)[row] = f32_to_fp16_bits(v);
        }
    }
}

// Multi-warp-per-row streaming-weight (__ldcs) GEMV for M=1..4.
// Each block processes 1 output row with WARPS_PER_ROW warps (128 or 256
// threads) cooperating across K8 with zero inner-loop __syncthreads().
// Streaming weights via __ldcs avoids L1 pollution so activations (__ldg)
// stay L1/L2 resident without dynamic shared memory limits (works for any K).
template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int M_CONST, int WARPS_PER_ROW>
__global__ void k_gemv_16f_mw(
    const int4* __restrict__ a,
    const int4* __restrict__ b,
    const void* __restrict__ bias,
    void* __restrict__ c,
    int64_t N,
    int64_t K8
) {
    __shared__ float s_red[WARPS_PER_ROW * M_CONST];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int4* b_row = b + row * K8;

    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    constexpr int STRIDE = WARPS_PER_ROW * 32;
    #pragma unroll 2
    for (int64_t idx = static_cast<int64_t>(wid) * 32 + lane; idx < K8; idx += STRIDE) {
        int4 bv = __ldcs(b_row + idx);
        float b0, b1, b2, b3, b4, b5, b6, b7;
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.x), b0, b1);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.y), b2, b3);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.z), b4, b5);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.w), b6, b7);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            int4 av = __ldg(a + static_cast<int64_t>(m) * K8 + idx);
            float a0, a1, a2, a3, a4, a5, a6, a7;
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.x), a0, a1);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.y), a2, a3);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.z), a4, a5);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.w), a6, a7);
            acc[m] = ::fmaf(a0, b0, acc[m]);
            acc[m] = ::fmaf(a1, b1, acc[m]);
            acc[m] = ::fmaf(a2, b2, acc[m]);
            acc[m] = ::fmaf(a3, b3, acc[m]);
            acc[m] = ::fmaf(a4, b4, acc[m]);
            acc[m] = ::fmaf(a5, b5, acc[m]);
            acc[m] = ::fmaf(a6, b6, acc[m]);
            acc[m] = ::fmaf(a7, b7, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffU, v, off);
        }
        if (lane == 0) {
            s_red[wid * M_CONST + m] = v;
        }
    }
    __syncthreads();

    if (wid == 0 && lane < M_CONST) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_ROW; ++w) {
            sum += s_red[w * M_CONST + lane];
        }
        if constexpr (HAS_BIAS) {
            uint16_t raw = __ldg(static_cast<const uint16_t*>(bias) + row);
            sum += IS_BF16 ? bf16_bits_to_f32(raw) : fp16_bits_to_f32(raw);
        }
        int64_t out_idx = static_cast<int64_t>(lane) * N + row;
        if constexpr (OUT_F32) {
            static_cast<float*>(c)[out_idx] = sum;
        } else if constexpr (IS_BF16) {
            static_cast<uint16_t*>(c)[out_idx] = f32_to_bf16_bits(sum);
        } else {
            static_cast<uint16_t*>(c)[out_idx] = f32_to_fp16_bits(sum);
        }
    }
}

template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int M_CONST>
void launch_gemv_16f_m(
    const void* a, const void* b, const void* bias, void* c,
    int64_t N, int64_t K8, cudaStream_t stream
) {
    if (N >= 1024 && K8 >= 256) {
        k_gemv_16f_mw<IS_BF16, OUT_F32, HAS_BIAS, M_CONST, 8><<<static_cast<int>(N), 256, 0, stream>>>(
            static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c, N, K8);
    } else if (N >= 1024 && K8 >= 128) {
        k_gemv_16f_mw<IS_BF16, OUT_F32, HAS_BIAS, M_CONST, 4><<<static_cast<int>(N), 128, 0, stream>>>(
            static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c, N, K8);
    } else if (M_CONST == 1 && N <= 2048 && K8 >= 256) {
        constexpr int R = 2;
        int blocks = static_cast<int>((N + R - 1) / R);
        k_gemv_16f_m1_2w<IS_BF16, OUT_F32, HAS_BIAS, R><<<blocks, R * 64, 0, stream>>>(
            static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c, N, K8);
    } else if (N <= 1024) {
        constexpr int W = 2;
        int blocks = static_cast<int>((N + W - 1) / W);
        k_gemv_16f<IS_BF16, OUT_F32, HAS_BIAS, M_CONST, W><<<blocks, W * 32, 0, stream>>>(
            static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c, N, K8);
    } else {
        constexpr int W = 4;
        int blocks = static_cast<int>((N + W - 1) / W);
        k_gemv_16f<IS_BF16, OUT_F32, HAS_BIAS, M_CONST, W><<<blocks, W * 32, 0, stream>>>(
            static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c, N, K8);
    }
}

template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS>
void launch_gemv_16f_dt(
    const void* a, const void* b, const void* bias, void* c,
    int64_t M, int64_t N, int64_t K8, cudaStream_t stream
) {
    switch (M) {
        case 1: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 1>(a, b, bias, c, N, K8, stream); break;
        case 2: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 2>(a, b, bias, c, N, K8, stream); break;
        case 3: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 3>(a, b, bias, c, N, K8, stream); break;
        case 4: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 4>(a, b, bias, c, N, K8, stream); break;
        default: break;
    }
}

// ---- Precompiled float4 FP32 GEMV (+ optional bias) for M = 1..4 ----

template <bool HAS_BIAS, int M_CONST, int WARPS_PER_BLOCK>
__global__ void k_gemv_f32(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    const float* __restrict__ bias,
    float* __restrict__ c,
    int64_t N,
    int64_t K4
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const float4* b_row = b + row * K4;
    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int64_t idx = lane; idx < K4; idx += 32) {
        float4 bv = __ldg(b_row + idx);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            float4 av = __ldg(a + static_cast<int64_t>(m) * K4 + idx);
            acc[m] = ::fmaf(av.x, bv.x, acc[m]);
            acc[m] = ::fmaf(av.y, bv.y, acc[m]);
            acc[m] = ::fmaf(av.z, bv.z, acc[m]);
            acc[m] = ::fmaf(av.w, bv.w, acc[m]);
        }
    }

    float b_val = 0.0f;
    if constexpr (HAS_BIAS) {
        if (lane == 0) b_val = __ldg(bias + row);
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffU, v, off);
        }
        if (lane == 0) {
            if constexpr (HAS_BIAS) v += b_val;
            c[static_cast<int64_t>(m) * N + row] = v;
        }
    }
}

template <bool HAS_BIAS, int M_CONST>
void launch_gemv_f32_m(
    const float* a, const float* b, const float* bias, float* c,
    int64_t N, int64_t K4, cudaStream_t stream
) {
    if (N <= 2048) {
        constexpr int W = 2;
        int blocks = static_cast<int>((N + W - 1) / W);
        k_gemv_f32<HAS_BIAS, M_CONST, W><<<blocks, W * 32, 0, stream>>>(
            reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), bias, c, N, K4);
    } else {
        constexpr int W = 4;
        int blocks = static_cast<int>((N + W - 1) / W);
        k_gemv_f32<HAS_BIAS, M_CONST, W><<<blocks, W * 32, 0, stream>>>(
            reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), bias, c, N, K4);
    }
}

template <bool HAS_BIAS>
void launch_gemv_f32_b(
    const float* a, const float* b, const float* bias, float* c,
    int64_t M, int64_t N, int64_t K4, cudaStream_t stream
) {
    switch (M) {
        case 1: launch_gemv_f32_m<HAS_BIAS, 1>(a, b, bias, c, N, K4, stream); break;
        case 2: launch_gemv_f32_m<HAS_BIAS, 2>(a, b, bias, c, N, K4, stream); break;
        case 3: launch_gemv_f32_m<HAS_BIAS, 3>(a, b, bias, c, N, K4, stream); break;
        case 4: launch_gemv_f32_m<HAS_BIAS, 4>(a, b, bias, c, N, K4, stream); break;
        default: break;
    }
}

// ---- SDPA Decode (q_len == 1, GQA, optional mask, BF16 / FP16 / FP32) ----

template <int DTYPE_ID>
__device__ __forceinline__ float sdpa_load(const void* ptr, int64_t idx) {
    if constexpr (DTYPE_ID == 0) {
        return __ldg(static_cast<const float*>(ptr) + idx);
    } else if constexpr (DTYPE_ID == 1) {
        return fp16_bits_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
    } else {
        return bf16_bits_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
    }
}

template <int DTYPE_ID>
__device__ __forceinline__ void sdpa_load4(const void* ptr, int64_t base_idx,
                                           float& v0, float& v1, float& v2, float& v3) {
    if constexpr (DTYPE_ID == 0) {
        const float* p = static_cast<const float*>(ptr) + base_idx;
        float4 f = __ldg(reinterpret_cast<const float4*>(p));
        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
    } else if constexpr (DTYPE_ID == 1) {
        const uint16_t* p = static_cast<const uint16_t*>(ptr) + base_idx;
        uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
        unpack_pair_16f<false>(u.x, v0, v1);
        unpack_pair_16f<false>(u.y, v2, v3);
    } else {
        const uint16_t* p = static_cast<const uint16_t*>(ptr) + base_idx;
        uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
        unpack_pair_16f<true>(u.x, v0, v1);
        unpack_pair_16f<true>(u.y, v2, v3);
    }
}

template <int DTYPE_ID>
__device__ __forceinline__ void sdpa_store(void* ptr, int64_t idx, float val) {
    if constexpr (DTYPE_ID == 0) {
        static_cast<float*>(ptr)[idx] = val;
    } else if constexpr (DTYPE_ID == 1) {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_fp16_bits(val);
    } else {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_bits(val);
    }
}

template <int DTYPE_ID>
__device__ __forceinline__ void sdpa_store4(void* ptr, int64_t base_idx,
                                            float v0, float v1, float v2, float v3) {
    if constexpr (DTYPE_ID == 0) {
        float* p = static_cast<float*>(ptr) + base_idx;
        *reinterpret_cast<float4*>(p) = make_float4(v0, v1, v2, v3);
    } else if constexpr (DTYPE_ID == 1) {
        uint16_t* p = static_cast<uint16_t*>(ptr) + base_idx;
        uint32_t p0 = static_cast<uint32_t>(f32_to_fp16_bits(v0)) | (static_cast<uint32_t>(f32_to_fp16_bits(v1)) << 16);
        uint32_t p1 = static_cast<uint32_t>(f32_to_fp16_bits(v2)) | (static_cast<uint32_t>(f32_to_fp16_bits(v3)) << 16);
        *reinterpret_cast<uint2*>(p) = make_uint2(p0, p1);
    } else {
        uint16_t* p = static_cast<uint16_t*>(ptr) + base_idx;
        uint32_t p0 = static_cast<uint32_t>(f32_to_bf16_bits(v0)) | (static_cast<uint32_t>(f32_to_bf16_bits(v1)) << 16);
        uint32_t p1 = static_cast<uint32_t>(f32_to_bf16_bits(v2)) | (static_cast<uint32_t>(f32_to_bf16_bits(v3)) << 16);
        *reinterpret_cast<uint2*>(p) = make_uint2(p0, p1);
    }
}

template <int MASK_KIND>
__device__ __forceinline__ float sdpa_load_mask(const void* mask, int64_t idx) {
    if constexpr (MASK_KIND == 0) {
        return __ldg(static_cast<const float*>(mask) + idx);
    } else if constexpr (MASK_KIND == 1) {
        return fp16_bits_to_f32(__ldg(static_cast<const uint16_t*>(mask) + idx));
    } else if constexpr (MASK_KIND == 2) {
        return bf16_bits_to_f32(__ldg(static_cast<const uint16_t*>(mask) + idx));
    } else if constexpr (MASK_KIND == 3) {
        return __ldg(static_cast<const uint8_t*>(mask) + idx) ? 0.0f : -CUDART_INF_F;
    } else {
        return 0.0f;
    }
}

template <int DTYPE_ID>
__device__ __forceinline__ float sdpa_expf(float x) {
    if constexpr (DTYPE_ID == 0) return ::expf(x);
    else return __expf(x);
}

// Deferred release queue for thread-local SDPA scratch torn down while a
// CUDA graph capture is active (avoiding prohibited sync/cudaFree calls during
// capture) or after a transient operational failure. Heap-allocated with
// process lifetime so thread-exit destructors during shutdown never reference
// a destroyed static container. Nodes are pre-allocated on slot creation so
// ~SdpaSplitScratch() and GC draining defer/requeue with zero heap allocations
// and zero risk of bad_alloc drops.
struct DeferredSdpaScratchNode {
    int dev = -1;
    float* ptr = nullptr;
    cudaEvent_t event = nullptr;
    bool has_pending = false;
    bool needs_device_sync = false;
    DeferredSdpaScratchNode* next = nullptr;
};

struct DeferredSdpaScratchQueue {
    std::mutex mu;
    DeferredSdpaScratchNode* head = nullptr;
    std::atomic<size_t> approx_count{0};
};

static DeferredSdpaScratchQueue& deferred_sdpa_queue() {
    static auto* q = new DeferredSdpaScratchQueue();
    return *q;
}

enum class SdpaReleaseOutcome { Done, RetryLater };

// Release one SDPA split-K scratch slot while preserving ownership across
// retryable operational failures (active capture, non-terminal sync/free error).
static SdpaReleaseOutcome release_sdpa_slot_now(DeferredSdpaScratchNode& e) noexcept {
    if (!e.ptr && !e.event) return SdpaReleaseOutcome::Done;
    PrimaryCtxCleanupScope ctx_scope(e.dev);
    if (!ctx_scope.active) {
        if (is_primary_ctx_confirmed_inactive_or_terminal(e.dev)) {
            e.ptr = nullptr;
            e.event = nullptr;
            e.has_pending = false;
            e.needs_device_sync = false;
            return SdpaReleaseOutcome::Done;
        }
        return SdpaReleaseOutcome::RetryLater;
    }
    if (e.needs_device_sync) {
        if (capture_hold_active.load(std::memory_order_acquire))
            return SdpaReleaseOutcome::RetryLater;
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            cudaGetLastError();
            if (err == cudaErrorCudartUnloading) {
                e.ptr = nullptr;
                e.event = nullptr;
                return SdpaReleaseOutcome::Done;
            }
            return SdpaReleaseOutcome::RetryLater;
        }
        e.needs_device_sync = false;
        e.has_pending = false;
    } else if (e.has_pending) {
        cudaError_t err = cudaSuccess;
        if (e.event) {
            err = cudaEventQuery(e.event);
            if (err == cudaErrorNotReady) {
                err = cudaEventSynchronize(e.event);
            }
        } else {
            if (capture_hold_active.load(std::memory_order_acquire))
                return SdpaReleaseOutcome::RetryLater;
            err = cudaDeviceSynchronize();
        }
        if (err != cudaSuccess) {
            cudaGetLastError();
            if (err == cudaErrorCudartUnloading) {
                e.ptr = nullptr;
                e.event = nullptr;
                return SdpaReleaseOutcome::Done;
            }
            if (capture_hold_active.load(std::memory_order_acquire)) {
                e.needs_device_sync = true;
                return SdpaReleaseOutcome::RetryLater;
            }
            err = cudaDeviceSynchronize();
            if (err != cudaSuccess) {
                cudaGetLastError();
                if (err == cudaErrorCudartUnloading) {
                    e.ptr = nullptr;
                    e.event = nullptr;
                    return SdpaReleaseOutcome::Done;
                }
                e.needs_device_sync = true;
                return SdpaReleaseOutcome::RetryLater;
            }
        }
        e.has_pending = false;
    }
    if (capture_hold_active.load(std::memory_order_acquire))
        return SdpaReleaseOutcome::RetryLater;
    if (e.ptr) {
        cudaError_t free_err = cudaFree(e.ptr);
        if (free_err != cudaSuccess) {
            cudaGetLastError();
            if (free_err == cudaErrorCudartUnloading) {
                e.ptr = nullptr;
                e.event = nullptr;
                return SdpaReleaseOutcome::Done;
            }
            // Operational cudaFree failure: keep ownership for a later retry.
            return SdpaReleaseOutcome::RetryLater;
        }
        e.ptr = nullptr;
    }
    if (e.event) {
        cudaError_t ev_err = cudaEventDestroy(e.event);
        if (ev_err != cudaSuccess) {
            cudaGetLastError();
            if (ev_err != cudaErrorCudartUnloading) {
                return SdpaReleaseOutcome::RetryLater;
            }
        }
        e.event = nullptr;
    }
    return SdpaReleaseOutcome::Done;
}

static void drain_deferred_sdpa_scratch_impl(int target_dev) {
    auto& q = deferred_sdpa_queue();
    if (q.approx_count.load(std::memory_order_acquire) == 0) return;
    if (capture_hold_active.load(std::memory_order_acquire)) return;
    DeferredSdpaScratchNode* batch = nullptr;
    {
        std::unique_lock<std::mutex> lk(q.mu, std::try_to_lock);
        if (!lk.owns_lock() || !q.head) return;
        if (target_dev < 0) {
            batch = q.head;
            q.head = nullptr;
            q.approx_count.store(0, std::memory_order_release);
        } else {
            // Opportunistic acquisition drain only touches `target_dev`.
            DeferredSdpaScratchNode** cur = &q.head;
            size_t taken = 0;
            while (*cur) {
                if ((*cur)->dev == target_dev) {
                    DeferredSdpaScratchNode* hit = *cur;
                    *cur = hit->next;
                    hit->next = batch;
                    batch = hit;
                    ++taken;
                } else {
                    cur = &((*cur)->next);
                }
            }
            if (taken > 0) {
                q.approx_count.fetch_sub(taken, std::memory_order_release);
            }
        }
    }
    if (!batch) return;
    DeferredSdpaScratchNode* requeue_head = nullptr;
    DeferredSdpaScratchNode* requeue_tail = nullptr;
    size_t requeue_count = 0;
    while (batch) {
        DeferredSdpaScratchNode* node = batch;
        batch = node->next;
        node->next = nullptr;
        if (release_sdpa_slot_now(*node) == SdpaReleaseOutcome::RetryLater) {
            node->next = requeue_head;
            requeue_head = node;
            if (!requeue_tail) requeue_tail = node;
            ++requeue_count;
        } else {
            delete node;
        }
    }
    if (requeue_head) {
        std::lock_guard<std::mutex> lk(q.mu);
        requeue_tail->next = q.head;
        q.head = requeue_head;
        q.approx_count.fetch_add(requeue_count, std::memory_order_release);
    }
}

static void drain_deferred_sdpa_scratch() {
    drain_deferred_sdpa_scratch_impl(-1);
}

static void ensure_sdpa_deferred_gc_hook() {
    static std::once_flag once;
    std::call_once(once, []() {
        // Eagerly construct the queue and resolve driver symbols before any
        // thread owns a scratch slot so ~SdpaSplitScratch() noexcept never
        // allocates or runs lazy initialization.
        (void)deferred_sdpa_queue();
        ensure_cuda_driver_api_loaded();
        register_pinned_gc_hook(&drain_deferred_sdpa_scratch);
    });
}

// Per-thread, per-device persistent scratch for FlashDecoding split-K partial
// reductions (130 floats per split: [m, l, o[128]]). Disabled during CUDA Graph
// capture (which uses the self-contained non-split kernel) so thread-exit RAII
// teardown can always reclaim VRAM without dangling pointers or replay aliasing.
struct SdpaSplitScratch {
    static constexpr int kMaxDevices = 16;
    static constexpr size_t kScratchBytes = 2u * 1024u * 1024u; // 2 MB (~4000 partials)
    DeferredSdpaScratchNode* slots[kMaxDevices] = {};
    uint64_t last_stream_tags[kMaxDevices] = {};

    SdpaSplitScratch() = default;
    SdpaSplitScratch(const SdpaSplitScratch&) = delete;
    SdpaSplitScratch& operator=(const SdpaSplitScratch&) = delete;

    ~SdpaSplitScratch() noexcept {
        for (int dev = 0; dev < kMaxDevices; ++dev) {
            DeferredSdpaScratchNode* node = slots[dev];
            if (!node) continue;
            slots[dev] = nullptr;
            last_stream_tags[dev] = 0;
            if (!node->ptr && !node->event) {
                delete node;
                continue;
            }
            bool defer = capture_hold_active.load(std::memory_order_acquire);
            if (!defer) {
                defer = (release_sdpa_slot_now(*node) == SdpaReleaseOutcome::RetryLater);
            }
            if (defer && (node->ptr || node->event)) {
                auto& q = deferred_sdpa_queue();
                std::lock_guard<std::mutex> lk(q.mu);
                node->next = q.head;
                q.head = node;
                q.approx_count.fetch_add(1, std::memory_order_release);
            } else {
                delete node;
            }
        }
    }

    float* acquire(size_t needed_bytes, cudaStream_t stream, int& out_dev) {
        out_dev = -1;
        if (needed_bytes > kScratchBytes)
            return nullptr;
        // Never use thread-local scratch during CUDA Graph capture (falls back to
        // the self-contained non-split kernel) so captured graphs cannot bake in a
        // raw pointer that thread exit later frees or another caller aliases.
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess
                || cap_status != cudaStreamCaptureStatusNone) {
            cudaGetLastError();
            return nullptr;
        }
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
            cudaGetLastError();
            return nullptr;
        }
        ensure_sdpa_deferred_gc_hook();
        drain_deferred_sdpa_scratch_impl(dev);
        DeferredSdpaScratchNode* node = slots[dev];
        if (!node) {
            node = new (std::nothrow) DeferredSdpaScratchNode();
            if (!node) return nullptr;
            node->dev = dev;
            slots[dev] = node;
        }
        if (!node->ptr) {
            if (cudaMalloc(&node->ptr, kScratchBytes) != cudaSuccess) {
                cudaGetLastError();
                node->ptr = nullptr;
                return nullptr;
            }
        }
        if (node->needs_device_sync) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            node->needs_device_sync = false;
            node->has_pending = false;
            last_stream_tags[dev] = 0;
        }
        // Pre-create completion event before launching split-K kernels.
        if (!node->event) {
            if (cudaEventCreateWithFlags(&node->event, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                node->event = nullptr;
            }
        }
        if (node->has_pending) {
            constexpr uint64_t kScratchStreamMulti = ~uint64_t(0);
            const uint64_t cur_tag = cuda_active_compute_stream_tag(dev);
            const bool same_stream = (cur_tag != kScratchStreamMulti && cur_tag == last_stream_tags[dev]);
            if (!same_stream) {
                if (node->event) {
                    if (cudaStreamWaitEvent(stream, node->event, 0) != cudaSuccess) {
                        cudaGetLastError();
                        if (cudaDeviceSynchronize() != cudaSuccess) {
                            cudaGetLastError();
                            node->needs_device_sync = true;
                            return nullptr;
                        }
                        node->has_pending = false;
                        last_stream_tags[dev] = 0;
                    }
                } else {
                    if (cudaDeviceSynchronize() != cudaSuccess) {
                        cudaGetLastError();
                        node->needs_device_sync = true;
                        return nullptr;
                    }
                    node->has_pending = false;
                    last_stream_tags[dev] = 0;
                }
            }
        }
        out_dev = dev;
        return node->ptr;
    }

    void record_done(int dev, cudaStream_t stream) {
        if (dev < 0 || dev >= kMaxDevices) return;
        DeferredSdpaScratchNode* node = slots[dev];
        if (!node) return;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
        if (cap_err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
            return;
        }
        if (cap_err != cudaSuccess) {
            cudaGetLastError();
            node->has_pending = false;
            last_stream_tags[dev] = 0;
            node->needs_device_sync = true;
            return;
        }
        if (!node->event) {
            if (cudaEventCreateWithFlags(&node->event, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                node->event = nullptr;
            }
        }
        if (node->event && cudaEventRecord(node->event, stream) == cudaSuccess) {
            last_stream_tags[dev] = cuda_active_compute_stream_tag(dev);
            node->has_pending = true;
            return;
        }
        // Fail closed: synchronize `stream` immediately or require device sync
        // on the next borrow rather than retaining a stale completion event.
        cudaGetLastError();
        node->has_pending = false;
        last_stream_tags[dev] = 0;
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            cudaGetLastError();
            node->needs_device_sync = true;
        }
    }
};

static inline SdpaSplitScratch& get_sdpa_split_scratch() {
    thread_local SdpaSplitScratch scratch;
    return scratch;
}

template <int DTYPE_ID, int MASK_KIND>
__global__ void k_sdpa_decode_d128(
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const void* __restrict__ mask,
    void* __restrict__ out,
    int64_t total_bh, int64_t Hq, int64_t group_size, int64_t S,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_off = lane * 4;
    __shared__ float sm_m[NUM_WARPS];
    __shared__ float sm_l[NUM_WARPS];
    __shared__ float sm_acc[NUM_WARPS * 128];

    for (int64_t bh_idx = static_cast<int64_t>(blockIdx.x); bh_idx < total_bh; bh_idx += gridDim.x) {
        const int64_t b = bh_idx / Hq;
        const int64_t hq = bh_idx - b * Hq;
        const int64_t hkv = hq / group_size;

        const int64_t q_base = b * q_sb + hq * q_sh + d_off;
        float q0, q1, q2, q3;
        sdpa_load4<DTYPE_ID>(q, q_base, q0, q1, q2, q3);
        q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;

        const int64_t k_head = b * k_sb + hkv * k_sh + d_off;
        const int64_t v_head = b * v_sb + hkv * v_sh + d_off;
        const int64_t m_head = b * m_sb + hq * m_sh;

        float m_w = -CUDART_INF_F;
        float l_w = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int64_t s = warp_id; s < S; s += NUM_WARPS) {
            float mv = 0.0f;
            if constexpr (MASK_KIND >= 0) {
                mv = sdpa_load_mask<MASK_KIND>(mask, m_head + s * m_ss);
                if (::isinf(mv) && mv < 0.0f) continue;
            }
            float k0, k1, k2, k3;
            float v0, v1, v2, v3;
            sdpa_load4<DTYPE_ID>(k, k_head + s * k_ss, k0, k1, k2, k3);
            sdpa_load4<DTYPE_ID>(v, v_head + s * v_ss, v0, v1, v2, v3);
            float dot = ::fmaf(q0, k0, ::fmaf(q1, k1, ::fmaf(q2, k2, q3 * k3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffU, dot, off);
            }
            if constexpr (MASK_KIND >= 0) {
                dot += mv;
            }
            float m_new = ::fmaxf(m_w, dot);
            float alpha = (m_w == -CUDART_INF_F) ? 0.0f : sdpa_expf<DTYPE_ID>(m_w - m_new);
            float p = (dot == -CUDART_INF_F) ? 0.0f : sdpa_expf<DTYPE_ID>(dot - m_new);
            a0 = ::fmaf(a0, alpha, p * v0);
            a1 = ::fmaf(a1, alpha, p * v1);
            a2 = ::fmaf(a2, alpha, p * v2);
            a3 = ::fmaf(a3, alpha, p * v3);
            l_w = ::fmaf(l_w, alpha, p);
            m_w = m_new;
        }

        if (lane == 0) {
            sm_m[warp_id] = m_w;
            sm_l[warp_id] = l_w;
        }
        float* sw = sm_acc + warp_id * 128 + d_off;
        sw[0] = a0; sw[1] = a1; sw[2] = a2; sw[3] = a3;
        __syncthreads();

        if (warp_id == 0) {
            float m_max = -CUDART_INF_F;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                m_max = ::fmaxf(m_max, sm_m[w]);
            }
            float l_sum = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                float mw = sm_m[w];
                if (mw == -CUDART_INF_F) continue;
                float sc = sdpa_expf<DTYPE_ID>(mw - m_max);
                l_sum += sm_l[w] * sc;
                const float* rw = sm_acc + w * 128 + d_off;
                o0 = ::fmaf(rw[0], sc, o0);
                o1 = ::fmaf(rw[1], sc, o1);
                o2 = ::fmaf(rw[2], sc, o2);
                o3 = ::fmaf(rw[3], sc, o3);
            }
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const int64_t out_base = bh_idx * 128 + d_off;
            sdpa_store4<DTYPE_ID>(out, out_base, o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
        }
        __syncthreads();
    }
}

// FlashDecoding Stage 1: grid = (B * Hq, num_splits), block = 128 (4 warps).
// Saturates wide GPUs when B*Hq is small (e.g. 16 heads on a 128-SM GPU).
template <int DTYPE_ID, int MASK_KIND>
__global__ void k_sdpa_decode_d128_split(
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const void* __restrict__ mask,
    float* __restrict__ scratch,
    int64_t Hq, int64_t group_size, int64_t S, int num_splits,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    float scale
) {
    constexpr int NUM_WARPS = 4;
    const int64_t bh_idx = static_cast<int64_t>(blockIdx.x);
    const int sp = blockIdx.y;
    const int64_t b = bh_idx / Hq;
    const int64_t hq = bh_idx - b * Hq;
    const int64_t hkv = hq / group_size;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_off = lane * 4;

    const int64_t chunk = (S + num_splits - 1) / num_splits;
    const int64_t s_start = static_cast<int64_t>(sp) * chunk;
    const int64_t s_end = (s_start + chunk < S) ? (s_start + chunk) : S;

    const int64_t slot = (static_cast<int64_t>(b) * Hq + hq) * num_splits + sp;
    float* dst = scratch + slot * 130;

    if (s_start >= s_end) {
        if (warp_id == 0 && lane == 0) {
            dst[0] = -CUDART_INF_F;
            dst[1] = 0.0f;
        }
        return;
    }

    const int64_t q_base = b * q_sb + hq * q_sh + d_off;
    float q0, q1, q2, q3;
    sdpa_load4<DTYPE_ID>(q, q_base, q0, q1, q2, q3);
    q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;

    const int64_t k_head = b * k_sb + hkv * k_sh + d_off;
    const int64_t v_head = b * v_sb + hkv * v_sh + d_off;
    const int64_t m_head = b * m_sb + hq * m_sh;

    float m_w = -CUDART_INF_F;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int64_t s = s_start + warp_id; s < s_end; s += NUM_WARPS) {
        float mv = 0.0f;
        if constexpr (MASK_KIND >= 0) {
            mv = sdpa_load_mask<MASK_KIND>(mask, m_head + s * m_ss);
            if (::isinf(mv) && mv < 0.0f) continue;
        }
        float k0, k1, k2, k3;
        float v0, v1, v2, v3;
        sdpa_load4<DTYPE_ID>(k, k_head + s * k_ss, k0, k1, k2, k3);
        sdpa_load4<DTYPE_ID>(v, v_head + s * v_ss, v0, v1, v2, v3);
        float dot = ::fmaf(q0, k0, ::fmaf(q1, k1, ::fmaf(q2, k2, q3 * k3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffU, dot, off);
        }
        if constexpr (MASK_KIND >= 0) {
            dot += mv;
        }
        float m_new = ::fmaxf(m_w, dot);
        float alpha = (m_w == -CUDART_INF_F) ? 0.0f : sdpa_expf<DTYPE_ID>(m_w - m_new);
        float p = (dot == -CUDART_INF_F) ? 0.0f : sdpa_expf<DTYPE_ID>(dot - m_new);
        a0 = ::fmaf(a0, alpha, p * v0);
        a1 = ::fmaf(a1, alpha, p * v1);
        a2 = ::fmaf(a2, alpha, p * v2);
        a3 = ::fmaf(a3, alpha, p * v3);
        l_w = ::fmaf(l_w, alpha, p);
        m_w = m_new;
    }

    __shared__ float sm_m[NUM_WARPS];
    __shared__ float sm_l[NUM_WARPS];
    __shared__ float sm_acc[NUM_WARPS * 128];

    if (lane == 0) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
    float* sw = sm_acc + warp_id * 128 + d_off;
    sw[0] = a0; sw[1] = a1; sw[2] = a2; sw[3] = a3;
    __syncthreads();

    if (warp_id == 0) {
        float m_max = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            m_max = ::fmaxf(m_max, sm_m[w]);
        }
        float l_sum = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (m_max != -CUDART_INF_F) {
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                float mw = sm_m[w];
                if (mw == -CUDART_INF_F) continue;
                float sc = sdpa_expf<DTYPE_ID>(mw - m_max);
                l_sum += sm_l[w] * sc;
                const float* rw = sm_acc + w * 128 + d_off;
                o0 = ::fmaf(rw[0], sc, o0);
                o1 = ::fmaf(rw[1], sc, o1);
                o2 = ::fmaf(rw[2], sc, o2);
                o3 = ::fmaf(rw[3], sc, o3);
            }
        }
        if (lane == 0) {
            dst[0] = m_max;
            dst[1] = l_sum;
        }
        float* od = dst + 2 + d_off;
        od[0] = o0; od[1] = o1; od[2] = o2; od[3] = o3;
    }
}

// FlashDecoding Stage 2: grid = (B * Hq), block = 32 (1 warp per head).
template <int DTYPE_ID>
__global__ void k_sdpa_decode_d128_combine(
    const float* __restrict__ scratch,
    void* __restrict__ out,
    int64_t total_bh, int num_splits
) {
    const int lane = threadIdx.x;
    const int d_off = lane * 4;
    for (int64_t bh_idx = static_cast<int64_t>(blockIdx.x); bh_idx < total_bh; bh_idx += gridDim.x) {
        const int64_t base_slot = bh_idx * num_splits;

        float m_max = -CUDART_INF_F;
        for (int sp = 0; sp < num_splits; ++sp) {
            float mp = scratch[(base_slot + sp) * 130];
            m_max = ::fmaxf(m_max, mp);
        }
        float l_sum = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (m_max != -CUDART_INF_F) {
            for (int sp = 0; sp < num_splits; ++sp) {
                const float* src = scratch + (base_slot + sp) * 130;
                float mp = src[0];
                if (mp == -CUDART_INF_F) continue;
                float sc = sdpa_expf<DTYPE_ID>(mp - m_max);
                l_sum += src[1] * sc;
                const float* op = src + 2 + d_off;
                o0 = ::fmaf(op[0], sc, o0);
                o1 = ::fmaf(op[1], sc, o1);
                o2 = ::fmaf(op[2], sc, o2);
                o3 = ::fmaf(op[3], sc, o3);
            }
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const int64_t out_base = bh_idx * 128 + d_off;
        sdpa_store4<DTYPE_ID>(out, out_base, o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    }
}

template <int DTYPE_ID, int MASK_KIND>
__global__ void k_sdpa_decode_gen(
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const void* __restrict__ mask,
    void* __restrict__ out,
    int64_t total_bh, int64_t Hq, int64_t group_size, int64_t S, int64_t D,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float sm_m[NUM_WARPS];
    __shared__ float sm_l[NUM_WARPS];
    __shared__ float sm_acc[NUM_WARPS * 256];

    for (int64_t bh_idx = static_cast<int64_t>(blockIdx.x); bh_idx < total_bh; bh_idx += gridDim.x) {
        const int64_t b = bh_idx / Hq;
        const int64_t hq = bh_idx - b * Hq;
        const int64_t hkv = hq / group_size;

        const int64_t q_head = b * q_sb + hq * q_sh;
        const int64_t k_head = b * k_sb + hkv * k_sh;
        const int64_t v_head = b * v_sb + hkv * v_sh;
        const int64_t m_head = b * m_sb + hq * m_sh;

        float q_reg[8];
        float a_reg[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            q_reg[i] = (d < D) ? (sdpa_load<DTYPE_ID>(q, q_head + d) * scale) : 0.0f;
            a_reg[i] = 0.0f;
        }

        float m_w = -CUDART_INF_F;
        float l_w = 0.0f;

        for (int64_t s = warp_id; s < S; s += NUM_WARPS) {
            float mv = 0.0f;
            if constexpr (MASK_KIND >= 0) {
                mv = sdpa_load_mask<MASK_KIND>(mask, m_head + s * m_ss);
                if (::isinf(mv) && mv < 0.0f) continue;
            }
            float dot = 0.0f;
            const int64_t ks = k_head + s * k_ss;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                if (d < D) {
                    dot = ::fmaf(q_reg[i], sdpa_load<DTYPE_ID>(k, ks + d), dot);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffU, dot, off);
            }
            if constexpr (MASK_KIND >= 0) {
                dot += mv;
            }
            float m_new = ::fmaxf(m_w, dot);
            float alpha = (m_w == -CUDART_INF_F) ? 0.0f : ::expf(m_w - m_new);
            float p = (dot == -CUDART_INF_F) ? 0.0f : ::expf(dot - m_new);
            const int64_t vs = v_head + s * v_ss;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                if (d < D) {
                    a_reg[i] = ::fmaf(a_reg[i], alpha, p * sdpa_load<DTYPE_ID>(v, vs + d));
                }
            }
            l_w = ::fmaf(l_w, alpha, p);
            m_w = m_new;
        }

        if (lane == 0) {
            sm_m[warp_id] = m_w;
            sm_l[warp_id] = l_w;
        }
        float* sw = sm_acc + warp_id * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < D) sw[d] = a_reg[i];
        }
        __syncthreads();

        if (warp_id == 0) {
            float m_max = -CUDART_INF_F;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                m_max = ::fmaxf(m_max, sm_m[w]);
            }
            float l_sum = 0.0f;
            float w_scale[NUM_WARPS];
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                float mw = sm_m[w];
                float sc = (mw == -CUDART_INF_F) ? 0.0f : ::expf(mw - m_max);
                w_scale[w] = sc;
                l_sum += sm_l[w] * sc;
            }
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const int64_t out_head = bh_idx * D;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                if (d < D) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < NUM_WARPS; ++w) {
                        acc = ::fmaf(sm_acc[w * 256 + d], w_scale[w], acc);
                    }
                    sdpa_store<DTYPE_ID>(out, out_head + d, acc * inv_l);
                }
            }
        }
        __syncthreads();
    }
}

template <int DTYPE_ID, int MASK_KIND>
void launch_sdpa_decode_tm(
    const void* q, const void* k, const void* v,
    const void* mask, void* out,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t S, int64_t D,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    float scale
) {
    int64_t bh = B * Hq;
    constexpr int64_t kMaxGridX = 2147483647LL;
    dim3 grid(static_cast<unsigned int>(bh <= kMaxGridX ? bh : kMaxGridX));
    int64_t group_size = Hq / Hkv;
    constexpr int align_bytes = (DTYPE_ID == 0) ? 16 : 8;
    auto aligned_p = [](const void* p) {
        return (reinterpret_cast<uintptr_t>(p) & (align_bytes - 1)) == 0;
    };
    bool vec128 = (D == 128)
        && aligned_p(q) && aligned_p(k) && aligned_p(v) && aligned_p(out)
        && ((q_sb & 3) == 0) && ((q_sh & 3) == 0)
        && ((k_sb & 3) == 0) && ((k_sh & 3) == 0) && ((k_ss & 3) == 0)
        && ((v_sb & 3) == 0) && ((v_sh & 3) == 0) && ((v_ss & 3) == 0);
    if (vec128) {
        if (S >= 64 && bh <= 64) {
            int splits = static_cast<int>(128 / (bh > 0 ? bh : 1));
            if (splits < 4) splits = 4;
            if (splits > 16) splits = 16;
            int max_s_splits = static_cast<int>((S + 15) / 16);
            if (splits > max_s_splits) splits = max_s_splits;
            if (splits >= 2) {
                size_t need = static_cast<size_t>(bh) * static_cast<size_t>(splits) * 130u * sizeof(float);
                cudaStream_t stream = fast_ops_stream();
                int scratch_dev = -1;
                auto& sdpa_scratch = get_sdpa_split_scratch();
                float* scratch = sdpa_scratch.acquire(need, stream, scratch_dev);
                if (scratch) {
                    dim3 sgrid(static_cast<unsigned int>(bh), static_cast<unsigned int>(splits));
                    k_sdpa_decode_d128_split<DTYPE_ID, MASK_KIND><<<sgrid, 128, 0, stream>>>(
                        q, k, v, mask, scratch, Hq, group_size, S, splits,
                        q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
                        m_sb, m_sh, m_ss, scale);
                    k_sdpa_decode_d128_combine<DTYPE_ID><<<grid, 32, 0, stream>>>(
                        scratch, out, bh, splits);
                    sdpa_scratch.record_done(scratch_dev, stream);
                    return;
                }
            }
        }
        k_sdpa_decode_d128<DTYPE_ID, MASK_KIND><<<grid, 256, 0, fast_ops_stream()>>>(
            q, k, v, mask, out, bh, Hq, group_size, S,
            q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
            m_sb, m_sh, m_ss, scale);
    } else {
        k_sdpa_decode_gen<DTYPE_ID, MASK_KIND><<<grid, 256, 0, fast_ops_stream()>>>(
            q, k, v, mask, out, bh, Hq, group_size, S, D,
            q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
            m_sb, m_sh, m_ss, scale);
    }
}

template <int DTYPE_ID>
void launch_sdpa_decode_dt(
    const void* q, const void* k, const void* v,
    const void* mask, void* out,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t S, int64_t D,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    int mask_dtype_id, float scale
) {
    switch (mask_dtype_id) {
        case -1: launch_sdpa_decode_tm<DTYPE_ID, -1>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, scale); break;
        case 0:  launch_sdpa_decode_tm<DTYPE_ID, 0>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, scale); break;
        case 1:  launch_sdpa_decode_tm<DTYPE_ID, 1>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, scale); break;
        case 2:  launch_sdpa_decode_tm<DTYPE_ID, 2>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, scale); break;
        case 3:  launch_sdpa_decode_tm<DTYPE_ID, 3>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, scale); break;
        default: break;
    }
}


} // namespace

void cuda_fast_gemv_16f_bias(
    const void* a, const void* b, const void* bias, void* c,
    int64_t M, int64_t N, int64_t K,
    int is_bf16, int out_is_f32, void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    cudaStream_t st = stream ? static_cast<cudaStream_t>(stream) : fast_ops_stream();
    int64_t K8 = K >> 3;
    if (bias) {
        if (is_bf16) {
            if (out_is_f32) launch_gemv_16f_dt<true, true, true>(a, b, bias, c, M, N, K8, st);
            else            launch_gemv_16f_dt<true, false, true>(a, b, bias, c, M, N, K8, st);
        } else {
            if (out_is_f32) launch_gemv_16f_dt<false, true, true>(a, b, bias, c, M, N, K8, st);
            else            launch_gemv_16f_dt<false, false, true>(a, b, bias, c, M, N, K8, st);
        }
    } else {
        if (is_bf16) {
            if (out_is_f32) launch_gemv_16f_dt<true, true, false>(a, b, nullptr, c, M, N, K8, st);
            else            launch_gemv_16f_dt<true, false, false>(a, b, nullptr, c, M, N, K8, st);
        } else {
            if (out_is_f32) launch_gemv_16f_dt<false, true, false>(a, b, nullptr, c, M, N, K8, st);
            else            launch_gemv_16f_dt<false, false, false>(a, b, nullptr, c, M, N, K8, st);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_gemv_16f(
    const void* a, const void* b, void* c,
    int64_t M, int64_t N, int64_t K,
    int is_bf16, int out_is_f32, void* stream
) {
    cuda_fast_gemv_16f_bias(a, b, nullptr, c, M, N, K, is_bf16, out_is_f32, stream);
}

void cuda_fast_gemv_f32(
    const float* a, const float* b, const float* bias, float* c,
    int64_t M, int64_t N, int64_t K, void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    cudaStream_t st = stream ? static_cast<cudaStream_t>(stream) : fast_ops_stream();
    int64_t K4 = K >> 2;
    if (bias) launch_gemv_f32_b<true>(a, b, bias, c, M, N, K4, st);
    else      launch_gemv_f32_b<false>(a, b, nullptr, c, M, N, K4, st);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_sdpa_decode(
    const void* q, const void* k, const void* v,
    const void* mask, void* out,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t S, int64_t D,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    int dtype_id, int mask_dtype_id, float scale
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || S <= 0 || D <= 0) return;
    switch (dtype_id) {
        case 0: launch_sdpa_decode_dt<0>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, mask_dtype_id, scale); break;
        case 1: launch_sdpa_decode_dt<1>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, mask_dtype_id, scale); break;
        case 2: launch_sdpa_decode_dt<2>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, mask_dtype_id, scale); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}


// ============================================================================
// Precompiled FP32 tiny-dim matmul & batched matmul fast paths
// ============================================================================
template <int TA, int TB>
__global__ void k_tiny_matmul_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
    int64_t n, int m, int k
) {
    __shared__ float sB[64];
    int mk = m * k;
    for (int idx = threadIdx.x; idx < mk; idx += blockDim.x) {
        int t = idx / k;
        int col = idx - t * k;
        sB[idx] = TB ? b[col * m + t] : b[t * k + col];
    }
    __syncthreads();
    for (int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         r < n;
         r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float av[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < m) av[t] = TA ? a[static_cast<int64_t>(t) * n + r] : a[r * m + t];
        }
        float* cp = c + r * k;
        for (int col = 0; col < k; ++col) {
            float acc = 0.0f;
            for (int t = 0; t < m; ++t) acc = ::fmaf(av[t], sB[t * k + col], acc);
            cp[col] = acc;
        }
    }
}

void cuda_fast_tiny_matmul_f32(
    const float* a, const float* b, float* c,
    int64_t n, int64_t m, int64_t k, int trans_a, int trans_b, void* stream
) {
    if (n <= 0 || m <= 0 || k <= 0) return;
    cudaStream_t st = stream ? static_cast<cudaStream_t>(stream) : fast_ops_stream();
    int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 65535));
    int ta = trans_a ? 1 : 0;
    int tb = trans_b ? 1 : 0;
    if (!ta && !tb)      k_tiny_matmul_f32<0, 0><<<blocks, 256, 0, st>>>(a, b, c, n, (int)m, (int)k);
    else if (!ta && tb)  k_tiny_matmul_f32<0, 1><<<blocks, 256, 0, st>>>(a, b, c, n, (int)m, (int)k);
    else if (ta && !tb)  k_tiny_matmul_f32<1, 0><<<blocks, 256, 0, st>>>(a, b, c, n, (int)m, (int)k);
    else                 k_tiny_matmul_f32<1, 1><<<blocks, 256, 0, st>>>(a, b, c, n, (int)m, (int)k);
    checkCudaErrors(cudaGetLastError());
}

template <int TA, int TB>
__global__ void k_tiny_bmm_small_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
    int64_t batch, int n, int m, int k
) {
    const int64_t sa = static_cast<int64_t>(n) * m;
    const int64_t sb = static_cast<int64_t>(m) * k;
    const int64_t sc = static_cast<int64_t>(n) * k;
    for (int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         bi < batch;
         bi += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float* ap = a + bi * sa;
        const float* bp = b + bi * sb;
        float* cp = c + bi * sc;
        for (int r = 0; r < n; ++r) {
            for (int col = 0; col < k; ++col) {
                float acc = 0.0f;
                for (int t = 0; t < m; ++t) {
                    float av = TA ? ap[t * n + r] : ap[r * m + t];
                    float bv = TB ? bp[col * m + t] : bp[t * k + col];
                    acc = ::fmaf(av, bv, acc);
                }
                cp[r * k + col] = acc;
            }
        }
    }
}

template <int TA, int TB>
__global__ void k_tiny_k_bmm_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
    int n, int m, int k
) {
    constexpr int RN = 8;
    __shared__ float sA[RN][4];
    const int bi = blockIdx.z;
    const int r0 = blockIdx.y * RN;
    const int r_lim = (r0 + RN <= n) ? RN : (n - r0);
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const float* ap = a + static_cast<int64_t>(bi) * (static_cast<int64_t>(n) * m);
    const float* bp = b + static_cast<int64_t>(bi) * (static_cast<int64_t>(m) * k);
    float* cp = c + static_cast<int64_t>(bi) * (static_cast<int64_t>(n) * k);

    int total_a = r_lim * m;
    if (threadIdx.x < total_a) {
        int dr = threadIdx.x / m;
        int t = threadIdx.x - dr * m;
        int r = r0 + dr;
        sA[dr][t] = TA ? ap[static_cast<int64_t>(t) * n + r] : ap[static_cast<int64_t>(r) * m + t];
    }
    __syncthreads();
    if (col < k) {
        float bv0 = TB ? bp[static_cast<int64_t>(col) * m] : bp[col];
        float bv1 = (m > 1) ? (TB ? bp[static_cast<int64_t>(col) * m + 1] : bp[k + col]) : 0.0f;
        float bv2 = (m > 2) ? (TB ? bp[static_cast<int64_t>(col) * m + 2] : bp[2 * k + col]) : 0.0f;
        float bv3 = (m > 3) ? (TB ? bp[static_cast<int64_t>(col) * m + 3] : bp[3 * k + col]) : 0.0f;
        #pragma unroll
        for (int dr = 0; dr < RN; ++dr) {
            if (dr < r_lim) {
                float acc = sA[dr][0] * bv0;
                if (m > 1) acc = ::fmaf(sA[dr][1], bv1, acc);
                if (m > 2) acc = ::fmaf(sA[dr][2], bv2, acc);
                if (m > 3) acc = ::fmaf(sA[dr][3], bv3, acc);
                cp[static_cast<int64_t>(r0 + dr) * k + col] = acc;
            }
        }
    }
}

template <int TA, int TB>
__global__ void k_tiny_n_bmm_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
    int n, int m, int k
) {
    __shared__ float sB[256][4];
    const int bi = blockIdx.y;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const float* ap = a + static_cast<int64_t>(bi) * (static_cast<int64_t>(n) * m);
    const float* bp = b + static_cast<int64_t>(bi) * (static_cast<int64_t>(m) * k);
    float* cp = c + static_cast<int64_t>(bi) * (static_cast<int64_t>(n) * k);

    int mk = m * k;
    for (int idx = threadIdx.x; idx < mk; idx += blockDim.x) {
        int t = idx / k;
        int col = idx - t * k;
        sB[t][col] = TB ? bp[static_cast<int64_t>(col) * m + t] : bp[static_cast<int64_t>(t) * k + col];
    }
    __syncthreads();
    if (row < n) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int t = 0; t < m; ++t) {
            float av = TA ? ap[static_cast<int64_t>(t) * n + row] : ap[static_cast<int64_t>(row) * m + t];
            acc0 = ::fmaf(av, sB[t][0], acc0);
            if (k > 1) acc1 = ::fmaf(av, sB[t][1], acc1);
            if (k > 2) acc2 = ::fmaf(av, sB[t][2], acc2);
            if (k > 3) acc3 = ::fmaf(av, sB[t][3], acc3);
        }
        float* out_row = cp + static_cast<int64_t>(row) * k;
        out_row[0] = acc0;
        if (k > 1) out_row[1] = acc1;
        if (k > 2) out_row[2] = acc2;
        if (k > 3) out_row[3] = acc3;
    }
}

void cuda_fast_tiny_bmm_f32(
    const float* a, const float* b, float* c,
    int64_t batch, int64_t n, int64_t m, int64_t k, int trans_a, int trans_b, void* stream
) {
    if (batch <= 0 || n <= 0 || m <= 0 || k <= 0) return;
    cudaStream_t st = stream ? static_cast<cudaStream_t>(stream) : fast_ops_stream();
    int ta = trans_a ? 1 : 0;
    int tb = trans_b ? 1 : 0;
    if (n <= 4 && m <= 4 && k <= 4) {
        int blocks = static_cast<int>(std::min<int64_t>((batch + 255) / 256, 65535));
        if (!ta && !tb)      k_tiny_bmm_small_f32<0, 0><<<blocks, 256, 0, st>>>(a, b, c, batch, (int)n, (int)m, (int)k);
        else if (!ta && tb)  k_tiny_bmm_small_f32<0, 1><<<blocks, 256, 0, st>>>(a, b, c, batch, (int)n, (int)m, (int)k);
        else if (ta && !tb)  k_tiny_bmm_small_f32<1, 0><<<blocks, 256, 0, st>>>(a, b, c, batch, (int)n, (int)m, (int)k);
        else                 k_tiny_bmm_small_f32<1, 1><<<blocks, 256, 0, st>>>(a, b, c, batch, (int)n, (int)m, (int)k);
    } else if (m <= 4 && k >= 32) {
        dim3 grid((unsigned)((k + 127) / 128), (unsigned)((n + 7) / 8), (unsigned)batch);
        if (!ta && !tb)      k_tiny_k_bmm_f32<0, 0><<<grid, 128, 0, st>>>(a, b, c, (int)n, (int)m, (int)k);
        else if (!ta && tb)  k_tiny_k_bmm_f32<0, 1><<<grid, 128, 0, st>>>(a, b, c, (int)n, (int)m, (int)k);
        else if (ta && !tb)  k_tiny_k_bmm_f32<1, 0><<<grid, 128, 0, st>>>(a, b, c, (int)n, (int)m, (int)k);
        else                 k_tiny_k_bmm_f32<1, 1><<<grid, 128, 0, st>>>(a, b, c, (int)n, (int)m, (int)k);
    } else if (k <= 4 && m <= 256 && n >= 32) {
        dim3 grid((unsigned)((n + 255) / 256), (unsigned)batch);
        if (!ta && !tb)      k_tiny_n_bmm_f32<0, 0><<<grid, 256, 0, st>>>(a, b, c, (int)n, (int)m, (int)k);
        else if (!ta && tb)  k_tiny_n_bmm_f32<0, 1><<<grid, 256, 0, st>>>(a, b, c, (int)n, (int)m, (int)k);
        else if (ta && !tb)  k_tiny_n_bmm_f32<1, 0><<<grid, 256, 0, st>>>(a, b, c, (int)n, (int)m, (int)k);
        else                 k_tiny_n_bmm_f32<1, 1><<<grid, 256, 0, st>>>(a, b, c, (int)n, (int)m, (int)k);
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
