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
#if defined(__linux__) && CUDART_VERSION >= 12000 && __has_include(<cublasLt.h>)
#include <cublasLt.h>
#include <dlfcn.h>
#define JT_CONTRACTION_LT
#endif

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

// Branchless padded multi-warp streaming-weight (__ldcs) GEMV for medium small
// batches (M = 9..16) without instantiating every intermediate M separately.
// Out-of-range row indices clamp to row 0 (already L1-resident) inside the K
// loop and only rows 0..M-1 are reduced and stored.
template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int M_CAP, int WARPS_PER_ROW>
__global__ void k_gemv_16f_mw_padded(
    const int4* __restrict__ a,
    const int4* __restrict__ b,
    const void* __restrict__ bias,
    void* __restrict__ c,
    int M,
    int64_t N,
    int64_t K8
) {
    __shared__ float s_red[WARPS_PER_ROW * M_CAP];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int4* b_row = b + row * K8;

    int64_t a_off[M_CAP];
    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        a_off[m] = (m < M ? static_cast<int64_t>(m) : 0LL) * K8;
        acc[m] = 0.0f;
    }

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
        for (int m = 0; m < M_CAP; ++m) {
            int4 av = __ldg(a + a_off[m] + idx);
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
    for (int m = 0; m < M_CAP; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffU, v, off);
        }
        if (lane == 0) {
            s_red[wid * M_CAP + m] = v;
        }
    }
    __syncthreads();

    if (wid == 0 && lane < M) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_ROW; ++w) {
            sum += s_red[w * M_CAP + lane];
        }
        if constexpr (HAS_BIAS) {
            uint16_t raw = __ldg(static_cast<const uint16_t*>(bias) + row);
            sum += IS_BF16 ? bf16_bits_to_f32(raw) : fp16_bits_to_f32(raw);
        } else {
            (void)bias;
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

template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int M_CAP, int WARPS_PER_BLOCK>
__global__ void k_gemv_16f_padded(
    const int4* __restrict__ a,
    const int4* __restrict__ b,
    const void* __restrict__ bias,
    void* __restrict__ c,
    int M,
    int64_t N,
    int64_t K8
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int4* b_row = b + row * K8;
    int64_t a_off[M_CAP];
    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        a_off[m] = (m < M ? static_cast<int64_t>(m) : 0LL) * K8;
        acc[m] = 0.0f;
    }

    #pragma unroll 2
    for (int64_t idx = lane; idx < K8; idx += 32) {
        int4 bv = __ldcs(b_row + idx);
        float b0, b1, b2, b3, b4, b5, b6, b7;
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.x), b0, b1);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.y), b2, b3);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.z), b4, b5);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.w), b6, b7);

        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            int4 av = __ldg(a + a_off[m] + idx);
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
    } else {
        (void)bias;
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffU, v, off);
        }
        if (lane == 0 && m < M) {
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

// SM80+ TensorCore streaming-weight (__ldcs) small-batch GEMM (M <= 16 or 32).
// Each block processes 8 rows of B with K_WARPS warps splitting K and ZERO
// __syncthreads() inside the K-loop (only warp-local __syncwarp()), followed by
// a single intra-block shared-memory reduction. Handles any N >= 1, any K
// multiple of 8 (tail zero-padded), and any M in 1..(M_TILES * 16).
template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int M_TILES, int K_WARPS>
__global__ void k_mma_16f_n1_k32(
    const int4* __restrict__ A4,
    const int4* __restrict__ B4,
    const void* __restrict__ bias,
    void* __restrict__ C,
    int M,
    int64_t N,
    int64_t K8
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = M_TILES * 16;
    constexpr int BN = 8;
    __shared__ alignas(16) union {
        struct {
            uint32_t sB[K_WARPS][8][20];
            uint32_t sA[K_WARPS][BM][20];
        } ab;
        float s_red[K_WARPS][BM][8];
    } smem;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * BN;
    if (n_base >= N) return;
    const int64_t brow = n_base + g;

    float acc[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    const int64_t K32 = (K8 + 3) >> 2;
    #pragma unroll 2
    for (int64_t ks = wid; ks < K32; ks += K_WARPS) {
        const int64_t k8 = ks * 4 + t4;
        const bool k_ok = (k8 < K8);
        int4 bv = (brow < N && k_ok) ? __ldcs(B4 + brow * K8 + k8) : make_int4(0, 0, 0, 0);
        *reinterpret_cast<int4*>(&smem.ab.sB[wid][g][t4 * 4]) = bv;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int r0 = mt * 16 + g;
            const int r1 = r0 + 8;
            int4 av0 = (r0 < M && k_ok) ? __ldg(A4 + static_cast<int64_t>(r0) * K8 + k8) : make_int4(0, 0, 0, 0);
            int4 av1 = (r1 < M && k_ok) ? __ldg(A4 + static_cast<int64_t>(r1) * K8 + k8) : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&smem.ab.sA[wid][r0][t4 * 4]) = av0;
            *reinterpret_cast<int4*>(&smem.ab.sA[wid][r1][t4 * 4]) = av1;
        }
        __syncwarp();
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int u = kk * 8 + t4;
            uint32_t b0 = smem.ab.sB[wid][g][u];
            uint32_t b1 = smem.ab.sB[wid][g][u + 4];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                uint32_t a0 = smem.ab.sA[wid][r0][u];
                uint32_t a1 = smem.ab.sA[wid][r1][u];
                uint32_t a2 = smem.ab.sA[wid][r0][u + 4];
                uint32_t a3 = smem.ab.sA[wid][r1][u + 4];
                if constexpr (IS_BF16) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = t4 * 2;
        smem.s_red[wid][r0][c0]     = acc[mt][0];
        smem.s_red[wid][r0][c0 + 1] = acc[mt][1];
        smem.s_red[wid][r1][c0]     = acc[mt][2];
        smem.s_red[wid][r1][c0 + 1] = acc[mt][3];
    }
    __syncthreads();
    for (int idx = tid; idx < BM * 8; idx += K_WARPS * 32) {
        const int m_i = idx >> 3;
        const int n_i = idx & 7;
        const int64_t col = n_base + n_i;
        if (m_i < M && col < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < K_WARPS; ++w) sum += smem.s_red[w][m_i][n_i];
            if constexpr (HAS_BIAS) {
                uint16_t raw = __ldg(static_cast<const uint16_t*>(bias) + col);
                sum += IS_BF16 ? bf16_bits_to_f32(raw) : fp16_bits_to_f32(raw);
            } else {
                (void)bias;
            }
            const int64_t out_idx = static_cast<int64_t>(m_i) * N + col;
            if constexpr (OUT_F32) {
                static_cast<float*>(C)[out_idx] = sum;
            } else if constexpr (IS_BF16) {
                static_cast<uint16_t*>(C)[out_idx] = f32_to_bf16_bits(sum);
            } else {
                static_cast<uint16_t*>(C)[out_idx] = f32_to_fp16_bits(sum);
            }
        }
    }
#else
    (void)A4; (void)B4; (void)bias; (void)C; (void)M; (void)N; (void)K8;
#endif
}

// Wide-N (e.g. vocab lm_head) SM80+ TensorCore streaming GEMM: stages full
// 128-byte cache lines of B (64 elements/row) in shared memory and loads L1/L2
// resident A directly via __ldg, reducing shared memory footprint for high SM
// occupancy across tens of thousands of output rows.
template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int M_TILES, int K_WARPS>
__global__ void k_mma_16f_n1_k64(
    const int4* __restrict__ A4,
    const int4* __restrict__ B4,
    const void* __restrict__ bias,
    void* __restrict__ C,
    int M,
    int64_t N,
    int64_t K8
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(M_TILES <= 2, "s_red union sizing expects M_TILES <= 2");
    constexpr int BM = M_TILES * 16;
    constexpr int BN = 8;
    __shared__ alignas(16) union {
        uint32_t sB[K_WARPS][8][36];
        float s_red[K_WARPS][BM][8];
    } smem;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * BN;
    if (n_base >= N) return;
    const int64_t brow = n_base + g;
    const uint32_t* A2 = reinterpret_cast<const uint32_t*>(A4);
    const int64_t K2 = K8 << 2;

    float acc[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    const int64_t K64 = (K8 + 7) >> 3;
    #pragma unroll 2
    for (int64_t ks = wid; ks < K64; ks += K_WARPS) {
        const int64_t k8_0 = ks * 8 + t4;
        const int64_t k8_1 = k8_0 + 4;
        int4 bv0 = (brow < N && k8_0 < K8) ? __ldcs(B4 + brow * K8 + k8_0) : make_int4(0, 0, 0, 0);
        int4 bv1 = (brow < N && k8_1 < K8) ? __ldcs(B4 + brow * K8 + k8_1) : make_int4(0, 0, 0, 0);
        *reinterpret_cast<int4*>(&smem.sB[wid][g][t4 * 4]) = bv0;
        *reinterpret_cast<int4*>(&smem.sB[wid][g][(4 + t4) * 4]) = bv1;
        __syncwarp();
        const int64_t k2_base = ks * 32;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int b_u = kk * 8 + t4;
            const int64_t a_u0 = k2_base + b_u;
            const int64_t a_u1 = a_u0 + 4;
            const bool ok0 = (a_u0 < K2);
            const bool ok1 = (a_u1 < K2);
            uint32_t b0 = smem.sB[wid][g][b_u];
            uint32_t b1 = smem.sB[wid][g][b_u + 4];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                uint32_t a0 = (r0 < M && ok0) ? __ldg(A2 + static_cast<int64_t>(r0) * K2 + a_u0) : 0u;
                uint32_t a2 = (r0 < M && ok1) ? __ldg(A2 + static_cast<int64_t>(r0) * K2 + a_u1) : 0u;
                uint32_t a1 = (r1 < M && ok0) ? __ldg(A2 + static_cast<int64_t>(r1) * K2 + a_u0) : 0u;
                uint32_t a3 = (r1 < M && ok1) ? __ldg(A2 + static_cast<int64_t>(r1) * K2 + a_u1) : 0u;
                if constexpr (IS_BF16) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = t4 * 2;
        smem.s_red[wid][r0][c0]     = acc[mt][0];
        smem.s_red[wid][r0][c0 + 1] = acc[mt][1];
        smem.s_red[wid][r1][c0]     = acc[mt][2];
        smem.s_red[wid][r1][c0 + 1] = acc[mt][3];
    }
    __syncthreads();
    for (int idx = tid; idx < BM * 8; idx += K_WARPS * 32) {
        const int m_i = idx >> 3;
        const int n_i = idx & 7;
        const int64_t col = n_base + n_i;
        if (m_i < M && col < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < K_WARPS; ++w) sum += smem.s_red[w][m_i][n_i];
            if constexpr (HAS_BIAS) {
                uint16_t raw = __ldg(static_cast<const uint16_t*>(bias) + col);
                sum += IS_BF16 ? bf16_bits_to_f32(raw) : fp16_bits_to_f32(raw);
            } else {
                (void)bias;
            }
            const int64_t out_idx = static_cast<int64_t>(m_i) * N + col;
            if constexpr (OUT_F32) {
                static_cast<float*>(C)[out_idx] = sum;
            } else if constexpr (IS_BF16) {
                static_cast<uint16_t*>(C)[out_idx] = f32_to_bf16_bits(sum);
            } else {
                static_cast<uint16_t*>(C)[out_idx] = f32_to_fp16_bits(sum);
            }
        }
    }
#else
    (void)A4; (void)B4; (void)bias; (void)C; (void)M; (void)N; (void)K8;
#endif
}

static inline bool sm80_mma_16f_ready() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> dev_major[64];
    int maj = dev_major[dev].load(std::memory_order_relaxed);
    if (maj == 0) {
        int attr_maj = 0;
        if (cudaDeviceGetAttribute(&attr_maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        maj = attr_maj > 0 ? attr_maj : -1;
        dev_major[dev].store(maj, std::memory_order_relaxed);
    }
    if (maj < 8) return false;
    static std::atomic<int> ptx_ver[64];
    int pv = ptx_ver[dev].load(std::memory_order_relaxed);
    if (pv == 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(
                &attr,
                reinterpret_cast<const void*>(&k_mma_16f_n1_k32<true, false, false, 1, 8>))
                != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        // Check BOTH ptxVersion and binaryVersion: driver PTX-JIT on SM89 can
        // report binaryVersion == 89 even when compiled from compute_75 PTX
        // where `#if __CUDA_ARCH__ >= 800` was compiled out.
        int eff = (attr.ptxVersion > 0 && attr.binaryVersion > 0)
            ? (attr.ptxVersion < attr.binaryVersion ? attr.ptxVersion : attr.binaryVersion)
            : -1;
        pv = eff;
        ptx_ver[dev].store(pv, std::memory_order_relaxed);
    }
    return pv >= 80;
}

template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int M_CAP>
void launch_gemv_16f_padded(
    const void* a, const void* b, const void* bias, void* c,
    int M, int64_t N, int64_t K8, cudaStream_t stream
) {
    if (N >= 1024 && K8 >= 128) {
        // For M_CAP == 12/16 (64-80 regs/thread), 4 warps/block doubles SM
        // residency vs 8 warps/block and lifts cold-HBM bandwidth from ~720-755
        // to ~820-850 GB/s across qkv/gate_up/lm_head.
        k_gemv_16f_mw_padded<IS_BF16, OUT_F32, HAS_BIAS, M_CAP, 4><<<static_cast<unsigned int>(N), 128, 0, stream>>>(
            static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c, M, N, K8);
    } else {
        constexpr int W = 2;
        unsigned int blocks = static_cast<unsigned int>((N + W - 1) / W);
        k_gemv_16f_padded<IS_BF16, OUT_F32, HAS_BIAS, M_CAP, W><<<blocks, W * 32, 0, stream>>>(
            static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c, M, N, K8);
    }
}

template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS>
void launch_gemv_16f_dt(
    const void* a, const void* b, const void* bias, void* c,
    int64_t M, int64_t N, int64_t K8, cudaStream_t stream
) {
    if (M <= 8) {
        switch (M) {
            case 1: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 1>(a, b, bias, c, N, K8, stream); return;
            case 2: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 2>(a, b, bias, c, N, K8, stream); return;
            case 3: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 3>(a, b, bias, c, N, K8, stream); return;
            case 4: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 4>(a, b, bias, c, N, K8, stream); return;
            case 5: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 5>(a, b, bias, c, N, K8, stream); return;
            case 6: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 6>(a, b, bias, c, N, K8, stream); return;
            case 7: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 7>(a, b, bias, c, N, K8, stream); return;
            case 8: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 8>(a, b, bias, c, N, K8, stream); return;
            default: return;
        }
    }
    if (M <= 16) {
        // Deep-K, medium-N projections (e.g. o_proj K=4096/N=2560, down K=9728/N=2560)
        // gain +9-15% over scalar-FMA GEMV at M=9..16 via TensorCore m16n8k16.
        if (K8 >= 512 && N <= 4096 && N >= 256 && sm80_mma_16f_ready()) {
            unsigned int blocks = static_cast<unsigned int>((N + 7) >> 3);
            k_mma_16f_n1_k32<IS_BF16, OUT_F32, HAS_BIAS, 1, 8><<<blocks, 256, 0, stream>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c,
                static_cast<int>(M), N, K8);
            return;
        }
        if (M <= 12) {
            launch_gemv_16f_padded<IS_BF16, OUT_F32, HAS_BIAS, 12>(
                a, b, bias, c, static_cast<int>(M), N, K8, stream);
        } else {
            launch_gemv_16f_padded<IS_BF16, OUT_F32, HAS_BIAS, 16>(
                a, b, bias, c, static_cast<int>(M), N, K8, stream);
        }
        return;
    }
    if (M <= 32 && sm80_mma_16f_ready()) {
        unsigned int blocks = static_cast<unsigned int>((N + 7) >> 3);
        if (N >= 32768) {
            k_mma_16f_n1_k64<IS_BF16, OUT_F32, HAS_BIAS, 2, 8><<<blocks, 256, 0, stream>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c,
                static_cast<int>(M), N, K8);
        } else {
            k_mma_16f_n1_k32<IS_BF16, OUT_F32, HAS_BIAS, 2, 8><<<blocks, 256, 0, stream>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c,
                static_cast<int>(M), N, K8);
        }
        return;
    }
    // Total fallback for M > 16 on pre-SM80 (or defensive M > 32): tile in chunks <= 16.
    const size_t a_row_bytes = static_cast<size_t>(K8) * 16u;
    const size_t c_row_bytes = static_cast<size_t>(N) * (OUT_F32 ? 4u : 2u);
    const char* ap = static_cast<const char*>(a);
    char* cp = static_cast<char*>(c);
    int64_t rem = M;
    while (rem > 0) {
        int64_t chunk = rem > 16 ? 16 : rem;
        launch_gemv_16f_dt<IS_BF16, OUT_F32, HAS_BIAS>(ap, b, bias, cp, chunk, N, K8, stream);
        ap += static_cast<size_t>(chunk) * a_row_bytes;
        cp += static_cast<size_t>(chunk) * c_row_bytes;
        rem -= chunk;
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
    if (M <= 0 || N <= 0 || K <= 0 || (K & 7) != 0) return;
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


// ============================================================================
// Unified precompiled CUDA 4D SDPA forward kernels (FP32, FP16, BF16; D=64/128)
// ============================================================================
namespace {

__device__ __forceinline__ float sdpa_fwd_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float sdpa_fwd_expf(float x) {
    return sdpa_fwd_exp2f(x * 1.44269504088896340736f);
}

// A prefix of negative-overflow logits has no mass yet. Keep -inf as the
// running maximum, but subtract zero when exponentiating this empty prefix:
// exp(-inf - 0) is zero, whereas exp(-inf - -inf) would poison later tiles.
__device__ __forceinline__ float sdpa_fwd_center(float top) {
    return top == -CUDART_INF_F ? 0.0f : top;
}

__device__ __forceinline__ float4 sdpa_fwd_ld4_f32(const float* ptr, bool aligned) {
    if (aligned) return *reinterpret_cast<const float4*>(ptr);
    return make_float4(ptr[0], ptr[1], ptr[2], ptr[3]);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 sdpa_fwd_ld8_u16(const uint16_t* ptr) {
    uint4 out;
    uint16_t* dst = reinterpret_cast<uint16_t*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = ptr[i];
    return out;
}

__device__ __forceinline__ void sdpa_fwd_cp16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}

template <bool IS_BF16>
__device__ __forceinline__ void sdpa_fwd_mma(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    if constexpr (IS_BF16) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ void sdpa_fwd_ldm4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    uint32_t addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void sdpa_fwd_ldm4_t(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    uint32_t addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ int sdpa_fwd_swz(int row, int col_chunk) {
    return (col_chunk ^ (row & 7)) * 8;
}
#endif

// SM80+ TensorCore FA2 for FP16/BF16 with D == 64 (BM=64, BN=64, 4 warps, 24 KB SMEM).
template <bool IS_BF16, bool IS_CAUSAL, bool SEQ_MAJOR>
__global__ __launch_bounds__(128, 2) void k_sdpa_fwd_16f_d64(
    const uint16_t* __restrict__ Q, int64_t qsb, int64_t qsh, int64_t qss,
    const uint16_t* __restrict__ K, int64_t ksb, int64_t ksh, int64_t kss,
    const uint16_t* __restrict__ V, int64_t vsb, int64_t vsh, int64_t vss,
    uint16_t* __restrict__ O,
    int H, int group_size, int Lq, int Lk, float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int NT_HALF = 4;
    constexpr int N_SREG = 8;
    const int q_tiles = (Lq + BM - 1) / BM;
    const int bh_count = static_cast<int>(gridDim.x / static_cast<unsigned>(q_tiles));
    const int q_tile_raw = static_cast<int>(blockIdx.x / static_cast<unsigned>(bh_count));
    const int bh = static_cast<int>(blockIdx.x - static_cast<unsigned>(q_tile_raw) * static_cast<unsigned>(bh_count));
    const int q_block = (IS_CAUSAL ? (q_tiles - 1 - q_tile_raw) : q_tile_raw) * BM;
    const int b = bh / H;
    const int h = bh - b * H;
    const int h_kv = (group_size == 1) ? h : (h / group_size);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* qb = Q + static_cast<int64_t>(b) * qsb + static_cast<int64_t>(h) * qsh;
    const uint16_t* kb = K + static_cast<int64_t>(b) * ksb + static_cast<int64_t>(h_kv) * ksh;
    const uint16_t* vb = V + static_cast<int64_t>(b) * vsb + static_cast<int64_t>(h_kv) * vsh;
    const bool q_aligned = ((reinterpret_cast<uintptr_t>(qb) & 15u) == 0) && ((qss & 7LL) == 0);
    const bool k_aligned = ((reinterpret_cast<uintptr_t>(kb) & 15u) == 0) && ((kss & 7LL) == 0);
    const bool v_aligned = ((reinterpret_cast<uintptr_t>(vb) & 15u) == 0) && ((vss & 7LL) == 0);

    __shared__ __align__(16) uint16_t smem[BN * 64 * 3];
    uint16_t* sV = smem + 2 * BN * 64;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128;
        int r = idx >> 3;
        int c = idx & 7;
        int qr = q_block + r;
        uint16_t* dst = smem + r * 64 + sdpa_fwd_swz(r, c);
        if (qr < Lq) {
            const uint16_t* gp = qb + static_cast<int64_t>(qr) * qss + c * 8;
            if (q_aligned) sdpa_fwd_cp16(dst, gp);
            else *reinterpret_cast<uint4*>(dst) = sdpa_fwd_ld8_u16(gp);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;\n");
    __syncthreads();

    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int r = warp * 16 + (lane & 15);
        int c = kt * 2 + ((lane >> 4) & 1);
        sdpa_fwd_ldm4(q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                      smem + r * 64 + sdpa_fwd_swz(r, c));
    }
    __syncthreads();

    auto load_tile = [&](int k0, const uint16_t* src, int64_t ss, bool aligned, uint16_t* dst) {
        const uint16_t* base = src + static_cast<int64_t>(k0) * ss;
        if (aligned) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx = tid + i * 128;
                int r = idx >> 3;
                int c = idx & 7;
                uint16_t* dp = dst + r * 64 + sdpa_fwd_swz(r, c);
                if (k0 + r < Lk) {
                    sdpa_fwd_cp16(dp, base + static_cast<int64_t>(r) * ss + c * 8);
                } else {
                    *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx = tid + i * 128;
                int r = idx >> 3;
                int c = idx & 7;
                uint16_t* dp = dst + r * 64 + sdpa_fwd_swz(r, c);
                if (k0 + r < Lk) {
                    *reinterpret_cast<uint4*>(dp) = sdpa_fwd_ld8_u16(base + static_cast<int64_t>(r) * ss + c * 8);
                } else {
                    *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float o_reg[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_reg[j][0] = o_reg[j][1] = o_reg[j][2] = o_reg[j][3] = 0.0f;
    const float scale_log2e = scale * 1.4426950408889634f;
    const bool fast_pos_scale = (scale > 0.0f) && isfinite(scale_log2e);
    const float exp_mul = fast_pos_scale ? scale_log2e : 1.4426950408889634f;
    float m_scaled[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_sum[2] = {0.0f, 0.0f};

    const int t_end = IS_CAUSAL
        ? ((min(Lk, q_block + BM) + BN - 1) / BN)
        : ((Lk + BN - 1) / BN);
    const int t_full_end = IS_CAUSAL
        ? min(t_end, min(Lk, q_block) / BN)
        : min(t_end, Lk / BN);

    const int r0 = q_block + warp * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int col_in_tile = (lane & 3) * 2;

    if (t_end > 0) {
        load_tile(0, kb, kss, k_aligned, smem);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
    }

    for (int t = 0; t < t_end; ++t) {
        const int k0 = t * BN;
        const int cur = t & 1;
        uint16_t* sk_cur = smem + (cur ? BN * 64 : 0);
        uint16_t* sk_nxt = smem + (cur ? 0 : BN * 64);

        load_tile(k0, vb, vss, v_aligned, sV);

        float s_reg[N_SREG][4];
        #pragma unroll
        for (int j = 0; j < N_SREG; ++j) s_reg[j][0] = s_reg[j][1] = s_reg[j][2] = s_reg[j][3] = 0.0f;
        uint32_t b0, b1, b2, b3, nb0 = 0, nb1 = 0, nb2 = 0, nb3 = 0;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int c = kt * 2 + ((lane >> 4) & 1);
            int row0 = (lane & 15);
            sdpa_fwd_ldm4(b0, b2, b1, b3, sk_cur + row0 * 64 + sdpa_fwd_swz(row0, c));
            #pragma unroll
            for (int nt = 0; nt < NT_HALF; ++nt) {
                if (nt + 1 < NT_HALF) {
                    int rn = (nt + 1) * 16 + (lane & 15);
                    sdpa_fwd_ldm4(nb0, nb2, nb1, nb3, sk_cur + rn * 64 + sdpa_fwd_swz(rn, c));
                }
                sdpa_fwd_mma<IS_BF16>(
                    s_reg[nt * 2 + 0][0], s_reg[nt * 2 + 0][1], s_reg[nt * 2 + 0][2], s_reg[nt * 2 + 0][3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
                sdpa_fwd_mma<IS_BF16>(
                    s_reg[nt * 2 + 1][0], s_reg[nt * 2 + 1][1], s_reg[nt * 2 + 1][2], s_reg[nt * 2 + 1][3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            }
        }

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (t + 1 < t_end) {
            load_tile((t + 1) * BN, kb, kss, k_aligned, sk_nxt);
        }

        if (t < t_full_end) {
            float rmax[2] = {-CUDART_INF_F, -CUDART_INF_F};
            if (!fast_pos_scale) {
                #pragma unroll
                for (int j = 0; j < N_SREG; ++j) {
                    s_reg[j][0] = __fmul_rn(s_reg[j][0], scale);
                    s_reg[j][1] = __fmul_rn(s_reg[j][1], scale);
                    s_reg[j][2] = __fmul_rn(s_reg[j][2], scale);
                    s_reg[j][3] = __fmul_rn(s_reg[j][3], scale);
                }
            }
            #pragma unroll
            for (int j = 0; j < N_SREG; ++j) {
                rmax[0] = ::fmaxf(rmax[0], ::fmaxf(s_reg[j][0], s_reg[j][1]));
                rmax[1] = ::fmaxf(rmax[1], ::fmaxf(s_reg[j][2], s_reg[j][3]));
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                rmax[r] = ::fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
                rmax[r] = ::fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
                if (rmax[r] > m_scaled[r]) {
                    if (m_scaled[r] > -CUDART_INF_F) {
                        float a = sdpa_fwd_exp2f((m_scaled[r] - rmax[r]) * exp_mul);
                        l_sum[r] *= a;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            o_reg[j][r * 2 + 0] *= a;
                            o_reg[j][r * 2 + 1] *= a;
                        }
                    }
                    m_scaled[r] = rmax[r];
                }
            }

            const float m0 = sdpa_fwd_center(m_scaled[0]);
            const float m1 = sdpa_fwd_center(m_scaled[1]);
            float psum[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < NT_HALF; ++kt) {
                int r = kt * 16 + (lane & 15);
                int c0 = ((lane >> 4) & 1);
                sdpa_fwd_ldm4_t(b0, b1, b2, b3, sV + r * 64 + sdpa_fwd_swz(r, c0));

                float p00 = sdpa_fwd_exp2f((s_reg[kt * 2 + 0][0] - m0) * exp_mul);
                float p01 = sdpa_fwd_exp2f((s_reg[kt * 2 + 0][1] - m0) * exp_mul);
                float p10 = sdpa_fwd_exp2f((s_reg[kt * 2 + 0][2] - m1) * exp_mul);
                float p11 = sdpa_fwd_exp2f((s_reg[kt * 2 + 0][3] - m1) * exp_mul);
                float p02 = sdpa_fwd_exp2f((s_reg[kt * 2 + 1][0] - m0) * exp_mul);
                float p03 = sdpa_fwd_exp2f((s_reg[kt * 2 + 1][1] - m0) * exp_mul);
                float p12 = sdpa_fwd_exp2f((s_reg[kt * 2 + 1][2] - m1) * exp_mul);
                float p13 = sdpa_fwd_exp2f((s_reg[kt * 2 + 1][3] - m1) * exp_mul);
                psum[0] += (p00 + p01) + (p02 + p03);
                psum[1] += (p10 + p11) + (p12 + p13);
                uint32_t pr0 = pack_pair_16f<IS_BF16>(p00, p01);
                uint32_t pr1 = pack_pair_16f<IS_BF16>(p10, p11);
                uint32_t pr2 = pack_pair_16f<IS_BF16>(p02, p03);
                uint32_t pr3 = pack_pair_16f<IS_BF16>(p12, p13);

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt + 1 < 4) {
                        int cn = (nt + 1) * 2 + ((lane >> 4) & 1);
                        sdpa_fwd_ldm4_t(nb0, nb1, nb2, nb3, sV + r * 64 + sdpa_fwd_swz(r, cn));
                    }
                    sdpa_fwd_mma<IS_BF16>(
                        o_reg[nt * 2 + 0][0], o_reg[nt * 2 + 0][1], o_reg[nt * 2 + 0][2], o_reg[nt * 2 + 0][3],
                        pr0, pr1, pr2, pr3, b0, b1);
                    sdpa_fwd_mma<IS_BF16>(
                        o_reg[nt * 2 + 1][0], o_reg[nt * 2 + 1][1], o_reg[nt * 2 + 1][2], o_reg[nt * 2 + 1][3],
                        pr0, pr1, pr2, pr3, b2, b3);
                    b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                }
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
                psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
                l_sum[r] += psum[r];
            }
        } else {
            float rmax[2] = {-CUDART_INF_F, -CUDART_INF_F};
            if (!fast_pos_scale) {
                #pragma unroll
                for (int j = 0; j < N_SREG; ++j) {
                    s_reg[j][0] = __fmul_rn(s_reg[j][0], scale);
                    s_reg[j][1] = __fmul_rn(s_reg[j][1], scale);
                    s_reg[j][2] = __fmul_rn(s_reg[j][2], scale);
                    s_reg[j][3] = __fmul_rn(s_reg[j][3], scale);
                }
            }
            #pragma unroll
            for (int j = 0; j < N_SREG; ++j) {
                int c0 = k0 + j * 8 + col_in_tile;
                if (c0 < Lk && (!IS_CAUSAL || c0 <= r0))         rmax[0] = ::fmaxf(rmax[0], s_reg[j][0]);
                if (c0 + 1 < Lk && (!IS_CAUSAL || c0 + 1 <= r0)) rmax[0] = ::fmaxf(rmax[0], s_reg[j][1]);
                if (c0 < Lk && (!IS_CAUSAL || c0 <= r1))         rmax[1] = ::fmaxf(rmax[1], s_reg[j][2]);
                if (c0 + 1 < Lk && (!IS_CAUSAL || c0 + 1 <= r1)) rmax[1] = ::fmaxf(rmax[1], s_reg[j][3]);
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                rmax[r] = ::fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
                rmax[r] = ::fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
                if (rmax[r] > m_scaled[r]) {
                    if (m_scaled[r] > -CUDART_INF_F) {
                        float a = sdpa_fwd_exp2f((m_scaled[r] - rmax[r]) * exp_mul);
                        l_sum[r] *= a;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            o_reg[j][r * 2 + 0] *= a;
                            o_reg[j][r * 2 + 1] *= a;
                        }
                    }
                    m_scaled[r] = rmax[r];
                }
            }

            const float m0 = sdpa_fwd_center(m_scaled[0]);
            const float m1 = sdpa_fwd_center(m_scaled[1]);
            float psum[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < NT_HALF; ++kt) {
                int ca = k0 + (kt * 2) * 8 + col_in_tile;
                int cb = ca + 8;
                float p00 = (ca < Lk && (!IS_CAUSAL || ca <= r0))         ? sdpa_fwd_exp2f((s_reg[kt * 2 + 0][0] - m0) * exp_mul) : 0.0f;
                float p01 = (ca + 1 < Lk && (!IS_CAUSAL || ca + 1 <= r0)) ? sdpa_fwd_exp2f((s_reg[kt * 2 + 0][1] - m0) * exp_mul) : 0.0f;
                float p10 = (ca < Lk && (!IS_CAUSAL || ca <= r1))         ? sdpa_fwd_exp2f((s_reg[kt * 2 + 0][2] - m1) * exp_mul) : 0.0f;
                float p11 = (ca + 1 < Lk && (!IS_CAUSAL || ca + 1 <= r1)) ? sdpa_fwd_exp2f((s_reg[kt * 2 + 0][3] - m1) * exp_mul) : 0.0f;
                float p02 = (cb < Lk && (!IS_CAUSAL || cb <= r0))         ? sdpa_fwd_exp2f((s_reg[kt * 2 + 1][0] - m0) * exp_mul) : 0.0f;
                float p03 = (cb + 1 < Lk && (!IS_CAUSAL || cb + 1 <= r0)) ? sdpa_fwd_exp2f((s_reg[kt * 2 + 1][1] - m0) * exp_mul) : 0.0f;
                float p12 = (cb < Lk && (!IS_CAUSAL || cb <= r1))         ? sdpa_fwd_exp2f((s_reg[kt * 2 + 1][2] - m1) * exp_mul) : 0.0f;
                float p13 = (cb + 1 < Lk && (!IS_CAUSAL || cb + 1 <= r1)) ? sdpa_fwd_exp2f((s_reg[kt * 2 + 1][3] - m1) * exp_mul) : 0.0f;
                psum[0] += (p00 + p01) + (p02 + p03);
                psum[1] += (p10 + p11) + (p12 + p13);
                uint32_t pr0 = pack_pair_16f<IS_BF16>(p00, p01);
                uint32_t pr1 = pack_pair_16f<IS_BF16>(p10, p11);
                uint32_t pr2 = pack_pair_16f<IS_BF16>(p02, p03);
                uint32_t pr3 = pack_pair_16f<IS_BF16>(p12, p13);

                int r = kt * 16 + (lane & 15);
                int c0 = ((lane >> 4) & 1);
                sdpa_fwd_ldm4_t(b0, b1, b2, b3, sV + r * 64 + sdpa_fwd_swz(r, c0));
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt + 1 < 4) {
                        int cn = (nt + 1) * 2 + ((lane >> 4) & 1);
                        sdpa_fwd_ldm4_t(nb0, nb1, nb2, nb3, sV + r * 64 + sdpa_fwd_swz(r, cn));
                    }
                    sdpa_fwd_mma<IS_BF16>(
                        o_reg[nt * 2 + 0][0], o_reg[nt * 2 + 0][1], o_reg[nt * 2 + 0][2], o_reg[nt * 2 + 0][3],
                        pr0, pr1, pr2, pr3, b0, b1);
                    sdpa_fwd_mma<IS_BF16>(
                        o_reg[nt * 2 + 1][0], o_reg[nt * 2 + 1][1], o_reg[nt * 2 + 1][2], o_reg[nt * 2 + 1][3],
                        pr0, pr1, pr2, pr3, b2, b3);
                    b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                }
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 2);
                psum[r] += __shfl_xor_sync(0xffffffffu, psum[r], 1);
                l_sum[r] += psum[r];
            }
        }

        if (t + 1 < t_end) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    const int64_t out_off_r0 = SEQ_MAJOR
        ? ((static_cast<int64_t>(b) * Lq + r0) * H + h) * 64LL
        : (static_cast<int64_t>(bh) * Lq + r0) * 64LL;
    const int64_t out_off_r1 = SEQ_MAJOR
        ? ((static_cast<int64_t>(b) * Lq + r1) * H + h) * 64LL
        : (static_cast<int64_t>(bh) * Lq + r1) * 64LL;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (r0 < Lq) {
            *reinterpret_cast<uint32_t*>(O + out_off_r0 + j * 8 + col_in_tile) =
                pack_pair_16f<IS_BF16>(o_reg[j][0] * inv0, o_reg[j][1] * inv0);
        }
        if (r1 < Lq) {
            *reinterpret_cast<uint32_t*>(O + out_off_r1 + j * 8 + col_in_tile) =
                pack_pair_16f<IS_BF16>(o_reg[j][2] * inv1, o_reg[j][3] * inv1);
        }
    }
#else
    (void)Q; (void)qsb; (void)qsh; (void)qss;
    (void)K; (void)ksb; (void)ksh; (void)kss;
    (void)V; (void)vsb; (void)vsh; (void)vss;
    (void)O; (void)H; (void)group_size; (void)Lq; (void)Lk; (void)scale;
#endif
}

// One warp owns 16 complete query rows, including both halves of D.
// Stage Q once in shared memory to keep only one MMA fragment live at
// a time. With 32 KiB per block, three blocks fit on an SM89 SM.
template <bool IS_BF16, bool IS_CAUSAL, bool SEQ_MAJOR>
__global__ __launch_bounds__(128, 3) void k_sdpa_fwd_16f_d128(
    const uint16_t* __restrict__ Q, int64_t qsb, int64_t qsh, int64_t qss,
    const uint16_t* __restrict__ K, int64_t ksb, int64_t ksh, int64_t kss,
    const uint16_t* __restrict__ V, int64_t vsb, int64_t vsh, int64_t vss,
    uint16_t* __restrict__ O,
    int H, int group_size, int Lq, int Lk, float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64, BN = 32;
    const int q_tiles = (Lq + BM - 1) / BM;
    const int bh_count = gridDim.x / q_tiles;
    const int tile = blockIdx.x / bh_count;
    const int bh = blockIdx.x - tile * bh_count;
    const int q_block = (IS_CAUSAL ? q_tiles - 1 - tile : tile) * BM;
    const int b = bh / H, h = bh % H, h_kv = h / group_size;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = q_block + warp * 16 + (lane >> 2);
    const int col = (lane & 3) * 2;
    const int kend = IS_CAUSAL ? min(Lk, q_block + BM) : Lk;

    const uint16_t* qb = Q + b * qsb + h * qsh;
    const uint16_t* kb = K + b * ksb + h_kv * ksh;
    const uint16_t* vb = V + b * vsb + h_kv * vsh;
    __shared__ __align__(16) uint16_t sq[BM * 128];
    __shared__ __align__(16) uint16_t sk[BN * 128];
    __shared__ __align__(16) uint16_t sv[BN * 128];

    auto load = [&](const uint16_t* src, int64_t ss, int start, int length, uint16_t* dst) {
        const int chunk = tid & 15;
        const bool aligned = !(reinterpret_cast<uintptr_t>(src) & 15u) && !(ss & 7);
        #pragma unroll
        for (int i = 0; i < BN / 8; ++i) {
            const int r = (tid >> 4) + i * 8;
            uint16_t* dp = dst + r * 128 + sdpa_fwd_swz(r, chunk);
            if (start + r < length) {
                const uint16_t* gp = src + (start + r) * ss + chunk * 8;
                if (aligned) sdpa_fwd_cp16(dp, gp);
                else *reinterpret_cast<uint4*>(dp) = sdpa_fwd_ld8_u16(gp);
            } else {
                *reinterpret_cast<uint4*>(dp) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    load(qb, qss, q_block, Lq, sq);
    load(qb, qss, q_block + BN, Lq, sq + BN * 128);
    asm volatile("cp.async.commit_group;\n");
    load(kb, kss, 0, Lk, sk);
    asm volatile("cp.async.commit_group;\n");
    float o[16][4] = {};
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F}, l[2] = {};
    for (int k0 = 0; k0 < kend; k0 += BN) {
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        load(vb, vss, k0, Lk, sv);
        asm volatile("cp.async.commit_group;\n");
        float s[4][4] = {};
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t q0, q1, q2, q3;
            const int qr = warp * 16 + (lane & 15);
            sdpa_fwd_ldm4(q0, q1, q2, q3,
                          sq + qr * 128 + sdpa_fwd_swz(qr, d * 2 + (lane >> 4)));
            #pragma unroll
            for (int j = 0; j < 4; j += 2) {
                int r = j * 8 + (lane & 15);
                uint32_t b0, b1, b2, b3;
                sdpa_fwd_ldm4(b0, b2, b1, b3,
                              sk + r * 128 + sdpa_fwd_swz(r, d * 2 + (lane >> 4)));
                sdpa_fwd_mma<IS_BF16>(s[j][0], s[j][1], s[j][2], s[j][3],
                    q0, q1, q2, q3, b0, b1);
                sdpa_fwd_mma<IS_BF16>(s[j+1][0], s[j+1][1], s[j+1][2], s[j+1][3],
                    q0, q1, q2, q3, b2, b3);
            }
        }
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (k0 + BN < kend) {
            load(kb, kss, k0 + BN, Lk, sk);
            asm volatile("cp.async.commit_group;\n");
        }
        uint32_t p[4][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int limit = IS_CAUSAL ? min(Lk, row + i * 8 + 1) : Lk;
            float top = m[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = k0 + j * 8 + col;
                #pragma unroll
                for (int z = 0; z < 2; ++z) {
                    float& score = s[j][i * 2 + z];
                    score = __fmul_rn(score, scale);
                    if (c + z >= limit)
                        score = -CUDART_INF_F;
                    top = ::fmaxf(top, score);
                }
            }
            top = ::fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
            top = ::fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
            const float center = sdpa_fwd_center(top);
            const float alpha = sdpa_fwd_expf(m[i] - center);
            m[i] = top;
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p0 = sdpa_fwd_expf(s[j][i * 2] - center);
                const float p1 = sdpa_fwd_expf(s[j][i * 2 + 1] - center);
                p[j][i] = pack_pair_16f<IS_BF16>(p0, p1);
                sum += p0 + p1;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            l[i] = ::fmaf(l[i], alpha, sum);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                o[j][i * 2] *= alpha;
                o[j][i * 2 + 1] *= alpha;
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; t += 2) {
            int r = t * 8 + (lane & 15);
            #pragma unroll
            for (int j = 0; j < 16; j += 2) {
                uint32_t b0, b1, b2, b3;
                sdpa_fwd_ldm4_t(b0, b1, b2, b3,
                                sv + r * 128 + sdpa_fwd_swz(r, j + (lane >> 4)));
                sdpa_fwd_mma<IS_BF16>(o[j][0], o[j][1], o[j][2], o[j][3],
                    p[t][0], p[t][1], p[t+1][0], p[t+1][1], b0, b1);
                sdpa_fwd_mma<IS_BF16>(o[j+1][0], o[j+1][1], o[j+1][2], o[j+1][3],
                    p[t][0], p[t][1], p[t+1][0], p[t+1][1], b2, b3);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = row + i * 8;
        if (r < Lq) {
            int64_t off = SEQ_MAJOR ? ((int64_t(b) * Lq + r) * H + h) * 128
                                    : (int64_t(bh) * Lq + r) * 128;
            float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                *reinterpret_cast<uint32_t*>(O + off + j * 8 + col) =
                    pack_pair_16f<IS_BF16>(o[j][2*i] * inv, o[j][2*i+1] * inv);
        }
    }
#else
    (void)Q; (void)qsb; (void)qsh; (void)qss;
    (void)K; (void)ksb; (void)ksh; (void)kss;
    (void)V; (void)vsb; (void)vsh; (void)vss;
    (void)O; (void)H; (void)group_size; (void)Lq; (void)Lk; (void)scale;
#endif
}

// Register-tiled FP32 FA2 for D == 64 (all CUDA SMs; BM=64, BN=32, 35.3 KB SMEM).
template <bool IS_CAUSAL, bool SEQ_MAJOR>
__global__ __launch_bounds__(128, 2) void k_sdpa_fwd_f32_d64(
    const float* __restrict__ Q, int64_t qsb, int64_t qsh, int64_t qss,
    const float* __restrict__ K, int64_t ksb, int64_t ksh, int64_t kss,
    const float* __restrict__ V, int64_t vsb, int64_t vsh, int64_t vss,
    float* __restrict__ O,
    int H, int group_size, int Lq, int Lk, float scale
) {
    const int q_tiles = (Lq + 63) / 64;
    const int bh_count = static_cast<int>(gridDim.x / static_cast<unsigned>(q_tiles));
    const int q_tile_raw = static_cast<int>(blockIdx.x / static_cast<unsigned>(bh_count));
    const int bh = static_cast<int>(blockIdx.x - static_cast<unsigned>(q_tile_raw) * static_cast<unsigned>(bh_count));
    const int q_block = (IS_CAUSAL ? (q_tiles - 1 - q_tile_raw) : q_tile_raw) * 64;
    const int b = bh / H;
    const int h = bh - b * H;
    const int h_kv = (group_size == 1) ? h : (h / group_size);
    const int tid = threadIdx.x;
    const int ty = tid >> 3;
    const int tx = tid & 7;
    const unsigned submask = 0xffu << (tid & 24);

    const float* qb = Q + static_cast<int64_t>(b) * qsb + static_cast<int64_t>(h) * qsh;
    const float* kb = K + static_cast<int64_t>(b) * ksb + static_cast<int64_t>(h_kv) * ksh;
    const float* vb = V + static_cast<int64_t>(b) * vsb + static_cast<int64_t>(h_kv) * vsh;
    const bool q_aligned = ((reinterpret_cast<uintptr_t>(qb) & 15u) == 0) && ((qss & 3LL) == 0);
    const bool k_aligned = ((reinterpret_cast<uintptr_t>(kb) & 15u) == 0) && ((kss & 3LL) == 0);
    const bool v_aligned = ((reinterpret_cast<uintptr_t>(vb) & 15u) == 0) && ((vss & 3LL) == 0);

    __shared__ float sQ[64][68];
    __shared__ float sK[64][36];
    __shared__ float sV[32][68];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 128;
        int r = idx >> 4;
        int c4 = (idx & 15) * 4;
        int qr = q_block + r;
        float4 v = (qr < Lq)
            ? sdpa_fwd_ld4_f32(qb + static_cast<int64_t>(qr) * qss + c4, q_aligned)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sQ[r][c4 + 0] = v.x;
        sQ[r][c4 + 1] = v.y;
        sQ[r][c4 + 2] = v.z;
        sQ[r][c4 + 3] = v.w;
    }

    float o[4][8];
    float m_max[4], l_sum[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        m_max[r] = -CUDART_INF_F;
        l_sum[r] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) o[r][c] = 0.0f;
    }

    const int k_end = IS_CAUSAL ? min(Lk, q_block + 64) : Lk;
    const int k_full_end = IS_CAUSAL ? min(Lk, q_block) : Lk;

    for (int64_t k0 = 0; k0 < k_end; k0 += 32) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int kl = idx >> 4;
            int c4 = (idx & 15) * 4;
            int kr = k0 + kl;
            float4 kv = (kr < Lk)
                ? sdpa_fwd_ld4_f32(kb + static_cast<int64_t>(kr) * kss + c4, k_aligned)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vv = (kr < Lk)
                ? sdpa_fwd_ld4_f32(vb + static_cast<int64_t>(kr) * vss + c4, v_aligned)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sK[c4 + 0][kl] = kv.x; sK[c4 + 1][kl] = kv.y;
            sK[c4 + 2][kl] = kv.z; sK[c4 + 3][kl] = kv.w;
            sV[kl][c4 + 0] = vv.x; sV[kl][c4 + 1] = vv.y;
            sV[kl][c4 + 2] = vv.z; sV[kl][c4 + 3] = vv.w;
        }
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) s[r][c] = 0.0f;

        #pragma unroll
        for (int d = 0; d < 64; ++d) {
            float q0 = sQ[ty * 4 + 0][d];
            float q1 = sQ[ty * 4 + 1][d];
            float q2 = sQ[ty * 4 + 2][d];
            float q3 = sQ[ty * 4 + 3][d];
            float4 kv = *reinterpret_cast<const float4*>(&sK[d][tx * 4]);
            s[0][0] = ::fmaf(q0, kv.x, s[0][0]); s[0][1] = ::fmaf(q0, kv.y, s[0][1]);
            s[0][2] = ::fmaf(q0, kv.z, s[0][2]); s[0][3] = ::fmaf(q0, kv.w, s[0][3]);
            s[1][0] = ::fmaf(q1, kv.x, s[1][0]); s[1][1] = ::fmaf(q1, kv.y, s[1][1]);
            s[1][2] = ::fmaf(q1, kv.z, s[1][2]); s[1][3] = ::fmaf(q1, kv.w, s[1][3]);
            s[2][0] = ::fmaf(q2, kv.x, s[2][0]); s[2][1] = ::fmaf(q2, kv.y, s[2][1]);
            s[2][2] = ::fmaf(q2, kv.z, s[2][2]); s[2][3] = ::fmaf(q2, kv.w, s[2][3]);
            s[3][0] = ::fmaf(q3, kv.x, s[3][0]); s[3][1] = ::fmaf(q3, kv.y, s[3][1]);
            s[3][2] = ::fmaf(q3, kv.z, s[3][2]); s[3][3] = ::fmaf(q3, kv.w, s[3][3]);
        }

        const bool full_tile = (k0 + 32 <= k_full_end);
        if (full_tile) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) s[r][c] *= scale;
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int qr = q_block + ty * 4 + r;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int kc = k0 + tx * 4 + c;
                    if (kc >= Lk || (IS_CAUSAL && kc > qr)) s[r][c] = -CUDART_INF_F;
                    else s[r][c] *= scale;
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float rmax = ::fmaxf(::fmaxf(s[r][0], s[r][1]), ::fmaxf(s[r][2], s[r][3]));
            rmax = ::fmaxf(rmax, __shfl_xor_sync(submask, rmax, 4, 8));
            rmax = ::fmaxf(rmax, __shfl_xor_sync(submask, rmax, 2, 8));
            rmax = ::fmaxf(rmax, __shfl_xor_sync(submask, rmax, 1, 8));
            float new_max = ::fmaxf(m_max[r], rmax);
            if (new_max > -CUDART_INF_F) {
                float alpha = (m_max[r] > -CUDART_INF_F) ? sdpa_fwd_expf(m_max[r] - new_max) : 0.0f;
                m_max[r] = new_max;
                l_sum[r] *= alpha;
                #pragma unroll
                for (int c = 0; c < 8; ++c) o[r][c] *= alpha;
                float psum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float p = sdpa_fwd_expf(s[r][c] - new_max);
                    s[r][c] = p;
                    psum += p;
                }
                psum += __shfl_xor_sync(submask, psum, 4, 8);
                psum += __shfl_xor_sync(submask, psum, 2, 8);
                psum += __shfl_xor_sync(submask, psum, 1, 8);
                l_sum[r] += psum;
            } else {
                s[r][0] = s[r][1] = s[r][2] = s[r][3] = 0.0f;
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float ot0 = 0.0f, ot1 = 0.0f, ot2 = 0.0f, ot3 = 0.0f;
            float ot4 = 0.0f, ot5 = 0.0f, ot6 = 0.0f, ot7 = 0.0f;
            #pragma unroll 1
            for (int src = 0; src < 8; ++src) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int kl = src * 4 + c;
                    float p = __shfl_sync(submask, s[r][c], src, 8);
                    float4 v0 = *reinterpret_cast<const float4*>(&sV[kl][tx * 4]);
                    float4 v1 = *reinterpret_cast<const float4*>(&sV[kl][32 + tx * 4]);
                    ot0 = ::fmaf(p, v0.x, ot0);
                    ot1 = ::fmaf(p, v0.y, ot1);
                    ot2 = ::fmaf(p, v0.z, ot2);
                    ot3 = ::fmaf(p, v0.w, ot3);
                    ot4 = ::fmaf(p, v1.x, ot4);
                    ot5 = ::fmaf(p, v1.y, ot5);
                    ot6 = ::fmaf(p, v1.z, ot6);
                    ot7 = ::fmaf(p, v1.w, ot7);
                }
            }
            o[r][0] += ot0; o[r][1] += ot1; o[r][2] += ot2; o[r][3] += ot3;
            o[r][4] += ot4; o[r][5] += ot5; o[r][6] += ot6; o[r][7] += ot7;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_block + ty * 4 + r;
        if (qr < Lq) {
            float inv = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
            int64_t off = SEQ_MAJOR
                ? ((static_cast<int64_t>(b) * Lq + qr) * H + h) * 64LL
                : (static_cast<int64_t>(bh) * Lq + qr) * 64LL;
            *reinterpret_cast<float4*>(O + off + tx * 4) =
                make_float4(o[r][0] * inv, o[r][1] * inv, o[r][2] * inv, o[r][3] * inv);
            *reinterpret_cast<float4*>(O + off + 32 + tx * 4) =
                make_float4(o[r][4] * inv, o[r][5] * inv, o[r][6] * inv, o[r][7] * inv);
        }
    }
}

// Register-tiled FP32 FA2 for D == 128 (all CUDA SMs; BM=32, BN=32, 128 threads, 40 KiB SMEM).
template <bool IS_CAUSAL, bool SEQ_MAJOR>
__global__ __launch_bounds__(128, 2) void k_sdpa_fwd_f32_d128(
    const float* __restrict__ Q, int64_t qsb, int64_t qsh, int64_t qss,
    const float* __restrict__ K, int64_t ksb, int64_t ksh, int64_t kss,
    const float* __restrict__ V, int64_t vsb, int64_t vsh, int64_t vss,
    float* __restrict__ O,
    int H, int group_size, int Lq, int Lk, float scale
) {
    const int q_tiles = (Lq + 31) / 32;
    const int bh_count = static_cast<int>(gridDim.x / static_cast<unsigned>(q_tiles));
    const int q_tile_raw = static_cast<int>(blockIdx.x / static_cast<unsigned>(bh_count));
    const int bh = static_cast<int>(blockIdx.x - static_cast<unsigned>(q_tile_raw) * static_cast<unsigned>(bh_count));
    const int q_block = (IS_CAUSAL ? (q_tiles - 1 - q_tile_raw) : q_tile_raw) * 32;
    const int b = bh / H;
    const int h = bh - b * H;
    const int h_kv = (group_size == 1) ? h : (h / group_size);
    const int tid = threadIdx.x;
    const int ty = tid >> 4;   // 0..7 (8 row-groups of 4 = 32 rows)
    const int tx = tid & 15;   // 0..15 (16 col-groups of 2 K cols / 8 V cols)
    const unsigned submask = 0xffffu << (tid & 16);

    const float* qb = Q + static_cast<int64_t>(b) * qsb + static_cast<int64_t>(h) * qsh;
    const float* kb = K + static_cast<int64_t>(b) * ksb + static_cast<int64_t>(h_kv) * ksh;
    const float* vb = V + static_cast<int64_t>(b) * vsb + static_cast<int64_t>(h_kv) * vsh;
    const bool q_aligned = ((reinterpret_cast<uintptr_t>(qb) & 15u) == 0) && ((qss & 3LL) == 0);
    const bool k_aligned = ((reinterpret_cast<uintptr_t>(kb) & 15u) == 0) && ((kss & 3LL) == 0);
    const bool v_aligned = ((reinterpret_cast<uintptr_t>(vb) & 15u) == 0) && ((vss & 3LL) == 0);

    // Store transposed Q/K in groups of four rows for vectorized dot products.
    // P holds a full tile, so every warp can reuse probabilities in the PV loop.
    __shared__ __align__(16) float sq[128][36];
    __shared__ __align__(16) union {
        float k[128][36];
        float v[32][128];
    } kv;
    __shared__ __align__(16) float sp[32][32];
    auto transpose_tile = [&](const float* src, int64_t ss, int start, int len,
                              bool aligned, float dst[][36]) {
        #pragma unroll 4
        for (int i = 0; i < 8; ++i) {
            int r = (tid >> 5) + 4 * i;
            int c = (tid & 31) * 4;
            float4 a = start + r < len
                ? sdpa_fwd_ld4_f32(src + (start + r) * ss + c, aligned)
                : make_float4(0, 0, 0, 0);
            dst[c][r] = a.x;
            dst[c+1][r] = a.y;
            dst[c+2][r] = a.z;
            dst[c+3][r] = a.w;
        }
    };
    transpose_tile(qb, qss, q_block, Lq, q_aligned, sq);
    float o[4][8] = {}, l_sum[4] = {};
    float m_max[4] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
    const int k_end = IS_CAUSAL ? min(Lk, q_block + 32) : Lk;
    const int k_full_end = IS_CAUSAL ? min(Lk, q_block) : Lk;
    for (int k0 = 0; k0 < k_end; k0 += 32) {
        transpose_tile(kb, kss, k0, Lk, k_aligned, kv.k);
        __syncthreads();
        float s[4][2] = {};
        #pragma unroll 8
        for (int d = 0; d < 128; ++d) {
            float4 q = *reinterpret_cast<const float4*>(&sq[d][ty * 4]);
            float2 k = *reinterpret_cast<const float2*>(&kv.k[d][tx * 2]);
            s[0][0] = ::fmaf(q.x, k.x, s[0][0]); s[0][1] = ::fmaf(q.x, k.y, s[0][1]);
            s[1][0] = ::fmaf(q.y, k.x, s[1][0]); s[1][1] = ::fmaf(q.y, k.y, s[1][1]);
            s[2][0] = ::fmaf(q.z, k.x, s[2][0]); s[2][1] = ::fmaf(q.z, k.y, s[2][1]);
            s[3][0] = ::fmaf(q.w, k.x, s[3][0]); s[3][1] = ::fmaf(q.w, k.y, s[3][1]);
        }
        __syncthreads();
        #pragma unroll 4
        for (int i = 0; i < 8; ++i) {
            int r = (tid >> 5) + i * 4;
            int c = (tid & 31) * 4;
            *reinterpret_cast<float4*>(&kv.v[r][c]) = k0 + r < Lk
                ? sdpa_fwd_ld4_f32(vb + (k0 + r) * vss + c, v_aligned)
                : make_float4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int kc = k0 + tx * 2 + j;
                s[r][j] = __fmul_rn(s[r][j], scale);
                if (k0 + 32 > k_full_end && (kc >= Lk || (IS_CAUSAL && kc > q_block + ty * 4 + r)))
                    s[r][j] = -CUDART_INF_F;
            }
            float top = ::fmaxf(s[r][0], s[r][1]);
            #pragma unroll
            for (int j = 8; j; j >>= 1)
                top = ::fmaxf(top, __shfl_xor_sync(submask, top, j, 16));
            top = ::fmaxf(m_max[r], top);
            const float center = sdpa_fwd_center(top);
            float alpha = sdpa_fwd_expf(m_max[r] - center);
            m_max[r] = top;
            float p0 = sdpa_fwd_expf(s[r][0] - center);
            float p1 = sdpa_fwd_expf(s[r][1] - center);
            *reinterpret_cast<float2*>(&sp[ty * 4 + r][tx * 2]) = make_float2(p0, p1);
            float sum = p0 + p1;
            #pragma unroll
            for (int j = 8; j; j >>= 1)
                sum += __shfl_xor_sync(submask, sum, j, 16);
            l_sum[r] = ::fmaf(l_sum[r], alpha, sum);
            #pragma unroll
            for (int c = 0; c < 8; ++c) o[r][c] *= alpha;
        }
        __syncthreads();
        #pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            float ot[4][4] = {};
            #pragma unroll 4
            for (int kl = 0; kl < 32; ++kl) {
                float4 vv = *reinterpret_cast<const float4*>(&kv.v[kl][dh * 64 + tx * 4]);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float p = sp[ty * 4 + r][kl];
                    ot[r][0] = ::fmaf(p, vv.x, ot[r][0]);
                    ot[r][1] = ::fmaf(p, vv.y, ot[r][1]);
                    ot[r][2] = ::fmaf(p, vv.z, ot[r][2]);
                    ot[r][3] = ::fmaf(p, vv.w, ot[r][3]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) o[r][dh * 4 + c] += ot[r][c];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_block + ty * 4 + r;
        if (qr < Lq) {
            float inv = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
            int64_t off = SEQ_MAJOR
                ? ((static_cast<int64_t>(b) * Lq + qr) * H + h) * 128LL
                : (static_cast<int64_t>(bh) * Lq + qr) * 128LL;
            *reinterpret_cast<float4*>(O + off + tx * 4) =
                make_float4(o[r][0] * inv, o[r][1] * inv, o[r][2] * inv, o[r][3] * inv);
            *reinterpret_cast<float4*>(O + off + 64 + tx * 4) =
                make_float4(o[r][4] * inv, o[r][5] * inv, o[r][6] * inv, o[r][7] * inv);
        }
    }
}

static inline bool sdpa_fwd_16f_sm80_available(int dev_id) {
    static std::atomic<int> dev_sm80[64];
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0) {
        cudaGetLastError();
        return false;
    }
    const int dev = (dev_id >= 0) ? dev_id : cur_dev;
    if (dev < 0) return false;
    if (dev < 64) {
        const int cached = dev_sm80[dev].load(std::memory_order_acquire);
        if (cached != 0) return cached == 2;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (major < 8) {
        if (dev < 64) dev_sm80[dev].store(1, std::memory_order_release);
        return false;
    }
    // Primary-context contract: fail closed before querying attributes or
    // switching devices if a secondary CUcontext or driver failure is active.
    if (!cuda_is_primary_context(cur_dev)) {
        return false;
    }
    cudaFuncAttributes attr{};
    cudaError_t err = cudaSuccess;
    if (dev == cur_dev) {
        err = cudaFuncGetAttributes(&attr, k_sdpa_fwd_16f_d64<true, false, false>);
    } else {
        // Context-preserving switch to target device's primary context; never
        // replaces an external context and records any restore failure in
        // backend_streams thread-local state.
        PrimaryCtxCleanupScope ctx_scope(dev);
        if (!ctx_scope.active) {
            return false;
        }
        err = cudaFuncGetAttributes(&attr, k_sdpa_fwd_16f_d64<true, false, false>);
    }
    if (dev != cur_dev && !cuda_is_primary_context(cur_dev)) {
        cudaGetLastError();
        cuda_assert_primary_context(cur_dev);
        return false;
    }
    if (err != cudaSuccess) {
        cudaGetLastError();
        if (err == cudaErrorInvalidDeviceFunction || err == cudaErrorNoKernelImageForDevice) {
            if (dev < 64) dev_sm80[dev].store(1, std::memory_order_release);
        }
        return false;
    }
    const bool ok = ((attr.binaryVersion >= 80 || attr.ptxVersion >= 80)
                     && attr.sharedSizeBytes >= 16384);
    if (dev < 64) {
        dev_sm80[dev].store(ok ? 2 : 1, std::memory_order_release);
    }
    return ok;
}

// Carveout is a per-kernel attribute, even for kernels with identical signatures.
// The backend build also supports C++14, so spell out the pointer type.
template <typename KernelPtr, KernelPtr KernelFn>
static inline void configure_sdpa_max_smem() {
    static std::atomic<uint64_t> done_mask{0};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        cudaGetLastError();
        return;
    }
    if (dev < 64) {
        const uint64_t bit = uint64_t{1} << dev;
        if ((done_mask.load(std::memory_order_acquire) & bit) != 0) return;
        cudaError_t err = cudaFuncSetAttribute(
            reinterpret_cast<const void*>(KernelFn),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (err == cudaSuccess)
            done_mask.fetch_or(bit, std::memory_order_release);
        else
            cudaGetLastError();
    }
}

template <bool IS_BF16, bool IS_CAUSAL, bool SEQ_MAJOR>
static inline void launch_sdpa_fwd_16f_t(
    const void* q, const void* k, const void* v, void* out,
    int64_t bh, int Hq, int group_size, int Lq, int Lk, int D,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    float scale, cudaStream_t st
) {
    if (D == 64) {
        auto fn = k_sdpa_fwd_16f_d64<IS_BF16, IS_CAUSAL, SEQ_MAJOR>;
        configure_sdpa_max_smem<decltype(fn), k_sdpa_fwd_16f_d64<IS_BF16, IS_CAUSAL, SEQ_MAJOR>>();
        int64_t q_tiles = (Lq + 63) / 64;
        dim3 grid(static_cast<unsigned int>(bh * q_tiles));
        fn<<<grid, 128, 0, st>>>(
            static_cast<const uint16_t*>(q), q_sb, q_sh, q_ss,
            static_cast<const uint16_t*>(k), k_sb, k_sh, k_ss,
            static_cast<const uint16_t*>(v), v_sb, v_sh, v_ss,
            static_cast<uint16_t*>(out),
            Hq, group_size, Lq, Lk, scale);
    } else {
        auto fn = k_sdpa_fwd_16f_d128<IS_BF16, IS_CAUSAL, SEQ_MAJOR>;
        configure_sdpa_max_smem<decltype(fn), k_sdpa_fwd_16f_d128<IS_BF16, IS_CAUSAL, SEQ_MAJOR>>();
        int64_t q_tiles = (Lq + 63) / 64;
        dim3 grid(static_cast<unsigned int>(bh * q_tiles));
        fn<<<grid, 128, 0, st>>>(
            static_cast<const uint16_t*>(q), q_sb, q_sh, q_ss,
            static_cast<const uint16_t*>(k), k_sb, k_sh, k_ss,
            static_cast<const uint16_t*>(v), v_sb, v_sh, v_ss,
            static_cast<uint16_t*>(out),
            Hq, group_size, Lq, Lk, scale);
    }
}

template <bool IS_CAUSAL, bool SEQ_MAJOR>
static inline void launch_sdpa_fwd_f32_t(
    const void* q, const void* k, const void* v, void* out,
    int64_t bh, int Hq, int group_size, int Lq, int Lk, int D,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    float scale, cudaStream_t st
) {
    if (D == 64) {
        auto fn = k_sdpa_fwd_f32_d64<IS_CAUSAL, SEQ_MAJOR>;
        configure_sdpa_max_smem<decltype(fn), k_sdpa_fwd_f32_d64<IS_CAUSAL, SEQ_MAJOR>>();
        int64_t q_tiles = (Lq + 63) / 64;
        dim3 grid(static_cast<unsigned int>(bh * q_tiles));
        fn<<<grid, 128, 0, st>>>(
            static_cast<const float*>(q), q_sb, q_sh, q_ss,
            static_cast<const float*>(k), k_sb, k_sh, k_ss,
            static_cast<const float*>(v), v_sb, v_sh, v_ss,
            static_cast<float*>(out),
            Hq, group_size, Lq, Lk, scale);
    } else {
        auto fn = k_sdpa_fwd_f32_d128<IS_CAUSAL, SEQ_MAJOR>;
        configure_sdpa_max_smem<decltype(fn), k_sdpa_fwd_f32_d128<IS_CAUSAL, SEQ_MAJOR>>();
        int64_t q_tiles = (Lq + 31) / 32;
        dim3 grid(static_cast<unsigned int>(bh * q_tiles));
        fn<<<grid, 128, 0, st>>>(
            static_cast<const float*>(q), q_sb, q_sh, q_ss,
            static_cast<const float*>(k), k_sb, k_sh, k_ss,
            static_cast<const float*>(v), v_sb, v_sh, v_ss,
            static_cast<float*>(out),
            Hq, group_size, Lq, Lk, scale);
    }
}

} // namespace

bool cuda_fast_sdpa_fwd_supported(int dtype_id, int64_t D, int dev_id) {
    if (D != 64 && D != 128) return false;
    if (dtype_id == 0) return true;
    if (dtype_id == 1 || dtype_id == 2) return sdpa_fwd_16f_sm80_available(dev_id);
    return false;
}

bool cuda_fast_sdpa_fwd(
    const void* q, const void* k, const void* v, void* out,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Lq, int64_t Lk, int64_t D,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int dtype_id, int is_causal, int seq_major_out, float scale
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || Lq <= 0 || Lk <= 0) return false;
    if (Hq % Hkv != 0) return false;
    if (D != 64 && D != 128) return false;
    constexpr int64_t kSdpaMaxSeqLen = 1LL << 20;
    if (!std::isfinite(scale)) return false;
    if (Lq > kSdpaMaxSeqLen || Lk > kSdpaMaxSeqLen || Hq > 0x7fffffffLL) return false;
    if (B > INT64_MAX / Hq) return false;
    const int64_t bh = B * Hq;
    const int64_t q_tiles = (D == 64) ? ((Lq + 63) / 64) : ((Lq + 31) / 32);
    if (bh <= 0 || q_tiles <= 0 || bh > (0x7fffffffLL / q_tiles)) return false;
    if (!cuda_fast_sdpa_fwd_supported(dtype_id, D, -1)) return false;

    const int group_size = static_cast<int>(Hq / Hkv);
    const cudaStream_t st = fast_ops_stream();
    const bool causal = (is_causal != 0);
    const bool sm = (seq_major_out != 0);

    if (dtype_id == 0) {
        if (causal) {
            if (sm) launch_sdpa_fwd_f32_t<true, true>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
            else    launch_sdpa_fwd_f32_t<true, false>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
        } else {
            if (sm) launch_sdpa_fwd_f32_t<false, true>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
            else    launch_sdpa_fwd_f32_t<false, false>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
        }
    } else if (dtype_id == 1) {
        if (causal) {
            if (sm) launch_sdpa_fwd_16f_t<false, true, true>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
            else    launch_sdpa_fwd_16f_t<false, true, false>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
        } else {
            if (sm) launch_sdpa_fwd_16f_t<false, false, true>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
            else    launch_sdpa_fwd_16f_t<false, false, false>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
        }
    } else if (dtype_id == 2) {
        if (causal) {
            if (sm) launch_sdpa_fwd_16f_t<true, true, true>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
            else    launch_sdpa_fwd_16f_t<true, true, false>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
        } else {
            if (sm) launch_sdpa_fwd_16f_t<true, false, true>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
            else    launch_sdpa_fwd_16f_t<true, false, false>(q, k, v, out, bh, (int)Hq, group_size, (int)Lq, (int)Lk, (int)D, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, scale, st);
        }
    } else {
        return false;
    }
    checkCudaErrors(cudaGetLastError());
    return true;
}

} // namespace jittor

namespace jittor {
namespace contraction {
using Args = TileContractionArgs;

#if defined(JT_CONTRACTION_LT)
// The core links only cudart. Reuse the optional Lt library loaded by
// compile_extern, without making CUDA installations depend on cuBLASLt.
struct Lt {
    template<class Fn>
    static Fn symbol(const char* name) {
        return reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT,name));
    }
    decltype(&cublasLtCreate) create = symbol<decltype(create)>("cublasLtCreate");
    decltype(&cublasLtDestroy) destroy = symbol<decltype(destroy)>("cublasLtDestroy");
    decltype(&cublasLtMatrixLayoutInit_internal) layout =
        symbol<decltype(layout)>("cublasLtMatrixLayoutInit_internal");
    decltype(&cublasLtMatmulDescInit_internal) init =
        symbol<decltype(init)>("cublasLtMatmulDescInit_internal");
    decltype(&cublasLtMatmulDescSetAttribute) set =
        symbol<decltype(set)>("cublasLtMatmulDescSetAttribute");
    decltype(&cublasLtMatmul) mm = symbol<decltype(mm)>("cublasLtMatmul");
    cublasLtHandle_t handle = nullptr;

    Lt() {
        if (create && destroy && layout && init && set && mm)
            USER_CHECK(create(&handle) == CUBLAS_STATUS_SUCCESS) << "cuBLASLt initialization failed";
    }
    ~Lt() { if (handle) destroy(handle); }

    bool run(const Args& p, cudaStream_t stream) const {
        if (!handle) return false;
        // Column major Y^T = W X^T + residual^T, bias along rows.
        cudaDataType_t type = p.dtype == 0 ? CUDA_R_32F : p.dtype == 1 ? CUDA_R_16F : CUDA_R_16BF;
        cublasLtMatrixLayoutOpaque_t w, x, y;
        cublasLtMatmulDescOpaque_t op;
        cublasOperation_t trans = CUBLAS_OP_T;
        cublasLtEpilogue_t ep = p.act ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
        USER_CHECK(!layout(&w,sizeof(w),type,p.k,p.n,p.k) &&
                   !layout(&x,sizeof(x),type,p.k,p.m,p.k) &&
                   !layout(&y,sizeof(y),type,p.n,p.m,p.n) &&
                   !init(&op,sizeof(op),CUBLAS_COMPUTE_32F,CUDA_R_32F) &&
                   !set(&op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)) &&
                   !set(&op,CUBLASLT_MATMUL_DESC_EPILOGUE,&ep,sizeof(ep)) &&
                   !set(&op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&p.bias,sizeof(p.bias)))
            << "Invalid cuBLASLt contraction descriptors";
        const float alpha = 1.f, beta = p.residual ? 1.f : 0.f;
        auto rc = mm(handle,&op,&alpha,p.b,&w,p.a,&x,&beta,p.residual ? p.residual : p.out,
                     &y,p.out,&y,nullptr,nullptr,0,stream);
        if (rc == CUBLAS_STATUS_NOT_SUPPORTED) return false;
        USER_CHECK(rc == CUBLAS_STATUS_SUCCESS) << "cuBLASLt contraction failed" << int(rc);
        return true;
    }
};
#endif

__device__ inline int64_t boundary(const Args& p, int e) {
    return p.wide_offsets ? static_cast<const int64_t*>(p.offsets)[e]
                          : static_cast<const int*>(p.offsets)[e];
}

// Validate all intervals in the first CTAs, including intervals with no
// output tiles. Every CTA also checks its own bounds before dereferencing.
__device__ inline void validate(const Args& p) {
    if (!p.offsets) return;
    int total = p.weight_grad ? p.k : p.m;
    for (int64_t e = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; e < p.groups;
         e += int64_t(gridDim.x)*blockDim.x) {
        int64_t lo = boundary(p,e), hi = boundary(p,e+1);
        if (lo < 0 || hi < lo || hi > total || (!e && lo) || (e+1 == p.groups && hi != total))
            __trap();
    }
}

struct Block {
    int e, row, col, m, k;
    int64_t a, b, y;
};

// The prefix floor(offset[e]/64)+e increases strictly, even across
// empty experts. It reserves at most one extra CTA row per expert.
// dW has fixed output tiles and variable reduction bounds instead.
__device__ inline bool locate(Args p, Block& t) {
    validate(p);
    if (!p.n || !p.m) return false;
    int width = 1+(p.n-1)/64;
    int tile = blockIdx.x / width;
    t.col = (blockIdx.x % width)*64;
    int first = 0;
    t.m = p.m;
    t.k = p.k;
    if (p.offsets && !p.weight_grad) {
        int lo = 0, hi = p.groups;
        while (hi-lo > 1) {
            int mid = lo+(hi-lo)/2;
            if (boundary(p,mid)/64+mid <= tile) lo = mid;
            else hi = mid;
        }
        t.e = lo;
        int64_t l = boundary(p,lo), h = boundary(p,lo+1);
        if (l < 0 || h < l || h > p.m) return false;
        first = int(l);
        t.m = int(h-l);
        tile -= lo+first/64;
        if (tile < 0 || tile > t.m/64) return false;
        t.row = tile*64;
    } else {
        int height = 1+(p.m-1)/64;
        t.e = tile/height;
        t.row = (tile%height)*64;
        if (p.weight_grad) {
            int64_t l = boundary(p,t.e), h = boundary(p,t.e+1);
            if (l < 0 || h < l || h > p.k) return false;
            first = int(l);
            t.k = int(h-l);
        }
    }
    int64_t base = p.offsets && !p.weight_grad ? first : int64_t(t.e)*t.m;
    t.a = p.weight_grad ? int64_t(first)*t.m : base*t.k;
    t.b = (p.weight_grad ? first : int64_t(t.e)*t.k)*p.n;
    t.y = base*p.n;
    return t.row < t.m;
}

template<int D> using Data = typename std::conditional<D == 0, float, uint16_t>::type;

template<int D>
__device__ __forceinline__ float load(const void* ptr, int64_t i) {
    auto x = static_cast<const Data<D>*>(ptr)[i];
    if constexpr (D == 0) return x;
    if constexpr (D == 1) return fp16_bits_to_f32(x);
    return bf16_bits_to_f32(x);
}

template<int D>
__device__ __forceinline__ void store(void* ptr, int64_t i, float v) {
    if constexpr (D == 0) static_cast<float*>(ptr)[i] = v;
    else static_cast<uint16_t*>(ptr)[i] = D == 1 ? f32_to_fp16_bits(v) : f32_to_bf16_bits(v);
}

template<int D>
__device__ __forceinline__ float finish_val(const Args& p, int e, int64_t i, int j, float x) {
    if (p.bias) x += load<D>(p.bias, (p.offsets ? int64_t(e)*p.n : 0)+j);
    if (p.residual) x += load<D>(p.residual,i);
    if (p.saved) {
        if (p.act == 1) static_cast<uint8_t*>(p.saved)[i] = (x <= 0.f) ? uint8_t(0) : uint8_t(1);
        else static_cast<float*>(p.saved)[i] = x;
    }
    float dy = p.upstream ? load<D>(p.upstream,i) : 0;
    if (p.act == 1) {
        x = x <= 0 ? 0 : (p.upstream ? dy : x);
    } else if (p.act == 2) {
        float cdf = 0.5f*erfcf(-0.7071067811865475f*x);
        x = p.upstream ? dy*(cdf + x*0.3989422804014327f*expf(-0.5f*x*x)) : x*cdf;
    } else if (p.act == 3) {
        float s = __fdiv_rn(1.f,1.f+expf(-x));
        x = p.upstream ? dy*s*(1.f+x*(1.f-s)) : x*s;
    } else if (p.upstream) x = dy;
    return x;
}

template<int D>
__device__ __forceinline__ void finish(const Args& p, int e, int64_t i, int j, float x) {
    store<D>(p.out,i,finish_val<D>(p,e,i,j,x));
}

template<int D>
__global__ void column_sum(Args p) {
    validate(p);
    if (!p.n) return;
    int width = 1+(p.n-1)/128;
    int e = blockIdx.x/width, col = (blockIdx.x%width)*128 + threadIdx.x;
    if (col >= p.n) return;
    int64_t l = p.offsets ? boundary(p,e) : 0;
    int64_t h = p.offsets ? boundary(p,e+1) : p.m;
    if (l < 0 || h < l || h > p.m) return;
    float sum = 0;
    for (int64_t i = l; i < h; ++i) sum += load<D>(p.a,i*p.n+col);
    store<D>(p.out,int64_t(e)*p.n+col,sum);
}

// Warp per output channel for contiguous short decode. Reuse each
// 128-bit weight load for up to four input rows.
template<int D, int Rows>
__global__ void decode(Args p) {
    int col = blockIdx.x*4+(threadIdx.x>>5), lane = threadIdx.x&31;
    if (col >= p.n) return;
    constexpr int V = 16/sizeof(Data<D>);
    int64_t base = int64_t(blockIdx.y)*p.m+blockIdx.z*Rows;
    auto a = static_cast<const Data<D>*>(p.a)+base*p.k;
    auto w = static_cast<const Data<D>*>(p.b)+(int64_t(blockIdx.y)*p.n+col)*p.k;
    float sums[Rows] = {};
    for (int i = lane*V; i < p.k; i += 32*V) {
        uint4 b = *reinterpret_cast<const uint4*>(w+i);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            uint4 x = *reinterpret_cast<const uint4*>(a+int64_t(r)*p.k+i);
            #pragma unroll
            for (int j = 0; j < V; ++j) sums[r] = fmaf(load<D>(&x,j),load<D>(&b,j),sums[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        for (int d = 16; d; d >>= 1) sums[r] += __shfl_down_sync(0xffffffff,sums[r],d);
        if (!lane) finish<D>(p,blockIdx.y,(base+r)*p.n+col,col,sums[r]);
    }
}

// Store both operands as [reduction, output] in shared memory. The
// 65-wide pitch makes the transposing write conflict-free.
template<int D>
__device__ inline void stage_float(float sm[][65], const void* src, int64_t base,
                                   int start, int rows, int k, int step, bool trans) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int idx = threadIdx.x+q*256;
        int row = trans ? idx%64 : idx/16;
        int d = trans ? idx/64 : idx%16;
        int i = start+row, j = step+d;
        int64_t off = trans ? int64_t(j)*rows+i : int64_t(i)*k+j;
        sm[d][row] = i < rows && j < k ? load<D>(src,base+off) : 0.f;
    }
}

template<int D>
__global__ void fma_tiles(Args p) {
    Block t;
    if (!locate(p,t)) return;
    __shared__ float a[16][65], b[16][65];
    float c[4][4] = {};
    int r = threadIdx.x/16, s = threadIdx.x%16;
    for (int l = 0; l < t.k; l += 16) {
        stage_float<D>(a,p.a,t.a,t.row,t.m,t.k,l,p.ta);
        stage_float<D>(b,p.b,t.b,t.col,p.n,t.k,l,!p.tb);
        __syncthreads();
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    c[i][j] = fmaf(a[d][r+i*16],b[d][s+j*16],c[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int row = t.row+r+i*16, col = t.col+s+j*16;
            if (row < t.m && col < p.n)
                finish<D>(p,t.e,t.y+int64_t(row)*p.n+col,col,c[i][j]);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Keep the global layout through shared memory. ldmatrix.trans handles
// the physical transpose for dW/dX without strided global loads.
__device__ __forceinline__ void stage_half(uint16_t* sm, const void* src, int64_t base,
                                          int start, int rows, int k, int step, bool trans) {
    const auto* x = static_cast<const uint16_t*>(src)+base;
    int pitch = trans ? 72 : 40;
    int stride = trans ? rows : k;
    int size = trans ? k : rows;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        int idx = threadIdx.x+q*128;
        int row = trans ? idx/8 : idx/4;
        int col = (trans ? idx%8 : idx%4)*8;
        int i = (trans ? step : start)+row, j = (trans ? start : step)+col;
        int64_t pos = int64_t(i)*stride+j;
        uint4 vec = {};
        if (i < size && j < stride) {
            if (stride-j >= 8 && is_aligned16(x+pos))
                vec = *reinterpret_cast<const uint4*>(x+pos);
            else {
                #pragma unroll
                for (int l = 0; l < 8; ++l)
                    if (j+l < stride) reinterpret_cast<uint16_t*>(&vec)[l] = x[pos+l];
            }
        }
        *reinterpret_cast<uint4*>(sm+row*pitch+col) = vec;
    }
}

__device__ __forceinline__ void fragment(uint32_t* f, const uint16_t* sm,
                                         int row, int k, bool trans) {
    int lane = threadIdx.x&31;
    // Each group of eight lanes supplies eight 16-byte aligned rows.
    // Keep quadrant order (00,10,01,11) for both layouts.
    int i = row+(lane&8), j = k+((lane>>4)*8);
    if (trans) sdpa_fwd_ldm4_t(f[0],f[1],f[2],f[3],sm+(j+(lane&7))*72+i);
    else sdpa_fwd_ldm4(f[0],f[1],f[2],f[3],sm+(i+(lane&7))*40+j);
}
#endif

// General SM80+ fallback for unaligned pointers or odd physical strides.
template<int D>
__global__ void mma_tiles(Args p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    Block t{};
    if (!locate(p,t)) return;
    __shared__ __align__(16) uint16_t sa[64*40], sb[64*40];
    int row = (threadIdx.x>>6)*32, col = ((threadIdx.x>>5)&1)*32;
    float c[2][4][4] = {};
    for (int l = 0; l < t.k; l += 32) {
        stage_half(sa,p.a,t.a,t.row,t.m,t.k,l,p.ta);
        stage_half(sb,p.b,t.b,t.col,p.n,t.k,l,!p.tb);
        __syncthreads();
        #pragma unroll
        for (int d = 0; d < 32; d += 16) {
            uint32_t x[2][4], w[2][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                fragment(x[i],sa,row+i*16,d,p.ta);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                fragment(w[i],sb,col+i*16,d,!p.tb);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    auto& v = c[i][j];
                    sdpa_fwd_mma<D == 2>(v[0],v[1],v[2],v[3],
                        x[i][0],x[i][1],x[i][2],x[i][3],w[j/2][j%2],w[j/2][j%2+2]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                int r = t.row+row+i*16+(threadIdx.x%32)/4+v/2*8;
                int s = t.col+col+j*8+(threadIdx.x%4)*2+v%2;
                if (r < t.m && s < p.n)
                    finish<D>(p,t.e,t.y+int64_t(r)*p.n+s,s,c[i][j][v]);
            }
        }
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_zfill16(
    void* smem_ptr, const void* gmem_ptr, bool valid
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory");
}

// Generalized BM/BN tile locator with expert-local 2D L2 CTA swizzling.
template<int BM, int BN>
__device__ __forceinline__ bool locate_async(const Args& p, Block& t) {
    validate(p);
    if (!p.n || !p.m) return false;
    const int width = 1 + (p.n - 1) / BN;
    constexpr int GroupM = 8;
    const int group_size = GroupM * width;
    if (p.offsets && !p.weight_grad) {
        const int tile = blockIdx.x / width;
        int lo = 0, hi = p.groups;
        while (hi - lo > 1) {
            int mid = lo + (hi - lo) / 2;
            if (boundary(p, mid) / BM + mid <= tile) lo = mid;
            else hi = mid;
        }
        t.e = lo;
        const int64_t l = boundary(p, lo), h = boundary(p, lo + 1);
        if (l < 0 || h < l || h > p.m) return false;
        const int first = int(l);
        t.m = int(h - l);
        t.k = p.k;
        const int64_t base_tile = l / BM + lo;
        const int64_t next_tile = h / BM + lo + 1;
        if (tile < base_tile || tile >= next_tile) return false;
        const int e_rows = int(next_tile - base_tile);
        const int local = int(int64_t(blockIdx.x) - base_tile * width);
        const int first_m = (local / group_size) * GroupM;
        const int group_m = min(e_rows - first_m, GroupM);
        const int in_group = local % group_size;
        t.row = (first_m + (in_group % group_m)) * BM;
        t.col = (in_group / group_m) * BN;
        t.a = int64_t(first) * t.k;
        t.b = int64_t(t.e) * t.k * p.n;
        t.y = int64_t(first) * p.n;
        return t.row < t.m;
    }
    const int height = 1 + (p.m - 1) / BM;
    const int tiles_per_group = height * width;
    t.e = blockIdx.x / tiles_per_group;
    const int local = blockIdx.x % tiles_per_group;
    const int first_m = (local / group_size) * GroupM;
    const int group_m = min(height - first_m, GroupM);
    const int in_group = local % group_size;
    t.row = (first_m + (in_group % group_m)) * BM;
    t.col = (in_group / group_m) * BN;
    t.m = p.m;
    t.k = p.k;
    int first = 0;
    if (p.weight_grad) {
        const int64_t l = boundary(p, t.e), h = boundary(p, t.e + 1);
        if (l < 0 || h < l || h > p.k) return false;
        first = int(l);
        t.k = int(h - l);
    }
    const int64_t base = int64_t(t.e) * t.m;
    t.a = p.weight_grad ? int64_t(first) * t.m : base * t.k;
    t.b = (p.weight_grad ? int64_t(first) : int64_t(t.e) * t.k) * p.n;
    t.y = base * p.n;
    return t.row < t.m;
}

// Coalesced 16-byte cp.async.cg staging into XOR-swizzled shared memory.
// Precondition: leading physical dim is a multiple of 8 and src+base is 16B aligned.
template<int TileM, int BK, int Threads, bool ForceNoTrans>
__device__ __forceinline__ void stage_async(
    uint16_t* sm, const void* src, int64_t base,
    int start, int rows, int k, int step, bool trans_rt
) {
    constexpr int TotalChunks = (TileM * BK) >> 3;
    constexpr int Iters = TotalChunks / Threads;
    static_assert(TotalChunks % Threads == 0, "TotalChunks must divide Threads");
    const uint16_t* x = static_cast<const uint16_t*>(src) + base;
    const bool trans = ForceNoTrans ? false : trans_rt;
    if (trans) {
        constexpr int cpr = TileM >> 3;
        #pragma unroll
        for (int q = 0; q < Iters; ++q) {
            const int idx = threadIdx.x + q * Threads;
            const int sr = idx / cpr;
            const int c = idx % cpr;
            const int i = step + sr;
            const int j = start + (c << 3);
            const bool valid = (i < k) && (j < rows);
            const int64_t pos = valid ? (int64_t(i) * rows + j) : 0;
            const int off = sr * TileM + ((c ^ (sr & 7)) << 3);
            cp_async_cg_zfill16(sm + off, x + pos, valid);
        }
    } else {
        constexpr int cpr = BK >> 3;
        #pragma unroll
        for (int q = 0; q < Iters; ++q) {
            const int idx = threadIdx.x + q * Threads;
            const int sr = idx / cpr;
            const int c = idx % cpr;
            const int i = start + sr;
            const int j = step + (c << 3);
            const bool valid = (i < rows) && (j < k);
            const int64_t pos = valid ? (int64_t(i) * k + j) : 0;
            const int swz = (BK == 32) ? (c ^ ((sr >> 1) & 3)) : (c ^ (sr & 7));
            const int off = sr * BK + (swz << 3);
            cp_async_cg_zfill16(sm + off, x + pos, valid);
        }
    }
}

template<int TileM, int BK, bool ForceNoTrans>
__device__ __forceinline__ void fragment_swz(
    uint32_t* f, const uint16_t* sm, int row, int k, bool trans_rt
) {
    const int lane = threadIdx.x & 31;
    const int i = row + (lane & 8);
    const int j = k + ((lane >> 4) * 8);
    const bool trans = ForceNoTrans ? false : trans_rt;
    if (trans) {
        const int sr = j + (lane & 7);
        const int c = i >> 3;
        const int off = sr * TileM + ((c ^ (sr & 7)) << 3);
        sdpa_fwd_ldm4_t(f[0], f[1], f[2], f[3], sm + off);
    } else {
        const int sr = i + (lane & 7);
        const int c = j >> 3;
        const int swz = (BK == 32) ? (c ^ ((sr >> 1) & 3)) : (c ^ (sr & 7));
        const int off = sr * BK + (swz << 3);
        sdpa_fwd_ldm4(f[0], f[1], f[2], f[3], sm + off);
    }
}
#endif

// Multi-stage cp.async + XOR-swizzle Tensor-Core kernel covering dense, batched,
// and ragged grouped forward / dX / dW contractions for aligned FP16/BF16 operands.
template<int D, int BM, int BN, int BK, int Stages, bool IsNT=false, bool DynSmem=false>
__global__ __launch_bounds__((BM == 128) ? 256 : 128, DynSmem ? 1 : 2)
void mma_async(Args p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int Threads = (BM == 128) ? 256 : 128;
    constexpr int WarpN = BN / 2;
    constexpr int NCols = WarpN / 8;
    Block t{};
    if (!locate_async<BM, BN>(p, t)) return;

    uint16_t* sa_base;
    uint16_t* sb_base;
    if constexpr (DynSmem) {
        extern __shared__ __align__(16) uint16_t dyn_smem[];
        sa_base = dyn_smem;
        sb_base = dyn_smem + Stages * BM * BK;
    } else {
        __shared__ __align__(16) uint16_t sa_static[Stages * BM * BK];
        __shared__ __align__(16) uint16_t sb_static[Stages * BN * BK];
        sa_base = sa_static;
        sb_base = sb_static;
    }
    auto sa = [&](int s) -> uint16_t* { return sa_base + s * (BM * BK); };
    auto sb = [&](int s) -> uint16_t* { return sb_base + s * (BN * BK); };

    const int num_k = t.k ? 1 + (t.k - 1) / BK : 0;
    #pragma unroll
    for (int s = 0; s < Stages - 1; ++s) {
        if (s < num_k) {
            stage_async<BM, BK, Threads, IsNT>(sa(s), p.a, t.a, t.row, t.m, t.k, s * BK, p.ta);
            stage_async<BN, BK, Threads, IsNT>(sb(s), p.b, t.b, t.col, p.n, t.k, s * BK, !p.tb);
        }
        // Unconditional commit (even for empty stages) ages earlier real groups
        // so cp.async.wait_group<Stages-2> drains cleanly when num_k < Stages-1.
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const int warp_id = threadIdx.x >> 5;
    const int row = (warp_id >> 1) * 32;
    const int col = (warp_id & 1) * WarpN;
    float c[2][NCols][4] = {};

    for (int kt = 0; kt < num_k; ++kt) {
        const int cur = kt % Stages;
        const int nxt_kt = kt + Stages - 1;
        const int nxt = nxt_kt % Stages;
        if constexpr (Stages == 3) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        if (nxt_kt < num_k) {
            stage_async<BM, BK, Threads, IsNT>(sa(nxt), p.a, t.a, t.row, t.m, t.k, nxt_kt * BK, p.ta);
            stage_async<BN, BK, Threads, IsNT>(sb(nxt), p.b, t.b, t.col, p.n, t.k, nxt_kt * BK, !p.tb);
        }
        // Keep commit count aligned with wait_group<Stages-2> across tail iterations.
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        const uint16_t* a = sa(cur);
        const uint16_t* b = sb(cur);
        #pragma unroll
        for (int d = 0; d < BK; d += 16) {
            uint32_t x[2][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                fragment_swz<BM, BK, IsNT>(x[i], a, row + i * 16, d, p.ta);
            #pragma unroll
            for (int strip = 0; strip < NCols; strip += 4) {
                uint32_t w[2][4];
                #pragma unroll
                for (int kq = 0; kq < 2; ++kq)
                    fragment_swz<BN, BK, IsNT>(w[kq], b, col + (strip + kq * 2) * 8, d, !p.tb);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        auto& v = c[i][strip + j];
                        sdpa_fwd_mma<D == 2>(
                            v[0], v[1], v[2], v[3],
                            x[i][0], x[i][1], x[i][2], x[i][3],
                            w[j >> 1][j & 1], w[j >> 1][(j & 1) + 2]);
                    }
                }
            }
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int lane_r = lane >> 2;
    const int lane_c = (lane & 3) * 2;
    const bool aligned_out4 = ((p.n & 1) == 0) && ((reinterpret_cast<uintptr_t>(p.out) & 3) == 0);
    const bool simple_ep = !p.bias && !p.residual && !p.upstream && !p.act && !p.saved;
    auto* out16 = static_cast<uint16_t*>(p.out);

    if (simple_ep && aligned_out4) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r0 = t.row + row + i * 16 + lane_r;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int j = 0; j < NCols; ++j) {
                const int s = t.col + col + j * 8 + lane_c;
                if (s < p.n) {
                    if (r0 < t.m)
                        *reinterpret_cast<uint32_t*>(out16 + t.y + int64_t(r0) * p.n + s) =
                            pack_pair_16f<D == 2>(c[i][j][0], c[i][j][1]);
                    if (r1 < t.m)
                        *reinterpret_cast<uint32_t*>(out16 + t.y + int64_t(r1) * p.n + s) =
                            pack_pair_16f<D == 2>(c[i][j][2], c[i][j][3]);
                }
            }
        }
    } else if (aligned_out4) {
        auto finish_pair = [&](int64_t idx, int s, float v0, float v1) -> uint32_t {
            if (p.bias) {
                const int64_t bi = (p.offsets ? int64_t(t.e) * p.n : 0) + s;
                v0 += load<D>(p.bias, bi);
                v1 += load<D>(p.bias, bi + 1);
            }
            if (p.residual) {
                v0 += load<D>(p.residual, idx);
                v1 += load<D>(p.residual, idx + 1);
            }
            if (p.saved) {
                if (p.act == 1) {
                    const uint8_t m0 = (v0 <= 0.f) ? uint8_t(0) : uint8_t(1);
                    const uint8_t m1 = (v1 <= 0.f) ? uint8_t(0) : uint8_t(1);
                    auto* mp = static_cast<uint8_t*>(p.saved) + idx;
                    if ((reinterpret_cast<uintptr_t>(mp) & 1) == 0)
                        *reinterpret_cast<uint16_t*>(mp) = uint16_t(m0) | (uint16_t(m1) << 8);
                    else { mp[0] = m0; mp[1] = m1; }
                } else {
                    auto* fp = static_cast<float*>(p.saved) + idx;
                    if ((reinterpret_cast<uintptr_t>(fp) & 7) == 0)
                        *reinterpret_cast<float2*>(fp) = make_float2(v0, v1);
                    else { fp[0] = v0; fp[1] = v1; }
                }
            }
            auto apply = [&](float x, int64_t i) -> float {
                float dy = p.upstream ? load<D>(p.upstream, i) : 0.f;
                if (p.act == 1) return x <= 0.f ? 0.f : (p.upstream ? dy : x);
                if (p.act == 2) {
                    float cdf = 0.5f * erfcf(-0.7071067811865475f * x);
                    return p.upstream ? dy * (cdf + x * 0.3989422804014327f * expf(-0.5f * x * x)) : x * cdf;
                }
                if (p.act == 3) {
                    float sig = __fdiv_rn(1.f, 1.f + expf(-x));
                    return p.upstream ? dy * sig * (1.f + x * (1.f - sig)) : x * sig;
                }
                return p.upstream ? dy : x;
            };
            return pack_pair_16f<D == 2>(apply(v0, idx), apply(v1, idx + 1));
        };
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r0 = t.row + row + i * 16 + lane_r;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int j = 0; j < NCols; ++j) {
                const int s = t.col + col + j * 8 + lane_c;
                if (s < p.n) {
                    if (r0 < t.m) {
                        const int64_t idx = t.y + int64_t(r0) * p.n + s;
                        *reinterpret_cast<uint32_t*>(out16 + idx) =
                            finish_pair(idx, s, c[i][j][0], c[i][j][1]);
                    }
                    if (r1 < t.m) {
                        const int64_t idx = t.y + int64_t(r1) * p.n + s;
                        *reinterpret_cast<uint32_t*>(out16 + idx) =
                            finish_pair(idx, s, c[i][j][2], c[i][j][3]);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < NCols; ++j) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int r = t.row + row + i * 16 + lane_r + (v >> 1) * 8;
                    const int s = t.col + col + j * 8 + lane_c + (v & 1);
                    if (r < t.m && s < p.n)
                        finish<D>(p, t.e, t.y + int64_t(r) * p.n + s, s, c[i][j][v]);
                }
            }
        }
    }
#endif
}

template<int D>
bool launch_128_bk64_nt(const Args& p, int blocks, cudaStream_t stream) {
    constexpr size_t smem_bytes = 2 * (128 * 64 + 128 * 64) * sizeof(uint16_t);  // 65536
    static std::atomic<int8_t> dev_state[64]{};
    int dev = 0;
    cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess) {
        checkCudaErrors(dev_err);
        return false;
    }
    if (dev < 0 || dev >= 64) return false;
    int8_t st = dev_state[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int max_optin = 0;
        cudaError_t attr_err = cudaDeviceGetAttribute(
            &max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (attr_err != cudaSuccess) {
            checkCudaErrors(attr_err);
            return false;
        }
        if (max_optin < int(smem_bytes)) {
            dev_state[dev].store(-1, std::memory_order_release);
            return false;
        }
        cudaError_t err = cudaFuncSetAttribute(
            mma_async<D, 128, 128, 64, 2, true, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(smem_bytes));
        if (err == cudaSuccess) {
            st = 1;
            dev_state[dev].store(st, std::memory_order_release);
        } else if (err == cudaErrorInvalidValue || err == cudaErrorNotSupported) {
            // Clear only recognized shared-memory capability rejections and cache fallback.
            (void)cudaGetLastError();
            st = -1;
            dev_state[dev].store(st, std::memory_order_release);
        } else {
            // Propagate unexpected or prior async CUDA failures without caching rejection.
            checkCudaErrors(err);
            return false;
        }
    }
    if (st < 0) return false;
    mma_async<D, 128, 128, 64, 2, true, true><<<blocks, 256, smem_bytes, stream>>>(p);
    return true;
}

// A warp computes four strips of 8x8 register tiles. In the aligned
// case each half-warp fetches consecutive float4s; prefetch the next
// stage into registers while the current one is consumed.
__device__ __forceinline__ float4 fetch4(const float* x, int width, int rows,
                                         int row, int col, bool trans, int part) {
    int i = threadIdx.x+part*64;
    int r = row+(trans ? (i%16)*4 : i/2);
    int k = col+(trans ? i/16 : (i%2)*4);
    if (r >= rows || k >= width) return make_float4(0,0,0,0);
    int64_t off = trans ? int64_t(k)*rows+r : int64_t(r)*width+k;
    return *reinterpret_cast<const float4*>(x+off);
}

__device__ __forceinline__ void scatter4(float sm[][68], float4 v, bool trans, int part) {
    int i = threadIdx.x+part*64;
    if (trans) {
        *reinterpret_cast<float4*>(&sm[i/16][(i%16)*4]) = v;
    } else {
        int d = i%2*4, r = i/2;
        sm[d][r] = v.x;
        sm[d+1][r] = v.y;
        sm[d+2][r] = v.z;
        sm[d+3][r] = v.w;
    }
}

__global__ void aligned_fma(Args p) {
    Block t;
    if (!locate(p,t)) return;
    __shared__ __align__(16) float a[2][8][68], b[2][8][68];
    const float* x = static_cast<const float*>(p.a)+t.a;
    const float* w = static_cast<const float*>(p.b)+t.b;
    float c[8][8] = {};
    int row = threadIdx.x/8*4, col = threadIdx.x%8*4;
    float4 u[2], v[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = fetch4(x,t.k,t.m,t.row,0,p.ta,i);
        v[i] = fetch4(w,t.k,p.n,t.col,0,!p.tb,i);
    }
    for (int l = 0; l < t.k; l += 8) {
        int buf = l/8%2;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            scatter4(a[buf],u[i],p.ta,i);
            scatter4(b[buf],v[i],!p.tb,i);
            u[i] = fetch4(x,t.k,t.m,t.row,l+8,p.ta,i);
            v[i] = fetch4(w,t.k,p.n,t.col,l+8,!p.tb,i);
        }
        __syncthreads();
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float f = a[buf][d][row+i%4+(i/4)*32];
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    c[i][j] = fmaf(f,b[buf][d][col+j%4+(j/4)*32],c[i][j]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = t.row+row+i%4+(i/4)*32;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int s = t.col+col+j%4+(j/4)*32;
            if (r < t.m && s < p.n)
                finish<0>(p,t.e,t.y+int64_t(r)*p.n+s,s,c[i][j]);
        }
    }
}

// Full 128x128 tiles reuse each operand twice as much as 64x64.
// Use only when there are enough tiles to fill the GPU.
__global__ void dense_fma(Args p) {
    __shared__ __align__(16) float a[2][8][132], b[2][8][132];
    int row = blockIdx.y*128, col = blockIdx.x*128;
    int r = threadIdx.x/16*4, s = threadIdx.x%16*4;
    int lane = threadIdx.x/2, d = threadIdx.x%2*4;
    const auto* x = static_cast<const float*>(p.a)+int64_t(row+lane)*p.k+d;
    const auto* w = static_cast<const float*>(p.b)+int64_t(col+lane)*p.k+d;
    float4 u = *reinterpret_cast<const float4*>(x);
    float4 v = *reinterpret_cast<const float4*>(w);
    float c[8][8] = {};
    for (int l = 0; l < p.k; l += 8) {
        int buf = l/8%2;
        a[buf][d][lane] = u.x;
        a[buf][d+1][lane] = u.y;
        a[buf][d+2][lane] = u.z;
        a[buf][d+3][lane] = u.w;
        b[buf][d][lane] = v.x;
        b[buf][d+1][lane] = v.y;
        b[buf][d+2][lane] = v.z;
        b[buf][d+3][lane] = v.w;
        if (l+8 < p.k) {
            u = *reinterpret_cast<const float4*>(x+l+8);
            v = *reinterpret_cast<const float4*>(w+l+8);
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float f = a[buf][t][r+i%4+(i/4)*64];
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    c[i][j] = fmaf(f,b[buf][t][s+j%4+(j/4)*64],c[i][j]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m = row+r+i%4+(i/4)*64, n = col+s+j%4+(j/4)*64;
            finish<0>(p,0,int64_t(m)*p.n+n,n,c[i][j]);
        }
    }
}

template<int D>
void launch(Args p, cudaStream_t stream) {
    if (!p.groups) return;
    if (p.column_sum) {
        int64_t blocks = ((int64_t(p.n)+127)/128)*p.groups;
        USER_CHECK(blocks <= INT_MAX) << "Column reduction grid too large";
        column_sum<D><<<blocks ? blocks : 1,128,0,stream>>>(p);
        return;
    }
    if (!p.offsets && !p.ta && p.tb && p.n && p.k && p.groups <= 65535 &&
        (p.m == 1 || p.m == 4 || p.m == 16) && p.k%(16/sizeof(Data<D>)) == 0 &&
        is_aligned16(p.a) && is_aligned16(p.b)) {
        dim3 grid(1+(p.n-1)/4,p.groups,p.m == 16 ? 4 : 1);
        if (p.m == 1) decode<D,1><<<grid,128,0,stream>>>(p);
        else decode<D,4><<<grid,128,0,stream>>>(p);
        return;
    }
    int64_t rows = p.offsets && !p.weight_grad ? int64_t(p.m)/64+p.groups
                                               : ((int64_t(p.m)+63)/64)*p.groups;
    int64_t width = (int64_t(p.n)+63)/64;
    USER_CHECK(!width || rows <= INT_MAX/width) << "Contraction grid too large";
    int blocks = p.m && p.n ? int(rows*width) : 1;
    bool full = !p.offsets && p.groups == 1 && !p.ta && p.tb && p.k && p.m && p.n &&
                is_aligned16(p.a) && is_aligned16(p.b);
    if constexpr (D != 0) {
        if (sdpa_fwd_16f_sm80_available(-1)) {
            const bool aligned = is_aligned16(p.a) && is_aligned16(p.b) &&
                (p.ta ? p.m : p.k) % 8 == 0 && (p.tb ? p.k : p.n) % 8 == 0;
            if (aligned && p.m && p.n) {
                auto grid_of = [&](int bm, int bn) -> int {
                    int64_t r = p.offsets && !p.weight_grad
                        ? int64_t(p.m) / bm + p.groups
                        : ((int64_t(p.m) + bm - 1) / bm) * p.groups;
                    int64_t w = (int64_t(p.n) + bn - 1) / bn;
                    USER_CHECK(!w || r <= INT_MAX / w) << "Contraction grid too large";
                    return int(r * w);
                };
                const int avg_m = p.offsets && !p.weight_grad ? (p.m / p.groups) : p.m;
                const int b128 = grid_of(128, 128);
                const bool is_nt = !p.ta && p.tb;
                const int64_t w_bytes = int64_t(p.groups) * p.n * p.k * 2;
                if (p.weight_grad && p.m >= 128 && p.n >= 128) {
                    mma_async<D, 128, 128, 32, 2, false, false><<<b128, 256, 0, stream>>>(p);
                } else if (avg_m >= 128 && p.n >= 128 && b128 >= 256) {
                    if (is_nt && p.offsets && p.k >= 128 && w_bytes > (64LL << 20)
                        && launch_128_bk64_nt<D>(p, b128, stream)) {
                    } else if (is_nt) {
                        mma_async<D, 128, 128, 32, 3, true, false><<<b128, 256, 0, stream>>>(p);
                    } else {
                        mma_async<D, 128, 128, 32, 3, false, false><<<b128, 256, 0, stream>>>(p);
                    }
                } else if (p.n >= 128 && grid_of(64, 128) >= 64) {
                    mma_async<D, 64, 128, 64, 2, false, false><<<grid_of(64, 128), 128, 0, stream>>>(p);
                } else {
                    mma_async<D, 64, 64, 32, 3, false, false><<<grid_of(64, 64), 128, 0, stream>>>(p);
                }
                return;
            }
            mma_tiles<D><<<blocks,128,0,stream>>>(p);
            return;
        }
    }
    if constexpr (D == 0) {
        if (full && blocks >= 512 && p.m <= 65535*128 && p.n >= 2048 &&
            !(p.m%128 || p.n%128 || p.k%8)) {
            dense_fma<<<dim3(p.n/128,p.m/128),256,0,stream>>>(p);
            return;
        }
        bool sparse = p.offsets && !p.weight_grad && p.m/p.groups <= 32;
        if (!sparse && p.k && (p.ta ? p.m : p.k)%4 == 0 && (p.tb ? p.k : p.n)%4 == 0 &&
            is_aligned16(p.a) && is_aligned16(p.b)) {
            aligned_fma<<<blocks,64,0,stream>>>(p);
            return;
        }
    }
    fma_tiles<D><<<blocks,256,0,stream>>>(p);
}
} // namespace contraction

void cuda_tile_contraction(TileContractionArgs p) {
    auto stream = fast_ops_stream();
#if defined(JT_CONTRACTION_LT)
    // Lt's GELU uses a tanh approximation and ReLU epilogue does not emit our
    // 1-byte pre-rounding predicate mask. Native kernels own saved-preact paths,
    // exact Gaussian GELU, SiLU, ragged products, and small/decode shapes.
    if (!p.offsets && !p.ta && p.tb && p.groups == 1 && p.bias && !p.upstream && !p.saved &&
        p.act <= 1 && p.m >= 128 && p.n >= 512 && p.k >= 512 &&
        (p.dtype != 0 || p.n < 4096) &&
        p.k%8 == 0 && p.n%8 == 0 && is_aligned16(p.a) && is_aligned16(p.b) &&
        is_aligned16(p.bias) && is_aligned16(p.residual)) {
        static thread_local contraction::Lt lt;
        if (lt.run(p,stream)) return;
    }
#endif
    if (p.dtype == 0) contraction::launch<0>(p,stream);
    else if (p.dtype == 1) contraction::launch<1>(p,stream);
    else contraction::launch<2>(p,stream);
    checkCudaErrors(cudaGetLastError());
}

namespace contraction {

template<int Act>
__device__ __forceinline__ float act_bwd_f32(float dy, float pre) {
    if constexpr (Act == 2) {
        float cdf = 0.5f * erfcf(-0.7071067811865475f * pre);
        return dy * (cdf + pre * 0.3989422804014327f * expf(-0.5f * pre * pre));
    } else {
        float s = __fdiv_rn(1.f, 1.f + expf(-pre));
        return dy * s * (1.f + pre * (1.f - s));
    }
}

template<int D, int Act>
__global__ void __launch_bounds__(256) k_act_bwd_scalar(
    const void* __restrict__ upstream, const void* __restrict__ saved,
    void* __restrict__ dpre, int64_t num
) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (; idx < num; idx += stride) {
        if constexpr (Act == 1) {
            const uint8_t m = static_cast<const uint8_t*>(saved)[idx];
            if constexpr (D == 0) {
                static_cast<float*>(dpre)[idx] = m ? static_cast<const float*>(upstream)[idx] : 0.f;
            } else {
                static_cast<uint16_t*>(dpre)[idx] = m ? static_cast<const uint16_t*>(upstream)[idx] : uint16_t(0);
            }
        } else {
            const float dy = load<D>(upstream, idx);
            const float pre = static_cast<const float*>(saved)[idx];
            store<D>(dpre, idx, act_bwd_f32<Act>(dy, pre));
        }
    }
}

template<int D, int Act>
__global__ void __launch_bounds__(256) k_act_bwd_vec(
    const void* __restrict__ upstream, const void* __restrict__ saved,
    void* __restrict__ dpre, int64_t num
) {
    constexpr int Vec = (D == 0) ? 4 : 8;
    const int64_t vec_n = num / Vec;
    int64_t vi = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (; vi < vec_n; vi += stride) {
        if constexpr (D == 0) {
            const float4 u = static_cast<const float4*>(upstream)[vi];
            float4 out;
            if constexpr (Act == 1) {
                const uchar4 m = static_cast<const uchar4*>(saved)[vi];
                out.x = m.x ? u.x : 0.f;
                out.y = m.y ? u.y : 0.f;
                out.z = m.z ? u.z : 0.f;
                out.w = m.w ? u.w : 0.f;
            } else {
                const float4 p = static_cast<const float4*>(saved)[vi];
                out.x = act_bwd_f32<Act>(u.x, p.x);
                out.y = act_bwd_f32<Act>(u.y, p.y);
                out.z = act_bwd_f32<Act>(u.z, p.z);
                out.w = act_bwd_f32<Act>(u.w, p.w);
            }
            static_cast<float4*>(dpre)[vi] = out;
        } else {
            const uint4 u = static_cast<const uint4*>(upstream)[vi];
            uint4 out;
            if constexpr (Act == 1) {
                const uint2 m = static_cast<const uint2*>(saved)[vi];
                auto sel_pair = [](uint32_t pair, uint32_t mb) -> uint32_t {
                    uint32_t lo = (mb & 0xffu) ? (pair & 0xffffu) : 0u;
                    uint32_t hi = (mb & 0xff00u) ? (pair & 0xffff0000u) : 0u;
                    return lo | hi;
                };
                out.x = sel_pair(u.x, m.x);
                out.y = sel_pair(u.y, m.x >> 16);
                out.z = sel_pair(u.z, m.y);
                out.w = sel_pair(u.w, m.y >> 16);
            } else {
                const float4 p0 = static_cast<const float4*>(saved)[vi * 2];
                const float4 p1 = static_cast<const float4*>(saved)[vi * 2 + 1];
                float a0, a1, b0, b1, c0, c1, d0, d1;
                unpack_pair_16f<D == 2>(u.x, a0, a1);
                unpack_pair_16f<D == 2>(u.y, b0, b1);
                unpack_pair_16f<D == 2>(u.z, c0, c1);
                unpack_pair_16f<D == 2>(u.w, d0, d1);
                out.x = pack_pair_16f<D == 2>(act_bwd_f32<Act>(a0, p0.x), act_bwd_f32<Act>(a1, p0.y));
                out.y = pack_pair_16f<D == 2>(act_bwd_f32<Act>(b0, p0.z), act_bwd_f32<Act>(b1, p0.w));
                out.z = pack_pair_16f<D == 2>(act_bwd_f32<Act>(c0, p1.x), act_bwd_f32<Act>(c1, p1.y));
                out.w = pack_pair_16f<D == 2>(act_bwd_f32<Act>(d0, p1.z), act_bwd_f32<Act>(d1, p1.w));
            }
            static_cast<uint4*>(dpre)[vi] = out;
        }
    }
    const int64_t tail_base = vec_n * Vec;
    for (int64_t idx = tail_base + int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < num; idx += stride) {
        if constexpr (Act == 1) {
            const uint8_t m = static_cast<const uint8_t*>(saved)[idx];
            if constexpr (D == 0) {
                static_cast<float*>(dpre)[idx] = m ? static_cast<const float*>(upstream)[idx] : 0.f;
            } else {
                static_cast<uint16_t*>(dpre)[idx] = m ? static_cast<const uint16_t*>(upstream)[idx] : uint16_t(0);
            }
        } else {
            const float dy = load<D>(upstream, idx);
            const float pre = static_cast<const float*>(saved)[idx];
            store<D>(dpre, idx, act_bwd_f32<Act>(dy, pre));
        }
    }
}

template<int D, int Act>
void launch_act_bwd(const void* upstream, const void* saved, void* dpre,
                    int64_t num, cudaStream_t stream) {
    constexpr int Vec = (D == 0) ? 4 : 8;
    const size_t saved_align = (Act == 1) ? (D == 0 ? 4 : 8) : 16;
    const bool vec_ok = is_aligned16(upstream) && is_aligned16(dpre)
        && ((reinterpret_cast<uintptr_t>(saved) & (saved_align - 1)) == 0);
    if (vec_ok && num >= Vec) {
        int64_t vec_n = num / Vec;
        int blocks = int(std::min<int64_t>((vec_n + 255) / 256, 65535));
        k_act_bwd_vec<D, Act><<<blocks, 256, 0, stream>>>(upstream, saved, dpre, num);
    } else {
        int blocks = int(std::min<int64_t>((num + 255) / 256, 65535));
        k_act_bwd_scalar<D, Act><<<blocks, 256, 0, stream>>>(upstream, saved, dpre, num);
    }
}

template<int D>
void dispatch_act_bwd(const void* upstream, const void* saved, void* dpre,
                      int64_t num, int act, cudaStream_t stream) {
    if (act == 1) launch_act_bwd<D, 1>(upstream, saved, dpre, num, stream);
    else if (act == 2) launch_act_bwd<D, 2>(upstream, saved, dpre, num, stream);
    else launch_act_bwd<D, 3>(upstream, saved, dpre, num, stream);
}

} // namespace contraction

void cuda_tile_contraction_act_bwd(
    const void* upstream, const void* saved, void* dpre,
    int64_t num, int dtype, int act
) {
    if (num <= 0) return;
    auto stream = fast_ops_stream();
    if (dtype == 0) contraction::dispatch_act_bwd<0>(upstream, saved, dpre, num, act, stream);
    else if (dtype == 1) contraction::dispatch_act_bwd<1>(upstream, saved, dpre, num, act, stream);
    else contraction::dispatch_act_bwd<2>(upstream, saved, dpre, num, act, stream);
    checkCudaErrors(cudaGetLastError());
}
} // namespace jittor
