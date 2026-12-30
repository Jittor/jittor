// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file LICENSE.txt, which is part of this source code package.
// ***************************************************************
// Precompiled CUDA sorting, selection, searchsorted, and CUB kernels.
// Isolates <cub/cub.cuh> and <thrust/iterator/counting_iterator.h> into a
// single parallel-compiled translation unit to keep other .cu builds fast.

#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <type_traits>
#include "common.cuh"

namespace jittor {
using namespace fast_ops_detail;

namespace {

// ---- Unified Radix-Select & CUB BlockRadixSort for topk / kthvalue / median / sort / argsort (width <= 8192) ----
template <int DTYPE>
struct RadixKeyType { using type = uint32_t; };
template <>
struct RadixKeyType<1> { using type = uint16_t; };
template <>
struct RadixKeyType<2> { using type = uint16_t; };

template <int DTYPE>
using RawElemT = typename RadixKeyType<DTYPE>::type;

template <int DTYPE>
__device__ __forceinline__ bool raw_is_nan(RawElemT<DTYPE> raw) {
    if constexpr (DTYPE == 0) {
        return (raw & 0x7fffffffu) > 0x7f800000u;
    } else if constexpr (DTYPE == 1) {
        return (raw & 0x7fffu) > 0x7c00u;
    } else {
        return (raw & 0x7fffu) > 0x7f80u;
    }
}

template <int DTYPE, int LARGEST>
__device__ __forceinline__ RawElemT<DTYPE> raw_to_radix_key(RawElemT<DTYPE> raw) {
    if constexpr (DTYPE == 0) {
        if ((raw & 0x7fffffffu) > 0x7f800000u) return LARGEST ? 0x00000001u : 0xffc00000u;
        if ((raw & 0x7fffffffu) == 0u) raw = 0u; // canonicalize -0.0 == +0.0 for stable index tie-breaking
        uint32_t mask = (raw & 0x80000000u) ? 0xffffffffu : 0x80000000u;
        uint32_t ordered = raw ^ mask;
        return LARGEST ? ~ordered : ordered;
    } else if constexpr (DTYPE == 1) {
        if ((raw & 0x7fffu) > 0x7c00u) return static_cast<uint16_t>(LARGEST ? 0x0001u : 0xfe00u);
        if ((raw & 0x7fffu) == 0u) raw = 0u;
        uint16_t mask = (raw & 0x8000u) ? static_cast<uint16_t>(0xffffu) : static_cast<uint16_t>(0x8000u);
        uint16_t ordered = static_cast<uint16_t>(raw ^ mask);
        return LARGEST ? static_cast<uint16_t>(~ordered) : ordered;
    } else {
        if ((raw & 0x7fffu) > 0x7f80u) return static_cast<uint16_t>(LARGEST ? 0x0001u : 0xffc0u);
        if ((raw & 0x7fffu) == 0u) raw = 0u;
        uint16_t mask = (raw & 0x8000u) ? static_cast<uint16_t>(0xffffu) : static_cast<uint16_t>(0x8000u);
        uint16_t ordered = static_cast<uint16_t>(raw ^ mask);
        return LARGEST ? static_cast<uint16_t>(~ordered) : ordered;
    }
}

// Block-level 8-bit histogram radix-select (2 passes for FP16/BF16, <=4 passes for FP32)
// with exact stable tie-breaking and NaN semantics for kthvalue (MODE=1), median (MODE=2),
// and small-k topk (MODE=0, 1 <= k <= 64). Supports BLOCK_THREADS up to 1024 (width <= 8192).
template <int DTYPE, int LARGEST, int MODE, int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ __launch_bounds__(BLOCK_THREADS, (ITEMS_PER_THREAD >= 8 ? 1 : 2)) void k_radix_select_fast_lastdim(
    const void* __restrict__ xp, void* __restrict__ val_out, int64_t* __restrict__ idx_out,
    int64_t rows, int width, int k, int check_nan
) {
    using KeyT = RawElemT<DTYPE>;
    constexpr int NUM_WARPS = BLOCK_THREADS >> 5;
    constexpr int BINS_PER_THREAD = (BLOCK_THREADS <= 256) ? (256 / BLOCK_THREADS) : 1;
    constexpr int NUM_PASSES = (DTYPE == 0) ? 4 : 2;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp[NUM_WARPS];
    __shared__ uint32_t s_win_bin;
    __shared__ uint32_t s_win_before;
    __shared__ uint32_t s_win_count;
    __shared__ KeyT s_top_keys[MODE == 0 ? 64 : 1];
    __shared__ int  s_top_idxs[MODE == 0 ? 64 : 1];

    const auto* xp_raw = static_cast<const KeyT*>(xp);
    auto* val_raw = static_cast<KeyT*>(val_out);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * static_cast<int64_t>(width);

        if constexpr (BLOCK_THREADS <= 256) {
            #pragma unroll
            for (int b = 0; b < BINS_PER_THREAD; ++b) {
                s_hist[tid * BINS_PER_THREAD + b] = 0u;
            }
        } else {
            if (tid < 256) s_hist[tid] = 0u;
        }

        KeyT keys[ITEMS_PER_THREAD];
        int local_nan = width;
        #pragma unroll
        for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
            int i = tid * ITEMS_PER_THREAD + m;
            if (i < width) {
                KeyT raw = xp_raw[base + i];
                if constexpr (MODE == 1) {
                    if (check_nan && raw_is_nan<DTYPE>(raw) && i < local_nan) local_nan = i;
                }
                keys[m] = raw_to_radix_key<DTYPE, LARGEST>(raw);
            } else {
                keys[m] = static_cast<KeyT>(~KeyT(0));
            }
        }
        if constexpr (MODE == 1) {
            if (check_nan) {
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    int other = __shfl_down_sync(0xffffffffu, local_nan, o);
                    if (other < local_nan) local_nan = other;
                }
                if (lane == 0) s_warp[wid] = static_cast<uint32_t>(local_nan);
            }
        }
        __syncthreads();

        if constexpr (MODE == 1) {
            if (check_nan) {
                int first_nan = width;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    int wn = static_cast<int>(s_warp[w]);
                    if (wn < first_nan) first_nan = wn;
                }
                if (first_nan < width) {
                    if (tid == 0) {
                        val_raw[row] = xp_raw[base + first_nan];
                        idx_out[row] = static_cast<int64_t>(first_nan);
                    }
                    __syncthreads();
                    continue;
                }
            }
        }

        const uint32_t target = static_cast<uint32_t>(k - 1);
        uint32_t remaining_k = target;
        uint32_t prefix = 0u;
        uint32_t prefix_mask = 0u;
        bool unique_found = false;

        #pragma unroll
        for (int pass = 0; pass < NUM_PASSES; ++pass) {
            const int shift = (NUM_PASSES - 1 - pass) * 8;
            if (pass > 0) {
                if constexpr (BLOCK_THREADS <= 256) {
                    #pragma unroll
                    for (int b = 0; b < BINS_PER_THREAD; ++b) {
                        s_hist[tid * BINS_PER_THREAD + b] = 0u;
                    }
                } else {
                    if (tid < 256) s_hist[tid] = 0u;
                }
                __syncthreads();
            }
            #pragma unroll
            for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                int i = tid * ITEMS_PER_THREAD + m;
                if (i < width) {
                    uint32_t kv = static_cast<uint32_t>(keys[m]);
                    if (pass == 0 || (kv & prefix_mask) == prefix) {
                        atomicAdd(&s_hist[(kv >> shift) & 0xffu], 1u);
                    }
                }
            }
            __syncthreads();

            uint32_t bval[BINS_PER_THREAD];
            uint32_t local_sum = 0u;
            if constexpr (BLOCK_THREADS <= 256) {
                #pragma unroll
                for (int b = 0; b < BINS_PER_THREAD; ++b) {
                    uint32_t c = s_hist[tid * BINS_PER_THREAD + b];
                    bval[b] = c;
                    local_sum += c;
                }
            } else {
                uint32_t c = (tid < 256) ? s_hist[tid] : 0u;
                bval[0] = c;
                local_sum = c;
            }
            uint32_t warp_incl = local_sum;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                uint32_t v = __shfl_up_sync(0xffffffffu, warp_incl, d);
                if (lane >= d) warp_incl += v;
            }
            if (lane == 31) s_warp[wid] = warp_incl;
            __syncthreads();

            if (wid == 0) {
                uint32_t ws = (lane < NUM_WARPS) ? s_warp[lane] : 0u;
                #pragma unroll
                for (int d = 1; d < NUM_WARPS; d <<= 1) {
                    uint32_t v = __shfl_up_sync(0xffffffffu, ws, d);
                    if (lane >= d) ws += v;
                }
                if (lane < NUM_WARPS) s_warp[lane] = ws;
            }
            __syncthreads();

            uint32_t base_excl = ((wid > 0) ? s_warp[wid - 1] : 0u) + (warp_incl - local_sum);
            if constexpr (BLOCK_THREADS <= 256) {
                #pragma unroll
                for (int b = 0; b < BINS_PER_THREAD; ++b) {
                    uint32_t c = bval[b];
                    uint32_t next_excl = base_excl + c;
                    if (base_excl <= remaining_k && remaining_k < next_excl) {
                        s_win_bin = static_cast<uint32_t>(tid * BINS_PER_THREAD + b);
                        s_win_before = base_excl;
                        s_win_count = c;
                    }
                    base_excl = next_excl;
                }
            } else {
                if (tid < 256) {
                    uint32_t c = bval[0];
                    uint32_t next_excl = base_excl + c;
                    if (base_excl <= remaining_k && remaining_k < next_excl) {
                        s_win_bin = static_cast<uint32_t>(tid);
                        s_win_before = base_excl;
                        s_win_count = c;
                    }
                }
            }
            __syncthreads();

            prefix |= (s_win_bin << shift);
            prefix_mask |= (0xffu << shift);
            remaining_k -= s_win_before;
            if (s_win_count == 1u) {
                unique_found = true;
                break;
            }
        }

        if constexpr (MODE == 1) {
            if (unique_found) {
                #pragma unroll
                for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                    int i = tid * ITEMS_PER_THREAD + m;
                    if (i < width && (static_cast<uint32_t>(keys[m]) & prefix_mask) == prefix) {
                        val_raw[row] = xp_raw[base + i];
                        idx_out[row] = static_cast<int64_t>(i);
                    }
                }
            } else {
                uint32_t cnt = 0u;
                #pragma unroll
                for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                    int i = tid * ITEMS_PER_THREAD + m;
                    if (i < width && static_cast<uint32_t>(keys[m]) == prefix) ++cnt;
                }
                uint32_t warp_incl = cnt;
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    uint32_t v = __shfl_up_sync(0xffffffffu, warp_incl, d);
                    if (lane >= d) warp_incl += v;
                }
                if (lane == 31) s_warp[wid] = warp_incl;
                __syncthreads();
                if (wid == 0) {
                    uint32_t ws = (lane < NUM_WARPS) ? s_warp[lane] : 0u;
                    #pragma unroll
                    for (int d = 1; d < NUM_WARPS; d <<= 1) {
                        uint32_t v = __shfl_up_sync(0xffffffffu, ws, d);
                        if (lane >= d) ws += v;
                    }
                    if (lane < NUM_WARPS) s_warp[lane] = ws;
                }
                __syncthreads();
                uint32_t off = ((wid > 0) ? s_warp[wid - 1] : 0u) + (warp_incl - cnt);
                if (off <= remaining_k && remaining_k < off + cnt) {
                    #pragma unroll
                    for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                        int i = tid * ITEMS_PER_THREAD + m;
                        if (i < width && static_cast<uint32_t>(keys[m]) == prefix) {
                            if (off == remaining_k) {
                                val_raw[row] = xp_raw[base + i];
                                idx_out[row] = static_cast<int64_t>(i);
                            }
                            ++off;
                        }
                    }
                }
            }
        } else {
            // MODE == 0: small-k topk (1 <= k <= 64).
            uint32_t cnt_lt = 0u;
            uint32_t cnt_eq = 0u;
            #pragma unroll
            for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                int i = tid * ITEMS_PER_THREAD + m;
                if (i < width) {
                    uint32_t masked = static_cast<uint32_t>(keys[m]) & prefix_mask;
                    if (masked < prefix) ++cnt_lt;
                    else if (masked == prefix) ++cnt_eq;
                }
            }
            uint32_t packed = (cnt_lt << 16) | cnt_eq;
            uint32_t warp_incl = packed;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                uint32_t v = __shfl_up_sync(0xffffffffu, warp_incl, d);
                if (lane >= d) warp_incl += v;
            }
            if (lane == 31) s_warp[wid] = warp_incl;
            __syncthreads();
            if (wid == 0) {
                uint32_t ws = (lane < NUM_WARPS) ? s_warp[lane] : 0u;
                #pragma unroll
                for (int d = 1; d < NUM_WARPS; d <<= 1) {
                    uint32_t v = __shfl_up_sync(0xffffffffu, ws, d);
                    if (lane >= d) ws += v;
                }
                if (lane < NUM_WARPS) s_warp[lane] = ws;
            }
            __syncthreads();
            uint32_t excl = ((wid > 0) ? s_warp[wid - 1] : 0u) + (warp_incl - packed);
            uint32_t off_lt = excl >> 16;
            uint32_t off_eq = excl & 0xffffu;
            const uint32_t total_lt = target - remaining_k;

            #pragma unroll
            for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                int i = tid * ITEMS_PER_THREAD + m;
                if (i < width) {
                    uint32_t masked = static_cast<uint32_t>(keys[m]) & prefix_mask;
                    if (masked < prefix) {
                        s_top_keys[off_lt] = keys[m];
                        s_top_idxs[off_lt] = i;
                        ++off_lt;
                    } else if (masked == prefix) {
                        if (off_eq <= remaining_k) {
                            s_top_keys[total_lt + off_eq] = keys[m];
                            s_top_idxs[total_lt + off_eq] = i;
                        }
                        ++off_eq;
                    }
                }
            }
            __syncthreads();

            if (k <= 32) {
                if (tid < 32) {
                    uint32_t my_k = (tid < k) ? static_cast<uint32_t>(s_top_keys[tid]) : 0xffffffffu;
                    int my_i = (tid < k) ? s_top_idxs[tid] : 0x7fffffff;
                    #pragma unroll
                    for (int size = 2; size <= 32; size <<= 1) {
                        bool dir = ((tid & size) == 0);
                        #pragma unroll
                        for (int stride = size >> 1; stride > 0; stride >>= 1) {
                            uint32_t other_k = __shfl_xor_sync(0xffffffffu, my_k, stride);
                            int other_i = __shfl_xor_sync(0xffffffffu, my_i, stride);
                            bool is_upper = ((tid & stride) != 0);
                            bool my_lt = (my_k < other_k) || (my_k == other_k && my_i < other_i);
                            bool swap = (dir == is_upper)
                                ? my_lt
                                : (!my_lt && (my_k != other_k || my_i != other_i));
                            if (swap) {
                                my_k = other_k;
                                my_i = other_i;
                            }
                        }
                    }
                    if (tid < k) {
                        const int64_t obase = row * static_cast<int64_t>(k);
                        val_raw[obase + tid] = xp_raw[base + my_i];
                        idx_out[obase + tid] = static_cast<int64_t>(my_i);
                    }
                }
            } else {
                if (tid < 64 && tid >= k) {
                    s_top_keys[tid] = static_cast<KeyT>(~KeyT(0));
                    s_top_idxs[tid] = 0x7fffffff;
                }
                __syncthreads();
                #pragma unroll
                for (int size = 2; size <= 64; size <<= 1) {
                    #pragma unroll
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        if (tid < 64 && (tid & stride) == 0) {
                            int p = tid | stride;
                            bool asc = ((tid & size) == 0);
                            KeyT ka = s_top_keys[tid], kb = s_top_keys[p];
                            int ia = s_top_idxs[tid], ib = s_top_idxs[p];
                            bool a_lt_b = (ka < kb) || (ka == kb && ia < ib);
                            if (asc ? !a_lt_b : a_lt_b) {
                                s_top_keys[tid] = kb; s_top_keys[p] = ka;
                                s_top_idxs[tid] = ib; s_top_idxs[p] = ia;
                            }
                        }
                        __syncthreads();
                    }
                }
                if (tid < k) {
                    const int64_t obase = row * static_cast<int64_t>(k);
                    int orig = s_top_idxs[tid];
                    val_raw[obase + tid] = xp_raw[base + orig];
                    idx_out[obase + tid] = static_cast<int64_t>(orig);
                }
            }
        }
        __syncthreads();
    }
}

// CUB BlockRadixSort for full sort (MODE=3), argsort (MODE=4), and wide-k topk (MODE=0, k > 64).
// Uses native 16-bit keys for FP16/BF16 (4 radix passes instead of 8).
template <int DTYPE, int LARGEST, int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ __launch_bounds__(BLOCK_THREADS) void k_radix_select_lastdim(
    const void* __restrict__ xp, void* __restrict__ val_out, int64_t* __restrict__ idx_out,
    int64_t rows, int width, int k, int mode
) {
    using KeyT = RawElemT<DTYPE>;
    using BlockRadixSort = cub::BlockRadixSort<KeyT, BLOCK_THREADS, ITEMS_PER_THREAD, int>;
    __shared__ typename BlockRadixSort::TempStorage temp_storage;

    const auto* xp_raw = static_cast<const KeyT*>(xp);
    auto* val_raw = static_cast<KeyT*>(val_out);
    const int tid = threadIdx.x;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * static_cast<int64_t>(width);
        KeyT keys[ITEMS_PER_THREAD];
        int idxs[ITEMS_PER_THREAD];
        #pragma unroll
        for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
            int i = tid * ITEMS_PER_THREAD + m;
            if (i < width) {
                keys[m] = raw_to_radix_key<DTYPE, LARGEST>(xp_raw[base + i]);
                idxs[m] = i;
            } else {
                keys[m] = static_cast<KeyT>(~KeyT(0));
                idxs[m] = 0x7fffffff;
            }
        }
        BlockRadixSort(temp_storage).Sort(keys, idxs);

        const int out_w = (mode == 0) ? k : width;
        const int64_t obase = row * static_cast<int64_t>(out_w);
        if (mode == 4) {
            #pragma unroll
            for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                int pos = tid * ITEMS_PER_THREAD + m;
                if (pos < out_w) idx_out[obase + pos] = static_cast<int64_t>(idxs[m]);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                int pos = tid * ITEMS_PER_THREAD + m;
                if (pos < out_w) {
                    int orig = idxs[m];
                    val_raw[obase + pos] = xp_raw[base + orig];
                    idx_out[obase + pos] = static_cast<int64_t>(orig);
                }
            }
        }
        __syncthreads();
    }
}

template <int DTYPE, int LARGEST, int ITEMS_PER_LANE>
__global__ __launch_bounds__(128) void k_warp_topk_lastdim(
    const void* __restrict__ xp, void* __restrict__ val_out, int64_t* __restrict__ idx_out,
    int64_t rows, int width, int k
) {
    constexpr int WARPS_PER_BLOCK = 4;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_in_block = tid >> 5;
    const int64_t warp_stride = static_cast<int64_t>(gridDim.x) * WARPS_PER_BLOCK;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_in_block;
         row < rows;
         row += warp_stride) {
        const int64_t base = row * static_cast<int64_t>(width);
        const int64_t obase = row * static_cast<int64_t>(k);
        uint32_t keys[ITEMS_PER_LANE];
        RawElemT<DTYPE> vals[ITEMS_PER_LANE];
        uint8_t active = 0;
        #pragma unroll
        for (int m = 0; m < ITEMS_PER_LANE; ++m) {
            int col = lane + (m << 5);
            if (col < width) {
                const auto v = static_cast<const RawElemT<DTYPE>*>(xp)[base + col];
                vals[m] = v;
                keys[m] = raw_to_radix_key<DTYPE, LARGEST>(v);
                active |= static_cast<uint8_t>(1u << m);
            } else {
                vals[m] = 0;
                keys[m] = 0xffffffffu;
            }
        }
        for (int step = 0; step < k; ++step) {
            uint32_t bk = 0xffffffffu;
            int bi = 0x7fffffff;
            #pragma unroll
            for (int m = 0; m < ITEMS_PER_LANE; ++m) {
                if (active & static_cast<uint8_t>(1u << m)) {
                    uint32_t km = keys[m];
                    int im = lane + (m << 5);
                    if (bi == 0x7fffffff || km < bk || (km == bk && im < bi)) {
                        bk = km;
                        bi = im;
                    }
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                uint32_t ok = __shfl_xor_sync(0xffffffffu, bk, offset);
                int oi = __shfl_xor_sync(0xffffffffu, bi, offset);
                if (oi != 0x7fffffff && (bi == 0x7fffffff || ok < bk || (ok == bk && oi < bi))) {
                    bk = ok;
                    bi = oi;
                }
            }
            if ((bi & 31) == lane) {
                int win_m = bi >> 5;
                RawElemT<DTYPE> win_v = 0;
                #pragma unroll
                for (int m = 0; m < ITEMS_PER_LANE; ++m) {
                    if (m == win_m) {
                        win_v = vals[m];
                        active &= static_cast<uint8_t>(~(1u << m));
                    }
                }
                static_cast<RawElemT<DTYPE>*>(val_out)[obase + step] = win_v;
                idx_out[obase + step] = static_cast<int64_t>(bi);
            }
        }
    }
}

template <int DTYPE, int LARGEST, int MODE>
static void launch_radix_select_fast_sized(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int w, int ki, int check_nan = 0
) {
    if (rows <= 0) return;
    if constexpr (MODE == 0) {
        if (ki > 0 && ki <= 8 && ki <= w && w <= 256) {
            int wblocks = static_cast<int>(std::min<int64_t>((rows + 3) / 4, 65535));
            if (w <= 32) {
                k_warp_topk_lastdim<DTYPE, LARGEST, 1><<<wblocks, 128, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki);
            } else if (w <= 64) {
                k_warp_topk_lastdim<DTYPE, LARGEST, 2><<<wblocks, 128, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki);
            } else if (w <= 128) {
                k_warp_topk_lastdim<DTYPE, LARGEST, 4><<<wblocks, 128, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki);
            } else {
                k_warp_topk_lastdim<DTYPE, LARGEST, 8><<<wblocks, 128, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki);
            }
            return;
        }
    }
    int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
    if (w <= 256) {
        k_radix_select_fast_lastdim<DTYPE, LARGEST, MODE, 64, 4><<<blocks, 64, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, check_nan);
    } else if (w <= 512) {
        k_radix_select_fast_lastdim<DTYPE, LARGEST, MODE, 128, 4><<<blocks, 128, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, check_nan);
    } else if (w <= 1024) {
        k_radix_select_fast_lastdim<DTYPE, LARGEST, MODE, 256, 4><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, check_nan);
    } else if (w <= 2048) {
        k_radix_select_fast_lastdim<DTYPE, LARGEST, MODE, 256, 8><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, check_nan);
    } else if (w <= 4096) {
        k_radix_select_fast_lastdim<DTYPE, LARGEST, MODE, 512, 8><<<blocks, 512, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, check_nan);
    } else {
        k_radix_select_fast_lastdim<DTYPE, LARGEST, MODE, 1024, 8><<<blocks, 1024, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, check_nan);
    }
}

template <int DTYPE, int LARGEST>
static void launch_radix_select_sized(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int w, int ki, int mode
) {
    int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
    if (w <= 256) {
        k_radix_select_lastdim<DTYPE, LARGEST, 64, 4><<<blocks, 64, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, mode);
    } else if (w <= 512) {
        k_radix_select_lastdim<DTYPE, LARGEST, 128, 4><<<blocks, 128, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, mode);
    } else if (w <= 1024) {
        k_radix_select_lastdim<DTYPE, LARGEST, 256, 4><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, mode);
    } else if (w <= 2048) {
        k_radix_select_lastdim<DTYPE, LARGEST, 256, 8><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, mode);
    } else if (w <= 4096) {
        k_radix_select_lastdim<DTYPE, LARGEST, 512, 8><<<blocks, 512, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, mode);
    } else {
        k_radix_select_lastdim<DTYPE, LARGEST, 1024, 8><<<blocks, 1024, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki, mode);
    }
}

template <int DTYPE>
static void dispatch_topk_select(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int64_t k, int largest, int mode
) {
    int w = static_cast<int>(width);
    int ki = static_cast<int>(k);
    if (mode == 0) {
        if (ki <= 0) return;
        if (ki <= 64) {
            if (largest) launch_radix_select_fast_sized<DTYPE, 1, 0>(x, val_out, idx_out, rows, w, ki);
            else         launch_radix_select_fast_sized<DTYPE, 0, 0>(x, val_out, idx_out, rows, w, ki);
        } else {
            if (largest) launch_radix_select_sized<DTYPE, 1>(x, val_out, idx_out, rows, w, ki, 0);
            else         launch_radix_select_sized<DTYPE, 0>(x, val_out, idx_out, rows, w, ki, 0);
        }
    } else if (mode == 1) {
        launch_radix_select_fast_sized<DTYPE, 0, 1>(x, val_out, idx_out, rows, w, ki, 0);
    } else if (mode == 2) {
        launch_radix_select_fast_sized<DTYPE, 0, 1>(x, val_out, idx_out, rows, w, ((w - 1) >> 1) + 1, 1);
    } else if (mode == 3) {
        if (largest) launch_radix_select_sized<DTYPE, 1>(x, val_out, idx_out, rows, w, w, 3);
        else         launch_radix_select_sized<DTYPE, 0>(x, val_out, idx_out, rows, w, w, 3);
    } else {
        if (largest) launch_radix_select_sized<DTYPE, 1>(x, val_out, idx_out, rows, w, w, 4);
        else         launch_radix_select_sized<DTYPE, 0>(x, val_out, idx_out, rows, w, w, 4);
    }
}

// ---- CUB Unique 1D (with fast int32 bitset & non-neg bit-width narrowing) ----
__global__ __launch_bounds__(256) void k_i32_minmax(
    const int32_t* __restrict__ x, int64_t n, int32_t* __restrict__ out_mm
) {
    int32_t lo = 2147483647;
    int32_t hi = -2147483647 - 1;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int32_t v = x[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        int32_t olo = __shfl_down_sync(0xffffffffu, lo, d);
        int32_t ohi = __shfl_down_sync(0xffffffffu, hi, d);
        if (olo < lo) lo = olo;
        if (ohi > hi) hi = ohi;
    }
    if ((threadIdx.x & 31) == 0) {
        atomicMin(&out_mm[0], lo);
        atomicMax(&out_mm[1], hi);
    }
}

__global__ __launch_bounds__(256) void k_unique_i32_mark(
    const int32_t* __restrict__ x, int64_t n, int32_t min_v, uint32_t* __restrict__ bits
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint32_t u = static_cast<uint32_t>(x[i] - min_v);
        atomicOr(&bits[u >> 5], 1u << (u & 31u));
    }
}

__global__ __launch_bounds__(1024) void k_unique_i32_compact(
    const uint32_t* __restrict__ bits, int n_words, int32_t min_v,
    int32_t* __restrict__ d_out, int* __restrict__ d_count
) {
    __shared__ int s_warp[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    uint32_t w = (tid < n_words) ? bits[tid] : 0u;
    int c = __popc(w);
    int scan = c;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, scan, d);
        if (lane >= d) scan += v;
    }
    if (lane == 31) s_warp[wid] = scan;
    __syncthreads();
    if (wid == 0) {
        int wsum = s_warp[lane];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int v = __shfl_up_sync(0xffffffffu, wsum, d);
            if (lane >= d) wsum += v;
        }
        s_warp[lane] = wsum;
    }
    __syncthreads();
    int warp_off = (wid > 0) ? s_warp[wid - 1] : 0;
    int off = warp_off + scan - c;
    if (tid == 1023) *d_count = warp_off + scan;
    while (w != 0u) {
        int bit = __ffs(w) - 1;
        d_out[off++] = min_v + (tid << 5) + bit;
        w &= (w - 1u);
    }
}

__global__ __launch_bounds__(256) void k_i64_or_bits(
    const int64_t* __restrict__ x, int64_t n, unsigned long long* __restrict__ out_range
) {
    unsigned long long or_v = 0ULL;
    unsigned long long neg = 0ULL;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t v = x[i];
        or_v |= static_cast<unsigned long long>(v);
        if (v < 0) neg = 1ULL;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        or_v |= __shfl_down_sync(0xffffffffu, or_v, d);
        neg |= __shfl_down_sync(0xffffffffu, neg, d);
    }
    if ((threadIdx.x & 31) == 0) {
        if (or_v) atomicOr(&out_range[0], or_v);
        if (neg) atomicOr(&out_range[1], neg);
    }
}

template <typename T>
static int64_t cub_unique_1d_impl(int dev_id, const T* d_in, T* d_out, int64_t n) {
    if (n <= 0) return 0;
    if (n > 2147483647LL || dev_id < 0 || dev_id >= 16) return -1;
    std::lock_guard<std::mutex> lk(scratch_mutex(dev_id));
    cudaStream_t stream = fast_ops_stream(dev_id);
    ScratchStreamGuard scratch_guard(dev_id, stream);
    auto& sc = device_scratch(dev_id);
    if (!sc.ensure_counts()) return -1;
    int end_bit = static_cast<int>(sizeof(T) * 8);
    if constexpr (std::is_same<T, int32_t>::value) {
        if (n >= 4096) {
            int32_t* h_mm = reinterpret_cast<int32_t*>(sc.h_range);
            int32_t* d_mm = reinterpret_cast<int32_t*>(sc.d_range);
            h_mm[0] = 2147483647;
            h_mm[1] = -2147483647 - 1;
            checkCudaErrors(cudaMemcpyAsync(d_mm, h_mm, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            int rblocks = static_cast<int>(std::min<int64_t>(grid_blocks(n, 256), 128));
            k_i32_minmax<<<rblocks, 256, 0, stream>>>(d_in, n, d_mm);
            checkCudaErrors(cudaMemcpyAsync(h_mm, d_mm, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            int64_t span = static_cast<int64_t>(h_mm[1]) - static_cast<int64_t>(h_mm[0]) + 1LL;
            if (span >= 1 && span <= 32768) {
                int n_words = static_cast<int>((span + 31) >> 5);
                void* base = sc.ensure_buf(static_cast<size_t>(n_words) * sizeof(uint32_t));
                if (base) {
                    uint32_t* bits = static_cast<uint32_t*>(base);
                    checkCudaErrors(cudaMemsetAsync(bits, 0, static_cast<size_t>(n_words) * sizeof(uint32_t), stream));
                    k_unique_i32_mark<<<rblocks, 256, 0, stream>>>(d_in, n, h_mm[0], bits);
                    k_unique_i32_compact<<<1, 1024, 0, stream>>>(bits, n_words, h_mm[0], d_out, sc.d_count);
                    checkCudaErrors(cudaMemcpyAsync(sc.h_count, sc.d_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
                    checkCudaErrors(cudaStreamSynchronize(stream));
                    return static_cast<int64_t>(*sc.h_count);
                }
            } else if (h_mm[0] >= 0) {
                uint32_t hi_u = static_cast<uint32_t>(h_mm[1]);
                int b = (hi_u == 0u) ? 1 : (32 - __builtin_clz(hi_u));
                int eb = ((b + 7) & ~7);
                if (eb < 8) eb = 8;
                if (eb < 32) end_bit = eb;
            }
        }
    }
    if constexpr (std::is_same<T, int64_t>::value) {
        if (n >= 4096) {
            checkCudaErrors(cudaMemsetAsync(sc.d_range, 0, 2 * sizeof(unsigned long long), stream));
            int rblocks = static_cast<int>(std::min<int64_t>(grid_blocks(n, 256), 128));
            k_i64_or_bits<<<rblocks, 256, 0, stream>>>(d_in, n, sc.d_range);
            checkCudaErrors(cudaMemcpyAsync(sc.h_range, sc.d_range, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
            checkCudaErrors(cudaStreamSynchronize(stream));
            if (sc.h_range[1] == 0ULL) {
                unsigned long long ov = sc.h_range[0];
                int bits = (ov == 0ULL) ? 1 : (64 - __builtin_clzll(ov));
                int eb = ((bits + 7) & ~7);
                if (eb < 8) eb = 8;
                if (eb < 64) end_bit = eb;
            }
        }
    }
    size_t t1 = 0, t2 = 0;
    int ni = static_cast<int>(n);
    checkCudaErrors(cub::DeviceRadixSort::SortKeys(
        nullptr, t1, d_in, d_out, ni, 0, end_bit, stream));
    checkCudaErrors(cub::DeviceSelect::Unique(
        nullptr, t2, d_out, d_out, sc.d_count, ni, stream));
    size_t sorted_bytes = align256(static_cast<size_t>(n) * sizeof(T));
    size_t temp_bytes = std::max(t1, t2);
    void* base = sc.ensure_buf(sorted_bytes + temp_bytes);
    if (!base) return -1;
    T* d_sorted = static_cast<T*>(base);
    void* d_temp = static_cast<uint8_t*>(base) + sorted_bytes;
    checkCudaErrors(cub::DeviceRadixSort::SortKeys(
        d_temp, t1, d_in, d_sorted, ni, 0, end_bit, stream));
    checkCudaErrors(cub::DeviceSelect::Unique(
        d_temp, t2, d_sorted, d_out, sc.d_count, ni, stream));
    checkCudaErrors(cudaMemcpyAsync(sc.h_count, sc.d_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    return static_cast<int64_t>(*sc.h_count);
}

// ---- CUB Nonzero & MaskedSelect ----
template <int DTYPE>
__global__ void k_make_nz_flags(const void* __restrict__ xp, uint8_t* __restrict__ flags, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        bool nz = false;
        if constexpr (DTYPE == 0) nz = (static_cast<const float*>(xp)[i] != 0.0f);
        else if constexpr (DTYPE == 1) nz = (fp16_bits_to_f32(static_cast<const uint16_t*>(xp)[i]) != 0.0f);
        else if constexpr (DTYPE == 2) nz = (bf16_bits_to_f32(static_cast<const uint16_t*>(xp)[i]) != 0.0f);
        else if constexpr (DTYPE == 3) nz = (static_cast<const int32_t*>(xp)[i] != 0);
        else if constexpr (DTYPE == 4) nz = (static_cast<const int64_t*>(xp)[i] != 0);
        flags[i] = nz ? 1u : 0u;
    }
}

struct UnravelShape {
    int64_t dims[8];
    int ndim;
};

__global__ void k_unravel_coords(
    const int64_t* __restrict__ flat_idx, int64_t* __restrict__ out_coords,
    int64_t nnz, UnravelShape s
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < nnz;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t rem = flat_idx[i];
        int64_t* dst = out_coords + i * s.ndim;
        #pragma unroll
        for (int d = 7; d >= 0; --d) {
            if (d < s.ndim) {
                int64_t sz = s.dims[d];
                int64_t q = rem / sz;
                dst[d] = rem - q * sz;
                rem = q;
            }
        }
    }
}

template <typename T>
static int64_t cub_masked_select_typed(
    int dev_id, const T* x, const uint8_t* mask, T* out_buf, int64_t n
) {
    if (n <= 0) return 0;
    if (n > 2147483647LL || dev_id < 0 || dev_id >= 16) return -1;
    std::lock_guard<std::mutex> lk(scratch_mutex(dev_id));
    cudaStream_t stream = fast_ops_stream(dev_id);
    ScratchStreamGuard scratch_guard(dev_id, stream);
    auto& sc = device_scratch(dev_id);
    if (!sc.ensure_counts()) return -1;
    int ni = static_cast<int>(n);
    size_t temp_bytes = 0;
    checkCudaErrors(cub::DeviceSelect::Flagged(
        nullptr, temp_bytes, x, mask, out_buf, sc.d_count, ni, stream));
    void* d_temp = sc.ensure_buf(temp_bytes > 0 ? temp_bytes : 256);
    if (!d_temp) return -1;
    checkCudaErrors(cub::DeviceSelect::Flagged(
        d_temp, temp_bytes, x, mask, out_buf, sc.d_count, ni, stream));
    checkCudaErrors(cudaMemcpyAsync(sc.h_count, sc.d_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    return static_cast<int64_t>(*sc.h_count);
}

// ---- Parallel Branchless Binary Search (Searchsorted) ----
template <int DTYPE, int RIGHT>
__device__ __forceinline__ bool searchsorted_go_right_f32(float sm, float v) {
    return RIGHT ? !(sm > v) : !(sm >= v);
}

template <int DTYPE, typename OutT, int RIGHT>
__global__ __launch_bounds__(256) void k_searchsorted_t(
    const void* __restrict__ sorted, const void* __restrict__ values, OutT* __restrict__ out,
    int64_t total, int64_t sorted_len, int64_t vals_per_batch, int64_t batch_stride,
    FastDivmod vpb_dm, int use_u32
) {
    if (use_u32) {
        const uint32_t tot32 = static_cast<uint32_t>(total);
        const int32_t slen32 = static_cast<int32_t>(sorted_len);
        const bool batched = (batch_stride != 0);
        for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
             pos < tot32;
             pos += gridDim.x * blockDim.x) {
            int64_t s_base = 0;
            if (batched) {
                uint32_t rem = 0u;
                uint32_t b = fast_divmod_u32(pos, vpb_dm, rem);
                s_base = static_cast<int64_t>(b) * batch_stride;
            }
            int32_t l = 0;
            int32_t len = slen32;
            if (len > 0) {
                if constexpr (DTYPE <= 2) {
                    float v = load_elem_f32<DTYPE>(values, static_cast<int64_t>(pos));
                    int32_t r = len;
                    while (l < r) {
                        int32_t mid = l + ((r - l) >> 1);
                        float sm = load_elem_f32<DTYPE>(sorted, s_base + mid);
                        if (searchsorted_go_right_f32<DTYPE, RIGHT>(sm, v)) l = mid + 1;
                        else r = mid;
                    }
                } else if constexpr (DTYPE == 3) {
                    int32_t v = static_cast<const int32_t*>(values)[pos];
                    const int32_t* sp = static_cast<const int32_t*>(sorted) + s_base;
                    while (len > 1) {
                        int32_t half = len >> 1;
                        int32_t sm = __ldg(sp + l + half);
                        if (RIGHT ? (sm <= v) : (sm < v)) l += half;
                        len -= half;
                    }
                    int32_t sm = __ldg(sp + l);
                    if (RIGHT ? (sm <= v) : (sm < v)) l += 1;
                } else {
                    int64_t v = static_cast<const int64_t*>(values)[pos];
                    const int64_t* sp = static_cast<const int64_t*>(sorted) + s_base;
                    while (len > 1) {
                        int32_t half = len >> 1;
                        int64_t sm = __ldg(sp + l + half);
                        if (RIGHT ? (sm <= v) : (sm < v)) l += half;
                        len -= half;
                    }
                    int64_t sm = __ldg(sp + l);
                    if (RIGHT ? (sm <= v) : (sm < v)) l += 1;
                }
            }
            out[pos] = static_cast<OutT>(l);
        }
        return;
    }
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t s_base = (batch_stride == 0) ? 0 : ((pos / vals_per_batch) * batch_stride);
        int64_t l = 0, r = sorted_len;
        if constexpr (DTYPE <= 2) {
            float v = load_elem_f32<DTYPE>(values, pos);
            while (l < r) {
                int64_t m = l + ((r - l) >> 1);
                float sm = load_elem_f32<DTYPE>(sorted, s_base + m);
                if (RIGHT ? !(sm > v) : !(sm >= v)) l = m + 1;
                else r = m;
            }
        } else if constexpr (DTYPE == 3) {
            int32_t v = static_cast<const int32_t*>(values)[pos];
            const int32_t* sp = static_cast<const int32_t*>(sorted) + s_base;
            while (l < r) {
                int64_t m = l + ((r - l) >> 1);
                if (RIGHT ? (sp[m] <= v) : (sp[m] < v)) l = m + 1;
                else r = m;
            }
        } else {
            int64_t v = static_cast<const int64_t*>(values)[pos];
            const int64_t* sp = static_cast<const int64_t*>(sorted) + s_base;
            while (l < r) {
                int64_t m = l + ((r - l) >> 1);
                if (RIGHT ? (sp[m] <= v) : (sp[m] < v)) l = m + 1;
                else r = m;
            }
        }
        out[pos] = static_cast<OutT>(l);
    }
}

template <int DTYPE, typename OutT, int RIGHT>
static void launch_searchsorted_typed(
    const void* sorted, const void* values, OutT* io,
    int64_t batches, int64_t sorted_len, int64_t vals_per_batch, int64_t batch_stride
) {
    int64_t total = batches * vals_per_batch;
    int blocks = grid_blocks(total);
    bool fast_u32 = (total <= 0x7fffffffLL && sorted_len >= 0 && sorted_len <= 0x7fffffffLL
                     && (batch_stride == 0 || (vals_per_batch >= 1 && vals_per_batch <= 0x7fffffffLL)));
    FastDivmod dm = (fast_u32 && batch_stride != 0)
        ? make_fast_divmod(static_cast<uint32_t>(vals_per_batch))
        : FastDivmod{1u, 0u, 0u};
    k_searchsorted_t<DTYPE, OutT, RIGHT><<<blocks, 256, 0, fast_ops_stream()>>>(
        sorted, values, io, total, sorted_len, vals_per_batch, batch_stride, dm, fast_u32 ? 1 : 0);
}

} // anonymous namespace

void cuda_fast_topk_select_lastdim(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int64_t k, int largest, int mode, int dtype_id
) {
    if (rows <= 0 || width <= 0 || width > 8192) return;
    if (mode == 0 && (k <= 0 || k > width)) return;
    if (mode == 1 && (k < 1 || k > width)) return;
    if (dtype_id == 0) dispatch_topk_select<0>(x, val_out, idx_out, rows, width, k, largest, mode);
    else if (dtype_id == 1) dispatch_topk_select<1>(x, val_out, idx_out, rows, width, k, largest, mode);
    else if (dtype_id == 2) dispatch_topk_select<2>(x, val_out, idx_out, rows, width, k, largest, mode);
    checkCudaErrors(cudaGetLastError());
}

int64_t cuda_fast_unique_1d(
    int dev_id, const void* x, void* out_buf, int64_t n, int dtype_id
) {
    if (n <= 0) return 0;
    if (dtype_id == 3) return cub_unique_1d_impl<int32_t>(dev_id, static_cast<const int32_t*>(x), static_cast<int32_t*>(out_buf), n);
    if (dtype_id == 4) return cub_unique_1d_impl<int64_t>(dev_id, static_cast<const int64_t*>(x), static_cast<int64_t*>(out_buf), n);
    if (dtype_id == 0) return cub_unique_1d_impl<float>(dev_id, static_cast<const float*>(x), static_cast<float*>(out_buf), n);
    return -1;
}

int64_t cuda_fast_nonzero(
    int dev_id, const void* x, int64_t* out_coords,
    int ndim, const int64_t* shape, int64_t n, int dtype_id
) {
    if (n <= 0) return 0;
    if (ndim <= 0 || ndim > 8 || n > 2147483647LL || dev_id < 0 || dev_id >= 16) return -1;
    std::lock_guard<std::mutex> lk(scratch_mutex(dev_id));
    cudaStream_t stream = fast_ops_stream(dev_id);
    ScratchStreamGuard scratch_guard(dev_id, stream);
    auto& sc = device_scratch(dev_id);
    if (!sc.ensure_counts()) return -1;
    int ni = static_cast<int>(n);
    thrust::counting_iterator<int64_t> itr(0);
    size_t temp_bytes = 0;
    const uint8_t* dummy_flags = nullptr;
    int64_t* dummy_flat = nullptr;
    checkCudaErrors(cub::DeviceSelect::Flagged(
        nullptr, temp_bytes, itr, dummy_flags, dummy_flat, sc.d_count, ni, stream));
    size_t flags_bytes = (dtype_id == 5) ? 0 : align256(static_cast<size_t>(n));
    size_t flat_bytes = (ndim == 1) ? 0 : align256(static_cast<size_t>(n) * sizeof(int64_t));
    void* base = sc.ensure_buf(flags_bytes + flat_bytes + (temp_bytes > 0 ? temp_bytes : 256));
    if (!base) return -1;
    uint8_t* cur = static_cast<uint8_t*>(base);
    const uint8_t* flags = nullptr;
    if (dtype_id == 5) {
        flags = static_cast<const uint8_t*>(x);
    } else {
        uint8_t* wf = cur;
        cur += flags_bytes;
        int blocks = grid_blocks(n);
        if (dtype_id == 0)      k_make_nz_flags<0><<<blocks, 256, 0, stream>>>(x, wf, n);
        else if (dtype_id == 1) k_make_nz_flags<1><<<blocks, 256, 0, stream>>>(x, wf, n);
        else if (dtype_id == 2) k_make_nz_flags<2><<<blocks, 256, 0, stream>>>(x, wf, n);
        else if (dtype_id == 3) k_make_nz_flags<3><<<blocks, 256, 0, stream>>>(x, wf, n);
        else if (dtype_id == 4) k_make_nz_flags<4><<<blocks, 256, 0, stream>>>(x, wf, n);
        else return -1;
        flags = wf;
    }
    int64_t* flat_dst = (ndim == 1) ? out_coords : reinterpret_cast<int64_t*>(cur);
    cur += flat_bytes;
    void* d_temp = cur;
    checkCudaErrors(cub::DeviceSelect::Flagged(
        d_temp, temp_bytes, itr, flags, flat_dst, sc.d_count, ni, stream));
    checkCudaErrors(cudaMemcpyAsync(sc.h_count, sc.d_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    int64_t nnz = static_cast<int64_t>(*sc.h_count);
    if (ndim > 1 && nnz > 0) {
        UnravelShape us{};
        us.ndim = ndim;
        for (int d = 0; d < ndim; ++d) us.dims[d] = shape[d];
        k_unravel_coords<<<grid_blocks(nnz), 256, 0, stream>>>(flat_dst, out_coords, nnz, us);
        checkCudaErrors(cudaGetLastError());
    }
    return nnz;
}

template <typename T>
struct RowBcastLoad {
    const T* base;
    int64_t row_len;
    uint64_t row_mask;
    __host__ __device__ __forceinline__ T operator()(int64_t i) const {
        int64_t col = row_mask ? static_cast<int64_t>(static_cast<uint64_t>(i) & row_mask) : (i % row_len);
        return base[col];
    }
};

template <typename T>
static int64_t cub_masked_select_row_bcast_typed(
    int dev_id, const T* x, const uint8_t* mask, T* out_buf, int64_t n, int64_t row_len
) {
    if (n <= 0) return 0;
    if (n > 2147483647LL || dev_id < 0 || dev_id >= 16 || row_len <= 0) return -1;
    std::lock_guard<std::mutex> lk(scratch_mutex(dev_id));
    cudaStream_t stream = fast_ops_stream(dev_id);
    ScratchStreamGuard scratch_guard(dev_id, stream);
    auto& sc = device_scratch(dev_id);
    if (!sc.ensure_counts()) return -1;
    int ni = static_cast<int>(n);
    uint64_t rmask = ((row_len & (row_len - 1)) == 0) ? static_cast<uint64_t>(row_len - 1) : 0ull;
    auto it = thrust::make_transform_iterator(
        thrust::counting_iterator<int64_t>(0),
        RowBcastLoad<T>{x, row_len, rmask});
    size_t temp_bytes = 0;
    checkCudaErrors(cub::DeviceSelect::Flagged(
        nullptr, temp_bytes, it, mask, out_buf, sc.d_count, ni, stream));
    void* d_temp = sc.ensure_buf(temp_bytes > 0 ? temp_bytes : 256);
    if (!d_temp) return -1;
    checkCudaErrors(cub::DeviceSelect::Flagged(
        d_temp, temp_bytes, it, mask, out_buf, sc.d_count, ni, stream));
    checkCudaErrors(cudaMemcpyAsync(sc.h_count, sc.d_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    return static_cast<int64_t>(*sc.h_count);
}

int64_t cuda_fast_masked_select_flat(
    int dev_id, const void* x, const uint8_t* mask, void* out_buf,
    int64_t n, int elem_bytes) {
    return cuda_fast_masked_select_flat(dev_id, x, mask, out_buf, n, elem_bytes, 0);
}

int64_t cuda_fast_masked_select_flat(
    int dev_id, const void* x, const uint8_t* mask, void* out_buf,
    int64_t n, int elem_bytes, int64_t row_bcast_len
) {
    if (n <= 0) return 0;
    if (row_bcast_len > 0) {
        if (elem_bytes == 4) return cub_masked_select_row_bcast_typed<uint32_t>(dev_id, static_cast<const uint32_t*>(x), mask, static_cast<uint32_t*>(out_buf), n, row_bcast_len);
        if (elem_bytes == 2) return cub_masked_select_row_bcast_typed<uint16_t>(dev_id, static_cast<const uint16_t*>(x), mask, static_cast<uint16_t*>(out_buf), n, row_bcast_len);
        if (elem_bytes == 8) return cub_masked_select_row_bcast_typed<uint64_t>(dev_id, static_cast<const uint64_t*>(x), mask, static_cast<uint64_t*>(out_buf), n, row_bcast_len);
        if (elem_bytes == 1) return cub_masked_select_row_bcast_typed<uint8_t>(dev_id, static_cast<const uint8_t*>(x), mask, static_cast<uint8_t*>(out_buf), n, row_bcast_len);
        return -1;
    }
    if (elem_bytes == 4) return cub_masked_select_typed<uint32_t>(dev_id, static_cast<const uint32_t*>(x), mask, static_cast<uint32_t*>(out_buf), n);
    if (elem_bytes == 2) return cub_masked_select_typed<uint16_t>(dev_id, static_cast<const uint16_t*>(x), mask, static_cast<uint16_t*>(out_buf), n);
    if (elem_bytes == 8) return cub_masked_select_typed<uint64_t>(dev_id, static_cast<const uint64_t*>(x), mask, static_cast<uint64_t*>(out_buf), n);
    if (elem_bytes == 1) return cub_masked_select_typed<uint8_t>(dev_id, static_cast<const uint8_t*>(x), mask, static_cast<uint8_t*>(out_buf), n);
    return -1;
}

void cuda_fast_searchsorted(
    const void* sorted, const void* values, void* out,
    int64_t batches, int64_t sorted_len, int64_t vals_per_batch, int64_t batch_stride,
    int right, int out_i32, int dtype_id
) {
    int64_t total = batches * vals_per_batch;
    if (total <= 0) return;
    auto dispatch_out = [&](auto out_tag) {
        using OutT = decltype(out_tag);
        OutT* io = static_cast<OutT*>(out);
        if (right) {
            switch (dtype_id) {
                case 0: launch_searchsorted_typed<0, OutT, 1>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 1: launch_searchsorted_typed<1, OutT, 1>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 2: launch_searchsorted_typed<2, OutT, 1>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 3: launch_searchsorted_typed<3, OutT, 1>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 4: launch_searchsorted_typed<4, OutT, 1>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                default: break;
            }
        } else {
            switch (dtype_id) {
                case 0: launch_searchsorted_typed<0, OutT, 0>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 1: launch_searchsorted_typed<1, OutT, 0>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 2: launch_searchsorted_typed<2, OutT, 0>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 3: launch_searchsorted_typed<3, OutT, 0>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 4: launch_searchsorted_typed<4, OutT, 0>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                default: break;
            }
        }
    };
    if (out_i32) dispatch_out(int32_t{});
    else         dispatch_out(int64_t{});
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
