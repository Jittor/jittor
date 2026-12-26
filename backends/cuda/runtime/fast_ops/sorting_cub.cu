// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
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

// ---- CUB BlockRadixSort selection for topk / kthvalue / median / sort / argsort (width <= 2048) ----
template <int LARGEST>
__device__ __forceinline__ uint32_t float_to_radix_key(float v) {
    if (isnan(v)) return LARGEST ? 0x00000001u : 0xffc00000u;
    if (v == 0.0f) v = 0.0f; // canonicalize -0.0f == +0.0f for index tie-breaking
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    uint32_t ordered = u ^ mask;
    return LARGEST ? ~ordered : ordered;
}

template <int DTYPE, int LARGEST, int MODE, int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ __launch_bounds__(BLOCK_THREADS) void k_radix_select_lastdim(
    const void* __restrict__ xp, void* __restrict__ val_out, int64_t* __restrict__ idx_out,
    int64_t rows, int width, int k
) {
    using BlockRadixSort = cub::BlockRadixSort<uint32_t, BLOCK_THREADS, ITEMS_PER_THREAD, int>;
    __shared__ typename BlockRadixSort::TempStorage temp_storage;
    __shared__ int s_nan_idx;

    const int tid = threadIdx.x;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * static_cast<int64_t>(width);
        if constexpr (MODE == 2) {
            if (tid == 0) s_nan_idx = width;
            __syncthreads();
        }
        uint32_t keys[ITEMS_PER_THREAD];
        int idxs[ITEMS_PER_THREAD];
        #pragma unroll
        for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
            int i = tid * ITEMS_PER_THREAD + m;
            if (i < width) {
                float v = load_elem_f32<DTYPE>(xp, base + i);
                keys[m] = float_to_radix_key<LARGEST>(v);
                idxs[m] = i;
                if constexpr (MODE == 2) {
                    if (isnan(v)) atomicMin(&s_nan_idx, i);
                }
            } else {
                keys[m] = 0xffffffffu;
                idxs[m] = 0x7fffffff;
            }
        }
        BlockRadixSort(temp_storage).Sort(keys, idxs);

        if constexpr (MODE == 0) {
            const int64_t obase = row * static_cast<int64_t>(k);
            #pragma unroll
            for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                int pos = tid * ITEMS_PER_THREAD + m;
                if (pos < k) {
                    int orig = idxs[m];
                    store_elem_f32<DTYPE>(val_out, obase + pos, load_elem_f32<DTYPE>(xp, base + orig));
                    idx_out[obase + pos] = static_cast<int64_t>(orig);
                }
            }
        } else if constexpr (MODE == 1) {
            const int target = k - 1;
            const int lo = tid * ITEMS_PER_THREAD;
            if (target >= lo && target < lo + ITEMS_PER_THREAD) {
                int orig = idxs[target - lo];
                store_elem_f32<DTYPE>(val_out, row, load_elem_f32<DTYPE>(xp, base + orig));
                idx_out[row] = static_cast<int64_t>(orig);
            }
        } else if constexpr (MODE == 2) {
            __syncthreads();
            if (s_nan_idx < width) {
                if (tid == 0) {
                    store_elem_f32<DTYPE>(val_out, row, __int_as_float(0x7fc00000));
                    idx_out[row] = static_cast<int64_t>(s_nan_idx);
                }
            } else {
                const int target = (width - 1) >> 1;
                const int lo = tid * ITEMS_PER_THREAD;
                if (target >= lo && target < lo + ITEMS_PER_THREAD) {
                    int orig = idxs[target - lo];
                    store_elem_f32<DTYPE>(val_out, row, load_elem_f32<DTYPE>(xp, base + orig));
                    idx_out[row] = static_cast<int64_t>(orig);
                }
            }
        } else if constexpr (MODE == 3) {
            const int64_t obase = row * static_cast<int64_t>(width);
            #pragma unroll
            for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                int pos = tid * ITEMS_PER_THREAD + m;
                if (pos < width) {
                    int orig = idxs[m];
                    store_elem_f32<DTYPE>(val_out, obase + pos, load_elem_f32<DTYPE>(xp, base + orig));
                    idx_out[obase + pos] = static_cast<int64_t>(orig);
                }
            }
        } else {
            const int64_t obase = row * static_cast<int64_t>(width);
            #pragma unroll
            for (int m = 0; m < ITEMS_PER_THREAD; ++m) {
                int pos = tid * ITEMS_PER_THREAD + m;
                if (pos < width) idx_out[obase + pos] = static_cast<int64_t>(idxs[m]);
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
        float vals[ITEMS_PER_LANE];
        uint8_t active = 0;
        #pragma unroll
        for (int m = 0; m < ITEMS_PER_LANE; ++m) {
            int col = lane + (m << 5);
            if (col < width) {
                float v = load_elem_f32<DTYPE>(xp, base + col);
                vals[m] = v;
                keys[m] = float_to_radix_key<LARGEST>(v);
                active |= static_cast<uint8_t>(1u << m);
            } else {
                vals[m] = 0.0f;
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
                float win_v = 0.0f;
                #pragma unroll
                for (int m = 0; m < ITEMS_PER_LANE; ++m) {
                    if (m == win_m) {
                        win_v = vals[m];
                        active &= static_cast<uint8_t>(~(1u << m));
                    }
                }
                store_elem_f32<DTYPE>(val_out, obase + step, win_v);
                idx_out[obase + step] = static_cast<int64_t>(bi);
            }
        }
    }
}

template <int DTYPE, int LARGEST, int MODE>
static void launch_radix_select_sized(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int w, int ki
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
        k_radix_select_lastdim<DTYPE, LARGEST, MODE, 64, 4><<<blocks, 64, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki);
    } else if (w <= 512) {
        k_radix_select_lastdim<DTYPE, LARGEST, MODE, 128, 4><<<blocks, 128, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki);
    } else if (w <= 1024) {
        k_radix_select_lastdim<DTYPE, LARGEST, MODE, 256, 4><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki);
    } else {
        k_radix_select_lastdim<DTYPE, LARGEST, MODE, 256, 8><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, w, ki);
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
        if (largest) launch_radix_select_sized<DTYPE, 1, 0>(x, val_out, idx_out, rows, w, ki);
        else         launch_radix_select_sized<DTYPE, 0, 0>(x, val_out, idx_out, rows, w, ki);
    } else if (mode == 1) {
        launch_radix_select_sized<DTYPE, 0, 1>(x, val_out, idx_out, rows, w, ki);
    } else if (mode == 2) {
        launch_radix_select_sized<DTYPE, 0, 2>(x, val_out, idx_out, rows, w, ki);
    } else if (mode == 3) {
        if (largest) launch_radix_select_sized<DTYPE, 1, 3>(x, val_out, idx_out, rows, w, w);
        else         launch_radix_select_sized<DTYPE, 0, 3>(x, val_out, idx_out, rows, w, w);
    } else {
        if (largest) launch_radix_select_sized<DTYPE, 1, 4>(x, val_out, idx_out, rows, w, w);
        else         launch_radix_select_sized<DTYPE, 0, 4>(x, val_out, idx_out, rows, w, w);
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

// ---- Parallel Binary Search (Searchsorted) ----
template <int DTYPE, typename OutT, int RIGHT>
__global__ void k_searchsorted_t(
    const void* __restrict__ sorted, const void* __restrict__ values, OutT* __restrict__ out,
    int64_t batches, int64_t sorted_len, int64_t vals_per_batch, int64_t batch_stride
) {
    const int64_t total = batches * vals_per_batch;
    for (int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pos < total;
         pos += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t b = pos / vals_per_batch;
        int64_t s_base = b * batch_stride;
        int64_t l = 0, r = sorted_len;
        if constexpr (DTYPE <= 2) {
            float v = load_elem_f32<DTYPE>(values, pos);
            while (l < r) {
                int64_t m = (l + r) >> 1;
                float sm = load_elem_f32<DTYPE>(sorted, s_base + m);
                if (RIGHT ? !(sm > v) : !(sm >= v)) l = m + 1;
                else r = m;
            }
        } else if constexpr (DTYPE == 3) {
            int32_t v = static_cast<const int32_t*>(values)[pos];
            const int32_t* sp = static_cast<const int32_t*>(sorted) + s_base;
            while (l < r) {
                int64_t m = (l + r) >> 1;
                if (RIGHT ? (sp[m] <= v) : (sp[m] < v)) l = m + 1;
                else r = m;
            }
        } else {
            int64_t v = static_cast<const int64_t*>(values)[pos];
            const int64_t* sp = static_cast<const int64_t*>(sorted) + s_base;
            while (l < r) {
                int64_t m = (l + r) >> 1;
                if (RIGHT ? (sp[m] <= v) : (sp[m] < v)) l = m + 1;
                else r = m;
            }
        }
        out[pos] = static_cast<OutT>(l);
    }
}

} // anonymous namespace

void cuda_fast_topk_select_lastdim(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int64_t k, int largest, int mode, int dtype_id
) {
    if (rows <= 0 || width <= 0 || width > 2048) return;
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
    int blocks = grid_blocks(total);
    if (out_i32) {
        int32_t* io = static_cast<int32_t*>(out);
        if (right) {
            switch (dtype_id) {
                case 0: k_searchsorted_t<0, int32_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 1: k_searchsorted_t<1, int32_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 2: k_searchsorted_t<2, int32_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 3: k_searchsorted_t<3, int32_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 4: k_searchsorted_t<4, int32_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                default: break;
            }
        } else {
            switch (dtype_id) {
                case 0: k_searchsorted_t<0, int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 1: k_searchsorted_t<1, int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 2: k_searchsorted_t<2, int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 3: k_searchsorted_t<3, int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 4: k_searchsorted_t<4, int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                default: break;
            }
        }
    } else {
        int64_t* io = static_cast<int64_t*>(out);
        if (right) {
            switch (dtype_id) {
                case 0: k_searchsorted_t<0, int64_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 1: k_searchsorted_t<1, int64_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 2: k_searchsorted_t<2, int64_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 3: k_searchsorted_t<3, int64_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 4: k_searchsorted_t<4, int64_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                default: break;
            }
        } else {
            switch (dtype_id) {
                case 0: k_searchsorted_t<0, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 1: k_searchsorted_t<1, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 2: k_searchsorted_t<2, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 3: k_searchsorted_t<3, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                case 4: k_searchsorted_t<4, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(sorted, values, io, batches, sorted_len, vals_per_batch, batch_stride); break;
                default: break;
            }
        }
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
