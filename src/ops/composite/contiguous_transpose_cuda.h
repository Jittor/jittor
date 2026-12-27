#pragma once

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace jittor {
namespace cuda_transpose {

// In a 32-wide tile a warp spans W rows of 32/W packs. For fixed k,
// the bank is (c+k)^r. For 64 columns the warp spans W/2 rows instead:
// fold the extra column bit into the now free W/2 bit. Apply it to both
// axes so the transposed read is also a permutation of all 32 banks.
template<int T, int W>
__device__ __forceinline__ unsigned bank_index(unsigned r, unsigned c) {
    const unsigned x = r ^ c;
    return T == 32 ? x : x ^ ((x >> 5) * (W / 2));
}

// Keep halves in full words and split 64-bit elements across two planes.
template<class Raw, int T, int W, int threads>
__global__ void transpose_tile(const Raw* __restrict__ src, Raw* __restrict__ dst,
                            unsigned rows, unsigned cols) {
    constexpr int planes = sizeof(Raw) == 8 ? 2 : 1;
    __shared__ unsigned tile[planes][T][T];
    const unsigned base = blockIdx.z * rows * cols;
    const unsigned y = blockIdx.y * T, x = blockIdx.x * T;
    static_assert(T*T % (W*threads) == 0, "whole warps of packs");
    #pragma unroll
    for (int i = 0; i < T*T / W; i += threads) {
        const unsigned r = (i + threadIdx.x) / (T / W);
        const unsigned c = threadIdx.x % (T / W) * W;
        if (y + r < rows && x + c < cols) {
            const Raw* p = src + base + (y + r) * cols + x + c;
            Raw lanes[W];
            if (W == 1) lanes[0] = *p;
            else {
                uint4 pack = *reinterpret_cast<const uint4*>(p);
                memcpy(lanes, &pack, sizeof(lanes));
            }
            #pragma unroll
            for (int k = 0; k < W; ++k) {
                tile[0][r][bank_index<T,W>(r, c+k)] = unsigned(lanes[k]);
                if (planes == 2) tile[1][r][bank_index<T,W>(r, c+k)] = unsigned(uint64_t(lanes[k]) >> 32);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < T*T / W; i += threads) {
        const unsigned c = (i + threadIdx.x) / (T / W);
        const unsigned r = threadIdx.x % (T / W) * W;
        if (x + c < cols && y + r < rows) {
            Raw lanes[W];
            #pragma unroll
            for (int k = 0; k < W; ++k) {
                lanes[k] = Raw(tile[0][r+k][bank_index<T,W>(r+k, c)]);
                if (planes == 2) lanes[k] |= Raw(uint64_t(tile[1][r+k][bank_index<T,W>(r+k, c)]) << 32);
            }
            Raw* p = dst + base + (x + c) * rows + y + r;
            if (W == 1) *p = lanes[0];
            else {
                uint4 pack;
                memcpy(&pack, lanes, sizeof(lanes));
                // nvcc 12.2 scalarizes a uint4 assignment after the
                // shared gather. Keep this one aligned global transaction.
                asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                             :: "l"(p), "r"(pack.x), "r"(pack.y),
                                "r"(pack.z), "r"(pack.w) : "memory");
            }
        }
    }
}

// Dense matrices only. The caller proves the batch strides and keeps its
// general implementation for padded, permuted or very large batches.
template<class Raw>
inline bool launch(const void* input, void* output, int64_t rows, int64_t cols,
                   int64_t total, cudaStream_t stream) {
    if (rows < 16 || cols < 16 || total <= 0 || total > INT32_MAX) return false;
    const auto batches = total / rows / cols;
    if (batches > 65535 || rows > 65535 * 32) return false;
    const dim3 grid((cols + 31) / 32, (rows + 31) / 32, batches);
    const auto* src = static_cast<const Raw*>(input);
    auto* dst = static_cast<Raw*>(output);
    constexpr int width = 16 / sizeof(Raw);
    const auto addr = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
    if (addr % sizeof(Raw)) return false;
    // Whole packs on both axes make a single bounds check per pack
    // sufficient even in the partial tiles. Prefer wider tiles for halves
    // and for large 32-bit matrices.
    if (!(addr % 16) && !(rows % width) && !(cols % width)) {
        if (rows >= 64 && cols >= 64 && (sizeof(Raw) == 2 ||
                (sizeof(Raw) == 4 && total >= (1 << 24)))) {
            const dim3 wide((cols+63) / 64, (rows+63) / 64, batches);
            transpose_tile<Raw, 64, width, 512><<<wide, 512, 0, stream>>>(src, dst, rows, cols);
        } else {
            constexpr int threads = sizeof(Raw) == 8 ? 256 : 128;
            transpose_tile<Raw, 32, width, threads><<<grid, threads, 0, stream>>>(src, dst, rows, cols);
        }
    } else {
        transpose_tile<Raw, 32, 1, 256><<<grid, 256, 0, stream>>>(src, dst, rows, cols);
    }
    return true;
}

} // namespace cuda_transpose
} // namespace jittor
#endif
