#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include "core/var.h"
#include "core/var_slices.h"
#include "ops/composite/index_bounds.h"

namespace jittor {

template<class Pack, class Index>
__global__ static void packed_slice_write(Pack* target, const Pack* source,
                                         Index rows, Index columns, Index pitch) {
    const Index row_step = Index(gridDim.x) * blockDim.y;
    const Index column_step = Index(gridDim.y) * blockDim.x;
    for (Index row = Index(blockIdx.x) * blockDim.y + threadIdx.y;
         row < rows; row += row_step) {
        for (Index column = Index(blockIdx.y) * blockDim.x + threadIdx.x;
             column < columns; column += column_step) {
            target[row * pitch + column] = source[row * columns + column];
        }
    }
}

template<class Pack, class Index, class T>
static void launch_packed_slice(T* target, const T* source,
                                Index rows, Index columns, Index pitch) {
    const Index width = sizeof(Pack) / sizeof(T);
    columns /= width;
    pitch /= width;
    constexpr int threads = 256;
    int column_threads = 1;
    while (column_threads < threads && column_threads < columns)
        column_threads *= 2;
    const int row_threads = threads / column_threads;
    const dim3 block(column_threads, row_threads);
    const dim3 grid(std::min<Index>((rows - 1) / row_threads + 1, 4096),
                    std::min<Index>((columns - 1) / column_threads + 1, 65535));
    packed_slice_write<<<grid, block>>>(
        reinterpret_cast<Pack*>(target), reinterpret_cast<const Pack*>(source),
        rows, columns, pitch);
}

// A plain unit-step interval through a dense tensor is a pitched copy.
// Handle the common single-interval assignment directly without computing
// a slice index for every element. The ordinary scatter owns other indices.
template<class Index, class T>
static bool try_packed_slice_write(const Var* out, const Var* data,
                                  const VarSlices& slices, T* target, const T* source) {
    const int rank = out->shape.size();
    if (rank == 0 || data->num <= 0 || data->shape.size() != rank || slices.n > rank ||
        !out->is_contiguous() || !data->is_contiguous())
        return false;
    const auto dst_address = reinterpret_cast<uintptr_t>(target);
    const auto src_address = reinterpret_cast<uintptr_t>(source);
    if (dst_address < src_address + data->size && src_address < dst_address + out->size)
        return false;

    int cut = -1;
    Index start = 0;
    for (int axis = 0; axis < rank; ++axis) {
        const auto extent = out->shape[axis];
        int64 begin = 0, end = extent;
        if (axis < slices.n) {
            const auto& item = slices.slices[axis];
            if (!item.is_slice())
                return false;
            if (item.slice.mask != 7) {
                if (item.slice.step != 1)
                    return false;
                begin = item.slice.start;
                end = item.slice.stop;
            }
        }
        if (begin < 0 || end > extent || end < begin || data->shape[axis] != end - begin)
            return false;
        if (begin != 0 || end != extent) {
            if (cut >= 0)
                return false;
            cut = axis;
            start = begin;
        }
    }
    if (cut < 0)
        cut = 0;
    Index inner = 1;
    for (int axis = cut + 1; axis < rank; ++axis)
        inner *= out->shape[axis];
    const Index columns = inner * data->shape[cut];
    const Index pitch = inner * out->shape[cut];
    const Index rows = data->num / columns;
    auto* destination = target + start * inner;
    const uintptr_t alignment = reinterpret_cast<uintptr_t>(destination) | src_address |
        (uintptr_t(columns) * sizeof(T)) | (uintptr_t(pitch) * sizeof(T));
    if constexpr (sizeof(T) < 16) {
        if ((alignment & 15) == 0) {
            launch_packed_slice<uint4>(destination, source, rows, columns, pitch);
            return true;
        }
    }
    if constexpr (sizeof(T) < 8) {
        if ((alignment & 7) == 0) {
            launch_packed_slice<uint2>(destination, source, rows, columns, pitch);
            return true;
        }
    }
    return false;
}

template<int D, bool AlignedVec, class IdxT>
__global__ static void fast_row_scatter_add_f32_k(
    float* __restrict__ op, const float* __restrict__ dp,
    const IdxT* __restrict__ vp, int64_t M, int64_t N, IndexFault* fault) {
    const int64_t m = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool valid = (m < M);
    int64_t idx = -1;
    float v[D];
    if (valid) {
        idx = bounded_index(int64_t(vp[m]), N, 0, fault);
        if (idx < 0) idx += N;
        if constexpr (D == 2 && AlignedVec) {
            float2 tmp = reinterpret_cast<const float2*>(dp)[m];
            v[0] = tmp.x;
            v[1] = tmp.y;
        } else if constexpr (D == 4 && AlignedVec) {
            float4 tmp = reinterpret_cast<const float4*>(dp)[m];
            v[0] = tmp.x;
            v[1] = tmp.y;
            v[2] = tmp.z;
            v[3] = tmp.w;
        } else {
            #pragma unroll
            for (int d = 0; d < D; ++d) v[d] = dp[m * D + d];
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned active = __ballot_sync(0xffffffffu, valid);
    if (!valid) return;
    const unsigned peer = __match_any_sync(active, idx);
    const int lane = threadIdx.x & 31;
    if (peer == (1u << lane)) {
        float* dst = op + idx * D;
        #pragma unroll
        for (int d = 0; d < D; ++d) atomicAdd(dst + d, v[d]);
        return;
    }
    // 5-step O(log2(32)) masked-tree reduction across arbitrary matching lanes.
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const unsigned w = 1u << s;
        const unsigned base = unsigned(lane) & ~((w << 1) - 1u);
        const unsigned half_bits = (1u << w) - 1u;
        const unsigned lo_mask = peer & (half_bits << base);
        const unsigned hi_mask = peer & (half_bits << (base + w));
        const int hi_lane = hi_mask ? (__ffs(hi_mask) - 1) : lane;
        const bool is_lo_rep = lo_mask && hi_mask && (lane == (__ffs(lo_mask) - 1));
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            const float other = __shfl_sync(peer, v[d], hi_lane);
            if (is_lo_rep) v[d] += other;
        }
    }
    if (lane == (__ffs(peer) - 1)) {
        float* dst = op + idx * D;
        #pragma unroll
        for (int d = 0; d < D; ++d) atomicAdd(dst + d, v[d]);
    }
#else
    if (!valid) return;
    float* dst = op + idx * D;
    #pragma unroll
    for (int d = 0; d < D; ++d) atomicAdd(dst + d, v[d]);
#endif
}

template<class T>
__device__ __forceinline__ float scatter_to_float(T v);
template<> __device__ __forceinline__ float scatter_to_float<float>(float v) { return v; }
#if !defined(IS_ROCM)
template<> __device__ __forceinline__ float scatter_to_float<__half>(__half v) { return __half2float(v); }
template<> __device__ __forceinline__ float scatter_to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
#endif

template<class T>
__device__ __forceinline__ T scatter_from_float(float v);
template<> __device__ __forceinline__ float scatter_from_float<float>(float v) { return v; }
#if !defined(IS_ROCM)
template<> __device__ __forceinline__ __half scatter_from_float<__half>(float v) { return __float2half(v); }
template<> __device__ __forceinline__ __nv_bfloat16 scatter_from_float<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
#endif

#if !defined(IS_ROCM)
template<class PairT>
__device__ __forceinline__ float2 scatter_pair_to_float2(PairT v);
template<> __device__ __forceinline__ float2 scatter_pair_to_float2<__half2>(__half2 v) {
    return __half22float2(v);
}
template<> __device__ __forceinline__ float2 scatter_pair_to_float2<__nv_bfloat162>(__nv_bfloat162 v) {
    return __bfloat1622float2(v);
}

template<class PairT>
__device__ __forceinline__ PairT scatter_float2_to_pair(float2 v);
template<> __device__ __forceinline__ __half2 scatter_float2_to_pair<__half2>(float2 v) {
    return __float22half2_rn(v);
}
template<> __device__ __forceinline__ __nv_bfloat162 scatter_float2_to_pair<__nv_bfloat162>(float2 v) {
    return __float22bfloat162_rn(v);
}

template<class PairT>
__device__ __forceinline__ void scatter_atomic_add_pair(PairT* dst, PairT val) {
    if constexpr (std::is_same<PairT, __nv_bfloat162>::value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        atomicAdd(dst, val);
#else
        __nv_bfloat16* s = reinterpret_cast<__nv_bfloat16*>(dst);
        const __nv_bfloat16* v = reinterpret_cast<const __nv_bfloat16*>(&val);
        atomicAdd(s, v[0]);
        atomicAdd(s + 1, v[1]);
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        atomicAdd(dst, val);
#else
        __half* s = reinterpret_cast<__half*>(dst);
        const __half* v = reinterpret_cast<const __half*>(&val);
        atomicAdd(s, v[0]);
        atomicAdd(s + 1, v[1]);
#endif
    }
}

// Source-centric coalesced row scatter-add using packed 32-bit pair atomic
// updates (native `atom.add.noftz.f16x2` on SM70+, native `atom.add.noftz.bf16x2`
// on SM90+, or packed 32-bit CAS on SM80-SM89, avoiding adjacent-halfword L2
// serialization). Each warp loads the row index once in lane 0 and broadcasts
// via __shfl_sync, avoiding D redundant global index loads.
template<int WPR, class PairT, class IdxT>
__global__ static void __launch_bounds__(256) fast_wide_row_scatter_add_pair_k(
    PairT* __restrict__ op2, const PairT* __restrict__ dp2,
    const IdxT* __restrict__ vp, int64_t M, int64_t N, int64_t D2, IndexFault* fault) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerBlock = kWarpsPerBlock / WPR;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_block = warp_in_block / WPR;
    const int sub_warp = warp_in_block % WPR;
    const int64_t row_start = int64_t(blockIdx.x) * kRowsPerBlock + row_in_block;
    const int64_t row_stride = int64_t(gridDim.x) * kRowsPerBlock;
    const int col_start = sub_warp * 32 + lane;
    const int col_stride = WPR * 32;

    for (int64_t m = row_start; m < M; m += row_stride) {
        int64_t idx = 0;
        if (lane == 0) {
            idx = bounded_index(int64_t(vp[m]), N, 0, fault);
        }
        idx = __shfl_sync(0xffffffffu, idx, 0);
        PairT* dst = op2 + idx * D2;
        const PairT* src = dp2 + m * D2;
        #pragma unroll 4
        for (int64_t k = col_start; k < D2; k += col_stride) {
            scatter_atomic_add_pair(dst + k, src[k]);
        }
    }
}

// High-collision target-centric packed-pair scatter-add (zero atomics, FP32
// accumulation). Initializes accumulators from the original destination element
// so cancelling updates (e.g., dst=-2^127 with +2^127 + 2^127) do not overflow
// BF16/FP32 range, while guarding stores with `any_hit` to leave untouched rows
// bitwise unchanged.
template<class PairT, class IdxT>
__global__ static void __launch_bounds__(256) fast_high_coll_row_scatter_add_pair_k(
    PairT* __restrict__ op2, const PairT* __restrict__ dp2,
    const IdxT* __restrict__ vp, int64_t M, int64_t N, int64_t D2, IndexFault* fault) {
    __shared__ int64_t s_idx[256];
    const int64_t n = int64_t(blockIdx.y);
    const int64_t col_stride = int64_t(gridDim.x) * 256;
    for (int64_t col_base = int64_t(blockIdx.x) * 256; col_base < D2; col_base += col_stride) {
        const int64_t col = col_base + threadIdx.x;
        const bool in_col = (col < D2);
        float2 init = in_col ? scatter_pair_to_float2(op2[n * D2 + col]) : make_float2(0.0f, 0.0f);
        float acc0 = init.x;
        float acc1 = init.y;
        bool any_hit = false;
        for (int64_t m_base = 0; m_base < M; m_base += 256) {
            const int chunk = int((M - m_base) < 256 ? (M - m_base) : 256);
            if (threadIdx.x < chunk) {
                s_idx[threadIdx.x] = bounded_index(int64_t(vp[m_base + threadIdx.x]), N, 0, fault);
            }
            __syncthreads();
            for (int k = 0; k < chunk; ++k) {
                if (s_idx[k] == n) {
                    any_hit = true;
                    if (in_col) {
                        float2 v = scatter_pair_to_float2(dp2[(m_base + k) * D2 + col]);
                        acc0 += v.x;
                        acc1 += v.y;
                    }
                }
            }
            __syncthreads();
        }
        if (any_hit && in_col) {
            op2[n * D2 + col] = scatter_float2_to_pair<PairT>(make_float2(acc0, acc1));
        }
    }
}

// High-collision target-centric scalar scatter-add for odd/unaligned half/bf16
// (zero atomics, destination-initialized FP32 accumulation).
template<class T, class IdxT>
__global__ static void __launch_bounds__(256) fast_high_coll_row_scatter_add_scalar_k(
    T* __restrict__ op, const T* __restrict__ dp,
    const IdxT* __restrict__ vp, int64_t M, int64_t N, int64_t D, IndexFault* fault) {
    __shared__ int64_t s_idx[256];
    const int64_t n = int64_t(blockIdx.y);
    const int64_t col_stride = int64_t(gridDim.x) * 256;
    for (int64_t col_base = int64_t(blockIdx.x) * 256; col_base < D; col_base += col_stride) {
        const int64_t col = col_base + threadIdx.x;
        const bool in_col = (col < D);
        float acc = in_col ? scatter_to_float(op[n * D + col]) : 0.0f;
        bool any_hit = false;
        for (int64_t m_base = 0; m_base < M; m_base += 256) {
            const int chunk = int((M - m_base) < 256 ? (M - m_base) : 256);
            if (threadIdx.x < chunk) {
                s_idx[threadIdx.x] = bounded_index(int64_t(vp[m_base + threadIdx.x]), N, 0, fault);
            }
            __syncthreads();
            for (int k = 0; k < chunk; ++k) {
                if (s_idx[k] == n) {
                    any_hit = true;
                    if (in_col) {
                        acc += scatter_to_float(dp[(m_base + k) * D + col]);
                    }
                }
            }
            __syncthreads();
        }
        if (any_hit && in_col) {
            op[n * D + col] = scatter_from_float<T>(acc);
        }
    }
}
#endif

template<class Index, class T, class IdxT>
static bool try_fast_row_scatter_add(const Var* out, const Var* data, const VarSlices& vs,
                                     T* op, const T* dp, const IdxT* vp, IndexFault* fault) {
    if (!out || !data || vs.n < 1 || !vs.slices[0].is_var()) return false;
    const Var* idx_var = vs.slices[0].var;
    if (!idx_var) return false;
    const int out_rank = out->shape.size();
    const int idx_rank = idx_var->shape.size();
    const int data_rank = data->shape.size();
    if (out_rank < 2 || idx_rank < 1 || vs.n > out_rank || data_rank != idx_rank + out_rank - 1)
        return false;
    if (!out->is_contiguous() || !data->is_contiguous() || !idx_var->is_contiguous())
        return false;
    for (int axis = 1; axis < vs.n; ++axis) {
        const auto& item = vs.slices[axis];
        if (!item.is_slice()) return false;
        if (item.slice.mask != 7) {
            if (item.slice.step != 1 || item.slice.start != 0 || item.slice.stop != out->shape[axis])
                return false;
        }
    }
    const int64_t N = out->shape[0];
    const int64_t M = idx_var->num;
    if (M <= 0 || N <= 0 || out->num <= 0 || data->num <= 0) return false;
    for (int i = 0; i < idx_rank; ++i)
        if (data->shape[i] != idx_var->shape[i]) return false;
    for (int k = 1; k < out_rank; ++k)
        if (data->shape[idx_rank + k - 1] != out->shape[k]) return false;
    const int64_t D = out->num / N;
    if (D <= 0 || data->num / D != M) return false;

    const auto dst_addr = reinterpret_cast<uintptr_t>(op);
    const auto src_addr = reinterpret_cast<uintptr_t>(dp);
    const auto idx_addr = reinterpret_cast<uintptr_t>(vp);
    const size_t out_bytes = size_t(out->num) * sizeof(T);
    const size_t data_bytes = size_t(data->num) * sizeof(T);
    const size_t idx_bytes = size_t(M) * sizeof(IdxT);
    if (dst_addr < src_addr + data_bytes && src_addr < dst_addr + out_bytes)
        return false;
    if (dst_addr < idx_addr + idx_bytes && idx_addr < dst_addr + out_bytes)
        return false;

    if constexpr (std::is_same<T, float>::value) {
        if (D <= 4) {
            constexpr int threads = 256;
            const int64_t total_blocks = (M - 1) / threads + 1;
            if (total_blocks > 0 && total_blocks <= 0x7fffffffll) {
                const unsigned blocks = unsigned(total_blocks);
                if (D == 1) {
                    fast_row_scatter_add_f32_k<1, false, IdxT><<<blocks, threads>>>(op, dp, vp, M, N, fault);
                    return true;
                }
                if (D == 2) {
                    if ((src_addr & 7) == 0)
                        fast_row_scatter_add_f32_k<2, true, IdxT><<<blocks, threads>>>(op, dp, vp, M, N, fault);
                    else
                        fast_row_scatter_add_f32_k<2, false, IdxT><<<blocks, threads>>>(op, dp, vp, M, N, fault);
                    return true;
                }
                if (D == 3) {
                    fast_row_scatter_add_f32_k<3, false, IdxT><<<blocks, threads>>>(op, dp, vp, M, N, fault);
                    return true;
                }
                if (D == 4) {
                    if ((src_addr & 15) == 0)
                        fast_row_scatter_add_f32_k<4, true, IdxT><<<blocks, threads>>>(op, dp, vp, M, N, fault);
                    else
                        fast_row_scatter_add_f32_k<4, false, IdxT><<<blocks, threads>>>(op, dp, vp, M, N, fault);
                    return true;
                }
            }
        }
        // float32 D > 4 already has fast native L2 FP32 atomics in the generic
        // SetitemOp kernel; do not replace it.
        return false;
    }

#if !defined(IS_ROCM)
    if constexpr (std::is_same<T, __nv_bfloat16>::value || std::is_same<T, __half>::value) {
        const bool high_collision = (N <= 32 && M >= N * 16 && D >= 64);
        using PairT = typename std::conditional<
            std::is_same<T, __nv_bfloat16>::value, __nv_bfloat162, __half2>::type;
        if ((D & 1) == 0 && (dst_addr & 3) == 0 && (src_addr & 3) == 0) {
            const int64_t D2 = D >> 1;
            PairT* op2 = reinterpret_cast<PairT*>(op);
            const PairT* dp2 = reinterpret_cast<const PairT*>(dp);
            if (high_collision) {
                const unsigned gx = unsigned(std::min<int64_t>((D2 - 1) / 256 + 1, 65535));
                dim3 grid(gx, unsigned(N));
                fast_high_coll_row_scatter_add_pair_k<PairT, IdxT><<<grid, 256>>>(
                    op2, dp2, vp, M, N, D2, fault);
                return true;
            }
            if (M < 512 && D2 >= 256) {
                const unsigned blocks = unsigned(std::min<int64_t>((M - 1) / 2 + 1, 65535));
                fast_wide_row_scatter_add_pair_k<4, PairT, IdxT><<<blocks, 256>>>(
                    op2, dp2, vp, M, N, D2, fault);
            } else {
                const unsigned blocks = unsigned(std::min<int64_t>((M - 1) / 8 + 1, 65535));
                fast_wide_row_scatter_add_pair_k<1, PairT, IdxT><<<blocks, 256>>>(
                    op2, dp2, vp, M, N, D2, fault);
            }
            return true;
        }
        if (high_collision) {
            const unsigned gx = unsigned(std::min<int64_t>((D - 1) / 256 + 1, 65535));
            dim3 grid(gx, unsigned(N));
            fast_high_coll_row_scatter_add_scalar_k<T, IdxT><<<grid, 256>>>(
                op, dp, vp, M, N, D, fault);
            return true;
        }
        // Odd/unaligned non-high-collision half/bf16 cannot use packed 32-bit
        // pair atomics; leave it on the generic SetitemOp kernel.
        return false;
    }
#endif
    return false;
}

} // namespace jittor
