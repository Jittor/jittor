// Bit-preserving strided copies and precompiled indexed storage writes on the compute stream.
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include "core/common.h"
#include "helper_cuda.h"
#include "ops/composite/indexed_storage_write_cuda.h"

namespace jittor {
namespace {
constexpr int kMaxRank = 32;
struct Layout {
    int64 shape[kMaxRank];
    int64 stride[kMaxRank];
    int64 count;
    int rank;
};

struct FastLayout {
    int64 shape[kMaxRank];
    int64 stride[kMaxRank];
    uint32_t reciprocal[kMaxRank];
    int64 count;
    int rank;
};

__device__ __forceinline__ int64 storage_offset(int64 index, const Layout& layout) {
    int64 offset = 0;
    for (int d = layout.rank - 1; d >= 0; --d) {
        offset += (index % layout.shape[d]) * layout.stride[d];
        index /= layout.shape[d];
    }
    return offset;
}

template<bool UseU32Div>
__device__ __forceinline__ int64 storage_offset_fast(int64 index, const FastLayout& layout) {
    int64 offset = 0;
    for (int d = layout.rank - 1; d > 0; --d) {
        const int64 extent = layout.shape[d];
        int64 quotient;
        if constexpr (UseU32Div) {
            const uint32_t num = static_cast<uint32_t>(index);
            // For num, extent <= INT32_MAX, rounding up the reciprocal
            // overshoots by at most one and est * extent fits in uint32.
            const uint32_t est = __umulhi(num, layout.reciprocal[d]);
            const uint32_t q = est - (est * static_cast<uint32_t>(extent) > num);
            quotient = static_cast<int64>(q);
        } else {
            quotient = index / extent;
        }
        offset += (index - quotient * extent) * layout.stride[d];
        index = quotient;
    }
    if (layout.rank > 0)
        offset += index * layout.stride[0];
    return offset;
}

template<int Bytes> struct alignas(Bytes) Word { unsigned char data[Bytes]; };

template<int Bytes>
__global__ void copy_words(Word<Bytes>* dst, const Word<Bytes>* src, Layout layout) {
    for (int64 i = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            i < layout.count; i += int64(blockDim.x) * gridDim.x)
        dst[storage_offset(i, layout)] = src[i];
}

constexpr int kTile = 32;
constexpr int kBlockRows = 8;

template<class T>
__global__ void copy_transpose(T* dst, const T* src, int64 rows, int64 cols,
                               int64 pitch, int64 batches, int64 batch_stride) {
    // One bank per lane for sub-word elements too. Padding separates the
    // banks when reading down a column. All conversions are unsigned.
    using Cell = typename std::conditional<(sizeof(T) < 4), uint32_t, T>::type;
    __shared__ Cell tile[kTile][kTile + 1];
    const int x = threadIdx.x, y = threadIdx.y;
    const int64 row = int64(blockIdx.y) * kTile;
    const int64 col = int64(blockIdx.x) * kTile;
    for (int64 b = blockIdx.z; b < batches; b += gridDim.z) {
        // Do not overwrite a tile still being read by another warp.
        if (b != blockIdx.z) __syncthreads();
        #pragma unroll
        for (int j = 0; j < kTile; j += kBlockRows) {
            if (col + x < cols && row + y + j < rows)
                tile[y + j][x] = src[(b * rows + row + y + j) * cols + col + x];
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < kTile; j += kBlockRows) {
            if (row + x < rows && col + y + j < cols)
                dst[b * batch_stride + (col + y + j) * pitch + row + x] = tile[x][y + j];
        }
    }
}

bool try_copy_transpose(void* dst, const void* src, const Layout& layout,
                        size_t item_size, cudaStream_t stream) {
    if ((layout.rank != 2 && layout.rank != 3) || item_size > 8) return false;
    const int d = layout.rank - 2;
    const int64 rows = layout.shape[d], cols = layout.shape[d + 1];
    const int64 pitch = layout.stride[d + 1];
    const int64 batches = d ? layout.shape[0] : 1;
    const int64 batch_stride = d ? layout.stride[0] : 0;
    // The caller already validated the destination span and non-overlap.
    // Leave narrow or tiny copies on the linear kernel.
    if (layout.stride[d] != 1 || pitch < rows || (d && batch_stride <= 0)
            || rows < kBlockRows || cols < kBlockRows || layout.count < 512)
        return false;
    const int64 nx = (cols - 1) / kTile + 1, ny = (rows - 1) / kTile + 1;
    if (nx > INT32_MAX || ny > 65535) return false;
    const dim3 grid(nx, ny, std::min<int64>(batches, 65535));
    const dim3 block(kTile, kBlockRows);
#define TRANSPOSE(T) case sizeof(T): copy_transpose<T><<<grid, block, 0, stream>>>( \
        static_cast<T*>(dst), static_cast<const T*>(src), rows, cols, pitch, batches, batch_stride); break
    switch (item_size) {
        TRANSPOSE(uint8_t);
        TRANSPOSE(uint16_t);
        TRANSPOSE(uint32_t);
        TRANSPOSE(uint64_t);
    }
#undef TRANSPOSE
    return true;
}

// External storage need not have the alignment of its reported element type.
__global__ void copy_bytes(unsigned char* dst, const unsigned char* src,
                           Layout layout, size_t item_size) {
    const int64 step = int64(blockDim.x) * gridDim.x;
    const int64 total = layout.count * int64(item_size);
    const int64 isz = int64(item_size);
    for (int64 i = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            i < total; i += step) {
        int64 offset = storage_offset(i / isz, layout) * isz + (i % isz);
        dst[offset] = src[i];
    }
}

// ---- Precompiled strided-to-dense (ContiguousOp) kernels ----

inline FastLayout build_fast_layout(const Layout& layout, bool& use_u32) {
    FastLayout fl{};
    fl.count = layout.count;
    fl.rank = layout.rank;
    use_u32 = (layout.count <= INT32_MAX);
    for (int d = 0; d < layout.rank; ++d) {
        fl.shape[d] = layout.shape[d];
        fl.stride[d] = layout.stride[d];
        if (use_u32 && d > 0 && layout.shape[d] > 1) {
            const uint64_t ext = static_cast<uint64_t>(layout.shape[d]);
            fl.reciprocal[d] = static_cast<uint32_t>(((uint64_t(1) << 32) + ext - 1) / ext);
        }
    }
    return fl;
}

template<int Bytes>
__global__ void broadcast_scalar_words(Word<Bytes>* __restrict__ dst,
                                       const Word<Bytes>* __restrict__ src,
                                       int64 count) {
    const Word<Bytes> val = src[0];
    const int64 step = int64(blockDim.x) * gridDim.x;
    for (int64 i = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            i < count; i += step)
        dst[i] = val;
}

template<class VecT>
__global__ void copy_repeat_3d_vec(VecT* __restrict__ dst,
                                   const VecT* __restrict__ src,
                                   int64 rep, int64 inner_v,
                                   int64 outer_stride_v) {
    const int64 o = static_cast<int64>(blockIdx.y);
    const int64 r = static_cast<int64>(blockIdx.z);
    const VecT* __restrict__ s = src + o * outer_stride_v;
    VecT* __restrict__ d = dst + (o * rep + r) * inner_v;
    const int64 step = int64(gridDim.x) * blockDim.x;
    for (int64 i = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            i < inner_v; i += step)
        d[i] = s[i];
}

template<class VecT>
__global__ void copy_swap_middle_vec(VecT* __restrict__ dst,
                                     const VecT* __restrict__ src,
                                     int64 middle, int64 inner, int64 columns) {
    const int64 row = int64(blockIdx.x) * blockDim.y + threadIdx.y;
    const int64 col = threadIdx.x;
    if (row >= inner || col >= columns) return;
    const int64 batch = static_cast<int64>(blockIdx.z);
    const int64 group = static_cast<int64>(blockIdx.y);
    const int64 src_row = (batch * inner + row) * middle + group;
    const int64 dst_row = (batch * middle + group) * inner + row;
    dst[dst_row * columns + col] = src[src_row * columns + col];
}

template<int Bytes, bool UseU32Div>
__global__ void copy_words_from_strided(Word<Bytes>* __restrict__ dst,
                                        const Word<Bytes>* __restrict__ src,
                                        FastLayout layout) {
    const int64 step = int64(blockDim.x) * gridDim.x;
    for (int64 i = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            i < layout.count; i += step)
        dst[i] = src[storage_offset_fast<UseU32Div>(i, layout)];
}

__global__ void copy_bytes_from_strided(unsigned char* __restrict__ dst,
                                        const unsigned char* __restrict__ src,
                                        Layout layout, int64 item_size) {
    const int64 total = layout.count * item_size;
    const int64 step = int64(blockDim.x) * gridDim.x;
    for (int64 i = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            i < total; i += step) {
        const int64 offset = storage_offset(i / item_size, layout) * item_size + (i % item_size);
        dst[i] = src[offset];
    }
}

struct StridedTransposeCopy {
    int64 rows, columns;
    int64 input_row_stride, output_column_stride;
    int64 column_tiles, matrix_tiles, tiles;
    int batch_dims;
    int64 batch_shape[kMaxRank];
    int64 input_batch_stride[kMaxRank];
    int64 output_batch_stride[kMaxRank];
};

template<class T>
__global__ void tiled_dense_from_strided(T* __restrict__ output,
                                         const T* __restrict__ input,
                                         StridedTransposeCopy copy) {
    using Cell = typename std::conditional<(sizeof(T) < 4), uint32_t, T>::type;
    __shared__ Cell tile[kTile][kTile + 1];
    const int64 step = gridDim.x;
    for (int64 block = blockIdx.x; block < copy.tiles; block += step) {
        if (block != blockIdx.x) __syncthreads();
        const int64 matrix_tile = block % copy.matrix_tiles;
        const int64 row = (matrix_tile / copy.column_tiles) * kTile;
        const int64 column = (matrix_tile % copy.column_tiles) * kTile;
        int64 batch = block / copy.matrix_tiles;
        int64 input_base = 0, output_base = 0;
        for (int axis = 0; axis < copy.batch_dims; ++axis) {
            int64 coord = batch;
            if (axis + 1 < copy.batch_dims) {
                coord %= copy.batch_shape[axis];
                batch /= copy.batch_shape[axis];
            }
            input_base += coord * copy.input_batch_stride[axis];
            output_base += coord * copy.output_batch_stride[axis];
        }
        #pragma unroll
        for (int j = threadIdx.y; j < kTile; j += kBlockRows) {
            const int64 r = row + j, c = column + threadIdx.x;
            if (r < copy.rows && c < copy.columns)
                tile[j][threadIdx.x] = input[input_base + r * copy.input_row_stride + c];
        }
        __syncthreads();
        #pragma unroll
        for (int j = threadIdx.y; j < kTile; j += kBlockRows) {
            const int64 r = row + threadIdx.x, c = column + j;
            if (r < copy.rows && c < copy.columns)
                output[output_base + c * copy.output_column_stride + r] =
                    static_cast<T>(tile[threadIdx.x][j]);
        }
    }
}

bool try_copy_dense_from_strided_packed(void* dst, const void* src,
                                        const Layout& layout,
                                        size_t item_size, cudaStream_t stream) {
    if (layout.rank < 2 || layout.stride[layout.rank - 1] != 1) return false;
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    const int64 isz = static_cast<int64>(item_size);
    const int64 inner_bytes = layout.shape[layout.rank - 1] * isz;
    int vec_bytes = 0;
    for (int cand : {16, 8, 4}) {
        if (cand < isz) break;
        if (ptr_bits & static_cast<uintptr_t>(cand - 1)) continue;
        if ((inner_bytes % cand) != 0) continue;
        bool ok = true;
        for (int d = 0; d < layout.rank - 1; ++d) {
            if (((layout.stride[d] * isz) % cand) != 0) {
                ok = false;
                break;
            }
        }
        if (ok) {
            vec_bytes = cand;
            break;
        }
    }
    if (!vec_bytes) return false;

    Layout vlayout{};
    vlayout.rank = layout.rank;
    for (int d = 0; d < layout.rank - 1; ++d) {
        vlayout.shape[d] = layout.shape[d];
        vlayout.stride[d] = (layout.stride[d] * isz) / vec_bytes;
    }
    vlayout.shape[layout.rank - 1] = inner_bytes / vec_bytes;
    vlayout.stride[layout.rank - 1] = 1;
    vlayout.count = (layout.count / layout.shape[layout.rank - 1]) * vlayout.shape[layout.rank - 1];

    // Fast path A: 2D/3D zero-stride repeat/broadcast (e.g. GQA repeat_kv / expand).
    if ((vlayout.rank == 2 && vlayout.stride[0] == 0)
            || (vlayout.rank == 3 && vlayout.stride[1] == 0)) {
        const int64 outer = vlayout.rank == 3 ? vlayout.shape[0] : 1;
        const int64 rep = vlayout.rank == 3 ? vlayout.shape[1] : vlayout.shape[0];
        const int64 inner_v = vlayout.shape[vlayout.rank - 1];
        const int64 outer_stride_v = vlayout.rank == 3 ? vlayout.stride[0] : 0;
        if (outer <= 65535 && rep <= 65535 && inner_v >= 32) {
            const int bx = int(std::min<int64>((inner_v + 255) / 256, 4096));
            const dim3 grid(bx, static_cast<unsigned>(outer), static_cast<unsigned>(rep));
            switch (vec_bytes) {
                case 16:
                    copy_repeat_3d_vec<uint4><<<grid, 256, 0, stream>>>(
                        static_cast<uint4*>(dst), static_cast<const uint4*>(src),
                        rep, inner_v, outer_stride_v);
                    return true;
                case 8:
                    copy_repeat_3d_vec<uint2><<<grid, 256, 0, stream>>>(
                        static_cast<uint2*>(dst), static_cast<const uint2*>(src),
                        rep, inner_v, outer_stride_v);
                    return true;
                case 4:
                    copy_repeat_3d_vec<uint32_t><<<grid, 256, 0, stream>>>(
                        static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src),
                        rep, inner_v, outer_stride_v);
                    return true;
            }
        }
    }

    // Fast path B: 4D middle-axis swap (e.g. [B, H, S, D] <-> [B, S, H, D]).
    if (vlayout.rank == 4) {
        const int64 batches = vlayout.shape[0];
        const int64 middle = vlayout.shape[1];
        const int64 inner = vlayout.shape[2];
        const int64 columns = vlayout.shape[3];
        if (columns >= 4 && columns <= 32 && !(columns & (columns - 1))
                && inner * columns > 32
                && batches <= 65535 && middle <= 65535
                && vlayout.stride[1] == columns
                && vlayout.stride[2] == middle * columns
                && (batches == 1 || vlayout.stride[0] == inner * vlayout.stride[2])) {
            const int row_threads = 256 / static_cast<int>(columns);
            const int64 gx = (inner - 1) / row_threads + 1;
            if (gx <= INT32_MAX) {
                const dim3 block(static_cast<unsigned>(columns), static_cast<unsigned>(row_threads));
                const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(middle),
                                static_cast<unsigned>(batches));
                switch (vec_bytes) {
                    case 16:
                        copy_swap_middle_vec<uint4><<<grid, block, 0, stream>>>(
                            static_cast<uint4*>(dst), static_cast<const uint4*>(src),
                            middle, inner, columns);
                        return true;
                    case 8:
                        copy_swap_middle_vec<uint2><<<grid, block, 0, stream>>>(
                            static_cast<uint2*>(dst), static_cast<const uint2*>(src),
                            middle, inner, columns);
                        return true;
                    case 4:
                        copy_swap_middle_vec<uint32_t><<<grid, block, 0, stream>>>(
                            static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src),
                            middle, inner, columns);
                        return true;
                }
            }
        }
    }

    // Packing a whole row into one word introduces a singleton. Remove
    // it before computing ceil(2^32 / extent), which must fit in uint32.
    if (vlayout.shape[vlayout.rank - 1] == 1) --vlayout.rank;

    // Fast path C: General packed vectorized strided-to-dense.
    bool use_u32 = false;
    FastLayout fl = build_fast_layout(vlayout, use_u32);
    const int blocks = int(std::min<int64>((fl.count + 255) / 256, 4096));
#define LAUNCH_PACKED(B) case B: \
        if (use_u32) copy_words_from_strided<B, true><<<blocks, 256, 0, stream>>>( \
            static_cast<Word<B>*>(dst), static_cast<const Word<B>*>(src), fl); \
        else copy_words_from_strided<B, false><<<blocks, 256, 0, stream>>>( \
            static_cast<Word<B>*>(dst), static_cast<const Word<B>*>(src), fl); \
        return true
    switch (vec_bytes) {
        LAUNCH_PACKED(16);
        LAUNCH_PACKED(8);
        LAUNCH_PACKED(4);
    }
#undef LAUNCH_PACKED
    return false;
}

bool try_copy_dense_from_strided_transpose(void* dst, const void* src,
                                           const Layout& layout,
                                           size_t item_size, cudaStream_t stream) {
    if (layout.rank < 2 || item_size > 8 || layout.count < 512) return false;
    const int last = layout.rank - 1;
    if (layout.stride[last] <= 1) return false;
    int unit_axis = -1;
    for (int axis = last - 1; axis >= 0; --axis) {
        if (layout.stride[axis] <= 0) return false;
        if (layout.stride[axis] == 1 && unit_axis < 0)
            unit_axis = axis;
    }
    if (unit_axis < 0) return false;
    const int64 columns = layout.shape[unit_axis];
    const int64 rows = layout.shape[last];
    const int64 row_stride = layout.stride[last];
    if (layout.count >= (1 << 15) && row_stride == columns
            && ((columns < 16 && layout.count >= (1 << 18))
                || (columns <= 32 && rows <= 4)))
        return false;

    StridedTransposeCopy copy{};
    copy.columns = columns;
    copy.rows = rows;
    copy.input_row_stride = row_stride;
    int64 output_stride = 1;
    for (int axis = last; axis >= 0; --axis) {
        const int64 size = layout.shape[axis];
        if (axis == unit_axis) copy.output_column_stride = output_stride;
        if (axis != unit_axis && axis != last && size > 1) {
            const int b = copy.batch_dims++;
            copy.batch_shape[b] = size;
            copy.input_batch_stride[b] = layout.stride[axis];
            copy.output_batch_stride[b] = output_stride;
        }
        output_stride *= size;
    }
    copy.column_tiles = (copy.columns - 1) / kTile + 1;
    const int64 row_tiles = (copy.rows - 1) / kTile + 1;
    copy.matrix_tiles = row_tiles * copy.column_tiles;
    copy.tiles = copy.matrix_tiles * (layout.count / copy.rows / copy.columns);
    if (copy.tiles <= 0) return false;
    const int blocks = int(std::min<int64>(copy.tiles, 65535));
    const dim3 threads(kTile, kBlockRows);
#define TILED_FROM(T) case sizeof(T): tiled_dense_from_strided<T><<<blocks, threads, 0, stream>>>( \
        static_cast<T*>(dst), static_cast<const T*>(src), copy); return true
    switch (item_size) {
        TILED_FROM(uint8_t);
        TILED_FROM(uint16_t);
        TILED_FROM(uint32_t);
        TILED_FROM(uint64_t);
    }
#undef TILED_FROM
    return false;
}

// ---- Precompiled IndexedStorageWriteOp kernels ----

__device__ __forceinline__ int64 indexed_bounded_index(
        int64 v, int64 size, int dim, IndexFault* fault, bool strict_bounds) {
    const int64 w = !strict_bounds && v < 0 ? v + size : v;
    if (w < 0 || w >= size) {
        if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
            fault->index = v;
            fault->size = size;
            __threadfence_system();
            fault->dim = dim;
            __threadfence_system();
        } else {
            printf("[jittor] index %lld is out of bounds for dimension %d "
                   "with size %lld\n", (long long)v, dim, (long long)size);
        }
        __trap();
        return 0;
    }
    return w;
}

// DLPack permits byte-aligned external buffers, including the indices.
// Use a byte copy for those indices without penalizing aligned vector kernels.
template<class I>
__device__ __forceinline__ int64 read_index_bytes(const void* data, int64 row) {
    I value;
    memcpy(&value, static_cast<const unsigned char*>(data) + row * sizeof(I), sizeof(I));
    return static_cast<int64>(value);
}

template<class T>
__global__ void indexed_write_single_row(
        T* __restrict__ dst, const T* __restrict__ src,
        const void* __restrict__ idx_ptr, int is64,
        int64 dst_axis_len, int axis,
        int64 outer, int64 inner, uint32_t inner_recip,
        IndexFault* fault, bool strict_bounds) {
    const int64 idx = is64 ? *static_cast<const int64*>(idx_ptr)
                           : static_cast<int64>(*static_cast<const int32*>(idx_ptr));
    const int64 b = indexed_bounded_index(idx, dst_axis_len, axis, fault, strict_bounds);
    const int64 total = outer * inner;
    const bool is_pow2 = (inner & (inner - 1)) == 0;
    const int64 mask = inner - 1;
    const int shift = is_pow2 ? (__ffsll(inner) - 1) : 0;
    const int64 step = int64(blockDim.x) * gridDim.x;
    for (int64 linear = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            linear < total; linear += step) {
        int64 o, i;
        if (is_pow2) {
            i = linear & mask;
            o = linear >> shift;
        } else if (total <= INT32_MAX && inner > 1) {
            const uint32_t num = static_cast<uint32_t>(linear);
            const uint32_t est = __umulhi(num, inner_recip);
            const uint32_t q = est - (est * static_cast<uint32_t>(inner) > num);
            o = static_cast<int64>(q);
            i = static_cast<int64>(num - q * static_cast<uint32_t>(inner));
        } else {
            i = linear % inner;
            o = linear / inner;
        }
        dst[(o * dst_axis_len + b) * inner + i] = src[linear];
    }
}

__global__ void indexed_write_multi_row_vec16(
        uint4* __restrict__ dst_v, const uint4* __restrict__ src_v,
        const void* __restrict__ idx_ptr, int is64,
        int64 dst_axis_len, int axis,
        int64 outer, int64 rows, int64 inner_v,
        IndexFault* fault, bool strict_bounds) {
    const int64 total_v = outer * rows * inner_v;
    const int64 step = int64(blockDim.x) * gridDim.x;
    for (int64 linear = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            linear < total_v; linear += step) {
        const int64 iv = linear % inner_v;
        const int64 tmp = linear / inner_v;
        const int64 r = tmp % rows;
        const int64 o = tmp / rows;
        const int64 idx = is64 ? static_cast<const int64*>(idx_ptr)[r]
                               : static_cast<int64>(static_cast<const int32*>(idx_ptr)[r]);
        const int64 b = indexed_bounded_index(idx, dst_axis_len, axis, fault, strict_bounds);
        dst_v[(o * dst_axis_len + b) * inner_v + iv] = src_v[linear];
    }
}

template<int Bytes>
__global__ void indexed_write_general_words(
        Word<Bytes>* __restrict__ dst, const Word<Bytes>* __restrict__ src,
        IndexedStorageLayout layout, IndexFault* fault) {
    const int64 step = int64(blockDim.x) * gridDim.x;
    if (layout.src_axis >= 0) {
        const int axis = layout.src_axis;
        const int64 dst_axis_len = layout.shape[axis];
        const int64 inner = layout.inner_size;
        const int64 rows = layout.index_rows;
        if (layout.dst_contig) {
            for (int64 linear = int64(blockIdx.x) * blockDim.x + threadIdx.x;
                    linear < layout.count; linear += step) {
                const int64 i = linear % inner;
                const int64 tmp = linear / inner;
                const int64 r = tmp % rows;
                const int64 o = tmp / rows;
                const int64 idx = layout.is64[0]
                    ? static_cast<const int64*>(layout.indices[0])[r]
                    : static_cast<int64>(static_cast<const int32*>(layout.indices[0])[r]);
                const int64 b = indexed_bounded_index(idx, dst_axis_len, axis, fault, layout.strict_bounds);
                dst[(o * dst_axis_len + b) * inner + i] = src[linear];
            }
            return;
        }
        for (int64 linear = int64(blockIdx.x) * blockDim.x + threadIdx.x;
                linear < layout.count; linear += step) {
            int64 i = linear % inner;
            const int64 tmp = linear / inner;
            const int64 r = tmp % rows;
            int64 o = tmp / rows;
            int64 offset = 0;
            for (int d = layout.rank - 1; d > axis; --d) {
                offset += (i % layout.shape[d]) * layout.stride[d];
                i /= layout.shape[d];
            }
            for (int d = axis - 1; d >= 0; --d) {
                offset += (o % layout.shape[d]) * layout.stride[d];
                o /= layout.shape[d];
            }
            const int64 idx = layout.is64[0]
                ? static_cast<const int64*>(layout.indices[0])[r]
                : static_cast<int64>(static_cast<const int32*>(layout.indices[0])[r]);
            offset += indexed_bounded_index(idx, dst_axis_len, axis, fault, layout.strict_bounds) * layout.stride[axis];
            dst[offset] = src[linear];
        }
        return;
    }
    for (int64 linear = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            linear < layout.count; linear += step) {
        int64 row = linear / layout.row_size, rest = linear % layout.row_size, offset = 0;
        for (int d = layout.nfree - 1; d >= 0; --d) {
            const int axis = layout.free_axes[d];
            offset += (rest % layout.shape[axis]) * layout.stride[axis];
            rest /= layout.shape[axis];
        }
        for (int k = 0; k < layout.nindex; ++k) {
            const int axis = layout.axes[k];
            const int64 index = layout.is64[k]
                ? static_cast<const int64*>(layout.indices[k])[row]
                : static_cast<int64>(static_cast<const int32*>(layout.indices[k])[row]);
            offset += indexed_bounded_index(index, layout.shape[axis], axis, fault, layout.strict_bounds) * layout.stride[axis];
        }
        dst[offset] = src[linear];
    }
}

__global__ void indexed_write_general_bytes(
        unsigned char* __restrict__ dst, const unsigned char* __restrict__ src,
        IndexedStorageLayout layout, int64 item_size, IndexFault* fault) {
    const int64 step = int64(blockDim.x) * gridDim.x;
    for (int64 linear = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            linear < layout.count; linear += step) {
        int64 offset = 0;
        if (layout.src_axis >= 0) {
            const int axis = layout.src_axis;
            const int64 inner = layout.inner_size;
            const int64 rows = layout.index_rows;
            int64 i = linear % inner;
            const int64 tmp = linear / inner;
            const int64 r = tmp % rows;
            int64 o = tmp / rows;
            for (int d = layout.rank - 1; d > axis; --d) {
                offset += (i % layout.shape[d]) * layout.stride[d];
                i /= layout.shape[d];
            }
            for (int d = axis - 1; d >= 0; --d) {
                offset += (o % layout.shape[d]) * layout.stride[d];
                o /= layout.shape[d];
            }
            const int64 idx = layout.is64[0]
                ? read_index_bytes<int64>(layout.indices[0], r)
                : read_index_bytes<int32>(layout.indices[0], r);
            offset += indexed_bounded_index(idx, layout.shape[axis], axis, fault, layout.strict_bounds) * layout.stride[axis];
        } else {
            int64 row = linear / layout.row_size, rest = linear % layout.row_size;
            for (int d = layout.nfree - 1; d >= 0; --d) {
                const int axis = layout.free_axes[d];
                offset += (rest % layout.shape[axis]) * layout.stride[axis];
                rest /= layout.shape[axis];
            }
            for (int k = 0; k < layout.nindex; ++k) {
                const int axis = layout.axes[k];
                const int64 index = layout.is64[k]
                    ? read_index_bytes<int64>(layout.indices[k], row)
                    : read_index_bytes<int32>(layout.indices[k], row);
                offset += indexed_bounded_index(index, layout.shape[axis], axis, fault, layout.strict_bounds) * layout.stride[axis];
            }
        }
        unsigned char* d = dst + offset * item_size;
        const unsigned char* s = src + linear * item_size;
        for (int64 b = 0; b < item_size; ++b) d[b] = s[b];
    }
}
bool make_copy_layout(Layout& layout, const int64* shape, const int64* stride,
                      int rank, size_t item_size) {
    if (rank < 0 || rank > kMaxRank || !item_size || item_size > 16
            || (item_size & (item_size - 1))) return false;
    for (int d = 0; d < rank; ++d) {
        if (shape[d] < 0 || stride[d] < 0) return false;
        if (shape[d] == 0) return true;
    }
    layout.count = 1;
    // Bound both the dense byte count and the furthest strided byte.
    // Reserve room for the final grid-stride increment as well.
    const int64 limit = (INT64_MAX - (4096 * 256)) / static_cast<int64>(item_size);
    int64 span = 1;
    for (int d = 0; d < rank; ++d) {
        const int64 s = shape[d];
        const int64 st = stride[d];
        if (s > limit / layout.count) return false;
        layout.count *= s;
        if (s == 1) continue;
        if (st > (limit - span) / (s - 1)) return false;
        span += st * (s - 1);
        const int n = layout.rank;
        const bool can_coalesce = n > 0 && (
            (st == 0 && layout.stride[n - 1] == 0)
            || (st > 0 && layout.stride[n - 1] > 0
                && (layout.stride[n - 1] % st) == 0
                && (layout.stride[n - 1] / st) == s));
        if (can_coalesce) {
            layout.shape[n - 1] *= s;
            layout.stride[n - 1] = st;
        } else {
            layout.shape[n] = s;
            layout.stride[n] = st;
            layout.rank++;
        }
    }
    return true;
}
} // namespace

bool cuda_copy_strided_from_dense(void* dst, const void* src,
                                  const int64* shape, const int64* stride,
                                  int rank, size_t item_size, cudaStream_t stream) {
    Layout layout{};
    if (!make_copy_layout(layout, shape, stride, rank, item_size)) return false;
    if (!layout.count) return true;
    int blocks = int(std::min<int64>((layout.count + 255) / 256, 4096));
    if ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & (item_size - 1)) {
        copy_bytes<<<blocks, 256, 0, stream>>>(
            static_cast<unsigned char*>(dst), static_cast<const unsigned char*>(src), layout, item_size);
    } else if (!try_copy_transpose(dst, src, layout, item_size, stream)) {
#define COPY_WORDS(N) case N: copy_words<N><<<blocks, 256, 0, stream>>>( \
        static_cast<Word<N>*>(dst), static_cast<const Word<N>*>(src), layout); break
        switch (item_size) {
            COPY_WORDS(1);
            COPY_WORDS(2);
            COPY_WORDS(4);
            COPY_WORDS(8);
            COPY_WORDS(16);
        }
#undef COPY_WORDS
    }
    checkCudaErrors(cudaGetLastError());
    return true;
}

bool cuda_copy_dense_from_strided(void* dst, const void* src,
                                  const int64* shape, const int64* stride,
                                  int rank, size_t item_size, cudaStream_t stream) {
    Layout layout{};
    if (!make_copy_layout(layout, shape, stride, rank, item_size)) return false;
    if (!layout.count) return true;
    if (layout.rank == 0 || (layout.rank == 1 && layout.stride[0] == 1)) {
        checkCudaErrors(cudaMemcpyAsync(
            dst, src, static_cast<size_t>(layout.count) * item_size,
            cudaMemcpyDeviceToDevice, stream));
        return true;
    }
    const bool ptr_aligned =
        ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & (item_size - 1)) == 0;
    if (!ptr_aligned) {
        const int64 total_bytes = layout.count * static_cast<int64>(item_size);
        const int blocks = int(std::min<int64>((total_bytes + 255) / 256, 4096));
        copy_bytes_from_strided<<<blocks, 256, 0, stream>>>(
            static_cast<unsigned char*>(dst), static_cast<const unsigned char*>(src),
            layout, static_cast<int64>(item_size));
        checkCudaErrors(cudaGetLastError());
        return true;
    }
    if (layout.rank == 1 && layout.stride[0] == 0) {
        const int blocks = int(std::min<int64>((layout.count + 255) / 256, 4096));
#define BCAST_WORD(N) case N: broadcast_scalar_words<N><<<blocks, 256, 0, stream>>>( \
        static_cast<Word<N>*>(dst), static_cast<const Word<N>*>(src), layout.count); break
        switch (item_size) {
            BCAST_WORD(1);
            BCAST_WORD(2);
            BCAST_WORD(4);
            BCAST_WORD(8);
            BCAST_WORD(16);
        }
#undef BCAST_WORD
        checkCudaErrors(cudaGetLastError());
        return true;
    }
    if (try_copy_dense_from_strided_packed(dst, src, layout, item_size, stream)) {
        checkCudaErrors(cudaGetLastError());
        return true;
    }
    if (try_copy_dense_from_strided_transpose(dst, src, layout, item_size, stream)) {
        checkCudaErrors(cudaGetLastError());
        return true;
    }
    bool use_u32 = false;
    FastLayout fl = build_fast_layout(layout, use_u32);
    const int blocks = int(std::min<int64>((fl.count + 255) / 256, 4096));
#define COPY_WORDS_FROM(N) case N: \
        if (use_u32) copy_words_from_strided<N, true><<<blocks, 256, 0, stream>>>( \
            static_cast<Word<N>*>(dst), static_cast<const Word<N>*>(src), fl); \
        else copy_words_from_strided<N, false><<<blocks, 256, 0, stream>>>( \
            static_cast<Word<N>*>(dst), static_cast<const Word<N>*>(src), fl); \
        break
    switch (item_size) {
        COPY_WORDS_FROM(1);
        COPY_WORDS_FROM(2);
        COPY_WORDS_FROM(4);
        COPY_WORDS_FROM(8);
        COPY_WORDS_FROM(16);
    }
#undef COPY_WORDS_FROM
    checkCudaErrors(cudaGetLastError());
    return true;
}

bool cuda_indexed_storage_write(void* dst, const void* src, size_t item_size,
                                const IndexedStorageLayout& layout,
                                IndexFault* fault, cudaStream_t stream) {
    if (!item_size || item_size > 16 || (item_size & (item_size - 1))) return false;
    if (layout.count == 0) return true;
    if (layout.count < 0 || layout.count > (INT64_MAX - 4096 * 256) / int64(item_size))
        return false;
    if (layout.src_axis >= 0 && (layout.index_rows <= 0 || layout.inner_size <= 0
            || layout.outer_size <= 0 || layout.count % layout.index_rows
            || layout.count / layout.index_rows % layout.inner_size
            || layout.count / layout.index_rows / layout.inner_size != layout.outer_size))
        return false;
    bool aligned_indices = true;
    for (int k = 0; k < layout.nindex; ++k)
        aligned_indices &= !(reinterpret_cast<uintptr_t>(layout.indices[k]) & (layout.is64[k] ? 7u : 3u));
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if (!aligned_indices || (ptr_bits & (item_size - 1))) {
        const int blocks = int(std::min<int64>((layout.count + 255) / 256, 4096));
        indexed_write_general_bytes<<<blocks, 256, 0, stream>>>(
            static_cast<unsigned char*>(dst), static_cast<const unsigned char*>(src),
            layout, static_cast<int64>(item_size), fault);
        checkCudaErrors(cudaGetLastError());
        return true;
    }
    if (layout.src_axis >= 0 && layout.dst_contig) {
        const int axis = layout.src_axis;
        const int64 dst_axis_len = layout.shape[axis];
        const int64 inner_bytes = layout.inner_size * static_cast<int64>(item_size);
        const bool vec16_ok = (inner_bytes % 16) == 0 && (ptr_bits & 15u) == 0;
        if (layout.index_rows == 1) {
            if (vec16_ok) {
                const int64 inner_v = inner_bytes / 16;
                const int64 total_v = layout.outer_size * inner_v;
                const uint32_t recip = (total_v <= INT32_MAX && inner_v > 1)
                    ? static_cast<uint32_t>(((uint64_t(1) << 32) + uint64_t(inner_v) - 1) / uint64_t(inner_v))
                    : 0u;
                const int threads = total_v < 256 ? int(((total_v + 31) / 32) * 32) : 256;
                const int blocks = int(std::min<int64>((total_v + threads - 1) / threads, 4096));
                indexed_write_single_row<uint4><<<blocks, threads, 0, stream>>>(
                    static_cast<uint4*>(dst), static_cast<const uint4*>(src),
                    layout.indices[0], layout.is64[0],
                    dst_axis_len, axis, layout.outer_size, inner_v, recip, fault, layout.strict_bounds);
                checkCudaErrors(cudaGetLastError());
                return true;
            }
            const int64 inner = layout.inner_size;
            const int64 total = layout.outer_size * inner;
            const uint32_t recip = (total <= INT32_MAX && inner > 1)
                ? static_cast<uint32_t>(((uint64_t(1) << 32) + uint64_t(inner) - 1) / uint64_t(inner))
                : 0u;
            const int threads = total < 256 ? int(((total + 31) / 32) * 32) : 256;
            const int blocks = int(std::min<int64>((total + threads - 1) / threads, 4096));
#define INDEXED_SINGLE(N) case N: indexed_write_single_row<Word<N>><<<blocks, threads, 0, stream>>>( \
        static_cast<Word<N>*>(dst), static_cast<const Word<N>*>(src), \
        layout.indices[0], layout.is64[0], dst_axis_len, axis, layout.outer_size, inner, recip, fault, layout.strict_bounds); break
            switch (item_size) {
                INDEXED_SINGLE(1);
                INDEXED_SINGLE(2);
                INDEXED_SINGLE(4);
                INDEXED_SINGLE(8);
                INDEXED_SINGLE(16);
            }
#undef INDEXED_SINGLE
            checkCudaErrors(cudaGetLastError());
            return true;
        }
        if (vec16_ok) {
            const int64 inner_v = inner_bytes / 16;
            const int64 total_v = layout.outer_size * layout.index_rows * inner_v;
            const int blocks = int(std::min<int64>((total_v + 255) / 256, 4096));
            indexed_write_multi_row_vec16<<<blocks, 256, 0, stream>>>(
                static_cast<uint4*>(dst), static_cast<const uint4*>(src),
                layout.indices[0], layout.is64[0],
                dst_axis_len, axis, layout.outer_size, layout.index_rows, inner_v, fault, layout.strict_bounds);
            checkCudaErrors(cudaGetLastError());
            return true;
        }
    }
    const int blocks = int(std::min<int64>((layout.count + 255) / 256, 4096));
#define INDEXED_GENERAL(N) case N: indexed_write_general_words<N><<<blocks, 256, 0, stream>>>( \
        static_cast<Word<N>*>(dst), static_cast<const Word<N>*>(src), layout, fault); break
    switch (item_size) {
        INDEXED_GENERAL(1);
        INDEXED_GENERAL(2);
        INDEXED_GENERAL(4);
        INDEXED_GENERAL(8);
        INDEXED_GENERAL(16);
    }
#undef INDEXED_GENERAL
    checkCudaErrors(cudaGetLastError());
    return true;
}
} // namespace jittor
