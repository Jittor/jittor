#pragma once
#ifdef IS_ROCM
#include "core/var.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <climits>
#include <algorithm>

namespace jittor {
namespace {
// A dense view whose two adjacent groups of axes have exchanged their physical
// order: logical [batch, columns..., rows...], physical [batch, rows..., columns...].
// Unlike a shape specialisation this proof is made on the actual runtime strides.
struct DenseTransposeGeometry {
    unsigned batches, rows, columns;
};

static bool dense_transpose_geometry(const Var* x, DenseTransposeGeometry& g,
        int end, int64 suffix, int min_extent) {
    // Logical [batch, columns, rows, suffix], physical [batch, rows, columns, suffix].
    // Each group may span several axes; singleton strides need not be canonical.
    for (int split = 1; split < end; ++split) {
        int64 rows = 1;
        for (int d = split; d < end; ++d) rows *= x->shape[d];
        if (rows < min_extent) continue;
        for (int start = split - 1; start >= 0; --start) {
            int64 stride = suffix;
            auto check_group = [&](int first, int last) {
                for (int d = last; d >= first; --d) {
                    if (x->shape[d] > 1 && x->storage_stride(d) != stride) return false;
                    stride *= x->shape[d];
                }
                return true;
            };
            if (!check_group(start, split-1) || stride / suffix < min_extent) continue;
            const int64 columns = stride / suffix;
            if (!check_group(split, end-1) || !check_group(0, start-1) || stride != x->num)
                continue;
            g = {unsigned(x->num / suffix / rows / columns), unsigned(rows), unsigned(columns)};
            return true;
        }
    }
    return false;
}

// Subword elements use a full LDS bank word, with a padded tile stride so the
// transposed direction avoids aliasing all its accesses onto one bank.
template<typename Raw, int T>
__global__ __launch_bounds__(256) static void rocm_dense_transpose_copy(const Raw* __restrict__ input,
        Raw* __restrict__ output, DenseTransposeGeometry g,
        unsigned column_tiles, unsigned matrix_tiles, unsigned total_tiles) {
    __shared__ uint32_t tile[T][T+1];
    for (unsigned block = blockIdx.x; block < total_tiles; block += gridDim.x) {
        const unsigned batch = block / matrix_tiles;
        const unsigned pos = block % matrix_tiles;
        const unsigned row = (pos / column_tiles) * T;
        const unsigned col = (pos % column_tiles) * T;
        const unsigned base = batch * g.rows * g.columns;
        for (unsigned i = threadIdx.x; i < T * T; i += blockDim.x) {
            const unsigned r = i / T, c = i % T;
            if (row + r < g.rows && col + c < g.columns)
                tile[r][c] = input[base + (row+r) * g.columns + col+c];
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < T * T; i += blockDim.x) {
            const unsigned c = i / T, r = i % T;
            if (row + r < g.rows && col + c < g.columns)
                output[base + (col+c) * g.rows + row+r] = Raw(tile[r][c]);
        }
        if (total_tiles - block <= gridDim.x) break;
        __syncthreads();
    }
    return;
}

// Aligned matrices can load and store 16 bytes at a time. The XOR layout
// spreads column reads over the LDS banks without padding each scalar row.
template<typename Raw, int T>
__global__ __launch_bounds__(256) static void rocm_dense_transpose_vec(
        const uint4* __restrict__ input, uint4* __restrict__ output, DenseTransposeGeometry g) {
    __shared__ uint32_t tile[T][T];
    constexpr unsigned width = 16 / sizeof(Raw);
    const unsigned base = blockIdx.z * g.rows * g.columns;
    const unsigned row = blockIdx.y * T, column = blockIdx.x * T;
    for (unsigned i = threadIdx.x; i < T * T / width; i += 256) {
        const unsigned r = i / (T / width), c = i % (T / width) * width;
        if (row + r < g.rows && column + c < g.columns) {
            const uint4 value = input[(base + (row+r) * g.columns + column+c) / width];
            Raw lanes[width];
            __builtin_memcpy(lanes, &value, sizeof(lanes));
            #pragma unroll
            for (unsigned k = 0; k < width; ++k) tile[r][(c+k)^r] = lanes[k];
        }
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < T * T / width; i += 256) {
        const unsigned c = i / (T / width), r = i % (T / width) * width;
        if (row + r < g.rows && column + c < g.columns) {
            Raw lanes[width];
            #pragma unroll
            for (unsigned k = 0; k < width; ++k) lanes[k] = Raw(tile[r+k][c^(r+k)]);
            uint4 value;
            __builtin_memcpy(&value, lanes, sizeof(lanes));
            output[(base + (column+c) * g.rows + row+r) / width] = value;
        }
    }
    return;
}

static bool try_rocm_dense_transpose(Var* x, Var* y) {
    // This function is only emitted for a single materializing ContiguousOp.
    // Pointer offsets already include the view's starting storage position.
    DenseTransposeGeometry g;
    const int rank = x->shape.size();
    if (rank < 2 || x->num < (1 << 17) || x->num > INT_MAX ||
            (x->dsize() != 2 && x->dsize() != 4) || x->storage_stride(rank-1) <= 1)
        return false;
    for (int d = 0; d < rank; ++d) if (x->shape[d] <= 0) return false;
    if (!dense_transpose_geometry(x, g, rank, 1, 32)) return false;
    constexpr unsigned wide_tile = 64;
    const auto addresses = reinterpret_cast<uintptr_t>(x->ptr<char>()) |
                           reinterpret_cast<uintptr_t>(y->ptr<char>());
    const unsigned width = 16 / x->dsize();
    if (!(addresses & 15) && !(g.rows % width) && !(g.columns % width) &&
            g.rows >= wide_tile && g.columns >= wide_tile) {
        const dim3 tiles((g.columns + wide_tile-1) / wide_tile,
                         (g.rows + wide_tile-1) / wide_tile, g.batches);
        // The wider tile trades workgroups for more bytes per workgroup.
        // Keep the scalar tile when this would leave too little parallelism.
        if (tiles.y <= 65535 && tiles.z <= 65535 && tiles.x * tiles.y * tiles.z >= 240) {
            if (x->dsize() == 2)
                rocm_dense_transpose_vec<uint16_t, wide_tile><<<tiles, 256>>>(
                    x->ptr<uint4>(), y->ptr<uint4>(), g);
            else
                rocm_dense_transpose_vec<uint32_t, wide_tile><<<tiles, 256>>>(
                    x->ptr<uint4>(), y->ptr<uint4>(), g);
            return true;
        }
    }
    constexpr unsigned tile = 32;
    const unsigned c = (g.columns + tile-1) / tile;
    const unsigned matrix = c * ((g.rows + tile-1) / tile);
    const unsigned total = matrix * g.batches;
    const unsigned grid = total < 65535u ? total : 65535u;
    if (x->dsize() == 2)
        rocm_dense_transpose_copy<uint16_t,tile><<<grid,256>>>(
            x->ptr<uint16_t>(), y->ptr<uint16_t>(), g, c, matrix, total);
    else
        rocm_dense_transpose_copy<uint32_t,tile><<<grid,256>>>(
            x->ptr<uint32_t>(), y->ptr<uint32_t>(), g, c, matrix, total);
    return true;
}
// Transpose groups of complete suffix vectors. A wave reads adjacent vectors
// along columns and writes adjacent vectors along rows. XOR the cell's
// column with its row so both directions spread across the LDS banks.
struct PackedTransposeGeometry {
    unsigned rows, columns, packs;
};

template<typename Pack, int Slots, int Tile>
__global__ __launch_bounds__(256) static void rocm_packed_suffix_transpose(
        const Pack* __restrict__ input, Pack* __restrict__ output,
        PackedTransposeGeometry g) {
    __shared__ Pack tile[Tile][Tile][Slots];
    const unsigned row = blockIdx.y * Tile, column = blockIdx.x * Tile;
    const unsigned base = blockIdx.z * g.rows * g.columns;
    for (unsigned i = threadIdx.x; i < Tile * Tile * Slots; i += 256) {
        const unsigned r = i / (Tile * Slots), c = i / Slots % Tile, p = i % Slots;
        if (p < g.packs && row + r < g.rows && column + c < g.columns)
            tile[r][c ^ r][p] = input[(base + (row+r) * g.columns + column+c) * g.packs + p];
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < Tile * Tile * Slots; i += 256) {
        const unsigned c = i / (Tile * Slots), r = i / Slots % Tile, p = i % Slots;
        if (p < g.packs && row + r < g.rows && column + c < g.columns)
            output[(base + (column+c) * g.rows + row+r) * g.packs + p] = tile[r][c ^ r][p];
    }
    return;
}

template<typename Pack, int Slots>
static bool launch_rocm_packed_suffix_transpose(Var* x, Var* y,
        DenseTransposeGeometry g, unsigned packs) {
    // Keep the LDS footprint at or below 16 KiB. Rounding the slot count up
    // to a power of two makes tile indexing shifts and masks.
    constexpr unsigned tile = Slots * sizeof(Pack) <= 16 ? 32 : 16;
    const dim3 grid((g.columns + tile - 1) / tile, (g.rows + tile - 1) / tile, g.batches);
    if (grid.y > 65535 || grid.z > 65535) return false;
    rocm_packed_suffix_transpose<Pack, Slots, tile><<<grid, 256>>>(
        x->ptr<Pack>(), y->ptr<Pack>(), {g.rows, g.columns, packs});
    return true;
}

template<typename Pack>
static bool launch_rocm_packed_suffix_transpose(Var* x, Var* y,
        DenseTransposeGeometry g, unsigned packs) {
    if (packs <= 1) return launch_rocm_packed_suffix_transpose<Pack, 1>(x, y, g, packs);
    if (packs <= 2) return launch_rocm_packed_suffix_transpose<Pack, 2>(x, y, g, packs);
    if (packs <= 4) return launch_rocm_packed_suffix_transpose<Pack, 4>(x, y, g, packs);
    if (packs <= 8) return launch_rocm_packed_suffix_transpose<Pack, 8>(x, y, g, packs);
    if (packs <= 16) return launch_rocm_packed_suffix_transpose<Pack, 16>(x, y, g, packs);
    return false;
}

static bool try_rocm_packed_suffix_transpose(Var* x, Var* y, int end, int64 suffix) {
    const int64 bytes = suffix * x->dsize();
    // Wider suffixes already give the streaming copy long bursts; avoid
    // the extra LDS traffic for them.
    if (bytes < 4 || bytes > 64) return false;
    const auto addresses = reinterpret_cast<uintptr_t>(x->ptr<char>()) |
                           reinterpret_cast<uintptr_t>(y->ptr<char>());
    const auto alignment = uintptr_t(bytes) | addresses;
    // Fall back to the existing copy for unsupported layouts (including zero
    // strides), offsets, and suffixes that cannot use at least a dword pack.
    if (alignment & 3) return false;
    const bool vectorized = !(alignment & 15);
    // For irregular vector counts the linear 16-byte copy also avoids idle
    // lanes that the tiled path would spend on padding each suffix.
    if (vectorized && (bytes & (bytes - 1))) return false;
    DenseTransposeGeometry g;
    if (!dense_transpose_geometry(x, g, end, suffix, 8)) return false;
    if (vectorized) {
        if (bytes == 16) return launch_rocm_packed_suffix_transpose<uint4, 1>(x, y, g, 1);
        if (bytes == 32) return launch_rocm_packed_suffix_transpose<uint4, 2>(x, y, g, 2);
        return launch_rocm_packed_suffix_transpose<uint4, 4>(x, y, g, 4);
    }
    return launch_rocm_packed_suffix_transpose<uint32_t>(x, y, g, unsigned(bytes / 4));
}

// Wide suffixes already contain complete cache-line transactions. Assign
// one lane per vector and tile the two exchanged axes without an LDS round
// trip. The 2D grid improves locality in both matrices and eliminates the
// general coordinate decoder.
template<int Packs, int Rows, int Columns>
__global__ __launch_bounds__(Packs * Rows * Columns) static void rocm_wide_suffix_transpose(
        const uint4* __restrict__ input, uint4* __restrict__ output,
        DenseTransposeGeometry g) {
    const unsigned r = blockIdx.y * Rows + threadIdx.x / Packs % Rows;
    const unsigned c = blockIdx.x * Columns + threadIdx.x / (Rows * Packs);
    const unsigned p = threadIdx.x % Packs;
    if (r < g.rows && c < g.columns) {
        const unsigned base = blockIdx.z * g.rows * g.columns;
        output[(base + c * g.rows + r) * Packs + p] =
            input[(base + r * g.columns + c) * Packs + p];
    }
    return;
}

template<int Packs, int Rows, int Columns>
static bool launch_rocm_wide_suffix_transpose(Var* x, Var* y, DenseTransposeGeometry g) {
    const dim3 grid((g.columns + Columns - 1) / Columns,
                    (g.rows + Rows - 1) / Rows, g.batches);
    if (grid.y > 65535 || grid.z > 65535) return false;
    rocm_wide_suffix_transpose<Packs, Rows, Columns><<<grid, Packs * Rows * Columns>>>(
        x->ptr<uint4>(), y->ptr<uint4>(), g);
    return true;
}

// The tile coordinates describe cells, not individual packs. Assign a
// power-of-two subgroup to each cell and stream the remaining packs in
// that cell with constant increments. This also covers non-power-of-two
// suffixes without runtime division, padding in memory, or LDS traffic.
template<typename Pack, int Lanes, int Rows, int Columns>
__global__ __launch_bounds__(Lanes * Rows * Columns) static void rocm_stream_suffix_transpose(
        const Pack* __restrict__ input, Pack* __restrict__ output,
        DenseTransposeGeometry g, unsigned packs) {
    const unsigned r = blockIdx.y * Rows + threadIdx.x / Lanes % Rows;
    const unsigned c = blockIdx.x * Columns + threadIdx.x / (Rows * Lanes);
    if (r < g.rows && c < g.columns) {
        const unsigned base = blockIdx.z * g.rows * g.columns;
        const unsigned src = (base + r * g.columns + c) * packs;
        const unsigned dst = (base + c * g.rows + r) * packs;
        for (unsigned p = threadIdx.x % Lanes; p < packs; p += Lanes)
            output[dst + p] = input[src + p];
    }
    return;
}

template<typename Pack, int Lanes, int Rows, int Columns>
static bool launch_rocm_stream_suffix_transpose(Var* x, Var* y,
        DenseTransposeGeometry g, unsigned packs) {
    const dim3 grid((g.columns + Columns - 1) / Columns,
                    (g.rows + Rows - 1) / Rows, g.batches);
    if (grid.y > 65535 || grid.z > 65535) return false;
    rocm_stream_suffix_transpose<Pack, Lanes, Rows, Columns>
        <<<grid, Lanes * Rows * Columns>>>(x->ptr<Pack>(), y->ptr<Pack>(), g, packs);
    return true;
}

// For very long suffixes, split a cell into independently scheduled blocks.
// Round the number of chunks up to a power of two so decoding the column
// and chunk uses just a shift and mask. The unused chunks perform no IO.
template<typename Pack>
__global__ __launch_bounds__(256) static void rocm_chunked_suffix_transpose(
        const Pack* __restrict__ input, Pack* __restrict__ output,
        DenseTransposeGeometry g, unsigned packs, unsigned shift) {
    const unsigned c = blockIdx.x >> shift;
    const unsigned p = ((blockIdx.x & ((1u << shift) - 1)) << 8) + threadIdx.x;
    const unsigned r = blockIdx.y;
    if (p < packs) {
        const unsigned base = blockIdx.z * g.rows * g.columns;
        output[(base + c * g.rows + r) * packs + p] =
            input[(base + r * g.columns + c) * packs + p];
    }
    return;
}

template<typename Pack>
static bool launch_rocm_chunked_suffix_transpose(Var* x, Var* y,
        DenseTransposeGeometry g, unsigned packs) {
    const unsigned chunks = (packs + 255) / 256;
    const unsigned shift = chunks <= 1 ? 0 : 32 - __builtin_clz(chunks - 1);
    const uint64_t grid_x = uint64_t(g.columns) << shift;
    if (grid_x > INT_MAX || g.rows > 65535 || g.batches > 65535) return false;
    rocm_chunked_suffix_transpose<Pack><<<dim3(unsigned(grid_x), g.rows, g.batches), 256>>>(
        x->ptr<Pack>(), y->ptr<Pack>(), g, packs, shift);
    return true;
}

template<typename Pack>
static bool launch_rocm_stream_suffix_transpose(Var* x, Var* y,
        DenseTransposeGeometry g, unsigned packs) {
    // Increase the subgroup width with the suffix, keeping nearby cells
    // together. At very large suffixes the linear vector decoder already
    // streams long transactions efficiently; retain it for large grids.
    const unsigned cells = g.batches * g.rows * g.columns;
    if (packs <= 4)
        return launch_rocm_stream_suffix_transpose<Pack, 4, 8, 8>(x, y, g, packs);
    if (packs <= 8)
        return launch_rocm_stream_suffix_transpose<Pack, 8, 8, 4>(x, y, g, packs);
    if (packs <= 10 || packs == 16)
        return launch_rocm_stream_suffix_transpose<Pack, 16, 4, 4>(x, y, g, packs);
    if (packs < 16)
        return launch_rocm_stream_suffix_transpose<Pack, 8, 4, 4>(x, y, g, packs);
    if (packs <= 24)
        return launch_rocm_stream_suffix_transpose<Pack, 32, 4, 2>(x, y, g, packs);
    if (packs <= 48)
        return launch_rocm_stream_suffix_transpose<Pack, 64, 2, 2>(x, y, g, packs);
    if (packs <= 128) {
        if (sizeof(Pack) == 16 && cells > 16384 && !(packs & (packs - 1))) return false;
        return launch_rocm_stream_suffix_transpose<Pack, 128, 2, 1>(x, y, g, packs);
    }
    if (packs > 256 && cells < 2048)
        return launch_rocm_chunked_suffix_transpose<Pack>(x, y, g, packs);
    if (sizeof(Pack) == 16 && cells > 4096) return false;
    return launch_rocm_stream_suffix_transpose<Pack, 256, 1, 1>(x, y, g, packs);
}

static bool try_rocm_stream_suffix_transpose(Var* x, Var* y, int end, int64 suffix) {
    const int64 bytes = suffix * x->dsize();
    if (bytes < 48) return false;
    const auto alignment = uintptr_t(bytes) | reinterpret_cast<uintptr_t>(x->ptr<char>()) |
                           reinterpret_cast<uintptr_t>(y->ptr<char>());
    if (alignment & 3) return false;
    DenseTransposeGeometry g;
    // No minimum tile size is needed: even a short exchanged axis has
    // independent, coalesced suffix transactions. The proof rejects
    // broadcasts, non-dense slices and unrelated axis permutations.
    if (!dense_transpose_geometry(x, g, end, suffix, 2)) return false;
    if (!(alignment & 15)) {
        const unsigned packs = unsigned(bytes / 16);
        // Preserve the existing tuned fixed-width paths.
        if (g.rows >= 8 && g.columns >= 8) {
            if (packs == 8 && launch_rocm_wide_suffix_transpose<8, 4, 4>(x, y, g))
                return true;
            if (packs == 16) {
                if (!(g.columns & (g.columns - 1))) {
                    if (g.rows >= 4 * uint64_t(g.columns) &&
                            launch_rocm_wide_suffix_transpose<16, 8, 2>(x, y, g))
                        return true;
                } else if (launch_rocm_wide_suffix_transpose<16, 4, 4>(x, y, g))
                    return true;
            }
        }
        return launch_rocm_stream_suffix_transpose<uint4>(x, y, g, packs);
    }
    if (!(alignment & 7))
        return launch_rocm_stream_suffix_transpose<uint2>(x, y, g, unsigned(bytes / 8));
    return launch_rocm_stream_suffix_transpose<uint32_t>(x, y, g, unsigned(bytes / 4));
}

// Copy complete aligned suffix vectors rather than decoding the same outer
// coordinates for every scalar lane. Strides are proved on the live view.
template<int Rank>
struct PackedCopyGeometry {
    unsigned extent[Rank], stride[Rank], multiplier[Rank], shift[Rank];
    unsigned count;
};

template<int Rank>
__global__ __launch_bounds__(256) static void rocm_packed_suffix_copy(
        const uint4* __restrict__ input, uint4* __restrict__ output,
        PackedCopyGeometry<Rank> g) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.count) return;
    unsigned index = i, offset = 0;
    #pragma unroll
    for (int d = Rank-1; d > 0; --d) {
        // The packed logical index is at most INT_MAX/4. The rounded-up
        // reciprocal with a floor(log2(divisor)) shift is exact on this
        // range, even for divisors that need a correction at full uint32:
        // the rounding error is < index / 2^(32 + shift) < 1 / extent.
        const unsigned quotient = g.multiplier[d] ?
            (__umulhi(index, g.multiplier[d]) >> g.shift[d]) : index >> g.shift[d];
        offset += (index - quotient * g.extent[d]) * g.stride[d];
        index = quotient;
    }
    offset += index * g.stride[0];
    output[i] = input[offset];
    return;
}

template<int Rank>
static void launch_packed_copy_rank(const uint4* input, uint4* output,
        const unsigned* extent, const unsigned* stride, unsigned count) {
    PackedCopyGeometry<Rank> g{};
    g.count = count;
    for (int d = 0; d < Rank; ++d) {
        const unsigned size = extent[d];
        g.extent[d] = size;
        g.stride[d] = stride[d];
        if (d) {
            g.shift[d] = 31 - __builtin_clz(size);
            if (size & (size - 1)) {
                const uint64_t numerator = uint64_t(1) << (32 + g.shift[d]);
                g.multiplier[d] = unsigned((numerator + size - 1) / size);
            }
        }
    }
    rocm_packed_suffix_copy<Rank><<<(count+255)/256,256>>>(input, output, g);
    return;
}

static void launch_packed_copy(const uint4* input, uint4* output,
        const unsigned* extent, const unsigned* stride, int rank, unsigned count) {
    // Merge adjacent logical axes only if their actual strides permit a
    // single affine coordinate. This also collapses adjacent broadcasts.
    unsigned sizes[6], strides[6];
    int dims = 0;
    for (int d = 0; d < rank; ++d) {
        if (extent[d] == 1) continue;
        if (dims && uint64_t(stride[d]) * extent[d] == strides[dims-1]) {
            sizes[dims-1] *= extent[d];
            strides[dims-1] = stride[d];
        } else {
            sizes[dims] = extent[d];
            strides[dims++] = stride[d];
        }
    }
    switch (dims) {
        case 1: launch_packed_copy_rank<1>(input, output, sizes, strides, count); break;
        case 2: launch_packed_copy_rank<2>(input, output, sizes, strides, count); break;
        case 3: launch_packed_copy_rank<3>(input, output, sizes, strides, count); break;
        case 4: launch_packed_copy_rank<4>(input, output, sizes, strides, count); break;
        case 5: launch_packed_copy_rank<5>(input, output, sizes, strides, count); break;
        case 6: launch_packed_copy_rank<6>(input, output, sizes, strides, count); break;
    }
    return;
}

template<int Rank>
static bool try_rocm_packed_suffix(Var* x, Var* y) {
    if (x->num < (1 << 17) || x->num > INT_MAX ||
            (x->dsize() != 2 && x->dsize() != 4)) return false;
    const unsigned width = 16 / x->dsize();
    int64 suffix = 1;
    int first = Rank;
    for (int d = Rank-1; d >= 0; --d) {
        if (x->shape[d] <= 0) return false;
        if (x->shape[d] != 1 && x->storage_stride(d) != suffix) break;
        suffix *= x->shape[d];
        first = d;
    }
    if (first == Rank) return false;
    // The geometry proof multiplies the outer dimensions, so check for
    // empty/unknown shapes even if the dense suffix search stopped early.
    for (int d = 0; d < first; ++d) if (x->shape[d] <= 0) return false;
    if (try_rocm_packed_suffix_transpose(x, y, first, suffix)) return true;
    if (try_rocm_stream_suffix_transpose(x, y, first, suffix)) return true;
    if (suffix % width) return false;
    unsigned extent[Rank], strides[Rank];
    int64 span = suffix;
    // Bound the physical span as well as the logical count. Zero-stride
    // broadcasts are safe provided the suffix itself is genuinely dense.
    for (int d = 0; d < first; ++d) {
        const int64 size = x->shape[d], stride = x->storage_stride(d);
        if (size <= 0 || stride < 0 || stride > INT_MAX ||
                (size > 1 && stride % width)) return false;
        span += (size-1) * stride;
        if (span > INT_MAX) return false;
        extent[d] = unsigned(size);
        strides[d] = size == 1 ? 0 : unsigned(stride / width);
    }
    for (int d = first; d < Rank; ++d) {
        extent[d] = 1;
        strides[d] = 0;
    }
    extent[Rank-1] = unsigned(suffix / width);
    strides[Rank-1] = 1;
    auto* input = x->ptr<uint4>();
    auto* output = y->ptr<uint4>();
    // Var::ptr includes storage offsets, including imported allocations.
    if ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 15)
        return false;
    launch_packed_copy(input, output, extent, strides, Rank, unsigned(x->num / width));
    return true;
}

template<int Rank>
static bool try_rocm_contiguous_copy(Var* x, Var* y) {
    // Limit the unrolled coordinate decoder's register footprint. Higher
    // ranks retain the previous tiled-transpose or generated fallback.
    if constexpr (Rank <= 6) {
        if (try_rocm_packed_suffix<Rank>(x, y)) return true;
    }
    return try_rocm_dense_transpose(x, y);
}
} // namespace
} // namespace jittor
#endif // IS_ROCM
