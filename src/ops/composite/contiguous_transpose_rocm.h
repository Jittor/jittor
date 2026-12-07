#pragma once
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

static bool dense_transpose_geometry(const Var* x, DenseTransposeGeometry& g) {
    const int rank = x->shape.size();
    if (rank < 2 || x->num < (1 << 17) || x->num > INT_MAX ||
            x->storage_stride(rank-1) <= 1) return false;
    for (int d = 0; d < rank; ++d) if (x->shape[d] <= 0) return false;
    // The logical suffix is a physical row group, and a preceding group is
    // the dense column dimension. All remaining leading axes share the same
    // physical and logical order. Singleton strides need not be canonical.
    for (int split = 1; split < rank; ++split) {
        int64 rows = 1;
        for (int d = split; d < rank; ++d) rows *= x->shape[d];
        if (rows < 32) continue;
        for (int start = split - 1; start >= 0; --start) {
            int64 stride = 1;
            auto check_group = [&](int first, int last) {
                for (int d = last; d >= first; --d) {
                    if (x->shape[d] > 1 && x->storage_stride(d) != stride) return false;
                    stride *= x->shape[d];
                }
                return true;
            };
            if (!check_group(start, split-1) || stride < 32) continue;
            const int64 columns = stride;
            if (!check_group(split, rank-1) || !check_group(0, start-1) || stride != x->num)
                continue;
            g = {unsigned(x->num / rows / columns), unsigned(rows), unsigned(columns)};
            return true;
        }
    }
    return false;
}

// Subword elements use a full LDS bank word, with a padded tile stride so the
// transposed direction avoids aliasing all its accesses onto one bank.
template<typename Raw, int T, int V>
__global__ static void rocm_dense_transpose_copy(const Raw* __restrict__ input,
        Raw* __restrict__ output, DenseTransposeGeometry g,
        unsigned column_tiles, unsigned matrix_tiles, unsigned total_tiles) {
    __shared__ uint32_t tile[T][T+1];
    constexpr int vectors = T / V;
    for (unsigned block = blockIdx.x; block < total_tiles; block += gridDim.x) {
        const unsigned batch = block / matrix_tiles;
        const unsigned pos = block % matrix_tiles;
        const unsigned row = (pos / column_tiles) * T;
        const unsigned col = (pos % column_tiles) * T;
        const unsigned base = batch * g.rows * g.columns;
        for (unsigned i = threadIdx.x; i < T * vectors; i += blockDim.x) {
            const unsigned r = i / vectors, c = (i % vectors) * V;
            if (row + r < g.rows) {
                #pragma unroll
                for (unsigned k = 0; k < V; ++k)
                    if (col + c + k < g.columns)
                        tile[r][c+k] = input[base + (row+r) * g.columns + col+c+k];
            }
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < T * vectors; i += blockDim.x) {
            const unsigned c = i / vectors, r = (i % vectors) * V;
            if (col + c < g.columns) {
                #pragma unroll
                for (unsigned k = 0; k < V; ++k)
                    if (row + r + k < g.rows)
                        output[base + (col+c) * g.rows + row+r+k] = Raw(tile[r+k][c]);
            }
        }
        if (total_tiles - block <= gridDim.x) break;
        __syncthreads();
    }
}

static bool try_rocm_dense_transpose(Var* x, Var* y) {
    // This function is only emitted for a single materializing ContiguousOp.
    // Pointer offsets already include the view's starting storage position.
    DenseTransposeGeometry g;
    if ((x->dsize() != 2 && x->dsize() != 4) || !dense_transpose_geometry(x,g)) return false;
    constexpr int tile = 32, vectors = 1;
    const unsigned c = (g.columns + tile-1) / tile;
    const unsigned matrix = c * ((g.rows + tile-1) / tile);
    const unsigned total = matrix * g.batches;
    const unsigned grid = total < 65535u ? total : 65535u;
    if (x->dsize() == 2)
        rocm_dense_transpose_copy<uint16_t,tile,vectors><<<grid,256>>>(
            x->ptr<uint16_t>(), y->ptr<uint16_t>(), g, c, matrix, total);
    else
        rocm_dense_transpose_copy<uint32_t,tile,vectors><<<grid,256>>>(
            x->ptr<uint32_t>(), y->ptr<uint32_t>(), g, c, matrix, total);
    return true;
}
// Copy complete aligned suffix vectors rather than decoding the same outer
// coordinates for every scalar lane. Strides are proved on the live view.
template<int Rank>
struct PackedCopyGeometry {
    unsigned extent[Rank], stride[Rank], reciprocal[Rank];
    unsigned count;
};

template<int Rank>
__global__ __launch_bounds__(256) static void rocm_packed_suffix_copy(
        const uint4* __restrict__ input, uint4* __restrict__ output,
        PackedCopyGeometry<Rank> g) {
    const unsigned step = gridDim.x * blockDim.x;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < g.count; i += step) {
        unsigned index = i, offset = 0;
        #pragma unroll
        for (int d = Rank-1; d > 0; --d) {
            if (g.extent[d] == 1) continue;
            // The floor reciprocal underestimates the quotient by at most one.
            unsigned quotient = __umulhi(index, g.reciprocal[d]);
            unsigned remainder = index - quotient * g.extent[d];
            if (remainder >= g.extent[d]) {
                ++quotient;
                remainder -= g.extent[d];
            }
            offset += remainder * g.stride[d];
            index = quotient;
        }
        offset += index * g.stride[0];
        output[i] = input[offset];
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
    if (first == Rank || suffix % width) return false;
    PackedCopyGeometry<Rank> g{};
    int64 span = suffix;
    // Bound the physical span as well as the logical count. Zero-stride
    // broadcasts are safe provided the suffix itself is genuinely dense.
    for (int d = 0; d < first; ++d) {
        const int64 size = x->shape[d], stride = x->storage_stride(d);
        if (size <= 0 || stride < 0 || stride > INT_MAX ||
                (size > 1 && stride % width)) return false;
        span += (size-1) * stride;
        if (span > INT_MAX) return false;
        g.extent[d] = unsigned(size);
        g.stride[d] = size == 1 ? 0 : unsigned(stride / width);
    }
    for (int d = first; d < Rank; ++d) g.extent[d] = 1;
    g.extent[Rank-1] = unsigned(suffix / width);
    g.stride[Rank-1] = 1;
    for (int d = 1; d < Rank; ++d) {
        if (g.extent[d] > 1)
            g.reciprocal[d] = unsigned((uint64_t(1) << 32) / g.extent[d]);
    }
    auto* input = x->ptr<uint4>();
    auto* output = y->ptr<uint4>();
    // Var::ptr includes storage offsets, including imported allocations.
    if ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 15)
        return false;
    g.count = unsigned(x->num / width);
    const unsigned blocks = std::min((g.count+255)/256, 65535u);
    rocm_packed_suffix_copy<Rank><<<blocks,256>>>(input, output, g);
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
