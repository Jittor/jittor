#pragma once
#include "core/var.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <climits>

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
} // namespace
} // namespace jittor
