// Bit-preserving dense-to-strided copies on the compute stream.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include "core/common.h"
#include "helper_cuda.h"

namespace jittor {
namespace {
constexpr int kMaxRank = 32;
struct Layout {
    int64 shape[kMaxRank];
    int64 stride[kMaxRank];
    int64 count;
    int rank;
};

__device__ int64 storage_offset(int64 index, const Layout& layout) {
    int64 offset = 0;
    for (int d = layout.rank - 1; d >= 0; --d) {
        offset += (index % layout.shape[d]) * layout.stride[d];
        index /= layout.shape[d];
    }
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
    for (int64 i = int64(blockIdx.x) * blockDim.x + threadIdx.x;
            i < layout.count * item_size; i += int64(blockDim.x) * gridDim.x) {
        int64 offset = storage_offset(i / item_size, layout) * item_size + i % item_size;
        dst[offset] = src[i];
    }
}
} // namespace

bool cuda_copy_strided_from_dense(void* dst, const void* src,
                                  const int64* shape, const int64* stride,
                                  int rank, size_t item_size, cudaStream_t stream) {
    if (rank < 0 || rank > kMaxRank || !item_size || item_size > 16
            || (item_size & (item_size - 1))) return false;
    Layout layout{};
    layout.count = 1;
    for (int d = 0; d < rank; ++d) {
        layout.count *= shape[d];
        if (shape[d] == 1) continue;
        int n = layout.rank;
        if (n && layout.stride[n - 1] == shape[d] * stride[d]) {
            layout.shape[n - 1] *= shape[d];
            layout.stride[n - 1] = stride[d];
        } else {
            layout.shape[n] = shape[d];
            layout.stride[n] = stride[d];
            layout.rank++;
        }
    }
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
} // namespace jittor
