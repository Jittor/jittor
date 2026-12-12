#pragma once
#include "argsort.h"
#include <cstdint>
#include <rocprim/block/block_load.hpp>
#include <rocprim/block/block_radix_sort.hpp>
#include <rocprim/device/device_segmented_radix_sort.hpp>

namespace jittor {
namespace rocprim_sort_detail {

// Form an unsigned radix key with one group for signed zeros and one for
// all NaNs. Gather original payload bits after sorting the stable permutation.
template<class Key>
__device__ __forceinline__ Key sort_key(Key bits, Key infinity, bool descending) {
    constexpr Key sign = Key(1) << (8 * sizeof(Key) - 1);
    Key key;
    if (infinity != 0) {
        Key magnitude = bits & Key(~sign);
        if (magnitude == 0) bits = 0;
        key = magnitude > infinity ? Key(-1) :
            Key(bits ^ ((bits & sign) ? Key(-1) : sign));
    } else {
        key = bits ^ sign;
    }
    return descending ? Key(~key) : key;
}

template<class Key>
__global__ __launch_bounds__(256) void pack_sort_keys(const Key* input, Key* keys,
    int64_t count, Key infinity, bool descending) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x)
        keys[i] = sort_key(input[i], infinity, descending);
    return;
}

// The radix permutation only carries 32-bit column numbers. Neither the
// floating-point encoding nor the output index width needs a separate sort.
template<class Key, int Threads, int Items>
__global__ __launch_bounds__(Threads) void block_sort_rows(const Key* input, const void* input_indices,
    int width, Key* values, void* indices, Key infinity, bool index64, bool descending) {
    using Load = rocprim::block_load<Key, Threads, Items, rocprim::block_load_method::block_load_transpose>;
    using Sort = rocprim::block_radix_sort<Key, Threads, Items, unsigned int>;
    const int base = blockIdx.x * width;
    Key keys[Items];
    unsigned int columns[Items];
    Load().load(input + base, keys, width, Key(0));
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int column = threadIdx.x * Items + i;
        columns[i] = column;
        // Stable radix sort leaves padding after real keys even when they
        // share the maximum packed key (NaN, or an integer endpoint).
        keys[i] = column < width ? sort_key(keys[i], infinity, descending) : Key(-1);
    }
    Sort().sort_to_striped(keys, columns);
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int column = i * Threads + threadIdx.x;
        if (column < width) {
            const int64_t source_column = index64
                ? static_cast<const int64_t*>(input_indices)[base + columns[i]]
                : static_cast<const int32_t*>(input_indices)[base + columns[i]];
            if (index64) static_cast<int64_t*>(indices)[base + column] = source_column;
            else static_cast<int32_t*>(indices)[base + column] = source_column;
            values[base + column] = input[base + columns[i]];
        }
    }
    // DTK's device compiler diagnoses implicit returns in this void kernel.
    return;
}

// Very short rows can share a workgroup without LDS or radix passes. The
// original column is the secondary key, including for NaNs, signed zeros
// and the maximum-key padding, so this is a stable permutation.
template<class Key, int Width>
__global__ __launch_bounds__(256) void wave_sort_rows(const Key* input, const void* input_indices,
    int rows, int width, Key* values, void* indices, Key infinity, bool index64, bool descending) {
    const unsigned row = blockIdx.x * (256 / Width) + threadIdx.x / Width;
    const unsigned lane = threadIdx.x % Width;
    if (row < unsigned(rows)) {
        const unsigned base = row * width;
        Key key = lane < unsigned(width) ? sort_key(input[base + lane], infinity, descending) : Key(-1);
        unsigned column = lane;
        #pragma unroll
        for (int size = 2; size <= Width; size *= 2) {
            #pragma unroll
            for (int stride = size / 2; stride; stride /= 2) {
                const Key other_key = Key(__shfl_xor(unsigned(key), stride, Width));
                const unsigned other_column = __shfl_xor(column, stride, Width);
                const bool less = other_key < key || (other_key == key && other_column < column);
                if (less == (((lane & size) == 0) == ((lane & stride) == 0))) {
                    key = other_key;
                    column = other_column;
                }
            }
        }
        if (lane < unsigned(width)) {
            const int64_t source_column = index64
                ? static_cast<const int64_t*>(input_indices)[base + column]
                : static_cast<const int32_t*>(input_indices)[base + column];
            if (index64) static_cast<int64_t*>(indices)[base + lane] = source_column;
            else static_cast<int32_t*>(indices)[base + lane] = source_column;
            values[base + lane] = input[base + column];
        }
    }
    return;
}

template<class Key>
hipError_t launch_block_sort(const void* input, const void* input_indices, int rows,
    int width, void* values, void* indices, Key infinity, bool index64, bool descending, hipStream_t stream) {
    constexpr int threads = 256;
    static_assert(rocprim_block_sort_max_width == threads * 8);
#define JT_LAUNCH(Threads, Items) \
    block_sort_rows<Key, Threads, Items><<<rows, Threads, 0, stream>>>( \
        static_cast<const Key*>(input), input_indices, width, \
        static_cast<Key*>(values), indices, infinity, index64, descending)
    if constexpr (sizeof(Key) <= 4) {
        if (width <= 32 && rows >= 1024) {
#define JT_WAVE_SORT(Width) \
    wave_sort_rows<Key, Width><<<((int64_t(rows) + 256 / Width - 1) / (256 / Width)), 256, 0, stream>>>( \
        static_cast<const Key*>(input), input_indices, rows, width, \
        static_cast<Key*>(values), indices, infinity, index64, descending)
            if (width <= 8) { JT_WAVE_SORT(8); }
            else if (width <= 16) { JT_WAVE_SORT(16); }
            else { JT_WAVE_SORT(32); }
#undef JT_WAVE_SORT
            return hipGetLastError();
        }
    }
    if (width <= 64) { JT_LAUNCH(64, 1); }
    else if (width <= threads) { JT_LAUNCH(threads, 1); }
    else if (width <= threads * 2) { JT_LAUNCH(threads, 2); }
    else if (width <= threads * 4) { JT_LAUNCH(threads, 4); }
    else { JT_LAUNCH(threads, 8); }
#undef JT_LAUNCH
    return hipGetLastError();
}

template<class Key, class Index>
__global__ __launch_bounds__(256) void gather_sorted_values(const Key* input, const Index* indices,
                                     Key* values, unsigned int count, unsigned int width) {
    // The caller bounds count by INT_MAX. Unsigned 32-bit indexing can also
    // accommodate the final grid-stride increment without overflowing, and
    // avoids a 64-bit division per element on the wide-row gather path.
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const Index idx = indices[i];
        values[i] = (idx >= 0 && static_cast<uint64_t>(idx) < width)
            ? input[i / width * width + static_cast<unsigned int>(idx)]
            : Key(0);
    }
    return;
}

template<class Key, class Index>
hipError_t sort_rows(void* workspace, size_t& bytes, void* keys_in, void* keys_out,
    const void* input, const void* input_indices, const int* offsets, int rows,
    int width, void* values, void* indices, Key infinity, bool descending, hipStream_t stream) {
    auto* packed = static_cast<Key*>(keys_in);
    const auto* source = static_cast<const Key*>(input);
    const int count = rows * width;
    const int blocks = (int64_t(count) + 255) / 256;
    const int grid = blocks < 65535 ? blocks : 65535;
    if (workspace) {
        pack_sort_keys<Key><<<grid, 256, 0, stream>>>(source, packed, count, infinity, descending);
        auto status = hipGetLastError();
        if (status != hipSuccess) return status;
    }
    auto status = rocprim::segmented_radix_sort_pairs(workspace, bytes, packed,
        static_cast<Key*>(keys_out), static_cast<const Index*>(input_indices),
        static_cast<Index*>(indices), count, rows, offsets, offsets + 1,
        0, sizeof(Key) * 8, stream);
    if (!workspace || status != hipSuccess) return status;
    gather_sorted_values<<<grid, 256, 0, stream>>>(source, static_cast<const Index*>(indices),
        static_cast<Key*>(values), count, width);
    return hipGetLastError();
}

template<class Key>
hipError_t dispatch_indices(void* workspace, size_t& bytes, void* keys_in, void* keys_out,
    const void* input, const void* input_indices, const int* offsets, int rows,
    int width, void* values, void* indices, Key infinity, bool index64, bool descending,
    hipStream_t stream) {
    if (width <= rocprim_block_sort_max_width)
        return launch_block_sort<Key>(input, input_indices, rows, width, values, indices,
            infinity, index64, descending, stream);
    auto sort = index64 ? sort_rows<Key, int64_t> : sort_rows<Key, int32_t>;
    return sort(workspace, bytes, keys_in, keys_out, input, input_indices, offsets,
        rows, width, values, indices, infinity, descending, stream);
}

} // namespace rocprim_sort_detail
} // namespace jittor
