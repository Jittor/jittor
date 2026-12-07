#include "argsort.h"
#include <cstdint>
#include <rocprim/block/block_load.hpp>
#include <rocprim/block/block_radix_sort.hpp>
#include <rocprim/device/device_segmented_radix_sort.hpp>

namespace jittor {
namespace {

// Form an unsigned radix key with one group for signed zeros and one for
// all NaNs. Gather original payload bits after sorting the stable permutation.
template<class Key, Key Infinity>
__device__ __forceinline__ Key sort_key(Key bits, bool descending) {
    constexpr Key sign = Key(1) << (8 * sizeof(Key) - 1);
    Key key;
    if constexpr (Infinity != 0) {
        Key magnitude = bits & Key(~sign);
        if (magnitude == 0) bits = 0;
        key = magnitude > Infinity ? Key(-1) :
            Key(bits ^ ((bits & sign) ? Key(-1) : sign));
    } else {
        key = bits ^ sign;
    }
    return descending ? Key(~key) : key;
}

template<class Key, Key Infinity>
__global__ void pack_sort_keys(const Key* input, Key* keys, int64_t count, bool descending) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x)
        keys[i] = sort_key<Key, Infinity>(input[i], descending);
}

template<class Key, Key Infinity, class Index, int Threads, int Items>
__global__ void block_sort_rows(const Key* input, const Index* input_indices,
                                int width, Key* values, Index* indices, bool descending) {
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
        keys[i] = column < width ? sort_key<Key, Infinity>(keys[i], descending) : Key(-1);
    }
    Sort().sort_to_striped(keys, columns);
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int column = i * Threads + threadIdx.x;
        if (column < width) {
            const Index source_column = input_indices[base + columns[i]];
            indices[base + column] = source_column;
            values[base + column] = input[base + source_column];
        }
    }
    // DTK's device compiler diagnoses implicit returns in this void kernel.
    return;
}

template<class Key, Key Infinity, class Index>
hipError_t launch_block_sort(const void* input, const void* input_indices, int rows,
    int width, void* values, void* indices, bool descending, hipStream_t stream) {
    constexpr int threads = 256;
    static_assert(rocprim_block_sort_max_width == threads * 8);
#define JT_LAUNCH(Threads, Items) \
    block_sort_rows<Key, Infinity, Index, Threads, Items><<<rows, Threads, 0, stream>>>( \
        static_cast<const Key*>(input), static_cast<const Index*>(input_indices), width, \
        static_cast<Key*>(values), static_cast<Index*>(indices), descending)
    if (width <= 64) { JT_LAUNCH(64, 1); }
    else if (width <= threads) { JT_LAUNCH(threads, 1); }
    else if (width <= threads * 2) { JT_LAUNCH(threads, 2); }
    else if (width <= threads * 4) { JT_LAUNCH(threads, 4); }
    else { JT_LAUNCH(threads, 8); }
#undef JT_LAUNCH
    return hipGetLastError();
}

template<class Key, class Index>
__global__ void gather_sorted_values(const Key* input, const Index* indices,
                                     Key* values, int64_t count, int width) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x)
        values[i] = input[i / width * width + indices[i]];
}

template<class Key, Key Infinity, class Index>
hipError_t sort_rows(void* workspace, size_t& bytes, void* keys_in, void* keys_out,
    const void* input, const void* input_indices, const int* offsets, int rows,
    int width, void* values, void* indices, bool descending, hipStream_t stream) {
    auto* packed = static_cast<Key*>(keys_in);
    const auto* source = static_cast<const Key*>(input);
    const int count = rows * width;
    const int blocks = (int64_t(count) + 255) / 256;
    const int grid = blocks < 65535 ? blocks : 65535;
    if (workspace) {
        pack_sort_keys<Key, Infinity><<<grid, 256, 0, stream>>>(source, packed, count, descending);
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

template<class Index>
hipError_t dispatch_keys(void* workspace, size_t& bytes, void* keys_in, void* keys_out,
    const void* input, const void* input_indices, const int* offsets, int rows,
    int width, void* values, void* indices, RocprimSortType dtype, bool descending,
    hipStream_t stream) {
#define JT_ROCM_SORT(Type, Key, Infinity) \
    case RocprimSortType::Type: \
        if (width <= rocprim_block_sort_max_width) \
            return launch_block_sort<Key, Infinity, Index>(input, input_indices, rows, \
                width, values, indices, descending, stream); \
        return sort_rows<Key, Infinity, Index>(workspace, bytes, keys_in, keys_out, input, \
            input_indices, offsets, rows, width, values, indices, descending, stream)
    switch (dtype) {
        JT_ROCM_SORT(Float16, uint16_t, 0x7c00);
        JT_ROCM_SORT(Bfloat16, uint16_t, 0x7f80);
        JT_ROCM_SORT(Float32, uint32_t, 0x7f800000u);
        JT_ROCM_SORT(Float64, uint64_t, 0x7ff0000000000000ull);
        JT_ROCM_SORT(Int32, uint32_t, 0);
        JT_ROCM_SORT(Int64, uint64_t, 0);
    }
#undef JT_ROCM_SORT
    return hipErrorInvalidValue;
}

} // namespace

hipError_t rocprim_argsort_rows(void* workspace, size_t& bytes,
    void* keys_in, void* keys_out, const void* input, const void* input_indices,
    const int* offsets, int rows, int width, void* values, void* indices,
    RocprimSortType dtype, bool index64, bool descending, hipStream_t stream) {
    auto dispatch = index64 ? dispatch_keys<int64_t> : dispatch_keys<int32_t>;
    return dispatch(workspace, bytes, keys_in, keys_out, input, input_indices,
        offsets, rows, width, values, indices, dtype, descending, stream);
}

} // namespace jittor
