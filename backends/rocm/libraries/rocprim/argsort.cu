#include "argsort.h"
#include <cstdint>
#include <rocprim/device/device_segmented_radix_sort.hpp>

namespace jittor {
namespace {

// Form an unsigned radix key with one group for signed zeros and one for
// all NaNs. Gather original payload bits after sorting the stable permutation.
template<class Key, Key Infinity>
__global__ void pack_sort_keys(const Key* input, Key* keys, int64_t count, bool descending) {
    constexpr Key sign = Key(1) << (8 * sizeof(Key) - 1);
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x) {
        Key bits = input[i];
        Key key;
        if constexpr (Infinity != 0) {
            Key magnitude = bits & Key(~sign);
            if (magnitude == 0) bits = 0;
            key = magnitude > Infinity ? Key(-1) :
                Key(bits ^ ((bits & sign) ? Key(-1) : sign));
        } else {
            key = bits ^ sign;
        }
        keys[i] = descending ? Key(~key) : key;
    }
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
