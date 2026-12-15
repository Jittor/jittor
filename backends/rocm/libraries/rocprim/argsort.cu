#include "argsort.h"
#include <cstdint>

namespace jittor {
namespace rocprim_sort_detail {
template<class Key>
hipError_t dispatch_indices(void* workspace, size_t& bytes, void* keys_in, void* keys_out,
    unsigned int* perm_in, unsigned int* perm_out,
    const void* input, const void* input_indices, const int* offsets, int rows,
    int width, void* values, void* indices, Key infinity, bool index64, bool descending,
    hipStream_t stream);
} // namespace rocprim_sort_detail

hipError_t rocprim_argsort_rows(void* workspace, size_t& bytes,
    void* keys_in, void* keys_out, unsigned int* perm_in, unsigned int* perm_out,
    const void* input, const void* input_indices,
    const int* offsets, int rows, int width, void* values, void* indices,
    RocprimSortType dtype, bool index64, bool descending, hipStream_t stream) {
#define JT_ROCM_SORT(Type, Key, Infinity) \
    case RocprimSortType::Type: \
        return rocprim_sort_detail::dispatch_indices<Key>(workspace, bytes, keys_in, keys_out, \
            perm_in, perm_out, input, input_indices, offsets, rows, width, values, indices, \
            Key(Infinity), index64, descending, stream)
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

} // namespace jittor
