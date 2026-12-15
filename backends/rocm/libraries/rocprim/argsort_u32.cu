#include "argsort_impl.h"

namespace jittor {
namespace rocprim_sort_detail {
template hipError_t dispatch_indices<uint32_t>(void* workspace, size_t& bytes, void* keys_in, void* keys_out,
    unsigned int* perm_in, unsigned int* perm_out,
    const void* input, const void* input_indices, const int* offsets, int rows,
    int width, void* values, void* indices, uint32_t infinity, bool index64, bool descending,
    hipStream_t stream);
} // namespace rocprim_sort_detail
} // namespace jittor
