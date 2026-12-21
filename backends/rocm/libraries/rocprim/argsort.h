#pragma once
#include <hip/hip_runtime_api.h>
#include <cstddef>

namespace jittor {

enum class RocprimSortType { Float16, Bfloat16, Float32, Float64, Int32, Int64 };

constexpr int rocprim_block_sort_max_width = 2048;

// Narrow rows launch directly, with no scratch space or offset buffer.
// Wide rows use the segmented sort's workspace query on a null workspace.
hipError_t rocprim_argsort_rows(void* workspace, size_t& workspace_bytes,
    void* keys_in, void* keys_out, unsigned int* perm_in, unsigned int* perm_out,
    const void* input, const void* input_indices,
    const int* offsets, int rows, int width, void* values, void* indices,
    RocprimSortType dtype, bool index64, bool descending, hipStream_t stream);

} // namespace jittor
