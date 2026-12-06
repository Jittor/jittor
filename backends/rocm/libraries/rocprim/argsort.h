#pragma once
#include <hip/hip_runtime_api.h>
#include <cstddef>

namespace jittor {

enum class RocprimSortType { Float16, Bfloat16, Float32, Float64, Int32, Int64 };

hipError_t rocprim_argsort_rows(void* workspace, size_t& workspace_bytes,
    void* keys_in, void* keys_out, const void* input, const void* input_indices,
    const int* offsets, int rows, int width, void* values, void* indices,
    RocprimSortType dtype, bool index64, bool descending, hipStream_t stream);

} // namespace jittor
