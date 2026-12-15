#pragma once
#ifdef IS_ROCM
#include <hip/hip_runtime_api.h>
#include <cstdint>
#include "scan.h"

namespace jittor {
// One tile selects the single-pass path. Otherwise the caller provides
// rows * tiles * (dtype_size + sizeof(int)) bytes of aligned workspace.
int rocm_arg_reduce_tiles(int rows, int width);
hipError_t rocm_arg_reduce(const void* input, int64_t input_count, const int* offsets,
                          int rows, int width, void* values, int* indices, RocprimScanType dtype,
                          bool minimum, hipStream_t stream, int tiles, void* workspace);
} // namespace jittor
#endif // IS_ROCM
