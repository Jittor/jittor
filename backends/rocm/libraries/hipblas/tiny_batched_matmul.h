#pragma once
#include <hip/hip_runtime.h>

namespace jittor {
// All operands are compact row-major matrices. count is the total number
// of output elements, checked by the batched matmul owner before launching.
hipError_t launch_tiny_batched_matmul(const float* a, const float* b, float* c,
    unsigned m, unsigned n, unsigned k, unsigned count, bool trans_a, bool trans_b,
    hipStream_t stream);
}
