#pragma once
#include <hip/hip_runtime_api.h>
#include <cstdint>

namespace jittor {
hipError_t hip_linear_bias_cast(const float* product, const void* bias,
    void* output, int64_t count, int width, bool bf16, hipStream_t stream);
hipError_t hip_linear_bias_f32(float* output, const float* bias,
    int64_t count, int width, hipStream_t stream);
hipError_t hip_linear_row_gemv(const void* input, const void* weight,
    void* output, int rows, int columns, bool bf16, hipStream_t stream);
}
