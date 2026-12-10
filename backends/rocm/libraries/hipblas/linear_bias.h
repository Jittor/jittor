#pragma once
#include <hip/hip_runtime_api.h>
#include <cstdint>

namespace jittor {

enum class HipblasLtEpilogue { None, Relu, GeluTanh, Silu };

hipError_t hip_linear_bias_act_f32(const float* product, float* output, const float* bias,
    int64_t count, int width, HipblasLtEpilogue act, hipStream_t stream);
// With a wide product, round GEMM+bias to the public Linear dtype before
// applying the activation. Otherwise product and output share that dtype.
hipError_t hip_linear_bias_act_cast(const void* product, const void* bias, void* output,
    int64_t count, int width, bool bf16, bool wide, HipblasLtEpilogue act, hipStream_t stream);
hipError_t hip_linear_bias_cast(const float* product, const void* bias,
    void* output, int64_t count, int width, bool bf16, hipStream_t stream);
hipError_t hip_linear_bias_f32(float* output, const float* bias,
    int64_t count, int width, hipStream_t stream);
bool hip_row_gemv_supported(int device, int64_t rows, int64_t columns);
hipError_t hip_linear_row_gemv(const void* input, const void* weight,
    void* output, int rows, int columns, bool bf16, hipStream_t stream,
    const void* bias = nullptr, HipblasLtEpilogue act = HipblasLtEpilogue::None);
}
