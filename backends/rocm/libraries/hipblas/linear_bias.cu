#include "linear_bias.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <algorithm>

namespace jittor {
namespace {
template<class T>
__global__ void linear_bias_cast(const float* product, const T* bias,
                                 T* output, int64_t count, int width) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
            i < count; i += int64_t(gridDim.x)*blockDim.x)
        output[i] = T(product[i] + float(bias[i % width]));
}
}

hipError_t hip_linear_bias_cast(const float* product, const void* bias,
    void* output, int64_t count, int width, bool bf16, hipStream_t stream) {
    int blocks = int(std::min<int64_t>((count + 255) / 256, 65536));
    if (!blocks) return hipSuccess;
    if (bf16)
        linear_bias_cast<<<blocks, 256, 0, stream>>>(product,
            static_cast<const hip_bfloat16*>(bias), static_cast<hip_bfloat16*>(output), count, width);
    else
        linear_bias_cast<<<blocks, 256, 0, stream>>>(product,
            static_cast<const __half*>(bias), static_cast<__half*>(output), count, width);
    return hipGetLastError();
}
// The product has already been rounded to FP32. Keep the ordinary bias
// addition when the SDK does not offer a fused epilogue.
hipError_t hip_linear_bias_f32(float* output, const float* bias,
    int64_t count, int width, hipStream_t stream) {
    int blocks = int(std::min<int64_t>((count + 255) / 256, 65536));
    if (!blocks) return hipSuccess;
    linear_bias_cast<<<blocks, 256, 0, stream>>>(output, bias, output, count, width);
    return hipGetLastError();
}

namespace {

// For one untransposed input row and row-contiguous transposed weights,
// adjacent lanes read adjacent 16-byte packs of one output row.  The
// reduction stays in FP32 until the one output storage conversion.
constexpr int gemv_wave = 64;
constexpr int gemv_waves = 4;
constexpr int gemv_pack = 8;

template<class T> struct alignas(16) GemvPack { T values[gemv_pack]; };

template<class T>
__global__ void linear_row_gemv(const T* input, const T* weights, T* output,
                                int rows, int columns) {
    const int row = int(blockIdx.x) * gemv_waves + int(threadIdx.x) / gemv_wave;
    if (row >= rows) return;
    const int lane = int(threadIdx.x) % gemv_wave;
    const auto* w = reinterpret_cast<const GemvPack<T>*>(weights + int64_t(row)*columns);
    const auto* x = reinterpret_cast<const GemvPack<T>*>(input);
    float sum0 = 0.f, sum1 = 0.f;
    for (int p = lane; p < columns/gemv_pack; p += gemv_wave) {
        auto left = w[p];
        auto right = x[p];
        #pragma unroll
        for (int i=0; i<gemv_pack; i+=2) {
            sum0 = fmaf(float(left.values[i]), float(right.values[i]), sum0);
            sum1 = fmaf(float(left.values[i+1]), float(right.values[i+1]), sum1);
        }
    }
    float value = sum0 + sum1;
    #pragma unroll
    for (int delta = gemv_wave/2; delta; delta /= 2)
        value += __shfl_down(value, delta, gemv_wave);
    if (!lane) output[row] = T(value);
}
} // namespace

hipError_t hip_linear_row_gemv(const void* input, const void* weight,
        void* output, int rows, int columns, bool bf16, hipStream_t stream) {
    const unsigned blocks = unsigned((int64_t(rows) + gemv_waves - 1)/gemv_waves);
    if (bf16)
        linear_row_gemv<<<blocks, gemv_wave*gemv_waves, 0, stream>>>(
            static_cast<const hip_bfloat16*>(input), static_cast<const hip_bfloat16*>(weight),
            static_cast<hip_bfloat16*>(output), rows, columns);
    else
        linear_row_gemv<<<blocks, gemv_wave*gemv_waves, 0, stream>>>(
            static_cast<const __half*>(input), static_cast<const __half*>(weight),
            static_cast<__half*>(output), rows, columns);
    return hipGetLastError();
}
}
