#ifdef IS_ROCM
#include "linear_bias.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <algorithm>
#include <type_traits>

namespace jittor {
namespace {
template<class T>
__global__ __launch_bounds__(256) void linear_bias_cast(const float* product, const T* bias,
                                 T* output, int64_t count, int width) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
            i < count; i += int64_t(gridDim.x)*blockDim.x)
        output[i] = T(product[i] + float(bias[i % width]));
    return;
}

__device__ inline float linear_activation(float x, HipblasLtEpilogue act) {
    switch (act) {
    case HipblasLtEpilogue::Relu: return x > 0.f ? x : 0.f;
    case HipblasLtEpilogue::GeluTanh:
        return (0.5f * x) * (1.f + tanhf(0.7978845608f * (x + 0.044715f * (x * x * x))));
    case HipblasLtEpilogue::Silu: return x * (1.f / (1.f + expf(-x)));
    default: return x;
    }
}

template<class Product, class T, bool Bias>
__global__ __launch_bounds__(256) void linear_bias_activation(const Product* product,
        const T* bias, T* output, int64_t count, int width, HipblasLtEpilogue act) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
            i < count; i += int64_t(gridDim.x)*blockDim.x) {
        float value = float(product[i]);
        if constexpr (Bias) value += float(bias[i % width]);
        output[i] = T(linear_activation(float(T(value)), act));
    }
    return;
}

template<class Product, class T>
hipError_t launch_linear_activation(const Product* product, const T* bias, T* output,
        int64_t count, int width, HipblasLtEpilogue act, hipStream_t stream) {
    int blocks = int(std::min<int64_t>((count + 255) / 256, 65536));
    if (!blocks) return hipSuccess;
    if (bias)
        linear_bias_activation<Product, T, true><<<blocks, 256, 0, stream>>>(
            product, bias, output, count, width, act);
    else
        linear_bias_activation<Product, T, false><<<blocks, 256, 0, stream>>>(
            product, bias, output, count, width, act);
    return hipGetLastError();
}

template<class T>
hipError_t launch_linear_activation_cast(const void* product, const void* bias, void* output,
        int64_t count, int width, bool wide, HipblasLtEpilogue act, hipStream_t stream) {
    auto* b = static_cast<const T*>(bias);
    auto* y = static_cast<T*>(output);
    if (wide) return launch_linear_activation(static_cast<const float*>(product), b, y,
        count, width, act, stream);
    return launch_linear_activation(static_cast<const T*>(product), b, y, count, width, act, stream);
}
} // namespace

hipError_t hip_linear_bias_act_f32(const float* product, float* output, const float* bias,
        int64_t count, int width, HipblasLtEpilogue act, hipStream_t stream) {
    return launch_linear_activation(product, bias, output, count, width, act, stream);
}

hipError_t hip_linear_bias_act_cast(const void* product, const void* bias, void* output,
        int64_t count, int width, bool bf16, bool wide, HipblasLtEpilogue act, hipStream_t stream) {
    if (bf16) return launch_linear_activation_cast<hip_bfloat16>(product, bias, output,
        count, width, wide, act, stream);
    return launch_linear_activation_cast<__half>(product, bias, output,
        count, width, wide, act, stream);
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

// Wave64, 16-byte aligned input and row-contiguous weights. Cooperating
// waves finish an output row inside one workgroup instead of spilling
// split-K partials to global memory. Accumulate and reduce only in FP32.
constexpr int gemv_wave = 64;
constexpr int gemv_waves = 4;
constexpr int gemv_pack = 8;

template<bool Bf16>
__device__ inline float gemv_unpack(unsigned bits) {
    if constexpr (Bf16) return __uint_as_float(bits << 16);
    else return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

template<bool Bf16, int Waves, int Passes = 0, bool SharedInput = false, bool Epilogue = false>
__global__ __launch_bounds__(256) void linear_row_gemv(
        const uint16_t* input, const uint16_t* weights, void* output,
        int rows, int columns, const uint16_t* bias, HipblasLtEpilogue act) {
    constexpr int rows_per_block = gemv_waves / Waves;
    constexpr int lanes = gemv_wave * Waves;
    const int row = int(blockIdx.x) * rows_per_block + int(threadIdx.x) / lanes;
    const int lane = int(threadIdx.x) % lanes;
    float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
    // For wide full-pack reductions, stage x cooperatively so the repeated
    // vector reads don't compete with the streaming row weights.
    __shared__ uint4 shared_input[SharedInput ? Passes * lanes : 1];
    if constexpr (SharedInput) {
        for (int j = threadIdx.x; j < Passes * lanes; j += blockDim.x)
            shared_input[j] = reinterpret_cast<const uint4*>(input)[j];
        __syncthreads();
    }
    if (row < rows) {
        const auto* w = weights + int64_t(row) * columns;
        auto accumulate = [&](int j) {
            const uint4 u = *reinterpret_cast<const uint4*>(w + j);
            const uint4 v = SharedInput ? shared_input[j / gemv_pack]
                : *reinterpret_cast<const uint4*>(input + j);
            a = fmaf(gemv_unpack<Bf16>(u.x), gemv_unpack<Bf16>(v.x), a);
            b = fmaf(gemv_unpack<Bf16>(u.x >> 16), gemv_unpack<Bf16>(v.x >> 16), b);
            c = fmaf(gemv_unpack<Bf16>(u.y), gemv_unpack<Bf16>(v.y), c);
            d = fmaf(gemv_unpack<Bf16>(u.y >> 16), gemv_unpack<Bf16>(v.y >> 16), d);
            a = fmaf(gemv_unpack<Bf16>(u.z), gemv_unpack<Bf16>(v.z), a);
            b = fmaf(gemv_unpack<Bf16>(u.z >> 16), gemv_unpack<Bf16>(v.z >> 16), b);
            c = fmaf(gemv_unpack<Bf16>(u.w), gemv_unpack<Bf16>(v.w), c);
            d = fmaf(gemv_unpack<Bf16>(u.w >> 16), gemv_unpack<Bf16>(v.w >> 16), d);
        };
        // Exact pack multiples let the compiler schedule all wide loads
        // together, without a per-pass loop exit or address recurrence.
        if constexpr (Passes) {
            #pragma unroll
            for (int pass = 0; pass < Passes; ++pass)
                accumulate((lane + pass * lanes) * gemv_pack);
        } else {
            for (int j = lane * gemv_pack; j < columns; j += lanes * gemv_pack)
                accumulate(j);
        }
    }
    float value = (a + b) + (c + d);
    #pragma unroll
    for (int delta = gemv_wave / 2; delta; delta /= 2)
        value += __shfl_down(value, delta, gemv_wave);
    if constexpr (Waves > 1) {
        __shared__ float sums[gemv_waves];
        if (threadIdx.x % gemv_wave == 0) sums[threadIdx.x / gemv_wave] = value;
        // Even waves for an out-of-range output row participate in the barrier.
        __syncthreads();
        if (!lane) {
            value = sums[threadIdx.x / gemv_wave];
            #pragma unroll
            for (int i = 1; i < Waves; ++i) value += sums[threadIdx.x / gemv_wave + i];
        }
    }
    if (row < rows && !lane) {
        using T = typename std::conditional<Bf16, hip_bfloat16, __half>::type;
        if constexpr (Epilogue) {
            if (bias) value += gemv_unpack<Bf16>(bias[row]);
            // Match the standalone activation: round Linear to the public
            // narrow dtype before applying the FP32 nonlinear function.
            if (act != HipblasLtEpilogue::None)
                value = linear_activation(float(T(value)), act);
        }
        static_cast<T*>(output)[row] = T(value);
    }
    return;
}

template<bool Bf16, int Waves, int Passes, bool SharedInput>
void launch_row_gemv_typed(const void* input, const void* weight, void* output,
        int rows, int columns, hipStream_t stream, const void* bias, HipblasLtEpilogue act) {
    constexpr int rows_per_block = gemv_waves / Waves;
    const unsigned blocks = unsigned((int64_t(rows) + rows_per_block - 1) / rows_per_block);
    auto* x = static_cast<const uint16_t*>(input);
    auto* w = static_cast<const uint16_t*>(weight);
    auto* b = static_cast<const uint16_t*>(bias);
    if (bias || act != HipblasLtEpilogue::None)
        linear_row_gemv<Bf16, Waves, Passes, SharedInput, true><<<blocks, 256, 0, stream>>>(x, w, output, rows, columns, b, act);
    else
        linear_row_gemv<Bf16, Waves, Passes, SharedInput, false><<<blocks, 256, 0, stream>>>(x, w, output, rows, columns, b, act);
    return;
}

template<int Waves, int Passes = 0, bool SharedInput = false>
void launch_row_gemv(const void* input, const void* weight, void* output,
        int rows, int columns, bool bf16, hipStream_t stream, const void* bias, HipblasLtEpilogue act) {
    if (bf16)
        launch_row_gemv_typed<true, Waves, Passes, SharedInput>(input, weight, output, rows, columns, stream, bias, act);
    else
        launch_row_gemv_typed<false, Waves, Passes, SharedInput>(input, weight, output, rows, columns, stream, bias, act);
    return;
}
} // namespace

hipError_t hip_linear_row_gemv(const void* input, const void* weight,
        void* output, int rows, int columns, bool bf16, hipStream_t stream,
        const void* bias, HipblasLtEpilogue act) {
    // One wave covers 512 elements per vector-load pass. Use more waves
    // as the reduction grows, but avoid excessive workgroups for narrow
    // rows and excessive cooperative reduction when two waves suffice.
    const int packs_per_wave = columns / (gemv_wave * gemv_pack);
    const bool full_waves = columns % (gemv_wave * gemv_pack) == 0;
    if (bf16 && full_waves && packs_per_wave == 8)
        launch_row_gemv<4, 2, true>(input, weight, output, rows, columns, bf16, stream, bias, act);
    // At larger BF16 output widths, distributing one full load pass per
    // wave avoids the memory-throughput cliff of the two-pass variant.
    else if (bf16 && full_waves && packs_per_wave == 2 && rows >= 4096)
        launch_row_gemv<2, 1>(input, weight, output, rows, columns, bf16, stream, bias, act);
    else if (full_waves && packs_per_wave == 2 && rows <= 4096)
        launch_row_gemv<1, 2>(input, weight, output, rows, columns, bf16, stream, bias, act);
    else if (full_waves && packs_per_wave == 3 && rows <= 3072)
        launch_row_gemv<1, 3>(input, weight, output, rows, columns, bf16, stream, bias, act);
    else if (full_waves && packs_per_wave == 4 && rows <= 2048)
        launch_row_gemv<2, 2>(input, weight, output, rows, columns, bf16, stream, bias, act);
    else if (columns <= 512 || (columns <= 1536 && columns > 1024 && rows <= 2048))
        launch_row_gemv<1>(input, weight, output, rows, columns, bf16, stream, bias, act);
    else if (columns <= 1024 || (rows >= 768 && rows <= 1280 && columns > 2048))
        launch_row_gemv<2>(input, weight, output, rows, columns, bf16, stream, bias, act);
    else
        launch_row_gemv<4>(input, weight, output, rows, columns, bf16, stream, bias, act);
    return hipGetLastError();
}
}
#endif // IS_ROCM
