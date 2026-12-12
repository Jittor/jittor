#pragma once

#include "hipblas_wrapper.h"
#include "linear_bias.h"
#include <functional>

namespace jittor {

// Column-major geometry, alpha=1, beta=0. A non-null bias selects the
// single-rounding bias epilogue (bias length m, same dtype as the output).
// Activation plans are compared with the caller's actual same-device fallback.
// Both overwrite c; the fallback must be safe to call repeatedly.
bool try_hipblaslt_gemm(int device, hipStream_t stream, hipblasOperation_t trans_a,
    hipblasOperation_t trans_b, int m, int n, int k, const void* a, int lda,
    const void* b, int ldb, void* c, int ldc, hipDataType input, hipDataType output,
    const void* bias = nullptr, HipblasLtEpilogue epilogue = HipblasLtEpilogue::None,
    const std::function<void()>& fallback = {});

// A plain BF16 product uses Lt only after it beats the corresponding GemmEx
// on this device. Strides (elements) and batch count are zero for a dense GEMM.
bool try_hipblaslt_bf16_gemm(int device, hipStream_t stream, hipblasOperation_t trans_a,
    hipblasOperation_t trans_b, int m, int n, int k, const void* a, int lda,
    const void* b, int ldb, void* c, int ldc, int64 stride_a = 0, int64 stride_b = 0,
    int64 stride_c = 0, int batch = 0);

// Keep the original GemmEx route where Lt is unavailable or loses to it.
void hipblas_mixed_gemm(int device, hipStream_t stream, hipblasOperation_t trans_a,
    hipblasOperation_t trans_b, int m, int n, int k, const void* a, int lda,
    const void* b, int ldb, void* c, int ldc, bool bf16);

} // namespace jittor
