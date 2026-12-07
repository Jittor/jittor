#pragma once

#include "hipblas_wrapper.h"

namespace jittor {

// Column-major geometry, alpha=1, beta=0. A non-null bias selects the
// single-rounding bias epilogue (bias length m, same dtype as the output).
bool try_hipblaslt_gemm(int device, hipStream_t stream, hipblasOperation_t trans_a,
    hipblasOperation_t trans_b, int m, int n, int k, const void* a, int lda,
    const void* b, int ldb, void* c, int ldc, hipDataType input, hipDataType output,
    const void* bias = nullptr);

// Keep the original GemmEx route where Lt is unavailable or loses to it.
void hipblas_mixed_gemm(int device, hipStream_t stream, hipblasOperation_t trans_a,
    hipblasOperation_t trans_b, int m, int n, int k, const void* a, int lda,
    const void* b, int ldb, void* c, int ldc, bool bf16);

} // namespace jittor
