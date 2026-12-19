#pragma once

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>
#include <hipblas/hipblas-version.h>
#include "utils/log.h"

namespace jittor {

// hipBLAS 3.x uses separate data and compute enums for GemmEx. hipBLAS 2.x
// offers the same API with HIPBLAS_V2; the default 1.x/2.x API uses the
// legacy datatype enum for both arguments.
namespace hipblas_gemm_types {
#if hipblasVersionMajor >= 3 || (hipblasVersionMajor >= 2 && defined(HIPBLAS_V2))
constexpr hipDataType f16 = HIP_R_16F, bf16 = HIP_R_16BF, f32 = HIP_R_32F;
constexpr hipDataType i8 = HIP_R_8I, i32 = HIP_R_32I;
constexpr hipblasComputeType_t compute_f32 = HIPBLAS_COMPUTE_32F;
constexpr hipblasComputeType_t compute_i32 = HIPBLAS_COMPUTE_32I;
#else
constexpr hipblasDatatype_t f16 = HIPBLAS_R_16F, bf16 = HIPBLAS_R_16B, f32 = HIPBLAS_R_32F;
constexpr hipblasDatatype_t i8 = HIPBLAS_R_8I, i32 = HIPBLAS_R_32I;
constexpr hipblasDatatype_t compute_f32 = HIPBLAS_R_32F, compute_i32 = HIPBLAS_R_32I;
#endif
} // namespace hipblas_gemm_types

inline void check_hipblas(hipblasStatus_t status, const char* operation) {
    // A hipBLAS status is the library's outcome, not a value the caller
    // supplied; reporting it as UserError blames the wrong party. Plain
    // CHECK, like the cuTT wrapper does for cuttPlan.
    CHECK(status == HIPBLAS_STATUS_SUCCESS)
        << operation << " failed with hipBLAS status " << int(status);
}

hipblasHandle_t hipblas_bind_stream(int device);
void hipblas_sgemm_policy(int device, hipblasOperation_t trans_a, hipblasOperation_t trans_b,
    int m, int n, int k, const float* a, int lda, const float* b, int ldb,
    float* c, int ldc, bool inference, int64 stride_a=0, int64 stride_b=0,
    int64 stride_c=0, int batch_count=0);
void hipblas_require_fp64(int device);
void hipblas_shutdown() noexcept;

} // namespace jittor
