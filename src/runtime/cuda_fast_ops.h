// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <cstdint>
#include "core/common.h"

namespace jittor {

struct IndexFault;

enum class FastUnaryOp : int {
    Exp = 0,
    Log = 1,
    Log1p = 2,
    Log2 = 3,
    Exp2 = 4,
    Expm1 = 5,
    Sqrt = 6,
    Rsqrt = 7,
    Reciprocal = 8,
    Abs = 9,
    Neg = 10,
    Sin = 11,
    Cos = 12,
    Tan = 13,
    Tanh = 14,
    Sigmoid = 15,
    Relu = 16,
    Erf = 17,
    Floor = 18,
    Ceil = 19,
    Round = 20,
    Trunc = 21,
    Sign = 22,
    Deg2Rad = 23,
    Rad2Deg = 24,
    Lgamma = 25,
    Digamma = 26,
    Clamp = 27,        // p0=min (or -inf if has_min==0), p1=max (or +inf)
    Hardswish = 28,
    Hardsigmoid = 29,
    Hardtanh = 30,     // p0=min_val, p1=max_val
    Elu = 31,          // p0=alpha
    Celu = 32,         // p0=alpha
    Selu = 33,
    Softplus = 34,     // p0=beta, p1=threshold
    Mish = 35,
    Logsigmoid = 36,
    Gelu = 37,
    Silu = 38,
    LeakyRelu = 39,    // p0=negative_slope
    GeluTanh = 40,
};

enum class FastBinaryOp : int {
    Pow = 0,
    Atan2 = 1,
    Add = 2,
    Sub = 3,
    Mul = 4,
    Div = 5,
    Maximum = 6,
    Minimum = 7,
    Hypot = 8,
    LogAddExp = 9,
};

#if defined(IS_CUDA) && !defined(IS_COREX)

EXTERN_LIB bool cuda_fast_row_product_f32(
    const float* input, const float* weight, float* output,
    int64_t inner, int64_t columns, int64_t batches = 1);

EXTERN_LIB bool cuda_fast_row_product_f32_supports(
    const float* input, const float* weight, int64_t inner, int64_t columns);

EXTERN_LIB void cuda_fast_cat_pair(
    const void* left, const void* right, void* output, int bytes,
    unsigned left_width, unsigned right_width, unsigned count);

EXTERN_LIB void cuda_fast_layer_norm_f32(
    const float* input, const float* weight, const float* bias, float* output,
    int64_t rows, int width, double eps);

EXTERN_LIB void cuda_fast_unary_f32(
    FastUnaryOp op, const float* x, float* y, int64_t n,
    float p0, float p1, int flags);

EXTERN_LIB void cuda_fast_binary_f32(
    FastBinaryOp op, const float* x, const float* y, float* z, int64_t n);

EXTERN_LIB void cuda_fast_var_std_lastdim_f32(
    const float* x, float* out, int64_t rows, int64_t width,
    float correction, int take_sqrt);

EXTERN_LIB void cuda_fast_prod_lastdim_f32(
    const float* x, float* out, int64_t rows, int64_t width);

EXTERN_LIB void cuda_fast_arg_reduce_lastdim_f32(
    const float* x, float* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int is_min);

EXTERN_LIB void cuda_fast_scan_f32(
    const float* x, float* y, int64_t outer, int64_t dim_size,
    int64_t inner, int is_prod);

EXTERN_LIB void cuda_fast_cross_entropy_f32(
    const float* x, const void* target, int target_is_i64,
    const float* weight, float* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx,
    int red_mode, IndexFault* fault);

EXTERN_LIB void cuda_fast_nll_loss_f32(
    const float* x, const void* target, int target_is_i64,
    const float* weight, float* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int64_t ignore_idx,
    int red_mode, IndexFault* fault);

EXTERN_LIB void cuda_fast_bce_with_logits_f32(
    const float* x, const float* target, float* out, float* part_buf,
    int64_t n, int n_blocks, int red_mode);

EXTERN_LIB void cuda_fast_adaptive_avg_pool2d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW);

EXTERN_LIB void cuda_fast_avg_pool2d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad);

EXTERN_LIB void cuda_fast_avg_pool3d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad);

EXTERN_LIB void cuda_fast_grid_sample_2d_f32(
    const float* x, const float* grid, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int padding_mode, int align_corners);

EXTERN_LIB void cuda_fast_resize_bilinear_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int align_corners, int tf_mode);

EXTERN_LIB void cuda_fast_affine_grid_4d_f32(
    const float* theta, float* out,
    int64_t N, int64_t H, int64_t W, int align_corners);

EXTERN_LIB void cuda_fast_triu_tril_f32(
    const float* x, float* y,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower);

EXTERN_LIB void cuda_fast_trace_f32(
    const float* x, float* out, int64_t size, int64_t stride);

EXTERN_LIB void cuda_fast_gemv_16f(
    const void* a, const void* b, void* c,
    int64_t M, int64_t N, int64_t K,
    int is_bf16, int out_is_f32, void* stream);

EXTERN_LIB void cuda_fast_gemv_16f_bias(
    const void* a, const void* b, const void* bias, void* c,
    int64_t M, int64_t N, int64_t K,
    int is_bf16, int out_is_f32, void* stream);

EXTERN_LIB void cuda_fast_gemv_f32(
    const float* a, const float* b, const float* bias, float* c,
    int64_t M, int64_t N, int64_t K, void* stream);

EXTERN_LIB void cuda_fast_sdpa_decode(
    const void* q, const void* k, const void* v,
    const void* mask, void* out,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t S, int64_t D,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    int dtype_id, int mask_dtype_id, float scale);

EXTERN_LIB void cuda_fast_cat2_contig(
    const void* a, const void* b, void* out,
    int64_t outer, int64_t a_bytes, int64_t b_bytes,
    int neg_a_elem_bytes);

EXTERN_LIB void cuda_fast_cat2_strided4d(
    const void* a, const void* b, void* out,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int cat_dim, int64_t a_dim_size,
    int64_t sa0, int64_t sa1, int64_t sa2, int64_t sa3,
    int64_t sb0, int64_t sb1, int64_t sb2, int64_t sb3,
    int elem_bytes, int neg_a);

EXTERN_LIB void cuda_fast_cat2_const(
    const void* x, void* out,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int cat_dim, int64_t fill_len, int fill_first,
    int64_t sx0, int64_t sx1, int64_t sx2, int64_t sx3,
    int elem_bytes, uint64_t fill_bits);

EXTERN_LIB void cuda_fast_cat_n_contig(
    const void* const* ptrs, const int64_t* dim_bytes, int n,
    void* out, int64_t outer, const int64_t* src_row_strides = nullptr);

EXTERN_LIB void cuda_fast_gather_rows(
    const void* src, const void* indices, void* dst,
    int64_t num_in_rows, int64_t num_idx, int64_t row_bytes,
    int idx_is_i64, IndexFault* fault);

EXTERN_LIB void cuda_fast_layer_norm(
    const void* x, const void* weight, const void* bias, void* y,
    int64_t rows, int64_t hidden, float eps, int dtype_id);

EXTERN_LIB void cuda_fast_rms_norm(
    const void* x, const void* weight, void* y,
    int64_t rows, int64_t hidden, float eps, int dtype_id,
    int round_before_weight = 1);

EXTERN_LIB void cuda_fast_silu(
    const void* x, void* y, int64_t n, int dtype_id);

EXTERN_LIB void cuda_fast_cumminmax_f32(
    const float* x, float* vals, int64_t* idxs,
    int64_t outer, int64_t dim_size, int64_t inner, int is_min);

EXTERN_LIB void cuda_fast_histc_f32(
    const float* x, float* out,
    int64_t n, int64_t bins, float min_val, float max_val);

EXTERN_LIB void cuda_fast_cross_f32(
    const float* a, const float* b, float* out,
    int64_t outer, int64_t inner);

EXTERN_LIB void cuda_fast_dot_f32(
    const float* a, const float* b, float* out, float* part_buf,
    int64_t n, int n_blocks);

EXTERN_LIB void cuda_fast_dot_16f(
    const void* a, const void* b, void* out, float* part_buf,
    int64_t n, int n_blocks, int is_bf16);

EXTERN_LIB void cuda_fast_where(
    const uint8_t* cond, const void* a, const void* b, void* out,
    int64_t n, int elem_bytes);

EXTERN_LIB void cuda_fast_arange_i64(
    int64_t* out, int64_t start, int64_t step, int64_t n);

// dtype_id: 0=f32, 1=f16, 2=bf16, 3=i32, 4=i64, 5=bool
EXTERN_LIB void cuda_fast_slice_fill(
    void* dst, const int64_t* dst_strides, const int64_t* starts,
    const int64_t* lens, const int64_t* steps, int rank,
    double fill_val, int dtype_id);

// Fused SwiGLU: out[i] = silu(x[i]) * y[i] with FP32 opmath (dtype_id: 0=f32, 1=f16, 2=bf16)
EXTERN_LIB void cuda_fast_silu_mul(
    const void* x, const void* y, void* out, int64_t n, int dtype_id);

// Precompiled FP32 tiny-dim matmul/bmm fast paths (avoids cuBLAS launch/tile overhead on K<=4 / N<=4 / 3x3)
EXTERN_LIB void cuda_fast_tiny_matmul_f32(
    const float* a, const float* b, float* c,
    int64_t n, int64_t m, int64_t k, int trans_a, int trans_b, void* stream);

EXTERN_LIB void cuda_fast_tiny_bmm_f32(
    const float* a, const float* b, float* c,
    int64_t batch, int64_t n, int64_t m, int64_t k, int trans_a, int trans_b, void* stream);

// Compare: op 0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge; dtype_id: 0=f32,1=f16,2=bf16,3=i32,4=i64,5=bool
EXTERN_LIB void cuda_fast_compare(
    const void* a, const void* b, uint8_t* out, int64_t n, int op, int dtype_id);

EXTERN_LIB void cuda_fast_compare_scalar(
    const void* x, double scalar, uint8_t* out, int64_t n, int op, int dtype_id);

// Register optional library path for lazy dlopen (kind: 0=cublas, 1=cudnn, 2=cusolver)
EXTERN_LIB void cuda_fast_set_lib_path(int kind, const char* path);

// Native CUDA batched FP32 linalg (shared-memory fast path + lazy cuSOLVER fallback,
// zero CuPy dependency). Return 1 on success, -1 on singular/non-SPD, 0 if unsupported.
EXTERN_LIB int cuda_fast_solve_batched_f32(
    int dev_id, const float* A, const float* B, float* X,
    int64_t batch, int64_t N, int64_t K);

EXTERN_LIB int cuda_fast_inv_batched_f32(
    int dev_id, const float* A, float* out, int64_t batch, int64_t N);

EXTERN_LIB int cuda_fast_det_slogdet_batched_f32(
    int dev_id, const float* A, float* out_det, float* out_sign, float* out_logabs,
    int64_t batch, int64_t N);

EXTERN_LIB int cuda_fast_cholesky_batched_f32(
    int dev_id, const float* A, float* out, int64_t batch, int64_t N);

// mode_id: 0 = reduced, 1 = complete, 2 = r-only (Q may be nullptr)
EXTERN_LIB int cuda_fast_qr_batched_f32(
    int dev_id, const float* A, float* Q, float* R,
    int64_t batch, int64_t M, int64_t N, int mode_id);

// Reduced SVD: U[batch, M, K], S[batch, K], Vh[batch, K, N] with K = min(M, N)
EXTERN_LIB int cuda_fast_svd_batched_f32(
    int dev_id, const float* A, float* U, float* S, float* Vh,
    int64_t batch, int64_t M, int64_t N);

// Async device-to-device memcpy on cudaStreamPerThread
EXTERN_LIB void cuda_fast_memcpy_d2d(void* dst, const void* src, size_t bytes);

#endif

} // namespace jittor
