// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Linalg and SDPA precompiled CUDA launcher declarations.
// Included by src/runtime/cuda_fast_ops.h inside
// `#if defined(IS_CUDA) && !defined(IS_COREX)` and `namespace jittor`.
#pragma once

void cuda_fast_dot_single_block(
    const void* a, const void* b, void* out, int64_t n, int dtype_id);
void cuda_fast_inner_2d(
    const void* a, const void* b, void* out,
    int64_t M, int64_t N, int64_t K, int dtype_id);

bool cuda_fast_sdpa_fwd_supported(int dtype_id, int64_t D, int dev_id = -1);
bool cuda_fast_sdpa_fwd(
    const void* q, const void* k, const void* v, void* out,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Lq, int64_t Lk, int64_t D,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int dtype_id, int is_causal, int seq_major_out, float scale);

// For packed dW, K is the total token count and the reduction bounds
// come from offsets. For packed forward/dX, M is the total token count.
struct TileContractionArgs {
    const void *a, *b, *offsets, *bias, *residual, *upstream;
    void* out;
    void* saved;
    int groups, m, n, k, dtype, act;
    bool ta, tb, wide_offsets, weight_grad, column_sum;
};
void cuda_tile_contraction(TileContractionArgs args);
void cuda_tile_contraction_act_bwd(
    const void* upstream, const void* saved, void* dpre,
    int64_t num, int dtype, int act);

// Query whether the native CUDA batched FP32 linalg backend can execute
// (mode: 0=solve, 1=inv, 2=det, 3=slogdet, 4=cholesky, 5=qr, 6=svd).
EXTERN_LIB bool cuda_fast_linalg_supported(
    int dev_id, int mode, int64_t batch, int64_t M, int64_t N, int64_t K, int arg);

EXTERN_LIB bool cuda_fast_cublas_eager_available();
EXTERN_LIB bool cuda_fast_cublas_eager_can_launch(int dev_id);
EXTERN_LIB bool cuda_fast_cublas_eager_sgemm_nt(
    const float* x, const float* w, float* y, int M, int N, int K, int dev_id);
EXTERN_LIB uint64_t cuda_fast_cublas_eager_cached_handle_count();
EXTERN_LIB void cuda_fast_cublas_eager_set_wheel_dirs(const char* dirs);
