// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file LICENSE.txt, which is part of this source code package.
// ***************************************************************
// NN / normalization / loss precompiled CUDA launcher declarations.
// Included by src/runtime/cuda_fast_ops.h inside
// `#if defined(IS_CUDA) && !defined(IS_COREX)` and `namespace jittor`.
#pragma once

// Precompiled single-path NCHW GroupNorm forward & backward (FP32/FP16/BF16,
// optional affine weight/bias, optional fused activation: 0=none, 1=silu, 2=relu, 3=sigmoid).
EXTERN_LIB void cuda_fast_group_norm_fwd(
    const void* x, const void* weight, const void* bias, void* y,
    float* mean_out, float* rstd_out,
    int64_t N, int64_t C, int64_t spatial, int64_t G,
    float eps, float w_scalar, float b_scalar, int act_kind, int dtype_id);

EXTERN_LIB void cuda_fast_group_norm_bwd(
    const void* dy, const void* x, const void* weight, const void* bias,
    const float* mean, const float* rstd,
    void* dx, void* dw, void* db,
    float* tmp_plane, float* tmp_coef,
    int64_t N, int64_t C, int64_t spatial, int64_t G,
    float w_scalar, float b_scalar, int act_kind, int dtype_id);
