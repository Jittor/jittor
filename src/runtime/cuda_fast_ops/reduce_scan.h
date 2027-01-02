// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Reduction and scan precompiled CUDA launcher declarations.
// Included by src/runtime/cuda_fast_ops.h inside
// `#if defined(IS_CUDA) && !defined(IS_COREX)` and `namespace jittor`.
#pragma once

// ScanOp::Kind = add, mul, max, min, affine. Dtypes follow the fast
// reduction convention (float, half, bfloat), then int32, int64, double.
EXTERN_LIB size_t cuda_scan_workspace(int64_t outer, int64_t length, int64_t inner,
                           int dtype, int kind);
EXTERN_LIB void cuda_associative_scan(const void* x, const void* b,
                           const void* init_state, const void* reset_mask,
                           void* y, void* scratch,
                           int64_t outer, int64_t length, int64_t inner,
                           int dtype, int kind, bool reverse, bool exclusive);

EXTERN_LIB bool cuda_fast_eager_mean_f32(
    const float* x, float* out_mean, int64_t n, int dev_id);
EXTERN_LIB bool cuda_fast_eager_affine_mean_f32(
    const float* src, float* dst, float* out_mean,
    int64_t n, float a, float b, int mode, int dev_id);
