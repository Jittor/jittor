// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Vision / pooling / padding / resize precompiled CUDA launcher declarations.
// Included by src/runtime/cuda_fast_ops.h inside
// `#if defined(IS_CUDA) && !defined(IS_COREX)` and `namespace jittor`.
#pragma once

EXTERN_LIB void cuda_fast_affine_grid_4d_t(
    const void* theta, void* out,
    int64_t N, int64_t H, int64_t W, int align_corners, int dtype_id);

EXTERN_LIB void cuda_fast_resize_bilinear_nhwc_t(
    const void* x, void* y,
    int64_t N, int64_t H, int64_t W, int64_t C, int64_t oH, int64_t oW,
    int align_corners, int tf_mode, int dtype_id);

EXTERN_LIB void cuda_fast_resize_nearest2x_nhwc_t(
    const void* x, void* y,
    int64_t N, int64_t H, int64_t W, int64_t C, int dtype_id);

EXTERN_LIB void cuda_fast_resize_bicubic_2d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW, int align_corners);
