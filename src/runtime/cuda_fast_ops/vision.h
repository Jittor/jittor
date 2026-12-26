// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Vision / pooling / padding / resize precompiled CUDA launcher declarations.
// Included by src/runtime/cuda_fast_ops.h inside
// `#if defined(IS_CUDA) && !defined(IS_COREX)` and `namespace jittor`.
#pragma once

EXTERN_LIB void cuda_fast_pad_5d(
    const void* x, void* y,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t pl, int64_t pr, int64_t pt, int64_t pb, int64_t pd0, int64_t pd1,
    int mode, double fill_val, int dtype_id);

EXTERN_LIB void cuda_fast_pad_5d_bwd(
    const void* dy, void* dx,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t pl, int64_t pr, int64_t pt, int64_t pb, int64_t pd0, int64_t pd1,
    int mode, int dtype_id);
