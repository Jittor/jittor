// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file LICENSE.txt, which is part of this source code package.
// ***************************************************************
// Indexing and shape precompiled CUDA launcher declarations.
// Included by src/runtime/cuda_fast_ops.h inside
// `#if defined(IS_CUDA) && !defined(IS_COREX)` and `namespace jittor`.
#pragma once

EXTERN_LIB void cuda_fast_gather_fancy2d(
    const void* x, const void* idx0, const void* idx1, void* out,
    int64_t d0, int64_t d1, int64_t n_idx, int64_t inner,
    int idx0_is_i64, int idx1_is_i64, int elem_bytes, IndexFault* fault = nullptr);

EXTERN_LIB void cuda_fast_flatten_fancy2d_idx(
    const void* idx0, const void* idx1, int64_t* out_flat,
    int64_t dim0, int64_t dim1, int64_t n_idx,
    int idx0_is_i64, int idx1_is_i64, IndexFault* fault
);
