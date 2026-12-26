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
