// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include "core/var.h"
#include "runtime/cuda_fast_ops.h"

namespace jittor {

// Coalesce a strided tensor's non-unit dimensions into a flat FastStridedLayout
// for element-wise linear indexing (e.g. take, strided->contiguous base copy).
// Returns false if any stride is negative or coalesced rank exceeds kFastOpMaxDims.
static inline bool build_flat_strided_layout(const Var* v, FastStridedLayout& layout) {
    layout.ndim = 0;
    int ndim = static_cast<int>(v->shape.size());
    for (int i = 0; i < ndim; ++i) {
        int64_t sz = v->shape[i];
        if (sz == 1) continue;
        int64_t st = v->storage_stride(i);
        if (st < 0) return false;
        if (layout.ndim > 0) {
            int prev = layout.ndim - 1;
            if (layout.stride[prev] == st * sz) {
                layout.shape[prev] *= sz;
                layout.stride[prev] = st;
                continue;
            }
        }
        if (layout.ndim >= kFastOpMaxDims) return false;
        layout.shape[layout.ndim] = sz;
        layout.stride[layout.ndim] = st;
        layout.ndim++;
    }
    return true;
}

} // namespace jittor
