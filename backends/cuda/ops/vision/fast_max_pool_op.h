// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA max pooling op (2D & 3D):
// Returns (out, idxs). When !need_indices && grad_off, idxs has shape {0} and fast 2x2s2 path runs.
struct FastMaxPoolOp : Op {
    Var* x;
    Var* out;
    Var* idxs;
    NanoVector kernel;
    NanoVector stride;
    NanoVector padding;
    NanoVector out_spatial;
    bool need_indices;
    bool is_3d;
    bool compute_indices;

    // @attrs(multiple_outputs)
    FastMaxPoolOp(Var* x, NanoVector kernel, NanoVector stride, NanoVector padding, NanoVector out_spatial, bool need_indices=false, bool is_3d=false);

    const char* name() const override { return "fast_max_pool"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
