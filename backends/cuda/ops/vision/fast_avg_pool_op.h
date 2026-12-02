// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA avg pooling op:
// mode: 0=avg_pool2d (4D), 1=avg_pool3d (5D), 2=adaptive_avg_pool2d (4D)
struct FastAvgPoolOp : Op {
    Var* x;
    Var* out;
    NanoVector kernel;
    NanoVector stride;
    NanoVector padding;
    NanoVector out_spatial;
    bool count_include_pad;
    int mode;

    FastAvgPoolOp(Var* x, NanoVector kernel, NanoVector stride, NanoVector padding, NanoVector out_spatial, bool count_include_pad, int mode);

    const char* name() const override { return "fast_avg_pool"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
