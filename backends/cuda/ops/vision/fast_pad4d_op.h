// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA pad op for 3D (N,C,L), 4D (N,C,H,W), and 5D (N,C,D,H,W).
// mode: 0=constant, 1=replicate, 2=reflect, 3=circular
struct FastPad4dOp : Op {
    Var* x;
    Var* out;
    int64 pl, pr, pt, pb, pd0, pd1;
    int mode;
    double fill_val;

    FastPad4dOp(Var* x, int64 pl, int64 pr, int64 pt, int64 pb, int mode=0, double fill_val=0.0, int64 pd0=0, int64 pd1=0);

    const char* name() const override { return "fast_pad4d"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
