// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA 1D vector dot product (FP32/FP16/BF16).
struct FastDotOp : Op {
    Var* a;
    Var* b;
    Var* out;

    FastDotOp(Var* a, Var* b);

    const char* name() const override { return "fast_dot"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
