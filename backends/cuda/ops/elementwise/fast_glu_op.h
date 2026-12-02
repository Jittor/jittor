// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA GLU (FP32/FP16/BF16, exact FP32-opmath grad()).
struct FastGluOp : Op {
    Var* x;
    Var* out;
    int dim;

    FastGluOp(Var* x, int dim=-1);

    const char* name() const override { return "fast_glu"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
