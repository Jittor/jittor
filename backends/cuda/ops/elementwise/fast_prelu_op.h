// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA PReLU (FP32/FP16/BF16, exact FP32-opmath grad()).
struct FastPreluOp : Op {
    Var* x;
    Var* weight;
    Var* out;

    FastPreluOp(Var* x, Var* weight);

    const char* name() const override { return "fast_prelu"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
