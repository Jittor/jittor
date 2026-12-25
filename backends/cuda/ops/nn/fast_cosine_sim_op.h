// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA cosine_similarity (FP32/FP16/BF16, exact grad()).
struct FastCosineSimOp : Op {
    Var* x1;
    Var* x2;
    Var* out;
    int dim;
    float eps;

    FastCosineSimOp(Var* x1, Var* x2, int dim=1, float64 eps=1e-8);

    const char* name() const override { return "fast_cosine_sim"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
