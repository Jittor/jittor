// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA pairwise linalg op:
// mode: 0=outer(1D, 1D), 1=kron_2d(2D, 2D), 2=mv(2D, 1D), 3=cross(ND, ND, dim)
struct FastLinalgPairOp : Op {
    Var* a;
    Var* b;
    Var* out;
    int dim;
    int mode;

    FastLinalgPairOp(Var* a, Var* b, int dim, int mode);

    const char* name() const override { return "fast_linalg_pair"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
