// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA O(L) cummax / cummin along any dim
// (FP32/FP16/BF16, returns [values, indices], exact scatter grad()).
struct FastCumminmaxOp : Op {
    Var* x;
    Var* vals;
    Var* idxs;
    int dim;
    bool is_min;

    // @attrs(multiple_outputs)
    FastCumminmaxOp(Var* x, int dim=-1, bool is_min=false);

    const char* name() const override { return "fast_cumminmax"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
