// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA last-dim ordering/selection op (width <= 2048):
// mode: 0=topk, 1=kthvalue, 2=median, 3=sort, 4=argsort
struct FastOrderOp : Op {
    Var* x;
    Var* vals;
    Var* idxs;
    int64 k;
    bool largest;
    int mode;
    bool keepdim;

    // @attrs(multiple_outputs)
    FastOrderOp(Var* x, int64 k, bool largest, int mode, bool keepdim=false);

    const char* name() const override { return "fast_order"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
