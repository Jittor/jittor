// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA 2D NLL loss (FP32 / FP16 / BF16) with
// device-side IndexFault bounds checking and exact scatter grad().
struct FastNllLossOp : Op {
    Var* x;
    Var* target;
    Var* weight;
    Var* out;
    int64 ignore_idx;
    int red_mode;

    FastNllLossOp(Var* x, Var* target, int64 ignore_idx=-100, int red_mode=2);
    FastNllLossOp(Var* x, Var* target, Var* weight, int64 ignore_idx=-100, int red_mode=2);

    const char* name() const override { return "fast_nll_loss"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
