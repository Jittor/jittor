// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable fused online CUDA 2D CrossEntropy loss (FP32 / FP16 / BF16).
// Saves only a [3*N + 1] float32 side buffer (row_max, row_logsum, row_weight, total_weight)
// instead of materializing an (N, C) log_softmax tensor.
struct FastCrossEntropyOp : Op {
    Var* x;
    Var* target;
    Var* weight;
    Var* out;
    Var* saved;
    int64 ignore_idx;
    bool has_ignore;
    int red_mode;
    bool out_f32;
    bool need_saved;

    // @attrs(multiple_outputs)
    FastCrossEntropyOp(Var* x, Var* target, bool has_ignore=true, int64 ignore_idx=-100, int red_mode=2, bool out_f32=false);
    // @attrs(multiple_outputs)
    FastCrossEntropyOp(Var* x, Var* target, Var* weight, bool has_ignore=true, int64 ignore_idx=-100, int red_mode=2, bool out_f32=false);

    const char* name() const override { return "fast_cross_entropy"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
