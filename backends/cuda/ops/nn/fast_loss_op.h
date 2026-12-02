// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA pointwise loss op (FP32/FP16/BF16, exact grad()).
// loss_kind: 0=smooth_l1(beta), 1=huber(delta), 2=bce, 3=mse, 4=l1,
//            5=kl_div(log_target=0), 6=kl_div(log_target=1), 7=bce_with_logits
// red_mode:  0=none, 1=sum, 2=mean, 3=batchmean
struct FastLossOp : Op {
    JT_DECLARE_NODE_POOL()
    Var* x;
    Var* target;
    Var* out;
    int loss_kind;
    float param;
    int red_mode;

    FastLossOp(Var* x, Var* target, int loss_kind, float64 param=1.0, int red_mode=2);

    const char* name() const override { return "fast_loss"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
