// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA extended unary math & activation op
// (FP32 / FP16 / BF16, zero JIT, exact FP32-opmath grad()).
struct FastUnaryExtOp : Op {
    static constexpr bool accepts_storage_strides = true;
    JT_DECLARE_NODE_POOL()
    Var* x;
    Var* out;
    int op_code;
    float p0;
    float p1;
    int flags_arg;

    FastUnaryExtOp(Var* x, int op_code, float64 p0=0.0, float64 p1=0.0, int flags_arg=0);

    const char* name() const override { return "fast_unary_ext"; }
    string grad_fn_name() const override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
