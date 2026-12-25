// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA extended binary math op
// (Atan2, Hypot, LogAddExp; FP32/FP16/BF16, full broadcast & exact grad()).
struct FastBinaryExtOp : Op {
    JT_DECLARE_NODE_POOL()
    Var* x;
    Var* y;
    Var* out;
    int op_code;

    FastBinaryExtOp(Var* x, Var* y, int op_code);

    const char* name() const override { return "fast_binary_ext"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
