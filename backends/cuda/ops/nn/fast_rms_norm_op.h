// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Precompiled zero-JIT CUDA RMSNorm over the last axis for inference
// (supports float32, float16, bfloat16).
struct FastRmsNormOp : Op {
    JT_DECLARE_NODE_POOL()
    static constexpr bool accepts_storage_strides = true;
    Var* x;
    Var* weight;
    Var* out;
    float eps;
    bool round_before_weight;

    FastRmsNormOp(Var* x, Var* weight, float64 eps=1e-6);
    FastRmsNormOp(Var* x, Var* weight, float64 eps, bool round_before_weight);

    const char* name() const override { return "fast_rms_norm"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
