// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Precompiled zero-JIT CUDA LayerNorm over the last axis for inference
// (supports float32, float16, bfloat16, with optional weight and bias).
struct FastLayerNormOp : Op {
    JT_DECLARE_NODE_POOL()
    static constexpr bool accepts_storage_strides = true;
    Var* x;
    Var* weight;
    Var* bias;
    Var* out;
    float eps;

    FastLayerNormOp(Var* x, float64 eps=1e-5);
    FastLayerNormOp(Var* x, Var* weight, float64 eps=1e-5);
    FastLayerNormOp(Var* x, Var* weight, Var* bias, float64 eps=1e-5);

    const char* name() const override { return "fast_layer_norm"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
