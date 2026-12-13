// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"
#include "core/var.h"

namespace jittor {

// Native fused Residual Add + LayerNorm:
//   x_out = a + b
//   y     = LayerNorm(x_out, weight, bias, eps)
// Emits (y, x_out) in inference and (y, x_out, mean, rstd) in training.
// Its `grads()` receives BOTH dL/dy and dL/dx_out simultaneously so the
// residual skip gradient is fused into a single `MappedLayerNormBwdOp`.
struct MappedAddLayerNormOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* a, * b, * weight, * bias, * y, * x_out, * mean, * rstd;
    NanoVector normalized_shape;
    NanoVector reduced_shape;
    double eps;

    // @attrs(multiple_outputs)
    MappedAddLayerNormOp(Var* a, Var* b, Var* weight, Var* bias, NanoVector normalized_shape, double eps=1e-5);

    const char* name() const override { return "mapped_add_layer_norm"; }
    void grads(Var** douts, VarPtr* dins) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
