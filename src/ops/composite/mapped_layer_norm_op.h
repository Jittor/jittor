// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"
#include "core/var.h"

namespace jittor {

// Native accelerator LayerNorm executed through the mapped backend table
// (AscendC vectorized FP32 fast path or ACLNN fallback), with joint backward
// (`MappedLayerNormBwdOp`) via `OpFlags::_grads`.
struct MappedLayerNormOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* x, * weight, * bias, * y, * mean, * rstd;
    NanoVector normalized_shape;
    NanoVector reduced_shape;
    double eps;

    // @attrs(multiple_outputs)
    MappedLayerNormOp(Var* x, Var* weight, Var* bias, NanoVector normalized_shape, double eps=1e-5);

    const char* name() const override { return "mapped_layer_norm"; }
    void grads(Var** douts, VarPtr* dins) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
