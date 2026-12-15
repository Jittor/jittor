// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Native accelerator ReLU backward: dx = (x > 0) ? dout : 0.
struct MappedReluBwdOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* dout, * x, * dx;

    MappedReluBwdOp(Var* dout, Var* x);

    const char* name() const override { return "mapped_relu_bwd"; }
    VarPtr grad(Var* out, Var* ddout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
