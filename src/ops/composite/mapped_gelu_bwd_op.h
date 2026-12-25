// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Native accelerator GELU backward (exact or tanh approximation).
struct MappedGeluBwdOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* dout, * x, * dx;
    bool tanh_approx;

    MappedGeluBwdOp(Var* dout, Var* x, bool tanh_approx=false);

    const char* name() const override { return "mapped_gelu_bwd"; }
    VarPtr grad(Var* out, Var* ddout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
