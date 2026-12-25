// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Native accelerator GELU (exact or tanh approximation) via mapped backend.
struct MappedGeluOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* x, * y;
    bool tanh_approx;

    MappedGeluOp(Var* x, bool tanh_approx=false);

    const char* name() const override { return "mapped_gelu"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
