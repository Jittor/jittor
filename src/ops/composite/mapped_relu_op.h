// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Native accelerator ReLU executed through the mapped backend table (e.g. ACL
// aclnnRelu) without Python CodeOp assembly or DataMap overhead.
struct MappedReluOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* x, * y;

    MappedReluOp(Var* x);

    const char* name() const override { return "mapped_relu"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
