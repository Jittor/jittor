// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Native accelerator Softmax along `dim` executed through the mapped backend.
struct MappedSoftmaxOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* x, * y;
    int dim;

    MappedSoftmaxOp(Var* x, int dim=-1);

    const char* name() const override { return "mapped_softmax"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
