// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Native accelerator 2-D max pooling backward.
struct MappedMaxPool2dBwdOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* dout, * x, * indices, * dx;
    NanoVector kernel_size;
    NanoVector stride;
    NanoVector padding;
    NanoVector dilation;
    bool ceil_mode;

    MappedMaxPool2dBwdOp(Var* dout, Var* x, Var* indices,
                         NanoVector kernel_size, NanoVector stride,
                         NanoVector padding, NanoVector dilation,
                         bool ceil_mode=false);

    const char* name() const override { return "mapped_max_pool2d_bwd"; }
    VarPtr grad(Var* out, Var* ddout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
