// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Native accelerator 2-D max pooling producing (y[, indices]) with native
// backward (`MappedMaxPool2dBwdOp`) via `OpFlags::_grads`.
struct MappedMaxPool2dOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* x, * y, * indices;
    NanoVector kernel_size;
    NanoVector stride;
    NanoVector padding;
    NanoVector dilation;
    bool ceil_mode;
    bool return_indices;

    // @attrs(multiple_outputs)
    MappedMaxPool2dOp(Var* x, NanoVector kernel_size, NanoVector stride,
                      NanoVector padding, NanoVector dilation,
                      bool ceil_mode=false, bool return_indices=false);

    const char* name() const override { return "mapped_max_pool2d"; }
    void grads(Var** douts, VarPtr* dins) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
