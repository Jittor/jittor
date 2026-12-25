// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Precompiled CUDA Softmax / LogSoftmax backward op (FP32/FP16/BF16),
// with full 2nd-order grad() support for create_graph=True.
struct FastSoftmaxBwdOp : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* y;
    Var* dy;
    Var* out;
    int dim;
    bool is_log;

    FastSoftmaxBwdOp(Var* y, Var* dy, int dim=-1, bool is_log=false);

    const char* name() const override { return "fast_softmax_bwd"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
