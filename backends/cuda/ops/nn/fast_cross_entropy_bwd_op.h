// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// 1-pass fused CUDA backward for FastCrossEntropyOp. Reads x and the [3*N + 1]
// saved buffer directly to produce dx without materializing (N, C) log_softmax
// or d_log_p buffers. Supports 2nd-order differentiation via grad().
struct FastCrossEntropyBwdOp : Op {
    Var* x;
    Var* target;
    Var* saved;
    Var* dout;
    Var* dx;
    int red_mode;

    FastCrossEntropyBwdOp(Var* x, Var* target, Var* saved, Var* dout, int red_mode=2);

    const char* name() const override { return "fast_cross_entropy_bwd"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
