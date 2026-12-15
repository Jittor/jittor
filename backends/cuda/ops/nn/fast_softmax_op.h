// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA last-dim Softmax / LogSoftmax (FP32/FP16/BF16).
// Forward uses 128-bit vectorized warp/block CUDA kernel; grad() uses
// precompiled FastSoftmaxBwdOp (which itself supports 2nd-order grad()).
struct FastSoftmaxOp : Op {
    JT_DECLARE_NODE_POOL()
    static constexpr bool accepts_storage_strides = true;
    Var* x;
    Var* out;
    int dim;
    bool is_log;

    FastSoftmaxOp(Var* x, int dim=-1, bool is_log=false);

    const char* name() const override { return "fast_softmax"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
