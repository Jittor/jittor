// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA last-dim argmax/argmin/max(dim)/min(dim)
// (FP32/FP16/BF16/int32/int64, returns [values, indices], exact scatter grad()).
struct FastArgReduceOp : Op {
    Var* x;
    Var* vals;
    Var* idxs;
    bool is_min;
    bool keepdims;

    // @attrs(multiple_outputs)
    FastArgReduceOp(Var* x, bool is_min=false, bool keepdims=false);

    const char* name() const override { return "fast_arg_reduce"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
