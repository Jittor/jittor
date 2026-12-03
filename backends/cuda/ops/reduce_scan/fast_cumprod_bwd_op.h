// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Zero-safe O(D) exact CUDA cumprod backward op (FP32/FP16/BF16).
struct FastCumprodBwdOp : Op {
    Var* x;
    Var* dy;
    Var* out;
    int dim;

    FastCumprodBwdOp(Var* x, Var* dy, int dim=-1);

    const char* name() const override { return "fast_cumprod_bwd"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
