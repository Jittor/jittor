// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA cumsum / cumprod along any dim (FP32/FP16/BF16).
// cumsum grad uses reverse FastScanOp; cumprod grad uses zero-safe O(D)
// FastCumprodBwdOp.
struct FastScanOp : Op {
    Var* x;
    Var* out;
    int dim;
    bool is_prod;

    FastScanOp(Var* x, int dim=-1, bool is_prod=false);

    const char* name() const override { return "fast_scan"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
