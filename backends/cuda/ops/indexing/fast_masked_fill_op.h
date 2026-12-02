// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastMaskedFillOp : Op {
    Var* x;
    Var* mask;
    Var* out;
    double fill_val;

    FastMaskedFillOp(Var* x, Var* mask, double fill_val);

    const char* name() const override { return "fast_masked_fill"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
