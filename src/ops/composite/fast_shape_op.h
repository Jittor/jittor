// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA shape/structure op:
// mode: 0=flip_1d(x, dim), 1=roll_1d(x, dim, shift), 2=triu(x, diag),
//       3=tril(x, diag), 4=trace(x), 5=diag_1d_to_2d(x, diag), 6=diagonal_last2(x, offset)
struct FastShapeOp : Op {
    Var* x;
    Var* out;
    int param0;
    int64 param1;
    int mode;

    FastShapeOp(Var* x, int param0, int64 param1, int mode);

    const char* name() const override { return "fast_shape"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
