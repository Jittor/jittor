// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastAffineGridOp : Op {
    Var* theta;
    Var* out;
    int64 H;
    int64 W;
    bool align_corners;

    FastAffineGridOp(Var* theta, int64 H, int64 W, bool align_corners=false);

    const char* name() const override { return "fast_affine_grid"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
