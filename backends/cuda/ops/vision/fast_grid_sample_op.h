// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// mode: 0=bilinear, 1=nearest
// padding_mode: 0=zeros, 1=border, 2=reflection
struct FastGridSampleOp : Op {
    Var* x;
    Var* grid;
    Var* out;
    int mode;
    int padding_mode;
    bool align_corners;

    FastGridSampleOp(Var* x, Var* grid, int mode=0, int padding_mode=0, bool align_corners=false);

    const char* name() const override { return "fast_grid_sample"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
