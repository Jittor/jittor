// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastGridSampleBwdOp : Op {
    Var* x;
    Var* grid;
    Var* dy;
    Var* out;
    int mode;
    int padding_mode;
    bool align_corners;
    bool for_grid;

    FastGridSampleBwdOp(Var* x, Var* grid, Var* dy, int mode, int padding_mode, bool align_corners, bool for_grid);

    const char* name() const override { return "fast_grid_sample_bwd"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
