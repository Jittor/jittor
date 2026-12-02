// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// mode: 0=bilinear, 1=nearest, 2=nearest-exact
struct FastResizeOp : Op {
    Var* x;
    Var* out;
    int64 oH;
    int64 oW;
    int mode;
    bool align_corners;
    bool tf_mode;

    FastResizeOp(Var* x, int64 oH, int64 oW, int mode=0, bool align_corners=false, bool tf_mode=false);

    const char* name() const override { return "fast_resize"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
