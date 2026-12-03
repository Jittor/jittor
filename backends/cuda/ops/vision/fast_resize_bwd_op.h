// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastResizeBwdOp : Op {
    Var* dy;
    Var* dx;
    int64 H;
    int64 W;
    int mode;
    bool align_corners;
    bool tf_mode;

    FastResizeBwdOp(Var* dy, int64 H, int64 W, int mode, bool align_corners, bool tf_mode);

    const char* name() const override { return "fast_resize_bwd"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
