// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastPad4dBwdOp : Op {
    Var* dy;
    Var* dx;
    int64 D, H, W;
    int64 pl, pr, pt, pb, pd0, pd1;
    int mode;

    FastPad4dBwdOp(Var* dy, int64 H, int64 W, int64 pl, int64 pr, int64 pt, int64 pb, int mode, int64 D=0, int64 pd0=0, int64 pd1=0);

    const char* name() const override { return "fast_pad4d_bwd"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
