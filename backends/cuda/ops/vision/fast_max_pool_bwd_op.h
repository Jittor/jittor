// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastMaxPoolBwdOp : Op {
    Var* dy;
    Var* idxs;
    Var* dx;
    NanoVector in_shape;

    FastMaxPoolBwdOp(Var* dy, Var* idxs, NanoVector in_shape);

    const char* name() const override { return "fast_max_pool_bwd"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
