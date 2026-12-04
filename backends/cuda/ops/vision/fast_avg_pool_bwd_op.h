// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastAvgPoolBwdOp : Op {
    Var* dy;
    Var* dx;
    NanoVector kernel;
    NanoVector stride;
    NanoVector padding;
    NanoVector in_spatial;
    bool count_include_pad;
    int mode;

    FastAvgPoolBwdOp(Var* dy, NanoVector kernel, NanoVector stride, NanoVector padding, NanoVector in_spatial, bool count_include_pad, int mode);

    const char* name() const override { return "fast_avg_pool_bwd"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
