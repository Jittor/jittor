// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastSearchsortedOp : Op {
    Var* sorted;
    Var* values;
    Var* out;
    bool right;
    bool out_i32;

    FastSearchsortedOp(Var* sorted, Var* values, bool right=false, bool out_i32=false);

    const char* name() const override { return "fast_searchsorted"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
