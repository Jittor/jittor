// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastMaskedSelectOp : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* x;
    Var* mask;
    Var* out;
    int64_t row_bcast_len = 0;

    FastMaskedSelectOp(Var* x, Var* mask);

    const char* name() const override { return "fast_masked_select"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
