// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastNonzeroOp : Op {
    Var* x;
    Var* out;

    FastNonzeroOp(Var* x);

    const char* name() const override { return "fast_nonzero"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
