// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified CUDA count_nonzero (all dtypes -> int64, dim=-1000 for full tensor).
struct FastCountNonzeroOp : Op {
    Var* x;
    Var* out;
    int dim;

    FastCountNonzeroOp(Var* x, int dim=-1000);

    const char* name() const override { return "fast_count_nonzero"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
