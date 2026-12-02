// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA scatter op:
// mode: 0=scatter(assign), 1=scatter_add, 2=index_add(alpha)
// When zero_base=true, `x` only provides output shape/dtype and output is zero-initialized.
struct FastScatterOp : Op {
    JT_DECLARE_NODE_POOL()
    Var* x;
    Var* idx;
    Var* src;
    Var* out;
    int dim;
    double alpha;
    int mode;
    bool zero_base;

    FastScatterOp(Var* x, Var* idx, Var* src, int dim, double alpha=1.0, int mode=0, bool zero_base=false);

    const char* name() const override { return "fast_scatter"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
