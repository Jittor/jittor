// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file LICENSE.txt, which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA indexing read op:
// mode: 0=gather(x, dim, idx), 1=index_select(x, dim, idx), 2=take(x, idx),
//       3=fancy2d(x, idx0, idx1)
struct FastGatherOp : Op {
    JT_DECLARE_NODE_POOL()
    static constexpr bool accepts_storage_strides = true;
    Var* x;
    Var* idx;
    Var* idx2;
    Var* out;
    int dim;
    int mode;
    static constexpr int strict_bounds = 16;  // Same mode bit as FastScatterOp.
    bool strict_nonneg = false;
    int64 bound_d0 = 0;
    int64 bound_d1 = 0;

    FastGatherOp(Var* x, Var* idx, int dim, int mode);
    FastGatherOp(Var* x, Var* idx0, Var* idx1);
    // Internal mode 4: checked per-dim index flattening (inputs are idx0, idx1 only; no x dependency).
    FastGatherOp(Var* idx0, Var* idx1, NanoVector dims);

    const char* name() const override { return "fast_gather"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
