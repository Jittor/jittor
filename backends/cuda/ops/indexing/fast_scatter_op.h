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
// mode: 0=scatter(assign), 1=scatter_add, 2=index_add(alpha), 3=scatter_scalar(assign), 4=scatter_scalar_add
// The 2-input overload (`idx`, `src`, `out_shape`) zero-initializes the output
// without keeping a data dependency on a forward base tensor whose storage may
// already have been released.
struct FastScatterOp : Op {
    JT_DECLARE_NODE_POOL()
    static constexpr bool accepts_storage_strides = true;
    Var* x;
    Var* idx;
    Var* src;
    Var* out;
    NanoVector out_shape;
    int dim;
    double alpha;
    int mode;
    bool zero_base;
    bool in_place = false;
    bool ordered = false;
    bool version_recorded = false;
    static constexpr int strict_bounds = 16;
    bool strict_nonneg = false;
    static bool standalone_target(Var* x);

    FastScatterOp(Var* x, Var* idx, Var* src, int dim, double alpha=1.0, int mode=0, bool zero_base=false);
    FastScatterOp(Var* x, Var* idx, Var* src, int dim, double alpha, int mode, bool zero_base, bool in_place, bool version_recorded=false);
    FastScatterOp(Var* idx, Var* src, NanoVector out_shape, int dim, double alpha=1.0, int mode=1);
    FastScatterOp(Var* x, Var* idx, int dim, double alpha, int mode, bool zero_base=false);

    const char* name() const override { return "fast_scatter"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
