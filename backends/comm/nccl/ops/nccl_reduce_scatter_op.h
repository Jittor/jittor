// ***************************************************************
// Copyright (c) 2026 Jittor.
// All Rights Reserved.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct NcclReduceScatterOp : Op {
    Var* x, * y;
    int group_id;

    NcclReduceScatterOp(Var* x, int group_id=0);
    void infer_shape() override;

    const char* name() const override { return "nccl_reduce_scatter"; }
    bool is_collective() const override { return true; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    DECLARE_jit_run;
};

} // jittor
