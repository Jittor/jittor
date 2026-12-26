// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastGroupNormBwdOp : Op {
    Var* dy;
    Var* x;
    Var* mean;
    Var* rstd;
    Var* weight;
    Var* bias;
    Var* dx;
    Var* dw;
    Var* db;
    int64 num_groups;
    float w_scalar;
    float b_scalar;
    int act_kind;
    bool has_w;
    bool has_b;
    bool need_dx;
    bool need_dw;
    bool need_db;

    // @attrs(multiple_outputs)
    FastGroupNormBwdOp(
        vector<Var*>&& inputs, int64 num_groups,
        bool has_w, bool has_b, float64 w_scalar, float64 b_scalar,
        int act_kind, bool need_dx, bool need_dw, bool need_db);

    const char* name() const override { return "fast_group_norm_bwd"; }
    void grads(Var** douts, VarPtr* dins) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
