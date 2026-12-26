// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastGroupNormOp : Op {
    Var* x;
    Var* weight;
    Var* bias;
    Var* y;
    Var* mean;
    Var* rstd;
    int64 num_groups;
    float eps;
    float w_scalar;
    float b_scalar;
    int act_kind;
    bool has_w;
    bool has_b;
    bool need_saved;

    // @attrs(multiple_outputs)
    FastGroupNormOp(
        vector<Var*>&& inputs, int64 num_groups, float64 eps,
        bool has_w, bool has_b, float64 w_scalar, float64 b_scalar, int act_kind=0);

    const char* name() const override { return "fast_group_norm"; }
    void grads(Var** douts, VarPtr* dins) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
