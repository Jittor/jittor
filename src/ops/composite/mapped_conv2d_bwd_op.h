// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Joint native accelerator 2-D / 3-D convolution backward producing
// (grad_input, grad_weight[, grad_bias]).
struct MappedConv2dBwdOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* dout, * x, * weight, * dx, * dw, * db;
    vector<Var*> bias;
    NanoVector stride;
    NanoVector padding;
    NanoVector dilation;
    int groups;
    bool allow_reduced_precision;
    // Direct callers of the joint backward always receive the full tuple.
    bool need_input_grad = true;
    bool need_weight_grad = true;
    bool need_bias_grad = true;

    // @attrs(multiple_outputs)
    MappedConv2dBwdOp(Var* dout, Var* x, Var* weight, vector<Var*>&& bias, NanoVector stride, NanoVector padding, NanoVector dilation, int groups=1, bool allow_reduced_precision=false);

    const char* name() const override { return "mapped_conv2d_bwd"; }
    VarPtr grad(Var* out, Var* ddout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
