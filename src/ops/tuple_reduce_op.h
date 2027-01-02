// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Generalized single-pass tuple / monoid reduction meta-operator supporting:
//   - TupleWelford (0):   (mean, var) via parallel Chan/Welford monoid
//   - TupleLogSumExp (1): (max_val, logsumexp) via online softmax monoid
//   - TupleArgMax (2):    (values, int64 indices) with first-index & NaN parity
//   - TupleArgMin (3):    (values, int64 indices) with first-index & NaN parity
struct TupleReduceOp : Op {
    Var* input;
    Var* out0;
    Var* out1;
    int mode;
    int dim;
    bool keepdims;
    bool unbiased;
    bool backward = false;
    int out_slot = 0;
    NanoVector in_shape;
    vector<Var*> saved;

    // @attrs(multiple_outputs)
    TupleReduceOp(Var* x, int mode, int dim=-1, bool keepdims=false, bool unbiased=true);

    // @pybind(None)
    TupleReduceOp(Var* dout, int mode, int out_slot, int dim, bool keepdims,
                  bool unbiased, NanoVector in_shape, vector<Var*>&& saved);

    const char* name() const override { return "tuple_reduce"; }
    bool needs_concrete_shapes_for_grad() const override { return pending_dynamic_inputs; }
    bool saves_input_for_backward(int input_idx) const override {
        return !backward && input_idx == 0 && (mode == 0 || mode == 1);
    }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
