// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Precompiled multi-tensor CUDA L1, L2, or infinity norm op (FP32/FP16/BF16/FP64).
// Eliminates the full-model jt.concat allocation and per-tensor launches in clip_grad_norm_.
struct FastMultiTensorL2NormOp : Op {
    vector<Var*> tensors;
    Var* out;
    bool out_is_f64;
    bool take_sqrt;
    float64 order;

    FastMultiTensorL2NormOp(vector<Var*>&& tensors, bool out_is_f64=false, bool take_sqrt=true, float64 order=2.0);

    const char* name() const override { return "fast_multi_tensor_l2_norm"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
