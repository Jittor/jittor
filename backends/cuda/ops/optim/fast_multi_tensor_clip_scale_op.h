// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Precompiled multi-tensor in-place gradient clip-scale op (FP32/FP16/BF16/FP64).
// Scales all gradients in chunks of 64 per CUDA launch with outputs sharing
// input storage (StepCapture and CUDA Graph compatible), and GPU early-exit
// when clip_coef >= 1.0.
struct FastMultiTensorClipScaleOp : Op {
    static constexpr bool mutates_storage_inputs = true;
    vector<Var*> grads;
    Var* total_norm;
    vector<Var*> outs;
    float64 max_norm;
    float64 eps;
    bool ordered = false;

    // @attrs(multiple_outputs)
    FastMultiTensorClipScaleOp(vector<Var*>&& grads, Var* total_norm, float64 max_norm, float64 eps=1e-6);

    const char* name() const override { return "fast_multi_tensor_clip_scale"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
