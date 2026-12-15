// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Native accelerator LayerNorm backward with optional fused residual skip
// gradient (`dsum`), producing (dx [+ dsum], dweight, dbias).
struct MappedLayerNormBwdOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* dout, * x, * mean, * rstd, * weight, * bias, * dx, * dweight, * dbias;
    vector<Var*> dsum;
    NanoVector normalized_shape;
    double eps;

    // @attrs(multiple_outputs)
    MappedLayerNormBwdOp(Var* dout, Var* x, Var* mean, Var* rstd, Var* weight, Var* bias, vector<Var*>&& dsum, NanoVector normalized_shape, double eps=1e-5);

    const char* name() const override { return "mapped_layer_norm_bwd"; }
    VarPtr grad(Var* out, Var* ddout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
