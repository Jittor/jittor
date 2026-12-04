// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA last-dim extended reduction/normalization op
// (FP32/FP16/BF16, exact FP32-opmath grad()).
// kind: 0=var(param=correction), 1=std(param=correction),
//       2=norm_p2, 3=logsumexp, 4=normalize_p2(param=eps)
struct FastReduceExtOp : Op {
    JT_DECLARE_NODE_POOL()
    Var* x;
    Var* out;
    int kind;
    float param;
    bool keepdims;

    FastReduceExtOp(Var* x, int kind, float64 param=0.0, bool keepdims=false);

    const char* name() const override { return "fast_reduce_ext"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
