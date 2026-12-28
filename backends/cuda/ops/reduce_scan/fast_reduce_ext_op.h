// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Unified differentiable CUDA last-dim reduction/normalization op.
// kind:
//   0 = var(param=correction)      [fp32/fp16/bf16]
//   1 = std(param=correction)      [fp32/fp16/bf16]
//   2 = norm_p2                    [fp32/fp16/bf16]
//   3 = logsumexp                  [fp32/fp16/bf16]
//   4 = normalize_p2(param=eps)    [fp32/fp16/bf16]
//   5 = prod(param>0.5=>i32->i64)  [fp32/fp16/bf16/int32/int64]
//   6 = sum(param>0.5=>i32->i64)   [fp32/fp16/bf16/int32/int64]
//   7 = mean                       [fp32/fp16/bf16]
//   8 = amax                       [fp32/fp16/bf16/int32/int64]
//   9 = amin                       [fp32/fp16/bf16/int32/int64]
//  10 = any                        [fp32/fp16/bf16/int32/int64/bool -> bool]
//  11 = all                        [fp32/fp16/bf16/int32/int64/bool -> bool]
struct FastReduceExtOp : Op {
    JT_DECLARE_NODE_POOL()
    Var* x;
    Var* out;
    int kind;
    double param;
    bool keepdims;

    FastReduceExtOp(Var* x, int kind, float64 param=0.0, bool keepdims=false);

    const char* name() const override { return "fast_reduce_ext"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
