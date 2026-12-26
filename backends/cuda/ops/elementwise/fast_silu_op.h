// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

EXTERN_LIB void cuda_fast_silu_grad(
    const void* x, const void* dout, const void* y, void* out,
    int64_t n, int dtype_id, int dout_dtype_id, int mode
);

// Precompiled zero-JIT CUDA SiLU (and optional fused silu(x) * y SwiGLU)
// forward and vectorized backward with FP32 opmath for float32/float16/bfloat16.
struct FastSiluOp : Op {
    JT_DECLARE_NODE_POOL()
    Var* x;
    Var* y;
    Var* dout;
    Var* out;
    int bwd_mode;

    FastSiluOp(Var* x);
    FastSiluOp(Var* x, Var* y);
    FastSiluOp(Var* x, Var* dout, int bwd_mode);
    FastSiluOp(Var* x, Var* dout, Var* y, int bwd_mode);

    const char* name() const override { return "fast_silu"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
