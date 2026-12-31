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

EXTERN_LIB void cuda_fast_swiglu_grad(
    const void* x, const void* y, const void* dout, void* dx, void* dy,
    int64_t n, int dtype_id);

// Precompiled zero-JIT CUDA SiLU (and optional fused silu(x) * y SwiGLU)
// forward and vectorized backward with FP32 opmath for float32/float16/bfloat16.
struct FastSiluOp : Op {
    JT_DECLARE_NODE_POOL()
    Var* x;
    Var* y;
    Var* dout;
    Var* out;
    Var* dy;
    int bwd_mode;
    bool reversed = false;
    static constexpr int kDualGrad = 5;
    static constexpr int kSiluEdge = 6;
    static constexpr int kMaterializeSilu = 7;

    FastSiluOp(Var* x);
    FastSiluOp(Var* x, Var* y);
    FastSiluOp(Var* x, Var* dout, int bwd_mode);
    FastSiluOp(Var* x, Var* dout, Var* y, int bwd_mode);

    // Internal SiLU edge and its consuming Mul, in the original input order.
    // @pybind(None)
    FastSiluOp(Var* x, int mode);
    // @pybind(None)
    FastSiluOp(Var* left, Var* right, bool reversed);

    // @pybind(None)
    // @attrs(multiple_outputs)
    FastSiluOp(Var* x, Var* y, Var* dout);

    const char* name() const override { return "fast_silu"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void grads(Var** douts, VarPtr* dins) override;
    bool saves_input_for_backward(int index) const override;
    bool is_storage_view() const override { return bwd_mode == kSiluEdge; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
