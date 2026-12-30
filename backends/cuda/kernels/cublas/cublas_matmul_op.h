// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"
#include "ops/op_register.h"
#include "core/var.h"

namespace jittor {

struct CublasMatmulOp : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* a, * b, * c;
    Var* bias;
    bool trans_a, trans_b;
    // Keep BF16 GEMM operands but expose the FP32 accumulator, allowing Linear
    // to add its bias before the single output rounding. Ordinary matmul keeps
    // its existing dtype and backward when this option is false.
    CublasMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, bool fp32_output=false);
    CublasMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, bool fp32_output, Var* bias);
    
    const char* name() const override { return "cublas_matmul"; }
    bool saves_input_for_backward(int input_idx) const override {
        auto needs_grad = [](const Var* v) {
            return v && !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
        };
        if (input_idx == 0) return needs_grad(b);
        if (input_idx == 1) return needs_grad(a);
        return false;
    }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
    DECLARE_jit_run;
};

} // jittor
