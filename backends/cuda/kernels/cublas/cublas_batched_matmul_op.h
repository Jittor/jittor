// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Meng-Hao Guo <guomenghao1997@gmail.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************


// cublas_batched_matmul_op.h
#pragma once
#include "core/op.h"
#include "ops/op_register.h"
#include "core/var.h"

namespace jittor {

struct CublasBatchedMatmulOp : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* a, * b, * c;
    bool trans_a, trans_b;
    float alpha;
    bool sequence_major_output;
    // Preserve the four-argument typed registration with unit scaling.
    CublasBatchedMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b);
    CublasBatchedMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, float alpha);
    CublasBatchedMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, float alpha,
                         bool sequence_major_output);

    const char* name() const override { return "cublas_batched_matmul"; }
    bool is_plain_batched_matmul() const override {
        return !trans_a && !trans_b && alpha == 1.0f;
    }
    void infer_shape() override;
    bool saves_input_for_backward(int input_idx) const override {
        auto needs_grad = [](const Var* v) {
            return v && !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
        };
        if (input_idx == 0) return needs_grad(b);
        if (input_idx == 1) return needs_grad(a);
        return false;
    }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void run() override;
    DECLARE_jit_run;
};

} // jittor
