// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct TernaryOp : Op {
    static constexpr bool accepts_storage_strides = true;
    static constexpr bool accepts_cpu_scalar_operands = true;
    Var* cond, * x, * y, * z;
    TernaryOp(Var* cond, Var* x, Var* y);
    
    const char* name() const override { return "ternary"; }
    bool saves_input_for_backward(int input_idx) const override {
        if (input_idx != 0) return false;
        auto needs_grad = [](const Var* v) {
            return v && !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
        };
        return needs_grad(x) || needs_grad(y);
    }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
