// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct CudnnConv3dOp : Op {
    Var* x, * w, * y;
    int strided, strideh, stridew, paddingd, paddingh, paddingw, dilationd, dilationh, dilationw, groups;
    string xformat;
    CudnnConv3dOp(Var* x, Var* w, int strided, int strideh, int stridew, int paddingd, int paddingh, int paddingw, int dilationd=1, int dilationh=1, int dilationw=1, int groups=1, string xformat="ncdhw");
    
    const char* name() const override { return "cudnn_conv3d"; }
    bool saves_input_for_backward(int input_idx) const override {
        auto needs_grad = [](const Var* v) {
            return v && !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
        };
        if (input_idx == 0) return needs_grad(w);
        if (input_idx == 1) return needs_grad(x);
        return false;
    }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
