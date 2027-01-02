// ***************************************************************
// Copyright (c) 2025 Jittor.
// All Rights Reserved. 
// Maintainers:
//     Jiapeng Zhang <zjp24@mails.tsinghua.edu.cn>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct HcclAllGatherOp : Op {
    static void configure_accelerator_kernel(Kernel& kernel) {
        kernel.compile = compile_registered_source;
    }
    Var* x, * y;
    int group_id;

    HcclAllGatherOp(Var* x, int group_id=0);
    void infer_shape() override;
    
    const char* name() const override { return "hccl_all_gather"; }
    bool is_collective() const override { return true; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    DECLARE_jit_run;
};

} // jittor
