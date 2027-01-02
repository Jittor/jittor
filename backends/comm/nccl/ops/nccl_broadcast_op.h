// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.  
//     Guoye Yang <498731903@qq.com>. 
//     Dun Liang <randonlang@gmail.com>. 
// All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct NcclBroadcastOp : Op {
    Var* x, * y;
    int root;
    int group_id;

    NcclBroadcastOp(Var* x, int root=0, int group_id=0);
    void infer_shape() override;
    
    const char* name() const override { return "nccl_broadcast"; }
    bool is_collective() const override { return true; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    DECLARE_jit_run;
};

} // jittor
