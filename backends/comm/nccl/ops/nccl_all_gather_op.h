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

struct NcclBucketCompletion;

struct NcclAllGatherOp : Op {
    Var* x, * y;
    int group_id;
    bool defer_join;
    std::shared_ptr<NcclBucketCompletion> completion;

    NcclAllGatherOp(Var* x, int group_id=0);
    // Deferred result must be joined before being read.
    NcclAllGatherOp(Var* x, int group_id, bool defer_join);
    void infer_shape() override;
    
    const char* name() const override { return "nccl_all_gather"; }
    bool is_collective() const override { return true; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    DECLARE_jit_run;
};

} // jittor
