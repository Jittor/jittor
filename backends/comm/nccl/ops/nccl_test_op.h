// ***************************************************************
// Copyright (c) 2023 Jittor.
// All Rights Reserved. 
// Maintainers:
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct NcclTestOp : Op {
    Var* output;
    string cmd;

    NcclTestOp(string cmd);
    
    const char* name() const override { return "nccl_test"; }
    bool is_collective() const override { return true; }
    DECLARE_jit_run;
};

} // jittor