// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "codegen/opt/pass/pass.h"

namespace jittor {

struct LoopVarAnalyzePass : Pass {
    // total number of loop ranges
    int number_of_ranges;
    // Set when a ReduceOp in this FusedOp feeds an in-kernel epilogue op.
    bool has_reduce_epilogue = false;
    uint32 reduce_epilogue_mask = 0;
    vector<int> reduce_epilogue_op_ids;
    vector<char> reduce_epilogue_post_ops;

    LoopVarAnalyzePass() : Pass("loop_var_analyze"), number_of_ranges(0)  {
        reads = {kir::rvalue, kir::lvalue, kir::code};
        writes = {};
    };
    void run() override;
};

} // jittor
