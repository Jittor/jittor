// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guowei Yang <471184555@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "runtime/backend.h"

namespace jittor {

struct PlanScratch;

// Predicates shared by Stage 3e (`fuse_reduce_epilogue`) in `count_fuse` and
// the execution-plan cache in `exec_plan.cc`.
bool reduce_epilogue_eligible(Op* op, BackendId backend) noexcept;
bool reduce_epilogue_consumer_allowed(Op* op) noexcept;

// `scratch`, when given, holds the working vectors between batches (see
// `PlanScratch`); without it they are allocated for this call.
void count_fuse(int64_t tt, int start_var_num, const vector<Op*>& ops, const vector<Var*>& vars, vector<int> &father, vector<int> &var_fused, PlanScratch* scratch = nullptr);

} // jittor
