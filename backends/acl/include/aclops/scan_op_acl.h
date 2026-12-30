// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <string>

namespace jittor {

struct Op;
struct Var;

std::string acl_scan_unsupported_reason(Op *op);
void exec_acl_scan(Op *op);

// Native Ascend C AIV unary scan (Add/Mul/Max/Min, fp32/fp16/bf16).
// Returns false when the request should fall back to CANN (e.g. int32/int64).
bool acl_ascendc_unary_scan_run(
    Var *x, int dim, int kind, bool reverse, bool exclusive, Var *out);

// Native Ascend C AIV cummax/cummin returning (values, int64 indices) with
// PyTorch latest-tie, latest-NaN, and winning-operand signed-zero semantics.
// Returns false when unsupported (e.g. int32/int64) so caller uses CANN.
bool acl_ascendc_cumminmax_run(
    Var *x, int dim, bool is_min, Var *vals, Var *idxs);

} // namespace jittor
