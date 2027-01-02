// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "core/var_holder.h"
#include "runtime/backend.h"

namespace jittor {

bool try_ordered_unaliased_var_writeback(VarHolder* target, VarHolder* val_holder, BackendId accel);
bool try_defer_unaliased_var_inplace(VarHolder* target, VarHolder* replacement,
                                     BackendId accel, bool fresh_result);
VarHolder* diagonal_strided_holder(VarHolder* input, int64 offset, int64 dim1, int64 dim2,
                                   int64& out_start);
VarHolder* compose_transpose_holder(VarHolder* holder, NanoVector axes);

} // namespace jittor
