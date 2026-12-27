// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include "core/var.h"
#include "core/op.h"
#include "core/var_holder.h"

namespace jittor {

// @pyjt(number_of_hold_vars)
inline static uint64 get_number_of_hold_vars() {
    return runtime_holder_state().holders().size();
}

// @pyjt(number_of_lived_vars)
inline static int64 get_number_of_lived_vars() {
    return Var::number_of_lived_vars;
}

// @pyjt(number_of_lived_ops)
inline static int64 get_number_of_lived_ops() {
    return Op::number_of_lived_ops;
}

// @pyjt(print_trace)
inline static void __print_trace() {
    print_trace();
}

// @pyjt(grad)
vector<VarHolder*> _grad(VarHolder* loss, const vector<VarHolder*>& targets, bool retain_graph=true);

// @pyjt(grad_optional)
vector<Maybe<VarHolder>> _grad_optional(
    VarHolder* loss,
    const vector<VarHolder*>& targets,
    bool retain_graph=true,
    bool preserve_hook_results=false
);

} // jittor
