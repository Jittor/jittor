// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct CloneOp : Op {
    static constexpr bool accepts_storage_strides = true;
    bool is_storage_view() const override { return true; }
    bool supports_eager_storage_view() const override { return !pending_dynamic_inputs; }
    bool input_layout_unresolved = false;
    bool preserve_storage_version = false;
    bool separate_history = false;
    bool guard_output_version = false;
    bool has_unresolved_storage_layout() const override {
        return needs_shape_reinfer() && input_layout_unresolved;
    }
    Var* x, * y;
    CloneOp(Var* x);
    // @pybind(None)
    CloneOp(Var* x, bool detached);
    // @pybind(None)
    CloneOp(Var* x, Var* history);
    
    const char* name() const override { return "clone"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
};

VarPtr detach(Var* x);

} // jittor
