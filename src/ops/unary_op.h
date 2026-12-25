// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"


namespace jittor {

struct UnaryOp final : Op {
    JT_DECLARE_NODE_POOL()
    static constexpr bool accepts_storage_strides = true;
    Var* x, * y;
    VarPtr layout_value;
    bool fast_cpu_bf16_to_fp32 = false;
    // @pybind(unary,cast)
    UnaryOp(Var* x, NanoString op);
    // A cast to the dtype `x` already has is `x` itself: the constructor
    // forwards it. Answered before an op is built (see var.h), because that
    // cast is everywhere -- `.bool()` after a logical reduce, `.float32()` on a
    // float32 -- and building an op only to discard it cost as much as a real
    // one.
    static VarPtr forward_before_construct(Var* x, NanoString op);
    
    const char* name() const override { return "unary"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
    DECLARE_jit_run;
};

} // jittor
