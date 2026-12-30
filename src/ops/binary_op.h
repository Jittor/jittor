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

struct BinaryOp final : Op {
    JT_DECLARE_NODE_POOL()
    static constexpr bool accepts_storage_strides = true;
    static constexpr bool accepts_cpu_scalar_operands = true;
    Var* x, * y, * z;
    // Own the optimized forward value without replacing this op's AD inputs.
    VarPtr layout_value;
    BinaryOp(Var* x, Var* y, NanoString p);
    // A broadcasting call forwards to the binary op of the broadcast operands;
    // this builds that before any BinaryOp exists. Null otherwise.
    static VarPtr forward_before_construct(Var* x, Var* y, NanoString op);
    
    const char* name() const override { return "binary"; }
    bool saves_input_for_backward(int input_idx) const override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
    DECLARE_jit_run;
};

} // jittor
