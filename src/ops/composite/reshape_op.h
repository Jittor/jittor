// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

struct ReshapeOp final : Op {
    JT_DECLARE_NODE_POOL()
    static constexpr bool accepts_storage_strides = true;
    bool is_storage_view() const override { return true; }
    bool supports_eager_storage_view() const override { return !pending_dynamic_infer && !pending_dynamic_inputs; }
    Var* x, * y;
    NanoVector shape;
    bool pending_dynamic_infer = false;
    bool input_layout_unresolved = false;
    bool needs_shape_reinfer() const override { return pending_dynamic_infer || pending_dynamic_inputs; }
    bool has_unresolved_storage_layout() const override {
        return needs_shape_reinfer() && input_layout_unresolved;
    }
    bool needs_concrete_shapes_for_grad() const override {
        return pending_dynamic_infer || pending_dynamic_inputs || (x && x->has_dynamic_shape());
    }

    /**
    Returns a tensor with the same data and number of elements as input, but with the specified shape. 

    A single dimension may be -1, in which case it's inferred from the remaining dimensions and the number of elements in input.

    ----------------

    * [in] x:       the input jt.Var

    * [in] shape:   the output shape, an integer array

    ----------------

    Example-1::
        >>> a = jt.randint(0, 10, shape=(12,))
        >>> a
        jt.Var([4 0 8 4 6 3 1 8 1 1 2 2], dtype=int32)
        >>> jt.reshape(a, (3, 4))
        jt.Var([[4 0 8 4]
         [6 3 1 8]
         [1 1 2 2]], dtype=int32)
        >>> jt.reshape(a, (-1, 6))
        jt.Var([[4 0 8 4 6 3]
         [1 8 1 1 2 2]], dtype=int32)
     */
    ReshapeOp(Var* x, NanoVector shape);
    
    const char* name() const override { return "reshape"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
};
} // jittor
