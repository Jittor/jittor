// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"


namespace jittor {

struct ReindexReduceOp : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* y, * x;
    NanoVector shape;
    vector<string> indexes;
    vector<string> overflow_conditions;
    vector<Var*> extras;
    bool wrap_neg = false;
    bool check_bounds = false;
    vector<int64> params;
    /**
    Reindex Reduce Operator is a many-to-one map operator.
    It performs equivalent Python-pseudo implementation below::

        # input is y, output is x
        n = len(y.shape)-1
        m = len(shape)-1
        k = len(overflow_conditions)-1
        x = np.zeros(shape, y.dtype)
        x[:] = initial_value(op)
        for i0 in range(y.shape[0]): # 1-st loop
            for i1 in range(y.shape[1]): # 2-nd loop
                ...... # many loops
                for in in range(y.shape[n]) # n+1 -th loop
                    # indexes[i] is a c++ style integer expression consisting of i0,i1,...,in
                    xi0,xi1,...,xim = indexes[0],indexes[1],...,indexes[m]
                    if not is_overflow(xi0,xi1,...,xim):
                        x[xi0,xi1,...,xim] = op(x[xi0,xi1,...,xim], y[i0,i1,...,in])

        # is_overflow is defined as following
        def is_overflow(xi0,xi1,...,xim):
            return (
                xi0 < 0 || xi0 >= shape[0] ||
                xi1 < 0 || xi1 >= shape[1] ||
                ......
                xim < 0 || xim >= shape[m] ||

                # overflow_conditions[i] is a c++ style boolean expression consisting of i0,i1,...,in
                overflow_conditions[0] ||
                overflow_conditions[1] ||
                ......
                overflow_conditions[k]
            )

    * [in] y:   A input jittor Var
    
    * [in] op:  a string represent the reduce operation type
    
    * [in] shape:   the output shape, a integer array
    
    * [in] indexes: array of c++ style integer expression, its length should be the same with length of output shape, some buildin variables it can use are::
    
             XDIM, xshape0, ..., xshapem, xstride0, ..., xstridem
             YDIM, yshape0, ..., yshapen, ystride0, ..., ystriden
             i0, i1, ..., in
             @e0(...), @e1(...) for extras input index
             e0p, e1p , ... for extras input pointer
    
    * [in] overflow_conditions: array of c++ style boolean expression, it length can be vary. the buildin variables it can use are the same with indexes.
    
    * [in] extras:  extra var used for index
    
    Example 

    Pooling implemented by reindex operation::

        def pool(x, size, op):
            N,H,W,C = x.shape
            h = (H+size-1)//size
            w = (W+size-1)//size
            return x.reindex_reduce(op, [N,h,w,C], [
                "i0", # Nid
                f"i1/{size}", # Hid
                f"i2/{size}", # Wid
                "i3", # Cid
            ])
     */
    ReindexReduceOp(Var* y, NanoString op, NanoVector shape, vector<string>&& indexes, vector<string>&& overflow_conditions={}, vector<Var*>&& extras={});
    ReindexReduceOp(Var* y, NanoString op, NanoVector shape, vector<string>&& indexes, vector<string>&& overflow_conditions, vector<Var*>&& extras, vector<int64>&& params);
    ReindexReduceOp(Var* y, NanoString op, NanoVector shape, vector<string>&& indexes, vector<int64>&& params, vector<string>&& overflow_conditions={}, vector<Var*>&& extras={});

    static int64 get_param(Op* op, int i);
    
    const char* name() const override { return "reindex_reduce"; }
    bool needs_concrete_shapes_for_grad() const override { return pending_dynamic_inputs; }
    bool saves_input_for_backward(int input_idx) const override {
        if (!y || y->is_stop_grad() || y->flag(VarFlags::_requires_grad_disabled))
            return false;
        if (input_idx > 0) return true;
        return input_idx == 0 && (ns == ns_maximum || ns == ns_minimum || ns == ns_multiply);
    }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor
