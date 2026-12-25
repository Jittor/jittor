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

struct BroadcastToOp final : Op {
    JT_DECLARE_NODE_POOL()
    static constexpr bool accepts_storage_strides = true;
    // An expand is normally a storage descriptor, but a one-element source
    // keeps the computed form so the constant can fuse into its consumer;
    // infer_shape decides which, the way GetitemOp decides `storage_view`.
    // False until then, so an op asked before its shape is inferred is
    // executed rather than skipped.
    bool expand_is_view = false;
    bool pending_dynamic_infer = false;
    bool is_storage_view() const override { return expand_is_view; }
    bool supports_eager_storage_view() const override { return expand_is_view && y == nullptr && !pending_dynamic_infer && !pending_dynamic_inputs; }
    bool needs_shape_reinfer() const override { return pending_dynamic_infer || pending_dynamic_inputs; }
    bool has_unresolved_storage_layout() const override { return needs_shape_reinfer(); }
    bool needs_concrete_shapes_for_grad() const override;
    void run() override;
    Var* x, * y, * z;
    NanoVector shape;
    uint32 bcast_mask;
    uint32 keepdims_mask;
    uint32 explicit_bcast_mask = 0;
    uint32 explicit_keepdims_mask = 0;

    /**
    Broadcast ``x`` to a given shape.

    ----------------

    * [in] x:       the input jt.Var.

    * [in] shape:   the output shape.

    * [in] dims:    specifies the new dimension in the output shape, an integer array.

    ----------------

    Example-1::
        >>> x = jt.randint(0, 10, shape=(2, 2))
        >>> x
        jt.Var([[8 1]
         [7 6]], dtype=int32)
        >>> jt.broadcast(x, shape=(2, 3, 2), dims=[1])
        jt.Var([[[8 1]
          [8 1]
          [8 1]],
         [[7 6]
          [7 6]
          [7 6]]], dtype=int32)
     */
    // @pybind(broadcast)
    BroadcastToOp(Var* x, NanoVector shape, NanoVector dims=NanoVector());

    /**
    Broadcast ``x`` to the same shape as ``y``.

    ----------------

    * [in] x:       the input jt.Var.

    * [in] y:       the reference jt.Var.

    * [in] dims:    specifies the new dimension in the output shape, an integer array.

    ----------------

    .. note::
      jt.broadcast_var(x, y, dims) is an alias of jt.broadcast(x, y, dims)

    Example-1::
        >>> x = jt.randint(0, 10, shape=(2, 2))
        >>> x
        jt.Var([[8 1]
         [7 6]], dtype=int32)
        >>> y = jt.randint(0, 10, shape=(2, 3, 2))
        >>> jt.broadcast(x, y, dims=[1])
        jt.Var([[[8 1]
          [8 1]
          [8 1]],
         [[7 6]
          [7 6]
          [7 6]]], dtype=int32)
        >>> jt.broadcast_var(x, y, dims=[1])
        jt.Var([[[8 1]
          [8 1]
          [8 1]],
         [[7 6]
          [7 6]
          [7 6]]], dtype=int32)
     */
    // @pybind(broadcast,broadcast_var)
    BroadcastToOp(Var* x, Var* y, NanoVector dims=NanoVector());
    // @pybind(None)
    BroadcastToOp(Var* x, Var* y, uint dims_mask, uint keepdims_mask);
    // @pybind(None)
    BroadcastToOp(Var* x, NanoVector shape, uint dims_mask, uint keepdims_mask);

    // Static: a pure predicate on a shape pair, and BinaryOp asks it
    // before deciding whether an operand needs a BroadcastToOp at all.
    static bool need_broadcast(const Var* x, const NanoVector& shape);
    
    const char* name() const override { return "broadcast_to"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    VarPtr duplicate() override;
    DECLARE_jit_run;
};

} // jittor
