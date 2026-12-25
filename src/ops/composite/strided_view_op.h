// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Verify whether a non-negative strided layout has pairwise distinct element
// offsets (O(rank) fast span check, exact 2-D gcd check, general 3-D+ offset
// uniqueness fallback). Also sets `target_dense` when the layout is dense.
bool strides_are_non_overlapping(
    const NanoVector& shape, const vector<int64>& strides,
    int64 numel, bool& target_dense);

// Build a 1-D int64 Var of length numel(shape) holding flat element offsets
// `storage_offset + sum_d i_d * strides[d]` on `device_ref`'s backend/placement.
VarPtr strided_flat_offsets(
    const NanoVector& shape, const NanoVector& strides,
    int64 storage_offset, Var* device_ref);

struct StridedViewOp final : Op {
    static constexpr bool accepts_storage_strides = true;
    bool is_storage_view() const override { return true; }
    bool supports_eager_storage_view() const override { return grad_src == nullptr && !pending_dynamic_inputs; }
    bool has_unresolved_storage_layout() const override { return needs_shape_reinfer(); }
    bool needs_concrete_shapes_for_grad() const override { return pending_dynamic_inputs; }
    Var* x, * grad_src, * y;
    NanoVector shape;
    NanoVector strides;
    int64 storage_offset;
    NanoVector self_strides;
    int64 self_offset = 0;
    int64 allocation_numel = -1;

    // @pybind(None)
    StridedViewOp(Var* x, NanoVector shape, NanoVector strides, int64 storage_offset, int64 allocation_numel=-1);
    // @pybind(None)
    StridedViewOp(Var* x, Var* grad_src, NanoVector shape, NanoVector strides, int64 storage_offset, NanoVector self_strides, int64 self_offset, int64 allocation_numel=-1);

    const char* name() const override { return "strided_view"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
};

} // namespace jittor
