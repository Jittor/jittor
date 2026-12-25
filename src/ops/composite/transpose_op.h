// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct TransposeOp : Op {
    // A view composes the input's strides (see infer_shape), so a strided
    // input is taken as it is; the copying form densifies it itself.
    static constexpr bool accepts_storage_strides = true;
    Var* x, * y;
    NanoVector axes;
    TransposeOp(Var* x, NanoVector axes=NanoVector());

    // A permutation moves no data: it is the same allocation read with the
    // axes' strides swapped, which is what torch returns and what makes a
    // write through the result reach its base. Enabled by default
    // (`transpose_storage_view=1`); set `transpose_storage_view=0` to revert to
    // materialising dense transpose copies.
    bool storage_view = false;
    bool is_storage_view() const override { return storage_view; }
    bool supports_eager_storage_view() const override { return storage_view && !pending_dynamic_inputs; }
    bool has_unresolved_storage_layout() const override { return storage_view && needs_shape_reinfer(); }

    const char* name() const override { return "transpose"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

} // jittor