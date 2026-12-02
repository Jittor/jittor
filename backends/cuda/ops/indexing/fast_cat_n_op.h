// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Precompiled single-kernel N-way (2..32) contiguous CUDA concatenation for
// no_grad inference. Replaces empty + N*setitem (e.g. multi-scale deformable
// attention torch.stack(sampling_value_list, dim=-2) or 16-term SH stacking)
// with one vectorized kernel launch that captures cleanly in CUDA Graphs.
bool fast_cat_n_row_stride_bytes(const Var* v, int dim, int64_t& row_stride_bytes);
struct FastCatNOp : Op {
    JT_DECLARE_NODE_POOL()
    vector<Var*> tensors;
    Var* out;
    int dim;

    FastCatNOp(vector<Var*>&& tensors, int dim=0);

    const char* name() const override { return "fast_cat_n"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
