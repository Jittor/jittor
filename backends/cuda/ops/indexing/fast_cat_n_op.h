// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

// Precompiled single-kernel N-way (arbitrary N >= 2) contiguous/row-strided CUDA
// concatenation (by-value fast path for 2..32, device-staged for N > 32, chunked
// by-value during CUDA Graph capture). Replaces empty + N*setitem with one
// vectorized kernel launch and exact slice backward.
bool fast_cat_n_row_stride_bytes(const Var* v, int dim, int64_t& row_stride_bytes);
struct FastCatNOp : Op {
    JT_DECLARE_NODE_POOL()
    // The constructor checks row geometry and materializes only inputs the
    // kernel cannot address. A dense-only binding would copy every plane first.
    static constexpr bool accepts_storage_strides = true;
    vector<Var*> tensors;
    vector<int64> grad_offsets;
    Var* out;
    int dim;
    bool is_stack;

    FastCatNOp(vector<Var*>&& tensors, int dim=0);
    FastCatNOp(vector<Var*>&& tensors, int dim, bool is_stack);

    const char* name() const override { return "fast_cat_n"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
    void run_kernel();
};

} // namespace jittor
