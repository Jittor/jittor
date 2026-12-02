// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Precompiled single-kernel in-place scalar slice fill for no_grad CUDA
// inference. Replaces array<scalar> + full-tensor setitem (+ write_back)
// chains (e.g. Swin attention mask construction) with one zero-JIT kernel
// that captures cleanly in CUDA Graphs.
struct FastSliceFillOp : Op {
    Var* x;
    Var* out;
    NanoVector starts;
    NanoVector lens;
    NanoVector steps;
    float64 fill_val;
    bool ordered = false;
    bool version_recorded = false;

    FastSliceFillOp(Var* x, NanoVector starts, NanoVector lens,
                    NanoVector steps, float64 fill_val);
    FastSliceFillOp(Var* x, NanoVector starts, NanoVector lens,
                    NanoVector steps, float64 fill_val, bool version_recorded);

    const char* name() const override { return "fast_slice_fill"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
