// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Precompiled single-kernel 2-tensor concatenation for no_grad CUDA inference.
// Avoids allocating an empty tensor plus two JIT setitem kernels (and avoids
// materializing strided slice inputs such as RoPE's rotate_half).
struct FastCat2Op : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* a;
    Var* b;
    Var* out;
    int dim;
    bool neg_a;

    FastCat2Op(Var* a, Var* b, int dim=0, bool neg_a=false);

    const char* name() const override { return "fast_cat2"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
