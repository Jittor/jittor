// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct FastEmbeddingOp : Op {
    Var* weight;
    Var* indices;
    Var* out;
    int64 padding_idx;
    bool has_max_norm;
    float max_norm;
    float norm_type;

    FastEmbeddingOp(Var* weight, Var* indices, int64 padding_idx=-1, bool has_max_norm=false, float max_norm=0.0f, float norm_type=2.0f);

    const char* name() const override { return "fast_embedding"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
