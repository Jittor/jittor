// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Unified precompiled CUDA 4D SDPA forward op (FP32/FP16/BF16, D in {64, 128}).
// Always returns logical shape (B, Hq, Lq, D); when seq_major_out is active
// and transpose_storage_view != 0, writes physical BSHD storage directly and
// records matching storage_strides {Lq*Hq*D, D, Hq*D, 1} so downstream
// .transpose(1, 2).reshape(B, Lq, Hq*D) is zero-copy.
struct FastSdpaOp : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* q;
    Var* k;
    Var* v;
    Var* out;
    bool is_causal;
    bool seq_major_out;
    bool effective_seq_major_out;
    bool has_scale;
    float scale;

    FastSdpaOp(Var* q, Var* k, Var* v, bool is_causal=false, bool seq_major_out=false, float64 scale=0.0, bool has_scale=false);

    const char* name() const override { return "fast_sdpa"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
