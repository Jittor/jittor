// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

// Precompiled FlashDecoding-style fused GQA attention for single-token decode
// (q_len == 1). Accepts strided [B, H, S, D] or [B, S, H, D] views when the
// head dimension is dense, requires no JIT compilation, and captures cleanly
// inside CUDA Graphs.
struct SdpaDecodeOp : Op {
    // The precompiled decoder has no CPU or non-CUDA implementation.
#if defined(IS_CUDA) && !defined(IS_COREX)
    static constexpr uint32 backend_mask = OpBackendAccelerator;
#else
    static constexpr uint32 backend_mask = 0;
#endif
    static constexpr bool accepts_storage_strides = true;
    Var* q;
    Var* k;
    Var* v;
    Var* mask;
    Var* out;
    float scale;

    SdpaDecodeOp(Var* q, Var* k, Var* v, float64 scale=0.0);
    SdpaDecodeOp(Var* q, Var* k, Var* v, Var* mask, float64 scale=0.0);

    const char* name() const override { return "sdpa_decode"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
