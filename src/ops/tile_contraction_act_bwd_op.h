// Copyright (c) 2026 Jittor. All Rights Reserved.
// See LICENSE.txt for license information.
#pragma once
#include "core/op.h"

namespace jittor {

struct TileContractionActBwdOp : Op {
#if (!defined(IS_CUDA) || defined(IS_COREX)) && !defined(IS_ACL)
    static constexpr uint32 backend_mask = OpBackendCpu;
#endif
    Var *upstream, *saved, *dpre;
    int act;

    TileContractionActBwdOp(Var* upstream, Var* saved, int act);
    const char* name() const override { return "tile_contraction_act_bwd"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
};

} // namespace jittor
