// Copyright (c) 2026 Jittor. All Rights Reserved.
// See LICENSE.txt for license information.
#pragma once
#include "core/op.h"

namespace jittor {

struct TileContractionOp : Op {
#if (!defined(IS_CUDA) || defined(IS_COREX)) && !defined(IS_ACL)
    static constexpr uint32 backend_mask = OpBackendCpu;
#endif
    enum Mode { Dense, Packed, WeightGrad, ColumnSum, PackedSum };
    enum Activation { Identity, Relu, Gelu, Silu };
    Var *a, *b, *offsets, *bias;
    Var *residual, *upstream, *y, *saved;
    int mode, act;
    bool ta, tb;
    int64 groups, m, n, k;

    // @attrs(multiple_outputs)
    TileContractionOp(vector<Var*>&& tensors, int mode, bool ta, bool tb,
                      int act, bool has_bias, bool has_residual, bool backward=false);
    const char* name() const override { return "tile_contraction"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void grads(Var** douts, VarPtr* dins) override;
};

} // namespace jittor
