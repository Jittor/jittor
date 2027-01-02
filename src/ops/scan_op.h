// Copyright (c) 2026 Jittor. All Rights Reserved.
// See LICENSE.txt for license information.
#pragma once
#include "core/op.h"

namespace jittor {

// Opaque, shape-preserving prefix operation. The generated constructors
// materialize non-dense storage views before entering either backend.
struct ScanOp : Op {
#if (!defined(IS_CUDA) && !defined(IS_ACL)) || defined(IS_COREX)
    static constexpr uint32 backend_mask = OpBackendCpu;
#endif
    enum Kind { Add, Mul, Max, Min, Affine };
    Var *x, *b, *init_state, *reset_mask, *y;
    int dim, kind;
    bool reverse, exclusive;

    ScanOp(Var* x, int dim, int kind, bool reverse=false, bool exclusive=false);
    ScanOp(Var* a, Var* b, int dim, bool reverse=false);
    ScanOp(vector<Var*>&& tensors, int dim, int kind, bool reverse=false,
           bool exclusive=false, bool has_init=false, bool has_reset=false);

    const char* name() const override { return "scan"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void grads(Var** douts, VarPtr* dins) override;
};

} // namespace jittor
