#pragma once
#include "core/op.h"

namespace jittor {
struct RocsolverSolveOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    // Column-major matrices are supplied as row-major transposes by the caller.
    Var* at;
    Var* bt;
    Var* xt;
    Var* info;
    // @attrs(multiple_outputs)
    RocsolverSolveOp(Var* a, Var* b);
    const char* name() const override { return "rocsolver_solve"; }
    void infer_shape() override;
    void run() override;
};
}
