#pragma once
#include "core/op.h"

namespace jittor {
// @pyjt(rocsolver_batch_chunk)
int rocsolver_batch_chunk(int device, int rows, int cols, int rhs, int batches);

struct RocsolverSvdOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* x;
    Var* u;
    Var* s;
    Var* vh;
    Var* info;
    // @attrs(multiple_outputs)
    RocsolverSvdOp(Var* input);
    const char* name() const override { return "rocsolver_svd"; }
    void infer_shape() override;
    void run() override;
};
}
