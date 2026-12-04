#pragma once
#include "core/op.h"

namespace jittor {

struct MappedCrossOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var *a, *b, *result;
    int axis;

    MappedCrossOp(Var* a, Var* b, int axis);
    const char* name() const override { return "mapped_cross"; }
    void infer_shape() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void run() override;
};

} // namespace jittor
