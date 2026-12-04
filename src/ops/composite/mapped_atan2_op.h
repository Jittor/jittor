#pragma once
#include "core/op.h"

namespace jittor {

struct MappedAtan2Op : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var *y, *x, *result;

    MappedAtan2Op(Var* y, Var* x);
    const char* name() const override { return "mapped_atan2"; }
    void infer_shape() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void run() override;
};

} // namespace jittor
