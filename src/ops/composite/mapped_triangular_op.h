#pragma once
#include "core/op.h"

namespace jittor {

struct MappedTriangularOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var *input, *result;
    int64 diagonal;
    bool upper;

    MappedTriangularOp(Var* input, int64 diagonal, bool upper);
    const char* name() const override { return "mapped_triangular"; }
    void infer_shape() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void run() override;
};

} // namespace jittor
