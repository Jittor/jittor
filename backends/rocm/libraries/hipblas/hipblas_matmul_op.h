#pragma once

#include "core/op.h"

namespace jittor {

struct HipblasMatmulOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    static constexpr bool accepts_storage_strides = true;
    Var* a;
    Var* b;
    Var* c;
    bool trans_a, trans_b;

    HipblasMatmulOp(Var* a, Var* b, bool trans_a=false, bool trans_b=false);
    HipblasMatmulOp(Var* a, Var* b, bool trans_a, bool trans_b, bool fp32_output);
    const char* name() const override { return "hipblas_matmul"; }
    void infer_shape() override;
    void run() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
};

} // namespace jittor
