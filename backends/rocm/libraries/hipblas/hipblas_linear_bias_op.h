#pragma once
#include "core/op.h"
#include "linear_bias.h"

namespace jittor {

struct HipblasLinearBiasOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var *x, *weight, *bias, *y;
    Var* activation_input;
    HipblasLtEpilogue epilogue = HipblasLtEpilogue::None;

    HipblasLinearBiasOp(Var* x, Var* weight, Var* bias);
    // @pybind(hipblas_linear_epilogue)
    // @attrs(strided_inputs)
    HipblasLinearBiasOp(Var* input, int activation);
    const char* name() const override { return "hipblas_linear_bias"; }
    void infer_shape() override;
    void graph_optimize() override;
    void run() override;
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
};

}
