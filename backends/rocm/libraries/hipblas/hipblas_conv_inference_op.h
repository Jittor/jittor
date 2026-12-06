#pragma once
#include "core/op.h"

namespace jittor {

// NCHW inference only: FP32 with optional bias, or matching FP16/BF16
// operands without bias. Differentiable convolution has its own provider.
struct HipblasConvInferenceOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    Var* x;
    Var* weight;
    Var* bias;
    Var* y;
    NanoVector stride, padding, dilation;
    HipblasConvInferenceOp(Var* x, Var* weight, vector<Var*> biases, NanoVector stride, NanoVector padding, NanoVector dilation);
    const char* name() const override { return "hipblas_conv_inference"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
