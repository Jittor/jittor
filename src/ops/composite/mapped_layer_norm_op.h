#pragma once
#include "core/op.h"

namespace jittor {

struct MappedLayerNormOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    NanoVector normalized_shape;
    float64 eps;
    bool backward;
    vector<Var*> operands, results;

    // @attrs(multiple_outputs)
    MappedLayerNormOp(vector<Var*>&& tensors, NanoVector normalized_shape, float64 eps, bool backward=false);
    const char* name() const override { return "mapped_layer_norm"; }
    void grads(Var** douts, VarPtr* dins) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
