#pragma once
#include "core/op.h"

namespace jittor {

struct MappedBatchNormOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    bool training;
    float64 momentum;
    float64 eps;
    bool backward;
    vector<Var*> operands, results;

    // @attrs(multiple_outputs)
    MappedBatchNormOp(vector<Var*>&& tensors, bool training, float64 momentum, float64 eps, bool backward=false);
    const char* name() const override { return "mapped_batch_norm"; }
    void grads(Var** douts, VarPtr* dins) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
