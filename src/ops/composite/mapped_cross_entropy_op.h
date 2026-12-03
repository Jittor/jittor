#pragma once
#include "core/op.h"

namespace jittor {

struct MappedCrossEntropyOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    bool backward;
    vector<Var*> operands, results;

    // @attrs(multiple_outputs)
    MappedCrossEntropyOp(vector<Var*>&& tensors, bool backward=false);
    const char* name() const override { return "mapped_cross_entropy"; }
    void grads(Var** douts, VarPtr* dins) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
