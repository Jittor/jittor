#pragma once
#include "core/op.h"

namespace jittor {

struct MappedPoolOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    NanoVector kernel;
    NanoVector stride;
    NanoVector padding;
    NanoVector output_shape;
    bool maximum;
    bool ceil_mode;
    bool include_pad;
    bool backward;
    bool indexed_values;
    bool gather_only() const { return indexed_values && !backward && operands.size() == 2; }
    vector<Var*> operands, results;

    // @attrs(multiple_outputs)
    MappedPoolOp(vector<Var*>&& tensors, NanoVector kernel, NanoVector stride, NanoVector padding, NanoVector output_shape, bool maximum, bool ceil_mode, bool include_pad, bool backward=false, bool indexed_values=false);
    const char* name() const override { return "mapped_pool"; }
    void grads(Var** douts, VarPtr* dins) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
