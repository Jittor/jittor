#pragma once
#include "core/op.h"

namespace jittor {

struct MappedConvolutionOp : Op {
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    NanoVector stride;
    NanoVector padding;
    NanoVector dilation;
    NanoVector output_padding;
    int groups;
    bool hf32;
    bool backward;
    vector<Var*> operands, results;

    // @attrs(multiple_outputs)
    MappedConvolutionOp(vector<Var*>&& tensors, NanoVector stride, NanoVector padding, NanoVector dilation, int groups, bool hf32, bool backward=false, NanoVector output_padding=NanoVector());
    const char* name() const override { return "mapped_convolution"; }
    void grads(Var** douts, VarPtr* dins) override;
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
