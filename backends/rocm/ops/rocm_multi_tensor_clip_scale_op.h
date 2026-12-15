#pragma once
#ifdef IS_ROCM
#include "core/op.h"

namespace jittor {

struct RocmMultiTensorClipScaleOp : Op {
    static constexpr bool mutates_storage_inputs = true;
    vector<Var*> grads;
    Var* norm;
    vector<Var*> outs;
    double limit, eps;
    bool narrow_round;
    bool ordered = false;

    // @attrs(multiple_outputs)
    RocmMultiTensorClipScaleOp(vector<Var*>&& grads, Var* norm, float64 limit, float64 eps, bool narrow_round = false);
    const char* name() const override { return "rocm_multi_tensor_clip_scale"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
#endif
