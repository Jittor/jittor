#pragma once
#ifdef IS_ROCM
#include "core/op.h"

namespace jittor {

struct RocmMultiTensorL2NormOp : Op {
    vector<Var*> tensors;
    Var* out;
    bool take_sqrt;
    bool narrow_round;

    RocmMultiTensorL2NormOp(vector<Var*>&& tensors, bool out_is_f64, bool take_sqrt, bool narrow_round = false);
    const char* name() const override { return "rocm_multi_tensor_l2_norm"; }
    void infer_shape() override;
    void run() override;
};

} // namespace jittor
#endif
