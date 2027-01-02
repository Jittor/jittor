// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms in LICENSE.txt.
#pragma once
#include "core/op.h"

namespace jittor {
struct NcclBucketCompletion;
struct NcclWaitManyOp : Op {
    int tensor_count;
    bool first_only;
    std::shared_ptr<NcclBucketCompletion> completion;
    // @attrs(multiple_outputs)
    NcclWaitManyOp(vector<Var*>&& inputs);
    // @attrs(multiple_outputs)
    NcclWaitManyOp(vector<Var*>&& inputs, bool first_only);
    void infer_shape() override;
    const char* name() const override { return "nccl_wait_many"; }
    bool is_collective() const override { return true; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    DECLARE_jit_run;
};
} // namespace jittor
