// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms in LICENSE.txt.
#pragma once
#include "core/op.h"

namespace jittor {
struct NcclBucketCompletion;

// One graph node brackets the NCCL group at execution time, including replay.
struct NcclAllReduceManyOp : Op {
    int tensor_count, group_id;
    bool mean, defer_join, inplace;
    std::shared_ptr<NcclBucketCompletion> completion;

    // @attrs(multiple_outputs)
    NcclAllReduceManyOp(vector<Var*>&& inputs, int group_id=0, bool mean=false);
    // Deferred results must be joined before being read.
    // @attrs(multiple_outputs)
    NcclAllReduceManyOp(vector<Var*>&& inputs, int group_id, bool mean, bool defer_join);
    // @attrs(multiple_outputs)
    NcclAllReduceManyOp(vector<Var*>&& inputs, int group_id, bool mean, bool defer_join, bool inplace);
    void infer_shape() override;
    const char* name() const override { return "nccl_all_reduce_many"; }
    bool is_collective() const override { return true; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    DECLARE_jit_run;
};

} // namespace jittor
