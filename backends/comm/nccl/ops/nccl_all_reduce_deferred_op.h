// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms in LICENSE.txt.
#pragma once
#include "core/op.h"

namespace jittor {
struct NcclBucketCompletion;

// A communication-stream result. Pass it through nccl_wait_many or
// nccl_wait_buckets before reading its bytes; ordered launches may append more
// buckets before joining.
struct NcclAllReduceDeferredOp : Op {
    int group_id;
    bool mean;
    bool inplace;
    bool check_private;
    std::shared_ptr<NcclBucketCompletion> completion;
    NcclAllReduceDeferredOp(Var* x, int group_id=0, bool mean=false, bool inplace=false, bool check_private=false);
    void infer_shape() override;
    const char* name() const override { return "nccl_all_reduce_deferred"; }
    bool is_collective() const override { return true; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    DECLARE_jit_run;
};

} // namespace jittor
