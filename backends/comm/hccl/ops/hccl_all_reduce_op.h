#pragma once
#include "core/op.h"

namespace jittor {

struct HcclAllReduceOp : Op {
    static void configure_accelerator_kernel(Kernel& kernel) {
        kernel.compile = compile_registered_source;
    }
    Var* x, * y;
    string reduce_op;
    int group_id;

    HcclAllReduceOp(Var* x, string reduce_op="sum", int group_id=0);
    void infer_shape() override;
    
    const char* name() const override { return "hccl_all_reduce"; }
    bool is_collective() const override { return true; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    DECLARE_jit_run;
};

} // jittor
