#pragma once
#include "core/op.h"

namespace jittor {

struct HcclReduceOp : Op {
    static void configure_accelerator_kernel(Kernel& kernel) {
        kernel.compile = compile_registered_source;
    }
    Var* x, * y;
    string reduce_op;
    int root;
    int group_id;

    HcclReduceOp(Var* x, string reduce_op="sum", int root=0,
                 int group_id=0);
    void infer_shape() override;
    
    const char* name() const override { return "hccl_reduce"; }
    bool is_collective() const override { return true; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    DECLARE_jit_run;
};

} // jittor
