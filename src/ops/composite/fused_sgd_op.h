#pragma once
#include "core/op.h"

namespace jittor {

struct FusedSgdOp : Op {
    static constexpr bool mutates_storage_inputs = true;
    static constexpr uint32 backend_mask = OpBackendCpu | OpBackendAccelerator;
    vector<Var*> parameters, velocities, gradients;
    // Empty, or one float32 Var holding the learning rate, read on the device:
    // what a captured step passes, so a replay follows a scheduler.
    vector<Var*> rate;
    vector<Var*> new_parameters, new_velocities;
    float64 lr, momentum, weight_decay, dampening;
    bool nesterov, maximize;
    // First real update of every velocity in the list: seed it from the raw
    // gradient (PyTorch's `buf = dp.clone()`) instead of the dampened
    // recurrence, which is only correct from the second update on. Buffers
    // seeding and buffers continuing go in separate ops.
    bool first_step;
    // Whether `order_after_readers` has run: once, at construction.
    bool ordered = false;

    // @attrs(multiple_outputs)
    FusedSgdOp(vector<Var*>&& parameters, vector<Var*>&& velocities, vector<Var*>&& gradients, float64 lr, float64 momentum, float64 weight_decay, float64 dampening, bool nesterov, bool maximize, bool first_step, vector<Var*>&& rate={});

    const char* name() const override { return "fused_sgd"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    void run() override;
    DECLARE_jit_run;
};

} // jittor
