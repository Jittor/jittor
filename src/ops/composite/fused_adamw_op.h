#pragma once

#include "core/op.h"
#ifndef JIT
struct _object;
using PyObject = _object;
#endif

namespace jittor {

struct FusedAdamwOp : Op {
    static constexpr bool mutates_storage_inputs = true;
    static constexpr uint32 backend_mask = OpBackendAccelerator;
    vector<Var*> parameters, moments, variances, gradients;
    vector<Var*> new_parameters, new_moments, new_variances;
    Var* step;
    float64 lr, beta1, beta2, weight_decay, eps;
    // Whether `order_after_readers` has run: once, at construction.
    bool ordered = false;
    bool torch_bf16_rounds, torch_foreach, scalar_recip;

    // @attrs(multiple_outputs)
    FusedAdamwOp(vector<Var*>&& parameters, vector<Var*>&& moments, vector<Var*>&& variances, vector<Var*>&& gradients, Var* step, float64 lr, float64 beta1, float64 beta2, float64 weight_decay, float64 eps, bool torch_bf16_rounds=false, bool torch_foreach=false, bool scalar_recip=false);

    const char* name() const override { return "fused_adamw"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void infer_shape() override;
    DECLARE_jit_run;
};

#ifndef JIT
// Unified backend-agnostic eager multi-tensor in-place AdamW step (CUDA / ACL).
// @pyjt(_try_eager_fused_adamw)
bool try_eager_fused_adamw(PyObject* active_entries, double lr, double beta1,
    double beta2, double weight_decay, double eps,
    bool torch_foreach=false, bool scalar_recip=false, PyObject* provider=nullptr);

// Unified backend-agnostic eager multi-tensor clip_grad_norm / full-vector norm (CUDA / ACL).
// @pyjt(_try_eager_clip_grad_norm)
PyObject* try_eager_clip_grad_norm(PyObject* grads_obj, double max_norm,
    double eps, PyObject* result_type, double order=2.0);
#endif

} // jittor
