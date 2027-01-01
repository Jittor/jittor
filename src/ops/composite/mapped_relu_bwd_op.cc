// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_relu_bwd_op.h"
#include "core/grad.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

DECLARE_RUNTIME_FLAG(bool, no_grad);

static auto make_mapped_relu_bwd_self =
    op_constructor<VarPtr, Var*, Var*>("mapped_relu_bwd");
static auto make_number = op_constructor<VarPtr, float, Var*>("number");
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");

MappedReluBwdOp::MappedReluBwdOp(Var* dout, Var* x) : dout(dout), x(x) {
    USER_CHECK(runtime_use_cuda()) << "mapped_relu_bwd requires an accelerator backend";
    USER_CHECK(dout->dtype() == x->dtype())
        << "mapped_relu_bwd dtype mismatch:" << dout->dtype() << "vs" << x->dtype();
    USER_CHECK(dout->dtype() == ns_float32 || dout->dtype() == ns_float16 || dout->dtype() == ns_bfloat16)
        << "mapped_relu_bwd requires float16/bfloat16/float32 input, got" << dout->dtype();
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    if (!runtime_flag_no_grad() && (!dout->is_stop_grad()
            || (autograd_policy.preserve_requires_grad_on_assignment && !x->is_stop_grad())))
        x->set_flag(VarFlags::_needed_by_backward);
    dx = create_output(nullptr, dout->dtype());
}

VarPtr MappedReluBwdOp::grad(Var* out, Var* ddout, Var* v, int v_index) {
    if (v_index == 0)
        return make_mapped_relu_bwd_self(ddout, x);
    if (v_index == 1 && autograd_policy.preserve_requires_grad_on_assignment) {
        // ReLU's second derivative wrt the saved activation is zero everywhere.
        // Preserve a shape-matched differentiable zero edge without NaN * 0.
        auto never = make_binary(x, x, ns_less);
        return make_ternary(never, x, make_number(0, ddout));
    }
    return nullptr;
}

void MappedReluBwdOp::infer_shape() {
    USER_CHECK(dout->shape == x->shape)
        << "mapped_relu_bwd shape mismatch:" << dout->shape << "vs" << x->shape;
    dx->set_shape(dout->shape);
}

void MappedReluBwdOp::jit_prepare(JK& jk) {
    jk << "«T:" << dout->dtype();
}

#else
void MappedReluBwdOp::jit_run() {
    USER_ERROR << "mapped_relu_bwd is only available through a mapped backend";
}
#endif

} // jittor
