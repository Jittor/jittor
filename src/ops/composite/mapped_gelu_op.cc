// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_gelu_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

DECLARE_RUNTIME_FLAG(bool, no_grad);

static auto make_mapped_gelu_bwd =
    op_constructor<VarPtr, Var*, Var*, bool>("mapped_gelu_bwd");

MappedGeluOp::MappedGeluOp(Var* x, bool tanh_approx)
    : x(x), tanh_approx(tanh_approx) {
    USER_CHECK(runtime_use_cuda()) << "mapped_gelu requires an accelerator backend";
    USER_CHECK(x->dtype() == ns_float32 || x->dtype() == ns_float16 || x->dtype() == ns_bfloat16)
        << "mapped_gelu requires float16/bfloat16/float32 input, got" << x->dtype();
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    if (!runtime_flag_no_grad() && !x->is_stop_grad())
        x->set_flag(VarFlags::_needed_by_backward);
    y = create_output(nullptr, x->dtype());
}

VarPtr MappedGeluOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return make_mapped_gelu_bwd(dout, x, tanh_approx);
}

void MappedGeluOp::infer_shape() {
    y->set_shape(x->shape);
}

void MappedGeluOp::jit_prepare(JK& jk) {
    jk << "«T:" << x->dtype() << "«A:" << (tanh_approx ? '1' : '0');
}

#else
void MappedGeluOp::jit_run() {
    USER_ERROR << "mapped_gelu is only available through a mapped backend";
}
#endif

} // jittor
