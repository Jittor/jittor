// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_gelu_bwd_op.h"
#include "core/var.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

MappedGeluBwdOp::MappedGeluBwdOp(Var* dout, Var* x, bool tanh_approx)
    : dout(dout), x(x), tanh_approx(tanh_approx) {
    USER_CHECK(runtime_use_cuda()) << "mapped_gelu_bwd requires an accelerator backend";
    USER_CHECK(dout->dtype() == x->dtype())
        << "mapped_gelu_bwd dtype mismatch:" << dout->dtype() << "vs" << x->dtype();
    USER_CHECK(dout->dtype() == ns_float32 || dout->dtype() == ns_float16 || dout->dtype() == ns_bfloat16)
        << "mapped_gelu_bwd requires float16/bfloat16/float32 input, got" << dout->dtype();
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, dout->dtype());
}

VarPtr MappedGeluBwdOp::grad(Var* out, Var* ddout, Var* v, int v_index) {
    USER_ERROR << "mapped_gelu_bwd does not support second-order gradients";
    return nullptr;
}

void MappedGeluBwdOp::infer_shape() {
    USER_CHECK(dout->shape == x->shape)
        << "mapped_gelu_bwd shape mismatch:" << dout->shape << "vs" << x->shape;
    dx->set_shape(dout->shape);
}

void MappedGeluBwdOp::jit_prepare(JK& jk) {
    jk << "«T:" << dout->dtype() << "«A:" << (tanh_approx ? '1' : '0');
}

#else
void MappedGeluBwdOp::jit_run() {
    USER_ERROR << "mapped_gelu_bwd is only available through a mapped backend";
}
#endif

} // jittor
