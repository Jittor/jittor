// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_conv2d_bwd_op.h"
#include "core/var.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

MappedConv2dBwdOp::MappedConv2dBwdOp(
    Var* dout, Var* x, Var* weight, vector<Var*>&& bias,
    NanoVector stride, NanoVector padding, NanoVector dilation,
    int groups, bool allow_reduced_precision)
    : dout(dout), x(x), weight(weight), dx(nullptr), dw(nullptr), db(nullptr),
      bias(bias), stride(stride), padding(padding), dilation(dilation),
      groups(groups), allow_reduced_precision(allow_reduced_precision) {
    USER_CHECK(runtime_use_cuda()) << "mapped_conv2d_bwd requires an accelerator backend";
    USER_CHECK(dout->dtype() == x->dtype() && x->dtype() == weight->dtype())
        << "mapped_conv2d_bwd dtype mismatch";
    USER_CHECK(this->bias.size() <= 1) << "mapped_conv2d_bwd accepts at most one bias tensor";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, x->dtype());
    dw = create_output(nullptr, weight->dtype());
    if (!this->bias.empty())
        db = create_output(nullptr, this->bias[0]->dtype());
}

VarPtr MappedConv2dBwdOp::grad(Var* out, Var* ddout, Var* v, int v_index) {
    USER_ERROR << "mapped_conv2d_bwd does not support second-order gradients";
    return nullptr;
}

void MappedConv2dBwdOp::infer_shape() {
    dx->set_shape(x->shape);
    dw->set_shape(weight->shape);
    if (db)
        db->set_shape(bias[0]->shape);
}

void MappedConv2dBwdOp::jit_prepare(JK& jk) {
    jk << "«T:" << x->dtype() << "«R:" << x->shape.size()
       << "«B:" << (db ? '1' : '0') << "«G:" << groups;
}

#else
void MappedConv2dBwdOp::jit_run() {
    USER_ERROR << "mapped_conv2d_bwd is only available through a mapped backend";
}
#endif

} // jittor
