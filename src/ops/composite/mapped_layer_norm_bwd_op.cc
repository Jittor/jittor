// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_layer_norm_bwd_op.h"
#include "core/var.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

MappedLayerNormBwdOp::MappedLayerNormBwdOp(
    Var* dout, Var* x, Var* mean, Var* rstd, Var* weight, Var* bias,
    vector<Var*>&& dsum, NanoVector normalized_shape, double eps)
    : dout(dout), x(x), mean(mean), rstd(rstd), weight(weight), bias(bias),
      dx(nullptr), dweight(nullptr), dbias(nullptr),
      dsum(dsum), normalized_shape(normalized_shape), eps(eps) {
    USER_CHECK(runtime_use_cuda()) << "mapped_layer_norm_bwd requires an accelerator backend";
    USER_CHECK(dout->dtype() == x->dtype() && weight->dtype() == x->dtype() && bias->dtype() == x->dtype())
        << "mapped_layer_norm_bwd dtype mismatch";
    USER_CHECK(this->dsum.size() <= 1) << "mapped_layer_norm_bwd accepts at most one residual gradient";
    if (!this->dsum.empty()) {
        USER_CHECK(this->dsum[0]->dtype() == x->dtype())
            << "mapped_layer_norm_bwd residual gradient dtype mismatch";
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, x->dtype());
    dweight = create_output(nullptr, weight->dtype());
    dbias = create_output(nullptr, bias->dtype());
}

VarPtr MappedLayerNormBwdOp::grad(Var* out, Var* ddout, Var* v, int v_index) {
    USER_ERROR << "mapped_layer_norm_bwd does not support second-order gradients";
    return nullptr;
}

void MappedLayerNormBwdOp::infer_shape() {
    USER_CHECK(dout->shape == x->shape)
        << "mapped_layer_norm_bwd dout/x shape mismatch:" << dout->shape << "vs" << x->shape;
    if (!dsum.empty()) {
        USER_CHECK(dsum[0]->shape == x->shape)
            << "mapped_layer_norm_bwd dsum/x shape mismatch:" << dsum[0]->shape << "vs" << x->shape;
    }
    dx->set_shape(x->shape);
    dweight->set_shape(weight->shape);
    dbias->set_shape(bias->shape);
}

void MappedLayerNormBwdOp::jit_prepare(JK& jk) {
    jk << "«T:" << x->dtype() << "«ND:" << normalized_shape.size()
       << "«R:" << (dsum.empty() ? '0' : '1');
}

#else
void MappedLayerNormBwdOp::jit_run() {
    USER_ERROR << "mapped_layer_norm_bwd is only available through a mapped backend";
}
#endif

} // jittor
