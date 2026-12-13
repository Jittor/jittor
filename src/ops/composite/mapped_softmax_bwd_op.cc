// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_softmax_bwd_op.h"
#include "core/var.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

MappedSoftmaxBwdOp::MappedSoftmaxBwdOp(Var* dout, Var* y, int dim)
    : dout(dout), y(y), dim(dim) {
    USER_CHECK(runtime_use_cuda()) << "mapped_softmax_bwd requires an accelerator backend";
    USER_CHECK(dout->dtype() == y->dtype())
        << "mapped_softmax_bwd dtype mismatch:" << dout->dtype() << "vs" << y->dtype();
    USER_CHECK(dout->dtype() == ns_float32 || dout->dtype() == ns_float16 || dout->dtype() == ns_bfloat16)
        << "mapped_softmax_bwd requires float16/bfloat16/float32 input, got" << dout->dtype();
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, dout->dtype());
}

VarPtr MappedSoftmaxBwdOp::grad(Var* out, Var* ddout, Var* v, int v_index) {
    USER_ERROR << "mapped_softmax_bwd does not support second-order gradients";
    return nullptr;
}

void MappedSoftmaxBwdOp::infer_shape() {
    USER_CHECK(dout->shape == y->shape)
        << "mapped_softmax_bwd shape mismatch:" << dout->shape << "vs" << y->shape;
    const int rank = static_cast<int>(y->shape.size());
    if (rank > 0) {
        USER_CHECK(dim >= -rank && dim < rank)
            << "mapped_softmax_bwd dim" << dim << "out of range for rank" << rank;
        if (dim < 0) dim += rank;
    } else {
        dim = 0;
    }
    dx->set_shape(dout->shape);
}

void MappedSoftmaxBwdOp::jit_prepare(JK& jk) {
    jk << "«T:" << dout->dtype() << "«D:" << dim;
}

#else
void MappedSoftmaxBwdOp::jit_run() {
    USER_ERROR << "mapped_softmax_bwd is only available through a mapped backend";
}
#endif

} // jittor
