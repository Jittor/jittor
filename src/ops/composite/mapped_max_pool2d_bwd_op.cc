// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_max_pool2d_bwd_op.h"
#include "core/var.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

MappedMaxPool2dBwdOp::MappedMaxPool2dBwdOp(
    Var* dout, Var* x, Var* indices,
    NanoVector kernel_size, NanoVector stride,
    NanoVector padding, NanoVector dilation, bool ceil_mode)
    : dout(dout), x(x), indices(indices), dx(nullptr),
      kernel_size(kernel_size), stride(stride),
      padding(padding), dilation(dilation), ceil_mode(ceil_mode) {
    USER_CHECK(runtime_use_cuda()) << "mapped_max_pool2d_bwd requires an accelerator backend";
    USER_CHECK(dout->dtype() == x->dtype())
        << "mapped_max_pool2d_bwd dtype mismatch:" << dout->dtype() << "vs" << x->dtype();
    USER_CHECK(indices->dtype() == ns_int32)
        << "mapped_max_pool2d_bwd requires int32 indices, got" << indices->dtype();
    USER_CHECK(kernel_size.size() == 2 && stride.size() == 2
               && padding.size() == 2 && dilation.size() == 2)
        << "mapped_max_pool2d_bwd requires 2-element kernel_size/stride/padding/dilation";
    for (int i = 0; i < 2; ++i) {
        USER_CHECK(kernel_size[i] > 0 && stride[i] > 0 && dilation[i] > 0)
            << "mapped_max_pool2d_bwd kernel_size/stride/dilation must be positive";
        USER_CHECK(padding[i] >= 0 && padding[i] * 2 <= kernel_size[i])
            << "mapped_max_pool2d_bwd padding must satisfy 0 <= 2*pad <= kernel_size";
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, x->dtype());
}

VarPtr MappedMaxPool2dBwdOp::grad(Var* out, Var* ddout, Var* v, int v_index) {
    USER_ERROR << "mapped_max_pool2d_bwd does not support second-order gradients";
    return nullptr;
}

void MappedMaxPool2dBwdOp::infer_shape() {
    USER_CHECK(x->shape.size() == 4 && dout->shape.size() == 4 && indices->shape == dout->shape)
        << "mapped_max_pool2d_bwd shape mismatch";
    dx->set_shape(x->shape);
}

void MappedMaxPool2dBwdOp::jit_prepare(JK& jk) {
    jk << "«T:" << x->dtype()
       << "«K:" << kernel_size[0] << "x" << kernel_size[1]
       << "«S:" << stride[0] << "x" << stride[1]
       << "«P:" << padding[0] << "x" << padding[1]
       << "«D:" << dilation[0] << "x" << dilation[1]
       << "«C:" << (ceil_mode ? '1' : '0');
}

#else
void MappedMaxPool2dBwdOp::jit_run() {
    USER_ERROR << "mapped_max_pool2d_bwd is only available through a mapped backend";
}
#endif

} // jittor
