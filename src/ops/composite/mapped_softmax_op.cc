// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_softmax_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

DECLARE_RUNTIME_FLAG(bool, no_grad);

static auto make_mapped_softmax_bwd =
    op_constructor<VarPtr, Var*, Var*, int>("mapped_softmax_bwd");

MappedSoftmaxOp::MappedSoftmaxOp(Var* x, int dim) : x(x), dim(dim) {
    USER_CHECK(runtime_use_cuda()) << "mapped_softmax requires an accelerator backend";
    USER_CHECK(x->dtype() == ns_float32 || x->dtype() == ns_float16 || x->dtype() == ns_bfloat16)
        << "mapped_softmax requires float16/bfloat16/float32 input, got" << x->dtype();
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    y = create_output(nullptr, x->dtype());
    if (!runtime_flag_no_grad() && !x->is_stop_grad())
        y->set_flag(VarFlags::_needed_by_backward);
}

VarPtr MappedSoftmaxOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    // Low-precision router weights can return a reduced-precision adjoint.
    // Evaluate the softmax Jacobian in the saved probability's FP32 dtype.
    if (y->dtype() == ns_float32 &&
        (dout->dtype() == ns_bfloat16 || dout->dtype() == ns_float16)) {
        static auto cast = op_constructor<VarPtr, Var*, NanoString>("unary");
        auto promoted = cast(dout, ns_float32);
        return make_mapped_softmax_bwd(promoted.ptr, y, dim);
    }
    return make_mapped_softmax_bwd(dout, y, dim);
}

void MappedSoftmaxOp::infer_shape() {
    const int rank = static_cast<int>(x->shape.size());
    if (rank > 0) {
        USER_CHECK(dim >= -rank && dim < rank)
            << "mapped_softmax dim" << dim << "out of range for rank" << rank;
        if (dim < 0) dim += rank;
    } else {
        USER_CHECK(dim == 0 || dim == -1)
            << "mapped_softmax dim" << dim << "out of range for scalar";
        dim = 0;
    }
    y->set_shape(x->shape);
}

void MappedSoftmaxOp::jit_prepare(JK& jk) {
    jk << "«T:" << x->dtype() << "«D:" << dim;
}

#else
void MappedSoftmaxOp::jit_run() {
    USER_ERROR << "mapped_softmax is only available through a mapped backend";
}
#endif

} // jittor
