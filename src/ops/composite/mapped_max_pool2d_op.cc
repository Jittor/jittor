// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_max_pool2d_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

DECLARE_RUNTIME_FLAG(bool, no_grad);

static auto make_mapped_max_pool2d_bwd =
    op_constructor<VarPtr, Var*, Var*, Var*, NanoVector, NanoVector,
                   NanoVector, NanoVector, bool>("mapped_max_pool2d_bwd");

MappedMaxPool2dOp::MappedMaxPool2dOp(
    Var* x, NanoVector kernel_size, NanoVector stride,
    NanoVector padding, NanoVector dilation,
    bool ceil_mode, bool return_indices)
    : x(x), y(nullptr), indices(nullptr),
      kernel_size(kernel_size), stride(stride),
      padding(padding), dilation(dilation),
      ceil_mode(ceil_mode), return_indices(return_indices) {
    USER_CHECK(runtime_use_cuda()) << "mapped_max_pool2d requires an accelerator backend";
    USER_CHECK(x->dtype() == ns_float32 || x->dtype() == ns_float16 || x->dtype() == ns_bfloat16)
        << "mapped_max_pool2d requires float16/bfloat16/float32 input, got" << x->dtype();
    USER_CHECK(kernel_size.size() == 2 && stride.size() == 2
               && padding.size() == 2 && dilation.size() == 2)
        << "mapped_max_pool2d requires 2-element kernel_size/stride/padding/dilation";
    for (int i = 0; i < 2; ++i) {
        USER_CHECK(kernel_size[i] > 0 && stride[i] > 0 && dilation[i] > 0)
            << "mapped_max_pool2d kernel_size/stride/dilation must be positive";
        USER_CHECK(padding[i] >= 0 && padding[i] * 2 <= kernel_size[i])
            << "mapped_max_pool2d padding must satisfy 0 <= 2*pad <= kernel_size";
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    y = create_output(nullptr, x->dtype());
    const bool need_grad = !runtime_flag_no_grad();
    if (need_grad || return_indices) {
        indices = create_output(nullptr, ns_int32);
        indices->set_stop_grad();
    }
    if (need_grad) {
        set_flag(OpFlags::_grads);
        x->set_flag(VarFlags::_needed_by_backward);
        indices->set_flag(VarFlags::_needed_by_backward);
    }
}

void MappedMaxPool2dOp::grads(Var** douts, VarPtr* dins) {
    if (!douts[0]) return;
    USER_CHECK(indices)
        << "mapped_max_pool2d created under no_grad cannot be differentiated";
    dins[0] = make_mapped_max_pool2d_bwd(
        douts[0], x, indices, kernel_size, stride, padding, dilation, ceil_mode);
}

void MappedMaxPool2dOp::infer_shape() {
    USER_CHECK(x->shape.size() == 4)
        << "mapped_max_pool2d requires 4-D NCHW input, got" << x->shape;
    NanoVector out_shape;
    out_shape.push_back(x->shape[0]);
    out_shape.push_back(x->shape[1]);
    for (int i = 0; i < 2; ++i) {
        const int64 size = x->shape[2 + i];
        const int64 k = kernel_size[i];
        const int64 s = stride[i];
        const int64 p = padding[i];
        const int64 d = dilation[i];
        const int64 eff_k = d * (k - 1) + 1;
        USER_CHECK(size > 0)
            << "mapped_max_pool2d requires positive spatial dimensions, got" << x->shape;
        USER_CHECK(size + 2 * p >= eff_k)
            << "mapped_max_pool2d padded input smaller than kernel";
        int64 out_dim;
        if (!ceil_mode) {
            out_dim = (size + 2 * p - eff_k) / s + 1;
        } else {
            out_dim = (size + 2 * p - eff_k + s - 1) / s + 1;
            if ((out_dim - 1) * s >= size + p)
                out_dim -= 1;
        }
        USER_CHECK(out_dim > 0) << "mapped_max_pool2d non-positive output spatial dimension";
        out_shape.push_back(out_dim);
    }
    y->set_shape(out_shape);
    if (indices)
        indices->set_shape(out_shape);
}

void MappedMaxPool2dOp::jit_prepare(JK& jk) {
    jk << "«T:" << x->dtype()
       << "«K:" << kernel_size[0] << "x" << kernel_size[1]
       << "«S:" << stride[0] << "x" << stride[1]
       << "«P:" << padding[0] << "x" << padding[1]
       << "«D:" << dilation[0] << "x" << dilation[1]
       << "«C:" << (ceil_mode ? '1' : '0')
       << "«I:" << (indices ? '1' : '0');
}

#else
void MappedMaxPool2dOp::jit_run() {
    USER_ERROR << "mapped_max_pool2d is only available through a mapped backend";
}
#endif

} // jittor
