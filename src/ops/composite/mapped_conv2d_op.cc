// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/mapped_conv2d_op.h"
#include "ops/composite/mapped_conv2d_bwd_op.h"
#include "core/grad.h"
#include "core/graph.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

DECLARE_RUNTIME_FLAG(bool, no_grad);

static auto make_mapped_conv2d_bwd =
    op_constructor<vector<VarPtr>, Var*, Var*, Var*, vector<Var*>&&,
                   NanoVector, NanoVector, NanoVector, int, bool>("mapped_conv2d_bwd");

MappedConv2dOp::MappedConv2dOp(
    Var* x, Var* weight, vector<Var*>&& bias,
    NanoVector stride, NanoVector padding, NanoVector dilation,
    int groups, bool allow_reduced_precision)
    : x(x), weight(weight), bias(bias),
      stride(stride), padding(padding), dilation(dilation),
      groups(groups), allow_reduced_precision(allow_reduced_precision) {
    USER_CHECK(runtime_use_cuda()) << "mapped_conv2d requires an accelerator backend";
    USER_CHECK(x->dtype() == weight->dtype())
        << "mapped_conv2d dtype mismatch between input and weight:"
        << x->dtype() << "vs" << weight->dtype();
    USER_CHECK(x->dtype() == ns_float32 || x->dtype() == ns_float16 || x->dtype() == ns_bfloat16)
        << "mapped_conv2d requires float16/bfloat16/float32 input, got" << x->dtype();
    USER_CHECK(this->bias.size() <= 1) << "mapped_conv2d accepts at most one bias tensor";
    if (!this->bias.empty()) {
        USER_CHECK(this->bias[0]->dtype() == x->dtype())
            << "mapped_conv2d bias dtype mismatch:" << this->bias[0]->dtype() << "vs" << x->dtype();
    }
    USER_CHECK(groups > 0) << "mapped_conv2d groups must be positive, got" << groups;
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    set_flag(OpFlags::_grads);
    if (!runtime_flag_no_grad()) {
        // ACL convolution backward consumes both forward operands even when
        // only one gradient is requested. Keep both device buffers alive for
        // the whole backward traversal whenever any convolution edge can
        // contribute a gradient.
        const bool backward_needs_inputs =
            !x->is_stop_grad() || !weight->is_stop_grad()
            || (!bias.empty() && !bias[0]->is_stop_grad());
        if (backward_needs_inputs) {
            x->set_flag(VarFlags::_needed_by_backward);
            weight->set_flag(VarFlags::_needed_by_backward);
        }
        if (!bias.empty() && !bias[0]->is_stop_grad())
            bias[0]->set_flag(VarFlags::_needed_by_backward);
    }
    y = create_output(nullptr, x->dtype());
}

void MappedConv2dOp::grads(Var** douts, VarPtr* dins) {
    if (!douts[0]) return;
    vector<Var*> bvec(bias.begin(), bias.end());
    auto res = make_mapped_conv2d_bwd(
        douts[0], x, weight, move(bvec),
        stride, padding, dilation, groups, allow_reduced_precision);
    // Demand belongs to this backward traversal. A retained graph can
    // request a different subset on the next call, and executor storage
    // holds are not gradient consumers.
    auto needed = [&](Var* value) {
        if (value->is_stop_grad() || is_requires_grad_disabled_edge(value, this))
            return false;
        // Freezing an upstream leaf can cut off a still-differentiable
        // activation. An unrestricted posthook observes its recorded edge.
        return grad_input_reachable(value) || posthook_needs_forward_inputs(id);
    };
    auto* bwd = dynamic_cast<MappedConv2dBwdOp*>(res[0]->input());
    if (needed(x)) {
        dins[0] = move(res[0]);
    } else if (bwd) {
        bwd->need_input_grad = false;
    }
    if (needed(weight)) {
        dins[1] = move(res[1]);
    } else if (bwd) {
        bwd->need_weight_grad = false;
    }
    if (!bias.empty() && needed(bias[0])) {
        dins[2] = move(res[2]);
    } else if (bwd) {
        bwd->need_bias_grad = false;
    }
}

void MappedConv2dOp::infer_shape() {
    const int rank = static_cast<int>(x->shape.size());
    USER_CHECK((rank == 4 || rank == 5) && static_cast<int>(weight->shape.size()) == rank)
        << "mapped_conv2d requires matching 4-D or 5-D input and weight, got"
        << x->shape << "and" << weight->shape;
    const int spatial = rank - 2;
    USER_CHECK(static_cast<int>(stride.size()) == spatial
               && static_cast<int>(padding.size()) == spatial
               && static_cast<int>(dilation.size()) == spatial)
        << "mapped_conv2d spatial parameter lengths must match spatial rank" << spatial;
    USER_CHECK(x->shape[1] == weight->shape[1] * groups && weight->shape[0] % groups == 0)
        << "mapped_conv2d channel mismatch for groups=" << groups
        << "input=" << x->shape << "weight=" << weight->shape;
    if (!bias.empty()) {
        USER_CHECK(bias[0]->shape.size() == 1 && bias[0]->shape[0] == weight->shape[0])
            << "mapped_conv2d bias shape must be [" << weight->shape[0]
            << "], got" << bias[0]->shape;
    }
    NanoVector out_shape;
    out_shape.push_back(x->shape[0]);
    out_shape.push_back(weight->shape[0]);
    for (int i = 0; i < spatial; ++i) {
        USER_CHECK(stride[i] > 0 && dilation[i] > 0 && padding[i] >= 0)
            << "mapped_conv2d invalid stride/padding/dilation";
        const int64 num =
            x->shape[2 + i] + 2 * padding[i] - dilation[i] * (weight->shape[2 + i] - 1) - 1;
        USER_CHECK(num >= 0) << "mapped_conv2d non-positive output spatial dimension";
        const int64 out_dim = num / stride[i] + 1;
        USER_CHECK(out_dim > 0) << "mapped_conv2d non-positive output spatial dimension";
        out_shape.push_back(out_dim);
    }
    y->set_shape(out_shape);
}

void MappedConv2dOp::jit_prepare(JK& jk) {
    jk << "«T:" << x->dtype() << "«R:" << x->shape.size()
       << "«B:" << (bias.empty() ? '0' : '1') << "«G:" << groups;
}

#else
void MappedConv2dOp::jit_run() {
    USER_ERROR << "mapped_conv2d is only available through a mapped backend";
}
#endif

} // jittor
