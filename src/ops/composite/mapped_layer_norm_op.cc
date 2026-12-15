// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include "ops/composite/mapped_layer_norm_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

DECLARE_RUNTIME_FLAG(bool, no_grad);

static auto make_mapped_layer_norm_bwd =
    op_constructor<vector<VarPtr>, Var*, Var*, Var*, Var*, Var*, Var*,
                   vector<Var*>&&, NanoVector, double>("mapped_layer_norm_bwd");

MappedLayerNormOp::MappedLayerNormOp(
    Var* x, Var* weight, Var* bias,
    NanoVector normalized_shape, double eps)
    : x(x), weight(weight), bias(bias),
      y(nullptr), mean(nullptr), rstd(nullptr),
      normalized_shape(normalized_shape), eps(eps) {
    USER_CHECK(runtime_use_cuda()) << "mapped_layer_norm requires an accelerator backend";
    USER_CHECK(x->dtype() == ns_float32 || x->dtype() == ns_float16 || x->dtype() == ns_bfloat16)
        << "mapped_layer_norm requires float16/bfloat16/float32 input, got" << x->dtype();
    USER_CHECK(weight->dtype() == x->dtype() && bias->dtype() == x->dtype())
        << "mapped_layer_norm weight/bias dtype must match input" << x->dtype();
    USER_CHECK(normalized_shape.size() >= 1)
        << "mapped_layer_norm normalized_shape must be non-empty";
    USER_CHECK(std::isfinite(eps) && eps >= 0.0)
        << "mapped_layer_norm eps must be finite and non-negative, got" << eps;
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    y = create_output(nullptr, x->dtype());
    if (!runtime_flag_no_grad()) {
        set_flag(OpFlags::_grads);
        mean = create_output(nullptr, x->dtype());
        rstd = create_output(nullptr, x->dtype());
        mean->set_stop_grad();
        rstd->set_stop_grad();
        x->set_flag(VarFlags::_needed_by_backward);
        weight->set_flag(VarFlags::_needed_by_backward);
        bias->set_flag(VarFlags::_needed_by_backward);
        mean->set_flag(VarFlags::_needed_by_backward);
        rstd->set_flag(VarFlags::_needed_by_backward);
    }
}

void MappedLayerNormOp::grads(Var** douts, VarPtr* dins) {
    if (!douts[0]) return;
    USER_CHECK(mean && rstd)
        << "mapped_layer_norm created under no_grad cannot be differentiated";
    vector<Var*> no_dsum;
    auto res = make_mapped_layer_norm_bwd(
        douts[0], x, mean, rstd, weight, bias, move(no_dsum), normalized_shape, eps);
    dins[0] = move(res[0]);
    dins[1] = move(res[1]);
    dins[2] = move(res[2]);
}

void MappedLayerNormOp::infer_shape() {
    const int rank = static_cast<int>(x->shape.size());
    const int nd = static_cast<int>(normalized_shape.size());
    USER_CHECK(rank >= nd)
        << "mapped_layer_norm input rank" << rank << "is smaller than normalized_shape rank" << nd;
    for (int i = 0; i < nd; ++i) {
        USER_CHECK(x->shape[rank - nd + i] == normalized_shape[i])
            << "mapped_layer_norm trailing shape mismatch:" << x->shape << "vs" << normalized_shape;
    }
    USER_CHECK(weight->shape == normalized_shape && bias->shape == normalized_shape)
        << "mapped_layer_norm weight/bias shape must match normalized_shape" << normalized_shape;
    y->set_shape(x->shape);
    reduced_shape.clear();
    for (int i = 0; i < rank - nd; ++i)
        reduced_shape.push_back(x->shape[i]);
    for (int i = 0; i < nd; ++i)
        reduced_shape.push_back(1);
    if (mean && rstd) {
        mean->set_shape(reduced_shape);
        rstd->set_shape(reduced_shape);
    }
}

void MappedLayerNormOp::jit_prepare(JK& jk) {
    jk << "«T:" << x->dtype() << "«ND:" << normalized_shape.size();
}

#else
void MappedLayerNormOp::jit_run() {
    USER_ERROR << "mapped_layer_norm is only available through a mapped backend";
}
#endif

} // jittor
