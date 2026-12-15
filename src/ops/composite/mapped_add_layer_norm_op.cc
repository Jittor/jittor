// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include "ops/composite/mapped_add_layer_norm_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/device.h"

namespace jittor {

#ifndef JIT

DECLARE_RUNTIME_FLAG(bool, no_grad);

static auto make_mapped_add_ln_bwd =
    op_constructor<vector<VarPtr>, Var*, Var*, Var*, Var*, Var*, Var*,
                   vector<Var*>&&, NanoVector, double>("mapped_layer_norm_bwd");

MappedAddLayerNormOp::MappedAddLayerNormOp(
    Var* a, Var* b, Var* weight, Var* bias,
    NanoVector normalized_shape, double eps)
    : a(a), b(b), weight(weight), bias(bias),
      y(nullptr), x_out(nullptr), mean(nullptr), rstd(nullptr),
      normalized_shape(normalized_shape), eps(eps) {
    USER_CHECK(runtime_use_cuda()) << "mapped_add_layer_norm requires an accelerator backend";
    USER_CHECK(a->dtype() == ns_float32 || a->dtype() == ns_float16 || a->dtype() == ns_bfloat16)
        << "mapped_add_layer_norm requires float16/bfloat16/float32 input, got" << a->dtype();
    USER_CHECK(b->dtype() == a->dtype() && weight->dtype() == a->dtype() && bias->dtype() == a->dtype())
        << "mapped_add_layer_norm operands must share dtype" << a->dtype();
    USER_CHECK(normalized_shape.size() >= 1)
        << "mapped_add_layer_norm normalized_shape must be non-empty";
    USER_CHECK(std::isfinite(eps) && eps >= 0.0)
        << "mapped_add_layer_norm eps must be finite and non-negative, got" << eps;
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    y = create_output(nullptr, a->dtype());
    x_out = create_output(nullptr, a->dtype());
    if (!runtime_flag_no_grad()) {
        set_flag(OpFlags::_grads);
        mean = create_output(nullptr, a->dtype());
        rstd = create_output(nullptr, a->dtype());
        mean->set_stop_grad();
        rstd->set_stop_grad();
        // Backward reads x_out (= a + b), never a or b separately.
        x_out->set_flag(VarFlags::_needed_by_backward);
        weight->set_flag(VarFlags::_needed_by_backward);
        bias->set_flag(VarFlags::_needed_by_backward);
        mean->set_flag(VarFlags::_needed_by_backward);
        rstd->set_flag(VarFlags::_needed_by_backward);
    }
}

void MappedAddLayerNormOp::grads(Var** douts, VarPtr* dins) {
    Var* dy = douts[0];
    Var* dsum = douts[1];
    if (!dy && !dsum) return;
    if (!dy) {
        dins[0] = VarPtr(dsum);
        dins[1] = VarPtr(dsum);
        return;
    }
    USER_CHECK(mean && rstd)
        << "mapped_add_layer_norm created under no_grad cannot be differentiated";
    vector<Var*> opt_dsum;
    if (dsum) opt_dsum.push_back(dsum);
    auto res = make_mapped_add_ln_bwd(
        dy, x_out, mean, rstd, weight, bias, move(opt_dsum), normalized_shape, eps);
    dins[0] = VarPtr(res[0].ptr);
    dins[1] = move(res[0]);
    dins[2] = move(res[1]);
    dins[3] = move(res[2]);
}

void MappedAddLayerNormOp::infer_shape() {
    USER_CHECK(a->shape == b->shape)
        << "mapped_add_layer_norm input shape mismatch:" << a->shape << "vs" << b->shape;
    const int rank = static_cast<int>(a->shape.size());
    const int nd = static_cast<int>(normalized_shape.size());
    USER_CHECK(rank >= nd)
        << "mapped_add_layer_norm input rank" << rank << "is smaller than normalized_shape rank" << nd;
    for (int i = 0; i < nd; ++i) {
        USER_CHECK(a->shape[rank - nd + i] == normalized_shape[i])
            << "mapped_add_layer_norm trailing shape mismatch:" << a->shape << "vs" << normalized_shape;
    }
    USER_CHECK(weight->shape == normalized_shape && bias->shape == normalized_shape)
        << "mapped_add_layer_norm weight/bias shape must match normalized_shape" << normalized_shape;
    y->set_shape(a->shape);
    x_out->set_shape(a->shape);
    reduced_shape.clear();
    for (int i = 0; i < rank - nd; ++i)
        reduced_shape.push_back(a->shape[i]);
    for (int i = 0; i < nd; ++i)
        reduced_shape.push_back(1);
    if (mean && rstd) {
        mean->set_shape(reduced_shape);
        rstd->set_shape(reduced_shape);
    }
}

void MappedAddLayerNormOp::jit_prepare(JK& jk) {
    jk << "«T:" << a->dtype() << "«ND:" << normalized_shape.size();
}

#else
void MappedAddLayerNormOp::jit_run() {
    USER_ERROR << "mapped_add_layer_norm is only available through a mapped backend";
}
#endif

} // jittor
