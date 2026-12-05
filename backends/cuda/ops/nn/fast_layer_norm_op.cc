// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_layer_norm_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastLayerNormOp)

DECLARE_RUNTIME_FLAG(bool, no_grad);

static int fast_ln_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

static void init_fast_ln(FastLayerNormOp* self, Var* x, Var* weight, Var* bias, float64 eps) {
    auto grad_off = [](const Var* v) {
        return !v || v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    bool grad_free = runtime_flag_no_grad() || (grad_off(x) && grad_off(weight) && grad_off(bias));
    USER_CHECK(grad_free) << "fast_layer_norm requires no_grad or non-differentiable inputs";
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_layer_norm requires CUDA";
    if (!x->is_contiguous() || (weight && !weight->is_contiguous()) || (bias && !bias->is_contiguous())) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr wc = (!weight || weight->is_contiguous()) ? VarPtr() : contiguous_storage(weight);
        VarPtr bc = (!bias || bias->is_contiguous()) ? VarPtr() : contiguous_storage(bias);
        Var* xp = xc ? xc.ptr : x;
        Var* wp = wc ? wc.ptr : weight;
        Var* bp = bc ? bc.ptr : bias;
        if (bp) {
            static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, float64>("fast_layer_norm");
            self->forward(ctor(xp, wp, bp, eps));
        } else if (wp) {
            static auto ctor = op_constructor<VarPtr, Var*, Var*, float64>("fast_layer_norm");
            self->forward(ctor(xp, wp, eps));
        } else {
            static auto ctor = op_constructor<VarPtr, Var*, float64>("fast_layer_norm");
            self->forward(ctor(xp, eps));
        }
        return;
    }
    int dt = fast_ln_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_layer_norm requires float32/float16/bfloat16";
    if (weight) USER_CHECK(weight->dtype() == x->dtype()) << "fast_layer_norm weight dtype mismatch";
    if (bias)   USER_CHECK(bias->dtype() == x->dtype()) << "fast_layer_norm bias dtype mismatch";
    self->set_flag(OpFlags::_cuda, 1);
    self->set_flag(OpFlags::_cpu, 0);
    self->set_flag(OpFlags::_manual_set_vnbb);
    self->out = self->create_output(nullptr, x->dtype());
    self->out->set_stop_grad();
}

FastLayerNormOp::FastLayerNormOp(Var* x, float64 eps)
    : x(x), weight(nullptr), bias(nullptr), out(nullptr), eps(static_cast<float>(eps)) {
    init_fast_ln(this, x, nullptr, nullptr, eps);
}

FastLayerNormOp::FastLayerNormOp(Var* x, Var* weight, float64 eps)
    : x(x), weight(weight), bias(nullptr), out(nullptr), eps(static_cast<float>(eps)) {
    init_fast_ln(this, x, weight, nullptr, eps);
}

FastLayerNormOp::FastLayerNormOp(Var* x, Var* weight, Var* bias, float64 eps)
    : x(x), weight(weight), bias(bias), out(nullptr), eps(static_cast<float>(eps)) {
    init_fast_ln(this, x, weight, bias, eps);
}

VarPtr FastLayerNormOp::grad(Var*, Var*, Var*, int) {
    USER_ERROR << "fast_layer_norm is inference-only and has no backward";
    return nullptr;
}

void FastLayerNormOp::infer_shape() {
    USER_CHECK(x->shape.size() >= 1) << "fast_layer_norm requires rank >= 1";
    int64 hidden = x->shape[x->shape.size() - 1];
    USER_CHECK(hidden >= 0) << "fast_layer_norm requires hidden >= 0";
    if (weight) {
        USER_CHECK(weight->shape.size() == 1 && weight->shape[0] == hidden)
            << "fast_layer_norm weight shape mismatch";
    }
    if (bias) {
        USER_CHECK(bias->shape.size() == 1 && bias->shape[0] == hidden)
            << "fast_layer_norm bias shape mismatch";
    }
    out->set_shape(x->shape);
}

void FastLayerNormOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int64_t hidden = x->shape[x->shape.size() - 1];
    int64_t rows = x->num / hidden;
    cuda_fast_layer_norm(
        x->mem_ptr,
        weight ? weight->mem_ptr : nullptr,
        bias ? bias->mem_ptr : nullptr,
        out->mem_ptr,
        rows, hidden, eps, fast_ln_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_layer_norm requires CUDA";
#endif
}

} // namespace jittor
