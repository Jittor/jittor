// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_rms_norm_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

JT_DEFINE_NODE_POOL(FastRmsNormOp)

DECLARE_RUNTIME_FLAG(bool, no_grad);

static int fast_rms_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastRmsNormOp::FastRmsNormOp(Var* x, Var* weight, float64 eps)
    : x(x), weight(weight), out(nullptr), eps(static_cast<float>(eps)) {
    bool grad_free = runtime_flag_no_grad()
        || ((x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled))
            && (weight->is_stop_grad() || weight->flag(VarFlags::_requires_grad_disabled)));
    USER_CHECK(grad_free) << "fast_rms_norm requires no_grad or non-differentiable inputs";
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_rms_norm requires CUDA";
    if (!x->is_contiguous() || !weight->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr wc = weight->is_contiguous() ? VarPtr() : contiguous_storage(weight);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, float64>("fast_rms_norm");
        forward(ctor(xc ? xc.ptr : x, wc ? wc.ptr : weight, eps));
        return;
    }
    int dt = fast_rms_dtype_id(x->dtype());
    USER_CHECK(dt >= 0 && weight->dtype() == x->dtype())
        << "fast_rms_norm requires matching float32/float16/bfloat16 inputs";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    out = create_output(nullptr, x->dtype());
    out->set_stop_grad();
}

VarPtr FastRmsNormOp::grad(Var*, Var*, Var*, int) {
    USER_ERROR << "fast_rms_norm is inference-only and has no backward";
    return nullptr;
}

void FastRmsNormOp::infer_shape() {
    USER_CHECK(x->shape.size() >= 1) << "fast_rms_norm requires rank >= 1";
    int64 hidden = x->shape[x->shape.size() - 1];
    USER_CHECK(hidden > 0 && weight->shape.size() == 1 && weight->shape[0] == hidden)
        << "fast_rms_norm shape mismatch";
    out->set_shape(x->shape);
}

void FastRmsNormOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int64_t hidden = x->shape[x->shape.size() - 1];
    int64_t rows = x->num / hidden;
    cuda_fast_rms_norm(
        x->mem_ptr, weight->mem_ptr, out->mem_ptr,
        rows, hidden, eps, fast_rms_dtype_id(x->dtype()));
#else
    USER_ERROR << "fast_rms_norm requires CUDA";
#endif
}

} // namespace jittor
