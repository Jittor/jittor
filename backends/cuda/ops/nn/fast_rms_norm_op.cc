// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_rms_norm_op.h"
#include "core/var.h"
#include "mem/allocator.h"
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

static bool build_rms_outer_layout(
    const Var* v, FastStridedLayout& out_layout, int64_t& inner_stride
) {
    return build_fast_outer_layout(v, static_cast<int>(v->shape.size()) - 1, out_layout, inner_stride);
}

static bool rms_weight_layout_ok(const Var* w, int64_t& w_stride) {
    return fast_param_1d_layout_ok(w, w_stride);
}

FastRmsNormOp::FastRmsNormOp(Var* x, Var* weight, float64 eps)
    : FastRmsNormOp(x, weight, eps, true) {}

FastRmsNormOp::FastRmsNormOp(Var* x, Var* weight, float64 eps, bool round_before_weight)
    : x(x), weight(weight), out(nullptr), eps(static_cast<float>(eps)),
      round_before_weight(round_before_weight) {
    bool grad_free = runtime_flag_no_grad()
        || ((x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled))
            && (weight->is_stop_grad() || weight->flag(VarFlags::_requires_grad_disabled)));
    USER_CHECK(grad_free) << "fast_rms_norm requires no_grad or non-differentiable inputs";
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_rms_norm requires CUDA";
    bool need_xc = false;
    if (!x->is_contiguous()) {
        FastStridedLayout outer_layout{};
        int64_t inner_stride = 1;
        need_xc = !build_rms_outer_layout(x, outer_layout, inner_stride);
    }
    bool need_wc = false;
    if (!weight->is_contiguous()) {
        int64_t w_stride = 1;
        need_wc = !rms_weight_layout_ok(weight, w_stride);
    }
    if (need_xc || need_wc) {
        VarPtr xc = need_xc ? contiguous_storage(x) : VarPtr();
        VarPtr wc = need_wc ? contiguous_storage(weight) : VarPtr();
        static auto ctor = op_constructor<VarPtr, Var*, Var*, float64, bool>("fast_rms_norm");
        forward(ctor(xc ? xc.ptr : x, wc ? wc.ptr : weight, eps, round_before_weight));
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
    USER_CHECK(out->allocator && out->allocator->is_cuda()
               && x->allocator && x->allocator->is_cuda()
               && weight->allocator && weight->allocator->is_cuda())
        << "fast_rms_norm requires CUDA storage";
    int64_t hidden = x->shape[x->shape.size() - 1];
    int64_t rows = x->num / hidden;
    int dt = fast_rms_dtype_id(x->dtype());
    int rbw = round_before_weight ? 1 : 0;
    if (x->is_contiguous() && weight->is_contiguous()) {
        cuda_fast_rms_norm(
            x->mem_ptr, weight->mem_ptr, out->mem_ptr,
            rows, hidden, eps, dt, rbw);
    } else {
        FastStridedLayout outer_layout{};
        int64_t x_inner_stride = 1;
        int64_t w_stride = 1;
        bool ok = build_rms_outer_layout(x, outer_layout, x_inner_stride)
            && rms_weight_layout_ok(weight, w_stride);
        CHECK(ok) << "fast_rms_norm strided layout unexpectedly ineligible at run()";
        cuda_fast_rms_norm_strided(
            x->mem_ptr, weight->mem_ptr, out->mem_ptr,
            outer_layout, rows, hidden, x_inner_stride, w_stride,
            eps, dt, rbw);
    }
#else
    USER_ERROR << "fast_rms_norm requires CUDA";
#endif
}

} // namespace jittor
