// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_cross_entropy_op.h"
#include "core/executor.h"
#include "core/var.h"
#include "ops/composite/index_bounds.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_ce_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

static void init_fast_ce(
    FastCrossEntropyOp* self, Var* x, Var* target, Var* weight,
    bool has_ignore, int64 ignore_idx, int red_mode, bool out_f32
) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cross_entropy requires CUDA";
    int dt = fast_ce_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_cross_entropy requires float32/float16/bfloat16";
    USER_CHECK(target->dtype() == ns_int32 || target->dtype() == ns_int64)
        << "fast_cross_entropy target must be int32 or int64";
    if (weight) USER_CHECK(weight->dtype() == x->dtype()) << "fast_cross_entropy weight dtype mismatch";
    USER_CHECK(red_mode >= 0 && red_mode <= 2) << "fast_cross_entropy invalid red_mode";
    if (!x->is_contiguous() || !target->is_contiguous() || (weight && !weight->is_contiguous())) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr tc = target->is_contiguous() ? VarPtr() : contiguous_storage(target);
        VarPtr wc = (!weight || weight->is_contiguous()) ? VarPtr() : contiguous_storage(weight);
        if (weight) {
            static auto ctor = op_constructor<vector<VarPtr>, Var*, Var*, Var*, bool, int64, int, bool>("fast_cross_entropy");
            auto res = ctor(xc ? xc.ptr : x, tc ? tc.ptr : target, wc ? wc.ptr : weight,
                            has_ignore, ignore_idx, red_mode, out_f32);
            self->forward(res[0]);
            self->forward(res[1]);
        } else {
            static auto ctor = op_constructor<vector<VarPtr>, Var*, Var*, bool, int64, int, bool>("fast_cross_entropy");
            auto res = ctor(xc ? xc.ptr : x, tc ? tc.ptr : target,
                            has_ignore, ignore_idx, red_mode, out_f32);
            self->forward(res[0]);
            self->forward(res[1]);
        }
        return;
    }
    self->set_flag(OpFlags::_cuda, 1);
    self->set_flag(OpFlags::_cpu, 0);
    self->set_flag(OpFlags::_manual_set_vnbb);
    self->out = self->create_output(nullptr, out_f32 ? ns_float32 : x->dtype());
    self->saved = self->create_output(nullptr, ns_float32);
    self->saved->set_stop_grad();
    bool grad_off = runtime_flag_no_grad() || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    self->need_saved = !grad_off;
    if (!grad_off) {
        x->set_flag(VarFlags::_needed_by_backward);
        target->set_flag(VarFlags::_needed_by_backward);
        self->saved->set_flag(VarFlags::_needed_by_backward);
    }
}

FastCrossEntropyOp::FastCrossEntropyOp(
    Var* x, Var* target, bool has_ignore, int64 ignore_idx, int red_mode, bool out_f32
) : x(x), target(target), weight(nullptr), out(nullptr), saved(nullptr),
    ignore_idx(ignore_idx), has_ignore(has_ignore), red_mode(red_mode), out_f32(out_f32), need_saved(false) {
    init_fast_ce(this, x, target, nullptr, has_ignore, ignore_idx, red_mode, out_f32);
}

FastCrossEntropyOp::FastCrossEntropyOp(
    Var* x, Var* target, Var* weight, bool has_ignore, int64 ignore_idx, int red_mode, bool out_f32
) : x(x), target(target), weight(weight), out(nullptr), saved(nullptr),
    ignore_idx(ignore_idx), has_ignore(has_ignore), red_mode(red_mode), out_f32(out_f32), need_saved(false) {
    init_fast_ce(this, x, target, weight, has_ignore, ignore_idx, red_mode, out_f32);
}

void FastCrossEntropyOp::infer_shape() {
    USER_CHECK(x->shape.size() == 2 && target->shape.size() == 1
               && x->shape[0] == target->shape[0] && x->shape[1] > 0)
        << "fast_cross_entropy requires 2D input [N, C>0] and 1D target [N]";
    if (weight) {
        USER_CHECK(weight->shape.size() == 1 && weight->shape[0] == x->shape[1])
            << "fast_cross_entropy weight shape mismatch";
    }
    const int64 N = x->shape[0];
    if (red_mode == 0) {
        out->set_shape(target->shape);
    } else {
        out->set_shape(NanoVector());
        out->set_flag(VarFlags::_is_scalar);
    }
    saved->set_shape(need_saved && N > 0 ? NanoVector(3 * N + 1) : NanoVector(0));
}

void FastCrossEntropyOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    const int64_t N = x->shape[0];
    const int64_t C = x->shape[1];
    if (N <= 0 || C <= 0) return;
    int dt = fast_ce_dtype_id(x->dtype());
    int target_i64 = (target->dtype() == ns_int64) ? 1 : 0;
    IndexFault* fault = device_index_fault();
    float* saved_ptr = need_saved ? static_cast<float*>(saved->mem_ptr) : nullptr;
    if (red_mode == 0) {
        cuda_fast_cross_entropy_fused_fwd(
            x->mem_ptr, target->mem_ptr, target_i64,
            weight ? weight->mem_ptr : nullptr, out->mem_ptr,
            saved_ptr, nullptr, nullptr,
            N, C, has_ignore ? 1 : 0, ignore_idx, 0, dt, out_f32 ? 1 : 0, fault);
    } else {
        auto tmp_l = runtime_executor().alloc_temp(static_cast<size_t>(N) * sizeof(float));
        if (saved_ptr) {
            cuda_fast_cross_entropy_fused_fwd(
                x->mem_ptr, target->mem_ptr, target_i64,
                weight ? weight->mem_ptr : nullptr, out->mem_ptr,
                saved_ptr, static_cast<float*>(tmp_l.ptr), nullptr,
                N, C, has_ignore ? 1 : 0, ignore_idx, red_mode, dt, out_f32 ? 1 : 0, fault);
        } else {
            auto tmp_w = runtime_executor().alloc_temp(static_cast<size_t>(N) * sizeof(float));
            cuda_fast_cross_entropy_fused_fwd(
                x->mem_ptr, target->mem_ptr, target_i64,
                weight ? weight->mem_ptr : nullptr, out->mem_ptr,
                nullptr, static_cast<float*>(tmp_l.ptr), static_cast<float*>(tmp_w.ptr),
                N, C, has_ignore ? 1 : 0, ignore_idx, red_mode, dt, out_f32 ? 1 : 0, fault);
        }
    }
#else
    USER_ERROR << "fast_cross_entropy requires CUDA";
#endif
}

VarPtr FastCrossEntropyOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)v;
    if (out_v != out || v_index != 0) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_bwd = op_constructor<VarPtr, Var*, Var*, Var*, Var*, int>("fast_cross_entropy_bwd");
    VarPtr df_h;
    Var* df = dout;
    if (fast_ce_dtype_id(dout->dtype()) < 0) {
        df_h = make_unary(dout, ns_float32);
        df = df_h.ptr;
    }
    return make_bwd(x, target, saved, df, red_mode);
}

} // namespace jittor
