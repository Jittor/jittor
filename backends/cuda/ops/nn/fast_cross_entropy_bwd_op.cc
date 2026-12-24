// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_cross_entropy_bwd_op.h"
#include "core/var.h"
#include "core/var_slices.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_ceb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastCrossEntropyBwdOp::FastCrossEntropyBwdOp(
    Var* x, Var* target, Var* saved, Var* dout, int red_mode
) : x(x), target(target), saved(saved), dout(dout), dx(nullptr), red_mode(red_mode) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cross_entropy_bwd requires CUDA";
    USER_CHECK(fast_ceb_dtype_id(x->dtype()) >= 0) << "fast_cross_entropy_bwd requires float32/float16/bfloat16";
    USER_CHECK(fast_ceb_dtype_id(dout->dtype()) >= 0) << "fast_cross_entropy_bwd dout requires float32/float16/bfloat16";
    USER_CHECK(target->dtype() == ns_int32 || target->dtype() == ns_int64)
        << "fast_cross_entropy_bwd target must be int32 or int64";
    USER_CHECK(saved->dtype() == ns_float32) << "fast_cross_entropy_bwd saved must be float32";
    USER_CHECK(red_mode >= 0 && red_mode <= 2) << "fast_cross_entropy_bwd invalid red_mode";
    if (!x->is_contiguous() || !target->is_contiguous() || !saved->is_contiguous() || !dout->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr tc = target->is_contiguous() ? VarPtr() : contiguous_storage(target);
        VarPtr sc = saved->is_contiguous() ? VarPtr() : contiguous_storage(saved);
        VarPtr dc = dout->is_contiguous() ? VarPtr() : contiguous_storage(dout);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, Var*, int>("fast_cross_entropy_bwd");
        forward(ctor(xc ? xc.ptr : x, tc ? tc.ptr : target, sc ? sc.ptr : saved, dc ? dc.ptr : dout, red_mode));
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    dx = create_output(nullptr, x->dtype());
    auto grad_off = [](const Var* v) {
        return v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
    };
    if (!runtime_flag_no_grad() && !(grad_off(x) && grad_off(dout))) {
        x->set_flag(VarFlags::_needed_by_backward);
        target->set_flag(VarFlags::_needed_by_backward);
        saved->set_flag(VarFlags::_needed_by_backward);
        dout->set_flag(VarFlags::_needed_by_backward);
    }
}

void FastCrossEntropyBwdOp::infer_shape() {
    USER_CHECK(x->shape.size() == 2 && target->shape.size() == 1
               && x->shape[0] == target->shape[0] && x->shape[1] > 0)
        << "fast_cross_entropy_bwd shape mismatch";
    USER_CHECK(saved->shape.size() == 1 && saved->shape[0] == 3 * x->shape[0] + 1)
        << "fast_cross_entropy_bwd saved shape mismatch";
    dx->set_shape(x->shape);
}

void FastCrossEntropyBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    const int64_t N = x->shape[0];
    const int64_t C = x->shape[1];
    if (N <= 0 || C <= 0) return;
    int dt = fast_ceb_dtype_id(x->dtype());
    int ddt = fast_ceb_dtype_id(dout->dtype());
    int target_i64 = (target->dtype() == ns_int64) ? 1 : 0;
    cuda_fast_cross_entropy_fused_bwd(
        x->mem_ptr, target->mem_ptr, target_i64,
        static_cast<const float*>(saved->mem_ptr), dout->mem_ptr, ddt,
        dx->mem_ptr, N, C, red_mode, dt);
#else
    USER_ERROR << "fast_cross_entropy_bwd requires CUDA";
#endif
}

VarPtr FastCrossEntropyBwdOp::grad(Var* out_v, Var* ddout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    if (v_index != 0 && v_index != 3) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
    static auto make_reindex = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&, float64, vector<string>&&, vector<Var*>&&>("reindex");
    static auto make_softmax = op_constructor<VarPtr, Var*, int, bool>("fast_softmax");
    static auto make_softmax_bwd = op_constructor<VarPtr, Var*, Var*, int, bool>("fast_softmax_bwd");

    const int64 N = x->shape[0];
    auto slice_1d = [&](int64 start, int64 stop) -> VarPtr {
        VarSlices vs(1);
        vs.slices[0].slice.start = start;
        vs.slices[0].slice.stop = stop;
        vs.slices[0].slice.step = 1;
        vs.slices[0].slice.mask = 4;
        return make_getitem(saved, move(vs));
    };
    VarPtr row_w = slice_1d(2 * N, 3 * N);
    VarPtr total_w = slice_1d(3 * N, 3 * N + 1);
    total_w = make_reshape(total_w.ptr, NanoVector());
    VarPtr zero_n = make_number(0.0f, row_w.ptr);
    VarPtr active = make_binary(row_w.ptr, zero_n.ptr, ns_not_equal);

    VarPtr gf_h;
    Var* gf = ddout;
    if (ddout->dtype() != ns_float32) {
        gf_h = make_unary(ddout, ns_float32);
        gf = gf_h.ptr;
    }

    // The VRAM saving covers forward and first backward. Higher derivatives
    // (both logits and upstream seed) need unrounded FP32 probabilities.
    VarPtr xf = x->dtype() == ns_float32 ? VarPtr(x) : make_unary(x, ns_float32);
    VarPtr pf = make_softmax(xf.ptr, 1, false);
    if (v_index == 0) {
        // d/dx of (softmax(x) - one_hot(t)) * scale = softmax_bwd(p, ddout * scale[:, None])
        VarPtr df = (dout->dtype() == ns_float32) ? VarPtr(dout) : make_unary(dout, ns_float32);
        VarPtr scale_raw;
        if (red_mode == 0) {
            scale_raw = make_binary(df.ptr, row_w.ptr, ns_multiply);
        } else if (red_mode == 1) {
            VarPtr db = make_broadcast(df.ptr, NanoVector(N), NanoVector());
            scale_raw = make_binary(db.ptr, row_w.ptr, ns_multiply);
        } else {
            VarPtr ratio = make_binary(df.ptr, total_w.ptr, ns_divide);
            VarPtr rb = make_broadcast(ratio.ptr, NanoVector(N), NanoVector());
            scale_raw = make_binary(rb.ptr, row_w.ptr, ns_multiply);
        }
        VarPtr scale = make_ternary(active.ptr, scale_raw.ptr, zero_n.ptr);
        VarPtr scale2d = make_broadcast(make_reshape(scale.ptr, NanoVector(N, 1)).ptr, x->shape, NanoVector());
        VarPtr dy_p = make_binary(gf, scale2d.ptr, ns_multiply);
        VarPtr gx = make_softmax_bwd(pf.ptr, dy_p.ptr, 1, false);
        return (gx->dtype() != x->dtype()) ? make_unary(gx.ptr, x->dtype()) : gx;
    }

    // v_index == 3: d/d(dout) = sum_c((softmax(x) - one_hot(t)) * ddout) * rw (/ total_w)
    VarPtr pg = make_binary(pf.ptr, gf, ns_multiply);
    VarPtr row_sum = make_reduce(pg.ptr, ns_add, NanoVector(1), false);
    VarPtr tgt_i64 = (target->dtype() == ns_int64) ? VarPtr(target) : make_unary(target, ns_int64);
    VarPtr zero_i64 = make_number(0.0f, tgt_i64.ptr);
    VarPtr safe_tgt = make_ternary(active.ptr, tgt_i64.ptr, zero_i64.ptr);
    VarPtr picked = make_reindex(
        gf, NanoVector(N), vector<string>{"i0", "@e0(i0)"}, 0.0, {}, vector<Var*>{safe_tgt.ptr});
    VarPtr diff = make_binary(row_sum.ptr, picked.ptr, ns_subtract);
    VarPtr contrib = make_ternary(active.ptr, make_binary(diff.ptr, row_w.ptr, ns_multiply).ptr, zero_n.ptr);
    VarPtr res;
    if (red_mode == 0) {
        res = move(contrib);
    } else if (red_mode == 1) {
        res = make_reduce(contrib.ptr, ns_add, NanoVector(0), false);
    } else {
        VarPtr s = make_reduce(contrib.ptr, ns_add, NanoVector(0), false);
        VarPtr zero_s = make_number(0.0f, s.ptr);
        VarPtr one_s = make_number(1.0f, total_w.ptr);
        VarPtr nz = make_binary(total_w.ptr, zero_s.ptr, ns_not_equal);
        VarPtr safe_tw = make_ternary(nz.ptr, total_w.ptr, one_s.ptr);
        res = make_ternary(nz.ptr, make_binary(s.ptr, safe_tw.ptr, ns_divide).ptr, zero_s.ptr);
    }
    return (res->dtype() != dout->dtype()) ? make_unary(res.ptr, dout->dtype()) : res;
}

} // namespace jittor
