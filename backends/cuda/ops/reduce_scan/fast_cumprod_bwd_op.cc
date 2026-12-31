// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include <cstring>
#include <limits>
#include "ops/reduce_scan/fast_cumprod_bwd_op.h"
#include "core/executor.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "ops/scan_op.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_cpb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

FastCumprodBwdOp::FastCumprodBwdOp(Var* x, Var* dy, int d)
    : x(x), dy(dy), out(nullptr), dim(d) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_cumprod_bwd requires CUDA";
    int ndim = static_cast<int>(x->shape.size());
    USER_CHECK(ndim > 0) << "fast_cumprod_bwd requires rank >= 1";
    if (dim < 0) dim += ndim;
    USER_CHECK(dim >= 0 && dim < ndim) << "fast_cumprod_bwd dim out of range";
    USER_CHECK(x->dtype() == dy->dtype()) << "fast_cumprod_bwd dtype mismatch";
    const bool track_bwd = !runtime_flag_no_grad()
        && ((!x->is_stop_grad() && !x->flag(VarFlags::_requires_grad_disabled))
            || (!dy->is_stop_grad() && !dy->flag(VarFlags::_requires_grad_disabled)));
    if (!x->is_contiguous() || !dy->is_contiguous()) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr dyc = dy->is_contiguous() ? VarPtr() : contiguous_storage(dy);
        static auto ctor = op_constructor<VarPtr, Var*, Var*, int>("fast_cumprod_bwd");
        VarPtr res = ctor(xc ? xc.ptr : x, dyc ? dyc.ptr : dy, dim);
        if (track_bwd && res && !res->is_stop_grad() && res->input()
                && std::strcmp(res->input()->name(), "fast_cumprod_bwd") == 0) {
            auto* inner_op = static_cast<FastCumprodBwdOp*>(res->input());
            collect_fast_scan_saved_watches(x, "backward input x", inner_op->saved_watches);
            collect_fast_scan_saved_watches(dy, "backward grad_output", inner_op->saved_watches);
        }
        forward(move(res));
        return;
    }
    int dt = fast_cpb_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_cumprod_bwd requires float32/float16/bfloat16";
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_grads);
    out = create_output(nullptr, x->dtype());
    if (track_bwd && !out->is_stop_grad()) {
        collect_fast_scan_saved_watches(x, "backward input x", saved_watches);
        collect_fast_scan_saved_watches(dy, "backward grad_output", saved_watches);
    }
}

void FastCumprodBwdOp::infer_shape() {
    USER_CHECK(x->shape == dy->shape) << "fast_cumprod_bwd shape mismatch";
    out->set_shape(x->shape);
}

void FastCumprodBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!out->num) return;
    int ndim = static_cast<int>(x->shape.size());
    int64_t outer = 1;
    for (int i = 0; i < dim; ++i) outer *= x->shape[i];
    int64_t dim_size = x->shape[dim];
    int64_t inner = 1;
    for (int i = dim + 1; i < ndim; ++i) inner *= x->shape[i];
    int dt = fast_cpb_dtype_id(x->dtype());
    if (dt == 0) {
        cuda_fast_cumprod_bwd(
            x->mem_ptr, dy->mem_ptr, out->mem_ptr, nullptr,
            outer, dim_size, inner, 0);
    } else {
        auto tmp = runtime_executor().alloc_temp(static_cast<size_t>(out->num) * sizeof(float));
        cuda_fast_cumprod_bwd(
            x->mem_ptr, dy->mem_ptr, out->mem_ptr, static_cast<float*>(tmp.ptr),
            outer, dim_size, inner, dt);
    }
#else
    USER_ERROR << "fast_cumprod_bwd requires CUDA";
#endif
}

void FastCumprodBwdOp::grads(Var** douts, VarPtr* dins) {
    Var* dout = douts[0];
    if (!dout) return;
    check_fast_scan_saved_watches(saved_watches);
    static auto make_scan = op_constructor<VarPtr, Var*, int, int, bool, bool>("scan");
    static auto make_affine = op_constructor<VarPtr, Var*, Var*, int, bool>("scan");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, int, bool>("reduce");
    static auto make_broadcast = op_constructor<VarPtr, Var*, Var*, NanoVector>("broadcast_to");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_reindex = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&,
                                              float64, vector<string>&&, vector<Var*>&&>("reindex");

    auto slice_axis = [&](Var* v, int64 start, int64 stop) -> VarPtr {
        NanoVector sh;
        for (size_t i = 0; i < v->shape.size(); ++i)
            sh.push_back(static_cast<int>(i) == dim ? (stop - start) : v->shape[i]);
        vector<string> indices;
        indices.reserve(sh.size());
        for (size_t i = 0; i < sh.size(); ++i)
            indices.push_back("i" + std::to_string(i));
        if (start != 0) indices[dim] += "+" + std::to_string(start);
        return make_reindex(v, sh, move(indices), 0.0, {}, {});
    };
    auto pad_axis = [&](Var* v, int64 left_pad, int64 out_len) -> VarPtr {
        NanoVector sh;
        for (size_t i = 0; i < v->shape.size(); ++i)
            sh.push_back(static_cast<int>(i) == dim ? out_len : v->shape[i]);
        vector<string> indices;
        indices.reserve(sh.size());
        for (size_t i = 0; i < sh.size(); ++i)
            indices.push_back("i" + std::to_string(i));
        if (left_pad != 0) indices[dim] += "-" + std::to_string(left_pad);
        return make_reindex(v, sh, move(indices), 0.0, {}, {});
    };
    auto zero_like = [&](Var* v) -> VarPtr {
        vector<string> indices;
        indices.reserve(v->shape.size());
        for (size_t i = 0; i < v->shape.size(); ++i)
            indices.push_back("i" + std::to_string(i));
        vector<string> ofd = {"1"};
        return make_reindex(v, v->shape, move(indices), 0.0, move(ofd), {});
    };

    const NanoString orig_dt = x->dtype();
    const bool need_x = !x->is_stop_grad();
    const bool need_dy = !dy->is_stop_grad();
    if (!need_x && !need_dy) return;

    const int64 L = x->shape[dim];
    if (L <= 1) {
        if (need_dy) {
            dins[1] = (dout->dtype() != orig_dt) ? make_unary(dout, orig_dt) : VarPtr(dout);
        }
        if (need_x) {
            dins[0] = zero_like(x);
        }
        return;
    }

    const bool widen = (orig_dt == ns_float16 || orig_dt == ns_bfloat16);
    const NanoString work_dt = widen ? ns_float32 : orig_dt;
    VarPtr x_w = widen ? make_unary(x, work_dt) : VarPtr();
    VarPtr dy_w = widen ? make_unary(dy, work_dt) : VarPtr();
    VarPtr g_w = (dout->dtype() != work_dt) ? make_unary(dout, work_dt) : VarPtr();
    Var* xv = x_w ? x_w.ptr : x;
    Var* dyv = dy_w ? dy_w.ptr : dy;
    Var* gv = g_w ? g_w.ptr : dout;

    // Unified division-free polynomial differentiation (sliced ScanOp recurrence)
    // with per-fiber exact power-of-2 exponent balancing on range hazards:
    //   Given integer exponents E_k ~= log2(|y_k|) and step differences
    //   e_k = E_k - E_{k-1} (with E_{-1} = 0), exact stop-grad powers of two
    //   scale_y = 2^{E_k} and inv_step = 2^{-e_k} satisfy:
    //     cumprod(x * inv_step)_k = y_k * 2^{-E_k} in [0.5, 2.0]
    //     <y(x), dy> = <cumprod(x * inv_step), dy * scale_y>
    //   Because every scaling factor is a stop-grad exact power of two, the
    //   entire differentiable graph is a pure multilinear polynomial in
    //   (x, dy, g) with ZERO divisions by x at 2nd, 3rd, 4th, and higher orders.
    //   Default per-fiber scales are (1, 1); exact power-of-2 balancing activates
    //   per-fiber (independently for d_dy and dx) only when a non-negative
    //   stop-grad probe detects an unscaled overflow, output underflow, or causal
    //   intermediate hazard AND the scaled form is admissible (normal finite
    //   nonzero x and cumprod(x), finite active inputs, normal 2^{-e_k} and 2^{E_k},
    //   finite non-underflowing g * 2^{-e_k}, finite non-underflowing active
    //   dy[1:] * 2^{E_k} for dx, and finite `< inf` scaled intermediates/outputs).
    VarPtr one_f = make_number(1.0f, xv);
    VarPtr zero_f = make_number(0.0f, xv);
    VarPtr min_norm = make_number(std::numeric_limits<float>::min(), xv);
    VarPtr inf_v = make_number(std::numeric_limits<float>::infinity(), xv);
    VarPtr thresh_f = make_number(0.75f, xv);
    VarPtr inv_ln2 = make_number(1.4426950408889634f, xv);

    auto band = [&](Var* a, Var* b) -> VarPtr { return make_binary(a, b, ns_logical_and); };
    auto bor = [&](Var* a, Var* b) -> VarPtr { return make_binary(a, b, ns_logical_or); };
    auto bnot = [&](Var* a) -> VarPtr { return make_unary(a, ns_logical_not); };
    auto is_fin_nn = [&](Var* v) -> VarPtr { return make_binary(v, inf_v.ptr, ns_less); };
    auto is_ge_mn = [&](Var* v) -> VarPtr { return make_binary(v, min_norm.ptr, ns_greater_equal); };
    auto is_lt_mn = [&](Var* v) -> VarPtr { return make_binary(v, min_norm.ptr, ns_less); };
    auto all_fiber = [&](Var* cond) -> VarPtr {
        VarPtr c_i32 = make_unary(cond, ns_int32);
        VarPtr r = make_reduce(c_i32.ptr, ns_minimum, dim, true);
        VarPtr z_i32 = make_number(0.0f, r.ptr);
        VarPtr ok_r = make_binary(r.ptr, z_i32.ptr, ns_greater);
        return make_broadcast(ok_r.ptr, xv, NanoVector{});
    };
    auto any_fiber = [&](Var* cond) -> VarPtr {
        VarPtr c_i32 = make_unary(cond, ns_int32);
        VarPtr r = make_reduce(c_i32.ptr, ns_maximum, dim, true);
        VarPtr z_i32 = make_number(0.0f, r.ptr);
        VarPtr ok_r = make_binary(r.ptr, z_i32.ptr, ns_greater);
        return make_broadcast(ok_r.ptr, xv, NanoVector{});
    };
    auto pow2_from_int = [&](Var* e_int) -> VarPtr {
        VarPtr z_i = make_number(0.0f, e_int);
        VarPtr is_neg = make_binary(e_int, z_i.ptr, ns_less);
        VarPtr neg_e = make_unary(e_int, ns_negative);
        VarPtr mag = make_ternary(is_neg.ptr, neg_e.ptr, e_int);
        VarPtr res = one_f;
        for (int b = 0; b < 7; ++b) {
            const int bit = 1 << b;
            VarPtr bit_v = make_number(static_cast<float>(bit), e_int);
            VarPtr masked = make_binary(mag.ptr, bit_v.ptr, ns_bitwise_and);
            VarPtr has_bit = make_binary(masked.ptr, z_i.ptr, ns_greater);
            VarPtr pos_fac = make_number(std::ldexp(1.0f, bit), xv);
            VarPtr neg_fac = make_number(std::ldexp(1.0f, -bit), xv);
            VarPtr fac = make_ternary(is_neg.ptr, neg_fac.ptr, pos_fac.ptr);
            VarPtr step = make_ternary(has_bit.ptr, fac.ptr, one_f.ptr);
            res = make_binary(res.ptr, step.ptr, ns_multiply);
        }
        return res;
    };

    // Non-negative stop-grad range probe for exponent-balanced admissibility and unscaled hazards.
    VarPtr ax = make_unary(xv, ns_abs);
    ax->set_stop_grad();
    VarPtr ag = make_unary(gv, ns_abs);
    ag->set_stop_grad();
    VarPtr ady;
    if (need_x) {
        ady = make_unary(dyv, ns_abs);
        ady->set_stop_grad();
    }

    VarPtr y_a = make_scan(ax.ptr, dim, ScanOp::Mul, false, false);
    VarPtr base_ok_dy = band(
        band(band(is_ge_mn(ax.ptr).ptr, is_fin_nn(ax.ptr).ptr).ptr,
             band(is_ge_mn(y_a.ptr).ptr, is_fin_nn(y_a.ptr).ptr).ptr).ptr,
        is_fin_nn(ag.ptr).ptr);
    VarPtr base_ok_dy_f = all_fiber(base_ok_dy.ptr);
    VarPtr ax_m = make_ternary(base_ok_dy_f.ptr, ax.ptr, one_f.ptr);
    VarPtr ya_m = make_ternary(base_ok_dy_f.ptr, y_a.ptr, one_f.ptr);
    VarPtr ag_m = make_ternary(base_ok_dy_f.ptr, ag.ptr, zero_f.ptr);

    VarPtr log2_y = make_binary(make_unary(ya_m.ptr, ns_log).ptr, inv_ln2.ptr, ns_multiply);
    VarPtr E_raw = make_unary(make_unary(log2_y.ptr, ns_round).ptr, ns_int32);
    VarPtr emin_i = make_number(-126.0f, E_raw.ptr);
    VarPtr emax_i = make_number(127.0f, E_raw.ptr);
    VarPtr zero_i = make_number(0.0f, E_raw.ptr);
    VarPtr E_clamped = make_binary(make_binary(E_raw.ptr, emin_i.ptr, ns_maximum).ptr, emax_i.ptr, ns_minimum);
    VarPtr E_prev = pad_axis(slice_axis(E_clamped.ptr, 0, L - 1).ptr, 1, L);
    VarPtr neg_e = make_binary(E_prev.ptr, E_clamped.ptr, ns_subtract);
    VarPtr e_ok = band(make_binary(neg_e.ptr, emin_i.ptr, ns_greater_equal).ptr,
                       make_binary(neg_e.ptr, emax_i.ptr, ns_less_equal).ptr);
    VarPtr e_ok_f = all_fiber(band(base_ok_dy_f.ptr, e_ok.ptr).ptr);

    VarPtr E_safe_i = make_ternary(e_ok_f.ptr, E_clamped.ptr, zero_i.ptr);
    VarPtr ne_safe_i = make_ternary(e_ok_f.ptr, neg_e.ptr, zero_i.ptr);
    VarPtr scale_y_cand = pow2_from_int(E_safe_i.ptr);
    VarPtr inv_step_cand = pow2_from_int(ne_safe_i.ptr);

    // Evaluate exponent-balanced non-negative probe (decoupled admissibility for d_dy vs dx).
    VarPtr xs_p = make_binary(ax_m.ptr, inv_step_cand.ptr, ns_multiply);
    VarPtr gs_p = make_binary(ag_m.ptr, inv_step_cand.ptr, ns_multiply);
    VarPtr g_active = make_binary(ag_m.ptr, zero_f.ptr, ns_greater);
    VarPtr gs_ok = band(is_fin_nn(gs_p.ptr).ptr,
                        bor(bnot(g_active.ptr).ptr, is_ge_mn(gs_p.ptr).ptr).ptr);
    VarPtr ps_p = make_scan(xs_p.ptr, dim, ScanOp::Mul, false, true);
    VarPtr gps_p = make_binary(gs_p.ptr, ps_p.ptr, ns_multiply);
    VarPtr us_p = make_affine(xs_p.ptr, gps_p.ptr, dim, false);
    VarPtr s_ok_common = band(band(e_ok_f.ptr, gs_ok.ptr).ptr,
                              band(band(is_fin_nn(ps_p.ptr).ptr, is_fin_nn(gps_p.ptr).ptr).ptr,
                                   is_fin_nn(us_p.ptr).ptr).ptr);

    VarPtr d_dy_s_p, s_safe_dy;
    if (need_dy) {
        d_dy_s_p = make_binary(us_p.ptr, scale_y_cand.ptr, ns_multiply);
        s_safe_dy = all_fiber(band(s_ok_common.ptr, is_fin_nn(d_dy_s_p.ptr).ptr).ptr);
    }

    VarPtr ady_m, ady_tail_pad, has_dy_suff, dys_p, ghs_pad_p, dxs_p, s_safe_x;
    if (need_x) {
        VarPtr ady_fin_f = all_fiber(band(e_ok_f.ptr, is_fin_nn(ady.ptr).ptr).ptr);
        ady_m = make_ternary(ady_fin_f.ptr, ady.ptr, zero_f.ptr);
        ady_tail_pad = pad_axis(slice_axis(ady_m.ptr, 1, L).ptr, 1, L);
        VarPtr has_g_pref = make_binary(make_scan(ag_m.ptr, dim, ScanOp::Max, false, false).ptr, zero_f.ptr, ns_greater);
        has_dy_suff = make_binary(make_scan(ady_tail_pad.ptr, dim, ScanOp::Max, true, false).ptr, zero_f.ptr, ns_greater);
        dys_p = make_binary(ady_m.ptr, scale_y_cand.ptr, ns_multiply);
        // Active dy[1:] entries with nonzero prefix g must not underflow when scaled by 2^{E_k};
        // dy[0] is structurally unused in dx and excluded from underflow rejection.
        VarPtr dy_active = band(make_binary(ady_tail_pad.ptr, zero_f.ptr, ns_greater).ptr, has_g_pref.ptr);
        VarPtr dys_ok = band(is_fin_nn(dys_p.ptr).ptr,
                             bor(bnot(dy_active.ptr).ptr, is_ge_mn(dys_p.ptr).ptr).ptr);

        VarPtr hs_p = make_affine(xs_p.ptr, dys_p.ptr, dim, true);
        VarPtr hs_tail = slice_axis(hs_p.ptr, 1, L);
        VarPtr dx_hs = pad_axis(make_binary(hs_tail.ptr, slice_axis(us_p.ptr, 0, L - 1).ptr, ns_multiply).ptr, 1, L);
        VarPtr ghs_tail = make_binary(slice_axis(gs_p.ptr, 1, L).ptr, hs_tail.ptr, ns_multiply);
        VarPtr dhps_head = make_affine(slice_axis(xs_p.ptr, 0, L - 1).ptr, ghs_tail.ptr, dim, true);
        VarPtr dx_ps = pad_axis(make_binary(slice_axis(ps_p.ptr, 0, L - 1).ptr, dhps_head.ptr, ns_multiply).ptr, 0, L);
        dxs_p = make_binary(make_binary(dx_ps.ptr, dx_hs.ptr, ns_add).ptr, inv_step_cand.ptr, ns_multiply);
        ghs_pad_p = pad_axis(ghs_tail.ptr, 1, L);
        VarPtr dhps_pad = pad_axis(dhps_head.ptr, 0, L);
        VarPtr s_x_ok = band(
            band(band(ady_fin_f.ptr, s_ok_common.ptr).ptr,
                 band(dys_ok.ptr, is_fin_nn(hs_p.ptr).ptr).ptr).ptr,
            band(band(is_fin_nn(ghs_pad_p.ptr).ptr, is_fin_nn(dhps_pad.ptr).ptr).ptr,
                 is_fin_nn(dxs_p.ptr).ptr).ptr);
        s_safe_x = all_fiber(s_x_ok.ptr);
    }

    // Evaluate unscaled non-negative probe + causal envelopes for d_dy and dx independently.
    VarPtr s_safe_any = (need_dy && need_x) ? bor(s_safe_dy.ptr, s_safe_x.ptr)
                                            : (need_dy ? s_safe_dy : s_safe_x);
    VarPtr ax_s = make_ternary(s_safe_any.ptr, ax.ptr, one_f.ptr);
    VarPtr ya_s = make_ternary(s_safe_any.ptr, ya_m.ptr, one_f.ptr);
    VarPtr ag_s = make_ternary(s_safe_any.ptr, ag.ptr, zero_f.ptr);
    VarPtr gs_s = make_ternary(s_safe_any.ptr, gs_p.ptr, zero_f.ptr);
    VarPtr p_b = make_scan(ax_s.ptr, dim, ScanOp::Mul, false, true);
    VarPtr gp_b = make_binary(ag_s.ptr, p_b.ptr, ns_multiply);
    VarPtr u_b = make_affine(ax_s.ptr, gp_b.ptr, dim, false);

    VarPtr gp_under = band(band(is_ge_mn(ag_s.ptr).ptr, is_ge_mn(p_b.ptr).ptr).ptr,
                           is_lt_mn(gp_b.ptr).ptr);
    VarPtr gs_for_min = make_ternary(is_ge_mn(gs_s.ptr).ptr, gs_s.ptr, inf_v.ptr);
    VarPtr min_gs_pref = make_scan(gs_for_min.ptr, dim, ScanOp::Min, false, false);
    VarPtr max_gs_pref = make_scan(gs_s.ptr, dim, ScanOp::Max, false, false);
    VarPtr min_gs_fin = make_ternary(is_fin_nn(min_gs_pref.ptr).ptr, min_gs_pref.ptr, zero_f.ptr);
    VarPtr u_env_under = band(is_fin_nn(min_gs_pref.ptr).ptr,
                              is_lt_mn(make_binary(ya_s.ptr, min_gs_fin.ptr, ns_multiply).ptr).ptr);
    VarPtr u_env_over = band(is_ge_mn(max_gs_pref.ptr).ptr,
                             bnot(is_fin_nn(make_binary(ya_s.ptr, max_gs_pref.ptr, ns_multiply).ptr).ptr).ptr);

    VarPtr b_bad_u = bor(
        bor(bor(bnot(is_fin_nn(p_b.ptr).ptr).ptr, bnot(is_fin_nn(gp_b.ptr).ptr).ptr).ptr,
            bnot(is_fin_nn(u_b.ptr).ptr).ptr).ptr,
        bor(gp_under.ptr, bor(u_env_under.ptr, u_env_over.ptr).ptr).ptr);

    VarPtr scale_y_dy, inv_step_dy;
    if (need_dy) {
        VarPtr u_under = band(is_ge_mn(d_dy_s_p.ptr).ptr,
                              make_binary(u_b.ptr, make_binary(thresh_f.ptr, d_dy_s_p.ptr, ns_multiply).ptr, ns_less).ptr);
        VarPtr b_hazard_dy = any_fiber(bor(b_bad_u.ptr, u_under.ptr).ptr);
        VarPtr use_scale_dy = band(s_safe_dy.ptr, b_hazard_dy.ptr);
        scale_y_dy = make_ternary(use_scale_dy.ptr, scale_y_cand.ptr, one_f.ptr);
        inv_step_dy = make_ternary(use_scale_dy.ptr, inv_step_cand.ptr, one_f.ptr);
        scale_y_dy->set_stop_grad();
        inv_step_dy->set_stop_grad();
    }

    VarPtr scale_y_x, inv_step_x;
    if (need_x) {
        VarPtr ax_sx = make_ternary(s_safe_x.ptr, ax.ptr, one_f.ptr);
        VarPtr ya_sx = make_ternary(s_safe_x.ptr, ya_m.ptr, one_f.ptr);
        VarPtr ag_sx = make_ternary(s_safe_x.ptr, ag.ptr, zero_f.ptr);
        VarPtr gs_sx = make_ternary(s_safe_x.ptr, gs_p.ptr, zero_f.ptr);
        VarPtr ady_sx = make_ternary(s_safe_x.ptr, ady_m.ptr, zero_f.ptr);
        VarPtr dys_sx = make_ternary(s_safe_x.ptr, dys_p.ptr, zero_f.ptr);
        VarPtr ghs_sx = make_ternary(s_safe_x.ptr, ghs_pad_p.ptr, zero_f.ptr);
        VarPtr h_b = make_affine(ax_sx.ptr, ady_sx.ptr, dim, true);
        VarPtr h_b_tail = slice_axis(h_b.ptr, 1, L);
        VarPtr u_b_head = slice_axis(u_b.ptr, 0, L - 1);
        VarPtr dx_h_b = pad_axis(make_binary(h_b_tail.ptr, u_b_head.ptr, ns_multiply).ptr, 1, L);

        VarPtr ag_tail = slice_axis(ag_sx.ptr, 1, L);
        VarPtr gh_b_tail = make_binary(ag_tail.ptr, h_b_tail.ptr, ns_multiply);
        VarPtr dh_p_b_head = make_affine(slice_axis(ax_sx.ptr, 0, L - 1).ptr, gh_b_tail.ptr, dim, true);
        VarPtr dx_p_b = pad_axis(make_binary(slice_axis(p_b.ptr, 0, L - 1).ptr, dh_p_b_head.ptr, ns_multiply).ptr, 0, L);
        VarPtr dx_b = make_binary(dx_p_b.ptr, dx_h_b.ptr, ns_add);

        VarPtr gh_b_pad = pad_axis(gh_b_tail.ptr, 1, L);
        VarPtr h_b_tail_pad = pad_axis(h_b_tail.ptr, 1, L);
        VarPtr dh_p_b_pad = pad_axis(dh_p_b_head.ptr, 0, L);
        VarPtr b_nonfin = bor(
            bor(bnot(is_fin_nn(h_b.ptr).ptr).ptr, bnot(is_fin_nn(gh_b_pad.ptr).ptr).ptr).ptr,
            bor(bnot(is_fin_nn(dh_p_b_pad.ptr).ptr).ptr, bnot(is_fin_nn(dx_b.ptr).ptr).ptr).ptr);
        VarPtr dx_under = band(is_ge_mn(dxs_p.ptr).ptr,
                               make_binary(dx_b.ptr, make_binary(thresh_f.ptr, dxs_p.ptr, ns_multiply).ptr, ns_less).ptr);
        VarPtr gh_under = band(
            band(is_ge_mn(ag_sx.ptr).ptr, is_ge_mn(h_b_tail_pad.ptr).ptr).ptr,
            band(is_lt_mn(gh_b_pad.ptr).ptr, is_ge_mn(ghs_sx.ptr).ptr).ptr);

        VarPtr dys_for_min = make_ternary(is_ge_mn(dys_sx.ptr).ptr, dys_sx.ptr, inf_v.ptr);
        VarPtr min_dys_suff = make_scan(dys_for_min.ptr, dim, ScanOp::Min, true, false);
        VarPtr max_dys_suff = make_scan(dys_sx.ptr, dim, ScanOp::Max, true, false);
        VarPtr min_dys_fin = make_ternary(is_fin_nn(min_dys_suff.ptr).ptr, min_dys_suff.ptr, zero_f.ptr);
        VarPtr h_env_under = band(is_fin_nn(min_dys_suff.ptr).ptr,
                                  is_lt_mn(make_binary(min_dys_fin.ptr, ya_sx.ptr, ns_divide).ptr).ptr);
        VarPtr h_env_over = band(is_ge_mn(max_dys_suff.ptr).ptr,
                                 bnot(is_fin_nn(make_binary(max_dys_suff.ptr, ya_sx.ptr, ns_divide).ptr).ptr).ptr);

        VarPtr gs_min_dys = make_binary(gs_sx.ptr, min_dys_fin.ptr, ns_multiply);
        VarPtr gs_min_ok = band(band(is_ge_mn(gs_sx.ptr).ptr, is_fin_nn(min_dys_suff.ptr).ptr).ptr,
                                is_ge_mn(gs_min_dys.ptr).ptr);
        VarPtr ghs_for_min = make_ternary(is_ge_mn(ghs_sx.ptr).ptr, ghs_sx.ptr, inf_v.ptr);
        VarPtr g_term_min = make_ternary(gs_min_ok.ptr, gs_min_dys.ptr, ghs_for_min.ptr);
        VarPtr min_dhp_suff = make_scan(g_term_min.ptr, dim, ScanOp::Min, true, true);
        VarPtr max_dhp_suff = make_scan(ghs_sx.ptr, dim, ScanOp::Max, true, true);
        VarPtr min_dhp_fin = make_ternary(is_fin_nn(min_dhp_suff.ptr).ptr, min_dhp_suff.ptr, zero_f.ptr);
        VarPtr max_dhp_pos = make_ternary(is_ge_mn(max_dhp_suff.ptr).ptr, max_dhp_suff.ptr, zero_f.ptr);
        VarPtr dhp_env_under = band(is_fin_nn(min_dhp_suff.ptr).ptr,
                                    is_lt_mn(make_binary(min_dhp_fin.ptr, ya_sx.ptr, ns_divide).ptr).ptr);
        VarPtr dhp_env_over = band(is_ge_mn(max_dhp_suff.ptr).ptr,
                                   bnot(is_fin_nn(make_binary(max_dhp_pos.ptr, ya_sx.ptr, ns_divide).ptr).ptr).ptr);

        VarPtr b_bad_u_x = band(b_bad_u.ptr, has_dy_suff.ptr);
        VarPtr env_x_bad = bor(bor(h_env_under.ptr, h_env_over.ptr).ptr,
                               bor(dhp_env_under.ptr, dhp_env_over.ptr).ptr);
        VarPtr b_bad_x = bor(b_bad_u_x.ptr,
                             bor(bor(b_nonfin.ptr, bor(dx_under.ptr, gh_under.ptr).ptr).ptr,
                                 env_x_bad.ptr).ptr);
        VarPtr b_hazard_x = any_fiber(b_bad_x.ptr);
        VarPtr use_scale_x = band(s_safe_x.ptr, b_hazard_x.ptr);
        scale_y_x = make_ternary(use_scale_x.ptr, scale_y_cand.ptr, one_f.ptr);
        inv_step_x = make_ternary(use_scale_x.ptr, inv_step_cand.ptr, one_f.ptr);
        scale_y_x->set_stop_grad();
        inv_step_x->set_stop_grad();
    }

    // Unified division-free polynomial ScanOp recurrence (zero divisions by x).
    if (need_dy) {
        VarPtr x_sd = make_binary(xv, inv_step_dy.ptr, ns_multiply);
        VarPtr g_sd = make_binary(gv, inv_step_dy.ptr, ns_multiply);
        VarPtr p_d = make_scan(x_sd.ptr, dim, ScanOp::Mul, false, true);
        VarPtr u_d = make_affine(x_sd.ptr, make_binary(g_sd.ptr, p_d.ptr, ns_multiply).ptr, dim, false);
        VarPtr d_dy = make_binary(u_d.ptr, scale_y_dy.ptr, ns_multiply);
        dins[1] = widen ? make_unary(d_dy.ptr, orig_dt) : move(d_dy);
    }
    if (need_x) {
        VarPtr x_sx = make_binary(xv, inv_step_x.ptr, ns_multiply);
        VarPtr g_sx = make_binary(gv, inv_step_x.ptr, ns_multiply);
        VarPtr dy_sx = make_binary(dyv, scale_y_x.ptr, ns_multiply);
        VarPtr p_x = make_scan(x_sx.ptr, dim, ScanOp::Mul, false, true);
        VarPtr u_x = make_affine(x_sx.ptr, make_binary(g_sx.ptr, p_x.ptr, ns_multiply).ptr, dim, false);
        VarPtr h = make_affine(x_sx.ptr, dy_sx.ptr, dim, true);
        VarPtr h_tail = slice_axis(h.ptr, 1, L);
        VarPtr u_head = slice_axis(u_x.ptr, 0, L - 1);
        VarPtr dx_h_tail = make_binary(h_tail.ptr, u_head.ptr, ns_multiply);
        VarPtr dx_h = pad_axis(dx_h_tail.ptr, 1, L);

        VarPtr g_tail = slice_axis(g_sx.ptr, 1, L);
        VarPtr gh_tail = make_binary(g_tail.ptr, h_tail.ptr, ns_multiply);
        VarPtr x_head = slice_axis(x_sx.ptr, 0, L - 1);
        VarPtr dh_p_head = make_affine(x_head.ptr, gh_tail.ptr, dim, true);
        VarPtr p_head = slice_axis(p_x.ptr, 0, L - 1);
        VarPtr dx_p_head = make_binary(p_head.ptr, dh_p_head.ptr, ns_multiply);
        VarPtr dx_p = pad_axis(dx_p_head.ptr, 0, L);

        VarPtr dx = make_binary(make_binary(dx_p.ptr, dx_h.ptr, ns_add).ptr, inv_step_x.ptr, ns_multiply);
        dins[0] = widen ? make_unary(dx.ptr, orig_dt) : move(dx);
    }
}

} // namespace jittor
