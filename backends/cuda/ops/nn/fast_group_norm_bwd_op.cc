// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_group_norm_bwd_op.h"
#include "core/executor.h"
#include "core/var.h"
#include "core/var_slices.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_gnb_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

static inline bool fast_gnb_var_grad_off(const Var* v) {
    return !v || v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
}

FastGroupNormBwdOp::FastGroupNormBwdOp(
    vector<Var*>&& inputs, int64 num_groups,
    bool has_w, bool has_b, float64 w_scalar, float64 b_scalar,
    int act_kind, bool need_dx, bool need_dw, bool need_db
) : dy(nullptr), x(nullptr), mean(nullptr), rstd(nullptr),
    weight(nullptr), bias(nullptr), dx(nullptr), dw(nullptr), db(nullptr),
    num_groups(num_groups), w_scalar(static_cast<float>(w_scalar)),
    b_scalar(static_cast<float>(b_scalar)), act_kind(act_kind),
    has_w(has_w), has_b(has_b), need_dx(need_dx), need_dw(need_dw), need_db(need_db) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_group_norm_bwd requires CUDA";
    USER_CHECK(num_groups > 0) << "fast_group_norm_bwd num_groups must be positive";
    USER_CHECK(act_kind >= 0 && act_kind <= 3) << "fast_group_norm_bwd invalid act_kind";
    const size_t expected_in = 4u + (has_w ? 1u : 0u) + (has_b ? 1u : 0u);
    USER_CHECK(inputs.size() == expected_in) << "fast_group_norm_bwd unexpected input count";
    dy = inputs[0];
    x = inputs[1];
    mean = inputs[2];
    rstd = inputs[3];
    size_t idx = 4;
    if (has_w) weight = inputs[idx++];
    if (has_b) bias = inputs[idx++];

    int dt = fast_gnb_dtype_id(x->dtype());
    USER_CHECK(dt >= 0 && dy->dtype() == x->dtype()) << "fast_group_norm_bwd dtype mismatch";
    USER_CHECK(mean->dtype() == ns_float32 && rstd->dtype() == ns_float32)
        << "fast_group_norm_bwd mean/rstd must be float32";
    if (weight) USER_CHECK(weight->dtype() == x->dtype()) << "fast_group_norm_bwd weight dtype mismatch";
    if (bias) USER_CHECK(bias->dtype() == x->dtype()) << "fast_group_norm_bwd bias dtype mismatch";

    const bool c_dy = !dy->is_contiguous();
    const bool c_x = !x->is_contiguous();
    const bool c_m = !mean->is_contiguous();
    const bool c_r = !rstd->is_contiguous();
    const bool c_w = weight && !weight->is_contiguous();
    const bool c_b = bias && !bias->is_contiguous();
    if (c_dy || c_x || c_m || c_r || c_w || c_b) {
        VarPtr dyc = c_dy ? contiguous_storage(dy) : VarPtr();
        VarPtr xc = c_x ? contiguous_storage(x) : VarPtr();
        VarPtr mc = c_m ? contiguous_storage(mean) : VarPtr();
        VarPtr rc = c_r ? contiguous_storage(rstd) : VarPtr();
        VarPtr wc = c_w ? contiguous_storage(weight) : VarPtr();
        VarPtr bc = c_b ? contiguous_storage(bias) : VarPtr();
        vector<Var*> cin;
        cin.reserve(expected_in);
        cin.push_back(dyc ? dyc.ptr : dy);
        cin.push_back(xc ? xc.ptr : x);
        cin.push_back(mc ? mc.ptr : mean);
        cin.push_back(rc ? rc.ptr : rstd);
        if (has_w) cin.push_back(wc ? wc.ptr : weight);
        if (has_b) cin.push_back(bc ? bc.ptr : bias);
        static auto ctor = op_constructor<
            vector<VarPtr>, vector<Var*>&&, int64,
            bool, bool, float64, float64,
            int, bool, bool, bool>("fast_group_norm_bwd");
        auto res = ctor(
            std::move(cin), num_groups, has_w, has_b, w_scalar, b_scalar,
            act_kind, need_dx, need_dw, need_db);
        for (auto& out_vp : res) forward(out_vp);
        return;
    }

    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    if (need_dx) dx = create_output(nullptr, x->dtype());
    if (need_dw) dw = create_output(nullptr, x->dtype());
    if (need_db) db = create_output(nullptr, x->dtype());
    if (!runtime_flag_no_grad()) {
        const bool any_diff = !fast_gnb_var_grad_off(dy) || !fast_gnb_var_grad_off(x)
            || !fast_gnb_var_grad_off(weight) || !fast_gnb_var_grad_off(bias);
        if (any_diff) {
            set_flag(OpFlags::_grads);
            dy->set_flag(VarFlags::_needed_by_backward);
            x->set_flag(VarFlags::_needed_by_backward);
            mean->set_flag(VarFlags::_needed_by_backward);
            rstd->set_flag(VarFlags::_needed_by_backward);
            if (weight) weight->set_flag(VarFlags::_needed_by_backward);
            if (bias) bias->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

void FastGroupNormBwdOp::infer_shape() {
    USER_CHECK(x->shape.size() >= 2 && dy->shape == x->shape)
        << "fast_group_norm_bwd shape mismatch";
    const int64 N = x->shape[0];
    const int64 C = x->shape[1];
    USER_CHECK(C >= 0 && num_groups > 0 && (C % num_groups) == 0)
        << "fast_group_norm_bwd channels must be divisible by num_groups";
    const int64 rows = (N > 0 && C > 0) ? (N * num_groups) : 0;
    USER_CHECK(mean->shape.size() == 1 && mean->shape[0] == 2 * rows)
        << "fast_group_norm_bwd mean shape mismatch";
    USER_CHECK(rstd->shape.size() == 1 && rstd->shape[0] == rows)
        << "fast_group_norm_bwd rstd shape mismatch";
    if (weight) {
        USER_CHECK(weight->shape.size() == 1 && weight->shape[0] == C)
            << "fast_group_norm_bwd weight shape mismatch";
    }
    if (bias) {
        USER_CHECK(bias->shape.size() == 1 && bias->shape[0] == C)
            << "fast_group_norm_bwd bias shape mismatch";
    }
    if (dx) dx->set_shape(x->shape);
    if (dw) dw->set_shape(NanoVector(C));
    if (db) db->set_shape(NanoVector(C));
}

void FastGroupNormBwdOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    const int64_t N = x->shape[0];
    const int64_t C = x->shape[1];
    if (C <= 0) return;
    int64_t spatial = 1;
    for (size_t i = 2; i < x->shape.size(); ++i) spatial *= x->shape[i];
    int dt = fast_gnb_dtype_id(x->dtype());
    if (N <= 0 || spatial <= 0) {
        cuda_fast_group_norm_bwd(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, dw ? dw->mem_ptr : nullptr, db ? db->mem_ptr : nullptr,
            nullptr, nullptr, N, C, spatial, num_groups,
            w_scalar, b_scalar, act_kind, dt);
        return;
    }
    const int64_t planes = N * C;
    const int64_t rows = N * num_groups;
    auto tmp_plane = runtime_executor().alloc_temp(static_cast<size_t>(2 * planes) * sizeof(float));
    auto tmp_coef = dx
        ? runtime_executor().alloc_temp(static_cast<size_t>(2 * rows) * sizeof(float))
        : Allocation{};
    cuda_fast_group_norm_bwd(
        dy->mem_ptr, x->mem_ptr,
        weight ? weight->mem_ptr : nullptr,
        bias ? bias->mem_ptr : nullptr,
        static_cast<const float*>(mean->mem_ptr),
        static_cast<const float*>(rstd->mem_ptr),
        dx ? dx->mem_ptr : nullptr,
        dw ? dw->mem_ptr : nullptr,
        db ? db->mem_ptr : nullptr,
        static_cast<float*>(tmp_plane.ptr),
        dx ? static_cast<float*>(tmp_coef.ptr) : nullptr,
        N, C, spatial, num_groups,
        w_scalar, b_scalar, act_kind, dt);
#else
    USER_ERROR << "fast_group_norm_bwd requires CUDA";
#endif
}

void FastGroupNormBwdOp::grads(Var** douts, VarPtr* dins) {
    size_t out_i = 0;
    Var* gg_x_in = need_dx ? douts[out_i++] : nullptr;
    Var* gg_w_in = need_dw ? douts[out_i++] : nullptr;
    Var* gg_b_in = need_db ? douts[out_i++] : nullptr;
    if (!gg_x_in && !gg_w_in && !gg_b_in) return;

    const int64 N = x->shape[0];
    const int64 C = x->shape[1];
    int64 spatial = 1;
    for (size_t i = 2; i < x->shape.size(); ++i) spatial *= x->shape[i];
    if (N <= 0 || C <= 0 || spatial <= 0) return;

    const int64 G = num_groups;
    const int64 cpg = C / G;
    const NanoString orig_dt = x->dtype();
    const bool widen = (orig_dt != ns_float32);

    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
    static auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");

    auto to_f32 = [&](Var* v) -> VarPtr {
        if (!v) return VarPtr();
        return v->dtype() == ns_float32 ? VarPtr(v) : make_unary(v, ns_float32);
    };
    auto finish = [&](VarPtr v) -> VarPtr {
        return widen ? make_unary(v.ptr, orig_dt) : v;
    };
    auto num = [&](float val, Var* like) -> VarPtr {
        return make_number(val, like);
    };

    const NanoVector gshape{N, G, cpg, spatial};
    const NanoVector stat_shape{N, G, 1, 1};
    const NanoVector ch_shape{1, G, cpg, 1};

    VarPtr xf = to_f32(x);
    VarPtr dyf = to_f32(dy);
    VarPtr xg = make_reshape(xf.ptr, gshape);
    VarPtr dyg = make_reshape(dyf.ptr, gshape);

    VarPtr mean2 = make_reshape(mean, NanoVector{N, G, 2});
    VarSlices s_ref(3), s_moff(3);
    for (int i = 0; i < 2; ++i) {
        s_ref.slices[i].slice = Slice{0, 0, 1, 7};
        s_moff.slices[i].slice = Slice{0, 0, 1, 7};
    }
    s_ref.slices[2].set_int(0);
    s_moff.slices[2].set_int(1);
    VarPtr ref_v = make_broadcast(make_reshape(make_getitem(mean2.ptr, std::move(s_ref)).ptr, stat_shape).ptr, gshape, NanoVector());
    VarPtr moff_v = make_broadcast(make_reshape(make_getitem(mean2.ptr, std::move(s_moff)).ptr, stat_shape).ptr, gshape, NanoVector());
    VarPtr rstd_v = make_broadcast(make_reshape(rstd, stat_shape).ptr, gshape, NanoVector());

    VarPtr xhat = make_binary(
        make_binary(make_binary(xg.ptr, ref_v.ptr, ns_subtract).ptr, moff_v.ptr, ns_subtract).ptr,
        rstd_v.ptr, ns_multiply);

    VarPtr wg = has_w
        ? make_broadcast(make_reshape(to_f32(weight).ptr, ch_shape).ptr, gshape, NanoVector())
        : num(w_scalar, xg.ptr);
    VarPtr bg = has_b
        ? make_broadcast(make_reshape(to_f32(bias).ptr, ch_shape).ptr, gshape, NanoVector())
        : num(b_scalar, xg.ptr);

    VarPtr d1, d2, dz;
    if (act_kind == 0) {
        dz = VarPtr(dyg);
    } else {
        VarPtr z = make_binary(make_binary(xhat.ptr, wg.ptr, ns_multiply).ptr, bg.ptr, ns_add);
        VarPtr zero_v = num(0.0f, xg.ptr);
        VarPtr one_v = num(1.0f, xg.ptr);
        if (act_kind == 1) {
            VarPtr sig = make_unary(z.ptr, ns_sigmoid);
            VarPtr om_sig = make_binary(one_v.ptr, sig.ptr, ns_subtract);
            d1 = make_binary(sig.ptr, make_binary(one_v.ptr, make_binary(z.ptr, om_sig.ptr, ns_multiply).ptr, ns_add).ptr, ns_multiply);
            VarPtr two_v = num(2.0f, xg.ptr);
            VarPtr one_m_2s = make_binary(one_v.ptr, make_binary(two_v.ptr, sig.ptr, ns_multiply).ptr, ns_subtract);
            d2 = make_binary(
                make_binary(sig.ptr, om_sig.ptr, ns_multiply).ptr,
                make_binary(two_v.ptr, make_binary(z.ptr, one_m_2s.ptr, ns_multiply).ptr, ns_add).ptr,
                ns_multiply);
        } else if (act_kind == 2) {
            d1 = make_ternary(make_binary(z.ptr, zero_v.ptr, ns_greater).ptr, one_v.ptr, zero_v.ptr);
            d2 = VarPtr(zero_v);
        } else {
            VarPtr sig = make_unary(z.ptr, ns_sigmoid);
            VarPtr om_sig = make_binary(one_v.ptr, sig.ptr, ns_subtract);
            d1 = make_binary(sig.ptr, om_sig.ptr, ns_multiply);
            VarPtr two_v = num(2.0f, xg.ptr);
            d2 = make_binary(d1.ptr, make_binary(one_v.ptr, make_binary(two_v.ptr, sig.ptr, ns_multiply).ptr, ns_subtract).ptr, ns_multiply);
        }
        dz = make_binary(dyg.ptr, d1.ptr, ns_multiply);
    }

    auto mean_g = [&](Var* t) -> VarPtr {
        VarPtr m = make_reduce(t, ns_mean, NanoVector{2, 3}, true);
        return make_broadcast(m.ptr, gshape, NanoVector());
    };
    auto sum_ch = [&](Var* t) -> VarPtr {
        VarPtr s_v = make_reduce(t, ns_add, NanoVector{0, 3}, false);
        return make_reshape(s_v.ptr, NanoVector(C));
    };

    VarPtr dxhat = make_binary(dz.ptr, wg.ptr, ns_multiply);
    VarPtr c2 = mean_g(make_binary(dxhat.ptr, xhat.ptr, ns_multiply).ptr);

    VarPtr u, u_xhat, u_proj;
    if (gg_x_in) {
        VarPtr ggxg = make_reshape(to_f32(gg_x_in).ptr, gshape);
        u = make_binary(ggxg.ptr, rstd_v.ptr, ns_multiply);
        VarPtr u_mean = mean_g(u.ptr);
        u_xhat = mean_g(make_binary(u.ptr, xhat.ptr, ns_multiply).ptr);
        u_proj = make_binary(
            make_binary(u.ptr, u_mean.ptr, ns_subtract).ptr,
            make_binary(xhat.ptr, u_xhat.ptr, ns_multiply).ptr,
            ns_subtract);
    }

    VarPtr ggwg = gg_w_in
        ? make_broadcast(make_reshape(to_f32(gg_w_in).ptr, ch_shape).ptr, gshape, NanoVector())
        : VarPtr();
    VarPtr ggbg = gg_b_in
        ? make_broadcast(make_reshape(to_f32(gg_b_in).ptr, ch_shape).ptr, gshape, NanoVector())
        : VarPtr();

    auto add_opt = [&](VarPtr a, VarPtr b) -> VarPtr {
        if (!a) return b;
        if (!b) return a;
        return make_binary(a.ptr, b.ptr, ns_add);
    };

    VarPtr d_dz;
    if (u_proj) d_dz = add_opt(std::move(d_dz), make_binary(u_proj.ptr, wg.ptr, ns_multiply));
    if (ggwg) d_dz = add_opt(std::move(d_dz), make_binary(ggwg.ptr, xhat.ptr, ns_multiply));
    if (ggbg) d_dz = add_opt(std::move(d_dz), ggbg);

    VarPtr d_z;
    if (act_kind != 0 && d_dz) {
        d_z = make_binary(make_binary(d_dz.ptr, dyg.ptr, ns_multiply).ptr, d2.ptr, ns_multiply);
    }

    if (!fast_gnb_var_grad_off(dy) && d_dz) {
        VarPtr d_dy = (act_kind == 0) ? d_dz : make_binary(d_dz.ptr, d1.ptr, ns_multiply);
        dins[0] = finish(make_reshape(d_dy.ptr, x->shape));
    }

    if (!fast_gnb_var_grad_off(x)) {
        VarPtr d_xhat;
        if (u) {
            VarPtr neg_u_c2 = make_unary(make_binary(u.ptr, c2.ptr, ns_multiply).ptr, ns_negative);
            VarPtr neg_dxh_ux = make_unary(make_binary(dxhat.ptr, u_xhat.ptr, ns_multiply).ptr, ns_negative);
            d_xhat = add_opt(std::move(neg_u_c2), std::move(neg_dxh_ux));
        }
        if (ggwg) {
            d_xhat = add_opt(std::move(d_xhat), make_binary(dz.ptr, ggwg.ptr, ns_multiply));
        }
        if (d_z) {
            d_xhat = add_opt(std::move(d_xhat), make_binary(d_z.ptr, wg.ptr, ns_multiply));
        }
        VarPtr total_dx;
        if (d_xhat) {
            VarPtr m1 = mean_g(d_xhat.ptr);
            VarPtr m2 = mean_g(make_binary(d_xhat.ptr, xhat.ptr, ns_multiply).ptr);
            VarPtr proj = make_binary(
                make_binary(d_xhat.ptr, m1.ptr, ns_subtract).ptr,
                make_binary(xhat.ptr, m2.ptr, ns_multiply).ptr,
                ns_subtract);
            total_dx = make_binary(rstd_v.ptr, proj.ptr, ns_multiply);
        }
        if (u_proj) {
            VarPtr coef_r = mean_g(make_binary(u_proj.ptr, dxhat.ptr, ns_multiply).ptr);
            VarPtr dx_r = make_unary(
                make_binary(make_binary(rstd_v.ptr, xhat.ptr, ns_multiply).ptr, coef_r.ptr, ns_multiply).ptr,
                ns_negative);
            total_dx = add_opt(std::move(total_dx), std::move(dx_r));
        }
        if (total_dx) {
            dins[1] = finish(make_reshape(total_dx.ptr, x->shape));
        }
    }

    size_t in_i = 4;
    if (has_w) {
        if (!fast_gnb_var_grad_off(weight)) {
            VarPtr dw_acc;
            if (u_proj) dw_acc = add_opt(std::move(dw_acc), make_binary(u_proj.ptr, dz.ptr, ns_multiply));
            if (d_z) dw_acc = add_opt(std::move(dw_acc), make_binary(d_z.ptr, xhat.ptr, ns_multiply));
            if (dw_acc) dins[in_i] = finish(sum_ch(dw_acc.ptr));
        }
        ++in_i;
    }
    if (has_b) {
        if (!fast_gnb_var_grad_off(bias) && d_z) {
            dins[in_i] = finish(sum_ch(d_z.ptr));
        }
    }
}

} // namespace jittor
