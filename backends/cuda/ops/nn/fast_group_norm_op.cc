// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include "ops/nn/fast_group_norm_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

static inline int fast_gn_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

static inline bool fast_gn_var_grad_off(const Var* v) {
    return !v || v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled);
}

FastGroupNormOp::FastGroupNormOp(
    vector<Var*>&& inputs, int64 num_groups, float64 eps,
    bool has_w, bool has_b, float64 w_scalar, float64 b_scalar, int act_kind
) : x(nullptr), weight(nullptr), bias(nullptr),
    y(nullptr), mean(nullptr), rstd(nullptr),
    num_groups(num_groups), eps(static_cast<float>(eps)),
    w_scalar(static_cast<float>(w_scalar)), b_scalar(static_cast<float>(b_scalar)),
    act_kind(act_kind), has_w(has_w), has_b(has_b), need_saved(false) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_group_norm requires CUDA";
    const size_t expected_in = 1u + (has_w ? 1u : 0u) + (has_b ? 1u : 0u);
    USER_CHECK(inputs.size() == expected_in) << "fast_group_norm unexpected input count";
    USER_CHECK(num_groups > 0) << "fast_group_norm num_groups must be positive";
    USER_CHECK(std::isfinite(eps) && eps >= 0.0) << "fast_group_norm eps must be finite non-negative";
    USER_CHECK(act_kind >= 0 && act_kind <= 3) << "fast_group_norm invalid act_kind";
    x = inputs[0];
    size_t idx = 1;
    if (has_w) weight = inputs[idx++];
    if (has_b) bias = inputs[idx++];

    int dt = fast_gn_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_group_norm requires float32/float16/bfloat16";
    if (weight) USER_CHECK(weight->dtype() == x->dtype()) << "fast_group_norm weight dtype mismatch";
    if (bias) USER_CHECK(bias->dtype() == x->dtype()) << "fast_group_norm bias dtype mismatch";

    const bool need_xc = !x->is_contiguous();
    const bool need_wc = weight && !weight->is_contiguous();
    const bool need_bc = bias && !bias->is_contiguous();
    if (need_xc || need_wc || need_bc) {
        VarPtr xc = need_xc ? contiguous_storage(x) : VarPtr();
        VarPtr wc = need_wc ? contiguous_storage(weight) : VarPtr();
        VarPtr bc = need_bc ? contiguous_storage(bias) : VarPtr();
        vector<Var*> c_in;
        c_in.reserve(expected_in);
        c_in.push_back(xc ? xc.ptr : x);
        if (has_w) c_in.push_back(wc ? wc.ptr : weight);
        if (has_b) c_in.push_back(bc ? bc.ptr : bias);
        static auto ctor = op_constructor<
            vector<VarPtr>, vector<Var*>&&, int64, float64,
            bool, bool, float64, float64, int>("fast_group_norm");
        auto res = ctor(std::move(c_in), num_groups, eps, has_w, has_b, w_scalar, b_scalar, act_kind);
        for (auto& out_vp : res) forward(out_vp);
        return;
    }

    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    y = create_output(nullptr, x->dtype());
    const bool grad_off = runtime_flag_no_grad()
        || (fast_gn_var_grad_off(x) && fast_gn_var_grad_off(weight) && fast_gn_var_grad_off(bias));
    need_saved = !grad_off;
    if (need_saved) {
        set_flag(OpFlags::_grads);
        mean = create_output(nullptr, ns_float32);
        rstd = create_output(nullptr, ns_float32);
        mean->set_stop_grad();
        rstd->set_stop_grad();
        x->set_flag(VarFlags::_needed_by_backward);
        if (weight) weight->set_flag(VarFlags::_needed_by_backward);
        if (bias && act_kind != 0) bias->set_flag(VarFlags::_needed_by_backward);
        mean->set_flag(VarFlags::_needed_by_backward);
        rstd->set_flag(VarFlags::_needed_by_backward);
    } else {
        y->set_stop_grad();
    }
}

void FastGroupNormOp::infer_shape() {
    USER_CHECK(x->shape.size() >= 2) << "fast_group_norm requires rank >= 2";
    const int64 N = x->shape[0];
    const int64 C = x->shape[1];
    USER_CHECK(C >= 0 && num_groups > 0 && (C % num_groups) == 0)
        << "fast_group_norm channels must be divisible by num_groups";
    if (weight) {
        USER_CHECK(weight->shape.size() == 1 && weight->shape[0] == C)
            << "fast_group_norm weight shape mismatch";
    }
    if (bias) {
        USER_CHECK(bias->shape.size() == 1 && bias->shape[0] == C)
            << "fast_group_norm bias shape mismatch";
    }
    y->set_shape(x->shape);
    if (need_saved && mean && rstd) {
        const int64 rows = (N > 0 && C > 0) ? (N * num_groups) : 0;
        mean->set_shape(NanoVector(2 * rows));
        rstd->set_shape(NanoVector(rows));
    }
}

void FastGroupNormOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!x->num) return;
    const int64_t N = x->shape[0];
    const int64_t C = x->shape[1];
    if (N <= 0 || C <= 0) return;
    int64_t spatial = 1;
    for (size_t i = 2; i < x->shape.size(); ++i) spatial *= x->shape[i];
    if (spatial <= 0) return;
    int dt = fast_gn_dtype_id(x->dtype());
    cuda_fast_group_norm_fwd(
        x->mem_ptr,
        weight ? weight->mem_ptr : nullptr,
        bias ? bias->mem_ptr : nullptr,
        y->mem_ptr,
        (need_saved && mean) ? static_cast<float*>(mean->mem_ptr) : nullptr,
        (need_saved && rstd) ? static_cast<float*>(rstd->mem_ptr) : nullptr,
        N, C, spatial, num_groups, eps, w_scalar, b_scalar, act_kind, dt);
#else
    USER_ERROR << "fast_group_norm requires CUDA";
#endif
}

void FastGroupNormOp::grads(Var** douts, VarPtr* dins) {
    if (!douts[0]) return;
    USER_CHECK(need_saved && mean && rstd)
        << "fast_group_norm created under no_grad cannot be differentiated";
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    VarPtr dy_cast;
    Var* dy = douts[0];
    if (dy->dtype() != x->dtype()) {
        dy_cast = make_unary(dy, x->dtype());
        dy = dy_cast.ptr;
    }
    const bool need_dx = !fast_gn_var_grad_off(x);
    const bool need_dw = has_w && !fast_gn_var_grad_off(weight);
    const bool need_db = has_b && !fast_gn_var_grad_off(bias);
    if (!need_dx && !need_dw && !need_db) return;

    const bool pass_b = has_b && act_kind != 0;
    vector<Var*> bwd_in;
    bwd_in.reserve(4u + (has_w ? 1u : 0u) + (pass_b ? 1u : 0u));
    bwd_in.push_back(dy);
    bwd_in.push_back(x);
    bwd_in.push_back(mean);
    bwd_in.push_back(rstd);
    if (has_w) bwd_in.push_back(weight);
    if (pass_b) bwd_in.push_back(bias);

    static auto make_bwd = op_constructor<
        vector<VarPtr>, vector<Var*>&&, int64,
        bool, bool, float64, float64,
        int, bool, bool, bool>("fast_group_norm_bwd");
    auto res = make_bwd(
        std::move(bwd_in), num_groups,
        has_w, pass_b, static_cast<float64>(w_scalar), static_cast<float64>(b_scalar),
        act_kind, need_dx, need_dw, need_db);

    size_t out_i = 0;
    if (need_dx) dins[0] = std::move(res[out_i++]);
    size_t in_i = 1;
    if (has_w) {
        if (need_dw) dins[in_i] = std::move(res[out_i++]);
        ++in_i;
    }
    if (has_b) {
        if (need_db) dins[in_i] = std::move(res[out_i++]);
    }
}

} // namespace jittor
