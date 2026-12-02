// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/nn/fast_nll_loss_op.h"
#include "core/executor.h"
#include "core/var.h"
#include "ops/composite/index_bounds.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

DECLARE_FLAG(bool, no_grad);

static inline int fast_nll_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

static void init_fast_nll(
    FastNllLossOp* self, Var* x, Var* target, Var* weight, int64 ignore_idx, int red_mode
) {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_nll_loss requires CUDA";
    int dt = fast_nll_dtype_id(x->dtype());
    USER_CHECK(dt >= 0) << "fast_nll_loss requires float32/float16/bfloat16";
    USER_CHECK(target->dtype() == ns_int32 || target->dtype() == ns_int64)
        << "fast_nll_loss target must be int32 or int64";
    if (weight) USER_CHECK(weight->dtype() == x->dtype()) << "fast_nll_loss weight dtype mismatch";
    USER_CHECK(red_mode >= 0 && red_mode <= 2) << "fast_nll_loss invalid red_mode";
    if (!x->is_contiguous() || !target->is_contiguous() || (weight && !weight->is_contiguous())) {
        VarPtr xc = x->is_contiguous() ? VarPtr() : contiguous_storage(x);
        VarPtr tc = target->is_contiguous() ? VarPtr() : contiguous_storage(target);
        VarPtr wc = (!weight || weight->is_contiguous()) ? VarPtr() : contiguous_storage(weight);
        if (weight) {
            static auto ctor = op_constructor<VarPtr, Var*, Var*, Var*, int64, int>("fast_nll_loss");
            self->forward(ctor(xc ? xc.ptr : x, tc ? tc.ptr : target, wc ? wc.ptr : weight, ignore_idx, red_mode));
        } else {
            static auto ctor = op_constructor<VarPtr, Var*, Var*, int64, int>("fast_nll_loss");
            self->forward(ctor(xc ? xc.ptr : x, tc ? tc.ptr : target, ignore_idx, red_mode));
        }
        return;
    }
    self->set_flag(OpFlags::_cuda, 1);
    self->set_flag(OpFlags::_cpu, 0);
    self->set_flag(OpFlags::_manual_set_vnbb);
    self->out = self->create_output(nullptr, x->dtype());
    bool grad_off = no_grad || x->is_stop_grad() || x->flag(VarFlags::_requires_grad_disabled);
    if (!grad_off) {
        target->set_flag(VarFlags::_needed_by_backward);
        if (weight) weight->set_flag(VarFlags::_needed_by_backward);
    }
}

FastNllLossOp::FastNllLossOp(Var* x, Var* target, int64 ignore_idx, int red_mode)
    : x(x), target(target), weight(nullptr), out(nullptr),
      ignore_idx(ignore_idx), red_mode(red_mode) {
    init_fast_nll(this, x, target, nullptr, ignore_idx, red_mode);
}

FastNllLossOp::FastNllLossOp(Var* x, Var* target, Var* weight, int64 ignore_idx, int red_mode)
    : x(x), target(target), weight(weight), out(nullptr),
      ignore_idx(ignore_idx), red_mode(red_mode) {
    init_fast_nll(this, x, target, weight, ignore_idx, red_mode);
}

void FastNllLossOp::infer_shape() {
    USER_CHECK(x->shape.size() == 2 && target->shape.size() == 1
               && x->shape[0] == target->shape[0] && x->shape[1] > 0)
        << "fast_nll_loss requires 2D input [N, C>0] and 1D target [N]";
    if (weight) {
        USER_CHECK(weight->shape.size() == 1 && weight->shape[0] == x->shape[1])
            << "fast_nll_loss weight shape mismatch";
    }
    if (red_mode == 0) {
        out->set_shape(target->shape);
    } else {
        out->set_shape(NanoVector());
        out->set_flag(VarFlags::_is_scalar);
    }
}

void FastNllLossOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    const int64_t N = x->shape[0];
    const int64_t C = x->shape[1];
    if (N <= 0 || C <= 0) return;
    int dt = fast_nll_dtype_id(x->dtype());
    int target_i64 = (target->dtype() == ns_int64) ? 1 : 0;
    IndexFault* fault = device_index_fault();
    if (red_mode == 0) {
        cuda_fast_nll_loss_t(
            x->mem_ptr, target->mem_ptr, target_i64,
            weight ? weight->mem_ptr : nullptr, out->mem_ptr,
            nullptr, nullptr, N, C, ignore_idx, 0, dt, fault);
    } else {
        auto tmp_l = runtime_executor().alloc_temp(static_cast<size_t>(N) * sizeof(float));
        auto tmp_w = runtime_executor().alloc_temp(static_cast<size_t>(N) * sizeof(float));
        cuda_fast_nll_loss_t(
            x->mem_ptr, target->mem_ptr, target_i64,
            weight ? weight->mem_ptr : nullptr, out->mem_ptr,
            static_cast<float*>(tmp_l.ptr), static_cast<float*>(tmp_w.ptr),
            N, C, ignore_idx, red_mode, dt, fault);
    }
#else
    USER_ERROR << "fast_nll_loss requires CUDA";
#endif
}

VarPtr FastNllLossOp::grad(Var* out_v, Var* dout, Var* v, int v_index) {
    (void)out_v;
    (void)v;
    if (v_index != 0) return nullptr;
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
    static auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
    static auto make_reindex = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&, float64, vector<string>&&, vector<Var*>&&>("reindex");
    static auto make_reindex_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, vector<string>&&, vector<string>&&, vector<Var*>&&>("reindex_reduce");

    const int64 N = x->shape[0];
    const bool widen = (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16);
    VarPtr df_h;
    Var* df = dout;
    if (widen || dout->dtype() != ns_float32) {
        df_h = make_unary(dout, ns_float32);
        df = df_h.ptr;
    }

    // Valid mask: target != ignore_idx
    VarPtr ign_scalar = make_array(&ignore_idx, {}, ns_int64);
    ign_scalar->device_id = target->device_id;
    if (target->placement.explicit_backend) ign_scalar->placement = target->placement;
    VarPtr ign_b = make_broadcast(ign_scalar.ptr, target->shape, NanoVector());
    VarPtr tgt_i64 = (target->dtype() == ns_int64) ? VarPtr(target) : make_unary(target, ns_int64);
    VarPtr valid = make_binary(tgt_i64.ptr, ign_b.ptr, ns_not_equal);
    VarPtr zero_i64 = make_number(0.0f, tgt_i64.ptr);
    VarPtr safe_tgt = make_ternary(valid.ptr, tgt_i64.ptr, zero_i64.ptr);

    VarPtr ones_n = make_number(1.0f, df);
    if (ones_n->shape != target->shape)
        ones_n = make_broadcast(ones_n.ptr, target->shape, NanoVector());
    VarPtr zero_n = make_number(0.0f, ones_n.ptr);

    VarPtr row_w;
    if (weight) {
        VarPtr wf = (weight->dtype() == ns_float32) ? VarPtr(weight) : make_unary(weight, ns_float32);
        VarPtr gathered = make_reindex(
            wf.ptr, target->shape, vector<string>{"@e0(i0)"}, 0.0, {}, vector<Var*>{safe_tgt.ptr});
        row_w = make_ternary(valid.ptr, gathered.ptr, zero_n.ptr);
    } else {
        row_w = make_ternary(valid.ptr, ones_n.ptr, zero_n.ptr);
    }

    VarPtr g_row;
    if (red_mode == 0) {
        VarPtr raw_g = make_unary(make_binary(df, row_w.ptr, ns_multiply).ptr, ns_negative);
        g_row = make_ternary(valid.ptr, raw_g.ptr, zero_n.ptr);
    } else if (red_mode == 1) {
        VarPtr db = make_broadcast(df, target->shape, NanoVector());
        VarPtr raw_g = make_unary(make_binary(db.ptr, row_w.ptr, ns_multiply).ptr, ns_negative);
        g_row = make_ternary(valid.ptr, raw_g.ptr, zero_n.ptr);
    } else {
        // mean: divide by sum(row_w); guard total_w == 0 (e.g. all ignored)
        // and explicitly mask ignored rows to 0 so 0/0 or inf*0 never produces NaN.
        VarPtr total_w = make_reduce(row_w.ptr, ns_add, NanoVector(0), false);
        VarPtr zero_s = make_number(0.0f, total_w.ptr);
        VarPtr one_s = make_number(1.0f, total_w.ptr);
        VarPtr has_w = make_binary(total_w.ptr, zero_s.ptr, ns_not_equal);
        VarPtr safe_total_w = make_ternary(has_w.ptr, total_w.ptr, one_s.ptr);
        VarPtr raw_ratio = make_binary(df, safe_total_w.ptr, ns_divide);
        VarPtr ratio = make_ternary(has_w.ptr, raw_ratio.ptr, zero_s.ptr);
        VarPtr rb = make_broadcast(ratio.ptr, target->shape, NanoVector());
        VarPtr raw_g = make_unary(make_binary(rb.ptr, row_w.ptr, ns_multiply).ptr, ns_negative);
        g_row = make_ternary(valid.ptr, raw_g.ptr, zero_n.ptr);
    }

    // Scatter g_row[i0] into dx[i0, safe_tgt[i0]] (ignored rows have g_row == 0).
    VarPtr dx = make_reindex_reduce(
        g_row.ptr, ns_add, x->shape,
        vector<string>{"i0", "@e0(i0)"},
        vector<string>{},
        vector<Var*>{safe_tgt.ptr});
    (void)N;
    return (dx->dtype() != x->dtype()) ? make_unary(dx.ptr, x->dtype()) : dx;
}

} // namespace jittor
