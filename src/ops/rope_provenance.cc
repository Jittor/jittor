// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/rope_provenance.h"
#include "mem/allocator/foreign_allocator.h"
#include "ops/backend_dispatch.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/index_op.h"
#include "ops/composite/setitem_op.h"
#include "ops/op_register.h"
#include "ops/reindex_op.h"
#include "ops/unary_op.h"
#include "runtime/runtime.h"
#include <cmath>
#include <cstring>
#include <limits>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace compat_fast_detail {
VarPtr matching_rotate_half_slices_owned(Var* upper_raw, Var* lower_raw, int64 dim,
                                         Var* neg_outer = nullptr, Op* neg_op = nullptr);
VarPtr matching_rotate_half_source_owned(Var* negative, Var* positive, int64 dim);
} // namespace compat_fast_detail

namespace {

inline bool is_floating_dt(NanoString dtype) {
    return dtype == ns_float16 || dtype == ns_bfloat16 || dtype == ns_float32 || dtype == ns_float64;
}

inline bool has_control_deps(Op* op) {
    if (!op) return false;
    for (auto& e : op->_inputs)
        if (e.reverse().index < 0) return true;
    return false;
}

inline bool read_numeric_scalar_bytes(const void* raw, NanoString dt, double& out) {
    if (dt == ns_float32) {
        float fv = 0.0f;
        std::memcpy(&fv, raw, sizeof(fv));
        out = static_cast<double>(fv);
        return true;
    }
    if (dt == ns_float64) {
        std::memcpy(&out, raw, sizeof(out));
        return true;
    }
    if (dt == ns_int32) {
        int32_t iv = 0;
        std::memcpy(&iv, raw, sizeof(iv));
        out = static_cast<double>(iv);
        return true;
    }
    if (dt == ns_int64) {
        int64_t iv = 0;
        std::memcpy(&iv, raw, sizeof(iv));
        out = static_cast<double>(iv);
        return true;
    }
    return false;
}

inline Op* pending_producer(Var* v) {
    return (v && !v->is_finished()) ? v->input() : nullptr;
}

const void* non_exported_host_raw_ptr(Var* v) {
    auto ver = v->peek_storage_version();
    if (ver && ver->externally_visible.load(std::memory_order_relaxed))
        return nullptr;
    if (Op* prod = pending_producer(v)) {
        if (!prod->is_op(op_ids::array())) return nullptr;
        auto* arr = static_cast<ArrayOp*>(prod);
        return arr->host_value_known() ? arr->ptr<void>() : nullptr;
    }
    if (v->is_finished() && v->mem_ptr && v->allocator && !v->allocator->is_cuda()
            && dynamic_cast<const ForeignAllocator*>(v->allocator) == nullptr) {
        return v->mem_ptr;
    }
    return nullptr;
}

bool setitem_covers_half_slice(const SetitemOp* sop, const NanoVector& full_shape,
                               int64 expected_start, int64 expected_stop) {
    if (!sop || sop->op != ns_void || sop->has_const_val || sop->_inputs.size() != 2)
        return false;
    const VarSlices& vs = sop->vs;
    if (vs.n != 4 || full_shape.size() != 4) return false;
    for (int d = 0; d < 4; ++d) {
        const VarSlice& item = vs.slices[d];
        if (!item.is_slice()) return false;
        const Slice& sl = item.slice;
        const int64 step = (sl.mask & 4) ? 1 : sl.step;
        if (step != 1) return false;
        const int64 dim_len = full_shape[d];
        int64 b = (sl.mask & 1) ? 0 : sl.start;
        int64 e = (sl.mask & 2) ? dim_len : sl.stop;
        if (b < 0) b += dim_len;
        if (e < 0) e += dim_len;
        if (b < 0) b = 0;
        if (e > dim_len) e = dim_len;
        if (d < 3 ? (b != 0 || e != dim_len) : (b != expected_start || e != expected_stop))
            return false;
    }
    return true;
}

bool check_fused_reindex(const ReindexOp* re, const NanoVector& full_shape,
                         int32_t expected_lo, int32_t expected_hi) {
    if (!re || !re->x || re->wrap_neg || re->shape != full_shape) return false;
    if (re->indexes.size() != 4
            || re->indexes[0] != "i0" || re->indexes[1] != "i1"
            || re->indexes[2] != "i2" || re->indexes[3] != "i3-@e0(0)")
        return false;
    if (re->overflow_conditions.size() != 2
            || re->overflow_conditions[0] != "i3<@e0(0)"
            || re->overflow_conditions[1] != "i3>=@e0(1)"
            || re->extras.size() != 1)
        return false;
    int32_t b0 = 0, b1 = 0;
    return rope_read_int32_pair(re->extras[0], b0, b1) && b0 == expected_lo && b1 == expected_hi;
}

} // namespace

bool try_eval_host_const_scalar(Var* v, double& out, int depth) {
    if (!v || depth > 6 || v->num != 1 || v->flag(VarFlags::_execution_failed))
        return false;
    auto ver = v->peek_storage_version();
    if (ver && ver->externally_visible.load(std::memory_order_relaxed))
        return false;
    if (v->is_finished()) {
        if (!v->mem_ptr || !v->allocator || v->allocator->is_cuda()
                || dynamic_cast<const ForeignAllocator*>(v->allocator) != nullptr)
            return false;
        return read_numeric_scalar_bytes(v->mem_ptr, v->dtype(), out);
    }
    Op* op = v->input();
    if (!op || has_control_deps(op))
        return false;
    if (op->is_op(op_ids::array())) {
        auto* aop = static_cast<ArrayOp*>(op);
        if (!aop->host_value_known() || !aop->ptr<void>())
            return false;
        return read_numeric_scalar_bytes(aop->ptr<void>(), aop->output->dtype(), out);
    }
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    if (((has_op("clone") && op->is_op(clone_id))
            || (has_op("reshape") && op->is_op(reshape_id)))
            && op->_inputs.size() == 1)
        return try_eval_host_const_scalar(op->inputs().front(), out, depth + 1);
    if (op->is_op(op_ids::broadcast_to())) {
        auto* bc = static_cast<BroadcastToOp*>(op);
        return bc->inputs().size() == 1 && bc->x && bc->x->num == 1
            && try_eval_host_const_scalar(bc->x, out, depth + 1);
    }
    if (op->is_op(op_ids::unary())) {
        auto* uop = static_cast<UnaryOp*>(op);
        if (!uop->y || !is_floating_dt(uop->y->dtype())) return false;
        double x = 0.0;
        if (!try_eval_host_const_scalar(uop->x, x, depth + 1)) return false;
        if (uop->ns == ns_cast) {
            if (uop->y->dtype() == ns_float32) out = static_cast<double>(static_cast<float>(x));
            else if (uop->y->dtype() == ns_float64) out = x;
            else return false;
            return true;
        }
        if (uop->ns == ns_sqrt) { if (x < 0.0) return false; out = std::sqrt(x); return true; }
        if (uop->ns == ns_negative) { out = -x; return true; }
        if (uop->ns == ns_abs) { out = std::fabs(x); return true; }
        if (uop->ns == ns_exp) { out = std::exp(x); return true; }
        if (uop->ns == ns_log) { if (x <= 0.0) return false; out = std::log(x); return true; }
        return false;
    }
    if (op->is_op(op_ids::binary())) {
        auto* bop = static_cast<BinaryOp*>(op);
        if (!bop->z || !is_floating_dt(bop->z->dtype())) return false;
        double a = 0.0, b = 0.0;
        if (!try_eval_host_const_scalar(bop->x, a, depth + 1)
                || !try_eval_host_const_scalar(bop->y, b, depth + 1))
            return false;
        if (bop->ns == ns_add) { out = a + b; return true; }
        if (bop->ns == ns_subtract) { out = a - b; return true; }
        if (bop->ns == ns_multiply) { out = a * b; return true; }
        if (bop->ns == ns_divide) { if (b == 0.0) return false; out = a / b; return true; }
    }
    return false;
}

Var* rope_strip_broadcast(Var* v) {
    while (v && !v->is_finished()) {
        Op* op = v->input();
        if (!op || !op->is_op(op_ids::broadcast_to()) || op->_inputs.empty())
            break;
        auto* bcast = static_cast<BroadcastToOp*>(op);
        Var* src = op->input(0);
        if (!src || src->shape.size() > v->shape.size())
            break;
        const uint32 inserted = bcast->bcast_mask & ~bcast->keepdims_mask;
        const uint32 pad = static_cast<uint32>(v->shape.size() - src->shape.size());
        if ((inserted >> pad) != 0)
            break;
        v = src;
    }
    return v;
}

bool rope_var_matches_sin(Var* v, Var* sin_v, const NanoVector& out_shape) {
    if (!v || !sin_v) return false;
    if (v == sin_v) return true;
    if (!v->is_finished() || !sin_v->is_finished()
            || v->dtype() != sin_v->dtype()
            || !v->mem_ptr || v->mem_ptr != sin_v->mem_ptr
            || !v->shares_allocation_with(sin_v))
        return false;
    const size_t on = out_shape.size(), vn = v->shape.size(), sn = sin_v->shape.size();
    if (vn > on || sn > on) return false;
    const size_t v_pad = on - vn, s_pad = on - sn;
    for (size_t d = 0; d < on; ++d) {
        const int64 od = out_shape[d];
        const int64 vd = (d < v_pad) ? 1 : v->shape[d - v_pad];
        const int64 sd = (d < s_pad) ? 1 : sin_v->shape[d - s_pad];
        if ((vd != 1 && vd != od) || (sd != 1 && sd != od)) return false;
        if (od <= 1) continue;
        const int64 vs = (vd <= 1) ? 0 : v->storage_stride(d - v_pad);
        const int64 ss = (sd <= 1) ? 0 : sin_v->storage_stride(d - s_pad);
        if (vs != ss) return false;
    }
    return true;
}

bool rope_read_int_scalar(Var* v, int64& out) {
    v = rope_strip_broadcast(v);
    if (!v || v->num != 1 || v->flag(VarFlags::_execution_failed) || !v->is_contiguous())
        return false;
    const void* raw = non_exported_host_raw_ptr(v);
    if (!raw) return false;
    if (v->dtype() == ns_int32) {
        int32_t val = 0;
        std::memcpy(&val, raw, sizeof(val));
        out = static_cast<int64>(val);
        return true;
    }
    if (v->dtype() == ns_int64) {
        int64_t val = 0;
        std::memcpy(&val, raw, sizeof(val));
        out = static_cast<int64>(val);
        return true;
    }
    return false;
}

bool rope_read_int32_pair(Var* v, int32_t& a, int32_t& b) {
    if (!v || v->shape.size() != 1 || v->shape[0] != 2 || v->dtype() != ns_int32
            || v->flag(VarFlags::_execution_failed) || !v->is_contiguous())
        return false;
    const void* raw = non_exported_host_raw_ptr(v);
    if (!raw) return false;
    int32_t pair[2] = {0, 0};
    std::memcpy(pair, raw, sizeof(pair));
    a = pair[0];
    b = pair[1];
    return true;
}

bool validate_setitem_rotate_half(Op* rot_op, Var* src_v, Var* neg_v_opt, Var* pos_v_opt) {
    static const OpId setitem_id = has_op("setitem") ? get_op_id("setitem") : OpId{};
    if (!has_op("setitem") || !rot_op || !rot_op->is_op(setitem_id)
            || !src_v || src_v->shape.size() != 4)
        return false;
    const int64 half = src_v->shape[3] / 2;
    if (half <= 0 || half * 2 != src_v->shape[3]) return false;
    if (!setitem_covers_half_slice(static_cast<const SetitemOp*>(rot_op), src_v->shape, half, 2 * half))
        return false;
    Var* prev_v = rot_op->input(0);
    Var* val_pos = rot_op->input(1);
    Op* prev_op = pending_producer(prev_v);
    if (!prev_op || !prev_op->is_op(setitem_id)
            || !setitem_covers_half_slice(static_cast<const SetitemOp*>(prev_op), src_v->shape, 0, half))
        return false;
    Var* base_v = prev_op->input(0);
    Var* val_neg = prev_op->input(1);
    if (!base_v || !val_neg || !val_pos || base_v->shape != src_v->shape
            || base_v->dtype() != src_v->dtype()
            || val_neg->dtype() != src_v->dtype() || val_pos->dtype() != src_v->dtype())
        return false;
    auto strip_contig = [](Var* v) -> Var* {
        if (v && !v->is_finished()) {
            static const OpId contiguous_id = has_op("contiguous") ? get_op_id("contiguous") : OpId{};
            Op* op = v->input();
            if (has_op("contiguous") && op && op->is_op(contiguous_id)
                    && op->_inputs.size() == 1
                    && (runtime_flag_no_grad() || (!v->is_stop_grad() && !op->is_stop_grad())))
                return op->input(0);
        }
        return v;
    };
    if (!runtime_flag_no_grad() && !src_v->is_stop_grad()
            && (rot_op->is_stop_grad() || prev_op->is_stop_grad() || prev_v->is_stop_grad()
                || val_neg->is_stop_grad() || val_pos->is_stop_grad()))
        return false;
    Var* src_neg = strip_contig(val_neg);
    Var* src_pos = strip_contig(val_pos);
    if (!src_neg || !src_pos || src_neg->dtype() != src_v->dtype() || src_pos->dtype() != src_v->dtype())
        return false;
    if (!runtime_flag_no_grad() && !src_v->is_stop_grad()
            && (src_neg->is_stop_grad() || src_pos->is_stop_grad()))
        return false;
    if (neg_v_opt && pos_v_opt && src_neg == neg_v_opt && src_pos == pos_v_opt)
        return true;
    VarPtr matched = compat_fast_detail::matching_rotate_half_source_owned(src_neg, src_pos, 3);
    return matched && matched.ptr == src_v;
}

bool validate_ternary_rotate_half(Op* ternary_op, Var* src_v, Var* neg_v_opt, Var* pos_v_opt) {
    static const OpId ternary_id = has_op("ternary") ? get_op_id("ternary") : OpId{};
    if (!has_op("ternary") || !ternary_op || !ternary_op->is_op(ternary_id)
            || ternary_op->_inputs.size() != 3 || !src_v || src_v->shape.size() != 4)
        return false;
    const int64 half = src_v->shape[3] / 2;
    if (half <= 0 || half * 2 != src_v->shape[3] || 2 * half > INT32_MAX) return false;
    Op* cond_op = pending_producer(ternary_op->input(0));
    if (!cond_op || !cond_op->is_op(op_ids::binary()) || cond_op->ns != ns_less
            || cond_op->_inputs.size() != 2)
        return false;
    Var* cl = rope_strip_broadcast(cond_op->input(0));
    Op* idx_op = pending_producer(cl);
    if (!idx_op || !idx_op->is_op(op_ids::index())
            || static_cast<IndexOp*>(idx_op)->dim != 3
            || (cl->dtype() != ns_int32 && cl->dtype() != ns_int64)
            || cl->shape != src_v->shape)
        return false;
    int64 bound_val = 0;
    if (!rope_read_int_scalar(cond_op->input(1), bound_val) || bound_val != half)
        return false;
    Op* p0_op = pending_producer(ternary_op->input(1));
    if (!p0_op || !p0_op->is_op(op_ids::unary()) || p0_op->ns != ns_negative || p0_op->_inputs.size() != 1)
        return false;
    Op* p0_re_base = pending_producer(p0_op->input(0));
    Op* p1_re_base = pending_producer(ternary_op->input(2));
    if (!p0_re_base || !p0_re_base->is_op(op_ids::reindex()) || p0_re_base->_inputs.empty()
            || !p1_re_base || !p1_re_base->is_op(op_ids::reindex()) || p1_re_base->_inputs.empty())
        return false;
    const auto* p0_re = static_cast<const ReindexOp*>(p0_re_base);
    const auto* p1_re = static_cast<const ReindexOp*>(p1_re_base);
    if (!check_fused_reindex(p0_re, src_v->shape, 0, static_cast<int32_t>(half))
            || !check_fused_reindex(p1_re, src_v->shape, static_cast<int32_t>(half), static_cast<int32_t>(2 * half)))
        return false;
    if (ternary_op->input(1)->dtype() != src_v->dtype()
            || ternary_op->input(2)->dtype() != src_v->dtype()
            || p0_op->input(0)->dtype() != src_v->dtype()
            || p0_re->x->dtype() != src_v->dtype()
            || p1_re->x->dtype() != src_v->dtype())
        return false;
    if (!runtime_flag_no_grad() && !src_v->is_stop_grad()
            && (ternary_op->is_stop_grad() || ternary_op->input(1)->is_stop_grad()
                || ternary_op->input(2)->is_stop_grad() || p0_op->is_stop_grad()
                || p0_op->input(0)->is_stop_grad() || p0_re_base->is_stop_grad()
                || p1_re_base->is_stop_grad() || p0_re->x->is_stop_grad() || p1_re->x->is_stop_grad()))
        return false;
    if (neg_v_opt && pos_v_opt) {
        Op* neg_op = pending_producer(neg_v_opt);
        return neg_op && neg_op->is_op(op_ids::unary()) && neg_op->ns == ns_negative
            && !neg_op->_inputs.empty() && p0_re->x == neg_op->input(0) && p1_re->x == pos_v_opt;
    }
    VarPtr matched = compat_fast_detail::matching_rotate_half_slices_owned(p0_re->x, p1_re->x, 3);
    return matched && matched.ptr == src_v;
}

bool validate_rotate_half_concat_op(Op* rot_op, Var* rot_v, Var* src_v) {
    static const OpId concat_id = has_op("concat") ? get_op_id("concat") : OpId{};
    static const OpId mapped_concat_id = has_op("mapped_concat") ? get_op_id("mapped_concat") : OpId{};
    static const OpId fast_cat2_id = has_op("fast_cat2") ? get_op_id("fast_cat2") : OpId{};
    const bool is_fast_cat2_op = has_op("fast_cat2") && rot_op->is_op(fast_cat2_id);
    if (rot_op->_inputs.size() != 2
            || !((has_op("concat") && rot_op->is_op(concat_id))
                 || (has_op("mapped_concat") && rot_op->is_op(mapped_concat_id))
                 || is_fast_cat2_op))
        return false;
    Var* r_neg = rot_op->input(0);
    Var* r_pos = rot_op->input(1);
    if (!r_neg || !r_pos || r_neg->shape != r_pos->shape
            || r_neg->shape.size() != 4 || r_neg->shape[3] * 2 != src_v->shape[3])
        return false;
    if (!runtime_flag_no_grad() && !src_v->is_stop_grad()
            && (rot_v->is_stop_grad() || rot_op->is_stop_grad()))
        return false;
    VarPtr matched = (is_fast_cat2_op && is_fast_cat2_neg_a_dim(rot_op, 3))
        ? compat_fast_detail::matching_rotate_half_slices_owned(r_neg, r_pos, 3)
        : compat_fast_detail::matching_rotate_half_source_owned(r_neg, r_pos, 3);
    return matched && matched.ptr == src_v;
}

bool compute_strided_view_strides(const Var* var, const NanoVector& yshape,
                                  NanoVector& out_strides) {
    const int in_nd = static_cast<int>(var->shape.size());
    const int out_nd = static_cast<int>(yshape.size());
    if (in_nd <= 0 || out_nd <= 0 || out_nd > 10 || var->num <= 0) return false;
    int64 sbuf[10];
    int vd = out_nd - 1;
    int64 chunk_stride = var->storage_stride(in_nd - 1);
    int64 old_count = 1, new_count = 1;
    for (int d = in_nd - 1; d >= 0; --d) {
        old_count *= var->shape[d];
        if (d && (var->shape[d - 1] == 1
                  || var->storage_stride(d - 1) == old_count * chunk_stride))
            continue;
        while (vd >= 0 && (new_count < old_count || yshape[vd] == 1)) {
            sbuf[vd] = new_count * chunk_stride;
            new_count *= yshape[vd--];
        }
        if (new_count != old_count) return false;
        if (d) chunk_stride = var->storage_stride(d - 1);
        old_count = 1;
        new_count = 1;
    }
    if (vd != -1) return false;
    out_strides.clear();
    for (int i = 0; i < out_nd; ++i) out_strides.push_back(sbuf[i]);
    return true;
}

} // namespace jittor
