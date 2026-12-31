// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include "core/var.h"
#include "core/var_slices.h"
#include "ops/op_register.h"
#include "ops/composite/strided_view_op.h"

namespace jittor {

static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
static auto make_index = op_constructor<VarPtr, NanoVector, int64, NanoString>("index");
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_number = op_constructor<VarPtr, float, Var*>("number");
static auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
static auto make_broadcast_shape = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
static auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
static auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");

static bool non_overlapping_layout(
        const NanoVector& shape, const vector<int64>& strides,
        bool& target_dense, bool exhaustive) {
    vector<std::pair<int64, int64>> dims;
    for (size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] > 1) {
            if (strides[d] <= 0) {
                target_dense = false;
                return false;
            }
            dims.emplace_back(strides[d], shape[d]);
        }
    }
    std::sort(dims.begin(), dims.end());
    int64 span = 1;
    bool non_overlapping = true;
    target_dense = true;
    for (const auto& dimension : dims) {
        if (dimension.first < span) non_overlapping = false;
        target_dense = target_dense && dimension.first == span;
        span += (dimension.second - 1) * dimension.first;
    }
    if (non_overlapping) return true;
    // Exact modular-residue peeling for 3-D+ layouts: if all combinations of
    // the smaller dims have pairwise-distinct residues modulo the largest
    // stride (or if the largest stride exceeds the inner span), the largest
    // dimension can never cause a collision for any size.
    while (dims.size() >= 3) {
        int64 st_last = dims.back().first;
        int64 inner_span = 1;
        int64 small_numel = 1;
        bool small_fits = true;
        for (size_t i = 0; i + 1 < dims.size(); ++i) {
            inner_span += (dims[i].second - 1) * dims[i].first;
            if (small_numel > 65536 / dims[i].second) small_fits = false;
            else small_numel *= dims[i].second;
        }
        if (st_last >= inner_span) {
            dims.pop_back();
            continue;
        }
        if (!small_fits) break;
        const int small_rank = static_cast<int>(dims.size()) - 1;
        vector<int64> exact_offs;
        vector<int64> residues;
        exact_offs.reserve(static_cast<size_t>(small_numel));
        residues.reserve(static_cast<size_t>(small_numel));
        for (int64 i = 0; i < small_numel; ++i) {
            int64 rem = i;
            int64 off = 0;
            for (int d = 0; d < small_rank; ++d) {
                off += (rem % dims[d].second) * dims[d].first;
                rem /= dims[d].second;
            }
            exact_offs.push_back(off);
            residues.push_back(off % st_last);
        }
        std::sort(exact_offs.begin(), exact_offs.end());
        for (size_t i = 1; i < exact_offs.size(); ++i)
            if (exact_offs[i] == exact_offs[i - 1]) return false;
        std::sort(residues.begin(), residues.end());
        bool residues_distinct = true;
        for (size_t i = 1; i < residues.size(); ++i) {
            if (residues[i] == residues[i - 1]) {
                residues_distinct = false;
                break;
            }
        }
        if (residues_distinct) return true;
        break;
    }
    if (dims.size() == 2) {
        int64 st0 = dims[0].first, sz0 = dims[0].second;
        int64 st1 = dims[1].first, sz1 = dims[1].second;
        int64 a = st0, b = st1;
        while (b) {
            int64 t = a % b;
            a = b;
            b = t;
        }
        return !(st1 / a < sz0 && st0 / a < sz1);
    }
    if (dims.size() <= 1) return true;
    int64 active_span = 1;
    int64 active_numel = 1;
    for (const auto& dimension : dims) {
        active_span += (dimension.second - 1) * dimension.first;
        active_numel *= dimension.second;
    }
    if (active_numel > active_span) return false;
    // A gradient can fall back to counting, without an exhaustive host walk.
    if (!exhaustive) return false;
    // General 3-D+ exact uniqueness verification (no arbitrary size cap).
    const int rank = static_cast<int>(dims.size());
    if (active_span <= (1ll << 24)) {
        vector<uint8_t> seen(static_cast<size_t>(active_span), 0);
        for (int64 i = 0; i < active_numel; ++i) {
            int64 rem = i;
            int64 off = 0;
            for (int d = 0; d < rank; ++d) {
                off += (rem % dims[d].second) * dims[d].first;
                rem /= dims[d].second;
            }
            if (seen[static_cast<size_t>(off)]) return false;
            seen[static_cast<size_t>(off)] = 1;
        }
        return true;
    }
    vector<int64> offsets;
    offsets.reserve(static_cast<size_t>(active_numel));
    for (int64 i = 0; i < active_numel; ++i) {
        int64 rem = i;
        int64 off = 0;
        for (int d = 0; d < rank; ++d) {
            off += (rem % dims[d].second) * dims[d].first;
            rem /= dims[d].second;
        }
        offsets.push_back(off);
    }
    std::sort(offsets.begin(), offsets.end());
    for (size_t i = 1; i < offsets.size(); ++i)
        if (offsets[i] == offsets[i - 1]) return false;
    return true;
}

bool strides_are_non_overlapping(
        const NanoVector& shape, const vector<int64>& strides,
        int64 /*numel*/, bool& target_dense) {
    return non_overlapping_layout(shape, strides, target_dense, true);
}

VarPtr strided_flat_offsets(
        const NanoVector& shape, const NanoVector& strides,
        int64 storage_offset, Var* device_ref) {
    TensorPlacementScope placement_scope(device_ref->placement);
    ExecutionBackendScope backend_scope(construction_target_backend(device_ref));
    int64 numel = 1;
    for (size_t d = 0; d < shape.size(); ++d) numel *= shape[d];
    if (shape.size() == 0) {
        int64 off = storage_offset;
        return make_array(&off, NanoVector({1}), ns_int64);
    }
    if (numel == 0)
        return make_index(NanoVector({numel}), 0, ns_int64);
    // Scale a 1-D coordinate vector before broadcasting. A decomposed
    // backend can now use Range and only the final sum needs the full grid.
    VarPtr pos;
    for (size_t d = 0; d < shape.size(); ++d) {
        auto idx_d = make_index(NanoVector({shape[d]}), 0, ns_int64);
        int64 st = strides[d];
        VarPtr term;
        if (st == 1) {
            term = move(idx_d);
        } else {
            auto st_var = make_array(&st, NanoVector(), ns_int64);
            term = make_binary(idx_d.ptr, st_var.ptr, ns_multiply);
        }
        if (d + 1 < shape.size()) {
            NanoVector axis_shape({shape[d]});
            for (size_t j = d + 1; j < shape.size(); ++j)
                axis_shape.push_back(1);
            term = make_reshape(term.ptr, move(axis_shape));
        }
        pos = pos.ptr ? make_binary(pos.ptr, term.ptr, ns_add) : move(term);
    }
    if (storage_offset != 0) {
        int64 off = storage_offset;
        auto off_var = make_array(&off, NanoVector(), ns_int64);
        pos = make_binary(pos.ptr, off_var.ptr, ns_add);
    }
    return make_reshape(pos.ptr, NanoVector({numel}));
}

static void validate_strided_view_args(
        const NanoVector& shape, const NanoVector& strides, int64 storage_offset) {
    USER_CHECK(shape.size() == strides.size())
        << "strided_view requires shape and strides of equal rank";
    USER_CHECK(storage_offset >= 0)
        << "strided_view requires non-negative storage_offset, got" << storage_offset;
    for (size_t i = 0; i < shape.size(); ++i) {
        USER_CHECK(shape[i] >= 0)
            << "strided_view requires non-negative shape dimensions, got" << shape;
        USER_CHECK(strides[i] >= 0)
            << "strided_view requires non-negative strides, got" << strides;
    }
}

StridedViewOp::StridedViewOp(
        Var* x, NanoVector shape, NanoVector strides, int64 storage_offset,
        int64 allocation_numel)
        : x(x), grad_src(nullptr), shape(shape), strides(strides),
          storage_offset(storage_offset), allocation_numel(allocation_numel) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    validate_strided_view_args(shape, strides, storage_offset);
    y = create_output(nullptr, x->dtype());
}

StridedViewOp::StridedViewOp(
        Var* x, Var* grad_src, NanoVector shape, NanoVector strides,
        int64 storage_offset, NanoVector self_strides, int64 self_offset,
        int64 allocation_numel)
        : x(x), grad_src(grad_src), shape(shape), strides(strides),
          storage_offset(storage_offset), self_strides(self_strides),
          self_offset(self_offset), allocation_numel(allocation_numel) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    validate_strided_view_args(shape, strides, storage_offset);
    USER_CHECK(grad_src && grad_src->shape.size() == self_strides.size())
        << "strided_view grad_src strides rank mismatch";
    y = create_output(nullptr, x->dtype());
}

void StridedViewOp::infer_shape() {
    y->set_shape(shape);
    if (shape.size() == 0) y->set_flag(VarFlags::_is_scalar);
    if (x->has_dynamic_shape() || x->has_unresolved_storage_layout()) {
        y->share_with(x);
        return;
    }
    CHECK(x->num >= 0) << "strided_view requires known input size";
    if (y->num > 0) {
        int64 hi = storage_offset;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] > 1) hi += (shape[i] - 1) * strides[i];
        }
        int64 elem_bytes = static_cast<int64>(x->dsize());
        int64 x_offset_bytes = static_cast<int64>(x->current_storage_offset_bytes());
        int64 max_elems = allocation_numel >= 0
            ? allocation_numel
            : static_cast<int64>(x->storage_span_bytes() / x->dsize());
        USER_CHECK(hi < max_elems)
            << "strided_view bounds [" << storage_offset << ", " << hi
            << "] exceed base storage span of" << max_elems << "elements";
        int64 rel_offset_bytes = allocation_numel >= 0
            ? (storage_offset * elem_bytes - x_offset_bytes)
            : (storage_offset * elem_bytes);
        y->set_storage_strides(strides);
        auto old_token = y->peek_storage_version();
        y->share_with(x, rel_offset_bytes);
        if (!y->_outputs.empty() && y->peek_storage_version() != old_token)
            propagate_deferred_view_saved_versions(this, x, y, old_token);
    } else {
        y->set_storage_strides(strides);
        auto old_token = y->peek_storage_version();
        y->share_with(x, 0);
        if (!y->_outputs.empty() && y->peek_storage_version() != old_token)
            propagate_deferred_view_saved_versions(this, x, y, old_token);
    }
}

static VarPtr strided_view_physical_grad(
        Var* target, const NanoVector& target_strides, int64 target_offset,
        const NanoVector& out_shape, const NanoVector& out_strides, int64 out_offset,
        Var* out, Var* dout) {
    int64 lo = std::min(target_offset, out_offset);
    int64 hi = std::max(target_offset, out_offset);
    auto extend_bounds = [&](const NanoVector& shp, const NanoVector& str, int64 off) {
        int64 cur_lo = off, cur_hi = off;
        for (size_t d = 0; d < shp.size(); ++d) {
            if (shp[d] <= 0) continue;
            int64 span = (shp[d] - 1) * str[d];
            if (span >= 0) cur_hi += span;
            else cur_lo += span;
        }
        if (cur_lo < lo) lo = cur_lo;
        if (cur_hi > hi) hi = cur_hi;
    };
    extend_bounds(target->shape, target_strides, target_offset);
    extend_bounds(out_shape, out_strides, out_offset);
    int64 buf_len = hi - lo + 1;

    TensorPlacementScope placement_scope(dout->placement);
    ExecutionBackendScope backend_scope(construction_target_backend(dout));
    auto out_idx = strided_flat_offsets(out_shape, out_strides, out_offset - lo, dout);
    auto self_idx = strided_flat_offsets(target->shape, target_strides, target_offset - lo, dout);
    // Accumulate and divide multiplicity in FP32 for FP16/BF16 inputs so large
    // expand multiplicities (e.g. 65536) do not overflow to inf.
    NanoString accum_dtype = (target->dtype() == ns_float16 || target->dtype() == ns_bfloat16)
        ? ns_float32 : target->dtype();
    VarPtr dout_cast = dout->dtype() == accum_dtype
        ? VarPtr(dout) : make_unary(dout, accum_dtype);
    auto flat_dout = make_reshape(contiguous_storage(dout_cast.ptr).ptr, NanoVector({out->num}));

    uint8_t zero_bytes[16] = {0};
    auto zero_scalar = make_array(zero_bytes, NanoVector(), accum_dtype);
    auto buf_zeros = make_broadcast_shape(zero_scalar.ptr, NanoVector({buf_len}), NanoVector());
    VarSlices vs_out(1);
    vs_out.slices[0].set_storage_offsets(out_idx.ptr);
    auto buf = make_setitem(buf_zeros.ptr, move(vs_out), flat_dout.ptr, ns_add);

    VarSlices vs_g1(1);
    vs_g1.slices[0].set_storage_offsets(self_idx.ptr);
    auto gathered_buf = make_getitem(buf.ptr, move(vs_g1));
    auto finish = [&](VarPtr grad) {
        if (grad->dtype() != target->dtype())
            grad = make_unary(grad.ptr, target->dtype());
        return make_reshape(grad.ptr, target->shape);
    };

    // For expansions, count zero-stride repetitions in integers. When the
    // remaining axes are injective no count scatter or gather is necessary,
    // even for a pitched tensor with more than 2^24 elements.
    int64 repeats = 1, longest_line = 1;
    NanoVector trimmed;
    vector<int64> strides;
    for (size_t i = 0; i < target_strides.size(); ++i) {
        const int64 extent = target->shape[i];
        if (target_strides[i] == 0) {
            repeats *= extent;
        } else {
            trimmed.push_back(extent);
            strides.push_back(target_strides[i]);
            longest_line = std::max(longest_line, extent);
        }
    }
    bool dense = false;
    bool wide = accum_dtype == ns_float64 || accum_dtype == ns_complex128;
    if (non_overlapping_layout(trimmed, strides, dense, false)) {
        if (repeats == 1) return finish(move(gathered_buf));
        float64 r64 = static_cast<float64>(repeats);
        float32 r32 = static_cast<float32>(repeats);
        auto divisor = wide ? make_array(&r64, NanoVector(), ns_float64)
                            : make_array(&r32, NanoVector(), ns_float32);
        return finish(make_binary(gathered_buf.ptr, divisor.ptr, ns_divide));
    }

    // Each line along a nonzero-stride axis contains an offset at most
    // once. Only the maximum multiplicity, not numel, limits FP32 counts.
    bool needs_fp64 = target->num / longest_line > (int64(1) << 24);
    USER_CHECK(!needs_fp64 || construction_target_backend(dout) != BackendId::Acl)
        << "ACL cannot count irregular strided overlaps with multiplicity potentially above 2^24";
    NanoString count_dtype = (wide || needs_fp64) ? ns_float64 : ns_float32;
    VarPtr cnt_zero_scalar, cnt_one_scalar;
    if (count_dtype == ns_float64) {
        float64 z64 = 0.0, o64 = 1.0;
        cnt_zero_scalar = make_array(&z64, NanoVector(), ns_float64);
        cnt_one_scalar = make_array(&o64, NanoVector(), ns_float64);
    } else {
        float32 z32 = 0.0f, o32 = 1.0f;
        cnt_zero_scalar = make_array(&z32, NanoVector(), ns_float32);
        cnt_one_scalar = make_array(&o32, NanoVector(), ns_float32);
    }
    auto counts_zeros = make_broadcast_shape(cnt_zero_scalar.ptr, NanoVector({buf_len}), NanoVector());
    auto ones = make_broadcast_shape(cnt_one_scalar.ptr, NanoVector({target->num}), NanoVector());
    VarSlices vs_cnt(1);
    vs_cnt.slices[0].set_storage_offsets(self_idx.ptr);
    auto counts = make_setitem(counts_zeros.ptr, move(vs_cnt), ones.ptr, ns_add);

    VarSlices vs_g2(1);
    vs_g2.slices[0].set_storage_offsets(self_idx.ptr);
    auto gathered_cnt = make_getitem(counts.ptr, move(vs_g2));
    if (!accum_dtype.is_complex() && gathered_cnt->dtype() != accum_dtype)
        gathered_cnt = make_unary(gathered_cnt.ptr, accum_dtype);
    return finish(make_binary(gathered_buf.ptr, gathered_cnt.ptr, ns_divide));
}

VarPtr StridedViewOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (grad_src == nullptr) {
        if (v_index != 0) return nullptr;
        if (x->num == 0 || out->num == 0) return make_number(0, x);
        if (!x->is_contiguous() || allocation_numel >= 0) {
            NanoVector x_strides;
            if (x->storage_strides.size() == x->shape.size()) {
                x_strides = x->storage_strides;
            } else {
                vector<int64> dense(x->shape.size());
                for (uint d = 0; d < x->shape.size(); ++d)
                    dense[d] = x->storage_stride(d);
                x_strides = NanoVector::make(dense.data(), dense.size());
            }
            int64 x_offset = 0;
            if (allocation_numel >= 0) {
                int64 elem_bytes = static_cast<int64>(x->dsize());
                int64 x_offset_bytes = static_cast<int64>(x->current_storage_offset_bytes());
                USER_CHECK(elem_bytes > 0 && x_offset_bytes % elem_bytes == 0)
                    << "strided_view gradient requires element-aligned storage offset";
                x_offset = x_offset_bytes / elem_bytes;
            }
            return strided_view_physical_grad(
                x, x_strides, x_offset, shape, strides, storage_offset, out, dout);
        }
        TensorPlacementScope placement_scope(dout->placement);
        ExecutionBackendScope backend_scope(construction_target_backend(dout));
        NanoString accum_dtype = (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16)
            ? ns_float32 : x->dtype();
        VarPtr dout_cast = dout->dtype() == accum_dtype
            ? VarPtr(dout) : make_unary(dout, accum_dtype);
        auto flat_dout = make_reshape(contiguous_storage(dout_cast.ptr).ptr, NanoVector({out->num}));
        uint8_t zero_bytes[16] = {0};
        auto zero_scalar = make_array(zero_bytes, NanoVector(), accum_dtype);
        auto flat_zeros = make_broadcast_shape(zero_scalar.ptr, NanoVector({x->num}), NanoVector());
        auto out_pos = strided_flat_offsets(shape, strides, storage_offset, dout);
        VarSlices vs(1);
        vs.slices[0].set_storage_offsets(out_pos.ptr);
        auto scattered = make_setitem(flat_zeros.ptr, move(vs), flat_dout.ptr, ns_add);
        if (scattered->dtype() != x->dtype())
            scattered = make_unary(scattered.ptr, x->dtype());
        return make_reshape(scattered.ptr, x->shape);
    }
    // Two-input form: gradients flow exclusively through `grad_src` (v_index == 1)
    // so `autograd.grad(y, self)` differentiates wrt `self` without double-counting root.
    if (v_index != 1) return nullptr;
    if (grad_src->num == 0 || out->num == 0) return make_number(0, grad_src);
    return strided_view_physical_grad(
        grad_src, self_strides, self_offset, shape, strides, storage_offset, out, dout);
}

} // namespace jittor
