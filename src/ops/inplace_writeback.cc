// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/inplace_writeback.h"
#include "core/op.h"
#include "mem/allocator.h"
#include "ops/op_register.h"
#include "runtime/device.h"
#include "runtime/runtime.h"
#include <algorithm>
#include <limits>
#include <mutex>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

bool try_ordered_unaliased_var_writeback(VarHolder* target, VarHolder* val_holder, BackendId accel) {
    if (!runtime_flag_no_grad()
            && (target->get_requires_grad() || val_holder->get_requires_grad()))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(target->has_conj_in_view() || val_holder->has_conj_in_view()))
        return false;
    Var *a = target->var, *b = val_holder->var;
    NanoString dtype = a->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16
            && dtype != ns_int32 && dtype != ns_int64)
        return false;
    if (a == b || !a->mem_ptr || !a->is_finished() || !a->allocator
            || !a->allocator->is_cuda() || target->view || target->views
            || a->share_src || a->liveness.forward.count() != 1
            || a->capture_owners || a->flag(VarFlags::_kept) || b->flag(VarFlags::_kept)
            || a->flag(VarFlags::_execution_failed) || b->flag(VarFlags::_execution_failed)
            || !a->is_stop_grad() || !b->is_stop_grad()
            || a->grad_hook || b->grad_hook
            || !a->is_contiguous() || !b->is_contiguous()
            || a->shape != b->shape || a->dtype() != b->dtype()
            || a->placement != b->placement || a->device_id != b->device_id)
        return false;
    if (a->placement.explicit_backend ? a->placement.device.backend != accel : !runtime_use_cuda())
        return false;
    if (a->allocator != get_allocator(Device{accel, a->device_id}, false))
        return false;
    Op* update = b->input();
    if (!update || !update->saved_storage_versions.empty()) return false;
    // Either `b` directly consumes `a` (in-place arithmetic / setitem update,
    // ordered after earlier readers of `a`), or `a` has no pending readers at
    // all and `b` is a lazy unmaterialized graph result (e.g. fresh
    // `new_empty().bernoulli_(p)` / `fill_()` / `copy_(lazy_rhs)`).
    const bool fresh_unread_fill = a->_outputs.empty() && a->liveness.backward.count() == 1
        && !b->is_finished() && !b->mem_ptr;
    if (!fresh_unread_fill) {
        bool ok_update = update->is_op(op_ids::binary())
            || (update->is_op(op_ids::setitem())
                && !update->_inputs.empty() && update->inputs().front() == a);
        if (!ok_update) return false;
        bool consumes_target = false;
        for (Var* input : update->inputs())
            consumes_target = consumes_target || input == a;
        if (!consumes_target) return false;
    }
    if (a->input() && !a->input()->saved_storage_versions.empty())
        return false;
    for (Op* reader : a->outputs()) {
        if (!reader->saved_storage_versions.empty()) return false;
        for (Var* output : reader->outputs())
            if (output->share_src == a) return false;
    }
    auto version = a->peek_storage_version();
    if (version && (version.use_count() != 2
            || version->externally_visible.load(std::memory_order_relaxed)))
        return false;
    if (a->autograd_alias && (a->autograd_alias.use_count() != 1
            || a->autograd_alias->version.use_count() != 1))
        return false;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (a->share_next) return false;
    }
    if (fresh_unread_fill && !version && !a->autograd_alias) {
        // Neither `data_ptr()` nor any alias or pending reader has ever
        // observed `a`'s storage. Replacing `target` with a lazy `copy(b)`
        // avoids materializing `b` or creating a `share_src` ring so chained
        // in-place ops (e.g. `new_empty().bernoulli_(p).div_(p)`) stay lazy.
        static auto make_copy = op_constructor<VarPtr, Var*>("copy");
        VarPtr keep_a(a);
        VarHolder copied(make_copy(b));
        copied.var->set_stop_grad();
        target->assign(&copied);
        target->own_holder();
        return true;
    }
    static auto make_write_back = op_constructor<vector<VarPtr>, vector<Var*>&&, vector<Var*>&&>("write_back");
    auto written = make_write_back(vector<Var*>{a}, vector<Var*>{b});
    written[0]->set_stop_grad();
    VarHolder result(move(written[0]));
    target->assign(&result);
    return true;
}

bool try_defer_unaliased_var_inplace(VarHolder* target, VarHolder* replacement,
                                     BackendId accel, bool fresh_result) {
    if (!runtime_flag_no_grad()
            && (target->get_requires_grad() || replacement->get_requires_grad()))
        return false;
    if (PREDICT_BRANCH_NOT_TAKEN(target->has_conj_in_view() || replacement->has_conj_in_view()))
        return false;
    Var *a = target->var, *b = replacement->var;
    NanoString dtype = a->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16) return false;
    if (a == b || a->mem_ptr || a->is_finished() || target->view || target->views
            || a->share_src || a->share_next
            || !a->is_stop_grad() || !b->is_stop_grad()
            || a->grad_hook || b->grad_hook
            || !a->is_contiguous()
            || a->shape != b->shape || a->dtype() != b->dtype()
            || a->placement != b->placement || a->device_id != b->device_id)
        return false;
    if (a->placement.explicit_backend ? a->placement.device.backend != accel : !runtime_use_cuda())
        return false;
    Op* producer = a->input();
    if (!producer || a->_inputs.size() != 1
            || a->flags.get(NodeFlags::_released) || producer->flags.get(NodeFlags::_released)
            || !producer->saved_storage_versions.empty())
        return false;
    if (a->holder != target || target->var_holder_prev != target || target->var_holder_next != target)
        return false;
    const int producer_claim = !producer->is_stop_grad() && producer->liveness.forward.active();
    if (a->liveness.forward.count() != 1 + producer_claim) return false;
    if (!fresh_result && producer->is_op(op_ids::empty())
            && a->_outputs.empty() && a->liveness.backward.count() == 1
            && b->is_contiguous() && !b->flag(VarFlags::_execution_failed)) {
        auto version = a->peek_storage_version();
        if (version && (version.use_count() != 2
                || version->externally_visible.load(std::memory_order_relaxed)))
            return false;
        if (a->autograd_alias && (a->autograd_alias.use_count() != 1
                || a->autograd_alias->version.use_count() != 1))
            return false;
        if (!version) version = a->storage_version_token();
        {
            static auto make_copy = op_constructor<VarPtr, Var*>("copy");
            VarHolder copied(make_copy(b));
            copied.var->set_stop_grad();
            target->assign(&copied);
        }
        target->own_holder();
        target->var->set_storage_version(move(version));
        return true;
    }
    if (!b->is_stop_grad()) return false;
    bool fresh_non_alias = false;
    if (fresh_result) {
        static OpId copy_id = has_op("copy") ? get_op_id("copy") : OpId{};
        static OpId fln_id = has_op("fast_layer_norm") ? get_op_id("fast_layer_norm") : OpId{};
        static OpId frms_id = has_op("fast_rms_norm") ? get_op_id("fast_rms_norm") : OpId{};
        static OpId fsilu_id = has_op("fast_silu") ? get_op_id("fast_silu") : OpId{};
        static OpId fcat2_id = has_op("fast_cat2") ? get_op_id("fast_cat2") : OpId{};
        static OpId fcatn_id = has_op("fast_cat_n") ? get_op_id("fast_cat_n") : OpId{};
        fresh_non_alias = producer->is_op(op_ids::unary()) || producer->is_op(op_ids::binary())
            || producer->is_op(op_ids::setitem()) || producer->is_op(op_ids::empty())
            || producer->is_op(op_ids::broadcast_to()) || producer->is_op(op_ids::code())
            || (has_op("copy") && producer->is_op(copy_id))
            || (has_op("fast_layer_norm") && producer->is_op(fln_id))
            || (has_op("fast_rms_norm") && producer->is_op(frms_id))
            || (has_op("fast_silu") && producer->is_op(fsilu_id))
            || (has_op("fast_cat2") && producer->is_op(fcat2_id))
            || (has_op("fast_cat_n") && producer->is_op(fcatn_id));
    }
    if (!fresh_non_alias && !((has_op("cublas_matmul") && producer->is_op(get_op_id("cublas_matmul")))
            || (has_op("cublas_batched_matmul") && producer->is_op(get_op_id("cublas_batched_matmul")))))
        return false;
    Op* update = b->input();
    if (!update || !update->saved_storage_versions.empty()) return false;
    const bool indexed = update->is_op(op_ids::setitem())
        && !update->_inputs.empty() && update->inputs().front() == a;
    if (!indexed && !update->is_op(op_ids::binary())) return false;
    int update_readers = 0;
    for (auto* consumer : a->outputs()) {
        if (consumer == update) { ++update_readers; continue; }
        if (!consumer->saved_storage_versions.empty()) return false;
        if (!indexed && fresh_result && (consumer->is_op(op_ids::reduce())
                || consumer->is_op(op_ids::unary()) || consumer->is_op(op_ids::binary())))
            continue;
        return false;
    }
    if (update_readers != 1 || (indexed && a->liveness.backward.count() != 2)) return false;
    auto version = a->peek_storage_version();
    if (version && (version.use_count() != 2
            || version->externally_visible.load(std::memory_order_relaxed)))
        return false;
    if (a->autograd_alias && (a->autograd_alias.use_count() != 1
            || a->autograd_alias->version.use_count() != 1))
        return false;
    VarPtr keep_a(a);
    if (fresh_result) {
        target->assign(replacement);
    } else {
        {
            static auto make_copy = op_constructor<VarPtr, Var*>("copy");
            VarHolder copied(make_copy(b));
            copied.var->set_stop_grad();
            target->assign(&copied);
        }
        target->own_holder();
    }
    a->set_storage_version({});
    a->autograd_alias.reset();
    if (version) target->var->set_storage_version(move(version));
    return true;
}

VarHolder* diagonal_strided_holder(VarHolder* input, int64 offset, int64 dim1, int64 dim2,
                                   int64& out_start) {
    input->resolve_dynamic_layout_if_needed();
    const auto& sizes = input->var->shape;
    const int rank = sizes.size();
    USER_CHECK(dim1 >= 0 && dim1 < rank && dim2 >= 0 && dim2 < rank && dim1 != dim2)
        << "diagonal requires two distinct, normalized dimensions";
    auto strides = input->get_storage_strides();
    if (!input->var->num && !input->var->storage_strides.size()) {
        int64 dense[NanoVector::max_tensor_rank];
        dense[rank - 1] = 1;
        for (int i = rank - 1; i > 0; --i) {
            int64 extent = std::max<int64>(1, sizes[i]);
            USER_CHECK(dense[i] <= std::numeric_limits<int64>::max() / extent)
                << "empty diagonal stride overflow";
            dense[i - 1] = dense[i] * extent;
        }
        strides = NanoVector::make(dense, rank);
    }
    NanoVector shape, steps;
    for (int i = 0; i < rank; ++i) {
        if (i == dim1 || i == dim2) continue;
        shape.push_back(sizes[i]);
        steps.push_back(strides[i]);
    }
    const int64 length = offset >= 0
        ? std::min(sizes[dim1], sizes[dim2] - offset)
        : std::min(sizes[dim1] + offset, sizes[dim2]);
    shape.push_back(std::max<int64>(0, length));
    USER_CHECK(strides[dim1] <= std::numeric_limits<int64>::max() - strides[dim2])
        << "diagonal stride overflow";
    steps.push_back(strides[dim1] + strides[dim2]);

    out_start = 0;
    if (length > 0) {
        const int64 shift = offset < 0 ? -offset : offset;
        const int64 step = strides[offset < 0 ? dim1 : dim2];
        USER_CHECK(!shift || step <= std::numeric_limits<int64>::max() / shift)
            << "diagonal offset overflow";
        out_start = shift * step;
    }
    return input->strided_view(move(shape), move(steps), out_start);
}

VarHolder* compose_transpose_holder(VarHolder* holder, NanoVector axes) {
    static auto make_transpose = op_constructor<VarPtr, Var*, NanoVector>("transpose");
    if (PREDICT_BRANCH_NOT_TAKEN(holder->has_conj_in_view()))
        holder->refresh_conj_if_stale();
    int ndim = holder->var->shape.size();
    unique_ptr<VarHolder> source;
    NanoVector prior;
    if (runtime_flag_no_grad() || holder->var->is_stop_grad()) {
        prior = holder->transpose_view_axes();
        if (prior.size()) {
            source.reset(holder->transpose_view_source());
        } else {
            prior = holder->producer_transpose_axes();
            if (prior.size()) source.reset(new VarHolder(holder->var->input()->inputs().front()));
        }
    }
    VarHolder* base = holder;
    if (source && static_cast<int>(prior.size()) == ndim) {
        NanoVector composed;
        bool identity = true;
        for (int i = 0; i < ndim; i++) {
            composed.push_back(prior[axes[i]]);
            identity = identity && composed[i] == i;
        }
        if (identity) return source.release();
        base = source.get();
        axes = composed;
    }
    unique_ptr<VarHolder> out(new VarHolder(make_transpose(base->var, axes)));
    out->set_transpose_view_of(base, axes);
    return out.release();
}

} // namespace jittor
