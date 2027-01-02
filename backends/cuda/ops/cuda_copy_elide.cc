// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "ops/cuda_decode_common.h"
#include "ops/composite/getitem_op.h"

namespace jittor {
namespace cuda_decode_ops {
using namespace compat_fast_detail;

bool try_cuda_fast_copy_cat_slice_elide(PyObject* dst_obj, PyObject* src_obj) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || save_mem || profiler_enable || step_trace_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    if (!is_plain_frontend_var(dst_obj) || !is_plain_frontend_var(src_obj)
            || has_blocking_torch_wrapper_state(dst_obj, true)
            || has_blocking_torch_wrapper_state(src_obj, true))
        return false;
    auto* dh = GET_RAW_PTR(VarHolder, dst_obj);
    auto* sh = GET_RAW_PTR(VarHolder, src_obj);
    if (!dh || !dh->var || !sh || !sh->var) return false;
    if (!var_holder_is_detached_or_no_grad(dh) || !var_holder_is_detached_or_no_grad(sh))
        return false;
    Var* dst = dh->var;
    Var* src = sh->var;
    if (!dst->is_finished() || !dst->mem_ptr || !dst->allocator || !dst->allocator->is_cuda()
            || !dst->is_contiguous() || dst->num <= 0
            || dst->is_meta || dst->flag(VarFlags::_kept)
            || dst->flag(VarFlags::_execution_failed)
            || dst->capture_owners)
        return false;
    if (dh->view && !dh->storage_view_is_physical())
        return false;
    {
        VarHolder* view_base = (dh->view && dh->view->base) ? dh->view->base : dh;
        for (auto* record = view_base->views; record; record = record->next) {
            if (!record->owner->storage_view_is_physical()) return false;
        }
    }
    if (src->is_finished() || src->shape != dst->shape || src->dtype() != dst->dtype()
            || src->num != dst->num || src->is_meta
            || src->flag(VarFlags::_kept) || src->flag(VarFlags::_execution_failed))
        return false;
    if (dst->input() && !dst->input()->saved_storage_versions.empty())
        return false;

    static const bool has_reshape = has_op("reshape");
    static const bool has_clone = has_op("clone");
    static const bool has_fcatn = has_op("fast_cat_n");
    static const bool has_concat = has_op("concat");
    static const OpId reshape_id = has_reshape ? get_op_id("reshape") : OpId{};
    static const OpId clone_id = has_clone ? get_op_id("clone") : OpId{};
    static const OpId fcatn_id = has_fcatn ? get_op_id("fast_cat_n") : OpId{};
    static const OpId concat_id = has_concat ? get_op_id("concat") : OpId{};

    // Unwrap contiguous CloneOp / ReshapeOp hops on src to reach GetitemOp.
    Var* cur = src;
    for (int hops = 0; hops < 8 && cur && !cur->is_finished(); ++hops) {
        Op* op = cur->input();
        if (!op || op_has_control_deps(op) || !op->saved_storage_versions.empty())
            return false;
        if (((has_clone && op->is_op(clone_id)) || (has_reshape && op->is_op(reshape_id)))
                && !op->_inputs.empty()) {
            Var* prev = op->inputs().front();
            if (!prev || prev->num != dst->num || prev->dtype() != dst->dtype()
                    || !prev->is_contiguous())
                return false;
            cur = prev;
            continue;
        }
        break;
    }
    if (!cur || cur->is_finished()) return false;
    auto* gop = dynamic_cast<GetitemOp*>(cur->input());
    if (!gop || op_has_control_deps(gop) || !gop->saved_storage_versions.empty()
            || gop->pending_dynamic_infer || gop->pending_dynamic_inputs
            || gop->_inputs.size() != 1 || gop->_outputs.size() != 1
            || gop->vs.n != 1 || !gop->vs.slices[0].is_slice())
        return false;
    Var* cat_v = gop->inputs().front();
    if (!cat_v || cat_v->is_finished() || cat_v->shape.size() != 1
            || cat_v->dtype() != dst->dtype() || cat_v->num <= 0
            || cat_v->is_meta || cat_v->flag(VarFlags::_kept)
            || cat_v->flag(VarFlags::_execution_failed))
        return false;

    Slice sl = gop->vs.slices[0].slice;
    const int64 cat_len = cat_v->shape[0];
    if ((sl.mask & 4) == 0 && sl.step == 0) return false;
    sl.fill(cat_len);
    if (sl.step != 1 || sl.start < 0 || sl.stop < sl.start
            || (sl.stop - sl.start) != dst->num)
        return false;

    Op* cat_op = cat_v->input();
    if (!cat_op || op_has_control_deps(cat_op) || !cat_op->saved_storage_versions.empty())
        return false;
    if (!((has_fcatn && cat_op->is_op(fcatn_id))
            || (has_concat && cat_op->is_op(concat_id))))
        return false;

    // Verify every input of cat_op resolves purely to an already-finished valid
    // contiguous CUDA buffer (guaranteeing no pending side effects or execution
    // errors in the elided concat), and locate the exact slice matching dst.
    Var* matched_leaf = nullptr;
    int64 offset = 0;
    for (Var* iv : cat_op->inputs()) {
        if (!iv || iv->shape.size() != 1 || iv->num < 0 || iv->dtype() != dst->dtype()
                || iv->is_meta || iv->flag(VarFlags::_kept)
                || iv->flag(VarFlags::_execution_failed))
            return false;
        Var* iv_leaf = iv;
        for (int hops = 0; hops < 4 && iv_leaf && !iv_leaf->is_finished(); ++hops) {
            Op* op = iv_leaf->input();
            if (!op || op_has_control_deps(op) || !op->saved_storage_versions.empty()
                    || op->_inputs.empty())
                return false;
            if ((has_clone && op->is_op(clone_id)) || (has_reshape && op->is_op(reshape_id))) {
                Var* prev = op->inputs().front();
                if (!prev || prev->num != iv->num || prev->dtype() != dst->dtype()
                        || !prev->is_contiguous())
                    return false;
                iv_leaf = prev;
                continue;
            }
            return false;
        }
        if (!iv_leaf || !iv_leaf->is_finished() || !iv_leaf->is_contiguous()
                || (iv_leaf->num > 0 && (!iv_leaf->mem_ptr || !iv_leaf->allocator
                                         || !iv_leaf->allocator->is_cuda()))
                || iv_leaf->flag(VarFlags::_execution_failed))
            return false;
        if (offset == sl.start && iv->num == dst->num) {
            matched_leaf = iv_leaf;
        }
        offset += iv->num;
    }
    if (!matched_leaf || offset != cat_len) return false;

    // Exact self-copy: dst already holds the identical contiguous GPU storage as the slice.
    // Because zero bytes change, cat_v and its read-only slice/reshape/clone descendants
    // stay valid; any later mutation of dst will still see cat_op via saved_storage_readers.
    if (matched_leaf->mem_ptr != dst->mem_ptr
            || matched_leaf->allocator != dst->allocator
            || matched_leaf->allocation != dst->allocation
            || matched_leaf->num != dst->num
            || matched_leaf->dtype() != dst->dtype())
        return false;

    // Verify no capture_owners or saved_storage_versions on overlapping share-ring aliases,
    // and ensure every saved storage reader is strictly cat_v or a pure non-backward
    // slice/reshape/clone descendant of cat_v.
    vector<Var*> written_vars;
    written_vars.push_back(dst);
    if (dst->share_next) {
        const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dst->mem_ptr);
        const uintptr_t d_hi = d_lo + static_cast<size_t>(dst->size);
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        for (Var* m = dst->share_next; m != dst; m = m->share_next) {
            if (!m) continue;
            bool overlaps = false;
            if (m->mem_ptr && m->allocator == dst->allocator && m->allocation == dst->allocation) {
                const uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                const size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                const uintptr_t m_hi = m_lo + m_span;
                overlaps = (m_span == 0) || !(m_hi <= d_lo || d_hi <= m_lo);
            }
            if (!overlaps) continue;
            if (m->capture_owners || (m->input() && !m->input()->saved_storage_versions.empty()))
                return false;
            written_vars.push_back(m);
        }
    }
    auto readers = saved_storage_readers(written_vars);
    for (Var* r : readers) {
        if (!r || r->flag(VarFlags::_needed_by_backward)) return false;
        Var* probe = r;
        bool under_cat = (probe == cat_v);
        for (int hops = 0; !under_cat && hops < 8 && probe && !probe->is_finished(); ++hops) {
            Op* op = probe->input();
            if (!op || op_has_control_deps(op) || !op->saved_storage_versions.empty()
                    || op->_inputs.size() != 1)
                break;
            bool ok_op = false;
            if ((has_clone && op->is_op(clone_id)) || (has_reshape && op->is_op(reshape_id))) {
                ok_op = true;
            } else if (dynamic_cast<GetitemOp*>(op) != nullptr) {
                ok_op = true;
            }
            if (!ok_op) break;
            probe = op->inputs().front();
            if (probe == cat_v) under_cat = true;
        }
        if (!under_cat) return false;
    }

    dh->record_inplace_write();
    if (dst->share_next) {
        auto ver = dst->peek_storage_version();
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        for (Var* m = dst->share_next; m != dst; m = m->share_next) {
            if (!m) continue;
            auto peer = m->peek_storage_version();
            if (peer && peer != ver)
                peer->externally_visible.store(true, std::memory_order_relaxed);
        }
    }
    PyObject** dp = _PyObject_GetDictPtr(dst_obj);
    PyObject* dd = dp ? *dp : nullptr;
    if (dd && PyDict_CheckExact(dd)) {
        static PyObject* k_widen = PyUnicode_InternFromString("_jt_widen_f64_src");
        if (PyDict_GetItem(dd, k_widen) != nullptr) {
            PyDict_DelItem(dd, k_widen);
            PyErr_Clear();
        }
    }
    return true;
}

void cuda_fast_cast_copy_launch(
    const MutableCudaDst& dst, int dst_dt_id, const void* src_ptr, int src_dt_id
) {
    FastEagerCudaScope scope(dst.dev_id);
    note_cuda_mutable_dst_written(dst);
    StepTraceDirectOpScope trace("cuda_fast_cast_copy", dst.dev_id, dst.var->size);
    cuda_fast_cast_copy(dst.ptr, dst_dt_id, src_ptr, src_dt_id, dst.var->num);
}

} // namespace cuda_decode_ops
} // namespace jittor
#endif // defined(IS_CUDA) && !defined(IS_COREX)
