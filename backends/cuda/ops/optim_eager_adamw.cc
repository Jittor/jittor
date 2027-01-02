// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA eager multi-tensor fused AdamW dispatch and fast-ops diagnostic counters.
// Compiled only on CUDA builds (IS_CUDA && !IS_COREX) and registered into core
// backend_dispatch hooks.

#include "ops/optim_eager_common.h"
#include "ops/dispatch_common.h"
#include "ops/backend_dispatch.h"
#include "ops/composite/fused_adamw_op.h"
#include <limits>

namespace jittor {
using namespace compat_fast_detail;
using namespace cuda_optim_eager_detail;

namespace {

#if defined(IS_CUDA) && !defined(IS_COREX)

bool try_cuda_eager_fused_adamw_impl(PyObject* active_entries, double lr, double beta1,
                                     double beta2, double weight_decay, double eps,
                                     bool torch_foreach, bool scalar_recip) {
    if (!runtime_flag_no_grad() || keep_graph || save_mem || profiler_enable
            || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !PyList_CheckExact(active_entries))
        return false;
    const Py_ssize_t n = PyList_GET_SIZE(active_entries);
    if (n <= 0 || n > std::numeric_limits<int>::max()) return false;

    struct Entry {
        VarHolder* ph;
        VarHolder* mh;
        VarHolder* vh;
        void* p;
        void* m;
        void* v;
        const void* g;
        int64_t numel;
        size_t bytes;
        int64_t step;
        int dtype_id;
        VarHolder* ch;
        PyObject* c_obj;
        void* c_ptr;
        bool c_is_f64;
    };

    // Snapshot references so GIL-free executor locks never observe mutated lists.
    PyObjHolder entries_tuple(PyList_AsTuple(active_entries));
    if (!entries_tuple.obj) {
        PyErr_Clear();
        return false;
    }

    vector<Entry> parsed;
    parsed.reserve(static_cast<size_t>(n));
    vector<Var*> written_vars;
    written_vars.reserve(static_cast<size_t>(n) * 3);
    struct ByteSpan { uintptr_t lo, hi; };
    vector<ByteSpan> written_spans;
    written_spans.reserve(static_cast<size_t>(n) * 3);
    vector<CudaWritableShareTarget> shared_targets;
    vector<StorageVersionPtr> peer_versions_to_invalidate;
    int dev_id = -1;
    bool synced_pending_grads = false;

    for (int pass = 0; pass < 2; ++pass) {
        bool need_restart = false;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PyTuple_GET_ITEM(entries_tuple.obj, i);
            if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 5) return false;
            PyObject* p_obj = PyTuple_GET_ITEM(item, 0);
            PyObject* m_obj = PyTuple_GET_ITEM(item, 1);
            PyObject* v_obj = PyTuple_GET_ITEM(item, 2);
            PyObject* g_obj = PyTuple_GET_ITEM(item, 3);
            PyObject* s_obj = PyTuple_GET_ITEM(item, 4);
            PyObject* c_obj = nullptr;
            if (PyTuple_CheckExact(s_obj) && PyTuple_GET_SIZE(s_obj) == 2) {
                c_obj = PyTuple_GET_ITEM(s_obj, 1);
                s_obj = PyTuple_GET_ITEM(s_obj, 0);
            }
            if (!PyObject_TypeCheck(p_obj, &PyjtVarHolder.ht_type)
                    || !PyObject_TypeCheck(m_obj, &PyjtVarHolder.ht_type)
                    || !PyObject_TypeCheck(v_obj, &PyjtVarHolder.ht_type)
                    || !PyObject_TypeCheck(g_obj, &PyjtVarHolder.ht_type)
                    || !PyLong_Check(s_obj))
                return false;
            auto* gh = GET_RAW_PTR(VarHolder, g_obj);
            Var* gv = gh->var;
            if (!gv) return false;
            // Common path: all grads already finished -> single pass with zero
            // pre-scan overhead. If any grad is still pending, batch-sync all
            // remaining pending CUDA grads once and restart cleanly if i > 0.
            if (PREDICT_BRANCH_NOT_TAKEN(!gv->is_finished())) {
                if (synced_pending_grads) return false;
                vector<VarHolder*> pending_grads;
                for (Py_ssize_t j = i; j < n; ++j) {
                    PyObject* jitem = PyTuple_GET_ITEM(entries_tuple.obj, j);
                    if (!PyTuple_CheckExact(jitem) || PyTuple_GET_SIZE(jitem) != 5) return false;
                    PyObject* jg_obj = PyTuple_GET_ITEM(jitem, 3);
                    if (!PyObject_TypeCheck(jg_obj, &PyjtVarHolder.ht_type)) return false;
                    auto* jgh = GET_RAW_PTR(VarHolder, jg_obj);
                    Var* jgv = jgh->var;
                    if (!jgv || jgv->flag(VarFlags::_kept) || jgv->flag(VarFlags::_execution_failed)
                            || !jgv->is_contiguous())
                        return false;
                    if (!jgv->is_finished()) {
                        if (jgv->is_meta
                                || (jgv->placement.explicit_backend
                                    && jgv->placement.device.backend != BackendId::Cuda))
                            return false;
                        pending_grads.push_back(jgh);
                    }
                }
                if (!pending_grads.empty()) {
                    sync(pending_grads, false, false);
                }
                synced_pending_grads = true;
                if (i > 0) {
                    parsed.clear();
                    written_vars.clear();
                    written_spans.clear();
                    shared_targets.clear();
                    dev_id = -1;
                    need_restart = true;
                    break;
                }
                gv = gh->var;
                if (!gv || !gv->is_finished()) return false;
            }
            int overflow = 0;
            long long step_val = PyLong_AsLongLongAndOverflow(s_obj, &overflow);
            if (overflow || (step_val == -1 && PyErr_Occurred()) || step_val < 0
                    || step_val == std::numeric_limits<int64_t>::max()) {
                PyErr_Clear();
                return false;
            }
            VarHolder* ch = nullptr;
            void* c_ptr = nullptr;
            bool c_is_f64 = false;
            if (PREDICT_BRANCH_NOT_TAKEN(c_obj != nullptr)) {
                if (!is_plain_frontend_var(c_obj) || has_blocking_torch_wrapper_state(c_obj))
                    return false;
                ch = GET_RAW_PTR(VarHolder, c_obj);
                Var* cv = ch->var;
                if (!cv || ch->get_requires_grad() || !holder_views_are_physical(ch)
                        || !cv->is_finished() || cv->flag(VarFlags::_kept)
                        || cv->flag(VarFlags::_execution_failed) || cv->is_meta
                        || cv->num != 1 || !cv->is_contiguous()
                        || !cv->mem_ptr || !cv->allocator || cv->allocator->is_cuda())
                    return false;
                const NanoString cdt = cv->dtype();
                if (cdt == ns_float32) c_is_f64 = false;
                else if (cdt == ns_float64) c_is_f64 = true;
                else return false;
                if (!check_var_self_writable_fast(cv)) return false;
                const uintptr_t c_lo = reinterpret_cast<uintptr_t>(cv->mem_ptr);
                const uintptr_t c_hi = c_lo + static_cast<size_t>(cv->size);
                if (PREDICT_BRANCH_NOT_TAKEN(cv->share_next != nullptr)) {
                    shared_targets.push_back({cv->allocator, cv->allocation, cv, c_lo, c_hi});
                }
                written_vars.push_back(cv);
                written_spans.push_back({c_lo, c_hi});
                c_ptr = cv->mem_ptr;
            }
            auto* ph = GET_RAW_PTR(VarHolder, p_obj);
            auto* mh = GET_RAW_PTR(VarHolder, m_obj);
            auto* vh = GET_RAW_PTR(VarHolder, v_obj);
            Var* pv = ph->var;
            Var* mv = mh->var;
            Var* vv = vh->var;
            if (!pv || !mv || !vv) return false;
            if (!holder_views_are_physical(ph) || !holder_views_are_physical(mh)
                    || !holder_views_are_physical(vh))
                return false;
            if (has_blocking_torch_wrapper_state(p_obj)
                    || has_blocking_torch_wrapper_state(m_obj)
                    || has_blocking_torch_wrapper_state(v_obj))
                return false;
            const NanoString dt = pv->dtype();
            int dtype_id = -1;
            if (dt == ns_float32) dtype_id = 0;
            else if (dt == ns_float16) dtype_id = 1;
            else if (dt == ns_bfloat16) dtype_id = 2;
            else return false;
            if (mv->dtype() != dt || vv->dtype() != dt || gv->dtype() != dt) return false;
            if (pv->shape != mv->shape || pv->shape != vv->shape || pv->shape != gv->shape)
                return false;

            auto check_ready_writable = [&](Var* v) -> bool {
                if (!v->is_finished() || v->flag(VarFlags::_kept)
                        || v->flag(VarFlags::_execution_failed)
                        || !v->is_contiguous())
                    return false;
                if (!check_var_self_writable_fast(v)) return false;
                if (PREDICT_BRANCH_NOT_TAKEN(v->share_next != nullptr)) {
                    if (!v->mem_ptr || !v->allocator) return false;
                    const uintptr_t vlo = reinterpret_cast<uintptr_t>(v->mem_ptr);
                    shared_targets.push_back({
                        v->allocator, v->allocation, v, vlo, vlo + static_cast<size_t>(v->size)
                    });
                }
                if (v->num == 0) {
                    return !v->placement.explicit_backend
                        || v->placement.device.backend == BackendId::Cuda;
                }
                if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda()) return false;
                const int d = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
                if (d < 0 || d >= 64) return false;
                if (dev_id < 0) dev_id = d;
                else if (dev_id != d) return false;
                return true;
            };
            if (!check_ready_writable(pv) || !check_ready_writable(mv) || !check_ready_writable(vv))
                return false;
            if (!gv->is_finished() || gv->flag(VarFlags::_kept)
                    || gv->flag(VarFlags::_execution_failed) || !gv->is_contiguous())
                return false;
            if (gv->num == 0) {
                if (gv->placement.explicit_backend
                        && gv->placement.device.backend != BackendId::Cuda)
                    return false;
            } else {
                if (!gv->mem_ptr || !gv->allocator || !gv->allocator->is_cuda()) return false;
                const int gd = gv->device_id < 0 ? allocation_device(gv->allocator).index : gv->device_id;
                if (gd < 0 || gd >= 64) return false;
                if (dev_id < 0) dev_id = gd;
                else if (dev_id != gd) return false;
            }
            const size_t elem_bytes = static_cast<size_t>(pv->size);
            if (pv->num > 0) {
                const uintptr_t p_lo = reinterpret_cast<uintptr_t>(pv->mem_ptr);
                const uintptr_t m_lo = reinterpret_cast<uintptr_t>(mv->mem_ptr);
                const uintptr_t v_lo = reinterpret_cast<uintptr_t>(vv->mem_ptr);
                written_spans.push_back({p_lo, p_lo + elem_bytes});
                written_spans.push_back({m_lo, m_lo + elem_bytes});
                written_spans.push_back({v_lo, v_lo + elem_bytes});
                written_vars.push_back(pv);
                written_vars.push_back(mv);
                written_vars.push_back(vv);
            }
            parsed.push_back(Entry{
                ph, mh, vh, pv->mem_ptr, mv->mem_ptr, vv->mem_ptr, gv->mem_ptr,
                pv->num, elem_bytes, static_cast<int64_t>(step_val), dtype_id,
                ch, c_obj, c_ptr, c_is_f64
            });
        }
        if (!need_restart) break;
    }

    if (written_spans.size() > 1) {
        std::sort(written_spans.begin(), written_spans.end(),
                  [](const ByteSpan& a, const ByteSpan& b) { return a.lo < b.lo; });
        for (size_t i = 1; i < written_spans.size(); ++i) {
            if (written_spans[i - 1].hi > written_spans[i].lo) return false;
        }
    }
    for (const auto& e : parsed) {
        if (e.numel <= 0) continue;
        const uintptr_t g_lo = reinterpret_cast<uintptr_t>(e.g);
        const uintptr_t g_hi = g_lo + e.bytes;
        auto it = std::lower_bound(
            written_spans.begin(), written_spans.end(), g_lo,
            [](const ByteSpan& s, uintptr_t x) { return s.hi <= x; });
        if (it != written_spans.end() && it->lo < g_hi) return false;
    }
    if (!validate_and_collect_cuda_share_rings(
            shared_targets, written_vars, peer_versions_to_invalidate))
        return false;

    if (dev_id < 0) {
        // Every active tensor was zero-sized: nothing to launch on GPU, but
        // still enforce the primary-CUDA-context contract before bumping versions.
        if (!parsed.empty()) cuda_assert_primary_context(-1);
        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            return false;
        for (const auto& e : parsed) {
            e.ph->record_inplace_write();
            e.mh->record_inplace_write();
            e.vh->record_inplace_write();
            if (e.ch && e.c_ptr) {
                const double next_step = static_cast<double>(e.step + 1);
                if (e.c_is_f64) *static_cast<double*>(e.c_ptr) = next_step;
                else *static_cast<float*>(e.c_ptr) = static_cast<float>(next_step);
                e.ch->record_inplace_write();
            }
        }
        invalidate_collected_peer_versions(peer_versions_to_invalidate);
        return true;
    }

    // Group indices by (step, dtype_id). Most optimizer steps have 1 bucket.
    struct Bucket {
        int64_t step;
        int dtype_id;
        vector<void*> p, m, v;
        vector<const void*> g;
        vector<int64_t> numels;
    };
    vector<Bucket> buckets;
    for (const auto& e : parsed) {
        if (e.numel <= 0) continue;
        Bucket* target = nullptr;
        for (auto& b : buckets) {
            if (b.step == e.step && b.dtype_id == e.dtype_id) {
                target = &b;
                break;
            }
        }
        if (!target) {
            buckets.push_back(Bucket{e.step, e.dtype_id, {}, {}, {}, {}, {}});
            target = &buckets.back();
        }
        target->p.push_back(e.p);
        target->m.push_back(e.m);
        target->v.push_back(e.v);
        target->g.push_back(e.g);
        target->numels.push_back(e.numel);
    }

    {
        FastEagerCudaScope scope(dev_id, true);
        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            return false;
        for (const auto& b : buckets) {
            cuda_fast_fused_adamw(
                b.p.data(), b.m.data(), b.v.data(), b.g.data(),
                b.numels.data(), static_cast<int>(b.p.size()),
                b.dtype_id, static_cast<double>(b.step + 1),
                lr, beta1, beta2, weight_decay, eps, torch_foreach, scalar_recip);
        }
    }
    for (const auto& e : parsed) {
        e.ph->record_inplace_write();
        e.mh->record_inplace_write();
        e.vh->record_inplace_write();
        if (PREDICT_BRANCH_NOT_TAKEN(e.ch && e.c_ptr)) {
            const double next_step = static_cast<double>(e.step + 1);
            if (e.c_is_f64) *static_cast<double*>(e.c_ptr) = next_step;
            else *static_cast<float*>(e.c_ptr) = static_cast<float>(next_step);
            e.ch->record_inplace_write();
            if (e.c_obj) {
                PyObject** dict_ptr = _PyObject_GetDictPtr(e.c_obj);
                PyObject* cdict = dict_ptr ? *dict_ptr : nullptr;
                if (cdict && PyDict_CheckExact(cdict)) {
                    static PyObject* k_widen = PyUnicode_InternFromString("_jt_widen_f64_src");
                    if (PyDict_GetItem(cdict, k_widen) != nullptr) {
                        PyDict_DelItem(cdict, k_widen);
                        PyErr_Clear();
                    }
                }
            }
        }
    }
    invalidate_collected_peer_versions(peer_versions_to_invalidate);
    return true;
}

uint64 cuda_fast_slice_write_vec16_count_impl() {
    return cuda_fast_ops_test_slice_write_vec16_count();
}

int cuda_fast_ops_test_scratch_wait_event_count_impl() {
    return cuda_fast_ops_test_scratch_wait_event_count();
}

static const CudaEagerAdamwHooks kCudaEagerAdamwHooks = {
    try_cuda_eager_fused_adamw_impl,
    cuda_fast_slice_write_vec16_count_impl,
    cuda_fast_ops_test_scratch_wait_event_count_impl,
};

struct CudaEagerAdamwHooksRegistrar {
    CudaEagerAdamwHooksRegistrar() {
        register_cuda_eager_adamw_hooks(&kCudaEagerAdamwHooks);
    }
} g_cuda_eager_adamw_hooks_registrar;

#endif  // defined(IS_CUDA) && !defined(IS_COREX)

} // namespace

namespace cuda_dispatch {
void register_optim_eager_adamw() {}
} // namespace cuda_dispatch

} // namespace jittor
