// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// ACL eager multi-tensor AdamW and clip_grad_norm_ direct-exec dispatch.
// Compiled only on ACL builds and registered into core backend_dispatch hooks.

#include "bindings/pyjt/fast/py_fast_internal.h"
#include "core/executor.h"
#include "ops/backend_dispatch.h"
#include "runtime/backend.h"
#ifdef IS_ACL
#include "acl_runtime.h"
#include "aclops/adamw_op_acl.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace jittor {
using namespace compat_fast_detail;

namespace {

#ifdef IS_ACL

static inline bool acl_holder_views_are_physical(VarHolder* h) noexcept {
    if (!h || (!h->view && !h->views)) return true;
    if (h->view && !h->storage_view_is_physical()) return false;
    VarHolder* base = (h->view && h->view->base) ? h->view->base : h;
    for (auto* record = base->views; record; record = record->next)
        if (!record->owner->storage_view_is_physical()) return false;
    return true;
}

static inline bool acl_is_pure_view_op(Op* op) {
    if (!op) return false;
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    return op->is_op(op_ids::getitem())
        || (has_op("reshape") && op->is_op(reshape_id))
        || (has_op("clone") && op->is_op(clone_id));
}

static inline bool acl_finished_view_op_blocks_inplace_write(Op* op, int depth = 0) {
    if (depth > 8 || !op || !op->is_finished() || !acl_is_pure_view_op(op)) return true;
    for (Var* ov : op->outputs()) {
        if (!ov) continue;
        if (!ov->is_finished() || ov->capture_owners || ov->flag(VarFlags::_kept)) return true;
        if (!ov->mem_ptr && (ov->holder || ov->flag(VarFlags::_needed_by_backward))) return true;
        for (Op* next_op : ov->_outputs)
            if (acl_finished_view_op_blocks_inplace_write(next_op, depth + 1)) return true;
    }
    return false;
}

static inline bool acl_var_outputs_block_inplace_write(Var* v) {
    for (Op* out_op : v->_outputs)
        if (acl_finished_view_op_blocks_inplace_write(out_op)) return true;
    return false;
}

static inline bool acl_var_input_blocks_inplace_write(Var* v) {
    if (!v->input() || v->input()->saved_storage_versions.empty()) return false;
    return !(v->is_finished() && v->mem_ptr && v->input()->is_finished()
             && acl_is_pure_view_op(v->input()));
}

static inline bool acl_check_var_self_writable_fast(Var* v) {
    if (v->capture_owners) return false;
    if (!v->_outputs.empty() && acl_var_outputs_block_inplace_write(v)) return false;
    if (v->input() && acl_var_input_blocks_inplace_write(v)) return false;
    return true;
}

bool try_acl_eager_fused_adamw_impl(PyObject* active_entries, double lr, double beta1,
                                    double beta2, double weight_decay, double eps) {
    if (!runtime_flag_no_grad() || keep_graph || save_mem || profiler_enable
            || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || !PyList_CheckExact(active_entries))
        return false;
    const Py_ssize_t n = PyList_GET_SIZE(active_entries);
    if (n <= 0) return false;

    struct Entry {
        VarHolder* ph;
        VarHolder* mh;
        VarHolder* vh;
        void* p;
        void* m;
        void* v;
        const void* g;
        int64_t numel;
        int64_t step;
        int dtype_id;
        VarHolder* ch;
        void* c_ptr;
        bool c_is_f64;
    };

    PyObjHolder entries_tuple(PyList_AsTuple(active_entries));
    if (!entries_tuple.obj) {
        PyErr_Clear();
        return false;
    }

    // Drain any in-flight async worker batch and submit pending backward/clip
    // ops (e.g. clip_grad_norm_ grad scaling) on the compute stream without
    // stalling the host on the device.
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        async_exec_wait();

    vector<Var*> to_sync;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_GET_ITEM(entries_tuple.obj, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 5) return false;
        for (int k = 0; k < 4; ++k) {
            PyObject* obj = PyTuple_GET_ITEM(item, k);
            if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) return false;
            auto* h = GET_RAW_PTR(VarHolder, obj);
            Var* v = h->var;
            if (!v) return false;
            if (!v->is_finished()) to_sync.push_back(v);
        }
    }
    if (!to_sync.empty())
        runtime_executor().run_sync(std::move(to_sync), /*device_sync=*/false, /*weak_sync=*/false);

    vector<Entry> parsed;
    parsed.reserve(static_cast<size_t>(n));
    vector<Var*> written_vars;
    written_vars.reserve(static_cast<size_t>(n) * 4);
    std::unordered_set<const void*> written_ptrs;
    std::unordered_set<const void*> counter_ptrs;
    written_ptrs.reserve(static_cast<size_t>(n) * 4);
    vector<StorageVersionPtr> peer_versions;
    struct ByteSpan { uintptr_t lo, hi; };
    vector<ByteSpan> writable_spans, grad_spans;
    int dev_id = -1;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_GET_ITEM(entries_tuple.obj, i);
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
        if (!PyLong_Check(s_obj) || PyBool_Check(s_obj)) return false;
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
        if (c_obj) {
            if (!is_plain_frontend_var(c_obj) || has_blocking_torch_wrapper_state(c_obj)) return false;
            ch = GET_RAW_PTR(VarHolder, c_obj);
            Var* cv = ch->var;
            if (!cv || ch->get_requires_grad() || !acl_holder_views_are_physical(ch)
                    || !cv->is_finished() || cv->flag(VarFlags::_kept)
                    || cv->flag(VarFlags::_execution_failed) || cv->is_meta
                    || cv->num != 1 || !cv->is_contiguous() || !cv->mem_ptr
                    || !cv->allocator || cv->allocator->is_cuda()
                    || !acl_check_var_self_writable_fast(cv)) return false;
            if (cv->dtype() == ns_float32) c_is_f64 = false;
            else if (cv->dtype() == ns_float64) c_is_f64 = true;
            else return false;
            c_ptr = cv->mem_ptr;
        }
        auto* ph = GET_RAW_PTR(VarHolder, p_obj);
        auto* mh = GET_RAW_PTR(VarHolder, m_obj);
        auto* vh = GET_RAW_PTR(VarHolder, v_obj);
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* pv = ph->var;
        Var* mv = mh->var;
        Var* vv = vh->var;
        Var* gv = gh->var;
        if (!pv || !mv || !vv || !gv) return false;
        if (!acl_holder_views_are_physical(ph) || !acl_holder_views_are_physical(mh)
                || !acl_holder_views_are_physical(vh))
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
            if (v->is_meta || !v->is_finished() || v->flag(VarFlags::_kept)
                    || v->flag(VarFlags::_execution_failed)
                    || !v->is_contiguous() || v->storage_offset_bytes != 0
                    || (v->placement.explicit_backend
                        && v->placement.device.backend != BackendId::Acl)
                    || !acl_check_var_self_writable_fast(v))
                return false;
            if (v->num == 0) {
                if (!v->allocator) return true;
                if (!v->allocator->is_cuda()) return false;
            }
            if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda())
                return v->num == 0;
            const int d = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
            if (d < 0 || d >= 64) return false;
            if (dev_id < 0) dev_id = d;
            else if (dev_id != d) return false;
            return true;
        };
        if (!check_ready_writable(pv) || !check_ready_writable(mv) || !check_ready_writable(vv))
            return false;
        if (gv->is_meta || !gv->is_finished() || gv->flag(VarFlags::_kept)
                || gv->flag(VarFlags::_execution_failed) || !gv->is_contiguous()
                || gv->storage_offset_bytes != 0
                || (gv->placement.explicit_backend
                    && gv->placement.device.backend != BackendId::Acl))
            return false;
        if (gv->num == 0) {
            if (gv->allocator && !gv->allocator->is_cuda()) return false;
        } else {
            if (!gv->mem_ptr || !gv->allocator || !gv->allocator->is_cuda()) return false;
            const int gd = gv->device_id < 0 ? allocation_device(gv->allocator).index
                                             : gv->device_id;
            if (gd < 0 || gd >= 64) return false;
            if (dev_id < 0) dev_id = gd;
            else if (dev_id != gd) return false;
        }
        if (pv->num > 0) {
            if (!written_ptrs.insert(pv->mem_ptr).second
                    || !written_ptrs.insert(mv->mem_ptr).second
                    || !written_ptrs.insert(vv->mem_ptr).second)
                return false;
            written_vars.push_back(pv);
            written_vars.push_back(mv);
            written_vars.push_back(vv);
        }
        if (c_ptr) {
            if (!counter_ptrs.insert(c_ptr).second) return false;
            written_vars.push_back(ch->var);
        }
        parsed.push_back(Entry{
            ph, mh, vh, pv->mem_ptr, mv->mem_ptr, vv->mem_ptr, gv->mem_ptr,
            pv->num, static_cast<int64_t>(step_val), dtype_id,
            ch, c_ptr, c_is_f64
        });
        if (pv->num > 0) {
            const uintptr_t p_lo = reinterpret_cast<uintptr_t>(pv->mem_ptr);
            const uintptr_t m_lo = reinterpret_cast<uintptr_t>(mv->mem_ptr);
            const uintptr_t v_lo = reinterpret_cast<uintptr_t>(vv->mem_ptr);
            const uintptr_t g_lo = reinterpret_cast<uintptr_t>(gv->mem_ptr);
            const uintptr_t end_add = static_cast<size_t>(pv->size);
            writable_spans.push_back({p_lo, p_lo + end_add});
            writable_spans.push_back({m_lo, m_lo + end_add});
            writable_spans.push_back({v_lo, v_lo + end_add});
            grad_spans.push_back({g_lo, g_lo + end_add});
        }
        if (c_ptr) {
            const uintptr_t c_lo = reinterpret_cast<uintptr_t>(c_ptr);
            const size_t c_bytes = c_is_f64 ? sizeof(double) : sizeof(float);
            writable_spans.push_back({c_lo, c_lo + c_bytes});
        }
    }

    // A physical share ring can contain retained aliases whose storage
    // versions must be invalidated with the optimizer write. Traverse each
    // ring once and include its overlapping peers in the saved-reader walk.
    {
        std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
        const vector<Var*> ring_starts = written_vars;
        for (Var* start : ring_starts) {
            if (!start->share_next) continue;
            for (Var* peer = start->share_next; peer != start; peer = peer->share_next) {
                if (!peer->mem_ptr || peer->allocator != start->allocator
                        || peer->allocation != start->allocation)
                    continue;
                if (!acl_check_var_self_writable_fast(peer)) return false;
                if (std::find(written_vars.begin(), written_vars.end(), peer) == written_vars.end())
                    written_vars.push_back(peer);
                auto version = peer->peek_storage_version();
                if (version) peer_versions.push_back(std::move(version));
            }
        }
    }
    std::sort(writable_spans.begin(), writable_spans.end(),
              [](const ByteSpan& a, const ByteSpan& b) { return a.lo < b.lo; });
    for (size_t i = 1; i < writable_spans.size(); ++i)
        if (writable_spans[i - 1].hi > writable_spans[i].lo) return false;
    for (const auto& g : grad_spans) {
        auto it = std::lower_bound(writable_spans.begin(), writable_spans.end(), g.lo,
            [](const ByteSpan& span, uintptr_t value) { return span.hi <= value; });
        if (it != writable_spans.end() && it->lo < g.hi) return false;
    }
    for (const auto& e : parsed) {
        if (e.numel > 0 && written_ptrs.count(e.g)) return false;
    }
    if (dev_id < 0) {
        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            return false;
        for (const auto& e : parsed) {
            e.ph->record_inplace_write();
            e.mh->record_inplace_write();
            e.vh->record_inplace_write();
            if (e.ch && e.c_ptr) {
                const double next = static_cast<double>(e.step + 1);
                if (e.c_is_f64) *static_cast<double*>(e.c_ptr) = next;
                else *static_cast<float*>(e.c_ptr) = static_cast<float>(next);
                e.ch->record_inplace_write();
            }
        }
        for (const auto& version : peer_versions)
            if (version) version->externally_visible.store(true, std::memory_order_relaxed);
        return true;
    }

    struct Bucket {
        int64_t step;
        int dtype_id;
        vector<void*> p, m, v;
        vector<const void*> g;
        vector<int64_t> numels;
        vector<size_t> entries;
    };
    vector<Bucket> buckets;
    for (size_t ei = 0; ei < parsed.size(); ++ei) {
        const auto& e = parsed[ei];
        if (e.numel <= 0) continue;
        Bucket* target = nullptr;
        for (auto& b : buckets) {
            if (b.step == e.step && b.dtype_id == e.dtype_id) {
                target = &b;
                break;
            }
        }
        if (!target) {
            buckets.push_back(Bucket{e.step, e.dtype_id, {}, {}, {}, {}, {}, {}});
            target = &buckets.back();
        }
        target->p.push_back(e.p);
        target->m.push_back(e.m);
        target->v.push_back(e.v);
        target->g.push_back(e.g);
        target->numels.push_back(e.numel);
        target->entries.push_back(ei);
    }

    {
        ExecutorEntryScope entry_scope;
        int prev_dev = current_device();
        bool switched_dev = (prev_dev != dev_id);
        if (switched_dev) set_current_device(dev_id);
        struct DevRestore {
            int prev; bool sw;
            ~DevRestore() { if (sw) { try { set_current_device(prev); } catch (...) {} } }
        } dev_restore{prev_dev, switched_dev};
        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            return false;
        bool any_mutated = false;
        vector<size_t> mutated_entries;
        auto commit_mutated_metadata = [&]() {
            for (size_t ei : mutated_entries) {
                auto& e = parsed[ei];
                e.ph->record_inplace_write();
                e.mh->record_inplace_write();
                e.vh->record_inplace_write();
                if (e.ch && e.c_ptr) {
                    const double next = static_cast<double>(e.step + 1);
                    if (e.c_is_f64) *static_cast<double*>(e.c_ptr) = next;
                    else *static_cast<float*>(e.c_ptr) = static_cast<float>(next);
                    e.ch->record_inplace_write();
                }
            }
        };
        auto invalidate_peer_versions = [&]() {
            for (const auto& version : peer_versions)
                if (version) version->externally_visible.store(true, std::memory_order_relaxed);
        };
        for (const auto& b : buckets) {
            // CANN aclnnApplyAdamWV2 treats step as 0-based (increments step -> 1 internally).
            if (!acl_fast_fused_adamw(
                    b.p.data(), b.m.data(), b.v.data(), b.g.data(),
                    b.numels.data(), static_cast<int>(b.p.size()),
                    b.dtype_id, static_cast<float>(b.step),
                    lr, beta1, beta2, weight_decay, eps)) {
                if (any_mutated) {
                    commit_mutated_metadata();
                    invalidate_peer_versions();
                    throw std::runtime_error(
                        "acl_fast_fused_adamw failed after mutating earlier parameter buckets");
                }
                return false;
            }
            any_mutated = true;
            mutated_entries.insert(mutated_entries.end(), b.entries.begin(), b.entries.end());
        }
    }
    for (const auto& e : parsed) {
        e.ph->record_inplace_write();
        e.mh->record_inplace_write();
        e.vh->record_inplace_write();
        if (e.ch && e.c_ptr) {
            const double next = static_cast<double>(e.step + 1);
            if (e.c_is_f64) *static_cast<double*>(e.c_ptr) = next;
            else *static_cast<float*>(e.c_ptr) = static_cast<float>(next);
            e.ch->record_inplace_write();
        }
    }
    for (const auto& version : peer_versions)
        if (version) version->externally_visible.store(true, std::memory_order_relaxed);
    return true;
}

PyObject* try_acl_eager_clip_grad_norm_impl(PyObject* grads_obj, double max_norm,
                                            double eps, PyObject* result_type) {
    if (amp_reg || keep_graph || save_mem || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Acl
            || !std::isfinite(max_norm) || !PyList_CheckExact(grads_obj)
            || !PyType_Check(result_type))
        Py_RETURN_NONE;
    const Py_ssize_t n = PyList_GET_SIZE(grads_obj);
    if (n <= 0) Py_RETURN_NONE;

    PyObjHolder grads_tuple(PyList_AsTuple(grads_obj));
    if (!grads_tuple.obj) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }

    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        async_exec_wait();

    vector<Var*> to_sync;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* g_obj = PyTuple_GET_ITEM(grads_tuple.obj, i);
        if (!is_plain_frontend_var(g_obj) || has_blocking_torch_wrapper_state(g_obj))
            Py_RETURN_NONE;
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* gv = gh->var;
        if (!gv) Py_RETURN_NONE;
        if (!gv->is_finished()) to_sync.push_back(gv);
    }
    if (!to_sync.empty())
        runtime_executor().run_sync(std::move(to_sync), /*device_sync=*/false, /*weak_sync=*/false);

    const bool no_grad_mode = runtime_flag_no_grad();
    vector<VarHolder*> holders;
    holders.reserve(static_cast<size_t>(n));
    vector<Var*> written_vars;
    written_vars.reserve(static_cast<size_t>(n));
    vector<void*> mut_ptrs;
    vector<int64_t> numels;
    vector<uint8_t> dtypes;
    mut_ptrs.reserve(static_cast<size_t>(n));
    numels.reserve(static_cast<size_t>(n));
    dtypes.reserve(static_cast<size_t>(n));
    std::unordered_set<const void*> seen_ptrs;
    seen_ptrs.reserve(static_cast<size_t>(n) * 2);

    bool has_f32 = false, has_bf16 = false;
    int dev_id = -1;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* g_obj = PyTuple_GET_ITEM(grads_tuple.obj, i);
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* gv = gh->var;
        if (!gv || gh->view || gh->views) Py_RETURN_NONE;
        if (!no_grad_mode
                && (gh->get_requires_grad()
                    || (!gv->is_stop_grad() && !gv->flag(VarFlags::_requires_grad_disabled))))
            Py_RETURN_NONE;
        if (!gv->is_finished() || gv->flag(VarFlags::_kept)
                || gv->flag(VarFlags::_execution_failed)
                || !gv->is_contiguous() || gv->storage_offset_bytes != 0
                || gv->share_next || gv->capture_owners || !gv->_outputs.empty())
            Py_RETURN_NONE;
        const NanoString dt = gv->dtype();
        uint8_t dt_id = 255;
        if (dt == ns_float32) { dt_id = 0; has_f32 = true; }
        else if (dt == ns_bfloat16) { dt_id = 2; has_bf16 = true; }
        else Py_RETURN_NONE;

        if (gv->num > 0) {
            if (!gv->mem_ptr || !gv->allocator || !gv->allocator->is_cuda()) Py_RETURN_NONE;
            const int d = gv->device_id < 0
                ? allocation_device(gv->allocator).index : gv->device_id;
            if (d < 0 || d >= 64) Py_RETURN_NONE;
            if (dev_id < 0) dev_id = d;
            else if (dev_id != d) Py_RETURN_NONE;
            if (!seen_ptrs.insert(gv->mem_ptr).second) Py_RETURN_NONE;
            written_vars.push_back(gv);
        }
        holders.push_back(gh);
        mut_ptrs.push_back(gv->mem_ptr);
        numels.push_back(gv->num);
        dtypes.push_back(dt_id);
    }

    if (dev_id < 0) Py_RETURN_NONE;
    // out_kind: 0 = float32, 2 = uniform bfloat16.
    const int out_kind = (!has_f32 && has_bf16) ? 2 : 0;

    VarPtr total_norm;
    {
        ExecutorEntryScope entry_scope;
        int prev_dev = current_device();
        bool switched_dev = (prev_dev != dev_id);
        if (switched_dev) set_current_device(dev_id);
        struct DevRestore {
            int prev; bool sw;
            ~DevRestore() { if (sw) { try { set_current_device(prev); } catch (...) {} } }
        } dev_restore{prev_dev, switched_dev};

        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            Py_RETURN_NONE;

        VarPtr vp(NanoVector(), ns_float32);
        vp->set_flag(VarFlags::_is_scalar, 1);
        Device dev{BackendId::Acl, dev_id};
        Allocator* alloc = get_allocator(dev, false);
        Allocation buf(alloc, vp->size);
        adopt_var_allocation(vp.ptr, buf);
        vp->placement = TensorPlacement(dev);
        vp->device_id = dev_id;
        vp->set_flag(VarFlags::_stop_fuse, 1);
        vp->set_stop_grad();
        vp->finish_pending_liveness();
        total_norm = std::move(vp);

        int rc = acl_fast_clip_grad_norm(
            mut_ptrs.data(), numels.data(), dtypes.data(),
            static_cast<int>(mut_ptrs.size()),
            total_norm->mem_ptr, max_norm, eps);
        if (rc < 0) {
            throw std::runtime_error(
                "acl_fast_clip_grad_norm failed after mutating earlier gradient chunks");
        }
        if (rc == 0) {
            Py_RETURN_NONE;
        }
    }
    for (VarHolder* gh : holders) {
        gh->record_inplace_write();
    }
    PyObjHolder norm_py(make_py_var_typed(
        reinterpret_cast<PyTypeObject*>(result_type), move(total_norm), false));
    if (!norm_py.obj) return nullptr;
    PyObjHolder kind_py(PyLong_FromLong(out_kind));
    if (!kind_py.obj) return nullptr;
    return PyTuple_Pack(2, norm_py.obj, kind_py.obj);
}

bool acl_is_pure_forward_op_impl(const char* name) {
    if (!name) return false;
    static constexpr const char* kAclPureNames[] = {
        "embedding", "linear", "softmax", "layer_norm", "rms_norm",
        "mapped_relu", "mapped_relu_bwd", "mapped_softmax",
        "mapped_softmax_bwd", "mapped_layer_norm", "mapped_layer_norm_bwd",
        "mapped_rms_norm", "mapped_matmul", "mapped_packed_matmul",
        "mapped_gelu", "mapped_gelu_bwd", "mapped_concat", "mapped_conv2d",
        "mapped_conv2d_bwd", "mapped_max_pool2d", "mapped_max_pool2d_bwd",
        "acl_embedding", "acl_linear", "acl_softmax",
        "acl_layer_norm", "acl_rms_norm", "acl_matmul", "acl_bmm",
        "acl_convolution", "acl_conv2d", "acl_gather", "acl_reduce",
    };
    for (const char* allowed : kAclPureNames) {
        if (std::strcmp(name, allowed) == 0) return true;
    }
    return false;
}

static const AclEagerOptimHooks kAclEagerOptimHooks = {
    try_acl_eager_fused_adamw_impl,
    try_acl_eager_clip_grad_norm_impl,
    acl_is_pure_forward_op_impl,
};

struct AclEagerOptimHooksRegistrar {
    AclEagerOptimHooksRegistrar() {
        register_acl_eager_optim_hooks(&kAclEagerOptimHooks);
    }
} g_acl_eager_optim_hooks_registrar;

#endif  // IS_ACL

} // namespace
} // namespace jittor
