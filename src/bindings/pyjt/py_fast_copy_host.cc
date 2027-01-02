// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "runtime/backend.h"
#include "runtime/cuda_streams.h"
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
#include "bindings/pyjt/fast/py_cuda_decode_decl.h"
#endif
#include <cstring>
#include <list>
#include <mutex>

namespace jittor {
EXTERN_LIB void register_cleanup_callback(void (*cb)());
using namespace compat_fast_detail;

namespace compat_fast_detail {

#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
struct ReadyHostSrc {
    const void* ptr = nullptr;
    Var* owner_var = nullptr;
    NanoString dtype;
};

struct InflightH2DEntry {
    VarStoragePtr host_storage;
    BackendEvent done{};
    int dev_id = 0;
};

// Process-lifetime heap singleton (intentionally never destroyed during
// static teardown) so unconfirmed DMA source storages remain pinned even if
// shutdown stream synchronization fails or static teardown runs in arbitrary order.
struct H2DInflightState {
    std::mutex mutex;
    std::list<InflightH2DEntry> inflight;
    vector<vector<BackendEvent>> event_pool;
    vector<VarStoragePtr> retained_uncertain_storages;
};

static H2DInflightState& h2d_inflight_state() {
    static auto* st = new H2DInflightState();
    return *st;
}

static std::once_flag h2d_hooks_once;

static void retain_uncertain_h2d_storage(VarStoragePtr&& storage) noexcept {
    if (!storage) return;
    try {
        auto& st = h2d_inflight_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        st.retained_uncertain_storages.push_back(std::move(storage));
    } catch (...) {
        // Keep the host storage unrecycled if retention storage cannot grow
        // while an asynchronous transfer's completion state is uncertain.
        (void)storage.release_raw();
    }
}

void drain_h2d_inflight(bool wait_all, bool ignore_errors) {
    const BackendId accel_backend = accelerator_backend_id();
    if (accel_backend != BackendId::Cuda && accel_backend != BackendId::Acl) return;
    const auto& ops = backend_ops(accel_backend);
    auto& st = h2d_inflight_state();
    std::list<InflightH2DEntry> finished;
    vector<BackendEvent> to_destroy;
    if (wait_all) {
        std::list<InflightH2DEntry> all_entries;
        vector<vector<BackendEvent>> pooled_events;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            // Both splice and vector::swap are noexcept and perform zero heap
            // allocation, so no OOM unwind can drop unsynchronized entries.
            all_entries.splice(all_entries.end(), st.inflight);
            pooled_events.swap(st.event_pool);
        }
        auto destroy_event_quiet = [&](BackendEvent& evt) noexcept {
            if (!ops.event_destroy) return;
            try {
                ops.event_destroy(evt);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "Async H2D shutdown event destroy failed: %s\n", error.what());
            } catch (...) {}
        };
        for (auto it = all_entries.begin(); it != all_entries.end(); ++it) {
            if (ops.event_synchronize) {
                if (ignore_errors) {
                    bool sync_ok = false;
                    try {
                        ops.event_synchronize(it->done);
                        sync_ok = true;
                    } catch (const std::exception& error) {
                        // Retain host storage FIRST (noexcept, zero throw) before
                        // non-throwing stderr diagnostic so OOM can never unwind
                        // `all_entries` and free unsynchronized DMA sources.
                        retain_uncertain_h2d_storage(std::move(it->host_storage));
                        std::fprintf(stderr, "Async H2D shutdown synchronize failed: %s\n", error.what());
                    } catch (...) {
                        retain_uncertain_h2d_storage(std::move(it->host_storage));
                        std::fprintf(stderr, "Async H2D shutdown synchronize failed: unknown error\n");
                    }
                    if (sync_ok) {
                        it->host_storage.reset();
                        destroy_event_quiet(it->done);
                    }
                } else {
                    try {
                        ops.event_synchronize(it->done);
                    } catch (...) {
                        // Retain all remaining unsynchronized buffers so host memory
                        // is not recycled while DMA completion is uncertain.
                        for (auto rem = it; rem != all_entries.end(); ++rem) {
                            retain_uncertain_h2d_storage(std::move(rem->host_storage));
                            destroy_event_quiet(rem->done);
                        }
                        for (auto& pool : pooled_events) {
                            for (auto& evt : pool) destroy_event_quiet(evt);
                        }
                        throw;
                    }
                    it->host_storage.reset();
                    if (ops.event_destroy) {
                        try {
                            ops.event_destroy(it->done);
                        } catch (...) {
                            for (auto rem = std::next(it); rem != all_entries.end(); ++rem) {
                                retain_uncertain_h2d_storage(std::move(rem->host_storage));
                                destroy_event_quiet(rem->done);
                            }
                            for (auto& pool : pooled_events) {
                                for (auto& evt : pool) destroy_event_quiet(evt);
                            }
                            throw;
                        }
                    }
                }
            } else {
                retain_uncertain_h2d_storage(std::move(it->host_storage));
            }
        }
        all_entries.clear();
        if (ops.event_destroy) {
            for (auto& pool : pooled_events) {
                for (auto& evt : pool) {
                    if (ignore_errors) {
                        destroy_event_quiet(evt);
                    } else {
                        ops.event_destroy(evt);
                    }
                }
            }
        }
        return;
    } else {
        std::lock_guard<std::mutex> lock(st.mutex);
        while (!st.inflight.empty()) {
            auto& front = st.inflight.front();
            if (!ops.event_query || !ops.event_query(front.done)) break;
            if (front.dev_id >= 0) {
                if ((int)st.event_pool.size() <= front.dev_id)
                    st.event_pool.resize(front.dev_id + 1);
                st.event_pool[front.dev_id].push_back(front.done);
            } else {
                to_destroy.push_back(front.done);
            }
            finished.splice(finished.end(), st.inflight, st.inflight.begin());
        }
    }
    // Release VarStorages and destroy events OUTSIDE h2d_inflight_mutex to avoid
    // any lock-order inversion with SFRLAllocator::mutex -> gc_all().
    finished.clear();
    if (ops.event_destroy) {
        for (auto& evt : to_destroy) {
            if (ignore_errors) {
                try {
                    ops.event_destroy(evt);
                } catch (const std::exception& error) {
                    LOGe << "Async H2D shutdown event destroy failed:" << error.what();
                } catch (...) {}
            } else {
                ops.event_destroy(evt);
            }
        }
    }
}

static void gc_drain_h2d_inflight() {
    drain_h2d_inflight(false, false);
}

static void cleanup_h2d_inflight() {
    drain_h2d_inflight(true, true);
}

struct PreparedH2DHold {
    std::list<InflightH2DEntry> node;
    BackendEvent evt{};
    int dev_id = -1;
    bool ready = false;

    ~PreparedH2DHold() {
        if (ready && !node.empty()) {
            const auto& ops = backend_ops(evt.device.backend);
            if (ops.event_destroy) {
                try {
                    ops.event_destroy(evt);
                } catch (const std::exception& error) {
                    std::fprintf(stderr, "Async H2D rollback event destroy failed: %s\n", error.what());
                } catch (...) {}
            }
            node.clear();
        }
    }
};

static bool prepare_h2d_inflight(Device dev, const ReadyHostSrc& hsrc, PreparedH2DHold& out) {
    if (!hsrc.owner_var || !hsrc.ptr)
        return false;
    const auto& ops = backend_ops(dev.backend);
    if (!ops.event_create || !ops.event_record || !ops.event_query
            || !ops.event_synchronize || !ops.event_destroy)
        return false;

    std::call_once(h2d_hooks_once, []() {
        register_pinned_gc_hook(&gc_drain_h2d_inflight);
        register_cleanup_callback(&cleanup_h2d_inflight);
    });

    drain_h2d_inflight(false, false);

    // Backpressure if a burst of non-blocking transfers outpaces GPU completion.
    {
        auto& st = h2d_inflight_state();
        std::list<InflightH2DEntry> oldest;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            if (st.inflight.size() >= 256) {
                oldest.splice(oldest.end(), st.inflight, st.inflight.begin());
            }
        }
        if (!oldest.empty()) {
            try {
                ops.event_synchronize(oldest.front().done);
            } catch (...) {
                // Retain the host storage when wait status is uncertain.
                retain_uncertain_h2d_storage(std::move(oldest.front().host_storage));
                if (ops.event_destroy) {
                    try {
                        ops.event_destroy(oldest.front().done);
                    } catch (...) {}
                }
                throw;
            }
            int old_dev = oldest.front().dev_id;
            if (old_dev >= 0) {
                std::lock_guard<std::mutex> lock(st.mutex);
                if ((int)st.event_pool.size() <= old_dev)
                    st.event_pool.resize(old_dev + 1);
                st.event_pool[old_dev].push_back(oldest.front().done);
            } else if (ops.event_destroy) {
                ops.event_destroy(oldest.front().done);
            }
            // oldest.front().host_storage frees here outside mutex.
        }
    }

    VarStoragePtr held = pin_var_storage(hsrc.owner_var);
    if (!held)
        return false;

    BackendEvent evt{};
    bool got_pooled = false;
    {
        auto& st = h2d_inflight_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        if (dev.index >= 0 && dev.index < (int)st.event_pool.size()
                && !st.event_pool[dev.index].empty()) {
            evt = st.event_pool[dev.index].back();
            st.event_pool[dev.index].pop_back();
            got_pooled = true;
        }
    }
    if (!got_pooled) {
        evt = BackendEvent{dev, ops.event_create(dev.index, false)};
    }
    try {
        // Pre-allocate the list node BEFORE backend_copy_async so post-copy commit
        // is a noexcept splice with zero dynamic allocation.
        out.node.emplace_back(InflightH2DEntry{std::move(held), evt, dev.index});
    } catch (...) {
        ops.event_destroy(evt);
        throw;
    }
    out.evt = evt;
    out.dev_id = dev.index;
    out.ready = true;
    return true;
}

static void commit_h2d_inflight(PreparedH2DHold& hold) noexcept {
    auto& st = h2d_inflight_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.inflight.splice(st.inflight.end(), hold.node);
    hold.ready = false;
}

static bool resolve_host_readable_src(
    Var* src, const NanoVector& expected_shape, ReadyHostSrc& out, Var** pending_root_out = nullptr
) {
    if (!src || src->shape != expected_shape || src->flag(VarFlags::_execution_failed)) return false;
    if (src->placement.explicit_backend && src->placement.device.backend != BackendId::Cpu)
        return false;
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    Var* sv = src;
    int hops = 0;
    while (sv && !sv->is_finished()) {
        if (++hops > 16) return false;
        Op* op = sv->input();
        if (!op || op_has_control_deps(op) || op->_inputs.empty()) break;
        if ((has_op("clone") && op->is_op(clone_id))
                || (has_op("reshape") && op->is_op(reshape_id))) {
            Var* prev = op->inputs().front();
            if (!prev || prev->num != sv->num || prev->dtype() != sv->dtype()
                    || !prev->is_contiguous())
                return false;
            sv = prev;
            continue;
        }
        break;
    }
    if (!sv || sv->flag(VarFlags::_execution_failed)) return false;
    if (sv->mem_ptr && sv->is_finished()) {
        if (!sv->allocator || sv->allocator->is_cuda() || !sv->is_contiguous())
            return false;
        out.ptr = sv->mem_ptr;
        out.owner_var = sv;
        out.dtype = sv->dtype();
        return true;
    }
    if (!sv->is_finished() && sv->is_contiguous() && sv->share_src) {
        Op* sop = sv->input();
        if (!sop || op_has_control_deps(sop)
                || (!sop->is_op(op_ids::getitem())
                    && !(has_op("reshape") && sop->is_op(reshape_id))
                    && !(has_op("clone") && sop->is_op(clone_id))))
            return false;
        Var* base = sv->share_src;
        if (base->mem_ptr && base->is_finished() && base->allocator
                && !base->allocator->is_cuda() && base->is_contiguous()
                && !base->flag(VarFlags::_execution_failed)) {
            Var* cur = sv;
            int vhops = 0;
            while (cur && cur != base && !cur->is_finished()) {
                if (++vhops > 16) return false;
                Op* cur_op = cur->input();
                if (!cur_op || op_has_control_deps(cur_op) || cur_op->_inputs.empty())
                    return false;
                cur = cur_op->inputs().front();
            }
            if (cur == base
                    && sv->share_offset >= 0
                    && static_cast<size_t>(sv->share_offset) + static_cast<size_t>(sv->size)
                        <= static_cast<size_t>(base->size)) {
                out.ptr = static_cast<const char*>(base->mem_ptr) + sv->share_offset;
                out.owner_var = base;
                out.dtype = sv->dtype();
                return true;
            }
        }
    }
    if (pending_root_out && !sv->is_finished() && sv->is_contiguous()
            && sv->placement.explicit_backend && sv->placement.device.backend == BackendId::Cpu) {
        *pending_root_out = sv;
    }
    return false;
}

static bool resolve_cpu_mutable_dst(PyObject* dst_obj, MutableCudaDst& out) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || !is_plain_frontend_var(dst_obj) || has_blocking_torch_wrapper_state(dst_obj))
        return false;
    auto* dst_holder = GET_RAW_PTR(VarHolder, dst_obj);
    if (!var_holder_is_detached_or_no_grad(dst_holder)) return false;
    Var* dst = dst_holder->var;
    if (!dst || dst->num <= 0 || !dst->is_contiguous()
            || dst->flag(VarFlags::_kept) || dst->flag(VarFlags::_execution_failed)
            || PREDICT_BRANCH_NOT_TAKEN(
                dst->flag(VarFlags::_inference_tensor) && !is_inference_mode_enabled()))
        return false;
    if (dst->placement.explicit_backend && dst->placement.device.backend != BackendId::Cpu)
        return false;
    if (dst_holder->view && !dst_holder->storage_view_is_physical()) return false;
    VarHolder* view_base = (dst_holder->view && dst_holder->view->base) ? dst_holder->view->base : dst_holder;
    for (auto* record = view_base->views; record; record = record->next) {
        if (!record->owner->storage_view_is_physical()) return false;
    }
    Var* dst_root = nullptr;
    void* dst_ptr = nullptr;
    Allocator* dst_alloc = nullptr;
    size_t dst_allocation = 0;
    Op* allowed_base_out_op = nullptr;
    if (dst->mem_ptr && dst->is_finished()) {
        if (!dst->allocator || dst->allocator->is_cuda()) return false;
        dst_root = dst;
        dst_ptr = dst->mem_ptr;
        dst_alloc = dst->allocator;
        dst_allocation = dst->allocation;
    } else if (!dst->is_finished() && dst->share_src) {
        if (!dst->_outputs.empty() || dst->capture_owners) return false;
        static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
        static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
        Var* base = dst->share_src;
        if (!base->mem_ptr || !base->is_finished() || !base->allocator
                || base->allocator->is_cuda() || !base->is_contiguous()
                || base->flag(VarFlags::_kept) || base->flag(VarFlags::_execution_failed))
            return false;
        Var* cur = dst;
        Op* last_op = nullptr;
        int hops = 0;
        while (cur && cur != base && !cur->is_finished()) {
            if (++hops > 16) return false;
            Op* op = cur->input();
            if (!op || op_has_control_deps(op) || op->_inputs.empty()
                    || !op->saved_storage_versions.empty())
                return false;
            if (!op->is_op(op_ids::getitem())
                    && !(has_op("reshape") && op->is_op(reshape_id))
                    && !(has_op("clone") && op->is_op(clone_id)))
                return false;
            if (cur != dst && !cur->_outputs.empty()) {
                for (Op* o : cur->_outputs)
                    if (o != last_op) return false;
            }
            last_op = op;
            cur = op->inputs().front();
        }
        if (cur != base || dst->share_offset < 0
                || static_cast<size_t>(dst->share_offset) + static_cast<size_t>(dst->size)
                    > static_cast<size_t>(base->size))
            return false;
        dst_root = base;
        dst_ptr = static_cast<char*>(base->mem_ptr) + dst->share_offset;
        dst_alloc = base->allocator;
        dst_allocation = base->allocation;
        allowed_base_out_op = last_op;
    } else {
        return false;
    }
    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(dst_ptr);
    const uintptr_t dst_hi = dst_lo + static_cast<size_t>(dst->size);
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        auto check_member = [&](Var* m) -> bool {
            if (!m) return true;
            bool overlaps = (m == dst || m == dst_root);
            if (!overlaps && m->mem_ptr && m->allocator == dst_alloc && m->allocation == dst_allocation) {
                uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                uintptr_t m_hi = m_lo + m_span;
                overlaps = (m_span == 0) || !(m_hi <= dst_lo || dst_hi <= m_lo);
            }
            if (!overlaps) return true;
            if (m->capture_owners) return false;
            if (m->input() && !m->input()->saved_storage_versions.empty()) return false;
            for (Op* out_op : m->_outputs) {
                if (m == dst_root && allowed_base_out_op && out_op == allowed_base_out_op)
                    continue;
                return false;
            }
            return true;
        };
        if (!check_member(dst_root)) return false;
        if (dst_root->share_next) {
            for (Var* m = dst_root->share_next; m != dst_root; m = m->share_next) {
                if (!check_member(m)) return false;
            }
        }
    }
    out.holder = dst_holder;
    out.var = dst;
    out.root = dst_root;
    out.ptr = dst_ptr;
    out.alloc = dst_alloc;
    out.allocation = dst_allocation;
    out.dev_id = -1;
    return true;
}

static bool try_cpu_fast_copy_impl(PyObject* dst_obj, PyObject* src_obj) {
    MutableCudaDst md;
    if (!resolve_cpu_mutable_dst(dst_obj, md)) return false;
    auto* src_holder = GET_RAW_PTR(VarHolder, src_obj);
    Var* src = src_holder->var;
    if (!src || md.var->shape != src->shape || md.var->dtype() != src->dtype())
        return false;
    ReadyHostSrc hsrc;
    Var* pending_host = nullptr;
    if (!resolve_host_readable_src(src, md.var->shape, hsrc, &pending_host)) {
        if (!pending_host) return false;
        VarHolder root_holder(pending_host);
        root_holder.sync(false, false);
        if (!resolve_cpu_mutable_dst(dst_obj, md)) return false;
        src = src_holder->var;
        if (!src || md.var->shape != src->shape || md.var->dtype() != src->dtype())
            return false;
        if (!resolve_host_readable_src(src, md.var->shape, hsrc, nullptr)) return false;
    }
    if (hsrc.dtype != md.var->dtype()) return false;
    const size_t copy_bytes = static_cast<size_t>(md.var->size);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(md.ptr);
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(hsrc.ptr);
    if (dst_addr != src_addr
            && !(dst_addr + copy_bytes <= src_addr || src_addr + copy_bytes <= dst_addr)) {
        return false;
    }
    note_cuda_mutable_dst_written(md);
    if (dst_addr != src_addr) {
        std::memcpy(md.ptr, hsrc.ptr, copy_bytes);
    }
    return true;
}
#endif


bool cuda_fast_copy_impl(PyObject* dst_obj, PyObject* src_obj, bool non_blocking) {
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    const BackendId accel_backend = accelerator_backend_id();
    if (!is_plain_frontend_var(src_obj)
            || has_blocking_torch_wrapper_state(src_obj, accel_backend == BackendId::Cuda))
        return false;
    auto* src_holder = GET_RAW_PTR(VarHolder, src_obj);
    if (src_holder->var->is_meta
            || (is_var(dst_obj) && GET_RAW_PTR(VarHolder, dst_obj)->var->is_meta))
        return false;
    if (!var_holder_is_detached_or_no_grad(src_holder)) return false;
    if (!keep_graph && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) != 0) {
        async_exec_wait();
    }
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (cuda_decode_ops::try_cuda_fast_copy_cat_slice_elide(dst_obj, src_obj)) return true;
#endif
    MutableCudaDst dst;
    if (!resolve_cuda_mutable_dst(dst_obj, dst)) {
        return try_cpu_fast_copy_impl(dst_obj, src_obj);
    }
    Var* src = src_holder->var;
    if (!src || src->shape != dst.var->shape) return false;
    const bool same_dtype = (dst.var->dtype() == src->dtype());
    const int dst_dt_id = float_dtype_id(dst.var->dtype());
    if (!same_dtype && (accel_backend != BackendId::Cuda || dst_dt_id < 0 || float_dtype_id(src->dtype()) < 0))
        return false;

    // Fast direct CPU->GPU H2D copy honoring the thread-local user CUDA stream
    // and non_blocking=True (critical for layerwise offload prefetch overlap).
    if (same_dtype) {
        ReadyHostSrc hsrc;
        Var* pending_host = nullptr;
        bool host_ok = resolve_host_readable_src(src, dst.var->shape, hsrc, &pending_host);
        if (!host_ok && pending_host) {
            VarHolder root_holder(pending_host);
            root_holder.sync(false, false);
            if (!resolve_cuda_mutable_dst(dst_obj, dst)) return false;
            src = src_holder->var;
            if (!src || src->shape != dst.var->shape) return false;
            host_ok = resolve_host_readable_src(src, dst.var->shape, hsrc, nullptr);
        }
        if (host_ok && hsrc.dtype == dst.var->dtype()) {
            Device dev{accel_backend, dst.dev_id};
#if defined(IS_CUDA) && !defined(IS_COREX)
            uint64 user_stream = (accel_backend == BackendId::Cuda)
                ? cuda_user_stream_get_current(dst.dev_id) : 0;
#else
            uint64 user_stream = 0;
#endif
            FastEagerCudaScope scope(dst.dev_id, user_stream == 0);
            BackendStream target_stream = user_stream
                ? BackendStream{dev, reinterpret_cast<void*>(user_stream)}
                : backend_stream(dev, BackendStreamKind::Compute);
            PreparedH2DHold hold;
            if (non_blocking && (accel_backend == BackendId::Cuda || accel_backend == BackendId::Acl)) {
                prepare_h2d_inflight(dev, hsrc, hold);
            }
            StepTraceDirectOpScope trace("cuda_fast_h2d_copy", dst.dev_id, dst.var->size);
            backend_copy_async(dst.ptr, dev, hsrc.ptr, Device{}, dst.var->size, target_stream);
            if (hold.ready) {
                try {
                    backend_ops(accel_backend).event_record(hold.evt, target_stream);
                } catch (...) {
                    try {
                        backend_ops(accel_backend).stream_synchronize(target_stream);
                    } catch (...) {
                        if (!hold.node.empty()) {
                            retain_uncertain_h2d_storage(std::move(hold.node.front().host_storage));
                        }
                    }
                    throw;
                }
                commit_h2d_inflight(hold);
            } else {
                backend_ops(accel_backend).stream_synchronize(target_stream);
            }
            note_cuda_mutable_dst_written(dst);
            return true;
        }
    }

    ReadyCudaSrc rsrc;
    Var* pending_root = nullptr;
    if (!resolve_cuda_readable_src(
            src, dst.var->shape, dst.dev_id, dst_dt_id >= 0, rsrc, &pending_root)) {
        if (!pending_root) return false;
        VarHolder root_holder(pending_root);
        root_holder.sync(false, false);
        if (!resolve_cuda_mutable_dst(dst_obj, dst)) return false;
        src = src_holder->var;
        if (!src || src->shape != dst.var->shape) return false;
        if (!resolve_cuda_readable_src(
                src, dst.var->shape, dst.dev_id, dst_dt_id >= 0, rsrc, nullptr))
            return false;
    }
    const bool need_cast = (rsrc.dtype != dst.var->dtype());
    const int src_dt_id = need_cast ? float_dtype_id(rsrc.dtype) : dst_dt_id;
    if (need_cast && (dst_dt_id < 0 || src_dt_id < 0)) return false;

    const size_t src_bytes = static_cast<size_t>(dst.var->num) * rsrc.dtype.dsize();
    if (dst.ptr != rsrc.ptr) {
        auto dst_addr = reinterpret_cast<uintptr_t>(dst.ptr);
        auto src_addr = reinterpret_cast<uintptr_t>(rsrc.ptr);
        if (!(dst_addr + static_cast<size_t>(dst.var->size) <= src_addr
                || src_addr + src_bytes <= dst_addr))
            return false;
    }
    if (need_cast && dst.ptr == rsrc.ptr) return false;

    if (!need_cast && dst.ptr == rsrc.ptr) {
        note_cuda_mutable_dst_written(dst);
        return true;
    }

    Device dev{accel_backend, dst.dev_id};
    if (!need_cast) {
        EagerCudaStreamScope stream_scope(dst.dev_id);
        note_cuda_mutable_dst_written(dst);
        StepTraceDirectOpScope trace("cuda_fast_copy", dst.dev_id, dst.var->size);
        backend_copy_async(dst.ptr, dev, rsrc.ptr, dev, dst.var->size,
                           backend_stream(dev, BackendStreamKind::Compute));
    } else {
#if defined(IS_CUDA) && !defined(IS_COREX)
        cuda_decode_ops::cuda_fast_cast_copy_launch(dst, dst_dt_id, rsrc.ptr, src_dt_id);
#else
        return false;
#endif
    }
    return true;
#else
    (void)dst_obj; (void)src_obj; (void)non_blocking;
    return false;
#endif
}
bool cuda_fast_setitem_basic_impl(PyObject* self_obj, PyObject* slices_obj, PyObject* value_obj) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_fast_setitem_basic(self_obj, slices_obj, value_obj);
#else
    (void)self_obj; (void)slices_obj; (void)value_obj;
    return false;
#endif
}

bool cuda_fast_inplace_arith_impl(
    PyObject* dst_obj, PyObject* other_obj,
    double alpha, bool alpha_is_int, int64_t alpha_i64, int op_code
) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_decode_ops::cuda_fast_inplace_arith(
        dst_obj, other_obj, alpha, alpha_is_int, alpha_i64, op_code);
#else
    (void)dst_obj; (void)other_obj; (void)alpha; (void)alpha_is_int; (void)alpha_i64; (void)op_code;
    return false;
#endif
}
} // namespace compat_fast_detail

bool cuda_fast_copy(PyObject* dst_obj, PyObject* src_obj, bool non_blocking) {
    return cuda_fast_copy_impl(dst_obj, src_obj, non_blocking);
}

int64 total_node_id() {
    return total_node.load(std::memory_order_relaxed);
}


} // namespace jittor
