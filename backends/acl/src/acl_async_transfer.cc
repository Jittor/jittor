// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "acl_async_transfer.h"
#include "acl_runtime.h"
#include "core/op.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/graph_capture.h"
#include "bindings/pyjt/py_converter.h"

#include <acl/acl.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace jittor {

DECLARE_FLAG(int, keep_graph);

namespace {

constexpr int kH2DEpochs = 4;
constexpr size_t kH2DEpochBytes = 2u * 1024u * 1024u;  // 4 x 2 MiB = 8 MiB pinned ring
constexpr int kD2HSlots = 16;
constexpr size_t kD2HSlotBytes = 4096u;

std::atomic<bool> g_transfer_shutdown{false};

// Use ACL_EVENT_SYNC via aclrtCreateEventExWithFlag so events can be recorded
// repeatedly across ring wraparounds without hitting ACL error 207000.
inline aclError create_reusable_event(aclrtEvent* ev) noexcept {
    return aclrtCreateEventExWithFlag(ev, ACL_EVENT_SYNC);
}

struct ScopedAclDevice {
    int prev = -1;
    bool switched = false;
    bool ok = true;

    explicit ScopedAclDevice(int target) {
        if (aclrtGetDevice(&prev) != ACL_SUCCESS) {
            prev = -1;
        }
        if (prev != target) {
            if (aclrtSetDevice(target) == ACL_SUCCESS) {
                switched = true;
            } else {
                ok = false;
            }
        }
    }
    ~ScopedAclDevice() {
        if (switched && prev >= 0) {
            (void)aclrtSetDevice(prev);
        }
    }
};

struct AclPinnedH2DRing {
    int dev_id = 0;
    std::mutex mu;
    bool poisoned = false;
    bool has_uncertain_dma = false;
    void* epochs[kH2DEpochs] = {nullptr, nullptr, nullptr, nullptr};
    aclrtEvent epoch_evs[kH2DEpochs] = {nullptr, nullptr, nullptr, nullptr};
    bool epoch_used[kH2DEpochs] = {false, false, false, false};
    aclrtEvent bridge_ev = nullptr;
    aclrtStream last_stream = nullptr;
    int cur_ep = 0;
    size_t cur_off = 0;

    explicit AclPinnedH2DRing(int dev) : dev_id(dev) {
        ScopedAclDevice guard(dev_id);
        if (!guard.ok) {
            poisoned = true;
            return;
        }
        for (int i = 0; i < kH2DEpochs; ++i) {
            if (aclrtMallocHost(&epochs[i], kH2DEpochBytes) != ACL_SUCCESS
                    || create_reusable_event(&epoch_evs[i]) != ACL_SUCCESS) {
                poisoned = true;
                cleanup_locked();
                return;
            }
        }
        if (create_reusable_event(&bridge_ev) != ACL_SUCCESS) {
            poisoned = true;
            cleanup_locked();
            return;
        }
    }

    bool cleanup_locked() noexcept {
        ScopedAclDevice guard(dev_id);
        bool drained = guard.ok && !has_uncertain_dma;
        if (drained) {
            if (last_stream && aclrtSynchronizeStream(last_stream) != ACL_SUCCESS) {
                drained = false;
            }
            for (int i = 0; i < kH2DEpochs; ++i) {
                if (epoch_evs[i] && epoch_used[i]
                        && aclrtSynchronizeEvent(epoch_evs[i]) != ACL_SUCCESS) {
                    drained = false;
                }
            }
            if (drained) {
                for (int i = 0; i < kH2DEpochs; ++i) {
                    if (epoch_evs[i]) {
                        (void)aclrtDestroyEvent(epoch_evs[i]);
                        epoch_evs[i] = nullptr;
                    }
                    if (epochs[i]) {
                        (void)aclrtFreeHost(epochs[i]);
                        epochs[i] = nullptr;
                    }
                    epoch_used[i] = false;
                }
                if (bridge_ev) {
                    (void)aclrtDestroyEvent(bridge_ev);
                    bridge_ev = nullptr;
                }
            }
        }
        last_stream = nullptr;
        poisoned = true;
        return drained;
    }

    bool copy_bytes(void* dst_ptr, size_t dst_cap, const void* src_ptr, size_t nbytes,
                    aclrtStream stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (poisoned || g_transfer_shutdown.load(std::memory_order_acquire)) {
            return false;
        }
        if (nbytes == 0) return true;
        if (nbytes > kH2DEpochBytes || nbytes > dst_cap) return false;

        ScopedAclDevice guard(dev_id);
        if (!guard.ok) {
            poisoned = true;
            return false;
        }

        const size_t aligned = (nbytes + 63u) & ~size_t(63u);
        int target_ep = cur_ep;
        size_t target_off = cur_off;
        int prev_ep_to_record = -1;
        int cleared_next_ep = -1;

        if (target_off + aligned > kH2DEpochBytes) {
            int prev_ep = cur_ep;
            int next_ep = (prev_ep + 1) % kH2DEpochs;
            if (epoch_used[next_ep]) {
                if (aclrtSynchronizeEvent(epoch_evs[next_ep]) != ACL_SUCCESS) {
                    poisoned = true;
                    has_uncertain_dma = true;
                    return false;
                }
                cleared_next_ep = next_ep;
            }
            prev_ep_to_record = prev_ep;
            target_ep = next_ep;
            target_off = 0;
        }

        if (last_stream != nullptr && last_stream != stream) {
            if (aclrtRecordEvent(bridge_ev, last_stream) != ACL_SUCCESS
                    || aclrtStreamWaitEvent(stream, bridge_ev) != ACL_SUCCESS) {
                poisoned = true;
                has_uncertain_dma = true;
                return false;
            }
        }
        last_stream = stream;

        if (prev_ep_to_record >= 0) {
            if (aclrtRecordEvent(epoch_evs[prev_ep_to_record], stream) != ACL_SUCCESS) {
                poisoned = true;
                has_uncertain_dma = true;
                return false;
            }
            epoch_used[prev_ep_to_record] = true;
        }
        if (cleared_next_ep >= 0) {
            epoch_used[cleared_next_ep] = false;
        }

        uint8_t* host_dst = static_cast<uint8_t*>(epochs[target_ep]) + target_off;
        std::memcpy(host_dst, src_ptr, nbytes);
        if (aclrtMemcpyAsync(dst_ptr, dst_cap, host_dst, nbytes,
                             ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_SUCCESS) {
            poisoned = true;
            has_uncertain_dma = true;
            return false;
        }

        cur_ep = target_ep;
        cur_off = target_off + aligned;
        return true;
    }
};

struct AclAsyncD2HRing {
    int dev_id = 0;
    std::mutex mu;
    std::condition_variable cv;
    bool closing = false;
    int inflight_ops = 0;
    bool poisoned = false;
    bool has_uncertain_dma = false;
    aclrtStream copy_stream = nullptr;
    aclrtEvent ready_evs[kD2HSlots] = {};
    aclrtEvent done_evs[kD2HSlots] = {};
    void* host_bufs[kD2HSlots] = {};
    VarStoragePtr slot_storages[kD2HSlots];
    // Fixed-capacity inline queues/retire buffers: zero dynamic allocation in
    // wait_and_read, release_unused (noexcept), reclaim_deferred, or shutdown.
    int free_slots[kD2HSlots] = {};
    int free_head = 0;
    int free_count = 0;
    int deferred_slots[kD2HSlots] = {};
    int deferred_head = 0;
    int deferred_count = 0;
    VarStoragePtr retired_storages[kD2HSlots * 2];
    int retired_count = 0;

    void push_free_locked(int slot) noexcept {
        if (free_count < kD2HSlots) {
            free_slots[(free_head + free_count) % kD2HSlots] = slot;
            ++free_count;
        }
    }

    int pop_free_locked() noexcept {
        int slot = free_slots[free_head];
        free_head = (free_head + 1) % kD2HSlots;
        --free_count;
        return slot;
    }

    void push_deferred_locked(int slot) noexcept {
        if (deferred_count < kD2HSlots) {
            deferred_slots[(deferred_head + deferred_count) % kD2HSlots] = slot;
            ++deferred_count;
        }
    }

    int peek_deferred_locked() const noexcept {
        return deferred_slots[deferred_head];
    }

    void pop_deferred_locked() noexcept {
        deferred_head = (deferred_head + 1) % kD2HSlots;
        --deferred_count;
    }

    explicit AclAsyncD2HRing(int dev) : dev_id(dev) {
        ScopedAclDevice guard(dev_id);
        if (!guard.ok) {
            poisoned = true;
            return;
        }
        if (aclrtCreateStream(&copy_stream) != ACL_SUCCESS) {
            poisoned = true;
            shutdown_and_cleanup();
            return;
        }
        for (int i = 0; i < kD2HSlots; ++i) {
            if (create_reusable_event(&ready_evs[i]) != ACL_SUCCESS
                    || create_reusable_event(&done_evs[i]) != ACL_SUCCESS
                    || aclrtMallocHost(&host_bufs[i], kD2HSlotBytes) != ACL_SUCCESS) {
                poisoned = true;
                shutdown_and_cleanup();
                return;
            }
            push_free_locked(i);
        }
    }

    // Release retired storages strictly on the main Jittor thread outside mu.
    void drain_retired_main_thread() noexcept {
        VarStoragePtr to_drop[kD2HSlots * 2];
        int n_drop = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            n_drop = retired_count;
            for (int i = 0; i < n_drop; ++i) {
                to_drop[i] = std::move(retired_storages[i]);
            }
            retired_count = 0;
        }
        for (int i = 0; i < n_drop; ++i) {
            to_drop[i].reset();
        }
    }

    void reclaim_deferred_main_thread(bool block_one) noexcept {
        VarStoragePtr to_drop[kD2HSlots];
        int n_drop = 0;
        ScopedAclDevice guard(dev_id);
        while (true) {
            int slot = -1;
            aclrtEvent done_ev = nullptr;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (deferred_count == 0 || poisoned) break;
                slot = peek_deferred_locked();
                done_ev = done_evs[slot];
            }
            aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
            aclError qrc = guard.ok ? aclrtQueryEventStatus(done_ev, &status) : ACL_ERROR_INVALID_PARAM;
            if (qrc == ACL_SUCCESS && status == ACL_EVENT_RECORDED_STATUS_COMPLETE) {
                std::lock_guard<std::mutex> lk(mu);
                if (deferred_count > 0 && peek_deferred_locked() == slot) {
                    pop_deferred_locked();
                    if (slot_storages[slot] && n_drop < kD2HSlots) {
                        to_drop[n_drop++] = std::move(slot_storages[slot]);
                    }
                    push_free_locked(slot);
                }
                continue;
            }
            if (!block_one) break;
            bool sync_ok = guard.ok && (aclrtSynchronizeEvent(done_ev) == ACL_SUCCESS);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (deferred_count > 0 && peek_deferred_locked() == slot) {
                    pop_deferred_locked();
                    if (sync_ok) {
                        if (slot_storages[slot] && n_drop < kD2HSlots) {
                            to_drop[n_drop++] = std::move(slot_storages[slot]);
                        }
                        push_free_locked(slot);
                    } else {
                        poisoned = true;
                        has_uncertain_dma = true;
                        // Leave slot_storages[slot] pinned in place (no allocation).
                    }
                }
            }
            break;
        }
        for (int i = 0; i < n_drop; ++i) {
            to_drop[i].reset();
        }
    }

    // Returns slot >= 0 on success, -1 if unavailable/declined, -2 on ACL error.
    int enqueue_main_thread(const void* src_ptr, size_t nbytes,
                            VarStoragePtr&& held, aclrtStream compute_stream) noexcept {
        drain_retired_main_thread();
        reclaim_deferred_main_thread(false);
        {
            std::lock_guard<std::mutex> lk(mu);
            if (poisoned || g_transfer_shutdown.load(std::memory_order_acquire)) {
                return -1;
            }
            if (free_count == 0 && deferred_count > 0) {
                // release lock to reclaim one deferred slot
            } else if (free_count == 0) {
                return -1;
            }
        }
        {
            bool need_block = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                need_block = (!poisoned && free_count == 0 && deferred_count > 0);
            }
            if (need_block) {
                reclaim_deferred_main_thread(true);
            }
        }

        int slot = -1;
        aclrtEvent ready_ev = nullptr;
        aclrtEvent done_ev = nullptr;
        void* host_buf = nullptr;
        aclrtStream cs_copy = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (closing || poisoned || g_transfer_shutdown.load(std::memory_order_acquire)
                    || free_count == 0 || retired_count >= kD2HSlots) {
                return -1;
            }
            slot = pop_free_locked();
            ready_ev = ready_evs[slot];
            done_ev = done_evs[slot];
            host_buf = host_bufs[slot];
            cs_copy = copy_stream;
            // Pin source storage into the fixed slot array BEFORE issuing any
            // ACL call so failure paths never depend on dynamic allocation.
            slot_storages[slot] = std::move(held);
        }

        ScopedAclDevice guard(dev_id);
        bool ok = guard.ok
            && aclrtRecordEvent(ready_ev, compute_stream) == ACL_SUCCESS
            && aclrtStreamWaitEvent(cs_copy, ready_ev) == ACL_SUCCESS
            && aclrtMemcpyAsync(host_buf, kD2HSlotBytes, src_ptr, nbytes,
                                ACL_MEMCPY_DEVICE_TO_HOST, cs_copy) == ACL_SUCCESS
            && aclrtRecordEvent(done_ev, cs_copy) == ACL_SUCCESS;

        if (!ok) {
            std::lock_guard<std::mutex> lk(mu);
            poisoned = true;
            has_uncertain_dma = true;
            // slot_storages[slot] remains pinned in place and `slot` is never recycled.
            return -2;
        }
        return slot;
    }

    // Thread-safe, GIL-free, allocation-free & noexcept: waits on done_ev,
    // copies bytes into caller's fixed `out_buf` (size >= nbytes <= kD2HSlotBytes),
    // retires storage into fixed main-thread array, and returns slot to free pool.
    bool wait_and_read(int slot, size_t nbytes, void* out_buf) noexcept {
        aclrtEvent done_ev = nullptr;
        void* host_buf = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (closing || g_transfer_shutdown.load(std::memory_order_acquire)
                    || slot < 0 || slot >= kD2HSlots || nbytes > kD2HSlotBytes) {
                return false;
            }
            done_ev = done_evs[slot];
            host_buf = host_bufs[slot];
            if (!done_ev || !host_buf) return false;
            ++inflight_ops;
        }
        struct InflightGuard {
            AclAsyncD2HRing* self;
            ~InflightGuard() noexcept {
                std::lock_guard<std::mutex> lk(self->mu);
                if (--self->inflight_ops == 0) {
                    self->cv.notify_all();
                }
            }
        } inflight_guard{this};

        ScopedAclDevice guard(dev_id);
        bool sync_ok = guard.ok && (aclrtSynchronizeEvent(done_ev) == ACL_SUCCESS);
        if (sync_ok) {
            if (nbytes > 0) {
                std::memcpy(out_buf, host_buf, nbytes);
            }
            std::lock_guard<std::mutex> lk(mu);
            if (slot_storages[slot]) {
                if (retired_count < kD2HSlots * 2) {
                    retired_storages[retired_count++] = std::move(slot_storages[slot]);
                } else {
                    // Fallback: keep slot pinned until next shutdown rather than
                    // freeing on a background worker thread.
                    return true;
                }
            }
            if (!closing) {
                push_free_locked(slot);
            }
            return true;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            poisoned = true;
            has_uncertain_dma = true;
            // Leave slot_storages[slot] pinned in place (no allocation) and
            // never return `slot` to `free_slots`.
        }
        return false;
    }

    bool query_slot(int slot) noexcept {
        aclrtEvent done_ev = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (closing || g_transfer_shutdown.load(std::memory_order_acquire)
                    || slot < 0 || slot >= kD2HSlots) {
                return false;
            }
            done_ev = done_evs[slot];
            if (!done_ev) return false;
            ++inflight_ops;
        }
        struct InflightGuard {
            AclAsyncD2HRing* self;
            ~InflightGuard() noexcept {
                std::lock_guard<std::mutex> lk(self->mu);
                if (--self->inflight_ops == 0) {
                    self->cv.notify_all();
                }
            }
        } inflight_guard{this};

        ScopedAclDevice guard(dev_id);
        if (!guard.ok) return false;
        aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
        if (aclrtQueryEventStatus(done_ev, &status) != ACL_SUCCESS) return false;
        return status == ACL_EVENT_RECORDED_STATUS_COMPLETE;
    }

    void release_unused(int slot) noexcept {
        if (slot < 0 || slot >= kD2HSlots) return;
        std::lock_guard<std::mutex> lk(mu);
        if (closing || g_transfer_shutdown.load(std::memory_order_acquire)) return;
        push_deferred_locked(slot);
    }

    // Returns true if all streams drained cleanly and no uncertain storages remain;
    // returns false when uncertain DMA source storages / host buffers must stay
    // pinned for the lifetime of the process.
    bool shutdown_and_cleanup() noexcept {
        std::unique_lock<std::mutex> lk(mu);
        closing = true;
        poisoned = true;
        cv.wait(lk, [&] { return inflight_ops == 0; });

        ScopedAclDevice guard(dev_id);
        bool drained = guard.ok;
        if (guard.ok && copy_stream) {
            if (aclrtSynchronizeStream(copy_stream) != ACL_SUCCESS) {
                drained = false;
            }
        }
        free_head = 0;
        free_count = 0;
        deferred_head = 0;
        deferred_count = 0;
        for (int i = 0; i < retired_count; ++i) {
            retired_storages[i].reset();
        }
        retired_count = 0;
        if (drained && !has_uncertain_dma) {
            for (int i = 0; i < kD2HSlots; ++i) {
                if (ready_evs[i]) {
                    (void)aclrtDestroyEvent(ready_evs[i]);
                    ready_evs[i] = nullptr;
                }
                if (done_evs[i]) {
                    (void)aclrtDestroyEvent(done_evs[i]);
                    done_evs[i] = nullptr;
                }
                if (host_bufs[i]) {
                    (void)aclrtFreeHost(host_bufs[i]);
                    host_bufs[i] = nullptr;
                }
                slot_storages[i].reset();
            }
            if (copy_stream) {
                (void)aclrtDestroyStream(copy_stream);
                copy_stream = nullptr;
            }
            return true;
        }
        // Stream drain failed or a prior ACL operation left uncertain DMA state:
        // retain all pinned buffers/events/slot_storages in place with zero
        // allocation; caller leaves this ring in immortal ring_registry().
        return false;
    }
};

// Process-lifetime heap singleton (intentionally never destroyed during
// static teardown): even if backend shutdown returns early on a stream drain
// failure or static teardown runs in an arbitrary cross-TU order, active rings
// and any unconfirmed DMA source VarStoragePtrs stay pinned for process life.
struct TransferRingRegistry {
    std::mutex mu;
    std::map<int, std::shared_ptr<AclPinnedH2DRing>> h2d_rings;
    std::map<int, std::shared_ptr<AclAsyncD2HRing>> d2h_rings;
};

std::atomic<TransferRingRegistry*> g_ring_registry{nullptr};

TransferRingRegistry& ring_registry() {
    static auto* reg = new TransferRingRegistry();
    g_ring_registry.store(reg, std::memory_order_release);
    return *reg;
}

std::shared_ptr<AclPinnedH2DRing> get_h2d_ring(int dev_id) {
    auto& reg = ring_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    if (g_transfer_shutdown.load(std::memory_order_acquire)) return nullptr;
    auto it = reg.h2d_rings.find(dev_id);
    if (it != reg.h2d_rings.end()) return it->second;
    auto ring = std::make_shared<AclPinnedH2DRing>(dev_id);
    reg.h2d_rings.emplace(dev_id, ring);
    return ring;
}

std::shared_ptr<AclAsyncD2HRing> get_d2h_ring(int dev_id) {
    auto& reg = ring_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    if (g_transfer_shutdown.load(std::memory_order_acquire)) return nullptr;
    auto it = reg.d2h_rings.find(dev_id);
    if (it != reg.d2h_rings.end()) return it->second;
    auto ring = std::make_shared<AclAsyncD2HRing>(dev_id);
    reg.d2h_rings.emplace(dev_id, ring);
    return ring;
}

// Native Python handle for an in-flight ACL async D2H copy.
// Its methods bypass pyjt GraphEntryScope so background threads can wait/query
// safely without contending on Jittor's graph lock or tainting async_exec.
struct PyAclAsyncD2HHandle {
    PyObject_HEAD
    std::shared_ptr<AclAsyncD2HRing> ring;
    int slot;
    size_t nbytes;
    PyObject* shape;
    PyObject* dtype;
    std::mutex mu;
    bool done;
    bool released;
    bool failed;
    // Inline fixed-capacity payload buffer avoids all heap allocation while
    // the GIL is released during wait_bytes().
    uint8_t cached_buf[kD2HSlotBytes];
};

static void d2h_handle_dealloc(PyObject* self_obj) {
    auto* self = reinterpret_cast<PyAclAsyncD2HHandle*>(self_obj);
    {
        std::lock_guard<std::mutex> lk(self->mu);
        if (!self->done && !self->released && self->ring && self->slot >= 0) {
            self->ring->release_unused(self->slot);
            self->released = true;
            self->slot = -1;
        }
    }
    Py_XDECREF(self->shape);
    Py_XDECREF(self->dtype);
    self->ring.reset();
    self->mu.~mutex();
    self->ring.~shared_ptr();
    Py_TYPE(self_obj)->tp_free(self_obj);
}

static PyObject* d2h_handle_wait_bytes(PyObject* self_obj, PyObject* /*unused*/) {
    auto* self = reinterpret_cast<PyAclAsyncD2HHandle*>(self_obj);
    uint8_t local_buf[kD2HSlotBytes];
    size_t local_len = 0;
    bool ok = false;
    bool was_released = false;
    Py_BEGIN_ALLOW_THREADS
    try {
        std::lock_guard<std::mutex> lk(self->mu);
        if (self->done) {
            local_len = self->nbytes;
            if (local_len > 0) {
                std::memcpy(local_buf, self->cached_buf, local_len);
            }
            ok = true;
        } else if (self->released) {
            was_released = true;
        } else if (self->failed || !self->ring || self->slot < 0
                   || self->nbytes > kD2HSlotBytes) {
            ok = false;
        } else {
            int sl = self->slot;
            self->slot = -1;
            ok = self->ring->wait_and_read(sl, self->nbytes, local_buf);
            if (ok) {
                local_len = self->nbytes;
                if (local_len > 0) {
                    std::memcpy(self->cached_buf, local_buf, local_len);
                }
                self->done = true;
            } else {
                self->failed = true;
            }
        }
    } catch (...) {
        ok = false;
    }
    Py_END_ALLOW_THREADS
    if (was_released) {
        PyErr_SetString(PyExc_RuntimeError, "AclAsyncD2HHandle has already been released");
        return nullptr;
    }
    if (!ok) {
        PyErr_SetString(PyExc_RuntimeError, "ACL async D2H event synchronization failed");
        return nullptr;
    }
    return PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(local_buf), static_cast<Py_ssize_t>(local_len));
}

static PyObject* d2h_handle_query(PyObject* self_obj, PyObject* /*unused*/) {
    auto* self = reinterpret_cast<PyAclAsyncD2HHandle*>(self_obj);
    bool ready = false;
    Py_BEGIN_ALLOW_THREADS
    try {
        std::lock_guard<std::mutex> lk(self->mu);
        if (self->done || self->released) {
            ready = true;
        } else if (!self->failed && self->ring && self->slot >= 0) {
            ready = self->ring->query_slot(self->slot);
        }
    } catch (...) {
        ready = false;
    }
    Py_END_ALLOW_THREADS
    if (ready) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

static PyObject* d2h_handle_release(PyObject* self_obj, PyObject* /*unused*/) {
    auto* self = reinterpret_cast<PyAclAsyncD2HHandle*>(self_obj);
    Py_BEGIN_ALLOW_THREADS
    try {
        std::lock_guard<std::mutex> lk(self->mu);
        if (!self->done && !self->released && self->ring && self->slot >= 0) {
            self->ring->release_unused(self->slot);
            self->released = true;
            self->slot = -1;
        }
    } catch (...) {}
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject* d2h_handle_get_shape(PyObject* self_obj, void* /*closure*/) {
    auto* self = reinterpret_cast<PyAclAsyncD2HHandle*>(self_obj);
    Py_INCREF(self->shape);
    return self->shape;
}

static PyObject* d2h_handle_get_dtype(PyObject* self_obj, void* /*closure*/) {
    auto* self = reinterpret_cast<PyAclAsyncD2HHandle*>(self_obj);
    Py_INCREF(self->dtype);
    return self->dtype;
}

static PyObject* d2h_handle_get_nbytes(PyObject* self_obj, void* /*closure*/) {
    auto* self = reinterpret_cast<PyAclAsyncD2HHandle*>(self_obj);
    return PyLong_FromSize_t(self->nbytes);
}

static PyMethodDef d2h_handle_methods[] = {
    {"wait_bytes", d2h_handle_wait_bytes, METH_NOARGS, "Wait for async D2H completion and return raw bytes."},
    {"query", d2h_handle_query, METH_NOARGS, "Non-blocking hardware event completion query."},
    {"release", d2h_handle_release, METH_NOARGS, "Release unused D2H slot asynchronously without stalling."},
    {nullptr, nullptr, 0, nullptr}
};

static PyGetSetDef d2h_handle_getset[] = {
    {"shape", d2h_handle_get_shape, nullptr, "Tensor shape tuple.", nullptr},
    {"dtype", d2h_handle_get_dtype, nullptr, "Jittor dtype string.", nullptr},
    {"nbytes", d2h_handle_get_nbytes, nullptr, "Payload size in bytes.", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}
};

static PyTypeObject PyAclAsyncD2HHandleType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "jittor_core.AclAsyncD2HHandle",
    sizeof(PyAclAsyncD2HHandle),
    0,
    d2h_handle_dealloc,
    0, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr,
    Py_TPFLAGS_DEFAULT,
    "Thread-safe handle for an ACL 2-stream asynchronous D2H transfer.",
    nullptr, nullptr, nullptr, 0, nullptr, nullptr,
    d2h_handle_methods,
    nullptr,
    d2h_handle_getset,
};

bool ensure_d2h_handle_type_ready() {
    static bool ready = false;
    if (!ready) {
        if (PyType_Ready(&PyAclAsyncD2HHandleType) < 0) return false;
        ready = true;
    }
    return true;
}

} // namespace

PyObject* acl_copy_h2d_async_impl(PyObject* dst_obj, PyObject* src_obj, int64 dst_byte_offset) {
    if (g_transfer_shutdown.load(std::memory_order_acquire)
            || !acl_backend_is_alive()
            || keep_graph
            || graph_capture_active()
            || state_capture_active()
            || acl_graph_capture_active()) {
        Py_RETURN_FALSE;
    }
    if (!dst_obj || !PyObject_TypeCheck(dst_obj, &PyjtVarHolder.ht_type) || dst_byte_offset < 0) {
        Py_RETURN_FALSE;
    }
    Py_buffer view{};
    if (PyObject_GetBuffer(src_obj, &view, PyBUF_C_CONTIGUOUS) != 0) {
        PyErr_Clear();
        Py_RETURN_FALSE;
    }
    struct BufRelease {
        Py_buffer* v;
        ~BufRelease() { PyBuffer_Release(v); }
    } buf_guard{&view};

    const size_t nbytes = static_cast<size_t>(view.len);
    if (nbytes == 0) {
        Py_RETURN_TRUE;
    }
    if (nbytes > kH2DEpochBytes) {
        Py_RETURN_FALSE;
    }

    auto* dst_holder = GET_RAW_PTR(VarHolder, dst_obj);
    if (!dst_holder || !dst_holder->var || dst_holder->var->is_meta) {
        Py_RETURN_FALSE;
    }
    if (dst_holder->view && !dst_holder->storage_view_is_physical()) {
        Py_RETURN_FALSE;
    }
    VarHolder* view_base = (dst_holder->view && dst_holder->view->base)
        ? dst_holder->view->base : dst_holder;
    for (auto* record = view_base->views; record; record = record->next) {
        if (!record->owner->storage_view_is_physical()) {
            Py_RETURN_FALSE;
        }
    }
    try {
        dst_holder->check_inplace_autograd();
        if (!dst_holder->var->is_finished()) {
            dst_holder->sync(false, false);
        }
        async_exec_wait();
        Var* d = dst_holder->var;
        if (!d || !d->is_finished()
                || d->flag(VarFlags::_kept) || d->flag(VarFlags::_execution_failed)
                || !d->is_contiguous() || !d->mem_ptr || !d->allocator) {
            Py_RETURN_FALSE;
        }
        Device dev = allocation_device(d->allocator);
        if (dev.backend != BackendId::Acl) {
            Py_RETURN_FALSE;
        }
        const size_t dst_sz = static_cast<size_t>(d->size);
        const size_t off = static_cast<size_t>(dst_byte_offset);
        if (off > dst_sz || nbytes > dst_sz - off) {
            PyErr_SetString(PyExc_ValueError, "acl_copy_h2d_async destination slice out of bounds");
            return nullptr;
        }
        // Decline if `d` or any overlapping alias in its storage share ring has
        // pending lazy consumers, capture owners, or saved backward versions.
        const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(d->mem_ptr) + off;
        const uintptr_t dst_hi = dst_lo + nbytes;
        {
            std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
            auto check_member = [&](Var* m) -> bool {
                if (!m) return true;
                bool overlaps = (m == d) || !m->mem_ptr;
                if (!overlaps && m->allocator == d->allocator
                        && m->allocation == d->allocation) {
                    uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                    size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                    uintptr_t m_hi = m_lo + m_span;
                    overlaps = (m_span == 0) || !(m_hi <= dst_lo || dst_hi <= m_lo);
                }
                if (!overlaps) return true;
                if (m->capture_owners) return false;
                if (m->input() && !m->input()->saved_storage_versions.empty()) return false;
                if (!m->_outputs.empty()) return false;
                return true;
            };
            if (!check_member(d)) Py_RETURN_FALSE;
            if (d->share_src && !check_member(d->share_src)) Py_RETURN_FALSE;
            if (d->share_next) {
                for (Var* m = d->share_next; m != d; m = m->share_next) {
                    if (!check_member(m)) Py_RETURN_FALSE;
                }
            }
        }
        auto ring = get_h2d_ring(dev.index);
        if (!ring) Py_RETURN_FALSE;

        BackendStream bstream = backend_stream(dev, BackendStreamKind::Compute);
        aclrtStream cs = static_cast<aclrtStream>(bstream.handle);
        if (!cs) Py_RETURN_FALSE;

        uint8_t* dst_ptr = static_cast<uint8_t*>(d->mem_ptr) + off;
        if (!ring->copy_bytes(dst_ptr, dst_sz - off, view.buf, nbytes, cs)) {
            Py_RETURN_FALSE;
        }
        dst_holder->record_inplace_write();
        Py_RETURN_TRUE;
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_RuntimeError, err.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "acl_copy_h2d_async failed with unknown error");
        return nullptr;
    }
}

PyObject* acl_copy_d2h_async_impl(PyObject* src_obj) {
    if (g_transfer_shutdown.load(std::memory_order_acquire)
            || !acl_backend_is_alive()
            || keep_graph
            || graph_capture_active()
            || state_capture_active()
            || acl_graph_capture_active()) {
        Py_RETURN_NONE;
    }
    if (!src_obj || !PyObject_TypeCheck(src_obj, &PyjtVarHolder.ht_type)) {
        Py_RETURN_NONE;
    }
    if (!ensure_d2h_handle_type_ready()) {
        return nullptr;
    }
    auto* src_holder = GET_RAW_PTR(VarHolder, src_obj);
    if (!src_holder || !src_holder->var || src_holder->var->is_meta) {
        Py_RETURN_NONE;
    }
    try {
        if (!src_holder->var->is_finished()) {
            src_holder->sync(false, false);
        }
        async_exec_wait();
        Var* s = src_holder->var;
        if (!s || !s->is_finished() || s->flag(VarFlags::_execution_failed)
                || !s->is_contiguous() || !s->mem_ptr || !s->allocator) {
            Py_RETURN_NONE;
        }
        const size_t nbytes = static_cast<size_t>(s->size);
        if (nbytes == 0 || nbytes > kD2HSlotBytes) {
            Py_RETURN_NONE;
        }
        Device dev = allocation_device(s->allocator);
        if (dev.backend != BackendId::Acl) {
            Py_RETURN_NONE;
        }
        auto ring = get_d2h_ring(dev.index);
        if (!ring) Py_RETURN_NONE;

        VarStoragePtr held = pin_var_storage(s);
        if (!held) Py_RETURN_NONE;

        BackendStream bstream = backend_stream(dev, BackendStreamKind::Compute);
        aclrtStream cs = static_cast<aclrtStream>(bstream.handle);
        if (!cs) Py_RETURN_NONE;

        int slot = ring->enqueue_main_thread(s->mem_ptr, nbytes, std::move(held), cs);
        if (slot == -1) {
            Py_RETURN_NONE;
        }
        if (slot < 0) {
            PyErr_SetString(PyExc_RuntimeError, "ACL async D2H enqueue failed");
            return nullptr;
        }

        PyObject* shape_tup = PyTuple_New(static_cast<Py_ssize_t>(s->shape.size()));
        if (!shape_tup) {
            ring->release_unused(slot);
            return nullptr;
        }
        for (size_t i = 0; i < s->shape.size(); ++i) {
            PyObject* dim = PyLong_FromLongLong(static_cast<long long>(s->shape[i]));
            if (!dim) {
                Py_DECREF(shape_tup);
                ring->release_unused(slot);
                return nullptr;
            }
            PyTuple_SET_ITEM(shape_tup, static_cast<Py_ssize_t>(i), dim);
        }
        const char* dt_cstr = s->dtype().to_cstring();
        PyObject* dt_str = PyUnicode_FromString(dt_cstr ? dt_cstr : "");
        if (!dt_str) {
            Py_DECREF(shape_tup);
            ring->release_unused(slot);
            return nullptr;
        }

        auto* handle = reinterpret_cast<PyAclAsyncD2HHandle*>(
            PyAclAsyncD2HHandleType.tp_alloc(&PyAclAsyncD2HHandleType, 0));
        if (!handle) {
            Py_DECREF(shape_tup);
            Py_DECREF(dt_str);
            ring->release_unused(slot);
            return nullptr;
        }
        new (&handle->ring) std::shared_ptr<AclAsyncD2HRing>(std::move(ring));
        new (&handle->mu) std::mutex();
        handle->slot = slot;
        handle->nbytes = nbytes;
        handle->shape = shape_tup;
        handle->dtype = dt_str;
        handle->done = false;
        handle->released = false;
        handle->failed = false;
        return reinterpret_cast<PyObject*>(handle);
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_RuntimeError, err.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "acl_copy_d2h_async failed with unknown error");
        return nullptr;
    }
}

void acl_async_transfer_shutdown(bool drain_and_release) noexcept {
    g_transfer_shutdown.store(true, std::memory_order_release);
    if (!drain_and_release) {
        // Backend stream drain failed: retain all rings and unconfirmed DMA
        // source storages inside the immortal heap registry for process life.
        return;
    }
    auto* reg_ptr = g_ring_registry.load(std::memory_order_acquire);
    if (!reg_ptr) {
        // No async transfer ring was ever created; avoid allocating on shutdown.
        return;
    }
    auto& reg = *reg_ptr;
    try {
        std::vector<std::pair<int, std::shared_ptr<AclAsyncD2HRing>>> d2h_list;
        std::vector<std::pair<int, std::shared_ptr<AclPinnedH2DRing>>> h2d_list;
        {
            std::lock_guard<std::mutex> lk(reg.mu);
            d2h_list.reserve(reg.d2h_rings.size());
            for (const auto& kv : reg.d2h_rings) d2h_list.push_back(kv);
            h2d_list.reserve(reg.h2d_rings.size());
            for (const auto& kv : reg.h2d_rings) h2d_list.push_back(kv);
        }
        for (auto& kv : d2h_list) {
            if (kv.second && kv.second->shutdown_and_cleanup()) {
                std::lock_guard<std::mutex> lk(reg.mu);
                reg.d2h_rings.erase(kv.first);
            }
            // Any ring that failed to drain or had uncertain DMA stays in
            // immortal reg.d2h_rings for process lifetime with zero allocation.
        }
        for (auto& kv : h2d_list) {
            if (kv.second) {
                bool drained = false;
                {
                    std::lock_guard<std::mutex> lk(kv.second->mu);
                    drained = kv.second->cleanup_locked();
                }
                if (drained) {
                    std::lock_guard<std::mutex> lk(reg.mu);
                    reg.h2d_rings.erase(kv.first);
                }
            }
        }
    } catch (...) {
        // Under OOM during shutdown snapshot, leave rings pinned in immortal
        // ring_registry() rather than risking premature resource release.
    }
}

} // namespace jittor
