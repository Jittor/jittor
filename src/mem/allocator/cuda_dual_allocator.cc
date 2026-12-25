// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#ifdef HAS_ACCELERATOR
#include <atomic>
#include <iterator>
#include <memory>
#include <unordered_map>
#include "runtime/device.h"
#include "mem/allocator/cuda_dual_allocator.h"
#include "core/event_queue.h"

namespace jittor {

EXTERN_LIB void register_cleanup_callback(void (*cb)());

// Select raw pools without probing a driver during static initialization.
SFRLAllocator cuda_dual_host_allocator(
    backend_ops(accelerator_backend_id()).allocator(0, BackendMemoryKind::Pinned), 0.3, 1<<28);
SFRLAllocator cuda_dual_device_allocator(
    backend_ops(accelerator_backend_id()).allocator(0, BackendMemoryKind::Device), 0.3, 1<<28);
CudaDualAllocator cuda_dual_allocator;
DelayFree delay_free;
DelayFreeAfterCapture delay_free_after_capture;

namespace cuda_dual_local {

// Process-lifetime callback bookkeeping (intentionally never destroyed during
// static teardown, matching `graph_mutation_mutex()` and `async_exec`'s worker):
// a late device-driver host callback during abnormal/exceptional process exit
// can therefore never touch a destroyed mutex, map, or list.
struct DelayFreeState {
    static constexpr size_t kFreeNodeCap = 256;
    std::mutex mutex;
    list<PendingDualRelease> pending_releases;
    list<PendingDualRelease> completed_releases;
    list<PendingDualRelease> failed_registration_releases;
    list<PendingDualRelease> free_nodes;
    std::unordered_map<uintptr_t, list<PendingDualRelease>::iterator> pending_index;
    uintptr_t next_release_id = 0;
    std::atomic<bool> shutting_down{false};
};

static DelayFreeState& delay_free_state() {
    static DelayFreeState* state = []() {
        std::unique_ptr<DelayFreeState> s(new DelayFreeState());
        register_cleanup_callback([]() {
            delay_free_state().shutting_down.store(true, std::memory_order_release);
        });
        return s.release();
    }();
    return *state;
}

uintptr_t enqueue_pending_release(
    void* mem_ptr, size_t allocation, size_t size, Allocator* allocator) {
    auto& state = delay_free_state();
    // Obtain or allocate an empty list node BEFORE touching `pending_index`
    // so a `std::bad_alloc` cannot prematurely free `mem_ptr` while device
    // kernels may still read it.
    list<PendingDualRelease> node_holder;
    uintptr_t id = 0;
    {
        std::lock_guard<std::mutex> guard(state.mutex);
        if (!state.free_nodes.empty()) {
            node_holder.splice(node_holder.end(), state.free_nodes, state.free_nodes.begin());
        } else {
            node_holder.emplace_back();
        }
        PendingDualRelease* rec = &node_holder.front();
        do {
            id = ++state.next_release_id;
        } while (id == 0 || state.pending_index.find(id) != state.pending_index.end());
        auto inserted = state.pending_index.emplace(id, node_holder.begin());
        rec->allocation.ptr = mem_ptr;
        rec->allocation.allocation = allocation;
        rec->allocation.size = size;
        rec->allocation.allocator = allocator;
        rec->release_id = id;
        rec->state = PendingDualRelease::State::Pending;
        state.pending_releases.splice(state.pending_releases.end(), node_holder);
        inserted.first->second = std::prev(state.pending_releases.end());
    }
    return id;
}

void quarantine_failed_registration(uintptr_t release_id) noexcept {
    if (!release_id) return;
    auto& state = delay_free_state();
    std::lock_guard<std::mutex> guard(state.mutex);
    auto idx_it = state.pending_index.find(release_id);
    if (idx_it == state.pending_index.end()) return;
    auto list_it = idx_it->second;
    state.pending_index.erase(idx_it);
    list_it->state = PendingDualRelease::State::RegistrationFailed;
    state.failed_registration_releases.splice(
        state.failed_registration_releases.end(), state.pending_releases, list_it);
}

void drain_completed_releases() {
    auto& state = delay_free_state();
    list<PendingDualRelease> to_free;
    {
        std::lock_guard<std::mutex> guard(state.mutex);
        if (state.completed_releases.empty()) return;
        to_free.splice(to_free.end(), state.completed_releases);
    }
    // Release all completed `Allocation`s strictly outside `state.mutex`,
    // then recycle emptied list nodes up to `kFreeNodeCap`.
    list<PendingDualRelease> recycled;
    while (!to_free.empty()) {
        auto it = to_free.begin();
        Allocation owned(std::move(it->allocation));
        it->allocation.allocator = nullptr;
        it->allocation.allocation = 0;
        it->allocation.size = 0;
        it->release_id = 0;
        it->state = PendingDualRelease::State::Pending;
        recycled.splice(recycled.end(), to_free, it);
        // `owned` releases here outside `state.mutex`.
    }
    if (!recycled.empty()) {
        std::lock_guard<std::mutex> guard(state.mutex);
        while (!recycled.empty() && state.free_nodes.size() < DelayFreeState::kFreeNodeCap) {
            state.free_nodes.splice(state.free_nodes.end(), recycled, recycled.begin());
        }
    }
}

void schedule_delayed_release(
    void* mem_ptr,
    size_t size,
    size_t allocation,
    Allocator* allocator,
    void (*register_cb)(void (*cb)(void*), void* user_data, void* ctx),
    void* register_ctx) {
    uintptr_t release_id = 0;
    try {
        auto& state = delay_free_state();
        if (state.shutting_down.load(std::memory_order_acquire)) return;
        release_id = enqueue_pending_release(
            mem_ptr, allocation, size, allocator);
    } catch (const std::exception& error) {
        // Intentional fail-closed retention: never prematurely free `mem_ptr`
        // while device kernels may still read it.
        LOGe << "Delayed allocation release enqueue failed:" << error.what();
        return;
    } catch (...) {
        LOGe << "Delayed allocation release enqueue failed with unknown exception";
        return;
    }
    try {
        register_cb(
            &to_free_allocation, reinterpret_cast<void*>(release_id), register_ctx);
    } catch (const std::exception& error) {
        quarantine_failed_registration(release_id);
        LOGe << "Delayed allocation release callback failed:" << error.what();
    } catch (...) {
        quarantine_failed_registration(release_id);
        LOGe << "Delayed allocation release callback failed with unknown exception";
    }
}

void release_captured_dual_allocation(
    void* mem_ptr, size_t size, size_t allocation, int device_index) {
    if (no_device_error_when_free) {
        return;
    }
    try {
        auto& state = delay_free_state();
        if (state.shutting_down.load(std::memory_order_acquire)) {
            return;
        }
        backend_synchronize(Device{accelerator_backend_id(), device_index});
    } catch (const std::exception& error) {
        // Fail closed: do not free device-referenced storage if synchronization failed.
        LOGe << "Captured dual allocation release sync failed:" << error.what();
        return;
    } catch (...) {
        LOGe << "Captured dual allocation release sync failed with unknown exception";
        return;
    }
    cuda_dual_allocator.free(mem_ptr, size, allocation);
}

size_t pending_release_count() {
    auto& state = delay_free_state();
    std::lock_guard<std::mutex> guard(state.mutex);
    return state.pending_releases.size();
}

size_t completed_release_count() {
    auto& state = delay_free_state();
    std::lock_guard<std::mutex> guard(state.mutex);
    return state.completed_releases.size();
}

size_t failed_registration_count() {
    auto& state = delay_free_state();
    std::lock_guard<std::mutex> guard(state.mutex);
    return state.failed_registration_releases.size();
}

void clear_failed_registrations_for_test(Allocator* owner) {
    if (!owner) return;
    auto& state = delay_free_state();
    list<PendingDualRelease> to_free;
    {
        std::lock_guard<std::mutex> guard(state.mutex);
        for (auto it = state.failed_registration_releases.begin();
             it != state.failed_registration_releases.end();) {
            auto cur = it++;
            if (cur->allocation.allocator == owner) {
                to_free.splice(to_free.end(), state.failed_registration_releases, cur);
            }
        }
    }
}

void clear_pending_releases_for_test(Allocator* owner) {
    if (!owner) return;
    auto& state = delay_free_state();
    list<PendingDualRelease> to_free;
    {
        std::lock_guard<std::mutex> guard(state.mutex);
        for (auto it = state.pending_releases.begin();
             it != state.pending_releases.end();) {
            auto cur = it++;
            if (cur->allocation.allocator == owner) {
                state.pending_index.erase(cur->release_id);
                to_free.splice(to_free.end(), state.pending_releases, cur);
            }
        }
        for (auto it = state.completed_releases.begin();
             it != state.completed_releases.end();) {
            auto cur = it++;
            if (cur->allocation.allocator == owner) {
                to_free.splice(to_free.end(), state.completed_releases, cur);
            }
        }
    }
}

} // namespace cuda_dual_local

void to_free_allocation(void* user_data) {
    using namespace cuda_dual_local;
    const uintptr_t release_id = reinterpret_cast<uintptr_t>(user_data);
    if (!release_id) return;
    auto& state = delay_free_state();
    bool moved = false;
    {
        std::lock_guard<std::mutex> guard(state.mutex);
        auto idx_it = state.pending_index.find(release_id);
        if (idx_it != state.pending_index.end()) {
            auto list_it = idx_it->second;
            state.pending_index.erase(idx_it);
            list_it->state = PendingDualRelease::State::Completed;
            state.completed_releases.splice(
                state.completed_releases.end(), state.pending_releases, list_it);
            moved = true;
        }
    }
    // Allocation-free, noexcept wake of EventQueue::flush(): cannot throw
    // std::bad_alloc or strand completed allocations under memory pressure.
    if (moved && !state.shutting_down.load(std::memory_order_acquire)
            && !no_device_error_when_free) {
        EventQueue::request_drain(&drain_completed_releases);
    }
}

}
#endif
