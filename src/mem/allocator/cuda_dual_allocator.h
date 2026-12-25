// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <cstdint>
#ifdef HAS_ACCELERATOR
#include <list>
#include <mutex>
#include <cstring>
#include <exception>
#include "runtime/device.h"
#include "runtime/backend.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "mem/allocator/sfrl_allocator.h"

namespace jittor {

struct DualAllocation {
    size_t ref_cnt;
    void* host_ptr, * device_ptr;
    size_t host_allocation, device_allocation;
};

EXTERN_LIB SFRLAllocator cuda_dual_host_allocator;
EXTERN_LIB SFRLAllocator cuda_dual_device_allocator;
EXTERN_LIB bool no_device_error_when_free;

struct CudaDualAllocator : Allocator {
    // Lazy-growing allocation id table (avoids 44 MiB static BSS arrays
    // and 1M-entry startup loop while preserving identical id semantics).
    static constexpr size_t ID_LIMIT = 1 << 20;
    std::mutex mutex;
    std::vector<size_t> free_ids;
    std::vector<DualAllocation> allocations;

    CudaDualAllocator() = default;

    uint64 flags() const override { return _cuda; }
    int device() const override { return cuda_dual_device_allocator.device(); }
    const char* name() const override { return "dual"; };
    void* alloc(size_t size, size_t& allocation) override {
        size_t host_alloc = 0;
        size_t device_alloc = 0;
        void* host_ptr = cuda_dual_host_allocator.alloc(size, host_alloc);
        void* device_ptr = nullptr;
        bool committed = false;
        struct AllocGuard {
            size_t size;
            void*& host_ptr;
            size_t& host_alloc;
            void*& device_ptr;
            size_t& device_alloc;
            bool& committed;
            ~AllocGuard() noexcept {
                if (committed) return;
                if (device_ptr) {
                    try { cuda_dual_device_allocator.free(device_ptr, size, device_alloc); } catch (...) {}
                }
                if (host_ptr) {
                    try { cuda_dual_host_allocator.free(host_ptr, size, host_alloc); } catch (...) {}
                }
            }
        } alloc_guard{size, host_ptr, host_alloc, device_ptr, device_alloc, committed};
        device_ptr = cuda_dual_device_allocator.alloc(size, device_alloc);
        {
            std::lock_guard<std::mutex> guard(mutex);
            if (!free_ids.empty()) {
                allocation = free_ids.back();
                free_ids.pop_back();
            } else {
                ASSERT(allocations.size() < ID_LIMIT) << "id pool empty";
                const size_t next_idx = allocations.size();
                if (allocations.capacity() < next_idx + 1) {
                    const size_t grown = next_idx ? std::min(size_t(ID_LIMIT), next_idx * 2) : size_t(64);
                    allocations.reserve(std::max(grown, next_idx + 1));
                }
                if (free_ids.capacity() < allocations.capacity()) {
                    free_ids.reserve(allocations.capacity());
                }
                allocations.emplace_back();
                // 1-based public allocation IDs so valid dual allocations are never 0.
                allocation = next_idx + 1;
            }
            auto& da = allocations[allocation - 1];
            da.ref_cnt = 1;
            da.host_ptr = host_ptr;
            da.device_ptr = device_ptr;
            da.host_allocation = host_alloc;
            da.device_allocation = device_alloc;
            committed = true;
        }
        return device_ptr;
    }
    void free(void* mem_ptr, size_t size, const size_t& allocation) override {
        DualAllocation released{};
        bool do_free = false;
        {
            std::lock_guard<std::mutex> guard(mutex);
            ASSERT(allocation >= 1 && allocation <= allocations.size())
                << "invalid dual allocation id:" << allocation;
            auto& da = allocations[allocation - 1];
            da.ref_cnt--;
            if (!da.ref_cnt) {
                released = da;
                free_ids.push_back(allocation);
                do_free = true;
            }
        }
        if (do_free) {
            cuda_dual_host_allocator.free(released.host_ptr, size, released.host_allocation);
            cuda_dual_device_allocator.free(released.device_ptr, size, released.device_allocation);
        }
    }

    bool share_with(size_t size, size_t allocation, size_t offset) override {
        std::lock_guard<std::mutex> guard(mutex);
        ASSERT(allocation >= 1 && allocation <= allocations.size())
            << "invalid dual allocation id:" << allocation;
        auto& da = allocations[allocation - 1];
        da.ref_cnt++;
        return true;
    };
    bool can_share() const override { return true; }

    inline DualAllocation get_dual_allocation(const size_t& allocation) {
        std::lock_guard<std::mutex> guard(mutex);
        ASSERT(allocation >= 1 && allocation <= allocations.size())
            << "invalid dual allocation id:" << allocation;
        return allocations[allocation - 1];
    }
};

EXTERN_LIB CudaDualAllocator cuda_dual_allocator;

namespace cuda_dual_local {

struct PendingDualRelease {
    enum class State : uint8_t {
        Pending = 0,
        Completed = 1,
        RegistrationFailed = 2,
    };

    Allocation allocation;
    uintptr_t release_id = 0;
    State state = State::Pending;
};

uintptr_t enqueue_pending_release(
    void* mem_ptr, size_t allocation, size_t size, Allocator* allocator);
void quarantine_failed_registration(uintptr_t release_id) noexcept;
void drain_completed_releases();
void schedule_delayed_release(
    void* mem_ptr,
    size_t size,
    size_t allocation,
    Allocator* allocator,
    void (*register_cb)(void (*cb)(void*), void* user_data, void* ctx),
    void* register_ctx);
void release_captured_dual_allocation(
    void* mem_ptr, size_t size, size_t allocation, int device_index);

size_t pending_release_count();
size_t completed_release_count();
size_t failed_registration_count();
void clear_failed_registrations_for_test(Allocator* owner);
void clear_pending_releases_for_test(Allocator* owner);

} // namespace cuda_dual_local

void to_free_allocation(void* user_data);

// Released when a captured CUDA graph is destroyed (`held_by_graph.erase`):
// synchronizes the device before freeing to `cuda_dual_allocator` so prior
// launches of that graph on any stream/thread are guaranteed complete even if
// graph teardown runs on a different active user stream.
struct DelayFreeAfterCapture final : Allocator {
    inline uint64 flags() const override { return _cuda; }
    int device() const override { return cuda_dual_device_allocator.device(); }
    const char* name() const override { return "delay_free_after_capture"; }
    void* alloc(size_t size, size_t& allocation) override {
        LOGf << "Should not call this";
        return nullptr;
    }
    void free(void* mem_ptr, size_t size, const size_t& allocation) override {
        if (no_device_error_when_free) return;
        cuda_dual_local::release_captured_dual_allocation(
            mem_ptr, size, allocation, device());
    }
};

EXTERN_LIB DelayFreeAfterCapture delay_free_after_capture;

struct DelayFree final : Allocator {
    inline uint64 flags() const override { return _cuda; };
    int device() const override { return cuda_dual_device_allocator.device(); }
    const char* name() const override { return "delay_free"; };
    void* alloc(size_t size, size_t& allocation) override { 
        LOGf << "Should not call this";
        return nullptr;
    }
    bool share_with(size_t size, size_t allocation, size_t offset) override {
        return cuda_dual_allocator.share_with(size, allocation, offset);
    };
    bool can_share() const override { return true; }
    void free(void* mem_ptr, size_t size, const size_t& allocation) override {
        using namespace cuda_dual_local;
        if (no_device_error_when_free) return;
        if (PREDICT_BRANCH_NOT_TAKEN(capture_hold_active.load(std::memory_order_acquire))
                && hold_free_for_capture(&delay_free_after_capture, mem_ptr, size, allocation))
            return;
        auto target = Device{accelerator_backend_id(), device()};
        schedule_delayed_release(
            mem_ptr, size, allocation, &cuda_dual_allocator,
            [](void (*cb)(void*), void* user_data, void* ctx) {
                auto* dev = static_cast<Device*>(ctx);
                backend_ops(dev->backend).host_callback(
                    backend_stream(*dev, BackendStreamKind::Compute), cb, user_data);
            },
            &target);
    }

    void migrate_to_cpu(void*& mem_ptr, size_t& allocation, size_t size, Allocator* allocator) {
        auto da = cuda_dual_allocator.get_dual_allocation(allocation);
        auto pre_allocation = allocation;
        auto offset = (int64)mem_ptr - (int64)da.device_ptr;

        Allocation tmp(allocator, size);
        backend_copy(tmp.ptr, allocation_device(allocator),
            (void*)((int64)da.device_ptr+offset),
            {accelerator_backend_id(), device()}, size);
        free(da.device_ptr, size, pre_allocation);
        mem_ptr = tmp.ptr;
        allocation = tmp.allocation;
        tmp.ptr = nullptr;
    }
};

EXTERN_LIB DelayFree delay_free;

}

#endif
