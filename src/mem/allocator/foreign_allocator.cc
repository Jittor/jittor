// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <atomic>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>
#include <memory>
#include <mutex>
#include "mem/allocator/foreign_allocator.h"
#include "core/var.h"
#include "runtime/async_exec.h"

namespace jittor {

struct ForeignAllocation {
    std::function<void()> del_func;
    std::atomic<int64> cnt;
    int dev_id = -1;
    uintptr_t lo = 0;
    uintptr_t hi = 0;
    ForeignAllocation(std::function<void()>&& del_func, int dev_id, uintptr_t lo, uintptr_t hi)
        : del_func(std::move(del_func)), cnt(1), dev_id(dev_id), lo(lo), hi(hi) {}
};

ForeignAllocator foreign_allocator;
std::atomic<int64> live_foreign_allocations{0};

namespace {
std::mutex foreign_span_mutex;
std::unordered_map<int, std::vector<std::pair<uintptr_t, uintptr_t>>> foreign_spans;
}

bool foreign_allocation_overlaps(int device_id, uintptr_t lo, uintptr_t hi) {
    if (lo >= hi || live_foreign_allocations.load(std::memory_order_acquire) <= 0)
        return false;
    std::lock_guard<std::mutex> lock(foreign_span_mutex);
    auto it = foreign_spans.find(device_id);
    if (it == foreign_spans.end())
        return false;
    for (const auto& span : it->second) {
        if (lo < span.second && span.first < hi)
            return true;
    }
    return false;
}

ForeignAllocator& get_foreign_allocator(int device_id) {
    if (device_id < 0) return foreign_allocator;
    static std::mutex pool_mutex;
    static std::unordered_map<int, std::unique_ptr<ForeignAllocator>> pool;
    std::lock_guard<std::mutex> lock(pool_mutex);
    auto iter = pool.find(device_id);
    if (iter != pool.end()) return *iter->second;
    auto* p = new ForeignAllocator(device_id);
    pool[device_id] = std::unique_ptr<ForeignAllocator>(p);
    return *p;
}

const char* ForeignAllocator::name() const {return "foreign";}

void* ForeignAllocator::alloc(size_t size, size_t& allocation) {
    return nullptr;
}

void ForeignAllocator::free(void* mem_ptr, size_t size, const size_t& allocation) {
    // Caller must hold a live reference; atomic decrement prevents concurrent
    // view release/share races from underflowing or double-deleting `a`.
    auto* a = reinterpret_cast<ForeignAllocation*>(allocation);
    ASSERT(a != nullptr);
    int64 prev = a->cnt.fetch_sub(1, std::memory_order_acq_rel);
    ASSERT(prev > 0) << "ForeignAllocation refcount underflow";
    if (prev == 1) {
        if (a->lo < a->hi) {
            std::lock_guard<std::mutex> lock(foreign_span_mutex);
            auto it = foreign_spans.find(a->dev_id);
            if (it != foreign_spans.end()) {
                auto& vec = it->second;
                for (size_t i = 0; i < vec.size(); ++i) {
                    if (vec[i].first == a->lo && vec[i].second == a->hi) {
                        vec[i] = vec.back();
                        vec.pop_back();
                        break;
                    }
                }
            }
        }
        live_foreign_allocations.fetch_sub(1, std::memory_order_acq_rel);
        auto release = std::move(a->del_func);
        delete a;
        // DLPack and NumPy owners can acquire the GIL in their deleters.
        // The async worker releases liveness under the graph lock, while a
        // Python deallocator waits for that lock with the GIL held. Keep the
        // producer alive until the caller can release it, as for Python tapes.
        if (!async_exec_defer_python_release(std::move(release)))
            release();
    }
}

void make_foreign_allocation(Allocation& a, void* ptr, size_t size, std::function<void()>&& del_func,
        Allocator* target) {
    Allocator* alloc = target ? target : &foreign_allocator;
    const int dev_id = alloc->is_cuda() ? alloc->device() : -1;
    const uintptr_t lo = (ptr && size > 0) ? reinterpret_cast<uintptr_t>(ptr) : 0;
    const uintptr_t hi = (ptr && size > 0) ? (lo + size) : 0;
    auto fa = new ForeignAllocation(std::move(del_func), dev_id, lo, hi);
    if (lo < hi) {
        std::lock_guard<std::mutex> lock(foreign_span_mutex);
        foreign_spans[dev_id].emplace_back(lo, hi);
    }
    live_foreign_allocations.fetch_add(1, std::memory_order_release);
    a.allocator = alloc;
    a.allocation = (size_t)fa;
    a.ptr = ptr;
    a.size = size;
}

bool ForeignAllocator::share_with(size_t size, size_t allocation, size_t offset) {
    auto* a = reinterpret_cast<ForeignAllocation*>(allocation);
    ASSERT(a != nullptr);
    int64 prev = a->cnt.fetch_add(1, std::memory_order_relaxed);
    ASSERT(prev > 0) << "ForeignAllocation shared after refcount reached zero";
    return true;
}

} // jittor
