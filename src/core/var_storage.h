// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include "core/common.h"
#include "core/node_pool.h"
#include "mem/allocator.h"

namespace jittor {

// Immutable physical allocation control block owned by one or more Vars,
// export capsules (.data / DLPack), async storage copies, or migration pins.
//
// Invariants:
//   * A VarStorage holds exactly ONE ownership reference on its backing
//     `(allocator, base_ptr, allocation, alloc_span_bytes)` from creation until
//     its intrusive refcount drops to 0.
//   * `alloc_span_bytes` is the exact byte size originally requested from
//     `allocator->alloc(...)` (never inferred from a dynamically shrunk shape).
//   * `capacity_bytes` is the verified physical byte capacity for view bounds
//     checks.
//   * Final release (`allocator->free`) MUST run outside `share_ring_mutex()`.
//     Declare `VarStoragePtr` / `DetachedVarStorage` BEFORE any
//     `std::lock_guard<std::mutex>(share_ring_mutex())` so RAII teardown always
//     executes after unlocking.
struct VarStorage final {
    JT_DECLARE_NODE_POOL()

    std::atomic<uint32_t> refs{1};
    // A detached alias may be the only handle left for copy_wait after
    // the destination holder is rebound. Count both full and prefix copies.
    std::atomic<uint32_t> pending_copy_writes{0};
    Allocator* const allocator;
    void* const base_ptr;
    const size_t allocation;
    const size_t alloc_span_bytes;
    const int64 capacity_bytes;

    VarStorage(
        Allocator* allocator,
        void* base_ptr,
        size_t allocation,
        size_t alloc_span_bytes,
        int64 capacity_bytes) noexcept
        : allocator(allocator),
          base_ptr(base_ptr),
          allocation(allocation),
          alloc_span_bytes(alloc_span_bytes),
          capacity_bytes(capacity_bytes) {}

    VarStorage(const VarStorage&) = delete;
    VarStorage& operator=(const VarStorage&) = delete;

    static VarStorage* create(
        Allocator* allocator,
        void* base_ptr,
        size_t allocation,
        size_t alloc_span_bytes,
        int64 capacity_bytes);

    inline uint32_t ref_count() const noexcept {
        return refs.load(std::memory_order_acquire);
    }

    inline void retain(uint32_t n = 1) noexcept {
        ASSERT(n > 0);
        refs.fetch_add(n, std::memory_order_relaxed);
    }

    inline void release(uint32_t n = 1) noexcept {
        ASSERT(n > 0);
        uint32_t prev = refs.fetch_sub(n, std::memory_order_acq_rel);
        ASSERT(prev >= n) << "VarStorage refcount underflow:" << prev << "<" << n;
        if (prev == n) destroy();
    }

private:
    void destroy() noexcept;
};

// Explicit RAII owner of a `VarStorage*` reference. Use `adopt` to take over
// an already-incremented reference, or `retain` to acquire a new reference.
struct VarStoragePtr {
    VarStorage* ptr = nullptr;

    VarStoragePtr() noexcept = default;
    ~VarStoragePtr() noexcept { reset(); }

    VarStoragePtr(const VarStoragePtr& other) noexcept : ptr(other.ptr) {
        if (ptr) ptr->retain();
    }
    VarStoragePtr& operator=(const VarStoragePtr& other) noexcept {
        if (this == &other) return *this;
        VarStorage* next = other.ptr;
        if (next) next->retain();
        reset();
        ptr = next;
        return *this;
    }

    VarStoragePtr(VarStoragePtr&& other) noexcept : ptr(other.ptr) {
        other.ptr = nullptr;
    }
    VarStoragePtr& operator=(VarStoragePtr&& other) noexcept {
        if (this == &other) return *this;
        reset();
        ptr = other.ptr;
        other.ptr = nullptr;
        return *this;
    }

    static inline VarStoragePtr adopt(VarStorage* p) noexcept {
        VarStoragePtr out;
        out.ptr = p;
        return out;
    }

    static inline VarStoragePtr retain(VarStorage* p) noexcept {
        VarStoragePtr out;
        if (p) p->retain();
        out.ptr = p;
        return out;
    }

    inline void reset() noexcept {
        if (ptr) {
            VarStorage* old = ptr;
            ptr = nullptr;
            old->release();
        }
    }

    inline VarStorage* release_raw() noexcept {
        VarStorage* out = ptr;
        ptr = nullptr;
        return out;
    }

    inline VarStorage* get() const noexcept { return ptr; }
    inline VarStorage* operator->() const noexcept { return ptr; }
    inline explicit operator bool() const noexcept { return ptr != nullptr; }
    inline bool operator==(const VarStoragePtr& o) const noexcept { return ptr == o.ptr; }
    inline bool operator!=(const VarStoragePtr& o) const noexcept { return ptr != o.ptr; }
};

// Deferred release holder for storage detached under `share_ring_mutex()`.
// Holds either an owned `VarStoragePtr` reference or an unpromoted singleton's
// exact release tuple, and releases outside the lock on destruction.
struct DetachedVarStorage {
    VarStoragePtr storage;
    Allocator* allocator = nullptr;
    void* base_ptr = nullptr;
    size_t alloc_span_bytes = 0;
    size_t allocation = 0;
    uint32_t storage_release_count = 1;

    DetachedVarStorage() noexcept = default;
    ~DetachedVarStorage() noexcept { reset(); }

    DetachedVarStorage(const DetachedVarStorage&) = delete;
    DetachedVarStorage& operator=(const DetachedVarStorage&) = delete;

    DetachedVarStorage(DetachedVarStorage&& other) noexcept
        : storage(std::move(other.storage)),
          allocator(other.allocator),
          base_ptr(other.base_ptr),
          alloc_span_bytes(other.alloc_span_bytes),
          allocation(other.allocation),
          storage_release_count(other.storage_release_count) {
        other.allocator = nullptr;
        other.base_ptr = nullptr;
        other.alloc_span_bytes = 0;
        other.allocation = 0;
        other.storage_release_count = 1;
    }

    DetachedVarStorage& operator=(DetachedVarStorage&& other) noexcept {
        if (this == &other) return *this;
        reset();
        storage = std::move(other.storage);
        allocator = other.allocator;
        base_ptr = other.base_ptr;
        alloc_span_bytes = other.alloc_span_bytes;
        allocation = other.allocation;
        storage_release_count = other.storage_release_count;
        other.allocator = nullptr;
        other.base_ptr = nullptr;
        other.alloc_span_bytes = 0;
        other.allocation = 0;
        other.storage_release_count = 1;
        return *this;
    }

    static inline DetachedVarStorage from_storage(VarStorage* s, uint32_t count = 1) noexcept {
        DetachedVarStorage out;
        out.storage = VarStoragePtr::adopt(s);
        out.storage_release_count = count;
        return out;
    }

    static inline DetachedVarStorage from_singleton(
            Allocator* alloc, void* ptr, size_t span_bytes, size_t token) noexcept {
        DetachedVarStorage out;
        out.allocator = alloc;
        out.base_ptr = ptr;
        out.alloc_span_bytes = span_bytes;
        out.allocation = token;
        return out;
    }

    inline bool empty() const noexcept {
        return !storage && !allocator;
    }

    inline void reset() noexcept {
        if (storage) {
            VarStorage* s = storage.release_raw();
            uint32_t n = storage_release_count;
            storage_release_count = 1;
            if (s && n > 0) s->release(n);
            return;
        }
        if (allocator) {
            Allocator* a = allocator;
            void* p = base_ptr;
            size_t sz = alloc_span_bytes;
            size_t tok = allocation;
            allocator = nullptr;
            base_ptr = nullptr;
            alloc_span_bytes = 0;
            allocation = 0;
            if (p != nullptr || tok != 0)
                a->free(p, sz, tok);
        }
    }
};

// Diagnostic counters for verification and benchmarking (updated only on
// VarStorage promotion and final release, never on singleton hot paths).
EXTERN_LIB int64 var_storage_promotions();
EXTERN_LIB int64 var_storage_live_count();
EXTERN_LIB int64 var_storage_final_releases();

} // namespace jittor
