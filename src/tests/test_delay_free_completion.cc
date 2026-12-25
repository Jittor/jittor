// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/common.h"
#ifdef HAS_ACCELERATOR
#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "core/event_queue.h"
#include "mem/allocator/cuda_dual_allocator.h"
#endif

namespace jittor {

#ifdef HAS_ACCELERATOR
namespace {

struct TrackingDelayAllocator final : Allocator {
    struct Entry {
        void* ptr = nullptr;
        size_t size = 0;
        size_t alloc_id = 0;
    };
    std::vector<Entry> freed;
    std::unordered_map<size_t, int> free_counts;

    const char* name() const override { return "tracking_delay_test"; }
    void* alloc(size_t size, size_t& allocation) override {
        (void)size;
        allocation = 0;
        return nullptr;
    }
    void free(void* mem_ptr, size_t size, const size_t& allocation) override {
        freed.push_back(Entry{mem_ptr, size, allocation});
        ++free_counts[allocation];
    }
};

struct CapturedCallback {
    void (*fn)(void*) = nullptr;
    void* user_data = nullptr;
};

struct CaptureList {
    std::vector<CapturedCallback> callbacks;
    int fail_index = -1;
    int call_index = 0;
    bool invoke_before_return = false;
    bool invoke_before_throw = false;
};

static void test_register_callback(void (*cb)(void*), void* user_data, void* ctx) {
    auto* cap = static_cast<CaptureList*>(ctx);
    const int idx = cap->call_index++;
    if (cap->invoke_before_throw) {
        cb(user_data);
        throw std::runtime_error("injected post-callback host_callback failure");
    }
    if (idx == cap->fail_index) {
        throw std::runtime_error("injected host_callback registration failure");
    }
    if (cap->invoke_before_return) {
        cb(user_data);
        return;
    }
    cap->callbacks.push_back(CapturedCallback{cb, user_data});
}

struct TrackerCleanupGuard {
    Allocator* owner;
    explicit TrackerCleanupGuard(Allocator* o) : owner(o) {}
    ~TrackerCleanupGuard() {
        cuda_dual_local::clear_pending_releases_for_test(owner);
        cuda_dual_local::clear_failed_registrations_for_test(owner);
    }
};

static void* fake_ptr(size_t id) {
    return reinterpret_cast<void*>(size_t(0x100000) + id * 4096);
}

static void throwing_event_queue_task() {
    throw std::runtime_error("injected event_queue task failure");
}

} // namespace
#endif

JIT_TEST(delay_free_out_of_order_completion_frees_exact_record) {
#ifdef HAS_ACCELERATOR
    using namespace cuda_dual_local;
    event_queue.flush();
    const size_t base_pending = pending_release_count();
    const size_t base_failed = failed_registration_count();

    TrackingDelayAllocator tracker;
    TrackerCleanupGuard cleanup_guard(&tracker);
    CaptureList cap;

    schedule_delayed_release(fake_ptr(1), 1024, 1, &tracker, &test_register_callback, &cap);
    schedule_delayed_release(fake_ptr(2), 2048, 2, &tracker, &test_register_callback, &cap);
    ASSERTop(cap.callbacks.size(), ==, size_t(2));
    ASSERTop(pending_release_count(), ==, base_pending + 2);
    ASSERTop(tracker.freed.size(), ==, size_t(0));

    // Complete B (index 1) BEFORE A (index 0): only B may be freed.
    cap.callbacks[1].fn(cap.callbacks[1].user_data);
    event_queue.flush();
    ASSERTop(tracker.freed.size(), ==, size_t(1));
    ASSERTop(tracker.freed[0].alloc_id, ==, size_t(2));
    ASSERT(tracker.freed[0].ptr == fake_ptr(2));
    ASSERTop(tracker.freed[0].size, ==, size_t(2048));
    ASSERTop(tracker.free_counts[1], ==, 0);
    ASSERTop(tracker.free_counts[2], ==, 1);
    ASSERTop(pending_release_count(), ==, base_pending + 1);

    // Now complete A (index 0): A must be freed exactly once.
    cap.callbacks[0].fn(cap.callbacks[0].user_data);
    event_queue.flush();
    ASSERTop(tracker.freed.size(), ==, size_t(2));
    ASSERTop(tracker.freed[1].alloc_id, ==, size_t(1));
    ASSERT(tracker.freed[1].ptr == fake_ptr(1));
    ASSERTop(tracker.freed[1].size, ==, size_t(1024));
    ASSERTop(tracker.free_counts[1], ==, 1);
    ASSERTop(pending_release_count(), ==, base_pending);
    ASSERTop(failed_registration_count(), ==, base_failed);
#endif
}

JIT_TEST(delay_free_hundred_records_shuffled_completion) {
#ifdef HAS_ACCELERATOR
    using namespace cuda_dual_local;
    event_queue.flush();
    const size_t base_pending = pending_release_count();

    constexpr size_t kCount = 100;
    TrackingDelayAllocator tracker;
    TrackerCleanupGuard cleanup_guard(&tracker);
    CaptureList cap;

    for (size_t i = 0; i < kCount; ++i) {
        schedule_delayed_release(
            fake_ptr(i + 10), (i + 1) * 64, i + 10, &tracker, &test_register_callback, &cap);
    }
    ASSERTop(cap.callbacks.size(), ==, kCount);
    ASSERTop(pending_release_count(), ==, base_pending + kCount);

    // Deterministic permutation (coprime stride 37 over 100 entries, reverse-biased).
    std::vector<size_t> order;
    order.reserve(kCount);
    for (size_t k = 0; k < kCount; ++k) {
        order.push_back((kCount - 1 - ((k * 37) % kCount)));
    }
    std::unordered_set<size_t> expected_freed;
    for (size_t step = 0; step < kCount; ++step) {
        const size_t idx = order[step];
        const size_t expected_id = idx + 10;
        cap.callbacks[idx].fn(cap.callbacks[idx].user_data);
        event_queue.flush();
        expected_freed.insert(expected_id);
        ASSERTop(tracker.freed.size(), ==, step + 1);
        ASSERTop(tracker.freed.back().alloc_id, ==, expected_id);
        ASSERT(tracker.freed.back().ptr == fake_ptr(expected_id));
        ASSERTop(tracker.free_counts[expected_id], ==, 1);
        ASSERTop(pending_release_count(), ==, base_pending + (kCount - step - 1));
    }
    ASSERTop(expected_freed.size(), ==, kCount);
    ASSERTop(completed_release_count(), ==, size_t(0));
#endif
}

JIT_TEST(delay_free_registration_failure_quarantines_without_fifo_shift) {
#ifdef HAS_ACCELERATOR
    using namespace cuda_dual_local;
    event_queue.flush();
    const size_t base_pending = pending_release_count();
    const size_t base_failed = failed_registration_count();

    TrackingDelayAllocator tracker;
    TrackerCleanupGuard cleanup_guard(&tracker);
    CaptureList cap;
    cap.fail_index = 0;  // Fail registration for A (alloc_id 101).

    schedule_delayed_release(fake_ptr(101), 512, 101, &tracker, &test_register_callback, &cap);
    ASSERTop(pending_release_count(), ==, base_pending);
    ASSERTop(failed_registration_count(), ==, base_failed + 1);
    ASSERTop(tracker.freed.size(), ==, size_t(0));

    // Register B (102) and C (103) cleanly after A failed.
    schedule_delayed_release(fake_ptr(102), 1024, 102, &tracker, &test_register_callback, &cap);
    schedule_delayed_release(fake_ptr(103), 2048, 103, &tracker, &test_register_callback, &cap);
    ASSERTop(cap.callbacks.size(), ==, size_t(2));
    ASSERTop(pending_release_count(), ==, base_pending + 2);

    // Complete B, then C: neither may touch A or shift identities.
    cap.callbacks[0].fn(cap.callbacks[0].user_data);
    event_queue.flush();
    ASSERTop(tracker.freed.size(), ==, size_t(1));
    ASSERTop(tracker.freed[0].alloc_id, ==, size_t(102));
    ASSERTop(tracker.free_counts[101], ==, 0);

    cap.callbacks[1].fn(cap.callbacks[1].user_data);
    event_queue.flush();
    ASSERTop(tracker.freed.size(), ==, size_t(2));
    ASSERTop(tracker.freed[1].alloc_id, ==, size_t(103));
    ASSERTop(tracker.free_counts[101], ==, 0);
    ASSERTop(pending_release_count(), ==, base_pending);
    ASSERTop(failed_registration_count(), ==, base_failed + 1);

    // Clean up test quarantine entry after confirming A was never prematurely freed.
    clear_failed_registrations_for_test(&tracker);
    ASSERTop(tracker.free_counts[101], ==, 1);
    ASSERTop(failed_registration_count(), ==, base_failed);
#endif
}

JIT_TEST(delay_free_duplicate_stale_and_null_callbacks_are_safe) {
#ifdef HAS_ACCELERATOR
    using namespace cuda_dual_local;
    event_queue.flush();
    const size_t base_pending = pending_release_count();

    TrackingDelayAllocator tracker;
    TrackerCleanupGuard cleanup_guard(&tracker);
    CaptureList cap;

    schedule_delayed_release(fake_ptr(201), 256, 201, &tracker, &test_register_callback, &cap);
    schedule_delayed_release(fake_ptr(202), 512, 202, &tracker, &test_register_callback, &cap);

    // Null callback must be a no-op and must not pop A.
    to_free_allocation(nullptr);
    event_queue.flush();
    ASSERTop(tracker.freed.size(), ==, size_t(0));

    // Duplicate callback for B before flush and stale callback AFTER flush.
    void* rec_b = cap.callbacks[1].user_data;
    cap.callbacks[1].fn(rec_b);
    cap.callbacks[1].fn(rec_b);
    event_queue.flush();
    ASSERTop(tracker.freed.size(), ==, size_t(1));
    ASSERTop(tracker.free_counts[202], ==, 1);
    ASSERTop(tracker.free_counts[201], ==, 0);

    // Allocate a fresh pending record C right after B's node is freed so the
    // allocator can recycle B's list-node address, then replay B's old token:
    // monotonic `release_id` keying guarantees C is untouched.
    schedule_delayed_release(fake_ptr(203), 1024, 203, &tracker, &test_register_callback, &cap);
    ASSERT(cap.callbacks[2].user_data != rec_b);
    to_free_allocation(rec_b);
    event_queue.flush();
    ASSERTop(tracker.freed.size(), ==, size_t(1));
    ASSERTop(tracker.free_counts[202], ==, 1);
    ASSERTop(tracker.free_counts[201], ==, 0);
    ASSERTop(tracker.free_counts[203], ==, 0);

    // Finish A and C cleanly.
    cap.callbacks[0].fn(cap.callbacks[0].user_data);
    cap.callbacks[2].fn(cap.callbacks[2].user_data);
    event_queue.flush();
    ASSERTop(tracker.freed.size(), ==, size_t(3));
    ASSERTop(tracker.free_counts[201], ==, 1);
    ASSERTop(tracker.free_counts[203], ==, 1);
    ASSERTop(pending_release_count(), ==, base_pending);
#endif
}

JIT_TEST(delay_free_sync_callback_before_return_and_before_throw) {
#ifdef HAS_ACCELERATOR
    using namespace cuda_dual_local;
    event_queue.flush();
    const size_t base_pending = pending_release_count();
    const size_t base_failed = failed_registration_count();

    TrackingDelayAllocator tracker;
    TrackerCleanupGuard cleanup_guard(&tracker);

    // Case 1: callback fires synchronously before register_cb returns.
    CaptureList cap_sync;
    cap_sync.invoke_before_return = true;
    schedule_delayed_release(fake_ptr(301), 128, 301, &tracker, &test_register_callback, &cap_sync);
    event_queue.flush();
    ASSERTop(tracker.free_counts[301], ==, 1);
    ASSERTop(pending_release_count(), ==, base_pending);
    ASSERTop(failed_registration_count(), ==, base_failed);

    // Case 2: callback fires synchronously AND register_cb then throws.
    CaptureList cap_throw;
    cap_throw.invoke_before_throw = true;
    schedule_delayed_release(fake_ptr(302), 256, 302, &tracker, &test_register_callback, &cap_throw);
    event_queue.flush();
    ASSERTop(tracker.free_counts[302], ==, 1);
    ASSERTop(pending_release_count(), ==, base_pending);
    ASSERTop(failed_registration_count(), ==, base_failed);
#endif
}

JIT_TEST(delay_free_drain_runs_even_if_event_queue_task_throws) {
#ifdef HAS_ACCELERATOR
    using namespace cuda_dual_local;
    event_queue.flush();
    const size_t base_pending = pending_release_count();

    TrackingDelayAllocator tracker;
    TrackerCleanupGuard cleanup_guard(&tracker);
    CaptureList cap;

    schedule_delayed_release(fake_ptr(401), 512, 401, &tracker, &test_register_callback, &cap);
    ASSERTop(cap.callbacks.size(), ==, size_t(1));
    cap.callbacks[0].fn(cap.callbacks[0].user_data);
    ASSERTop(completed_release_count(), ==, size_t(1));

    // Queue an unrelated throwing task alongside the armed drain hook:
    // flush() must still drain completed DelayFree releases before unwinding.
    event_queue.push(&throwing_event_queue_task);
    bool caught = false;
    try {
        event_queue.flush();
    } catch (const std::runtime_error&) {
        caught = true;
    }
    ASSERT(caught);
    ASSERTop(tracker.free_counts[401], ==, 1);
    ASSERTop(completed_release_count(), ==, size_t(0));
    ASSERTop(pending_release_count(), ==, base_pending);
#endif
}

} // namespace jittor
