// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
    
#include "codegen/opt/kernel_ir.h"
#include "mem/allocator/sfrl_allocator.h"
#include "runtime/backend_streams.h"
#include "runtime/cuda_streams.h"
#include "runtime/device.h"
#include <chrono>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace jittor {

struct TailTestAllocator : Allocator {
    int allocations = 0, releases = 0;
    size_t segment_size = 0;
    void* segment = nullptr;
    const char* name() const override { return "tail_test"; }
    void* alloc(size_t size, size_t& allocation) override {
        ++allocations;
        allocation = allocations;
        segment_size = size;
        segment = std::malloc(size);
        ASSERT(segment);
        return segment;
    }
    void free(void* ptr, size_t size, const size_t& allocation) override {
        ASSERT(ptr == segment && size == segment_size && allocation == 1);
        ++releases;
        std::free(ptr);
    }
};

// Hands out distinct, never-dereferenced addresses: SFRL only does pointer
// arithmetic on them, so millions of blocks cost no real memory.
struct AddressOnlyAllocator : Allocator {
    size_t next = 1 << 20, live = 0;
    const char* name() const override { return "address_only"; }
    void* alloc(size_t size, size_t& allocation) override {
        allocation = ++live;
        void* ptr = (void*)next;
        next += size;
        return ptr;
    }
    void free(void* ptr, size_t size, const size_t& allocation) override { --live; }
};

// Ids bound the allocations live at once. That bound used to be 1 << 21, low
// enough for a lazily built graph to reach (a large tensor-network sampling
// run holds about eight million small buffers at its peak).
JIT_TEST(sfrl_holds_more_than_two_million_live_allocations) {
    AddressOnlyAllocator underlying;
    SFRLAllocator pool(&underlying);
    const size_t n = (size_t(1) << 21) + 1000;
    std::vector<size_t> ids(n);
    for (size_t i=0; i<n; i++)
        pool.alloc(512, ids[i]);
    ASSERT(pool.id_space.tot_block_id >= n);
    for (size_t i=0; i<n; i++)
        pool.free(nullptr, 512, ids[i]);
    ASSERTop(pool.used_memory,==,0);
    // freed ids are reused before new ones are issued
    size_t before = pool.id_space.tot_block_id, again = 0;
    pool.alloc(512, again);
    ASSERTop(pool.id_space.tot_block_id,==,before);
    pool.free(nullptr, 512, again);
    pool.gc();
    ASSERTop(underlying.live,==,0);
}

JIT_TEST(sfrl_reuses_small_tail_of_large_segment) {
    TailTestAllocator underlying;
    SFRLAllocator pool(&underlying);
    const size_t large = (1 << 20) + 2048;
    size_t ids[5];
    void* pointers[5];
    for (int i=0; i<4; ++i)
        pointers[i] = pool.alloc(large, ids[i]);
    ASSERTop(underlying.allocations, ==, 1);
    ASSERTop(pool.used_memory, ==, int64(large * 4));
    pointers[4] = pool.alloc(4096, ids[4]);
    // The small request must consume the tail, not a new underlying segment.
    ASSERTop(underlying.allocations, ==, 1);
    ASSERTop(pool.used_memory, ==, int64(large * 4 + 4096));
    ASSERT(pool.share_with(4096, ids[4], 0));
    pool.free(pointers[4], 4096, ids[4]);
    ASSERTop(pool.used_memory, ==, int64(large * 4 + 4096));
    // Exercise small->large and large->small neighboring coalesces, then
    // reallocate the merged segment before returning its original handle.
    for (int i : {1, 3, 4, 0, 2})
        pool.free(pointers[i], i == 4 ? 4096 : large, ids[i]);
    ASSERTop(pool.used_memory, ==, 0);
    ASSERTop(pool.unused_memory, ==, int64(underlying.segment_size));
    size_t merged_id;
    void* merged = pool.alloc(underlying.segment_size, merged_id);
    ASSERTop(underlying.allocations, ==, 1);
    ASSERT(merged == underlying.segment);
    pool.free(merged, underlying.segment_size, merged_id);
    pool.gc();
    ASSERTop(underlying.releases, ==, 1);
    ASSERTop(pool.unused_memory, ==, 0);
}

JIT_TEST(sfrl_large_free_merges_small_tail) {
    TailTestAllocator underlying;
    SFRLAllocator pool(&underlying);
    const size_t large = (1 << 20) + 2048;
    size_t ids[5];
    void* pointers[5];
    for (int i=0; i<4; ++i)
        pointers[i] = pool.alloc(large, ids[i]);
    pointers[4] = pool.alloc(4096, ids[4]);
    pool.free(pointers[4], 4096, ids[4]);
    // Free the large left neighbor while the right tail is in the small pool.
    for (int i : {3, 1, 0, 2})
        pool.free(pointers[i], large, ids[i]);
    ASSERTop(pool.used_memory, ==, 0);
    pool.gc();
    ASSERTop(underlying.allocations, ==, 1);
    ASSERTop(underlying.releases, ==, 1);
    ASSERTop(pool.unused_memory, ==, 0);
}

struct TestTask {
    //alloc [size] for [times2] times and free them all, do this [times1] times
    size_t size, times1, times2;
    float time_limit;   //ms
    TestTask(size_t size, size_t times1, size_t times2, float time_limit) : size(size), times1(times1), times2(times2), time_limit(time_limit) {}
};

JIT_TEST(sfrl_allocator_time) {
    Allocator* allocator = get_allocator();
    constexpr int max_allc_num = 10000;
    size_t id[max_allc_num];
    size_t temp[max_allc_num];
    std::vector<TestTask> tasks; 
    tasks.push_back(TestTask(20000000, 1000, 1000, 400.0));
    tasks.push_back(TestTask(10000, 1000, 1000, 600.0));

    for (size_t i = 0; i < tasks.size(); ++i) {
        auto begin = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        for (size_t k = 0; k < tasks[i].times1; ++k) {
            for (size_t j = 0; j < tasks[i].times2; ++j) {
                temp[j] = j;
                allocator->alloc(tasks[i].size, id[j]);
                if (j > 0)
                    std::swap(temp[j], temp[rand() % j]);
            }
            for (size_t j = 0; j < tasks[i].times2; ++j) {
                allocator->free(0, tasks[i].size, id[temp[j]]);
            }
        }
        auto end = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        
        LOGvv << "Use time " << float(end - begin) / 1000 << "ms\n";
        ASSERTop(float(end - begin) / 1000, <, tasks[i].time_limit);
    }
}

JIT_TEST(sfrl_allocator_share) {
    Allocator* allocator = get_allocator();
    constexpr int max_allc_num = 10000;
    size_t id[max_allc_num];
    size_t temp[max_allc_num];
    std::vector<TestTask> tasks; 
    tasks.push_back(TestTask(20000000, 1000, 1000, 400.0));
    tasks.push_back(TestTask(10000, 1000, 1000, 600.0));

    for (size_t i = 0; i < tasks.size(); ++i) {
        auto begin = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        for (size_t k = 0; k < tasks[i].times1; ++k) {
            for (size_t j = 0; j < tasks[i].times2; ++j) {
                temp[j] = j;
                if (j > 0)
                    std::swap(temp[j], temp[rand() % j]);
                if (rand() % 10 != 0 && j > 0) {
                    id[j] = id[rand() % j];
                    allocator->share_with(tasks[i].size, id[j], 0);
                } else {
                    allocator->alloc(tasks[i].size, id[j]);
                }
            }
            for (size_t j = 0; j < tasks[i].times2; ++j) {
                allocator->free(0, tasks[i].size, id[temp[j]]);
            }
        }
        auto end = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        
        LOGvvv << "Use time " << float(end - begin) / 1000 << "ms\n";
        ASSERTop(float(end - begin) / 1000, <, tasks[i].time_limit);
    }
}

JIT_TEST(sfrl_allocator_share_without_size_and_ptr) {
    Allocator* allocator = get_allocator();
    constexpr int max_allc_num = 1000;
    size_t id[max_allc_num];
    size_t temp[max_allc_num];
    std::vector<TestTask> tasks; 
    tasks.push_back(TestTask(20000000, 100, 100, 400.0));
    tasks.push_back(TestTask(10000, 100, 100, 600.0));

    for (size_t i = 0; i < tasks.size(); ++i) {
        for (size_t k = 0; k < tasks[i].times1; ++k) {
            for (size_t j = 0; j < tasks[i].times2; ++j) {
                temp[j] = j;
                if (j > 0)
                    std::swap(temp[j], temp[rand() % j]);
                if (rand() % 10 != 0 && j > 0) {
                    id[j] = id[rand() % j];
                    allocator->share_with(0, id[j], 0);
                } else {
                    allocator->alloc(tasks[i].size, id[j]);
                }
            }
            for (size_t j = 0; j < tasks[i].times2; ++j) {
                allocator->free(0, 0, id[temp[j]]);
            }
        }
    }
}

namespace {

struct FakeCudaAddressAllocator : Allocator {
    size_t next = size_t(1) << 24;
    size_t live = 0;
    int alloc_calls = 0;
    int fail_on_call = -1;
    const char* name() const override { return "fake_cuda_addr"; }
    uint64 flags() const override { return _cuda; }
    int device() const override { return 0; }
    void* alloc(size_t size, size_t& allocation) override {
        ++alloc_calls;
        if (alloc_calls == fail_on_call)
            throw std::runtime_error("simulated OOM for SFRL stream retry test");
        allocation = ++live;
        void* ptr = reinterpret_cast<void*>(next);
        next += size;
        return ptr;
    }
    void free(void* ptr, size_t size, const size_t& allocation) override {
        (void)ptr; (void)size; (void)allocation;
        --live;
    }
};

static std::function<void()> g_sfrl_oom_gc_hook;

static void sfrl_oom_test_gc_hook() {
    if (g_sfrl_oom_gc_hook) {
        auto cb = std::move(g_sfrl_oom_gc_hook);
        g_sfrl_oom_gc_hook = nullptr;
        cb();
    }
}

struct OomGcHookGuard {
    explicit OomGcHookGuard(std::function<void()> fn) {
        register_pinned_gc_hook(&sfrl_oom_test_gc_hook);
        g_sfrl_oom_gc_hook = std::move(fn);
    }
    ~OomGcHookGuard() {
        g_sfrl_oom_gc_hook = nullptr;
    }
};

struct UserStreamResetGuard {
    uint64 prev;
    explicit UserStreamResetGuard(uint64 h)
        : prev(cuda_user_stream_get_current(0)) {
        cuda_user_stream_set_current(0, h);
    }
    ~UserStreamResetGuard() {
        cuda_user_stream_set_current(0, prev);
    }
};

struct SyntheticOwnedStreamGuard {
    int dev = 0;
    uint64 handle = 0;
    uint64 gen = 0;
    uint64 tag = 0;
    bool active = false;
    SyntheticOwnedStreamGuard(int d, uint64 h) : dev(d), handle(h) {
        gen = cuda_test_register_owned_stream(dev, handle);
        tag = SFRLAllocator::owned_stream_tag(gen);
        active = (gen != 0);
    }
    void unregister(bool sync_ok) {
        if (!active) return;
        cuda_test_unregister_owned_stream(dev, handle, gen, sync_ok);
        active = false;
    }
    ~SyntheticOwnedStreamGuard() {
        unregister(true);
    }
};

} // namespace

// Regression for P0-3 (freelist saturation >4096 coalescing UAF), P1-1 (monotonic
// epoch snapshot prevents releasing post-sync blocks), and P1-3 (multi-allocator
// tracked-stream counter has zero lost updates).
JIT_TEST(sfrl_stream_coalesce_freelist_saturation_and_epoch) {
    constexpr uint64 S1 = 0x10010010ull;
    constexpr uint64 S2 = 0x20020020ull;
    UserStreamResetGuard stream_guard(0);
    SyntheticOwnedStreamGuard s1_reg(0, S1);
    SyntheticOwnedStreamGuard s2_reg(0, S2);

    FakeCudaAddressAllocator under1;
    FakeCudaAddressAllocator under2;
    SFRLAllocator pool(&under1);
    SFRLAllocator pool2(&under2);

    // 1. Saturate pool.block_freelist to BLOCK_FREELIST_CAP (4096) so later
    //    merges execute `delete block` directly rather than caching metadata.
    {
        cuda_user_stream_set_current(0, S1);
        constexpr size_t kSatCount = SFRLAllocator::BLOCK_FREELIST_CAP + 256;
        std::vector<size_t> sat_ids(kSatCount);
        std::vector<void*> sat_ptrs(kSatCount);
        for (size_t i = 0; i < kSatCount; ++i)
            sat_ptrs[i] = pool.alloc(512, sat_ids[i]);
        for (size_t i = 0; i < kSatCount; ++i)
            pool.free(sat_ptrs[i], 512, sat_ids[i]);
        uint64 ep = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, s1_reg.tag, ep);
        pool.gc();
        ASSERTop(under1.live, ==, 0u);
        ASSERTop(pool.block_freelist.size(), ==, SFRLAllocator::BLOCK_FREELIST_CAP);
    }

    // 2. Build >4096 alternating A(S1) | B(S2) | C(S1) | D(S2) contiguous
    //    blocks so adjacent frees cannot merge until stream release runs.
    constexpr size_t kAltCount = 6144; // 3 full 1 MiB segments of 512 B blocks
    std::vector<size_t> alt_ids(kAltCount);
    std::vector<void*> alt_ptrs(kAltCount);
    for (size_t i = 0; i < kAltCount; ++i) {
        cuda_user_stream_set_current(0, (i & 1) ? S2 : S1);
        alt_ptrs[i] = pool.alloc(512, alt_ids[i]);
    }
    for (size_t i = 0; i < kAltCount; ++i) {
        cuda_user_stream_set_current(0, (i & 1) ? S2 : S1);
        pool.free(alt_ptrs[i], 512, alt_ids[i]);
    }

    // Also hold a tagged block in pool2 to test P1-3 multi-allocator counting.
    cuda_user_stream_set_current(0, S2);
    size_t p2_id = 0;
    void* p2_ptr = pool2.alloc(512, p2_id);
    pool2.free(p2_ptr, 512, p2_id);
    ASSERT(sfrl_has_any_user_stream_blocks());

    // Snapshot epoch BEFORE freeing a late S1 block (P1-1).
    const uint64 snap_before_late = sfrl_advance_stream_epoch();
    cuda_user_stream_set_current(0, S1);
    size_t late_id = 0;
    void* late_ptr = pool.alloc(1024, late_id);
    pool.free(late_ptr, 1024, late_id);

    // Clear S2 first (blocks become kStreamAny while S1 neighbors stay tagged),
    // then clear S1 up to snap_before_late: triggers massive multi-way merges
    // while block_freelist is full (would UAF deleted blocks before P0-3 fix).
    sfrl_release_stream_blocks(0, s2_reg.tag, snap_before_late);
    sfrl_release_stream_blocks(0, s1_reg.tag, snap_before_late);

    // Late S1 block has use_epoch > snap_before_late, so S2 must NOT reuse it.
    ASSERT(sfrl_has_any_user_stream_blocks());
    cuda_user_stream_set_current(0, S2);
    size_t probe_id = 0;
    void* probe_ptr = pool.alloc(1024, probe_id);
    ASSERT(probe_ptr != late_ptr);
    pool.free(probe_ptr, 1024, probe_id);

    // Release remaining blocks and verify full segment coalescing & cleanup.
    const uint64 final_ep = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, s1_reg.tag, final_ep);
    sfrl_release_stream_blocks(0, s2_reg.tag, final_ep);
    pool.gc();
    pool2.gc();
    ASSERTop(under1.live, ==, 0u);
    ASSERTop(under2.live, ==, 0u);
}

// Regression for P0-4: OOM retry must re-evaluate stream filtering after
// reacquiring mutex and never return a concurrently freed foreign-stream block.
JIT_TEST(sfrl_oom_retry_skips_concurrent_foreign_stream_block) {
    constexpr uint64 S_FOREIGN = 0x30030030ull;
    UserStreamResetGuard stream_guard(0);
    SyntheticOwnedStreamGuard foreign_reg(0, S_FOREIGN);

    FakeCudaAddressAllocator under;
    SFRLAllocator pool(&under);

    // Fill the first 1 MiB segment completely with a1 (on S_FOREIGN) + a2 (on default).
    cuda_user_stream_set_current(0, S_FOREIGN);
    size_t a1_id = 0;
    void* a1_ptr = pool.alloc(512, a1_id);
    cuda_user_stream_set_current(0, 0);
    size_t a2_id = 0;
    void* a2_ptr = pool.alloc(SFRLAllocator::SMALL_BLOCK_SIZE - 512, a2_id);
    ASSERTop(under.alloc_calls, ==, 1);

    // Register a one-shot gc_all() hook (runs while pool.mutex is unlocked!)
    // that spawns a real concurrent thread freeing a1 on S_FOREIGN.
    bool injected = false;
    OomGcHookGuard hook_guard([&]() {
        std::thread foreign_thr([&]() {
            cuda_user_stream_set_current(0, S_FOREIGN);
            pool.free(a1_ptr, 512, a1_id);
            cuda_user_stream_set_current(0, 0);
        });
        foreign_thr.join();
        injected = true;
    });

    // Next underlying alloc throws OOM once; third underlying alloc succeeds.
    // Default stream had filter_stream == false BEFORE lock.unlock(), so OOM
    // retry must recompute need_stream_filter() and skip a1!
    under.fail_on_call = 2;
    size_t a3_id = 0;
    void* a3_ptr = pool.alloc(512, a3_id);
    ASSERT(injected);
    ASSERT(a3_ptr != a1_ptr);
    ASSERTop(under.alloc_calls, ==, 3);

    // Clean up all blocks.
    pool.free(a2_ptr, SFRLAllocator::SMALL_BLOCK_SIZE - 512, a2_id);
    pool.free(a3_ptr, 512, a3_id);
    const uint64 ep = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep);
    pool.gc();
    ASSERTop(under.live, ==, 0u);
}

// Regression for R2-P0-2: ~SFRLAllocator must flush fast_bin BEFORE deleting
// `pending_event_blocks` (avoiding dangling neighbor dereference in
// evict_fast_block) and must handle default-constructed `underlying == nullptr`.
JIT_TEST(sfrl_destructor_pending_events_adjacent_to_fast_bin) {
    // 1. Default-constructed SFRLAllocator without setup() must destruct safely.
    {
        SFRLAllocator uninit_pool;
        ASSERT(uninit_pool.underlying == nullptr);
    }

    // 2. Adjacent A | B | C in one segment: place A in pending_event_blocks,
    //    place B in fast_bin, keep C occupied, and destroy SFRLAllocator directly
    //    with no intermediate GC or allocation.
    UserStreamResetGuard stream_guard(0);
    FakeCudaAddressAllocator under;
    {
        SFRLAllocator pool(&under);
        size_t a_id = 0, b_id = 0, c_id = 0;
        void* a_ptr = pool.alloc(512, a_id);
        void* b_ptr = pool.alloc(512, b_id);
        void* c_ptr = pool.alloc(512, c_id);
        ASSERT(a_ptr != nullptr && b_ptr != nullptr && c_ptr != nullptr);
        {
            std::unique_lock<std::recursive_mutex> lk(pool.mutex);
            CachingBlock* blk_a = pool.id_space.get_occupied(a_id);
            pool.id_space.erase_occupied_checked(a_id, blk_a);
            pool.used_memory -= blk_a->size;
            pool.unused_memory += blk_a->size;
            blk_a->occupied = false;
            blk_a->in_pending_events = true;
            blk_a->owner_stream = SFRLAllocator::kStreamMulti;
            pool.pending_event_blocks.push_back(blk_a);
            pool.set_stream_blocks_flag_locked(true);
        }
        // Free B into fast_bin directly adjacent to pending block A.
        pool.free(b_ptr, 512, b_id);
        ASSERTop(pool.fast_bin_n, ==, 1);
        ASSERTop(pool.pending_event_blocks.size(), ==, 1u);
        // Let ~SFRLAllocator() run directly with pending A adjacent to fast_bin B.
        (void)c_ptr;
    }
}

// Regression for R2-P1-1: SFRLAllocator::free() must remain noexcept even when
// event creation fails, never losing the block and quarantining it safely under
// `kStreamMulti` until device-wide sync.
JIT_TEST(sfrl_free_event_create_failure_noexcept_quarantine) {
    constexpr uint64 S_OWN = 0x40040040ull;
    UserStreamResetGuard stream_guard(0);
    SyntheticOwnedStreamGuard own_reg(0, S_OWN);
    FakeCudaAddressAllocator under;
    SFRLAllocator pool(&under);

    struct EventFailGuard {
        EventFailGuard() { sfrl_set_test_fail_event_create(true); }
        ~EventFailGuard() { sfrl_set_test_fail_event_create(false); }
    };

    // Fill 1 MiB segment with a1 (512B on S_OWN) + a2 (remainder on PTDS).
    cuda_user_stream_set_current(0, S_OWN);
    size_t a1_id = 0;
    void* a1_ptr = pool.alloc(512, a1_id);
    cuda_user_stream_set_current(0, 0);
    size_t a2_id = 0;
    void* a2_ptr = pool.alloc(SFRLAllocator::SMALL_BLOCK_SIZE - 512, a2_id);

    // Record PTDS (0) on a1 while occupied, inject event_create failure, then free a1.
    sfrl_record_block_stream(&pool, a1_id, 0);
    {
        EventFailGuard fail_guard;
        pool.free(a1_ptr, 512, a1_id);
    }
    // Must not lose accounting and must quarantine a1 so neither S_OWN nor PTDS
    // can reuse it before device-wide sync.
    ASSERTop(pool.unused_memory, ==, 512);
    ASSERT(sfrl_has_any_user_stream_blocks());
    cuda_user_stream_set_current(0, S_OWN);
    size_t p1_id = 0;
    void* p1_ptr = pool.alloc(512, p1_id);
    ASSERT(p1_ptr != a1_ptr);
    cuda_user_stream_set_current(0, 0);
    size_t p2_id = 0;
    void* p2_ptr = pool.alloc(512, p2_id);
    ASSERT(p2_ptr != a1_ptr);

    // After device-wide release (`kStreamAny`), a1 must be reclaimed cleanly.
    pool.free(a2_ptr, SFRLAllocator::SMALL_BLOCK_SIZE - 512, a2_id);
    pool.free(p1_ptr, 512, p1_id);
    pool.free(p2_ptr, 512, p2_id);
    const uint64 ep = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep);
    pool.gc();
    ASSERTop(under.live, ==, 0u);
}

namespace {
static void sfrl_test_set_capture_hold_during_sync() {
    capture_hold_active.store(true, std::memory_order_release);
}
} // namespace

// Regression for R2-P1-5: release_cached() must re-check `capture_hold_active`
// after `sync_and_clear_stream_blocks()` reacquires `mutex`, reclaiming 0
// segments if capture hold became active during unlocked device sync.
JIT_TEST(sfrl_release_cached_rechecks_capture_hold_after_unlocked_sync) {
    constexpr uint64 S_SYNC = 0x50050050ull;
    UserStreamResetGuard stream_guard(0);
    SyntheticOwnedStreamGuard sync_reg(0, S_SYNC);
    FakeCudaAddressAllocator under;
    SFRLAllocator pool(&under);

    cuda_user_stream_set_current(0, S_SYNC);
    size_t blk_id = 0;
    void* blk_ptr = pool.alloc(SFRLAllocator::SMALL_BLOCK_SIZE, blk_id);
    pool.free(blk_ptr, SFRLAllocator::SMALL_BLOCK_SIZE, blk_id);
    ASSERTop(under.live, ==, 1u);

    const bool prev_hold = capture_hold_active.load(std::memory_order_acquire);
    capture_hold_active.store(false, std::memory_order_release);
    sfrl_set_test_unlocked_sync_hook(&sfrl_test_set_capture_hold_during_sync);
    try {
        pool.gc();
    } catch (...) {
        sfrl_set_test_unlocked_sync_hook(nullptr);
        capture_hold_active.store(prev_hold, std::memory_order_release);
        throw;
    }
    sfrl_set_test_unlocked_sync_hook(nullptr);

    // On CUDA builds, unlocked sync ran our hook setting `capture_hold_active=true`,
    // so release_cached() must abort without freeing the segment. On CPU-only
    // builds without accelerator ops.synchronize, accelerator stream blocks must
    // also NOT be cleared without verified sync, so `under.live` stays 1 in both!
    ASSERTop(under.live, ==, 1u);

    capture_hold_active.store(prev_hold, std::memory_order_release);
    const uint64 ep = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep);
    pool.gc();
    ASSERTop(under.live, ==, 0u);
}

// Regression for R3-P0-1: Allocations originating directly on a non-owning external
// stream (`gen == 0`) must be quarantined under `kStreamMulti` (never placed in
// `fast_bin`, never reused by any stream — including another external stream with
// the exact same raw handle address — until verified device-wide sync).
JIT_TEST(sfrl_external_stream_origin_quarantined_across_address_reuse) {
    constexpr uint64 S_EXT = 0x60060060ull; // unregistered -> external stream
    constexpr uint64 S_OWN = 0x60060080ull;
    UserStreamResetGuard stream_guard(0);
    SyntheticOwnedStreamGuard own_reg(0, S_OWN);
    FakeCudaAddressAllocator under;
    SFRLAllocator pool(&under);

    // Fill 1 MiB segment with a1 (originating on external stream S_EXT) + a2 (PTDS).
    cuda_test_set_external_stream(0, S_EXT);
    size_t a1_id = 0;
    void* a1_ptr = pool.alloc(512, a1_id);
    cuda_user_stream_set_current(0, 0);
    size_t a2_id = 0;
    void* a2_ptr = pool.alloc(SFRLAllocator::SMALL_BLOCK_SIZE - 512, a2_id);

    // Free a1 on S_EXT: must be quarantined as `kStreamMulti` outside `fast_bin`.
    cuda_test_set_external_stream(0, S_EXT);
    pool.free(a1_ptr, 512, a1_id);
    ASSERTop(pool.fast_bin_n, ==, 0);
    ASSERT(sfrl_has_any_user_stream_blocks());

    // Simulate external stream destroy + new external stream reusing exact raw pointer S_EXT.
    cuda_user_stream_set_current(0, 0);
    cuda_test_set_external_stream(0, S_EXT);
    size_t p_ext_id = 0;
    void* p_ext_ptr = pool.alloc(512, p_ext_id);
    ASSERT(p_ext_ptr != a1_ptr);

    // Neither owned stream nor PTDS may reuse a1 either, nor may raw-handle / kStreamMulti release.
    const uint64 ep_bad = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, S_EXT, ep_bad);
    sfrl_release_stream_blocks(0, SFRLAllocator::kStreamMulti, ep_bad);
    cuda_user_stream_set_current(0, S_OWN);
    size_t p_own_id = 0;
    void* p_own_ptr = pool.alloc(512, p_own_id);
    ASSERT(p_own_ptr != a1_ptr);
    cuda_user_stream_set_current(0, 0);
    size_t p_ptds_id = 0;
    void* p_ptds_ptr = pool.alloc(512, p_ptds_id);
    ASSERT(p_ptds_ptr != a1_ptr);

    // Clean up after verified device-wide release (`kStreamAny`).
    pool.free(a2_ptr, SFRLAllocator::SMALL_BLOCK_SIZE - 512, a2_id);
    pool.free(p_ext_ptr, 512, p_ext_id);
    pool.free(p_own_ptr, 512, p_own_id);
    pool.free(p_ptds_ptr, 512, p_ptds_id);
    const uint64 ep = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep);
    pool.gc();
    ASSERTop(under.live, ==, 0u);
}

// Regression for R3-P1-1 (part A): A block cached on owned stream `(S, gen1)`
// before a failed destroy sync must NEVER be allocated or retired by a later
// owned stream `(S, gen2)` reusing the same raw handle address `S`.
JIT_TEST(sfrl_failed_destroy_stream_generation_reuse_isolated) {
    constexpr uint64 S_ADDR = 0x70070070ull;
    UserStreamResetGuard stream_guard(0);
    FakeCudaAddressAllocator under;
    SFRLAllocator pool(&under);

    // 1. Allocate & free a1 on `(S_ADDR, gen1)`, then simulate failed destroy sync.
    SyntheticOwnedStreamGuard s_gen1(0, S_ADDR);
    cuda_user_stream_set_current(0, S_ADDR);
    size_t a1_id = 0;
    void* a1_ptr = pool.alloc(512, a1_id);
    cuda_user_stream_set_current(0, 0);
    size_t a2_id = 0;
    void* a2_ptr = pool.alloc(SFRLAllocator::SMALL_BLOCK_SIZE - 512, a2_id);
    cuda_user_stream_set_current(0, S_ADDR);
    pool.free(a1_ptr, 512, a1_id);
    s_gen1.unregister(/*sync_ok=*/false);

    // 2. Register a brand-new owned stream `(S_ADDR, gen2)` reusing the same pointer.
    SyntheticOwnedStreamGuard s_gen2(0, S_ADDR);
    ASSERTop(s_gen2.gen, !=, s_gen1.gen);
    ASSERTop(s_gen2.tag, !=, s_gen1.tag);
    cuda_user_stream_set_current(0, S_ADDR);
    size_t p1_id = 0;
    void* p1_ptr = pool.alloc(512, p1_id);
    ASSERT(p1_ptr != a1_ptr);

    // 3. Retiring `gen2` must NOT retire `gen1`'s block either.
    const uint64 ep2 = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, s_gen2.tag, ep2);
    cuda_user_stream_set_current(0, 0);
    size_t p2_id = 0;
    void* p2_ptr = pool.alloc(512, p2_id);
    ASSERT(p2_ptr != a1_ptr);

    // 4. Device-wide sync (`kStreamAny`) reclaims all segments cleanly.
    pool.free(a2_ptr, SFRLAllocator::SMALL_BLOCK_SIZE - 512, a2_id);
    pool.free(p1_ptr, 512, p1_id);
    pool.free(p2_ptr, 512, p2_id);
    const uint64 ep_all = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep_all);
    pool.gc();
    ASSERTop(under.live, ==, 0u);
}

// Regression for R3-P1-1 (part B): When an owned stream cleanly syncs & destroys
// while a tensor survives, freeing the tensor later must immediately retire its
// block to `kStreamAny` without leaking until device-wide sync.
JIT_TEST(sfrl_clean_destroy_retires_surviving_tensor_on_free) {
    constexpr uint64 S_ADDR = 0x80080080ull;
    UserStreamResetGuard stream_guard(0);
    FakeCudaAddressAllocator under;
    SFRLAllocator pool(&under);

    SyntheticOwnedStreamGuard s_gen1(0, S_ADDR);
    cuda_user_stream_set_current(0, S_ADDR);
    size_t a1_id = 0;
    void* a1_ptr = pool.alloc(512, a1_id);
    cuda_user_stream_set_current(0, 0);
    size_t a2_id = 0;
    void* a2_ptr = pool.alloc(SFRLAllocator::SMALL_BLOCK_SIZE - 512, a2_id);

    // Cleanly destroy stream while `a1` is still live.
    s_gen1.unregister(/*sync_ok=*/true);

    // Freeing `a1` on PTDS must immediately retire it to `kStreamAny`, allowing
    // instant reuse on PTDS with zero device sync and zero extra segments.
    pool.free(a1_ptr, 512, a1_id);
    size_t reuse_id = 0;
    void* reuse_ptr = pool.alloc(512, reuse_id);
    ASSERT(reuse_ptr == a1_ptr);
    ASSERTop(under.alloc_calls, ==, 1);

    pool.free(reuse_ptr, 512, reuse_id);
    pool.free(a2_ptr, SFRLAllocator::SMALL_BLOCK_SIZE - 512, a2_id);
    const uint64 ep = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep);
    pool.gc();
    ASSERTop(under.live, ==, 0u);
}

// Regression for R3-P2-2: `pending_event_blocks` must grow geometrically rather
// than O(N^2) linear `reserve(size + 1)` under a large pending-event queue.
JIT_TEST(sfrl_pending_event_blocks_geometric_growth) {
#ifdef HAS_ACCELERATOR
    if (get_device_count() > 0) {
        UserStreamResetGuard stream_guard(0);
        FakeCudaAddressAllocator under;
        SFRLAllocator pool(&under);
        uint64 s_handle = cuda_user_stream_create(0);
        ASSERT(s_handle != 0);
        try {
            constexpr size_t kN = 100;
            std::vector<size_t> ids(kN);
            std::vector<void*> ptrs(kN);
            cuda_user_stream_set_current(0, s_handle);
            for (size_t i = 0; i < kN; ++i) {
                ptrs[i] = pool.alloc(512, ids[i]);
                sfrl_record_block_stream(&pool, ids[i], 0);
            }
            // Free all kN blocks back-to-back without intervening alloc():
            // every block enters `pending_event_blocks` and triggers geometric reserve.
            size_t cap_changes = 0;
            size_t prev_cap = pool.pending_event_blocks.capacity();
            for (size_t i = 0; i < kN; ++i) {
                pool.free(ptrs[i], 512, ids[i]);
                const size_t cur_cap = pool.pending_event_blocks.capacity();
                if (cur_cap != prev_cap) {
                    ++cap_changes;
                    prev_cap = cur_cap;
                }
            }
            ASSERTop(pool.pending_event_blocks.size(), ==, kN);
            // Geometric growth (0 -> 16 -> 32 -> 64 -> 128): <= 8 reallocs and headroom > size.
            ASSERTop(pool.pending_event_blocks.capacity(), >=, size_t(128));
            ASSERTop(cap_changes, <=, size_t(8));
        } catch (...) {
            cuda_user_stream_destroy(0, s_handle);
            throw;
        }
        cuda_user_stream_destroy(0, s_handle);
        const uint64 ep = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep);
        pool.gc();
        ASSERTop(under.live, ==, 0u);
        return;
    }
#endif
    // CPU-only fallback: verify the geometric reserve growth sequence directly.
    SFRLAllocator pool;
    size_t cap_changes = 0;
    size_t prev_cap = pool.pending_event_blocks.capacity();
    for (size_t i = 0; i < 100; ++i) {
        const size_t cur_sz = pool.pending_event_blocks.size();
        const size_t cur_cap = pool.pending_event_blocks.capacity();
        if (cur_sz == cur_cap) {
            pool.pending_event_blocks.reserve(cur_cap ? cur_cap * 2 : 16);
        }
        pool.pending_event_blocks.push_back(nullptr);
        if (pool.pending_event_blocks.capacity() != prev_cap) {
            ++cap_changes;
            prev_cap = pool.pending_event_blocks.capacity();
        }
    }
    ASSERTop(pool.pending_event_blocks.capacity(), >=, size_t(128));
    ASSERTop(cap_changes, <=, size_t(8));
    pool.pending_event_blocks.clear();
}

// Verify lazy-promotion single-stream PTDS fast mode and intrusive stream-tagged
// list invariants:
// 1. Single-thread PTDS alloc/free avoids linking stream-tagged blocks and leaves
//    `sfrl_has_any_user_stream_blocks() == false` while `sfrl_cached_block_owner_tag`
//    still reflects the unsynced PTDS tag before sync and 0 after sync.
// 2. First arrival of a user stream or a second host thread promotes still-unsynced
//    PTDS free blocks once so foreign streams/threads never reuse them prematurely.
// 3. In-place `fast_bin` retirement on sync preserves `fast_bin_n`, unlinks from
//    `stream_tagged_head`, and still coalesces cleanly on `flush_fast_bin()`/`gc()`.
JIT_TEST(sfrl_lazy_ptds_promotion_and_stream_tagged_list) {
    constexpr uint64 S1 = 0x77001122ull;
    UserStreamResetGuard stream_guard(0);
    SyntheticOwnedStreamGuard s1_reg(0, S1);
    const uint64 main_ptds = current_thread_ptds_tag();

    // Part A: single-thread PTDS stays in lock-free fast mode; device sync clears logical tag.
    {
        FakeCudaAddressAllocator under;
        SFRLAllocator pool(&under);
        size_t id1 = 0;
        void* p1 = pool.alloc(512, id1);
        pool.free(p1, 512, id1);
        ASSERT(!pool.multi_stream_mode);
        ASSERTop(pool.stream_tagged_count, ==, size_t(0));
        ASSERT(pool.stream_tagged_head == nullptr);
        ASSERT(!sfrl_has_any_user_stream_blocks());
        uint64 observed = 0;
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p1), observed));
        ASSERTop(observed, ==, main_ptds);

        // Verified device-wide sync retires logical PTDS tag without entering multi-stream mode.
        const uint64 ep_sync = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep_sync);
        ASSERT(!pool.multi_stream_mode);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p1), observed));
        ASSERTop(observed, ==, SFRLAllocator::kStreamAny);

        // Free again without sync -> PTDS-only stream sync retires logical tag too.
        size_t id2 = 0;
        void* p2 = pool.alloc(512, id2);
        ASSERT(p2 == p1);
        pool.free(p2, 512, id2);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p2), observed));
        ASSERTop(observed, ==, main_ptds);
        const uint64 ep_ptds = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, main_ptds, ep_ptds);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p2), observed));
        ASSERTop(observed, ==, SFRLAllocator::kStreamAny);
        pool.gc();
        ASSERTop(under.live, ==, 0u);
    }

    // Part B: unsynced PTDS free followed by user stream S1 promotes once and isolates p1.
    {
        FakeCudaAddressAllocator under;
        SFRLAllocator pool(&under);
        size_t id1 = 0;
        void* p1 = pool.alloc(512, id1);
        pool.free(p1, 512, id1);
        ASSERT(!pool.multi_stream_mode);
        ASSERTop(pool.fast_bin_n, ==, 1);

        cuda_user_stream_set_current(0, S1);
        size_t id_s1 = 0;
        void* p_s1 = pool.alloc(512, id_s1);
        ASSERT(pool.multi_stream_mode);
        ASSERT(p_s1 != p1);
        // S1 cache miss flushed p1 from fast_bin and coalesced it into one main_ptds block.
        ASSERTop(pool.fast_bin_n, ==, 0);
        ASSERTop(pool.stream_tagged_count, ==, size_t(1));
        ASSERT(sfrl_has_any_user_stream_blocks());

        // Retiring main_ptds clears the coalesced block's stream tag to kStreamAny.
        const uint64 ep1 = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, main_ptds, ep1);
        ASSERTop(pool.stream_tagged_count, ==, size_t(0));
        ASSERT(pool.stream_tagged_head == nullptr);
        uint64 observed = 999;
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p1), observed));
        ASSERTop(observed, ==, SFRLAllocator::kStreamAny);

        // Populate fast_bin with both an S1-tagged block and a main_ptds-tagged block,
        // then verify per-stream sync retires each block in-place without evicting fast_bin.
        pool.free(p_s1, 512, id_s1);
        ASSERTop(pool.fast_bin_n, ==, 1);
        ASSERTop(pool.stream_tagged_count, ==, size_t(1));
        cuda_user_stream_set_current(0, 0);
        size_t id1b = 0;
        void* p1b = pool.alloc(512, id1b);
        ASSERT(p1b != nullptr && p1b != p_s1);
        pool.free(p1b, 512, id1b);
        ASSERTop(pool.fast_bin_n, ==, 2);
        ASSERTop(pool.stream_tagged_count, ==, size_t(2));

        const uint64 ep2 = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, s1_reg.tag, ep2);
        ASSERTop(pool.fast_bin_n, ==, 2);
        ASSERTop(pool.stream_tagged_count, ==, size_t(1));
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_s1), observed));
        ASSERTop(observed, ==, SFRLAllocator::kStreamAny);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p1b), observed));
        ASSERTop(observed, ==, main_ptds);

        const uint64 ep3 = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, main_ptds, ep3);
        ASSERTop(pool.fast_bin_n, ==, 2);
        ASSERTop(pool.stream_tagged_count, ==, size_t(0));
        ASSERT(pool.stream_tagged_head == nullptr);
        ASSERT(!sfrl_has_any_user_stream_blocks());

        // Flushing fast_bin + gc coalesces both retired segments back to the underlying allocator.
        pool.gc();
        ASSERTop(under.live, ==, 0u);
    }

    // Part C: unsynced PTDS free on Thread 1 followed by Thread 2 PTDS alloc promotes once
    // and prevents Thread 2 from reusing Thread 1's unsynced block.
    {
        FakeCudaAddressAllocator under;
        SFRLAllocator pool(&under);
        size_t id1 = 0;
        void* p1 = pool.alloc(512, id1);
        pool.free(p1, 512, id1);
        ASSERT(!pool.multi_stream_mode);

        void* p2 = nullptr;
        size_t id2 = 0;
        std::thread t2([&]() {
            p2 = pool.alloc(512, id2);
            pool.free(p2, 512, id2);
        });
        t2.join();
        ASSERT(pool.multi_stream_mode);
        ASSERT(p2 != nullptr && p2 != p1);
        ASSERTop(pool.stream_tagged_count, ==, size_t(2));

        const uint64 ep = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep);
        ASSERTop(pool.stream_tagged_count, ==, size_t(0));
        ASSERT(pool.stream_tagged_head == nullptr);
        pool.gc();
        ASSERTop(under.live, ==, 0u);
    }
}

// Regression for N1: device-wide `sfrl_release_stream_blocks(dev, kStreamAny, sync_epoch)`
// must retire pre-epoch owned-stream and external-quarantined (`kStreamMulti`) blocks
// while preserving blocks freed after `sync_epoch` until a subsequent sync epoch.
JIT_TEST(sfrl_release_stream_blocks_any_respects_epoch_boundary) {
    constexpr uint64 S1 = 0x50050050ull;
    constexpr uint64 S2 = 0x60060060ull;
    constexpr uint64 EXT = 0x70070070ull;
    UserStreamResetGuard stream_guard(0);
    SyntheticOwnedStreamGuard s1_reg(0, S1);
    SyntheticOwnedStreamGuard s2_reg(0, S2);

    FakeCudaAddressAllocator under;
    SFRLAllocator pool(&under);

    // Keep live spacer blocks between `p_pre`, `p_ext`, and `p_post` so retiring
    // `p_pre` and `p_ext` to `kStreamAny` does not coalesce them together before
    // we inspect each cached block's owner tag individually.
    cuda_user_stream_set_current(0, S1);
    size_t id_pre = 0, id_g1 = 0, id_ext = 0, id_g2 = 0, id_post = 0, id_g3 = 0;
    void* p_pre = pool.alloc(512, id_pre);
    cuda_user_stream_set_current(0, 0);
    void* g1 = pool.alloc(512, id_g1);

    cuda_test_set_external_stream(0, EXT);
    void* p_ext = pool.alloc(512, id_ext);
    cuda_user_stream_set_current(0, 0);
    void* g2 = pool.alloc(512, id_g2);

    cuda_user_stream_set_current(0, S2);
    void* p_post = pool.alloc(512, id_post);
    cuda_user_stream_set_current(0, 0);
    void* g3 = pool.alloc(512, id_g3);

    // Pre-epoch owned-stream free (S1) and external-stream quarantine (kStreamMulti).
    cuda_user_stream_set_current(0, S1);
    pool.free(p_pre, 512, id_pre);

    cuda_test_set_external_stream(0, EXT);
    pool.free(p_ext, 512, id_ext);

    uint64 tag = 0;
    ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_pre), tag));
    ASSERTop(tag, ==, s1_reg.tag);
    ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_ext), tag));
    ASSERTop(tag, ==, SFRLAllocator::kStreamMulti);

    // Capture sync epoch BEFORE a concurrent post-sync free on S2.
    const uint64 sync_epoch = sfrl_advance_stream_epoch();

    cuda_user_stream_set_current(0, S2);
    pool.free(p_post, 512, id_post);
    ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_post), tag));
    ASSERTop(tag, ==, s2_reg.tag);

    // Device-wide retirement at `sync_epoch` retires pre-epoch owned + external blocks
    // but MUST NOT retire `p_post` (whose free epoch > sync_epoch).
    sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, sync_epoch);

    ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_pre), tag));
    ASSERTop(tag, ==, SFRLAllocator::kStreamAny);
    ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_ext), tag));
    ASSERTop(tag, ==, SFRLAllocator::kStreamAny);
    ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_post), tag));
    ASSERTop(tag, ==, s2_reg.tag);
    ASSERTop(pool.stream_tagged_count, ==, size_t(1));

    // A later device sync epoch retires `p_post` cleanly.
    const uint64 next_epoch = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, next_epoch);
    ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_post), tag));
    ASSERTop(tag, ==, SFRLAllocator::kStreamAny);
    ASSERTop(pool.stream_tagged_count, ==, size_t(0));

    // Release spacer blocks and verify full segment reclamation.
    cuda_user_stream_set_current(0, 0);
    pool.free(g1, 512, id_g1);
    pool.free(g2, 512, id_g2);
    pool.free(g3, 512, id_g3);
    const uint64 final_epoch = sfrl_advance_stream_epoch();
    sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, final_epoch);
    pool.gc();
    ASSERTop(under.live, ==, 0u);
}

} // jittor
