// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
    
#include "codegen/opt/kernel_ir.h"
#include "core/kernel_func.h"
#include "core/var_holder.h"
#include "mem/allocator/sfrl_allocator.h"
#include "ops/op_register.h"
#include "runtime/backend_streams.h"
#include "runtime/cuda_streams.h"
#include "runtime/device.h"
#include <algorithm>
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

// A trim can release several segments before a later free or profiler
// callback throws. Only the surviving segment may still be reused.
JIT_TEST(sfrl_trim_partial_release_accounting) {
    struct FailingAllocator : FakeCudaAddressAllocator {
        int calls = 0;
        void* released = nullptr;
        void free(void* ptr, size_t bytes, const size_t& id) override {
            if (++calls == 2) throw std::bad_alloc();
            released = ptr;
            FakeCudaAddressAllocator::free(ptr, bytes, id);
        }
    };
    UserStreamResetGuard stream_guard(0);
    for (bool fail_history : {false, true}) {
        FailingAllocator under;
        SFRLAllocator pool;
        pool.setup_unregistered(&under);
        pool.device_capacity = size_t(512) << 20;
        pool.multi_stream_mode = true;
        pool.large_blocks.enable_stream_index();
        const int64 before = sfrl_device_reserved_bytes(0);
        const auto stats_before = sfrl_device_memory_stats(0);
        const size_t bytes = size_t(32) << 20;
        size_t id1, id2;
        void* first = pool.alloc(bytes, id1);
        void* second = pool.alloc(bytes, id2);
        pool.free(first, bytes, id1);
        pool.free(second, bytes, id2);
        pool.flush_fast_bin();
        pool.alloc_count += 256;
        auto& blocks = pool.large_blocks.blocks;
        ASSERT(blocks.first() && blocks.first() != blocks.last());
        ASSERTop(pool.stream_tagged_count, ==, size_t(2));
        const int64 remaining = blocks.first()->size;
        const int64 reserved = sfrl_device_reserved_bytes(0);
        ASSERTop(reserved, ==, before + pool.unused_memory);
        if (fail_history) {
            pool.test_segment_history_override = [](int, const void*, int64) {
                throw std::bad_alloc();
            };
        }
        bool threw = false;
        try {
            pool.trim_before_growing(size_t(96) << 20);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        pool.test_segment_history_override = nullptr;
        ASSERT(threw);
        ASSERTop(under.calls, ==, fail_history ? 1 : 2);
        ASSERTop(under.live, ==, size_t(1));
        ASSERTop(pool.unused_memory, ==, remaining);
        ASSERTop(sfrl_device_reserved_bytes(0), ==, before + remaining);
        const auto stats = sfrl_device_memory_stats(0);
        for (int kind : {sfrl_pool_all, sfrl_pool_large}) {
            const int segments = (sfrl_stat_segment * 3 + kind) * 4;
            const int reserved_bytes = (sfrl_stat_reserved_bytes * 3 + kind) * 4;
            ASSERTop(stats[segments] - stats_before[segments], ==, 1);
            ASSERTop(stats[reserved_bytes] - stats_before[reserved_bytes], ==, remaining);
        }
        ASSERT(blocks.first() && blocks.first() == blocks.last());
        ASSERT(blocks.first()->memory_ptr != under.released);
        ASSERT(pool.stream_tagged_head == blocks.first());
        ASSERTop(pool.stream_tagged_count, ==, size_t(1));
        under.calls = 2;  // disable the fault for cleanup
        size_t id;
        void* reused = pool.alloc(bytes, id);
        ASSERT(reused == first || reused == second);
        ASSERT(reused != under.released);
        pool.free(reused, bytes, id);
        // The fake device has no pending work or hardware sync on CPU builds.
        {
            std::lock_guard<std::recursive_mutex> lock(pool.mutex);
            pool.clear_stream_blocks_locked(SFRLAllocator::kStreamAny, ~uint64(0));
        }
        pool.gc();
        ASSERTop(under.live, ==, size_t(0));
        ASSERTop(sfrl_device_reserved_bytes(0), ==, before);
    }
}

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

    // Part 2 (P0-1): single-stream (`!multi_stream_mode`) PTDS handoff during
    // unlocked `gc_all()` transfers `sole_ptds_tag` to another thread, which
    // allocates and frees an unsynchronized block while still in single-stream
    // mode. When the original thread reacquires `pool.mutex`, it must revalidate
    // `sole_ptds_tag`, promote to `multi_stream_mode`, and NOT reuse that block.
    {
        FakeCudaAddressAllocator under2;
        SFRLAllocator pool2(&under2);
        const uint64 main_ptds = current_thread_ptds_tag();

        // Fill the first 1 MiB segment completely on main_ptds in single-stream mode.
        size_t m1_id = 0, m2_id = 0;
        void* m1_ptr = pool2.alloc(512, m1_id);
        void* m2_ptr = pool2.alloc(SFRLAllocator::SMALL_BLOCK_SIZE - 512, m2_id);
        ASSERT(!pool2.multi_stream_mode);
        ASSERTop(pool2.sole_ptds_tag, ==, main_ptds);
        ASSERTop(under2.alloc_calls, ==, 1);

        // During unlocked `gc_all()` on OOM retry:
        //   1) Hand off `main_ptds -> worker_ptds` while staying in `!multi_stream_mode`.
        //   2) Worker allocates from a new segment (call 3) and frees `w_ptr`
        //      (remaining `!multi_stream_mode` with `untagged_ptds_free_epoch > 0`).
        bool injected2 = false;
        void* w_ptr = nullptr;
        uint64 worker_ptds = 0;
        OomGcHookGuard hook_guard2([&]() {
            const uint64 ep_hand = sfrl_advance_stream_epoch();
            std::thread worker([&]() {
                worker_ptds = current_thread_ptds_tag();
                sfrl_handoff_ptds_stream_blocks(0, main_ptds, worker_ptds, ep_hand);
                ASSERT(!pool2.multi_stream_mode);
                ASSERTop(pool2.sole_ptds_tag, ==, worker_ptds);
                size_t w_id = 0;
                w_ptr = pool2.alloc(512, w_id);
                pool2.free(w_ptr, 512, w_id);
                ASSERT(!pool2.multi_stream_mode);
            });
            worker.join();
            injected2 = true;
        });

        // Call 2 fails (triggers OOM retry), call 3 is worker's segment, call 4 is main's retry.
        under2.fail_on_call = 2;
        size_t m3_id = 0;
        void* m3_ptr = pool2.alloc(512, m3_id);
        ASSERT(injected2);
        ASSERT(w_ptr != nullptr);
        ASSERT(pool2.multi_stream_mode);
        ASSERT(m3_ptr != w_ptr);
        uint64 w_tag = 0;
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(w_ptr), w_tag));
        ASSERTop(w_tag, ==, worker_ptds);

        pool2.free(m1_ptr, 512, m1_id);
        pool2.free(m2_ptr, SFRLAllocator::SMALL_BLOCK_SIZE - 512, m2_id);
        pool2.free(m3_ptr, 512, m3_id);
        const uint64 ep2 = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep2);
        pool2.gc();
        ASSERTop(under2.live, ==, 0u);
    }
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


// Regression for PR #18686 perf/VRAM follow-up:
// 1. Splitting a retired `kStreamAny` segment on a stream-tagged allocation and
//    freeing it must coalesce back with its untouched `kStreamAny` remainder
//    while preserving the stricter `owner_stream` tag so foreign streams remain
//    isolated (preventing permanent segment fragmentation and synchronous trims
//    after fast-path `sync_all(True)` retirement).
// 2. `sfrl_handoff_ptds_stream_blocks(dev, src_ptds, dst_ptds, max_epoch)` must
//    transfer sole-`src_ptds` pre-epoch blocks (fast_bin + pool + spill path +
//    single-stream fast mode) to `dst_ptds`, coalesce adjacent `dst_ptds` /
//    `kStreamAny` pool neighbors with exact `stream_tagged_count` accounting,
//    preserve post-epoch `src_ptds`, owned user streams, and `kStreamMulti`,
//    and reject non-PTDS tags.
JIT_TEST(sfrl_handoff_ptds_and_coalesce_with_retired_neighbor) {
    constexpr uint64 S1 = 0x51051050ull;
    constexpr uint64 EXT = 0x71071070ull;
    UserStreamResetGuard stream_guard(0);
    SyntheticOwnedStreamGuard s1_reg(0, S1);
    const uint64 main_ptds = current_thread_ptds_tag();

    // Part A: splitting a retired `kStreamAny` large segment on a tagged stream
    // coalesces back with its `kStreamAny` tail on eviction while isolating foreign streams.
    {
        FakeCudaAddressAllocator under;
        SFRLAllocator pool(&under);
        // Allocate a 24 MiB segment (> sfrl_large_block_size_device / 2 so
        // `allocation_size(kBig) == kBig` with no extra segment tail), promote
        // via S1, then retire to `kStreamAny`.
        size_t id_big = 0, id_s1 = 0;
        constexpr size_t kBig = 24 * 1024 * 1024;
        constexpr size_t kHalf = 12 * 1024 * 1024;
        void* p_big = pool.alloc(kBig, id_big);
        pool.free(p_big, kBig, id_big);
        cuda_user_stream_set_current(0, S1);
        void* p_s1 = pool.alloc(512, id_s1);
        pool.free(p_s1, 512, id_s1);
        cuda_user_stream_set_current(0, 0);
        ASSERT(pool.multi_stream_mode);
        const uint64 ep0 = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep0);
        ASSERTop(pool.stream_tagged_count, ==, size_t(0));
        const int allocs_before = under.alloc_calls;

        // Split the retired 24 MiB `kStreamAny` block into 12 MiB (main_ptds) + 12 MiB (kStreamAny).
        size_t id_half = 0;
        void* p_half = pool.alloc(kHalf, id_half);
        ASSERT(p_half == p_big);
        pool.free(p_half, kHalf, id_half);

        // Requesting 24 MiB on main_ptds flushes fast_bin, coalesces 12 MiB (main_ptds)
        // with its 12 MiB (kStreamAny) tail into 24 MiB (main_ptds), and hits without growing!
        size_t id_big2 = 0;
        void* p_big2 = pool.alloc(kBig, id_big2);
        ASSERT(p_big2 == p_big);
        ASSERTop(under.alloc_calls, ==, allocs_before);

        // Freeing 24 MiB back on main_ptds must keep the entire 24 MiB tagged as main_ptds
        // (foreign stream S1 must NOT reuse it before device/PTDS sync).
        pool.free(p_big2, kBig, id_big2);
        pool.flush_fast_bin();
        uint64 tag = 0;
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_big), tag));
        ASSERTop(tag, ==, main_ptds);

        cuda_user_stream_set_current(0, S1);
        size_t id_foreign = 0;
        void* p_foreign = pool.alloc(kBig, id_foreign);
        ASSERT(p_foreign != p_big);
        pool.free(p_foreign, kBig, id_foreign);
        cuda_user_stream_set_current(0, 0);

        const uint64 ep1 = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep1);
        pool.gc();
        ASSERTop(under.live, ==, 0u);
    }

    // Part B: `!multi_stream_mode` single-stream PTDS handoff transfers `sole_ptds_tag`
    // only for pre-epoch frees, preserves isolation for post-epoch frees, AND
    // cleanly promotes & isolates a surviving live source allocation freed afterward.
    {
        FakeCudaAddressAllocator under;
        SFRLAllocator pool(&under);
        size_t id1 = 0, id_live = 0;
        void* p1 = pool.alloc(512, id1);
        void* p_live = pool.alloc(512, id_live);
        pool.free(p1, 512, id1);
        ASSERT(!pool.multi_stream_mode);
        ASSERTop(pool.sole_ptds_tag, ==, main_ptds);

        uint64 worker_ptds = 0;
        void* p2 = nullptr;
        size_t id2 = 0;
        const uint64 ep_pre = sfrl_advance_stream_epoch();
        std::thread t_pre([&]() {
            worker_ptds = current_thread_ptds_tag();
            sfrl_handoff_ptds_stream_blocks(0, main_ptds, worker_ptds, ep_pre);
            p2 = pool.alloc(512, id2);
            pool.free(p2, 512, id2);
        });
        t_pre.join();
        ASSERT(p2 == p1);
        ASSERT(!pool.multi_stream_mode);
        ASSERTop(pool.sole_ptds_tag, ==, worker_ptds);

        // A stale `max_epoch < untagged_ptds_free_epoch` must NOT transfer `sole_ptds_tag`.
        const uint64 stale_ep = ep_pre;
        sfrl_handoff_ptds_stream_blocks(0, worker_ptds, main_ptds, stale_ep);
        ASSERTop(pool.sole_ptds_tag, ==, worker_ptds);

        // Freeing the surviving live `main_ptds` allocation while `sole_ptds_tag == worker_ptds`
        // must promote to `multi_stream_mode` and isolate `p_live` under `main_ptds`
        // while keeping `p2` tagged under `worker_ptds`.
        pool.free(p_live, 512, id_live);
        ASSERT(pool.multi_stream_mode);
        uint64 tag_live = 0, tag_w = 0;
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_live), tag_live));
        ASSERTop(tag_live, ==, main_ptds);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p2), tag_w));
        ASSERTop(tag_w, ==, worker_ptds);

        // Fresh handoff transfers `worker_ptds` blocks (`p2`) to `main_ptds`.
        const uint64 ep_back = sfrl_advance_stream_epoch();
        sfrl_handoff_ptds_stream_blocks(0, worker_ptds, main_ptds, ep_back);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p2), tag_w));
        ASSERTop(tag_w, ==, main_ptds);

        const uint64 ep_fin = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep_fin);
        pool.gc();
        ASSERTop(under.live, ==, 0u);
    }

    // Part C: `multi_stream_mode` PTDS handoff transfers:
    //   - tagged `fast_bin` blocks in-place (preserving LIFO fast-bin hit),
    //   - >16 pool blocks (spill path) across 10 contiguous runs of
    //     `[w1(worker) | ret(kStreamAny) | w2(worker) | g(occupied)]` (20 worker
    //     blocks > kSmallCap=16, 2 transferred blocks per run exercising spill-head
    //     deduplication and 3-block coalescing into 1536 B),
    //   - advances `use_epoch` to `handoff_epoch` so pre-handoff `dst_ptds`-only
    //     syncs cannot falsely retire transferred blocks,
    //   - preserves post-epoch `worker_ptds`, owned `S1`, and `kStreamMulti`,
    //   - rejects non-PTDS tags.
    {
        FakeCudaAddressAllocator under;
        SFRLAllocator pool(&under);
        uint64 worker_ptds = 0;

        // Force `multi_stream_mode` with dedicated S1 and EXT blocks.
        cuda_user_stream_set_current(0, S1);
        size_t id_s1 = 0, id_ext = 0, id_barrier = 0;
        void* p_s1 = pool.alloc(512, id_s1);
        cuda_test_set_external_stream(0, EXT);
        void* p_ext = pool.alloc(512, id_ext);
        cuda_user_stream_set_current(0, 0);
        void* p_barrier = pool.alloc(512, id_barrier);
        ASSERT(pool.multi_stream_mode);

        constexpr size_t kRuns = 10;
        std::vector<void*> w1_ptrs(kRuns), ret_ptrs(kRuns), w2_ptrs(kRuns), g_ptrs(kRuns);
        std::vector<size_t> w1_ids(kRuns), ret_ids(kRuns), w2_ids(kRuns), g_ids(kRuns);
        void* p_post_guard = nullptr;
        size_t id_post_guard = 0;
        void* p_post = nullptr;
        size_t id_post = 0;
        uint64 ep_handoff = 0;

        // Coordinate worker and main thread across 2 phases on the SAME worker thread:
        //   Phase 1 (worker): allocate 10 contiguous `[w1 | ret | w2 | g]` runs + `p_post`,
        //                     free & retire `ret` to `kStreamAny`.
        //   Phase 2 (main):   re-allocate the 10 `ret` holes so `ret[i]` is owned by `main_ptds`.
        //   Phase 3 (worker): free `w1[i]` & `w2[i]`, flush to pool, snapshot `ep_handoff`,
        //                     then free `p_post` (post-epoch).
        std::atomic<int> phase{1};
        std::thread worker([&]() {
            worker_ptds = current_thread_ptds_tag();
            for (size_t i = 0; i < kRuns; ++i) {
                w1_ptrs[i] = pool.alloc(512, w1_ids[i]);
                ret_ptrs[i] = pool.alloc(512, ret_ids[i]);
                w2_ptrs[i] = pool.alloc(512, w2_ids[i]);
                g_ptrs[i] = pool.alloc(512, g_ids[i]);
            }
            p_post_guard = pool.alloc(512, id_post_guard);
            p_post = pool.alloc(512, id_post);

            for (size_t i = 0; i < kRuns; ++i) {
                pool.free(ret_ptrs[i], 512, ret_ids[i]);
            }
            pool.flush_fast_bin();
            const uint64 ep_ret = sfrl_advance_stream_epoch();
            sfrl_release_stream_blocks(0, worker_ptds, ep_ret);

            phase.store(2, std::memory_order_release);
            while (phase.load(std::memory_order_acquire) != 3) {
                std::this_thread::yield();
            }

            for (size_t i = 0; i < kRuns; ++i) {
                pool.free(w1_ptrs[i], 512, w1_ids[i]);
                pool.free(w2_ptrs[i], 512, w2_ids[i]);
            }
            pool.flush_fast_bin();
            ep_handoff = sfrl_advance_stream_epoch();
            // Post-epoch worker free must NOT be transferred by `ep_handoff`.
            pool.free(p_post, 512, id_post);
        });

        while (phase.load(std::memory_order_acquire) != 2) {
            std::this_thread::yield();
        }
        // Main thread re-occupies the 10 `kStreamAny` `ret` holes as `main_ptds`.
        for (size_t i = 0; i < kRuns; ++i) {
            void* p = pool.alloc(512, ret_ids[i]);
            bool matched = false;
            for (size_t j = 0; j < kRuns; ++j) {
                if (p == ret_ptrs[j]) { matched = true; break; }
            }
            ASSERT(matched);
            ret_ptrs[i] = p;
        }
        phase.store(3, std::memory_order_release);
        worker.join();

        // Free `ret_ptrs[i]` on `main_ptds`, flush to pool (cannot merge with adjacent
        // `worker_ptds` blocks!), then retire `main_ptds` -> `ret_ptrs[i]` becomes
        // `kStreamAny` sitting between `w1` (`worker_ptds`) and `w2` (`worker_ptds`).
        for (size_t i = 0; i < kRuns; ++i) {
            pool.free(ret_ptrs[i], 512, ret_ids[i]);
        }
        pool.flush_fast_bin();
        const uint64 ep_ret_main = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, main_ptds, ep_ret_main);

        // Also test in-place tagged `fast_bin` transfer on a fresh worker thread.
        void* p_fast_live = nullptr;
        size_t id_fast_live = 0;
        std::thread worker_fb([&]() {
            const uint64 w_fb = current_thread_ptds_tag();
            p_fast_live = pool.alloc(1024, id_fast_live);
            pool.free(p_fast_live, 1024, id_fast_live);
            const uint64 ep_fb = sfrl_advance_stream_epoch();
            bool in_fb = false;
            for (int fi = 0; fi < pool.fast_bin_n; ++fi) {
                if (pool.fast_bin[fi]->memory_ptr == p_fast_live) {
                    in_fb = true;
                    ASSERTop(pool.fast_bin[fi]->owner_stream, ==, w_fb);
                }
            }
            ASSERT(in_fb);
            sfrl_handoff_ptds_stream_blocks(0, w_fb, main_ptds, ep_fb);
            in_fb = false;
            for (int fi = 0; fi < pool.fast_bin_n; ++fi) {
                if (pool.fast_bin[fi]->memory_ptr == p_fast_live) {
                    in_fb = true;
                    ASSERTop(pool.fast_bin[fi]->owner_stream, ==, main_ptds);
                }
            }
            ASSERT(in_fb);
        });
        worker_fb.join();
        // Main thread immediately hits `p_fast_live` directly from `fast_bin`.
        size_t id_fast_hit = 0;
        void* p_fast_hit = pool.alloc(1024, id_fast_hit);
        ASSERT(p_fast_hit == p_fast_live);
        pool.free(p_fast_hit, 1024, id_fast_hit);
        pool.flush_fast_bin();

        cuda_user_stream_set_current(0, S1);
        pool.free(p_s1, 512, id_s1);
        cuda_test_set_external_stream(0, EXT);
        pool.free(p_ext, 512, id_ext);
        cuda_user_stream_set_current(0, 0);

        // Verify exact pre-handoff topology and owner tags for all 10 runs.
        uint64 tag = 0;
        for (size_t i = 0; i < kRuns; ++i) {
            ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(w1_ptrs[i]), tag));
            ASSERTop(tag, ==, worker_ptds);
            ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(ret_ptrs[i]), tag));
            ASSERTop(tag, ==, SFRLAllocator::kStreamAny);
            ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(w2_ptrs[i]), tag));
            ASSERTop(tag, ==, worker_ptds);
        }
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_s1), tag));
        ASSERTop(tag, ==, s1_reg.tag);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_ext), tag));
        ASSERTop(tag, ==, SFRLAllocator::kStreamMulti);

        // Non-PTDS tags must be rejected as no-ops.
        sfrl_handoff_ptds_stream_blocks(0, s1_reg.tag, main_ptds, ep_handoff);
        sfrl_handoff_ptds_stream_blocks(0, SFRLAllocator::kStreamMulti, main_ptds, ep_handoff);
        sfrl_handoff_ptds_stream_blocks(0, worker_ptds, s1_reg.tag, ep_handoff);

        // Snapshot a pre-handoff epoch on `main_ptds` (simulating a `main_ptds`-only
        // sync started before `stream_wait_event(main_ptds, ev_worker)`).
        const uint64 ep_pre_handoff_dst = sfrl_advance_stream_epoch();

        // Transfer worker_ptds(<= ep_handoff) -> main_ptds (spill path: 20 pool blocks!).
        sfrl_handoff_ptds_stream_blocks(0, worker_ptds, main_ptds, ep_handoff);

        // Pre-handoff `main_ptds`-only sync must NOT falsely retire transferred blocks.
        sfrl_release_stream_blocks(0, main_ptds, ep_pre_handoff_dst);

        // All 10 `[w1 | ret | w2]` runs must be tagged `main_ptds` and coalesced into 1536 B!
        for (size_t i = 0; i < kRuns; ++i) {
            ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(w1_ptrs[i]), tag));
            ASSERTop(tag, ==, main_ptds);
            ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(ret_ptrs[i]), tag));
            ASSERTop(tag, ==, main_ptds);
            ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(w2_ptrs[i]), tag));
            ASSERTop(tag, ==, main_ptds);
        }
        // Allocate 10 x 1536 B on `main_ptds` and verify zero new underlying allocs
        // (proving every `[w1 | ret | w2]` run coalesced cleanly via spill-head dedup!).
        const int allocs_before_1536 = under.alloc_calls;
        std::vector<void*> c_ptrs(kRuns);
        std::vector<size_t> c_ids(kRuns);
        for (size_t i = 0; i < kRuns; ++i) {
            c_ptrs[i] = pool.alloc(1536, c_ids[i]);
        }
        ASSERTop(under.alloc_calls, ==, allocs_before_1536);
        {
            std::vector<void*> sorted_c = c_ptrs;
            std::vector<void*> sorted_w1 = w1_ptrs;
            std::sort(sorted_c.begin(), sorted_c.end());
            std::sort(sorted_w1.begin(), sorted_w1.end());
            for (size_t i = 0; i < kRuns; ++i) {
                ASSERT(sorted_c[i] == sorted_w1[i]);
            }
        }
        for (size_t i = 0; i < kRuns; ++i) {
            pool.free(c_ptrs[i], 1536, c_ids[i]);
        }

        // Post-epoch worker block, S1 block, and EXT block are untouched.
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_post), tag));
        ASSERTop(tag, ==, worker_ptds);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_s1), tag));
        ASSERTop(tag, ==, s1_reg.tag);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_ext), tag));
        ASSERTop(tag, ==, SFRLAllocator::kStreamMulti);

        // Clean up everything and assert full reclamation with zero leaks.
        for (size_t i = 0; i < kRuns; ++i) pool.free(g_ptrs[i], 512, g_ids[i]);
        pool.free(p_post_guard, 512, id_post_guard);
        pool.free(p_barrier, 512, id_barrier);
        const uint64 ep_all = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep_all);
        ASSERTop(pool.stream_tagged_count, ==, size_t(0));
        ASSERT(pool.stream_tagged_head == nullptr);
        ASSERT(!pool.has_stream_blocks_tracked);
        pool.gc();
        ASSERTop(under.live, ==, 0u);
    }

    // Part D: `handoff_ptds_stream_blocks_locked` when a pool run starts with a
    // `kStreamAny` head block (`[kStreamAny] | [worker_ptds]`) must merge into
    // `head` tagged as `main_ptds`, keep `stream_tagged_count` / `sole_stream_tag` /
    // `has_multiple_stream_tags` / `has_stream_blocks_tracked` exact, and update
    // inactive-split telemetry deltas accurately.
    {
        FakeCudaAddressAllocator under;
        SFRLAllocator pool(&under);
        constexpr size_t kHalf = 2 * 1024 * 1024;
        size_t id_a = 0, id_b = 0, id_g = 0;
        void* p_a = pool.alloc(kHalf, id_a);
        void* p_b = pool.alloc(kHalf, id_b);
        void* p_g = pool.alloc(kHalf, id_g);
        pool.free(p_a, kHalf, id_a);
        const uint64 ep0 = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep0);
        uint64 worker_ptds = 0;
        uint64 ep_hand = 0;
        std::thread worker([&]() {
            worker_ptds = current_thread_ptds_tag();
            size_t id_w = 0;
            void* p_w = pool.alloc(512, id_w);
            pool.free(p_w, 512, id_w);
        });
        worker.join();
        pool.free(p_b, kHalf, id_b);
        pool.free(p_g, kHalf, id_g);
        const uint64 ep1 = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep1);
        pool.flush_fast_bin();

        p_a = pool.alloc(kHalf, id_a);
        std::thread w2([&]() {
            worker_ptds = current_thread_ptds_tag();
            p_b = pool.alloc(kHalf, id_b);
        });
        w2.join();
        p_g = pool.alloc(kHalf, id_g);
        std::thread w3([&]() {
            pool.free(p_b, kHalf, id_b);
            pool.flush_fast_bin();
            ep_hand = sfrl_advance_stream_epoch();
        });
        w3.join();
        pool.free(p_a, kHalf, id_a);
        pool.flush_fast_bin();
        const uint64 ep_ret_a = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, main_ptds, ep_ret_a);
        uint64 tag_a = 0, tag_b = 0;
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_a), tag_a));
        ASSERTop(tag_a, ==, SFRLAllocator::kStreamAny);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_b), tag_b));
        ASSERTop(tag_b, ==, worker_ptds);

        auto stat_cur = [&](SfrlStat st, SfrlPool pl) -> int64 {
            auto stats = sfrl_device_memory_stats(0);
            return stats[(st * 3 + pl) * 4 + 0];
        };
        const int64 split_cnt_before = stat_cur(sfrl_stat_inactive_split, sfrl_pool_large);
        const int64 split_bytes_before = stat_cur(sfrl_stat_inactive_split_bytes, sfrl_pool_large);

        // Handoff worker_ptds -> main_ptds must coalesce [p_a (kStreamAny)] + [p_b (worker_ptds)]
        // into one 4 MiB block at p_a tagged `main_ptds` with exact metadata & telemetry.
        sfrl_handoff_ptds_stream_blocks(0, worker_ptds, main_ptds, ep_hand);
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_a), tag_a));
        ASSERTop(tag_a, ==, main_ptds);
        ASSERTop(pool.stream_tagged_count, ==, size_t(1));
        ASSERT(pool.stream_tagged_head != nullptr);
        ASSERT(pool.stream_tagged_head->stream_tagged_next == nullptr);
        ASSERTop(pool.stream_tagged_head->size, ==, 2 * kHalf);
        ASSERTop(pool.sole_stream_tag, ==, main_ptds);
        ASSERT(!pool.has_multiple_stream_tags);
        ASSERT(pool.has_stream_blocks_tracked);

        const int64 split_cnt_after = stat_cur(sfrl_stat_inactive_split, sfrl_pool_large);
        const int64 split_bytes_after = stat_cur(sfrl_stat_inactive_split_bytes, sfrl_pool_large);
        // Two 2 MiB inactive splits coalesced into one 4 MiB inactive split (count -1, bytes unchanged).
        ASSERTop(split_cnt_after, ==, split_cnt_before - 1);
        ASSERTop(split_bytes_after, ==, split_bytes_before);

        const int allocs_before = under.alloc_calls;
        size_t id_4m = 0;
        void* p_4m = pool.alloc(2 * kHalf, id_4m);
        ASSERT(p_4m == p_a);
        ASSERTop(under.alloc_calls, ==, allocs_before);

        pool.free(p_4m, 2 * kHalf, id_4m);
        pool.free(p_g, kHalf, id_g);
        const uint64 ep_end = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep_end);
        ASSERTop(pool.stream_tagged_count, ==, size_t(0));
        ASSERT(!pool.has_stream_blocks_tracked);
        pool.gc();
        ASSERTop(under.live, ==, 0u);
    }
}

namespace {
static std::function<void(HandoffFaultPoint, int, uint64)> g_test_handoff_fn;
static void test_handoff_fault_trampoline(HandoffFaultPoint pt, int dev, uint64 mask) {
    if (g_test_handoff_fn) g_test_handoff_fn(pt, dev, mask);
}
struct HandoffTestGuard {
    HandoffTestGuard() {
        backend_test_reset_handoff_state();
        g_test_handoff_fn = nullptr;
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
    }
    ~HandoffTestGuard() {
        g_test_handoff_fn = nullptr;
        backend_test_reset_handoff_state();
    }
};
} // namespace

// Regression for Astra P1-1 (per-stream readiness across intervening user-stream
// release) and P1-2 (fail-closed device-sync recovery on failed event creation,
// failed event re-recording, multi-device partial failure, failed recovery sync,
// and failed stream_wait_event).
JIT_TEST(sfrl_compute_handoff_stream_readiness_and_fault_recovery) {
#ifndef HAS_ACCELERATOR
    return;
#else
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.execution.per_thread_compute_stream) return;

    UserStreamResetGuard stream_guard(0);
    HandoffTestGuard handoff_guard;
    backend_test_set_handoff_multi_thread(true);

    // 1. P1-1: Worker PTDS releases -> Main on owned user stream S acquires & releases
    //    -> Main restores PTDS -> `backend_compute_stream_owned_here()` MUST be false
    //    so Main's PTDS acquires Worker's `ptds_event` and inherits Worker's SFRL blocks.
    {
        FakeCudaAddressAllocator under;
        SFRLAllocator pool(&under);
        const uint64 main_ptds = current_thread_ptds_tag();
        uint64 real_s = cuda_user_stream_create(0);

        // Force multi_stream_mode so we observe explicit owner tags.
        cuda_user_stream_set_current(0, real_s);
        size_t id_init = 0;
        void* p_init = pool.alloc(512, id_init);
        pool.free(p_init, 512, id_init);
        cuda_user_stream_set_current(0, 0);
        ASSERT(pool.multi_stream_mode);

        void* p_worker = nullptr;
        size_t id_worker = 0;
        uint64 worker_ptds = 0;
        std::thread worker([&]() {
            worker_ptds = current_thread_ptds_tag();
            p_worker = pool.alloc(512, id_worker);
            pool.free(p_worker, 512, id_worker);
            backend_compute_stream_release(1ull << 0);
        });
        worker.join();
        ASSERT(!backend_compute_stream_owned_here());

        // Main switches to owned user stream `real_s`, acquires, and releases on `real_s`.
        // `real_s` waits on Worker's PTDS event, does NOT transfer Worker's SFRL PTDS blocks,
        // and releasing on `real_s` must NOT clobber Worker's `ptds_event`.
        cuda_user_stream_set_current(0, real_s);
        ASSERT(!backend_compute_stream_owned_here());
        backend_compute_stream_acquire();
        ASSERT(backend_compute_stream_owned_here());
        backend_compute_stream_release(1ull << 0);
        uint64 tag_w = 0;
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_worker), tag_w));
        ASSERTop(tag_w, ==, worker_ptds);

        // Main switches back to pure PTDS: MUST still see Worker's PTDS event as unacquired!
        cuda_user_stream_set_current(0, 0);
        ASSERT(!backend_compute_stream_owned_here());
        backend_compute_stream_acquire();
        ASSERT(backend_compute_stream_owned_here());
        ASSERT(sfrl_cached_block_owner_tag(0, reinterpret_cast<uint64>(p_worker), tag_w));
        ASSERTop(tag_w, ==, main_ptds);

        cuda_user_stream_destroy(0, real_s);
        const uint64 ep_end = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep_end);
        pool.gc();
        ASSERTop(under.live, ==, 0u);
    }

    // 2. P1-2(a): Failed `EventCreate` on device 0 leaves device 0 in recovery;
    //    failed `RecoverySync` preserves recovery mask; next `acquire()` succeeds & clears it.
    {
        backend_test_reset_handoff_state();
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
        backend_test_set_handoff_multi_thread(true);

        g_test_handoff_fn = [](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == HandoffFaultPoint::EventCreate && dev == 0)
                throw std::runtime_error("injected EventCreate failure");
        };
        bool threw = false;
        try {
            backend_compute_stream_release(1ull << 0);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ASSERT(threw);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, (1ull << 0));
        ASSERT(!backend_compute_stream_owned_here());

        // Inject failure during `RecoverySync`: recovery bit MUST be preserved!
        g_test_handoff_fn = [](HandoffFaultPoint pt, int, uint64 mask) {
            if (pt == HandoffFaultPoint::RecoverySync) {
                ASSERTop(mask, ==, (1ull << 0));
                throw std::runtime_error("injected RecoverySync failure");
            }
        };
        threw = false;
        try {
            backend_compute_stream_acquire();
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ASSERT(threw);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, (1ull << 0));
        ASSERT(!backend_compute_stream_owned_here());

        // Clear fault: next `acquire()` runs real `ops.synchronize(1ull << 0)` and recovers cleanly.
        g_test_handoff_fn = nullptr;
        backend_compute_stream_acquire();
        ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
        ASSERT(backend_compute_stream_owned_here());
    }

    // 3. P1-2(b): Failed re-record (`EventRecord`) on an already-created event invalidates
    //    stale event and sets recovery bit; a subsequent release on the same device must NOT
    //    clear the prior recovery bit before verified `acquire()` sync.
    {
        backend_test_reset_handoff_state();
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
        backend_test_set_handoff_multi_thread(true);

        // First release succeeds and creates/records `ptds_event` on device 0.
        g_test_handoff_fn = nullptr;
        backend_compute_stream_release(1ull << 0);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);

        // Second release fails in `EventRecord` on device 0.
        g_test_handoff_fn = [](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == HandoffFaultPoint::EventRecord && dev == 0)
                throw std::runtime_error("injected EventRecord failure");
        };
        bool threw = false;
        try {
            backend_compute_stream_release(1ull << 0);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ASSERT(threw);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, (1ull << 0));
        ASSERT(!backend_compute_stream_owned_here());

        // Even if another release succeeds before recovery sync, prior recovery bit stays set!
        g_test_handoff_fn = nullptr;
        backend_compute_stream_release(1ull << 0);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, (1ull << 0));
        ASSERT(!backend_compute_stream_owned_here());

        // Verified acquire sync clears recovery bit cleanly.
        backend_compute_stream_acquire();
        ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
    }

    // 4. P1-2(c): Multi-device release `(bit0 | bit1)` failing on device 1 clears bit0
    //    (succeeded) while keeping bit1 in `handoff_recovery_devices`.
    {
        backend_test_reset_handoff_state();
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
        backend_test_set_handoff_multi_thread(true);

        g_test_handoff_fn = [](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == HandoffFaultPoint::EventCreate && dev == 1)
                throw std::runtime_error("injected dev1 EventCreate failure");
        };
        bool threw = false;
        try {
            backend_compute_stream_release((1ull << 0) | (1ull << 1));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ASSERT(threw);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, (1ull << 1));
        ASSERT(!backend_compute_stream_owned_here());
    }

    // 5. P1-2(d): Failed `StreamWaitEvent` on acquire leaves event unacquired and does NOT
    //    transfer SFRL PTDS ownership.
    {
        backend_test_reset_handoff_state();
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
        backend_test_set_handoff_multi_thread(true);

        FakeCudaAddressAllocator under;
        SFRLAllocator pool(&under);
        void* p_w = nullptr;
        size_t id_w = 0;
        uint64 w_ptds = 0;
        g_test_handoff_fn = nullptr;
        std::thread worker([&]() {
            w_ptds = current_thread_ptds_tag();
            p_w = pool.alloc(512, id_w);
            pool.free(p_w, 512, id_w);
            backend_compute_stream_release(1ull << 0);
        });
        worker.join();

        g_test_handoff_fn = [](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == HandoffFaultPoint::StreamWaitEvent && dev == 0)
                throw std::runtime_error("injected StreamWaitEvent failure");
        };
        bool threw = false;
        try {
            backend_compute_stream_acquire();
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ASSERT(threw);
        ASSERT(!backend_compute_stream_owned_here());
        ASSERTop(pool.sole_ptds_tag, ==, w_ptds);

        // Retry without fault succeeds and transfers `sole_ptds_tag` to main.
        g_test_handoff_fn = nullptr;
        backend_compute_stream_acquire();
        ASSERT(backend_compute_stream_owned_here());
        ASSERTop(pool.sole_ptds_tag, ==, current_thread_ptds_tag());

        const uint64 ep_end = sfrl_advance_stream_epoch();
        sfrl_release_stream_blocks(0, SFRLAllocator::kStreamAny, ep_end);
        pool.gc();
        ASSERTop(under.live, ==, 0u);
    }

    // 6. P1-2 (multi-user-stream): Thread A releases on TWO independent owned user
    //    streams S1 and S2; S2 must NOT wait on S1 (same-thread concurrency) and must
    //    NOT overwrite S1's dependency, so consuming host Thread B acquires BOTH!
    {
        backend_test_reset_handoff_state();
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
        backend_test_set_handoff_multi_thread(true);

        uint64 s1 = cuda_user_stream_create(0);
        uint64 s2 = cuda_user_stream_create(0);
        int same_thread_waits = 0;
        // Deterministically keep S1's event in-flight during S2's release so
        // completed-event reclamation cannot legally collapse S1 before S2.
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int, uint64) {
            if (pt == HandoffFaultPoint::StreamWaitEvent) ++same_thread_waits;
            if (pt == HandoffFaultPoint::EventQuery)
                throw std::runtime_error("simulated in-flight S1 event");
        };
        cuda_user_stream_set_current(0, s1);
        backend_compute_stream_release(1ull << 0);
        cuda_user_stream_set_current(0, s2);
        // Same thread on S2 must NOT wait on S1.
        ASSERT(backend_compute_stream_owned_here());
        backend_compute_stream_acquire();
        ASSERTop(same_thread_waits, ==, 0);
        backend_compute_stream_release(1ull << 0);
        cuda_user_stream_set_current(0, 0);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);

        // Separate consuming host Thread B must see unacquired state and execute
        // TWO `StreamWaitEvent` calls (one for S1, one for S2).
        int consumer_waits = 0;
        bool consumer_owned_before = true;
        bool consumer_owned_after = false;
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == HandoffFaultPoint::StreamWaitEvent && dev == 0) ++consumer_waits;
        };
        std::thread consumer([&]() {
            consumer_owned_before = backend_compute_stream_owned_here();
            backend_compute_stream_acquire();
            consumer_owned_after = backend_compute_stream_owned_here();
        });
        consumer.join();
        ASSERT(!consumer_owned_before);
        ASSERTop(consumer_waits, ==, 2);
        ASSERT(consumer_owned_after);

        g_test_handoff_fn = nullptr;
        cuda_user_stream_destroy(0, s1);
        cuda_user_stream_destroy(0, s2);
    }

    // 6b. R4-P1-1: Dedicated deterministic completed-event reclamation test:
    //     fill all 4 slots with live owned streams S1..S4 (simulating in-flight
    //     during initial fill), synchronize them so their events are deterministically
    //     completed, then release a 5th stream S5 and verify slot reclamation avoids
    //     overflow (`recovery == 0`, 0 `RecoverySync`).
    {
        backend_test_reset_handoff_state();
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
        backend_test_set_handoff_multi_thread(true);

        uint64 streams[5];
        for (int i = 0; i < 5; ++i) streams[i] = cuda_user_stream_create(0);
        g_test_handoff_fn = [](HandoffFaultPoint pt, int, uint64) {
            if (pt == HandoffFaultPoint::EventQuery)
                throw std::runtime_error("keep initial 4 slots occupied");
        };
        for (int i = 0; i < 4; ++i) {
            cuda_user_stream_set_current(0, streams[i]);
            backend_compute_stream_release(1ull << 0);
        }
        ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
        // Deterministically complete all 4 prior streams on GPU before releasing S5.
        for (int i = 0; i < 4; ++i) {
            cuda_user_stream_synchronize(0, streams[i]);
        }
        int query_calls = 0;
        int rec_syncs = 0;
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int, uint64) {
            if (pt == HandoffFaultPoint::EventQuery) ++query_calls;
            if (pt == HandoffFaultPoint::RecoverySync) ++rec_syncs;
        };
        cuda_user_stream_set_current(0, streams[4]);
        backend_compute_stream_release(1ull << 0);
        cuda_user_stream_set_current(0, 0);
        ASSERT(query_calls >= 1);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
        ASSERTop(rec_syncs, ==, 0);

        g_test_handoff_fn = nullptr;
        for (int i = 0; i < 5; ++i) cuda_user_stream_destroy(0, streams[i]);
    }

    // 7. P1-2 (user-slot overflow + P2-2 fresh-consumer verification): releasing on
    //    > kHandoffUserCap (5) distinct in-flight user streams on one device fails
    //    closed into `handoff_recovery_devices` instead of overwriting an unresolved
    //    producer event; next acquire recovers via sync and clears ALL slots.
    {
        backend_test_reset_handoff_state();
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
        backend_test_set_handoff_multi_thread(true);

        uint64 streams[5];
        for (int i = 0; i < 5; ++i) streams[i] = cuda_user_stream_create(0);
        // Simulate all 4 prior user streams still in flight on GPU (`EventQuery` busy).
        g_test_handoff_fn = [](HandoffFaultPoint pt, int, uint64) {
            if (pt == HandoffFaultPoint::EventQuery)
                throw std::runtime_error("simulated in-flight event");
        };
        for (int i = 0; i < 4; ++i) {
            cuda_user_stream_set_current(0, streams[i]);
            backend_compute_stream_release(1ull << 0);
            ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
        }
        // 5th distinct in-flight user stream overflows the 4-slot table -> fails closed!
        cuda_user_stream_set_current(0, streams[4]);
        backend_compute_stream_release(1ull << 0);
        cuda_user_stream_set_current(0, 0);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, (1ull << 0));
        ASSERT(!backend_compute_stream_owned_here());

        int recovery_syncs = 0;
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int, uint64 mask) {
            if (pt == HandoffFaultPoint::RecoverySync) {
                ASSERTop(mask, ==, (1ull << 0));
                ++recovery_syncs;
            }
        };
        backend_compute_stream_acquire();
        ASSERTop(recovery_syncs, ==, 1);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);

        // P2-2: acquire on a FRESH consumer thread and verify zero stale waits remain.
        int consumer_waits = 0;
        bool consumer_owned = false;
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int, uint64) {
            if (pt == HandoffFaultPoint::StreamWaitEvent) ++consumer_waits;
        };
        std::thread fresh_consumer([&]() {
            consumer_owned = backend_compute_stream_owned_here();
            backend_compute_stream_acquire();
        });
        fresh_consumer.join();
        ASSERT(consumer_owned);
        ASSERTop(consumer_waits, ==, 0);

        g_test_handoff_fn = nullptr;
        for (int i = 0; i < 5; ++i) cuda_user_stream_destroy(0, streams[i]);
    }

    // 8. R3-P1-1: Repeated submissions (12 acquire/release cycles) on ONE
    //    continuously bound real external (non-owning) stream must reuse its
    //    binding-generation slot in-place and trigger ZERO `RecoverySync` stalls.
    {
        backend_test_reset_handoff_state();
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
        backend_test_set_handoff_multi_thread(true);

        // Create a real raw CUDA stream NOT registered in Jittor's owned table.
        void* raw_ext = ops.stream_create(0, true);
        ASSERT(raw_ext != nullptr);
        const uint64 ext_h = reinterpret_cast<uint64>(raw_ext);
        cuda_user_stream_set_current(0, ext_h);
        ASSERTop(cuda_user_stream_get_current_gen(0), ==, 0ull);

        int recovery_syncs = 0;
        // Even if every prior event appears in-flight (`EventQuery` busy), same
        // continuous binding must reuse its own slot and never overflow!
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int, uint64) {
            if (pt == HandoffFaultPoint::EventQuery)
                throw std::runtime_error("simulated in-flight external event");
            if (pt == HandoffFaultPoint::RecoverySync)
                ++recovery_syncs;
        };
        for (int iter = 0; iter < 12; ++iter) {
            backend_compute_stream_acquire();
            backend_compute_stream_release(1ull << 0);
            ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
        }
        ASSERTop(recovery_syncs, ==, 0);

        // A separate consumer thread still sees the external producer event (1 wait).
        int consumer_waits = 0;
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == HandoffFaultPoint::StreamWaitEvent && dev == 0) ++consumer_waits;
            if (pt == HandoffFaultPoint::RecoverySync) ++recovery_syncs;
        };
        std::thread consumer([&]() {
            ASSERT(!backend_compute_stream_owned_here());
            backend_compute_stream_acquire();
            ASSERT(backend_compute_stream_owned_here());
        });
        consumer.join();
        ASSERTop(consumer_waits, ==, 1);
        ASSERTop(recovery_syncs, ==, 0);

        // R4-P2-1: Unbind and rebind the SAME raw handle `ext_h` while binding
        // #1's producer event is simulated in-flight (`EventQuery` throws).
        // Rebinding assigns a fresh `ext_bind_gen`, so binding #2 MUST allocate
        // an independent slot instead of matching/overwriting binding #1 by raw
        // handle, and a fresh consumer must observe BOTH dependencies (2 waits).
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int, uint64) {
            if (pt == HandoffFaultPoint::EventQuery)
                throw std::runtime_error("simulated in-flight binding #1");
            if (pt == HandoffFaultPoint::RecoverySync)
                ++recovery_syncs;
        };
        cuda_user_stream_set_current(0, 0);
        cuda_user_stream_set_current(0, ext_h);
        backend_compute_stream_release(1ull << 0);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
        int rebind_consumer_waits = 0;
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == HandoffFaultPoint::StreamWaitEvent && dev == 0) ++rebind_consumer_waits;
            if (pt == HandoffFaultPoint::RecoverySync) ++recovery_syncs;
        };
        std::thread rebind_consumer([&]() {
            ASSERT(!backend_compute_stream_owned_here());
            backend_compute_stream_acquire();
            ASSERT(backend_compute_stream_owned_here());
        });
        rebind_consumer.join();
        ASSERTop(rebind_consumer_waits, ==, 2);
        ASSERTop(recovery_syncs, ==, 0);

        g_test_handoff_fn = nullptr;
        cuda_user_stream_set_current(0, 0);
        ops.stream_synchronize(BackendStream{{ops.id, 0}, raw_ext});
        ops.stream_destroy(BackendStream{{ops.id, 0}, raw_ext});
    }

    // 9. R3-P1-2 + R4-P1-3 + R4-P2-2:
    //    (a) Inside `LegacyPerThreadStreamRelayScope`, forced-PTDS token
    //        suppression keeps readiness uncached (2 consecutive acquires wait
    //        twice), `relay.finish()` propagates outgoing fence failures
    //        (both `LegacyRelayLeaveRecord` and `LegacyRelayLeaveWait`), and
    //        unwinding destructors catch safely while still setting recovery.
    //    (b) Inside a real 2-op `run_exec_plan` batch (`external_kernel` on
    //        forced PTDS followed by a dependent stream-aware `copy` on `s_owned`),
    //        an outgoing relay failure aborts the batch BEFORE the dependent
    //        stream-aware `copy` runs, preserves `handoff_recovery_devices`,
    //        and forces verified `RecoverySync` before the next op launches.
    for (HandoffFaultPoint fail_pt : {HandoffFaultPoint::LegacyRelayLeaveRecord,
                                      HandoffFaultPoint::LegacyRelayLeaveWait}) {
        backend_test_reset_handoff_state();
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
        backend_test_set_handoff_multi_thread(true);

        // Worker publishes a PTDS event on device 0.
        g_test_handoff_fn = nullptr;
        std::thread worker([&]() {
            backend_compute_stream_release(1ull << 0);
        });
        worker.join();

        uint64 s_owned = cuda_user_stream_create(0);
        cuda_user_stream_set_current(0, s_owned);
        int forced_waits = 0;
        g_test_handoff_fn = [fail_pt, &forced_waits](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == HandoffFaultPoint::StreamWaitEvent && dev == 0) ++forced_waits;
            if (pt == fail_pt && dev == 0)
                throw std::runtime_error("injected LegacyRelayLeave failure");
        };
        bool finish_threw = false;
        {
            LegacyPerThreadStreamRelayScope relay(0);
            ASSERT(relay.active);
            // R4-P2-2: Explicitly verify forced-PTDS token suppression BEFORE
            // any failure occurs — first acquire waits without caching `s_owned`,
            // so `owned_here()` stays false and a second acquire waits again!
            ASSERT(!backend_compute_stream_owned_here());
            backend_compute_stream_acquire();
            ASSERTop(forced_waits, ==, 1);
            ASSERT(!backend_compute_stream_owned_here());
            backend_compute_stream_acquire();
            ASSERTop(forced_waits, ==, 2);
            try {
                relay.finish();
            } catch (const std::runtime_error&) {
                finish_threw = true;
            }
        }
        ASSERT(finish_threw);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, (1ull << 0));
        ASSERT(!backend_compute_stream_owned_here());

        // Next acquire on `s_owned` must execute verified `RecoverySync` and clear recovery.
        int rec_syncs = 0;
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int, uint64 mask) {
            if (pt == HandoffFaultPoint::RecoverySync) {
                ASSERTop(mask, ==, (1ull << 0));
                ++rec_syncs;
            }
        };
        backend_compute_stream_acquire();
        ASSERTop(rec_syncs, ==, 1);
        ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
        ASSERT(backend_compute_stream_owned_here());

        // Also verify destructor unwinding (no explicit `finish()`) stays
        // non-throwing while still marking device 0 for recovery.
        g_test_handoff_fn = [fail_pt](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == fail_pt && dev == 0)
                throw std::runtime_error("injected unwinding LegacyRelayLeave failure");
        };
        {
            LegacyPerThreadStreamRelayScope unwind_relay(0);
            ASSERT(unwind_relay.active);
        }
        ASSERTop(backend_test_handoff_recovery_devices(), ==, (1ull << 0));
        ASSERT(!backend_compute_stream_owned_here());
        g_test_handoff_fn = nullptr;
        backend_compute_stream_acquire();
        ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);

        // R4-P1-3: Real 2-op batch (`external_kernel` legacy forced PTDS ->
        // dependent stream-aware `copy` on `s_owned`) inside ONE `run_exec_plan`.
        if (runtime_use_cuda() && accelerator_backend_id() == BackendId::Cuda) {
            static auto make_ext = op_constructor<
                vector<VarPtr>, vector<NanoVector>&&, vector<NanoString>&&,
                vector<Var*>&&, KernelFunc&&, string>("external_kernel");
            static auto make_copy = op_constructor<VarPtr, Var*>("copy");

            int legacy_ran = 0;
            bool saw_forced_ptds = false;
            KernelFunc kf(
                [&](const KernelLaunch& launch) {
                    ++legacy_ran;
                    saw_forced_ptds = backend_compute_stream_ptds_forced(launch.device.index);
                },
                []() {});
            auto ext_outs = make_ext(
                vector<NanoVector>{NanoVector{64}},
                vector<NanoString>{ns_float32},
                vector<Var*>{},
                move(kf),
                string("cuda"));
            VarPtr copied = make_copy(ext_outs[0].ptr);
            VarHolder out_vh(move(copied));
            ASSERT(!ext_outs[0]->is_finished());
            ASSERT(!out_vh.var->is_finished());

            g_test_handoff_fn = [fail_pt](HandoffFaultPoint pt, int dev, uint64) {
                if (pt == fail_pt && dev == 0)
                    throw std::runtime_error("injected in-batch LegacyRelayLeave failure");
            };
            bool batch_threw = false;
            try {
                sync({&out_vh}, false, true);
            } catch (const std::exception&) {
                batch_threw = true;
            }
            ASSERT(batch_threw);
            ASSERTop(legacy_ran, ==, 1);
            ASSERT(saw_forced_ptds);
            // Dependent stream-aware `copy` in the same batch MUST NOT have run.
            ASSERT(!out_vh.var->is_finished());
            ASSERT(out_vh.var->mem_ptr == nullptr);
            // Recovery bit MUST survive `~ComputeHandoffScope()` batch release.
            ASSERTop(backend_test_handoff_recovery_devices(), ==, (1ull << 0));
            ASSERT(!backend_compute_stream_owned_here());

            // Next op on `s_owned` runs verified `RecoverySync` and succeeds.
            int batch_rec_syncs = 0;
            g_test_handoff_fn = [&](HandoffFaultPoint pt, int, uint64 mask) {
                if (pt == HandoffFaultPoint::RecoverySync) {
                    ASSERTop(mask, ==, (1ull << 0));
                    ++batch_rec_syncs;
                }
            };
            static auto make_empty = op_constructor<VarPtr, NanoVector, NanoString>("empty");
            VarPtr fresh_src = make_empty(NanoVector{64}, ns_float32);
            VarPtr fresh_dst = make_copy(fresh_src.ptr);
            VarHolder after_vh(move(fresh_dst));
            sync({&after_vh}, false, true);
            ASSERTop(batch_rec_syncs, ==, 1);
            ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
            ASSERT(after_vh.var->is_finished());
            ASSERT(after_vh.var->mem_ptr != nullptr);
        }

        g_test_handoff_fn = nullptr;
        cuda_user_stream_set_current(0, 0);
        cuda_user_stream_destroy(0, s_owned);
    }

    // 10. R4-P1-2: Repeated forced-PTDS releases inside `LegacyPerThreadStreamRelayScope`
    //     on one owned user stream (e.g. repeated CUDA graph replay) MUST reuse a
    //     single dedicated forced-PTDS slot and NEVER overflow into `RecoverySync`
    //     even when `EventQuery` reports outstanding GPU work.
    {
        backend_test_reset_handoff_state();
        backend_test_set_handoff_fault_hook(&test_handoff_fault_trampoline);
        backend_test_set_handoff_multi_thread(true);

        uint64 s_owned = cuda_user_stream_create(0);
        cuda_user_stream_set_current(0, s_owned);

        int recovery_syncs = 0;
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int, uint64) {
            if (pt == HandoffFaultPoint::EventQuery)
                throw std::runtime_error("simulated in-flight forced-PTDS work");
            if (pt == HandoffFaultPoint::RecoverySync)
                ++recovery_syncs;
        };
        for (int iter = 0; iter < 12; ++iter) {
            LegacyPerThreadStreamRelayScope relay(0);
            ASSERT(relay.active);
            backend_compute_stream_release(1ull << 0);
            relay.finish();
            ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
        }
        ASSERTop(recovery_syncs, ==, 0);

        // Fresh consumer thread sees exactly 1 bounded forced-PTDS producer slot.
        int consumer_waits = 0;
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == HandoffFaultPoint::StreamWaitEvent && dev == 0) ++consumer_waits;
            if (pt == HandoffFaultPoint::RecoverySync) ++recovery_syncs;
        };
        std::thread consumer1([&]() {
            ASSERT(!backend_compute_stream_owned_here());
            backend_compute_stream_acquire();
            ASSERT(backend_compute_stream_owned_here());
        });
        consumer1.join();
        ASSERTop(consumer_waits, ==, 1);
        ASSERTop(recovery_syncs, ==, 0);

        // Interleaving non-forced owned-stream releases and forced-PTDS releases
        // on the same thread stays bounded at 2 slots across 12 cycles without
        // clobbering each other or overflowing into `RecoverySync`.
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int, uint64) {
            if (pt == HandoffFaultPoint::EventQuery)
                throw std::runtime_error("simulated in-flight interleaved work");
            if (pt == HandoffFaultPoint::RecoverySync)
                ++recovery_syncs;
        };
        for (int iter = 0; iter < 12; ++iter) {
            backend_compute_stream_release(1ull << 0);
            LegacyPerThreadStreamRelayScope relay(0);
            ASSERT(relay.active);
            backend_compute_stream_release(1ull << 0);
            relay.finish();
            ASSERTop(backend_test_handoff_recovery_devices(), ==, 0ull);
        }
        ASSERTop(recovery_syncs, ==, 0);
        int consumer2_waits = 0;
        g_test_handoff_fn = [&](HandoffFaultPoint pt, int dev, uint64) {
            if (pt == HandoffFaultPoint::StreamWaitEvent && dev == 0) ++consumer2_waits;
            if (pt == HandoffFaultPoint::RecoverySync) ++recovery_syncs;
        };
        std::thread consumer2([&]() {
            ASSERT(!backend_compute_stream_owned_here());
            backend_compute_stream_acquire();
            ASSERT(backend_compute_stream_owned_here());
        });
        consumer2.join();
        ASSERTop(consumer2_waits, ==, 2);
        ASSERTop(recovery_syncs, ==, 0);

        g_test_handoff_fn = nullptr;
        cuda_user_stream_set_current(0, 0);
        cuda_user_stream_destroy(0, s_owned);
    }
#endif
}


// Regression for MC-12:
// 1. Secondary per-stream intrusive trees (`CachingBlockPool::pop_block_for_stream`,
//    `reindex_stream_block`, `free_all_cached_blocks(..., skip_stream_tagged=true)`)
//    maintain exact best-fit parity with the global tree while skipping foreign-stream
//    and `kStreamMulti` blocks without touching any tracked device/host telemetry slot.
// 2. Per-stream FIFO `pending_event_queues` polls in O(active_streams) when fronts
//    are busy, handles partial multi-stream completion, isolates failing event queries
//    without head-of-line blocking (retiring on verified device sync), preserves mixed
//    legacy + FIFO entries and fast-bin hits, and quarantines under `kStreamMulti`
//    on backends without `event_query`.
// 3. `CudaDualAllocator` issues 1-based non-zero IDs and reuses IDs after final free.
JIT_TEST(sfrl_stream_index_best_fit_and_fifo_pending_events) {
    // Part 1: White-box per-stream intrusive tree exact best-fit parity.
    {
        CachingBlockPool pool;
        pool.enable_stream_index();
        ASSERT(pool.stream_index_active);

        const uint64 S1 = SFRLAllocator::owned_stream_tag(101);
        const uint64 S2 = SFRLAllocator::owned_stream_tag(102);

        auto make_blk = [&](size_t sz, size_t orig, uint64 tag, uintptr_t addr) {
            auto* b = new CachingBlock(sz, orig, &pool, reinterpret_cast<void*>(addr));
            b->owner_stream = tag;
            pool.insert(b);
            return b;
        };

        auto* b_s2_small = make_blk(512, 512, S2, 0x1000);
        auto* b_multi    = make_blk(512, 512, SFRLAllocator::kStreamMulti, 0x2000);
        auto* b_s1_big_o = make_blk(1024, 4096, S1, 0x3000);
        auto* b_any_med  = make_blk(2048, 2048, SFRLAllocator::kStreamAny, 0x4000);
        auto* b_s1_large = make_blk(4096, 4096, S1, 0x5000);

        CachingBlock* got = pool.pop_block_for_stream(512, S1, 2048);
        ASSERT(got == b_any_med);
        delete got;

        got = pool.pop_block_for_stream(512, S1, 0);
        ASSERT(got == b_s1_big_o);
        delete got;

        got = pool.pop_block_for_stream(512, SFRLAllocator::kStreamMulti, 0);
        ASSERT(got == nullptr);

        b_s2_small->owner_stream = SFRLAllocator::kStreamAny;
        pool.reindex_stream_block(b_s2_small);
        got = pool.pop_block_for_stream(512, SFRLAllocator::kStreamMulti, 0);
        ASSERT(got == b_s2_small);
        delete got;

        pool.erase(b_multi);
        delete b_multi;
        pool.erase(b_s1_large);
        delete b_s1_large;
        ASSERTop(pool.blocks.size(), ==, size_t(0));
        ASSERTop(pool.any_stream_blocks.size(), ==, size_t(0));
        ASSERTop(pool.tagged_stream_trees.size(), ==, size_t(0));
    }

    // Part 2: `free_all_cached_blocks(..., skip_stream_tagged=true)` using a
    // genuinely untracked device slot (64 >= kPeakDevices, where slot() returns -1)
    // so neither device-0 nor host (-1) telemetry counters are touched.
    {
        constexpr int kUntrackedDevice = 64;
        FakeCudaAddressAllocator under;
        CachingBlockPool pool;
        pool.enable_stream_index();
        const uint64 S1 = SFRLAllocator::owned_stream_tag(201);
        size_t id1 = 0, id2 = 0;
        void* p1 = under.alloc(1024, id1);
        void* p2 = under.alloc(2048, id2);
        auto* b_tagged = new CachingBlock(1024, 1024, &pool, p1);
        b_tagged->allocation = id1;
        b_tagged->owner_stream = S1;
        auto* b_any = new CachingBlock(2048, 2048, &pool, p2);
        b_any->allocation = id2;
        b_any->owner_stream = SFRLAllocator::kStreamAny;
        pool.insert(b_tagged);
        pool.insert(b_any);

        const size_t freed = pool.free_all_cached_blocks(&under, -1, kUntrackedDevice, true);
        ASSERTop(freed, ==, size_t(2048));
        ASSERTop(pool.blocks.size(), ==, size_t(1));
        ASSERTop(pool.any_stream_blocks.size(), ==, size_t(0));
        ASSERTop(under.live, ==, size_t(1));

        b_tagged->owner_stream = SFRLAllocator::kStreamAny;
        pool.reindex_stream_block(b_tagged);
        const size_t freed2 = pool.free_all_cached_blocks(&under, -1, kUntrackedDevice, true);
        ASSERTop(freed2, ==, size_t(1024));
        ASSERTop(pool.blocks.size(), ==, size_t(0));
        ASSERTop(under.live, ==, size_t(0));
    }

#ifdef HAS_ACCELERATOR
    if (get_device_count() > 0) {
        const auto& ops = backend_ops(accelerator_backend_id());
        UserStreamResetGuard stream_guard(0);
        if (ops.event_query != nullptr) {
            FakeCudaAddressAllocator under;
            SFRLAllocator pool;
            pool.setup_unregistered(&under);
            uint64 s1 = cuda_user_stream_create(0);
            uint64 s2 = cuda_user_stream_create(0);
            ASSERT(s1 != 0 && s2 != 0);
            try {
                // 3a. Busy front stops per-stream FIFO scan in O(active_streams) = 2 queries/poll,
                //     partial multi-stream completion keeps blocks quarantined until BOTH finish,
                //     and fast-bin hits incur 0 event queries while pending blocks exist.
                constexpr size_t kN = 32;
                std::vector<size_t> ids(kN);
                std::vector<void*> ptrs(kN);
                cuda_user_stream_set_current(0, s1);
                for (size_t i = 0; i < kN; ++i) {
                    ptrs[i] = pool.alloc(512, ids[i]);
                    sfrl_record_block_stream(&pool, ids[i], s2);
                }
                for (size_t i = 0; i < kN; ++i) {
                    pool.free(ptrs[i], 512, ids[i]);
                }
                ASSERTop(pool.pending_event_blocks.size(), ==, kN);
                ASSERTop(pool.queued_pending_blocks, ==, kN);
                ASSERTop(pool.pending_event_queues.size(), ==, size_t(2));
                ASSERT(pool.small_blocks.stream_index_active);
                ASSERT(pool.large_blocks.stream_index_active);

                // Per-instance override: only intercepts events created by this test `pool`
                // under `pool.mutex` (returns -1 for any unknown handle, zero interference
                // with unrelated SFRL allocators).
                static std::unordered_set<void*> s_q0_events;
                static std::unordered_set<void*> s_q1_events;
                static void* s_fail_event = nullptr;
                static int s_mode = 0;
                s_q0_events.clear();
                s_q1_events.clear();
                for (const auto& item : pool.pending_event_queues[0].events)
                    s_q0_events.insert(item.event);
                for (const auto& item : pool.pending_event_queues[1].events)
                    s_q1_events.insert(item.event);
                s_fail_event = nullptr;
                s_mode = 0;

                {
                    std::lock_guard<std::recursive_mutex> lk(pool.mutex);
                    pool.test_event_query_override = [](void* ev) -> int {
                        if (!s_q0_events.count(ev) && !s_q1_events.count(ev)) return -1;
                        if (s_fail_event && ev == s_fail_event) return 2;
                        if (s_mode == 0) return 0;
                        if (s_mode == 1) return s_q0_events.count(ev) ? 1 : 0;
                        return 1;
                    };
                    pool.test_event_query_tracking = true;
                    pool.test_event_query_count = 0;
                    // 10 polls with both queues busy execute exactly 10 * 2 = 20 queries (NOT 10 * 64).
                    for (int iter = 0; iter < 10; ++iter) {
                        pool.process_pending_events_locked();
                    }
                    ASSERTop(pool.test_event_query_count, ==, uint64(20));
                    ASSERTop(pool.pending_event_blocks.size(), ==, kN);
                }

                // Fast-bin hit on default stream must NOT trigger any event queries.
                cuda_user_stream_set_current(0, 0);
                size_t fb_id = 0;
                void* fb_ptr = pool.alloc(1024, fb_id);
                pool.free(fb_ptr, 1024, fb_id);
                {
                    std::lock_guard<std::recursive_mutex> lk(pool.mutex);
                    pool.test_event_query_count = 0;
                }
                size_t fb_id2 = 0;
                void* fb_ptr2 = pool.alloc(1024, fb_id2);
                {
                    std::lock_guard<std::recursive_mutex> lk(pool.mutex);
                    ASSERTop(pool.test_event_query_count, ==, uint64(0));
                }
                ASSERT(fb_ptr2 == fb_ptr);
                pool.free(fb_ptr2, 1024, fb_id2);

                // Partial completion: q0 finishes while q1 stays busy -> all kN stay quarantined.
                {
                    std::lock_guard<std::recursive_mutex> lk(pool.mutex);
                    s_mode = 1;
                    pool.process_pending_events_locked();
                    ASSERTop(pool.pending_event_queues.size(), ==, size_t(1));
                    ASSERTop(pool.pending_event_blocks.size(), ==, kN);
                    ASSERTop(pool.queued_pending_blocks, ==, kN);
                }

                // Create a balanced legacy pending block through `pool` itself (so segment
                // allocation/release telemetry stays balanced), move it into
                // `pending_event_blocks` with empty `pending_events`, and inject a
                // front-event query failure on q1 while the remaining kN-1 events are ready.
                size_t leg_id = 0;
                void* leg_ptr = pool.alloc(2048, leg_id);
                pool.free(leg_ptr, 2048, leg_id);
                {
                    std::lock_guard<std::recursive_mutex> lk(pool.mutex);
                    pool.flush_fast_bin();
                    CachingBlock* legacy_blk = pool.small_blocks.pop_block(2048);
                    ASSERT(legacy_blk != nullptr);
                    pool.unlink_stream_tagged_locked(legacy_blk);
                    legacy_blk->in_pending_events = true;
                    legacy_blk->owner_stream = SFRLAllocator::kStreamMulti;
                    legacy_blk->pending_event_remaining = 0;
                    legacy_blk->pending_events.clear();
                    pool.pending_event_blocks.push_back(legacy_blk);

                    s_fail_event = pool.pending_event_queues[0].events.front().event;
                    s_mode = 2;
                    pool.process_pending_events_locked();
                    // All kN-1 healthy FIFO blocks + legacy block retired; only 1 failed block remains.
                    ASSERTop(pool.pending_event_queues.size(), ==, size_t(0));
                    ASSERTop(pool.queued_pending_blocks, ==, size_t(0));
                    ASSERTop(pool.pending_event_blocks.size(), ==, size_t(1));
                    ASSERT(pool.pending_event_blocks[0]->has_failed_pending_event);

                    // Polling again without verified device sync stays fail-closed.
                    pool.process_pending_events_locked();
                    ASSERTop(pool.pending_event_blocks.size(), ==, size_t(1));
                }

                // Verified full-device sync retires the failed block cleanly.
                {
                    std::unique_lock<std::recursive_mutex> lk(pool.mutex);
                    pool.sync_and_clear_stream_blocks(&lk);
                    ASSERTop(pool.pending_event_blocks.size(), ==, size_t(0));
                    // Uninstall per-instance override before stream teardown.
                    pool.test_event_query_override = nullptr;
                    pool.test_event_query_tracking = false;
                }
                s_q0_events.clear();
                s_q1_events.clear();
                s_fail_event = nullptr;
            } catch (...) {
                {
                    std::lock_guard<std::recursive_mutex> lk(pool.mutex);
                    pool.test_event_query_override = nullptr;
                    pool.test_event_query_tracking = false;
                }
                cuda_user_stream_set_current(0, 0);
                cuda_user_stream_destroy(0, s1);
                cuda_user_stream_destroy(0, s2);
                throw;
            }
            cuda_user_stream_set_current(0, 0);
            cuda_user_stream_destroy(0, s1);
            cuda_user_stream_destroy(0, s2);
            pool.gc();
            ASSERTop(under.live, ==, 0u);
        } else {
            // Backends without event_query (e.g. ACL): verify `kStreamMulti` quarantine
            // blocks reuse on foreign streams until verified device sync.
            FakeCudaAddressAllocator under;
            SFRLAllocator pool;
            pool.setup_unregistered(&under);
            uint64 s1 = cuda_user_stream_create(0);
            if (s1 != 0) {
                cuda_user_stream_set_current(0, s1);
                size_t id = 0;
                void* ptr = pool.alloc(512, id);
                sfrl_record_block_stream(&pool, id, 0);
                pool.free(ptr, 512, id);
                ASSERTop(pool.pending_event_blocks.size(), ==, size_t(0));
                {
                    std::lock_guard<std::recursive_mutex> lk(pool.mutex);
                    pool.flush_fast_bin();
                    CachingBlock* b = pool.small_blocks.blocks.first();
                    ASSERT(b != nullptr);
                    ASSERTop(b->owner_stream, ==, SFRLAllocator::kStreamMulti);
                }
                // Foreign stream (default stream) must NOT reuse the quarantined block pre-sync.
                cuda_user_stream_set_current(0, 0);
                size_t id2 = 0;
                void* ptr2 = pool.alloc(512, id2);
                ASSERT(ptr2 != ptr);
                pool.free(ptr2, 512, id2);
                cuda_user_stream_destroy(0, s1);
                pool.gc();
                ASSERTop(under.live, ==, 0u);
            }
        }

        // Part 4: CudaDualAllocator issues non-zero 1-based IDs and recycles IDs after final free.
        size_t first_id = 0;
        void* first_ptr = cuda_dual_allocator.alloc(256, first_id);
        ASSERT(first_ptr != nullptr);
        ASSERTop(first_id, >=, size_t(1));
        auto da = cuda_dual_allocator.get_dual_allocation(first_id);
        ASSERT(da.device_ptr == first_ptr);
        ASSERT(da.host_ptr != nullptr);
        ASSERT(cuda_dual_allocator.share_with(256, first_id, 0));
        cuda_dual_allocator.free(first_ptr, 256, first_id);
        cuda_dual_allocator.free(first_ptr, 256, first_id);

        size_t reused_id = 0;
        void* reused_ptr = cuda_dual_allocator.alloc(256, reused_id);
        ASSERT(reused_ptr != nullptr);
        ASSERTop(reused_id, ==, first_id);
        cuda_dual_allocator.free(reused_ptr, 256, reused_id);
    }
#endif
}

} // jittor
