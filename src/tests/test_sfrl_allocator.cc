// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
    
#include "codegen/opt/kernel_ir.h"
#include "mem/allocator/sfrl_allocator.h"
#include <chrono>
#include <vector>
#include <cstdlib>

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

// The unregistered pool lets telemetry reads observe fast-bin state without
// flushing this pool as a side effect. It still updates ordinary host stats.
static void check_coalesced_run_stats(bool switch_retain) {
    AddressOnlyAllocator underlying;
    SFRLAllocator pool;
    pool.setup_unregistered(&underlying);
    const auto initial = sfrl_device_memory_stats(-1);
    const int n = switch_retain ? 3 : 6;
    size_t ids[6];
    for (int i=0; i<n; ++i) pool.alloc(512, ids[i]);
    const int64 segment = pool.used_memory + pool.unused_memory;
    const auto before_free = sfrl_device_memory_stats(-1);
    for (int i=0; i<n; ++i) {
        pool.retain_free_segments = switch_retain && i != 1;
        pool.free(nullptr, 512, ids[i]);
    }
    pool.retain_free_segments = false;
    pool.gc();
    ASSERTop(underlying.live, ==, 0);
    ASSERTop(pool.used_memory, ==, 0);
    ASSERTop(pool.unused_memory, ==, 0);
    ASSERTop(pool.fast_bin_n, ==, 0);
    const auto after = sfrl_device_memory_stats(-1);
    for (int sub : {sfrl_pool_all, sfrl_pool_small}) {
        auto index = [sub](int stat) { return (stat * 3 + sub) * 4; };
        for (int stat=0; stat<sfrl_stat_count; ++stat)
            ASSERTop(after[index(stat)], ==, initial[index(stat)]);
        const int split = index(sfrl_stat_inactive_split);
        const int bytes = index(sfrl_stat_inactive_split_bytes);
        // Account only real cached fragments, never intermediate merge states.
        ASSERTop(after[split+2]-before_free[split+2], ==, switch_retain ? 2 : 7);
        ASSERTop(after[split+3]-before_free[split+3], ==, switch_retain ? 3 : 8);
        ASSERTop(after[bytes+2]-before_free[bytes+2], ==, switch_retain ? 1024 : 5120);
        ASSERTop(after[bytes+3]-before_free[bytes+3], ==,
                 switch_retain ? segment-512 : segment+2048);
        ASSERTop(after[split+1], ==,
                 std::max(before_free[split+1], initial[split] + (switch_retain ? 3 : 5)));
        ASSERTop(after[bytes+1], ==,
                 std::max(before_free[bytes+1], initial[bytes] + segment - (switch_retain ? 512 : 0)));
        for (int stat : {sfrl_stat_allocation, sfrl_stat_active})
            ASSERTop(after[index(stat)+3]-before_free[index(stat)+3], ==, n);
        for (int stat : {sfrl_stat_allocated_bytes, sfrl_stat_active_bytes, sfrl_stat_requested_bytes})
            ASSERTop(after[index(stat)+3]-before_free[index(stat)+3], ==, n*512);
    }
    for (int stat=0; stat<sfrl_stat_count; ++stat)
        for (int part=0; part<4; ++part) {
            const int i = (stat*3+sfrl_pool_large)*4+part;
            ASSERTop(after[i], ==, initial[i]);
        }
}

JIT_TEST(sfrl_coalesces_fast_free_run_with_exact_stats) {
    check_coalesced_run_stats(false);
}

JIT_TEST(sfrl_coalesces_retain_switch_with_exact_stats) {
    check_coalesced_run_stats(true);
}

JIT_TEST(sfrl_coalesced_run_preserves_live_neighbor_and_share) {
    TailTestAllocator underlying;
    SFRLAllocator pool(&underlying);
    size_t ids[7];
    void* pointers[7];
    for (int i=0; i<7; ++i) pointers[i] = pool.alloc(512, ids[i]);
    for (int i=0; i<6; ++i) pool.free(pointers[i], 512, ids[i]);
    pool.flush_fast_bin();
    ASSERTop(pool.used_memory, ==, 512);
    size_t merged_id;
    void* merged = pool.alloc(6*512, merged_id);
    ASSERT(merged == pointers[0]);
    ASSERT(pool.id_space.get_occupied(ids[6])->memory_ptr == pointers[6]);
    ASSERTop(underlying.allocations, ==, 1);
    ASSERT(pool.share_with(6*512, merged_id, 0));
    pool.free(merged, 6*512, merged_id);
    ASSERTop(pool.used_memory, ==, 7*512);
    pool.free(merged, 6*512, merged_id);
    pool.gc();
    ASSERTop(underlying.releases, ==, 0);
    pool.free(pointers[6], 512, ids[6]);
    pool.gc();
    ASSERTop(underlying.releases, ==, 1);
    ASSERTop(pool.unused_memory, ==, 0);
}

JIT_TEST(sfrl_coalesced_run_keeps_capture_addresses) {
    AddressOnlyAllocator underlying;
    SFRLAllocator pool(&underlying);
    size_t ids[6];
    begin_capture_hold();
    for (int i=0; i<6; ++i) pool.alloc(512, ids[i]);
    for (int i=0; i<6; ++i) pool.free(nullptr, 512, ids[i]);
    pool.gc();
    const size_t live_during_capture = underlying.live;
    auto held = end_capture_hold();
    ASSERTop(live_during_capture, ==, 1);
    ASSERT(!held.empty());
    pool.gc();
    ASSERTop(underlying.live, ==, 1);
    held.clear();
    pool.gc();
    ASSERTop(underlying.live, ==, 0);
    ASSERTop(pool.used_memory, ==, 0);
    ASSERTop(pool.unused_memory, ==, 0);
}

JIT_TEST(sfrl_capture_fences_only_touched_part_of_coalesced_run) {
    TailTestAllocator underlying;
    SFRLAllocator pool(&underlying);
    size_t ids[6];
    void* pointers[6];
    for (int i=0; i<6; ++i) pointers[i] = pool.alloc(512, ids[i]);
    for (int i=0; i<3; ++i) pool.free(pointers[i], 512, ids[i]);
    ASSERTop(pool.fast_bin_n, ==, 3);
    begin_capture_hold();
    // Slow free absorbs three pre-recording fast-bin neighbors. Only this
    // fourth block's address belongs to the recording's touched span.
    pool.free(pointers[3], 512, ids[3]);
    auto held = end_capture_hold();
    ASSERTop(held.size(), ==, 1);
    ASSERT(held[0].allocator == &pool);
    ASSERT(held[0].ptr == pointers[3]);
    ASSERTop(held[0].size, ==, 512);
    size_t reused_id;
    void* reused = pool.alloc(3*512, reused_id);
    ASSERT(reused == pointers[0]);
    pool.free(reused, 3*512, reused_id);
    for (int i=4; i<6; ++i) pool.free(pointers[i], 512, ids[i]);
    pool.gc();
    ASSERTop(underlying.releases, ==, 0);
    ASSERTop(pool.used_memory, ==, 512);
    ASSERT(pool.id_space.get_occupied(held[0].allocation)->memory_ptr == pointers[3]);
    held.clear();
    pool.gc();
    ASSERTop(underlying.releases, ==, 1);
    ASSERTop(pool.used_memory, ==, 0);
    ASSERTop(pool.unused_memory, ==, 0);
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

} // jittor
