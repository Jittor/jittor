// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <sstream>
#include <type_traits>
#include <unordered_set>
#include "utils/log.h"
#include <thread>
#include "mem/allocator/sfrl_allocator.h"
#include "mem/allocator/shared_allocator.h"
#include "mem/allocator/stat_allocator.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/cuda_streams.h"
#include "runtime/graph_capture.h"
#include "runtime/graph_pool.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/profiler/memory_history.h"

namespace jittor {

DEFINE_FLAG(int, use_sfrl_allocator, 1, "Enable sfrl allocator");

namespace {
// One slot per accelerator device, and the last one for the host pools,
// which report device -1.
constexpr int kPeakDevices = 64;
constexpr int kSlots = kPeakDevices + 1;

inline int slot(int device) {
    if (device < 0) return kPeakDevices;
    return device < kPeakDevices ? device : -1;
}

inline int pool_of(const CachingBlock* block) {
    return block->origin_size <= SFRLAllocator::SMALL_BLOCK_SIZE ? sfrl_pool_small : sfrl_pool_large;
}

// A free block that shares its segment with others: memory PyTorch calls
// inactive split, which giving back cached memory cannot release.
inline bool inactive_split(const CachingBlock* b) {
    return b && !b->occupied && (b->prev || b->next);
}

// PyTorch's caching-allocator statistics (`torch.cuda.memory_stats`), per
// device and per pool: each has a current value, its high-water mark, and the
// totals ever added and taken away. A block's pool is its segment's: a small
// segment is the SMALL_BLOCK_SIZE one a request of at most that size gets.
struct PoolStat {
    int64 current = 0, peak = 0, allocated = 0, freed = 0;
};

// One cache-line-aligned telemetry block per device slot (plus host). Guarded
// by a single leaf spinlock so alloc()/free() update all device and pool stats
// with plain non-atomic arithmetic in one lock acquisition instead of 30-60
// atomic RMWs. The lock never calls external code (deadlock-free) and the
// struct is trivially destructible (safe during static exit teardown).
struct alignas(64) SlotTelemetry {
    std::atomic<uint8_t> lock{0};
    int64 live = 0;
    int64 peak = 0;
    int64 allocated = 0;
    int64 reserved = 0;
    int64 reserved_peak = 0;
    // A second high-water mark that a caller restarts for one measurement --
    // what a call holds at its most -- without touching the one
    // `max_memory_allocated` reports.
    int64 window_peak = 0;
    PoolStat stats[sfrl_stat_count][3];
    int64 counters[sfrl_counter_count] = {};

    inline void add_stat_pos(int stat, int pool, int64 delta) noexcept {
        PoolStat& all = stats[stat][sfrl_pool_all];
        PoolStat& sub = stats[stat][pool];
        int64 now_all = all.current + delta;
        all.current = now_all;
        all.allocated += delta;
        if (now_all > all.peak) all.peak = now_all;
        int64 now_sub = sub.current + delta;
        sub.current = now_sub;
        sub.allocated += delta;
        if (now_sub > sub.peak) sub.peak = now_sub;
    }

    inline void add_stat_neg(int stat, int pool, int64 mag) noexcept {
        PoolStat& all = stats[stat][sfrl_pool_all];
        PoolStat& sub = stats[stat][pool];
        all.current -= mag;
        all.freed += mag;
        sub.current -= mag;
        sub.freed += mag;
    }

    inline void add_counter(int counter) noexcept {
        counters[counter] += 1;
    }

    inline void add_inactive_split_pos(int pool, int64 size) noexcept {
        add_stat_pos(sfrl_stat_inactive_split, pool, 1);
        if (size) add_stat_pos(sfrl_stat_inactive_split_bytes, pool, size);
    }

    inline void add_inactive_split_neg(int pool, int64 size) noexcept {
        add_stat_neg(sfrl_stat_inactive_split, pool, 1);
        if (size) add_stat_neg(sfrl_stat_inactive_split_bytes, pool, size);
    }

    inline void add_block_pos(int pool, int64 size, int64 requested) noexcept {
        add_stat_pos(sfrl_stat_allocation, pool, 1);
        add_stat_pos(sfrl_stat_active, pool, 1);
        if (size) {
            add_stat_pos(sfrl_stat_allocated_bytes, pool, size);
            add_stat_pos(sfrl_stat_active_bytes, pool, size);
        }
        if (requested) add_stat_pos(sfrl_stat_requested_bytes, pool, requested);
    }

    inline void add_block_neg(int pool, int64 size, int64 requested) noexcept {
        add_stat_neg(sfrl_stat_allocation, pool, 1);
        add_stat_neg(sfrl_stat_active, pool, 1);
        if (size) {
            add_stat_neg(sfrl_stat_allocated_bytes, pool, size);
            add_stat_neg(sfrl_stat_active_bytes, pool, size);
        }
        if (requested) add_stat_neg(sfrl_stat_requested_bytes, pool, requested);
    }

    inline void add_device_alloc(int64 bytes) noexcept {
        allocated += bytes;
        int64 now = (live += bytes);
        if (now > peak) peak = now;
        if (now > window_peak) window_peak = now;
    }

    inline void add_device_free(int64 bytes) noexcept {
        live -= bytes;
    }

    inline void add_device_reserve(int64 bytes) noexcept {
        int64 now = (reserved += bytes);
        if (now > reserved_peak) reserved_peak = now;
    }
};

static_assert(std::is_trivially_destructible<SlotTelemetry>::value,
              "SlotTelemetry must be trivially destructible");

SlotTelemetry telemetry[kSlots];

struct SlotGuard {
    SlotTelemetry& slot_ref;
    explicit inline SlotGuard(SlotTelemetry& s) noexcept : slot_ref(s) {
        if (PREDICT_BRANCH_NOT_TAKEN(slot_ref.lock.exchange(1, std::memory_order_acquire))) {
            int spins = 0;
            do {
                while (slot_ref.lock.load(std::memory_order_relaxed)) {
                    #if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
                    #elif defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
                    #endif
                    if (++spins > 64) {
                        std::this_thread::yield();
                        spins = 0;
                    }
                }
            } while (slot_ref.lock.exchange(1, std::memory_order_acquire));
        }
    }
    inline ~SlotGuard() noexcept {
        slot_ref.lock.store(0, std::memory_order_release);
    }
    SlotGuard(const SlotGuard&) = delete;
    SlotGuard& operator=(const SlotGuard&) = delete;
};

void note_counter(int device, int counter) {
    int s = slot(device);
    if (s < 0) return;
    SlotGuard guard(telemetry[s]);
    telemetry[s].add_counter(counter);
}

void note_segment_allocated(int device, int pool, int64 bytes) {
    int s = slot(device);
    if (s < 0) return;
    SlotGuard guard(telemetry[s]);
    auto& st = telemetry[s];
    st.add_device_reserve(bytes);
    st.add_counter(sfrl_counter_device_alloc);
    st.add_stat_pos(sfrl_stat_segment, pool, 1);
    if (bytes) st.add_stat_pos(sfrl_stat_reserved_bytes, pool, bytes);
}

void note_segment_released(int device, const CachingBlock* segment) noexcept {
    int s = slot(device);
    if (s < 0) return;
    int pool = pool_of(segment);
    int64 bytes = (int64)segment->size;
    SlotGuard guard(telemetry[s]);
    auto& st = telemetry[s];
    st.add_device_reserve(-bytes);
    st.add_counter(sfrl_counter_device_free);
    st.add_stat_neg(sfrl_stat_segment, pool, 1);
    if (bytes) st.add_stat_neg(sfrl_stat_reserved_bytes, pool, bytes);
}

inline void record_block_alloc(
    int device, int pool, int64 blk_size, int64 blk_requested,
    int64 popped_split_size, int64 rest_split_size
) {
    int s = slot(device);
    if (s < 0) return;
    SlotGuard guard(telemetry[s]);
    auto& st = telemetry[s];
    if (popped_split_size >= 0) st.add_inactive_split_neg(pool, popped_split_size);
    if (rest_split_size >= 0) st.add_inactive_split_pos(pool, rest_split_size);
    st.add_block_pos(pool, blk_size, blk_requested);
    st.add_device_alloc(blk_size);
}

inline void record_block_free(
    int device, int pool, int64 blk_size, int64 blk_requested,
    int64 merged_neg_count, int64 merged_neg_bytes, int64 merged_split_size
) {
    int s = slot(device);
    if (s < 0) return;
    SlotGuard guard(telemetry[s]);
    auto& st = telemetry[s];
    st.add_device_free(blk_size);
    st.add_block_neg(pool, blk_size, blk_requested);
    if (merged_neg_count > 0) {
        st.add_stat_neg(sfrl_stat_inactive_split, pool, merged_neg_count);
        if (merged_neg_bytes > 0)
            st.add_stat_neg(sfrl_stat_inactive_split_bytes, pool, merged_neg_bytes);
    }
    if (merged_split_size >= 0) st.add_inactive_split_pos(pool, merged_split_size);
}

inline void record_inactive_split_merge(
    int device, int pool,
    int64 neg_count, int64 neg_bytes, int64 merged_split_size
) {
    int s = slot(device);
    if (s < 0) return;
    SlotGuard guard(telemetry[s]);
    auto& st = telemetry[s];
    if (neg_count > 0) {
        st.add_stat_neg(sfrl_stat_inactive_split, pool, neg_count);
        if (neg_bytes > 0)
            st.add_stat_neg(sfrl_stat_inactive_split_bytes, pool, neg_bytes);
    }
    if (merged_split_size >= 0) st.add_inactive_split_pos(pool, merged_split_size);
}

inline void record_fence_carve(
    int device, int pool, int64 blk_size,
    int64 old_split_size, int64 left_split_size, int64 right_split_size
) {
    int s = slot(device);
    if (s < 0) return;
    SlotGuard guard(telemetry[s]);
    auto& st = telemetry[s];
    if (old_split_size >= 0) st.add_inactive_split_neg(pool, old_split_size);
    if (left_split_size >= 0) st.add_inactive_split_pos(pool, left_split_size);
    if (right_split_size >= 0) st.add_inactive_split_pos(pool, right_split_size);
    st.add_block_pos(pool, blk_size, blk_size);
    st.add_device_alloc(blk_size);
}
} // namespace

int64 sfrl_device_live_bytes(int device) {
    int s = slot(device);
    if (s < 0) return 0;
    SlotGuard guard(telemetry[s]);
    return telemetry[s].live;
}

int64 sfrl_device_peak_bytes(int device) {
    int s = slot(device);
    if (s < 0) return 0;
    SlotGuard guard(telemetry[s]);
    return telemetry[s].peak;
}

void sfrl_reset_device_peak(int device) {
    int s = slot(device);
    if (s < 0) return;
    SlotGuard guard(telemetry[s]);
    auto& st = telemetry[s];
    st.peak = st.live;
    st.reserved_peak = st.reserved;
    for (auto& stat : st.stats)
        for (auto& p : stat) p.peak = p.current;
}

void sfrl_reset_device_accumulated(int device) {
    int s = slot(device);
    if (s < 0) return;
    SlotGuard guard(telemetry[s]);
    auto& st = telemetry[s];
    for (auto& stat : st.stats)
        for (auto& p : stat) { p.allocated = 0; p.freed = 0; }
    for (auto& c : st.counters) c = 0;
}

static void flush_all_sfrl_fast_bins(int device) {
    std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
    for (auto* a : SFRLAllocator::sfrl_allocators) {
        if (device >= 0 && a->device() != device) continue;
        std::unique_lock<std::recursive_mutex> lk(a->mutex, std::try_to_lock);
        if (lk.owns_lock()) a->flush_fast_bin();
    }
}

vector<int64> sfrl_device_memory_stats(int device) {
    flush_all_sfrl_fast_bins(device);
    vector<int64> out;
    int s = slot(device);
    if (s < 0) return out;
    out.reserve(sfrl_stat_count * 3 * 4 + sfrl_counter_count);
    SlotGuard guard(telemetry[s]);
    const auto& st = telemetry[s];
    for (const auto& stat : st.stats)
        for (const auto& p : stat) {
            out.push_back(p.current);
            out.push_back(p.peak);
            out.push_back(p.allocated);
            out.push_back(p.freed);
        }
    for (int64 c : st.counters) out.push_back(c);
    return out;
}

int64 sfrl_device_reserved_bytes(int device) {
    int s = slot(device);
    if (s < 0) return 0;
    SlotGuard guard(telemetry[s]);
    return telemetry[s].reserved;
}

int64 sfrl_device_reserved_peak_bytes(int device) {
    int s = slot(device);
    if (s < 0) return 0;
    SlotGuard guard(telemetry[s]);
    return telemetry[s].reserved_peak;
}

int64 sfrl_device_window_start(int device) {
    int s = slot(device);
    if (s < 0) return 0;
    SlotGuard guard(telemetry[s]);
    int64 live = telemetry[s].live;
    telemetry[s].window_peak = live;
    return live;
}

int64 sfrl_device_window_peak(int device) {
    int s = slot(device);
    if (s < 0) return 0;
    SlotGuard guard(telemetry[s]);
    return telemetry[s].window_peak;
}

int64 sfrl_device_allocated_bytes(int device) {
    int s = slot(device);
    if (s < 0) return 0;
    SlotGuard guard(telemetry[s]);
    return telemetry[s].allocated;
}
DEFINE_FLAG(int64, sfrl_large_block_size_device, 20971520, "The segment a device request up to half this size is carved from; larger requests get a segment of their own, rounded to 2 MB. PyTorch packs 1-10 MB requests into 20 MB segments; at 5 MB each mid-sized tensor took a segment of its own and left a tail only something smaller could use: the SD1.5 UNet's 686 half-precision weights reserved 1818 MB for 1640 MB of data (PyTorch 1702), and its sampling process peaked 2.76 GB against 2.52 at 20 MB. Only affects devices.");
constexpr int64 sfrl_large_block_size_cpu=5242880;
DEFINE_FLAG(int, sfrl_trim_before_grow, 1, "Before a device pool takes a new segment that would make it hold more than it ever has, hand back segments it holds entirely free and has not used for a while (see SFRLAllocator::trim_before_growing). A ResNet-50 training step reserved 6.40 GB for a 5.51 GB peak without it; no segment moves once the pool has settled.");

//CachingBlock
CachingBlock::CachingBlock(size_t size, size_t origin_size) : 
    size(size), origin_size(origin_size), id(0), allocation(0), share_times(0), memory_ptr(nullptr), blocks(nullptr), prev(nullptr), next(nullptr), rb_left(nullptr), rb_right(nullptr), rb_parent(nullptr), rb_red(false), in_pool(false), occupied(false) {}

CachingBlock::CachingBlock(size_t size, size_t origin_size, CachingBlockPool* blocks, void* memory_ptr) : 
    size(size), origin_size(origin_size), id(0), allocation(0), share_times(0), memory_ptr(memory_ptr), blocks(blocks), prev(nullptr), next(nullptr), rb_left(nullptr), rb_right(nullptr), rb_parent(nullptr), rb_red(false), in_pool(false), occupied(false) {}

//IntrusiveBlockTreeT (CLRS red-black tree, zero heap allocs)
template <bool UseStreamLinks>
void IntrusiveBlockTreeT<UseStreamLinks>::rotate_left(CachingBlock* x) noexcept {
    CachingBlock* y = L::right(x);
    L::right(x) = L::left(y);
    if (L::left(y)) L::parent(L::left(y)) = x;
    L::parent(y) = L::parent(x);
    if (!L::parent(x)) root = y;
    else if (x == L::left(L::parent(x))) L::left(L::parent(x)) = y;
    else L::right(L::parent(x)) = y;
    L::left(y) = x;
    L::parent(x) = y;
}

template <bool UseStreamLinks>
void IntrusiveBlockTreeT<UseStreamLinks>::rotate_right(CachingBlock* y) noexcept {
    CachingBlock* x = L::left(y);
    L::left(y) = L::right(x);
    if (L::right(x)) L::parent(L::right(x)) = y;
    L::parent(x) = L::parent(y);
    if (!L::parent(y)) root = x;
    else if (y == L::right(L::parent(y))) L::right(L::parent(y)) = x;
    else L::left(L::parent(y)) = x;
    L::right(x) = y;
    L::parent(y) = x;
}

template <bool UseStreamLinks>
void IntrusiveBlockTreeT<UseStreamLinks>::insert(CachingBlock* z) noexcept {
    CachingBlock* y = nullptr;
    CachingBlock* x = root;
    while (x) {
        y = x;
        x = less(z, x) ? L::left(x) : L::right(x);
    }
    L::parent(z) = y;
    L::left(z) = nullptr;
    L::right(z) = nullptr;
    L::red(z) = true;
    L::present(z) = true;
    if (!y) root = z;
    else if (less(z, y)) L::left(y) = z;
    else L::right(y) = z;
    ++count;

    while (L::parent(z) && L::red(L::parent(z))) {
        CachingBlock* p = L::parent(z);
        CachingBlock* g = L::parent(p);
        if (p == L::left(g)) {
            CachingBlock* u = L::right(g);
            if (u && L::red(u)) {
                L::red(p) = false;
                L::red(u) = false;
                L::red(g) = true;
                z = g;
            } else {
                if (z == L::right(p)) {
                    z = p;
                    rotate_left(z);
                    p = L::parent(z);
                    g = L::parent(p);
                }
                L::red(p) = false;
                L::red(g) = true;
                rotate_right(g);
            }
        } else {
            CachingBlock* u = L::left(g);
            if (u && L::red(u)) {
                L::red(p) = false;
                L::red(u) = false;
                L::red(g) = true;
                z = g;
            } else {
                if (z == L::left(p)) {
                    z = p;
                    rotate_right(z);
                    p = L::parent(z);
                    g = L::parent(p);
                }
                L::red(p) = false;
                L::red(g) = true;
                rotate_left(g);
            }
        }
    }
    L::red(root) = false;
}

template <bool UseStreamLinks>
void IntrusiveBlockTreeT<UseStreamLinks>::erase(CachingBlock* z) noexcept {
    if (!z || !L::present(z)) return;
    auto transplant = [&](CachingBlock* u, CachingBlock* v) noexcept {
        if (!L::parent(u)) root = v;
        else if (u == L::left(L::parent(u))) L::left(L::parent(u)) = v;
        else L::right(L::parent(u)) = v;
        if (v) L::parent(v) = L::parent(u);
    };

    CachingBlock* y = z;
    bool y_orig_red = L::red(y);
    CachingBlock* x = nullptr;
    CachingBlock* x_parent = nullptr;

    if (!L::left(z)) {
        x = L::right(z);
        x_parent = L::parent(z);
        transplant(z, L::right(z));
    } else if (!L::right(z)) {
        x = L::left(z);
        x_parent = L::parent(z);
        transplant(z, L::left(z));
    } else {
        y = min_in(L::right(z));
        y_orig_red = L::red(y);
        x = L::right(y);
        if (L::parent(y) == z) {
            x_parent = y;
        } else {
            x_parent = L::parent(y);
            transplant(y, L::right(y));
            L::right(y) = L::right(z);
            L::parent(L::right(y)) = y;
        }
        transplant(z, y);
        L::left(y) = L::left(z);
        L::parent(L::left(y)) = y;
        L::red(y) = L::red(z);
    }

    L::left(z) = nullptr;
    L::right(z) = nullptr;
    L::parent(z) = nullptr;
    L::red(z) = false;
    L::present(z) = false;
    --count;

    if (!y_orig_red) {
        auto is_red = [](CachingBlock* n) noexcept { return n && L::red(n); };
        while (x != root && !is_red(x)) {
            if (!x_parent) break;
            if (x == L::left(x_parent)) {
                CachingBlock* w = L::right(x_parent);
                if (is_red(w)) {
                    L::red(w) = false;
                    L::red(x_parent) = true;
                    rotate_left(x_parent);
                    w = L::right(x_parent);
                }
                if (!w) {
                    x = x_parent;
                    x_parent = L::parent(x);
                } else if (!is_red(L::left(w)) && !is_red(L::right(w))) {
                    L::red(w) = true;
                    x = x_parent;
                    x_parent = L::parent(x);
                } else {
                    if (!is_red(L::right(w))) {
                        if (L::left(w)) L::red(L::left(w)) = false;
                        L::red(w) = true;
                        rotate_right(w);
                        w = L::right(x_parent);
                    }
                    L::red(w) = L::red(x_parent);
                    L::red(x_parent) = false;
                    if (L::right(w)) L::red(L::right(w)) = false;
                    rotate_left(x_parent);
                    x = root;
                    break;
                }
            } else {
                CachingBlock* w = L::left(x_parent);
                if (is_red(w)) {
                    L::red(w) = false;
                    L::red(x_parent) = true;
                    rotate_right(x_parent);
                    w = L::left(x_parent);
                }
                if (!w) {
                    x = x_parent;
                    x_parent = L::parent(x);
                } else if (!is_red(L::right(w)) && !is_red(L::left(w))) {
                    L::red(w) = true;
                    x = x_parent;
                    x_parent = L::parent(x);
                } else {
                    if (!is_red(L::left(w))) {
                        if (L::right(w)) L::red(L::right(w)) = false;
                        L::red(w) = true;
                        rotate_left(w);
                        w = L::left(x_parent);
                    }
                    L::red(w) = L::red(x_parent);
                    L::red(x_parent) = false;
                    if (L::left(w)) L::red(L::left(w)) = false;
                    rotate_right(x_parent);
                    x = root;
                    break;
                }
            }
        }
        if (x) L::red(x) = false;
    }
}

template struct IntrusiveBlockTreeT<false>;
template struct IntrusiveBlockTreeT<true>;

//CachingBlockPool
CachingBlockPool::CachingBlockPool() {

}

CachingBlockPool::~CachingBlockPool() {
    any_stream_blocks.root = nullptr;
    any_stream_blocks.count = 0;
    tagged_stream_trees.clear();
    stream_index_active = false;
    CachingBlock* cur = blocks.root;
    while (cur) {
        if (cur->rb_left) {
            cur = cur->rb_left;
        } else if (cur->rb_right) {
            cur = cur->rb_right;
        } else {
            CachingBlock* p = cur->rb_parent;
            if (p) {
                if (p->rb_left == cur) p->rb_left = nullptr;
                else p->rb_right = nullptr;
            }
            delete cur;
            cur = p;
        }
    }
    blocks.root = nullptr;
    blocks.count = 0;
}

// TEMP DIAGNOSTIC (the shared-parameter storage race): gate for the per-id event log below.
static bool ki007_trace_on() {
    static const bool on = getenv("KI007_TRACE") != nullptr;
    return on;
}

//BlockIdSpace
size_t BlockIdSpace::new_block_id() {
    if (!free_ids.empty()) {
        size_t id = free_ids.back();
        free_ids.pop_back();
        if (PREDICT_BRANCH_NOT_TAKEN(ki007_trace_on())) note(id, "reissued", 0);
        return id;
    }
    ASSERT(tot_block_id < ID_LIMIT - 1) << "block id limit extended:" << tot_block_id
        << "allocations live at once in one allocator.";
    if (PREDICT_BRANCH_NOT_TAKEN(ki007_trace_on())) note(tot_block_id+1, "fresh_id", 0);
    return ++tot_block_id;
}

void BlockIdSpace::recycle_block_id(size_t id) {
    if (PREDICT_BRANCH_NOT_TAKEN(ki007_trace_on())) note(id, "recycle", 0);
    free_ids.push_back(id);
}

// The table is grown, never pre-reserved: it only has to be as long as the
// largest id this instance has handed out. New slots are value-initialized to
// nullptr so an id that was never used reads as "not found".
void BlockIdSpace::set_occupied(size_t id, CachingBlock* block) {
    ASSERT(id > 0 && id < ID_LIMIT) << "allocation id out of range:" << id;
    if (PREDICT_BRANCH_NOT_TAKEN(ki007_trace_on()))
        note(id, "set_occupied", block->size);
    if (occupied_id_mapper.size() <= id)
        occupied_id_mapper.resize(id+1, nullptr);
    occupied_id_mapper[id] = block;
}

// Caller holds the owning allocator's lock, as for every member here.
void BlockIdSpace::note(size_t id, const char* what, size_t size) {
    std::stringstream line;
    line << what << "(size=" << size << ", thread=" << std::this_thread::get_id() << ")";
    auto& events = id_events[id];
    if (events.size() >= 8) events.erase(events.begin());
    events.push_back(line.str());
}

// Ids start at 1, so slot 0 is never a live allocation; validating the range
// before indexing keeps an out-of-range allocation (a leftover byte offset from
// share_with, say, or an id handed out by a *different* allocator's id space)
// from reading past the end of the table.
CachingBlock* BlockIdSpace::get_occupied(size_t allocation) {
    ASSERT(allocation > 0 && allocation < ID_LIMIT)
        << "allocation id out of range:" << allocation;
    CachingBlock* block = allocation < occupied_id_mapper.size()
        ? occupied_id_mapper[allocation] : nullptr;
    if (PREDICT_BRANCH_NOT_TAKEN(block == nullptr)) {
        std::stringstream extra;
        extra << "allocation not found:" << allocation
            << " (table size " << occupied_id_mapper.size()
            << ", ids handed out " << tot_block_id
            << ", recycled ids waiting " << free_ids.size() << ")";
        if (ki007_trace_on()) {
            auto it = id_events.find(allocation);
            if (it == id_events.end())
                extra << " -- this id space has no record of it at all,"
                         " so it was never handed out here";
            else
                for (auto& e : it->second) extra << "\n    " << e;
            // Who is issuing *this* free. The ledger says who released the id
            // before; this says who is releasing it again, and the two
            // together are what pinned the shared-parameter storage race.
            print_trace();
        } else {
            extra << ". Set KI007_TRACE=1 to record who released it.";
        }
        LOGf << extra.str();
    }
    return block;
}

CachingBlock* BlockIdSpace::erase_occupied_checked(size_t allocation, CachingBlock* block) {
    occupied_id_mapper[allocation] = nullptr;
    if (PREDICT_BRANCH_NOT_TAKEN(ki007_trace_on()))
        note(allocation, "erase_occupied", block->size);
    recycle_block_id(allocation);
    return block;
}

CachingBlock* BlockIdSpace::erase_occupied(size_t allocation) {
    CachingBlock* block = get_occupied(allocation);
    return erase_occupied_checked(allocation, block);
}

void CachingBlockPool::disable_stream_index() noexcept {
    if (!stream_index_active && any_stream_blocks.empty() && tagged_stream_trees.empty())
        return;
    for (CachingBlock* cur = blocks.first(); cur; cur = IntrusiveBlockTree::next_node(cur)) {
        cur->sb_left = nullptr;
        cur->sb_right = nullptr;
        cur->sb_parent = nullptr;
        cur->sb_red = false;
        cur->in_stream_pool = false;
        cur->stream_pool_tag = 0;
    }
    any_stream_blocks.root = nullptr;
    any_stream_blocks.count = 0;
    tagged_stream_trees.clear();
    stream_index_active = false;
}

void CachingBlockPool::insert_stream_index(CachingBlock* block) noexcept {
    if (!stream_index_active || !block || block->in_stream_pool) return;
    const uint64 tag = block->owner_stream;
    if (tag == SFRLAllocator::kStreamMulti) return;
    if (tag == SFRLAllocator::kStreamAny) {
        block->stream_pool_tag = SFRLAllocator::kStreamAny;
        any_stream_blocks.insert(block);
        return;
    }
    for (auto& bucket : tagged_stream_trees) {
        if (bucket.stream_tag == tag) {
            block->stream_pool_tag = tag;
            bucket.tree.insert(block);
            return;
        }
    }
    try {
        tagged_stream_trees.push_back(StreamTreeBucket{tag, IntrusiveStreamTree{}});
        block->stream_pool_tag = tag;
        tagged_stream_trees.back().tree.insert(block);
    } catch (...) {
        // Fail open to global-tree linear scan on host OOM so free() stays noexcept.
        disable_stream_index();
    }
}

void CachingBlockPool::erase_stream_index(CachingBlock* block) noexcept {
    if (!block || !block->in_stream_pool) return;
    const uint64 tag = block->stream_pool_tag;
    block->stream_pool_tag = 0;
    if (tag == SFRLAllocator::kStreamAny) {
        any_stream_blocks.erase(block);
        return;
    }
    for (size_t i = 0; i < tagged_stream_trees.size(); ++i) {
        if (tagged_stream_trees[i].stream_tag == tag) {
            tagged_stream_trees[i].tree.erase(block);
            if (tagged_stream_trees[i].tree.empty()) {
                if (i + 1 != tagged_stream_trees.size())
                    tagged_stream_trees[i] = tagged_stream_trees.back();
                tagged_stream_trees.pop_back();
            }
            return;
        }
    }
    block->sb_left = nullptr;
    block->sb_right = nullptr;
    block->sb_parent = nullptr;
    block->sb_red = false;
    block->in_stream_pool = false;
}

void CachingBlockPool::reindex_stream_block(CachingBlock* block) noexcept {
    if (!stream_index_active || !block || !block->in_pool) return;
    if (block->in_stream_pool && block->stream_pool_tag == block->owner_stream) return;
    erase_stream_index(block);
    insert_stream_index(block);
}

void CachingBlockPool::enable_stream_index() noexcept {
    if (stream_index_active) return;
    stream_index_active = true;
    for (CachingBlock* cur = blocks.first(); cur; cur = IntrusiveBlockTree::next_node(cur)) {
        insert_stream_index(cur);
        if (!stream_index_active) return;
    }
}

void CachingBlockPool::insert(CachingBlock* block) {
    blocks.insert(block);
    if (PREDICT_BRANCH_NOT_TAKEN(stream_index_active)) {
        insert_stream_index(block);
    }
}

void CachingBlockPool::erase(CachingBlock* block) noexcept {
    if (PREDICT_BRANCH_NOT_TAKEN(block && block->in_stream_pool)) {
        erase_stream_index(block);
    }
    blocks.erase(block);
}

size_t CachingBlockPool::insert_occupied(CachingBlock* block) {
    size_t id = ids->new_block_id();
    block->id = id;
    ids->set_occupied(id, block);
    return id;
}

CachingBlock* CachingBlockPool::pop_block(size_t size) {
    CachingBlock* block = blocks.lower_bound(size);
    if (block) {
        erase(block);
    }
    return block;
}

CachingBlock* CachingBlockPool::pop_block_max_origin(size_t size, size_t max_origin) {
    CachingBlock* cur = blocks.lower_bound(size);
    while (cur && cur->size <= max_origin) {
        if (cur->origin_size <= max_origin) {
            erase(cur);
            return cur;
        }
        cur = IntrusiveBlockTree::next_node(cur);
    }
    return nullptr;
}

namespace {

// Giant-stranding predicate used by `take_cached` to keep giant whole segments
// intact below pressure so a small request does not strand >= half a huge buffer.
static inline bool is_giant_stranding_split(
        size_t seg_size, size_t aligned_req, size_t device_capacity) noexcept {
    if (!device_capacity || seg_size <= aligned_req) return false;
    const size_t slack = seg_size - aligned_req;
    return slack >= seg_size / 2 && slack >= device_capacity / 32;
}

template <typename RejectFn>
static CachingBlock* pop_block_for_stream_pred(
        CachingBlockPool* pool, size_t size, uint64 cur_stream,
        size_t max_origin, RejectFn&& reject) {
    auto find_in = [&](const IntrusiveStreamTree& tree) -> CachingBlock* {
        CachingBlock* cur = tree.lower_bound(size);
        while (cur) {
            if (max_origin > 0) {
                if (cur->size > max_origin) return nullptr;
                if (cur->origin_size <= max_origin && !reject(cur)) return cur;
            } else {
                if (!reject(cur)) return cur;
            }
            cur = IntrusiveStreamTree::next_node(cur);
        }
        return nullptr;
    };
    CachingBlock* best = find_in(pool->any_stream_blocks);
    if (cur_stream != SFRLAllocator::kStreamMulti
            && cur_stream != SFRLAllocator::kStreamAny) {
        for (const auto& bucket : pool->tagged_stream_trees) {
            if (bucket.stream_tag == cur_stream) {
                CachingBlock* own = find_in(bucket.tree);
                if (own && (!best || IntrusiveBlockTree::less(own, best))) {
                    best = own;
                }
                break;
            }
        }
    }
    if (best) pool->erase(best);
    return best;
}

}  // namespace

CachingBlock* CachingBlockPool::pop_block_for_stream(
        size_t size, uint64 cur_stream, size_t max_origin) {
    return pop_block_for_stream_pred(
        this, size, cur_stream, max_origin,
        [](const CachingBlock*) noexcept { return false; });
}

CachingBlock* SFRLAllocator::new_block(size_t size, size_t origin_size, CachingBlockPool* blocks, void* memory_ptr) {
    if (!block_freelist.empty()) {
        CachingBlock* b = block_freelist.back();
        block_freelist.pop_back();
        b->size = size;
        b->origin_size = origin_size;
        b->id = 0;
        b->allocation = 0;
        b->share_times = 0;
        b->requested = 0;
        b->memory_ptr = memory_ptr;
        b->blocks = blocks;
        b->prev = nullptr;
        b->next = nullptr;
        b->rb_left = nullptr;
        b->rb_right = nullptr;
        b->rb_parent = nullptr;
        b->rb_red = false;
        b->in_pool = false;
        b->sb_left = nullptr;
        b->sb_right = nullptr;
        b->sb_parent = nullptr;
        b->sb_red = false;
        b->in_stream_pool = false;
        b->stream_pool_tag = 0;
        b->occupied = false;
        b->in_fast_bin = false;
        b->freed_at = 0;
        b->owner_stream = kStreamAny;
        b->use_epoch = 0;
        b->in_pending_events = false;
        b->pending_event_idx = ~size_t(0);
        b->pending_event_remaining = 0;
        b->has_failed_pending_event = false;
        b->stream_tagged_prev = nullptr;
        b->stream_tagged_next = nullptr;
        b->in_stream_tagged_list = false;
        b->recorded_streams.clear();
        b->pending_events.clear();
        return b;
    }
    return new CachingBlock(size, origin_size, blocks, memory_ptr);
}

void SFRLAllocator::recycle_block(CachingBlock* block) {
    unlink_stream_tagged_locked(block);
    block->recorded_streams.clear();
    block->pending_events.clear();
    block->in_pending_events = false;
    block->pending_event_idx = ~size_t(0);
    block->pending_event_remaining = 0;
    block->has_failed_pending_event = false;
    block->sb_left = nullptr;
    block->sb_right = nullptr;
    block->sb_parent = nullptr;
    block->sb_red = false;
    block->in_stream_pool = false;
    block->stream_pool_tag = 0;
    if (block_freelist.size() < BLOCK_FREELIST_CAP) {
        block_freelist.push_back(block);
    } else {
        delete block;
    }
}

constexpr size_t SFRLAllocator::BLOCK_FREELIST_CAP;
constexpr uint64 SFRLAllocator::kStreamAny;
constexpr uint64 SFRLAllocator::kStreamMulti;

list<SFRLAllocator*> SFRLAllocator::sfrl_allocators;
std::mutex SFRLAllocator::sfrl_allocators_mu;
static std::atomic<int> g_sfrl_allocators_with_stream_blocks{0};
static std::atomic<uint64> g_sfrl_sync_epoch{1};
static constexpr int kMaxTrackedSyncDevices = 64;
static std::atomic<uint64> g_sfrl_device_synced_epoch[kMaxTrackedSyncDevices]{};

static inline uint64 load_device_synced_epoch(int dev) noexcept {
    if (dev < 0 || dev >= kMaxTrackedSyncDevices) return 0;
    return g_sfrl_device_synced_epoch[dev].load(std::memory_order_acquire);
}

void sfrl_note_device_synced(int device, uint64 sync_epoch) {
    if (device < 0 || device >= kMaxTrackedSyncDevices) return;
    auto& slot = g_sfrl_device_synced_epoch[device];
    uint64 cur = slot.load(std::memory_order_relaxed);
    while (cur < sync_epoch
            && !slot.compare_exchange_weak(cur, sync_epoch,
                std::memory_order_release, std::memory_order_relaxed)) {
    }
}
static std::atomic<bool> g_sfrl_test_fail_event_create{false};
static std::atomic<void (*)()> g_sfrl_test_unlocked_sync_hook{nullptr};
void sfrl_set_test_fail_event_create(bool fail) {
    g_sfrl_test_fail_event_create.store(fail, std::memory_order_release);
}
void sfrl_set_test_unlocked_sync_hook(void (*hook)()) {
    g_sfrl_test_unlocked_sync_hook.store(hook, std::memory_order_release);
}

//SFRLAllocator
SFRLAllocator::~SFRLAllocator() {
    {
        std::lock_guard<std::mutex> list_lk(sfrl_allocators_mu);
        if (registered) {
            sfrl_allocators.erase(iter);
            registered = false;
        }
    }
    {
        std::unique_lock<std::recursive_mutex> lk(mutex);
        set_stream_blocks_flag_locked(false);
        // Flush fast_bin BEFORE deleting `pending_event_blocks` so adjacent
        // pending blocks still have valid `in_pending_events == true` markers
        // when `evict_fast_block` inspects `block->prev` / `block->next`.
        if (fast_bin_n > 0) {
            flush_fast_bin();
        }
#ifdef HAS_ACCELERATOR
        if (underlying && is_cuda() && device() >= 0) {
            const auto& ops = backend_ops(accelerator_backend_id());
            if (ops.event_destroy) {
                Device dev{ops.id, device()};
                for (auto& q : pending_event_queues) {
                    for (auto& item : q.events) {
                        if (!item.event) continue;
                        try { ops.event_destroy(BackendEvent{dev, item.event}); } catch (...) {}
                    }
                }
                for (CachingBlock* b : pending_event_blocks) {
                    for (void* ev : b->pending_events) {
                        if (!ev) continue;
                        try { ops.event_destroy(BackendEvent{dev, ev}); } catch (...) {}
                    }
                    b->pending_events.clear();
                }
                for (void* ev : event_pool) {
                    if (!ev) continue;
                    try { ops.event_destroy(BackendEvent{dev, ev}); } catch (...) {}
                }
            }
        }
#endif
        pending_event_queues.clear();
        queued_pending_blocks = 0;
        event_pool.clear();
        for (CachingBlock* b : pending_event_blocks) {
            delete b;
        }
        pending_event_blocks.clear();
        stream_tagged_head = nullptr;
        stream_tagged_count = 0;
    }
    for (auto it = occupied_blocks.begin(); it != occupied_blocks.end(); ++it) {
        delete it->second;
    }
    for (CachingBlock* b : block_freelist) {
        delete b;
    }
    block_freelist.clear();
}

const char* SFRLAllocator::name() const {return "sfrl";}

size_t SFRLAllocator::align_size(size_t size) {
    return (size + ALIGN_SIZE - 1) / ALIGN_SIZE * ALIGN_SIZE;
}

void SFRLAllocator::setup_unregistered(Allocator* underlying) {
    this->underlying = underlying;
    if (underlying) {
        cached_flags = underlying->flags();
        cached_device = underlying->device();
        underlying_cached = true;
    } else {
        cached_flags = 0;
        cached_device = -1;
        underlying_cached = false;
    }
}

void SFRLAllocator::register_global_node_locked(list<SFRLAllocator*>& pending_node) noexcept {
    if (underlying && !registered && !pending_node.empty()) {
        sfrl_allocators.splice(sfrl_allocators.begin(), pending_node);
        iter = sfrl_allocators.begin();
        registered = true;
    }
}

void SFRLAllocator::setup(Allocator* underlying) {
    uint64 new_flags = 0;
    int new_device = -1;
    if (underlying) {
        new_flags = underlying->flags();
        new_device = underlying->device();
    }
    std::lock_guard<std::mutex> list_lk(sfrl_allocators_mu);
    this->underlying = underlying;
    if (underlying) {
        cached_flags = new_flags;
        cached_device = new_device;
        underlying_cached = true;
        if (!registered) {
            sfrl_allocators.push_front(this);
            iter = sfrl_allocators.begin();
            registered = true;
        }
    } else {
        if (registered) {
            sfrl_allocators.erase(iter);
            registered = false;
        }
        cached_flags = 0;
        cached_device = -1;
        underlying_cached = false;
    }
}

size_t SFRLAllocator::allocation_size(size_t size) {
    if (size <= SMALL_BLOCK_SIZE)
        return SMALL_BLOCK_SIZE;
    int64 large_block_size = is_cuda() ? sfrl_large_block_size_device : sfrl_large_block_size_cpu;
    int64 align_size = (size + LARGE_ALIGN_SIZE - 1) / LARGE_ALIGN_SIZE * LARGE_ALIGN_SIZE;
    // Only requests up to half a segment share one, as in PyTorch (1-10 MB
    // into 20 MB). Above that a shared segment holds one request and a tail
    // under half its size: BERT-base training, whose activations are 12.6 MB,
    // reserved 4.58 GB for a 3.92 GB peak, against PyTorch's 4.09 for 3.80;
    // 4.13 this way. A DDPM UNet step goes the other way, 4.08 -> 4.31 GB.
    if (size <= (is_cuda() ? large_block_size / 2 : large_block_size)) {
        #ifdef HAS_ACCELERATOR
        if (is_cuda()) {
            // just take all free mem
            size_t available = 0, total = 0;
            auto target = allocation_device(this);
            backend_ops(target.backend).memory_info(target.index, available, total);
            int64 gpu_free = available;
            // left 512MB
            int64 left = 1<<29;
            gpu_free = (gpu_free - left) / LARGE_ALIGN_SIZE * LARGE_ALIGN_SIZE;
            gpu_free = std::min(gpu_free, large_block_size);
            if (gpu_free >= align_size)
                return gpu_free;
            else
                return align_size;
        }
        #endif
        return large_block_size;
    } else
        return align_size;
}

bool SFRLAllocator::should_split(CachingBlock* block, size_t size) {
    // A small tail of a large segment is reusable by the small pool. Keeping
    // it occupied charged almost 1 MiB of waste to slightly-over-1-MiB flat
    // FSDP buffers. split/free both maintain pool ownership by current size.
    return block->size - size >= ALIGN_SIZE;
}

// Caller holds the allocator lock. A physical free cannot be rolled back.
// Commit ownership and both reservation counters before profiling can throw.
static size_t release_whole_segment(CachingBlockPool& pool, CachingBlock* block,
                                    Allocator* underlying, int device, SFRLAllocator* owner) {
    void* address = block->memory_ptr;
    const size_t bytes = block->size;
    if (!owner) { ASSERT(!block->in_stream_tagged_list); }
    underlying->free(address, bytes, block->allocation);
    if (owner) owner->unlink_stream_tagged_locked(block);
    pool.erase(block);
    if (owner) owner->unused_memory -= bytes;
    note_segment_released(device, block);
    // recycle_block may grow its vector. A released descriptor can simply
    // be deleted without allocating anything under memory pressure.
    delete block;

    if (PREDICT_BRANCH_NOT_TAKEN(owner && owner->test_segment_history_override))
        owner->test_segment_history_override(device, address, bytes);
    else if (PREDICT_BRANCH_NOT_TAKEN(memory_history_mode.load(std::memory_order_relaxed)))
        memory_history_segment(mha_segment_free, device, address, bytes);
    return bytes;
}

size_t CachingBlockPool::free_all_cached_blocks(Allocator* underlying, long long free_size,
                                                int device, bool skip_stream_tagged, SFRLAllocator* owner) {
    size_t freed_memory = 0;
    if (skip_stream_tagged && stream_index_active) {
        CachingBlock* cur = any_stream_blocks.first();
        while (cur) {
            if (free_size != -1 && (long long)freed_memory >= free_size)
                break;
            CachingBlock* next = IntrusiveStreamTree::next_node(cur);
            if (!cur->prev && !cur->next) {
                freed_memory += release_whole_segment(*this, cur, underlying, device, owner);
            }
            cur = next;
        }
        return freed_memory;
    }
    CachingBlock* cur = blocks.first();
    while (cur) {
        if (free_size != -1 && (long long)freed_memory >= free_size)
            break;
        CachingBlock* next = IntrusiveBlockTree::next_node(cur);
        if (!cur->prev && !cur->next
                && (!skip_stream_tagged || cur->owner_stream == SFRLAllocator::kStreamAny)) {
            // Hand back the allocation the underlying allocator gave us, not 0:
            // a nested caching allocator below would otherwise be asked to
            // release block id 0, which is never a live allocation.
            freed_memory += release_whole_segment(*this, cur, underlying, device, owner);
        }
        cur = next;
    }
    return freed_memory;
}

void SFRLAllocator::remove_from_fast_bin(CachingBlock* block) {
    if (!block->in_fast_bin) return;
    for (int i = 0; i < fast_bin_n; ++i) {
        if (fast_bin[i] == block) {
            for (int j = i + 1; j < fast_bin_n; ++j) fast_bin[j - 1] = fast_bin[j];
            fast_bin[--fast_bin_n] = nullptr;
            break;
        }
    }
    block->in_fast_bin = false;
}

static inline bool sfrl_can_coalesce_free_neighbor(
        const CachingBlock* dst, const CachingBlock* nbr) noexcept {
    if (!nbr || nbr->occupied || nbr->in_pending_events) return false;
    if (dst->owner_stream == SFRLAllocator::kStreamMulti) return false;
    if (nbr->owner_stream == dst->owner_stream) return true;
    // A non-quarantined stream-tagged block may safely absorb an adjacent
    // retired `kStreamAny` neighbor (e.g. its own split remainder left after a
    // prior device sync), preserving `dst`'s stricter `owner_stream` and
    // `use_epoch` so foreign streams stay isolated while `dst`'s stream
    // recovers whole segments without fragmentation or synchronous trims.
    // Never coalesce the reverse (`kStreamAny` absorbing a tagged block) or
    // touch `kStreamMulti`.
    return dst->owner_stream != SFRLAllocator::kStreamAny
        && nbr->owner_stream == SFRLAllocator::kStreamAny;
}

void SFRLAllocator::evict_fast_block(CachingBlock* block) {
    remove_from_fast_bin(block);
    const int dev = device();
    const int blk_pool = pool_of(block);
    const int64 self_split_size = inactive_split(block) ? (int64)block->size : -1;
    // Coalesce across all contiguous free neighbors: fast_bin defers merging so
    // multiple adjacent blocks can become free before eviction.
    int64 merged_count = 0;
    int64 merged_bytes = 0;
    while (sfrl_can_coalesce_free_neighbor(block, block->prev)) {
        CachingBlock* p = block->prev;
        if (inactive_split(p)) {
            ++merged_count;
            merged_bytes += (int64)p->size;
        }
        if (p->use_epoch > block->use_epoch) block->use_epoch = p->use_epoch;
        try_merge_two_blocks(block, p);
    }
    while (sfrl_can_coalesce_free_neighbor(block, block->next)) {
        CachingBlock* n = block->next;
        if (inactive_split(n)) {
            ++merged_count;
            merged_bytes += (int64)n->size;
        }
        if (n->use_epoch > block->use_epoch) block->use_epoch = n->use_epoch;
        try_merge_two_blocks(block, n);
    }
    const int64 merged_split_size = inactive_split(block) ? (int64)block->size : -1;
    if (merged_count > 0 || self_split_size != merged_split_size) {
        const int64 neg_count = (self_split_size >= 0 ? 1 : 0) + merged_count;
        const int64 neg_bytes = (self_split_size >= 0 ? self_split_size : 0) + merged_bytes;
        record_inactive_split_merge(dev, blk_pool, neg_count, neg_bytes, merged_split_size);
    }
    block->blocks = block_pool(block->size, block->origin_size);
    block->blocks->insert(block);
}

void SFRLAllocator::flush_fast_bin() {
    while (fast_bin_n > 0) {
        evict_fast_block(fast_bin[fast_bin_n - 1]);
    }
}

void SFRLAllocator::try_merge_two_blocks(CachingBlock* dst, CachingBlock* src) {
    if (!src || src->occupied) {
        return;
    }
    // Neighbours only ever arise from splitting one underlying segment.
    ASSERT(dst->allocation == src->allocation) << "merging blocks of different allocations";
    if (dst->prev == src) {
        dst->memory_ptr = src->memory_ptr;
        dst->prev = src->prev;
        if (dst->prev) {
            dst->prev->next = dst;
        }
    } else {
        dst->next = src->next;
        if (dst->next) {
            dst->next->prev = dst;
        }
    }
    dst->size += src->size;
    unlink_stream_tagged_locked(src);
    if (src->in_fast_bin) {
        remove_from_fast_bin(src);
    } else {
        src->blocks->erase(src);
    }
    recycle_block(src);
}

CachingBlockPool* SFRLAllocator::get_blocks(size_t size) {
    if (size <= SMALL_BLOCK_SIZE)
        return &small_blocks;
    else
        return &large_blocks;
}

CachingBlockPool* SFRLAllocator::block_pool(size_t size, size_t origin_size) {
    // On CUDA, keep split remainders of large segments in large_blocks so
    // tiny <=1 MB persistent tensors cannot pin 20-300 MB activation segments.
    // CPU allocators preserve small-tail reuse tested by test_sfrl_allocator.
    return get_blocks(is_cuda() ? origin_size : size);
}

// This used to sweep *every* SFRL instance on every cache miss, which both made
// each allocation walk a global list and forced a cross-allocator lock order.
// Each allocator now applies the policy to itself, under its own lock.
void SFRLAllocator::try_free_this_allocator(std::unique_lock<std::recursive_mutex>* lock) {
    if (free_ratio >= 1) return;    // policy disabled, see the header
    if (float(unused_memory) > free_ratio * float(unused_memory + used_memory)
        && unused_memory > min_free_size) {
        release_cached(large_blocks, unused_memory - (long long)min_free_size, lock);
        release_cached(small_blocks, unused_memory - (long long)min_free_size, lock);
    }
}

static size_t driver_shortfall(size_t available, size_t total, size_t need) {
    if (!total || need > total) return 0;
    const size_t headroom = std::min(size_t(1) << 29, total / 32);
    const size_t target = need + std::min(headroom, total - need);
    return target > available ? target - available : 0;
}

void SFRLAllocator::release_for_driver(size_t bytes, std::unique_lock<std::recursive_mutex>* lock) {
    const size_t released = release_cached(large_blocks, (long long)bytes, lock);
    if (released < bytes)
        release_cached(small_blocks, (long long)(bytes - released), lock);
}

void sfrl_reserve_for_driver(Device device, size_t available, size_t total) {
    const size_t bytes = driver_shortfall(available, total, 0);
    if (!bytes || !sfrl_trim_before_grow || graph_capture_active()) return;
    // This can run on the executor thread. Global GC waits for that thread
    // and runs workspace hooks, so reclaim only idle segments of this pool.
    auto* allocator = get_regular_allocator(device, false);
    if (auto* stats = dynamic_cast<StatAllocator*>(allocator))
        allocator = stats->underlying;
    auto* pool = dynamic_cast<SFRLAllocator*>(allocator);
    if (!pool || !pool->is_cuda() || pool->device() != device.index) return;
    std::unique_lock<std::recursive_mutex> lock(pool->mutex, std::try_to_lock);
    if (lock.owns_lock())
        pool->release_for_driver(bytes, &lock);
}

void SFRLAllocator::trim_before_growing(size_t need, std::unique_lock<std::recursive_mutex>* lock) {
    flush_fast_bin();
    // A cache miss gives the pool a new segment while it may hold others that
    // are entirely free, only not in the size asked for: a step's
    // activations come in a few sizes, and the first steps leave a segment
    // cut for one phase of the step where another is needed in the next.
    // Kept, they are the pool's whole excess over its peak. Handed back
    // first, the new segment takes their place -- only when the pool would
    // otherwise grow past the most it has held, so a pool that has settled
    // never returns or takes a segment again. What is handed back is only
    // ever a whole free segment: nothing live moves.
    //
    // Two kinds of free segment are kept, because handing them back costs
    // more than it saves. One freed within the last `kTrimIdle` allocations
    // is likely the next layer's, of the same size: a ViT forward frees a
    // 38 MB activation and asks for another a few operators later. One under
    // an eighth of the request would be one of many shredded to fund it: a
    // Qwen3 step's 594 MB logits would take dozens of 24 MB activation
    // segments the backward then asks for again. Replayed against the
    // allocation logs of eight benchmark workloads, these rules held 0.6 GB
    // less for ResNet-50 training and 0.1 GB less for a DDPM UNet and an
    // SD1.5 VAE decode; the one that held more was BERT-base training, by
    // 42 MB of 3.9 GB.
    constexpr uint64 kTrimIdle = 16;
    constexpr uint64 kTrimIdleCross = 64;
    constexpr uint64 kTrimIdleSmall = 256;
    constexpr size_t kTrimFraction = 8;
    if (retain_free_segments || !sfrl_trim_before_grow || !is_cuda()
            || capture_hold_active.load(std::memory_order_acquire)
            || graph_capture_active()) return;
#ifdef HAS_ACCELERATOR
    // Near capacity a previous high water mark is not a safe budget:
    // library workspaces and other pools can grow between steps. Keep
    // the same driver headroom as allocation_size(), even on a cache
    // miss below held_high. Release only the shortfall, avoiding a failed
    // device allocation and a global GC of unrelated pools.
    if (!device_capacity) {
        size_t available = 0;
        auto target = allocation_device(this);
        backend_ops(target.backend).memory_info(target.index, available, device_capacity);
    }
    if (device_capacity && size_t(used_memory + unused_memory) >= device_capacity * 3 / 4
            && unused_memory > 0) {
        size_t available = 0, total = 0;
        auto target = allocation_device(this);
        backend_ops(target.backend).memory_info(target.index, available, total);
        if (size_t bytes = driver_shortfall(available, total, need)) {
            release_for_driver(bytes, lock);
            return;
        }
    }
    // Synchronous frees are expensive even for idle segments. Do not run
    // the speculative high-water passes on a backend that drains the device.
    if (backend_ops(accelerator_backend_id()).execution.raw_free_is_synchronous)
        return;
#endif
    const int64 current_held = used_memory + unused_memory;
    const int64 projected = current_held + (int64)need;
    if (projected <= held_high) return;
    const size_t overshoot = (size_t)(projected - held_high);
    const size_t target_free = std::min(need, overshoot);
    const size_t cuda_large_seg = sfrl_large_block_size_device > 0
        ? size_t(sfrl_large_block_size_device) : 0;
    const bool need_shared = cuda_large_seg > 0 && need <= cuda_large_seg;
    const bool trim_under_pressure = device_capacity
        && size_t(projected) >= device_capacity / 3;
    size_t freed = 0;
    const uint64 cur_stream_tag = active_cuda_stream_tag();
    auto stream_safe = [&](const CachingBlock* b) noexcept -> bool {
        return b->owner_stream == kStreamAny
            || (cur_stream_tag != kStreamMulti && b->owner_stream == cur_stream_tag);
    };
    auto release_whole = [&](CachingBlockPool& pool, CachingBlock* b) {
        freed += release_whole_segment(pool, b, underlying, device(), this);
    };
    // Pass 1: conservative same-class trim on large_blocks (largest-first).
    // Only strictly smaller same-class segments (`cur->size < need`) that
    // cannot serve `need` are eligible (`kTrimFraction` avoids shredding tiny
    // segments). Larger whole segments (`cur->size > need`) remain cached here
    // only because `take_cached` intentionally preserved them intact (giant
    // protection below pressure or whole-segment protection under pressure);
    // never evicting larger segments makes Pass 1 + Pass 2 strictly acyclic by
    // (tier, size), eliminating reciprocal steady-state alloc/free thrashing.
    auto& cached = large_blocks.blocks;
    CachingBlock* cur = cached.last();
    while (cur && freed < target_free) {
        CachingBlock* prev = IntrusiveBlockTree::prev_node(cur);
        if (!cur->prev && !cur->next
                && stream_safe(cur)
                && (cuda_large_seg == 0 || (cur->origin_size <= cuda_large_seg) == need_shared)
                && cur->size < need
                && alloc_count >= cur->freed_at
                && alloc_count - cur->freed_at >= kTrimIdle
                && cur->size * kTrimFraction >= need) {
            release_whole(large_blocks, cur);
        }
        cur = prev;
    }
    // Pass 2: under memory pressure (projected >= 1/3 device capacity), when a
    // dedicated (>20 MiB) miss still grows past held_high, reclaim deep-idle
    // whole segments strictly from lower tiers: shared-origin segments
    // (`origin_size <= cuda_large_seg`, aged >= kTrimIdleCross), then dead
    // small_blocks (aged >= kTrimIdleSmall). Dedicated-to-dedicated eviction
    // remains exclusively in Pass 1 (enforcing `kTrimFraction`), keeping
    // cross-class reclamation strictly acyclic (dedicated -> shared -> small).
    if (freed < target_free && !need_shared && trim_under_pressure) {
        if (cuda_large_seg > 0) {
            cur = cached.last();
            while (cur && freed < target_free) {
                CachingBlock* prev = IntrusiveBlockTree::prev_node(cur);
                if (!cur->prev && !cur->next
                        && cur->origin_size <= cuda_large_seg
                        && stream_safe(cur)
                        && alloc_count >= cur->freed_at
                        && alloc_count - cur->freed_at >= kTrimIdleCross) {
                    release_whole(large_blocks, cur);
                }
                cur = prev;
            }
        }
        CachingBlock* scur = small_blocks.blocks.last();
        while (scur && freed < target_free) {
            CachingBlock* sprev = IntrusiveBlockTree::prev_node(scur);
            if (!scur->prev && !scur->next
                    && stream_safe(scur)
                    && alloc_count >= scur->freed_at
                    && alloc_count - scur->freed_at >= kTrimIdleSmall) {
                release_whole(small_blocks, scur);
            }
            scur = sprev;
        }
    }
    if (!freed) return;
    if (PREDICT_BRANCH_NOT_TAKEN(step_trace_mode.load(std::memory_order_relaxed) & st_memory))
        step_trace_mem(stm_reserve, is_cuda() ? device() : -1, -(int64)freed, this, 0);
}

void SFRLAllocator::note_history_oom(size_t requested) {
    // PyTorch's "oom" entry carries what the driver still had free.
    int64 device_free = -1;
    #ifdef HAS_ACCELERATOR
    if (is_cuda()) {
        size_t available = 0, total = 0;
        auto target = allocation_device(this);
        backend_ops(target.backend).memory_info(target.index, available, total);
        device_free = available;
    }
    #endif
    memory_history_oom(device(), requested, device_free);
}

uint64 SFRLAllocator::active_cuda_stream_tag() const {
    if (!is_cuda()) return kStreamAny;
    const int dev = device();
    if (dev < 0) return kStreamAny;
    return cuda_sfrl_active_stream_tag(dev);
}

void SFRLAllocator::promote_to_multi_stream_locked() {
    if (multi_stream_mode) return;
    multi_stream_mode = true;
    if (is_cuda() && sole_ptds_tag != 0 && untagged_ptds_free_epoch != 0) {
        const uint64 synced = load_device_synced_epoch(device());
        if (untagged_ptds_free_epoch > synced) {
            const uint64 tag = sole_ptds_tag;
            const uint64 ep = untagged_ptds_free_epoch;
            for (int i = 0; i < fast_bin_n; ++i) {
                CachingBlock* b = fast_bin[i];
                if (b->owner_stream == kStreamAny) {
                    b->owner_stream = tag;
                    b->use_epoch = ep;
                    link_stream_tagged_locked(b);
                }
            }
            for (auto* pool : {&small_blocks, &large_blocks}) {
                for (CachingBlock* cur = pool->blocks.first(); cur;
                     cur = IntrusiveBlockTree::next_node(cur)) {
                    if (cur->owner_stream == kStreamAny) {
                        cur->owner_stream = tag;
                        cur->use_epoch = ep;
                        link_stream_tagged_locked(cur);
                    }
                }
            }
        }
    }
    untagged_ptds_free_epoch = 0;
    if (is_cuda()) {
        small_blocks.enable_stream_index();
        large_blocks.enable_stream_index();
    }
}

void SFRLAllocator::link_stream_tagged_locked(CachingBlock* block) noexcept {
    if (!block || block->owner_stream == kStreamAny) return;
    if (!block->in_stream_tagged_list) {
        block->stream_tagged_prev = nullptr;
        block->stream_tagged_next = stream_tagged_head;
        if (stream_tagged_head) stream_tagged_head->stream_tagged_prev = block;
        stream_tagged_head = block;
        block->in_stream_tagged_list = true;
        ++stream_tagged_count;
    }
    note_stream_tag_locked(block->owner_stream);
}

void SFRLAllocator::unlink_stream_tagged_locked(CachingBlock* block) noexcept {
    if (!block || !block->in_stream_tagged_list) return;
    if (block->stream_tagged_prev)
        block->stream_tagged_prev->stream_tagged_next = block->stream_tagged_next;
    else
        stream_tagged_head = block->stream_tagged_next;
    if (block->stream_tagged_next)
        block->stream_tagged_next->stream_tagged_prev = block->stream_tagged_prev;
    block->stream_tagged_prev = nullptr;
    block->stream_tagged_next = nullptr;
    block->in_stream_tagged_list = false;
    ASSERT(stream_tagged_count > 0);
    --stream_tagged_count;
}

void SFRLAllocator::note_stream_tag_locked(uint64 tag) noexcept {
    if (tag == kStreamAny) return;
    if (!has_multiple_stream_tags) {
        if (sole_stream_tag == kStreamAny || sole_stream_tag == tag) {
            sole_stream_tag = tag;
        } else {
            has_multiple_stream_tags = true;
        }
    }
    set_stream_blocks_flag_locked(true);
}

void SFRLAllocator::set_stream_blocks_flag_locked(bool has_any) noexcept {
    if (has_any == has_stream_blocks_tracked) return;
    has_stream_blocks_tracked = has_any;
    if (has_any) {
        g_sfrl_allocators_with_stream_blocks.fetch_add(1, std::memory_order_acq_rel);
    } else {
        g_sfrl_allocators_with_stream_blocks.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void* SFRLAllocator::acquire_event_locked() noexcept {
    if (PREDICT_BRANCH_NOT_TAKEN(g_sfrl_test_fail_event_create.load(std::memory_order_acquire))) {
        return nullptr;
    }
    if (!event_pool.empty()) {
        void* ev = event_pool.back();
        event_pool.pop_back();
        return ev;
    }
#ifdef HAS_ACCELERATOR
    const int dev = device();
    if (is_cuda() && dev >= 0) {
        const auto& ops = backend_ops(accelerator_backend_id());
        if (ops.event_create) {
            try {
                return ops.event_create(dev, false);
            } catch (...) {
                return nullptr;
            }
        }
    }
#endif
    return nullptr;
}

void SFRLAllocator::release_event_locked(void* ev) noexcept {
    if (!ev) return;
    static constexpr size_t kEventPoolCap = 256;
    if (event_pool.size() < kEventPoolCap) {
        try {
            event_pool.push_back(ev);
            return;
        } catch (...) {
            // Fall through to destroy the event cleanly if pool growth fails.
        }
    }
#ifdef HAS_ACCELERATOR
    const int dev = device();
    if (is_cuda() && dev >= 0) {
        const auto& ops = backend_ops(accelerator_backend_id());
        if (ops.event_destroy) {
            try { ops.event_destroy(BackendEvent{{ops.id, dev}, ev}); } catch (...) {}
        }
    }
#endif
}

void SFRLAllocator::insert_and_coalesce_retired_block_locked(CachingBlock* block) {
    const int dev = device();
    const int blk_pool = pool_of(block);
    const int64 self_split_size = inactive_split(block) ? (int64)block->size : -1;
    block->owner_stream = kStreamAny;
    block->use_epoch = 0;
    block->in_pending_events = false;
    int64 merged_count = 0;
    int64 merged_bytes = 0;
    while (block->prev && !block->prev->occupied && !block->prev->in_pending_events
            && block->prev->owner_stream == kStreamAny) {
        CachingBlock* p = block->prev;
        if (inactive_split(p)) {
            ++merged_count;
            merged_bytes += (int64)p->size;
        }
        try_merge_two_blocks(block, p);
    }
    while (block->next && !block->next->occupied && !block->next->in_pending_events
            && block->next->owner_stream == kStreamAny) {
        CachingBlock* n = block->next;
        if (inactive_split(n)) {
            ++merged_count;
            merged_bytes += (int64)n->size;
        }
        try_merge_two_blocks(block, n);
    }
    const int64 merged_split_size = inactive_split(block) ? (int64)block->size : -1;
    if (merged_count > 0 || self_split_size != merged_split_size) {
        const int64 neg_count = (self_split_size >= 0 ? 1 : 0) + merged_count;
        const int64 neg_bytes = (self_split_size >= 0 ? self_split_size : 0) + merged_bytes;
        record_inactive_split_merge(dev, blk_pool, neg_count, neg_bytes, merged_split_size);
    }
    block->blocks = block_pool(block->size, block->origin_size);
    block->blocks->insert(block);
}

void SFRLAllocator::remove_pending_event_block_locked(CachingBlock* block) noexcept {
    if (!block) return;
    const size_t idx = block->pending_event_idx;
    block->pending_event_idx = ~size_t(0);
    if (idx < pending_event_blocks.size() && pending_event_blocks[idx] == block) {
        CachingBlock* back = pending_event_blocks.back();
        pending_event_blocks[idx] = back;
        if (back && back != block) back->pending_event_idx = idx;
        pending_event_blocks.pop_back();
        return;
    }
    for (size_t i = 0; i < pending_event_blocks.size(); ++i) {
        if (pending_event_blocks[i] == block) {
            CachingBlock* back = pending_event_blocks.back();
            pending_event_blocks[i] = back;
            if (back && back != block) back->pending_event_idx = i;
            pending_event_blocks.pop_back();
            return;
        }
    }
}

void SFRLAllocator::process_pending_events_locked(bool device_synced, uint64 max_epoch) {
    if (pending_event_blocks.empty() && pending_event_queues.empty()) return;
#ifdef HAS_ACCELERATOR
    const int dev = device();
    if (!is_cuda() || dev < 0) return;
    const auto& ops = backend_ops(accelerator_backend_id());
    if (!ops.event_query) return;
    Device target{ops.id, dev};
    const bool track_queries = PREDICT_BRANCH_NOT_TAKEN(test_event_query_tracking);
    auto* query_override = test_event_query_override;
    auto destroy_broken_event = [&](void* ev) noexcept {
        if (!ev) return;
        if (ops.event_destroy) {
            try { ops.event_destroy(BackendEvent{target, ev}); } catch (...) {}
        }
    };
    auto query_one_event = [&](void* ev, bool& query_failed) -> bool {
        query_failed = false;
        if (!ev) return true;
        if (PREDICT_BRANCH_NOT_TAKEN(track_queries))
            ++test_event_query_count;
        try {
            if (PREDICT_BRANCH_NOT_TAKEN(query_override != nullptr)) {
                const int ov = query_override(ev);
                if (ov == 0) return false;
                if (ov == 1) return true;
                if (ov == 2) throw std::runtime_error("injected event_query failure");
            }
            return ops.event_query(BackendEvent{target, ev});
        } catch (...) {
            query_failed = true;
            return false;
        }
    };
    // Per-stream FIFO event draining: events recorded on one stream complete in
    // strict FIFO order, so stopping at the first not-ready front event per
    // stream makes each poll O(active_streams) instead of O(N). A failing event
    // query is popped and quarantined per-block so it never head-of-line blocks
    // later valid events on the same stream, while remaining fail-closed until
    // a verified full-device synchronization retires it.
    for (size_t qi = 0; qi < pending_event_queues.size(); ) {
        auto& q = pending_event_queues[qi];
        while (!q.events.empty()) {
            const auto& front = q.events.front();
            bool query_failed = false;
            const bool done = query_one_event(front.event, query_failed);
            if (!done) {
                if (PREDICT_BRANCH_NOT_TAKEN(query_failed)) {
                    void* ev = front.event;
                    CachingBlock* b = front.block;
                    q.events.pop_front();
                    if (b) {
                        if (b->pending_event_remaining > 0) --b->pending_event_remaining;
                        if (device_synced && b->use_epoch <= max_epoch) {
                            destroy_broken_event(ev);
                            if (b->pending_event_remaining == 0) {
                                if (queued_pending_blocks > 0) --queued_pending_blocks;
                                if (b->pending_events.empty() && !b->has_failed_pending_event) {
                                    remove_pending_event_block_locked(b);
                                    insert_and_coalesce_retired_block_locked(b);
                                }
                            }
                        } else {
                            b->has_failed_pending_event = true;
                            try {
                                b->pending_events.push_back(ev);
                            } catch (...) {
                                destroy_broken_event(ev);
                            }
                            if (b->pending_event_remaining == 0 && queued_pending_blocks > 0) {
                                --queued_pending_blocks;
                            }
                        }
                    } else {
                        destroy_broken_event(ev);
                    }
                    continue;
                }
                break;
            }
            void* ev = front.event;
            CachingBlock* b = front.block;
            q.events.pop_front();
            release_event_locked(ev);
            if (b && b->pending_event_remaining > 0 && --b->pending_event_remaining == 0) {
                if (queued_pending_blocks > 0) --queued_pending_blocks;
                if (PREDICT_BRANCH_NOT_TAKEN(!b->pending_events.empty() || b->has_failed_pending_event)) {
                    // Remaining quarantined failed-query events on `b` are handled below.
                } else {
                    remove_pending_event_block_locked(b);
                    insert_and_coalesce_retired_block_locked(b);
                }
            }
        }
        if (q.events.empty()) {
            if (qi + 1 != pending_event_queues.size())
                pending_event_queues[qi] = std::move(pending_event_queues.back());
            pending_event_queues.pop_back();
        } else {
            ++qi;
        }
    }
    // Legacy & failed-query fallback for blocks in `pending_event_blocks` not
    // exclusively tracked by `pending_event_queues`.
    if (PREDICT_BRANCH_NOT_TAKEN(pending_event_blocks.size() > queued_pending_blocks)) {
        size_t write_idx = 0;
        for (size_t i = 0; i < pending_event_blocks.size(); ++i) {
            CachingBlock* b = pending_event_blocks[i];
            if (b->pending_event_remaining > 0) {
                b->pending_event_idx = write_idx;
                pending_event_blocks[write_idx++] = b;
                continue;
            }
            if (device_synced && b->use_epoch <= max_epoch && b->has_failed_pending_event) {
                for (void* ev : b->pending_events) destroy_broken_event(ev);
                b->pending_events.clear();
                b->has_failed_pending_event = false;
                b->pending_event_idx = ~size_t(0);
                insert_and_coalesce_retired_block_locked(b);
                continue;
            }
            size_t ev_w = 0;
            for (size_t j = 0; j < b->pending_events.size(); ++j) {
                void* ev = b->pending_events[j];
                bool query_failed = false;
                const bool done = query_one_event(ev, query_failed);
                if (done) {
                    if (b->has_failed_pending_event) destroy_broken_event(ev);
                    else release_event_locked(ev);
                } else {
                    if (query_failed) b->has_failed_pending_event = true;
                    b->pending_events[ev_w++] = ev;
                }
            }
            b->pending_events.resize(ev_w);
            if (b->pending_events.empty() && !b->has_failed_pending_event) {
                b->pending_event_idx = ~size_t(0);
                insert_and_coalesce_retired_block_locked(b);
            } else {
                b->pending_event_idx = write_idx;
                pending_event_blocks[write_idx++] = b;
            }
        }
        pending_event_blocks.resize(write_idx);
    }
    if (pending_event_blocks.empty() && stream_tagged_count == 0) {
        sole_stream_tag = kStreamAny;
        has_multiple_stream_tags = false;
        set_stream_blocks_flag_locked(false);
    }
#endif
}

void SFRLAllocator::clear_stream_blocks_locked(uint64 stream_tag, uint64 max_epoch) {
    process_pending_events_locked(stream_tag == kStreamAny, max_epoch);
    if (!stream_tagged_head && pending_event_blocks.empty()) {
        sole_stream_tag = kStreamAny;
        has_multiple_stream_tags = false;
        set_stream_blocks_flag_locked(false);
        return;
    }
    auto matches_release = [&](const CachingBlock* b) -> bool {
        if (b->owner_stream == kStreamAny) return false;
        if (b->use_epoch > max_epoch) return false;
        if (stream_tag == kStreamAny) return true;
        if (stream_tag == kStreamMulti) return false;
        return b->owner_stream == stream_tag;
    };
    auto is_pool_mergeable = [](const CachingBlock* n) noexcept -> bool {
        return n && !n->occupied && !n->in_pending_events
            && !n->in_fast_bin && n->in_pool && n->owner_stream == kStreamAny;
    };
    constexpr size_t kSmallCap = 16;
    CachingBlock* small_cleared[kSmallCap];
    size_t small_cleared_n = 0;
    vector<CachingBlock*> spill_cleared;
    auto push_cleared_pool = [&](CachingBlock* b) {
        if (spill_cleared.empty() && small_cleared_n < kSmallCap) {
            small_cleared[small_cleared_n++] = b;
        } else {
            if (spill_cleared.empty()) {
                spill_cleared.reserve(32);
                for (size_t i = 0; i < small_cleared_n; ++i)
                    spill_cleared.push_back(small_cleared[i]);
            }
            spill_cleared.push_back(b);
        }
    };
    uint64 rem_sole = kStreamAny;
    bool rem_multi = false;
    auto track_remaining = [&](uint64 tag) {
        if (tag == kStreamAny) return;
        if (!rem_multi) {
            if (rem_sole == kStreamAny || rem_sole == tag) rem_sole = tag;
            else rem_multi = true;
        }
    };
    // Pass 1: O(K) walk over ONLY stream-tagged free blocks (never scanning
    // untagged blocks in small_blocks / large_blocks). Blocks in `fast_bin`
    // retire in-place without being evicted so hot LIFO hits survive syncs.
    for (CachingBlock* cur = stream_tagged_head; cur; ) {
        CachingBlock* next = cur->stream_tagged_next;
        if (matches_release(cur)) {
            cur->owner_stream = kStreamAny;
            cur->use_epoch = 0;
            unlink_stream_tagged_locked(cur);
            if (!cur->in_fast_bin && cur->in_pool) {
                cur->blocks->reindex_stream_block(cur);
                push_cleared_pool(cur);
            }
        } else {
            track_remaining(cur->owner_stream);
        }
        cur = next;
    }
    auto coalesce_head = [&](CachingBlock* head, int dev) {
        if (!head->in_pool || head->in_fast_bin) return;
        head->blocks->erase(head);
        const int blk_pool = pool_of(head);
        const int64 self_split_size = inactive_split(head) ? (int64)head->size : -1;
        int64 merged_count = 0;
        int64 merged_bytes = 0;
        while (is_pool_mergeable(head->next)) {
            CachingBlock* n = head->next;
            if (inactive_split(n)) { ++merged_count; merged_bytes += (int64)n->size; }
            try_merge_two_blocks(head, n);
        }
        const int64 merged_split_size = inactive_split(head) ? (int64)head->size : -1;
        if (merged_count > 0 || self_split_size != merged_split_size) {
            const int64 neg_count = (self_split_size >= 0 ? 1 : 0) + merged_count;
            const int64 neg_bytes = (self_split_size >= 0 ? self_split_size : 0) + merged_bytes;
            record_inactive_split_merge(dev, blk_pool, neg_count, neg_bytes, merged_split_size);
        }
        head->blocks = block_pool(head->size, head->origin_size);
        head->blocks->insert(head);
    };
    // Pass 2 & 3: coalesce newly retired pool blocks with contiguous free
    // `kStreamAny` pool neighbors. Zero heap allocations on the small path.
    if (spill_cleared.empty()) {
        if (small_cleared_n > 0) {
            CachingBlock* heads[kSmallCap];
            size_t heads_n = 0;
            for (size_t i = 0; i < small_cleared_n; ++i) {
                CachingBlock* cur = small_cleared[i];
                if (!is_pool_mergeable(cur->prev) && !is_pool_mergeable(cur->next))
                    continue;
                CachingBlock* head = cur;
                while (is_pool_mergeable(head->prev)) head = head->prev;
                bool dup = false;
                for (size_t j = 0; j < heads_n; ++j) {
                    if (heads[j] == head) { dup = true; break; }
                }
                if (!dup) heads[heads_n++] = head;
            }
            if (heads_n > 0) {
                const int dev = device();
                for (size_t i = 0; i < heads_n; ++i) coalesce_head(heads[i], dev);
            }
        }
    } else {
        std::unordered_set<CachingBlock*> visited;
        std::unordered_set<CachingBlock*> merge_heads;
        visited.reserve(spill_cleared.size());
        for (CachingBlock* cur : spill_cleared) {
            if (!visited.insert(cur).second) continue;
            if (!is_pool_mergeable(cur->prev) && !is_pool_mergeable(cur->next))
                continue;
            CachingBlock* head = cur;
            bool merged_into_seen = false;
            while (is_pool_mergeable(head->prev)) {
                head = head->prev;
                if (!visited.insert(head).second) {
                    merged_into_seen = true;
                    break;
                }
            }
            if (!merged_into_seen) {
                merge_heads.insert(head);
            }
        }
        if (!merge_heads.empty()) {
            const int dev = device();
            for (CachingBlock* head : merge_heads) coalesce_head(head, dev);
        }
    }
    sole_stream_tag = rem_sole;
    has_multiple_stream_tags = rem_multi;
    set_stream_blocks_flag_locked(
        stream_tagged_count > 0 || !pending_event_blocks.empty());
}

void SFRLAllocator::handoff_ptds_stream_blocks_locked(
        uint64 src_ptds, uint64 dst_ptds, uint64 max_epoch, uint64 handoff_epoch) {
    if (!is_ptds_tag(src_ptds) || !is_ptds_tag(dst_ptds) || src_ptds == dst_ptds)
        return;
    if (!stream_tagged_head) return;

    auto is_pool_mergeable = [&](const CachingBlock* n) noexcept -> bool {
        return n && !n->occupied && !n->in_pending_events
            && !n->in_fast_bin && n->in_pool
            && (n->owner_stream == dst_ptds || n->owner_stream == kStreamAny);
    };
    constexpr size_t kSmallCap = 16;
    CachingBlock* small_transferred[kSmallCap];
    size_t small_transferred_n = 0;
    vector<CachingBlock*> spill_transferred;
    auto push_transferred_pool = [&](CachingBlock* b) {
        if (spill_transferred.empty() && small_transferred_n < kSmallCap) {
            small_transferred[small_transferred_n++] = b;
        } else {
            if (spill_transferred.empty()) {
                spill_transferred.reserve(32);
                for (size_t i = 0; i < small_transferred_n; ++i)
                    spill_transferred.push_back(small_transferred[i]);
            }
            spill_transferred.push_back(b);
        }
    };

    uint64 rem_sole = kStreamAny;
    bool rem_multi = false;
    auto track_remaining = [&](uint64 tag) {
        if (tag == kStreamAny) return;
        if (!rem_multi) {
            if (rem_sole == kStreamAny || rem_sole == tag) rem_sole = tag;
            else rem_multi = true;
        }
    };

    // Pass 1: O(K) walk over stream-tagged free blocks, transferring only
    // sole-`src_ptds` blocks freed at or before `max_epoch` to `dst_ptds`.
    // Blocks in `fast_bin` transfer in-place so hot LIFO hits survive handoff.
    bool any_transferred = false;
    for (CachingBlock* cur = stream_tagged_head; cur; cur = cur->stream_tagged_next) {
        if (cur->owner_stream == src_ptds && cur->use_epoch <= max_epoch) {
            cur->owner_stream = dst_ptds;
            // Advance `use_epoch` to `handoff_epoch` (captured after
            // `stream_wait_event(dst_ptds, ev_src)`) so no earlier
            // `dst_ptds`-only sync can falsely retire these blocks while
            // `src_ptds` work is still in flight.
            cur->use_epoch = handoff_epoch;
            any_transferred = true;
            if (!cur->in_fast_bin && cur->in_pool) {
                cur->blocks->reindex_stream_block(cur);
                push_transferred_pool(cur);
            }
        }
        track_remaining(cur->owner_stream);
    }
    if (!any_transferred) return;

    auto coalesce_head = [&](CachingBlock* head, int dev) {
        if (!head->in_pool || head->in_fast_bin) return;
        head->blocks->erase(head);
        const int blk_pool = pool_of(head);
        const int64 self_split_size = inactive_split(head) ? (int64)head->size : -1;
        int64 merged_count = 0;
        int64 merged_bytes = 0;
        uint64 merged_epoch = head->use_epoch;
        while (is_pool_mergeable(head->next)) {
            CachingBlock* n = head->next;
            if (n->use_epoch > merged_epoch) merged_epoch = n->use_epoch;
            if (inactive_split(n)) { ++merged_count; merged_bytes += (int64)n->size; }
            try_merge_two_blocks(head, n);
        }
        // `head` represents a contiguous run containing at least one newly
        // transferred `dst_ptds` block, so it must carry `dst_ptds` and be
        // linked in `stream_tagged_list` (even if `head` itself began as
        // `kStreamAny`).
        head->owner_stream = dst_ptds;
        head->use_epoch = merged_epoch;
        link_stream_tagged_locked(head);
        const int64 merged_split_size = inactive_split(head) ? (int64)head->size : -1;
        if (merged_count > 0 || self_split_size != merged_split_size) {
            const int64 neg_count = (self_split_size >= 0 ? 1 : 0) + merged_count;
            const int64 neg_bytes = (self_split_size >= 0 ? self_split_size : 0) + merged_bytes;
            record_inactive_split_merge(dev, blk_pool, neg_count, neg_bytes, merged_split_size);
        }
        head->blocks = block_pool(head->size, head->origin_size);
        head->blocks->insert(head);
    };

    // Pass 2: coalesce newly transferred pool blocks with adjacent `dst_ptds`
    // and retired `kStreamAny` pool neighbors so whole segments reform cleanly.
    if (spill_transferred.empty()) {
        if (small_transferred_n > 0) {
            CachingBlock* heads[kSmallCap];
            size_t heads_n = 0;
            for (size_t i = 0; i < small_transferred_n; ++i) {
                CachingBlock* cur = small_transferred[i];
                if (!is_pool_mergeable(cur->prev) && !is_pool_mergeable(cur->next))
                    continue;
                CachingBlock* head = cur;
                while (is_pool_mergeable(head->prev)) head = head->prev;
                bool dup = false;
                for (size_t j = 0; j < heads_n; ++j) {
                    if (heads[j] == head) { dup = true; break; }
                }
                if (!dup) heads[heads_n++] = head;
            }
            if (heads_n > 0) {
                const int dev = device();
                for (size_t i = 0; i < heads_n; ++i) coalesce_head(heads[i], dev);
            }
        }
    } else {
        std::unordered_set<CachingBlock*> visited;
        std::unordered_set<CachingBlock*> merge_heads;
        visited.reserve(spill_transferred.size());
        for (CachingBlock* cur : spill_transferred) {
            if (!visited.insert(cur).second) continue;
            if (!is_pool_mergeable(cur->prev) && !is_pool_mergeable(cur->next))
                continue;
            CachingBlock* head = cur;
            bool merged_into_seen = false;
            while (is_pool_mergeable(head->prev)) {
                head = head->prev;
                if (!visited.insert(head).second) {
                    merged_into_seen = true;
                    break;
                }
            }
            if (!merged_into_seen) {
                merge_heads.insert(head);
            }
        }
        if (!merge_heads.empty()) {
            const int dev = device();
            for (CachingBlock* head : merge_heads) coalesce_head(head, dev);
        }
    }

    sole_stream_tag = rem_sole;
    has_multiple_stream_tags = rem_multi;
    set_stream_blocks_flag_locked(
        stream_tagged_count > 0 || !pending_event_blocks.empty());
}

void SFRLAllocator::sync_and_clear_stream_blocks(std::unique_lock<std::recursive_mutex>* lock) {
    process_pending_events_locked();
    const bool has_untagged_unsynced = !multi_stream_mode && is_cuda()
        && untagged_ptds_free_epoch > 0
        && untagged_ptds_free_epoch > load_device_synced_epoch(device());
    if (!has_stream_blocks_tracked && pending_event_blocks.empty() && !has_untagged_unsynced) return;
    if (graph_capture_active()) return;
    if (is_cuda()) {
#ifdef HAS_ACCELERATOR
        const int dev = device();
        if (dev >= 0 && dev < 64) {
            const auto& ops = backend_ops(accelerator_backend_id());
            if (ops.synchronize) {
                const uint64 snap = sfrl_advance_stream_epoch();
                auto* hook = g_sfrl_test_unlocked_sync_hook.load(std::memory_order_acquire);
                if (lock && lock->owns_lock()) {
                    lock->unlock();
                    try {
                        ops.synchronize(1ull << dev);
                        if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) hook();
                    } catch (...) {
                        lock->lock();
                        throw;
                    }
                    lock->lock();
                } else {
                    ops.synchronize(1ull << dev);
                    if (PREDICT_BRANCH_NOT_TAKEN(hook != nullptr)) hook();
                }
                sfrl_note_device_synced(dev, snap);
                if (!multi_stream_mode && untagged_ptds_free_epoch <= snap) {
                    untagged_ptds_free_epoch = 0;
                }
                clear_stream_blocks_locked(kStreamAny, snap);
                return;
            }
        }
#endif
        // Never retire accelerator stream tags without verified device sync.
        return;
    }
    clear_stream_blocks_locked(kStreamAny, ~uint64(0));
}

size_t SFRLAllocator::release_cached(CachingBlockPool& pool, long long free_size,
                                     std::unique_lock<std::recursive_mutex>* lock) {
    // A segment a recording touched may be free in the pool by now, and the
    // recording still holds its addresses; see `fence_capture`.
    if (retain_free_segments || capture_hold_active.load(std::memory_order_acquire)
            || graph_capture_active())
        return 0;
    const bool has_untagged_unsynced = !multi_stream_mode && is_cuda()
        && untagged_ptds_free_epoch > 0
        && untagged_ptds_free_epoch > load_device_synced_epoch(device());
    if (PREDICT_BRANCH_NOT_TAKEN(has_stream_blocks_tracked || !pending_event_blocks.empty()
            || has_untagged_unsynced)) {
        sync_and_clear_stream_blocks(lock);
        // Re-check capture/retention invariants because `sync_and_clear_stream_blocks`
        // temporarily drops `mutex` around device synchronization.
        if (retain_free_segments || capture_hold_active.load(std::memory_order_acquire)
                || graph_capture_active())
            return 0;
    }
    flush_fast_bin();
    size_t freed = pool.free_all_cached_blocks(underlying, free_size, device(), is_cuda(), this);
    if (freed) {
        if (PREDICT_BRANCH_NOT_TAKEN(step_trace_mode.load(std::memory_order_relaxed) & st_memory))
            step_trace_mem(stm_reserve, is_cuda() ? device() : -1, -(int64)freed, this, 0);
    }
    return freed;
}

void* SFRLAllocator::alloc(size_t size, size_t& allocation) {
    const int dev = device();
    const bool cuda_pool = is_cuda();
    if (cuda_pool) {
        // Fail closed before touching device-global primary-context SFRL pools
        // so secondary CUcontexts can neither reuse primary blocks nor inject
        // secondary allocations into the global cache.
        cuda_assert_primary_context(dev);
    }
    std::unique_lock<std::recursive_mutex> lock(mutex);
    const uint64 cur_stream = active_cuda_stream_tag();
    auto ensure_stream_mode_locked = [&]() {
        if (cuda_pool && dev >= 0 && !multi_stream_mode) {
            if (PREDICT_BRANCH_NOT_TAKEN(sole_ptds_tag == 0)) {
                if (is_ptds_tag(cur_stream)) sole_ptds_tag = cur_stream;
                else promote_to_multi_stream_locked();
            } else if (PREDICT_BRANCH_NOT_TAKEN(cur_stream != sole_ptds_tag)) {
                promote_to_multi_stream_locked();
            }
        }
    };
    ensure_stream_mode_locked();
    auto need_stream_filter = [&]() -> bool {
        if (!cuda_pool) return false;
        // External streams (`kStreamMulti`) may only take retired `kStreamAny` blocks.
        if (cur_stream == kStreamMulti) return true;
        if (has_multiple_stream_tags) return true;
        return sole_stream_tag != kStreamAny && sole_stream_tag != cur_stream;
    };
    auto block_matches_stream = [&](const CachingBlock* b) -> bool {
        return b->owner_stream == kStreamAny
            || (cur_stream != kStreamMulti && b->owner_stream == cur_stream);
    };
    const bool filter_stream = PREDICT_BRANCH_NOT_TAKEN(need_stream_filter());
    size_t padding = cached_allocation_padding;
    #ifdef HAS_ACCELERATOR
    if (PREDICT_BRANCH_NOT_TAKEN(!padding_cached)) {
        padding = backend_ops(accelerator_backend_id()).execution.allocation_padding;
        cached_allocation_padding = padding;
        padding_cached = true;
    }
    #endif
    const size_t requested = size;
    size = align_size(size + padding);
    ++alloc_count;
    CachingBlockPool* blocks = get_blocks(size);
    const size_t cuda_large_seg = (cuda_pool && sfrl_large_block_size_device > 0)
        ? size_t(sfrl_large_block_size_device) : 0;
    const bool restrict_origin = cuda_large_seg > 0 && !retain_free_segments
        && blocks == &large_blocks && size <= cuda_large_seg / 2;
    // Fast-bin LIFO exact-size hit: bypasses std::map and preserves hot L2 lines.
    for (int i = fast_bin_n - 1; i >= 0; --i) {
        CachingBlock* fb = fast_bin[i];
        if (fb->size == size && fb->blocks == blocks
                && (!filter_stream || block_matches_stream(fb))
                && (!restrict_origin || fb->origin_size <= cuda_large_seg)) {
            for (int j = i + 1; j < fast_bin_n; ++j) fast_bin[j - 1] = fast_bin[j];
            fast_bin[--fast_bin_n] = nullptr;
            fb->in_fast_bin = false;
            unlink_stream_tagged_locked(fb);
            unused_memory -= fb->size;
            const int64 popped_split = inactive_split(fb) ? (int64)fb->size : -1;
            fb->occupied = true;
            fb->requested = requested;
            fb->owner_stream = cur_stream;
            fb->recorded_streams.clear();
            allocation = fb->blocks->insert_occupied(fb);
            used_memory += fb->size;
            record_block_alloc(dev, pool_of(fb), (int64)fb->size, (int64)requested,
                               popped_split, -1);
            if (PREDICT_BRANCH_NOT_TAKEN(step_trace_mode.load(std::memory_order_relaxed) & st_memory))
                step_trace_mem(stm_pool, cuda_pool ? dev : -1, fb->size, this, allocation);
            if (PREDICT_BRANCH_NOT_TAKEN(memory_history_mode.load(std::memory_order_relaxed)))
                memory_history_block(mha_alloc, dev, fb->memory_ptr, requested, fb->size);
            if (PREDICT_BRANCH_NOT_TAKEN(capture_held_frees != nullptr))
                note_capture_touch(fb);
            return fb->memory_ptr;
        }
    }
    // Fast-bin missed: drain completed pending-event blocks in O(active_streams)
    // before searching/splitting free pools so completed cross-stream blocks are
    // immediately reused without extra fragmentation or VRAM growth.
    if (PREDICT_BRANCH_NOT_TAKEN(!pending_event_blocks.empty())) {
        process_pending_events_locked();
    }
    // Splitting a dedicated segment for a much smaller allocation pins
    // the whole segment until the last piece dies. Under pressure, prefer
    // a new segment if splitting would strand more than rounding slack.
    // First give the fast bin a chance to supply a closer fit. Already
    // split segments cost no additional reservation and remain reusable.
    auto take_cached = [&](bool allow_any_origin) -> CachingBlock* {
        const bool cur_filter = need_stream_filter();
        const bool cur_restrict = restrict_origin && !allow_any_origin;
        // Populate device_capacity once outside the lookup predicate so
        // `should_skip_whole` performs purely non-throwing arithmetic (never
        // invoking potentially-throwing `memory_info` inside tree traversal).
        #ifdef HAS_ACCELERATOR
        const bool check_whole_skip = !allow_any_origin && !cur_restrict
            && cuda_large_seg && !retain_free_segments
            && blocks == &large_blocks
            && !capture_hold_active.load(std::memory_order_acquire)
            && !graph_capture_active();
        if (check_whole_skip && !device_capacity) {
            size_t available = 0;
            auto target = allocation_device(this);
            backend_ops(target.backend).memory_info(target.index, available, device_capacity);
        }
        const size_t cap_cached = device_capacity;
        const bool held_under_pressure = cap_cached
            && size_t(used_memory + unused_memory) >= cap_cached / 3;
        #endif
        // Shared candidate-rejection predicate across indexed stream, fallback
        // stream, and ordinary lookups. Below pressure, giant-stranding
        // protection is gated on `sfrl_trim_before_grow` so `=0` cleanly
        // restores baseline below-pressure packing alongside disabling trim.
        const size_t aligned_req = (size + LARGE_ALIGN_SIZE - 1) / LARGE_ALIGN_SIZE * LARGE_ALIGN_SIZE;
        auto should_skip_whole = [&](const CachingBlock* cand) noexcept -> bool {
            #ifdef HAS_ACCELERATOR
            if (!check_whole_skip || !cap_cached
                    || cand->prev || cand->next
                    || cand->size < size
                    || cand->size - size < LARGE_ALIGN_SIZE) {
                return false;
            }
            if (held_under_pressure)
                return true;
            if (!sfrl_trim_before_grow)
                return false;
            return is_giant_stranding_split(cand->size, aligned_req, cap_cached);
            #else
            (void)cand;
            (void)aligned_req;
            return false;
            #endif
        };
        if (PREDICT_BRANCH_NOT_TAKEN(cur_filter)) {
            if (!PREDICT_BRANCH_NOT_TAKEN(!blocks->stream_index_active)) {
                CachingBlock* candidate = pop_block_for_stream_pred(
                    blocks, size, cur_stream, cur_restrict ? cuda_large_seg : 0,
                    should_skip_whole);
                if (candidate) unlink_stream_tagged_locked(candidate);
                return candidate;
            }
            CachingBlock* candidate = blocks->blocks.lower_bound(size);
            while (candidate) {
                if (cur_restrict && candidate->size > cuda_large_seg)
                    return nullptr;
                if (block_matches_stream(candidate)
                        && (!cur_restrict || candidate->origin_size <= cuda_large_seg)
                        && !should_skip_whole(candidate)) {
                    blocks->erase(candidate);
                    unlink_stream_tagged_locked(candidate);
                    return candidate;
                }
                candidate = IntrusiveBlockTree::next_node(candidate);
            }
            return nullptr;
        }
        if (cur_restrict) {
            auto* candidate = blocks->pop_block_max_origin(size, cuda_large_seg);
            if (candidate) unlink_stream_tagged_locked(candidate);
            return candidate;
        }
        auto* candidate = blocks->blocks.lower_bound(size);
        while (candidate && should_skip_whole(candidate)) {
            candidate = IntrusiveBlockTree::next_node(candidate);
        }
        if (!candidate) return nullptr;
        blocks->erase(candidate);
        unlink_stream_tagged_locked(candidate);
        return candidate;
    };
    CachingBlock* block = take_cached(false);
    if (block == nullptr && fast_bin_n > 0) {
        flush_fast_bin();
        block = take_cached(false);
    }
    int64 popped_split_size = -1;
    //alloc from GPU
    if (block == nullptr) {
        try_free_this_allocator(&lock);
        size_t alloc_size = allocation_size(size);
        bool check_pressure = blocks == &large_blocks;
#ifdef HAS_ACCELERATOR
        // A small segment can consume the last bytes required for an ACL
        // program load too. Keep the normal CUDA small-pool path untouched.
        if (!check_pressure && is_cuda() && unused_memory > 0)
            check_pressure = backend_ops(accelerator_backend_id()).execution.raw_free_is_synchronous;
#endif
        if (check_pressure) {
            trim_before_growing(alloc_size, &lock);
            // `trim_before_growing` can unlock during device sync, allowing a
            // concurrent PTDS handoff to update `sole_ptds_tag`. Revalidate
            // single-stream ownership immediately after reacquiring `lock`.
            ensure_stream_mode_locked();
        }
        void* ptr = nullptr;
        size_t under_allocation = 0;
        try {
            ptr = underlying->alloc(alloc_size, under_allocation);
        } catch (...) {
            note_counter(dev, sfrl_counter_alloc_retries);
            if (PREDICT_BRANCH_NOT_TAKEN(has_stream_blocks_tracked || !pending_event_blocks.empty())) {
                sync_and_clear_stream_blocks(&lock);
            }
            release_cached(large_blocks, -1, &lock);
            release_cached(small_blocks, -1, &lock);
            // Unlock before gc_all() so async_exec_wait() cannot deadlock if
            // the async executor worker needs this pool to allocate or free.
            lock.unlock();
            gc_all();
            lock.lock();
            // A concurrent PTDS handoff during unlocked `gc_all()` may have
            // transferred `sole_ptds_tag` to another thread while remaining in
            // single-stream mode; promote before retrying cached lookups so
            // unsynchronized foreign PTDS frees are never handed out raw.
            ensure_stream_mode_locked();
            if (PREDICT_BRANCH_NOT_TAKEN(!pending_event_blocks.empty())) {
                process_pending_events_locked();
            }
            // Re-evaluate stream filtering after reacquiring `lock` so blocks
            // freed concurrently on foreign streams are never handed out raw,
            // preserving origin-size restrictions before relaxing them on OOM.
            block = take_cached(false);
            if (block == nullptr && fast_bin_n > 0) {
                flush_fast_bin();
                block = take_cached(false);
            }
            if (block == nullptr) {
                block = take_cached(true);
            }
            if (block != nullptr) {
                unused_memory -= block->size;
                if (inactive_split(block)) popped_split_size = (int64)block->size;
            } else {
                try {
                    ptr = underlying->alloc(alloc_size, under_allocation);
                } catch (...) {
                    note_counter(dev, sfrl_counter_ooms);
                    if (PREDICT_BRANCH_NOT_TAKEN(memory_history_mode.load(std::memory_order_relaxed)))
                        note_history_oom(requested);
                    throw;
                }
            }
        }
        if (block == nullptr) {
            if (PREDICT_BRANCH_NOT_TAKEN(memory_history_mode.load(std::memory_order_relaxed)))
                memory_history_segment(mha_segment_alloc, dev, ptr, alloc_size);
            held_high = std::max(held_high, used_memory + unused_memory + (int64)alloc_size);
            block = new_block(alloc_size, alloc_size, blocks, ptr);
            block->allocation = under_allocation;
            // Fresh segment memory has never been used by any stream yet, so any
            // split remainder can safely stay `kStreamAny`.
            block->owner_stream = kStreamAny;
            block->use_epoch = 0;
            note_segment_allocated(dev, pool_of(block), (int64)alloc_size);
            if (PREDICT_BRANCH_NOT_TAKEN(step_trace_mode.load(std::memory_order_relaxed) & st_memory))
                step_trace_mem(stm_reserve, cuda_pool ? dev : -1, alloc_size, this, 0);
        }
    } else {
        unlink_stream_tagged_locked(block);
        unused_memory -= block->size;
        if (inactive_split(block)) popped_split_size = (int64)block->size;
    }
    int64 rest_split_size = -1;
    if (should_split(block, size)) {
        CachingBlock* rest = new_block(block->size - size, block->origin_size,
            block_pool(block->size - size, block->origin_size), static_cast<char*>(block->memory_ptr) + size);
        rest->allocation = block->allocation;   // same underlying segment
        rest->freed_at = alloc_count;
        rest->owner_stream = block->owner_stream;
        rest->use_epoch = block->use_epoch;
        if (rest->owner_stream != kStreamAny) {
            link_stream_tagged_locked(rest);
        }
        block->size = size;
        if (block->next) {
            block->next->prev = rest;
        }
        rest->next = block->next;
        rest->prev = block;
        block->next = rest;
        rest->blocks->insert(rest);
        unused_memory += rest->size;
        if (inactive_split(rest)) rest_split_size = (int64)rest->size;
    }
    block->occupied = true;
    block->requested = requested;
    block->owner_stream = cur_stream;
    block->recorded_streams.clear();
    allocation = blocks->insert_occupied(block);
    used_memory += block->size;
    record_block_alloc(dev, pool_of(block), (int64)block->size, (int64)requested,
                       popped_split_size, rest_split_size);
    if (PREDICT_BRANCH_NOT_TAKEN(step_trace_mode.load(std::memory_order_relaxed) & st_memory))
        step_trace_mem(stm_pool, cuda_pool ? dev : -1, block->size, this, allocation);
    if (PREDICT_BRANCH_NOT_TAKEN(memory_history_mode.load(std::memory_order_relaxed)))
        memory_history_block(mha_alloc, dev, block->memory_ptr, requested, block->size);
    if (PREDICT_BRANCH_NOT_TAKEN(capture_held_frees != nullptr))
        note_capture_touch(block);
    return block->memory_ptr;
}

void SFRLAllocator::free(void* mem_ptr, size_t size, const size_t& allocation) {
    std::unique_lock<std::recursive_mutex> lock(mutex);
    // free() only trusts `allocation`, so validate it before dereferencing:
    // range, registered, and still occupied. Callers are allowed to pass 0 for
    // mem_ptr (see src/tests/test_sfrl_allocator.cc), but when they do pass one
    // it has to point inside the block the allocation names -- a shared child
    // var passes its own offset pointer with its parent's allocation.
    auto* block = id_space.get_occupied(allocation);
    ASSERT(block->occupied) << "double free of allocation:" << allocation;
    if (mem_ptr)
        ASSERT((char*)mem_ptr >= (char*)block->memory_ptr &&
               (char*)mem_ptr <= (char*)block->memory_ptr + block->size)
            << "mem_ptr does not belong to allocation:" << allocation;
    if (block->share_times == 0) {
        if (PREDICT_BRANCH_NOT_TAKEN(capture_held_frees != nullptr))
            note_capture_touch(block);
        id_space.erase_occupied_checked(allocation, block);
        const int dev = device();
        const bool cuda_pool = is_cuda();
        const int blk_pool = pool_of(block);
        const int64 blk_size = (int64)block->size;
        const int64 blk_requested = (int64)block->requested;
        void* const orig_mem_ptr = block->memory_ptr;
        used_memory -= block->size;
        unused_memory += block->size;
        const uint64 cur_epoch = g_sfrl_sync_epoch.load(std::memory_order_acquire);
        block->use_epoch = cur_epoch;
        if (cuda_pool && dev >= 0) {
            const uint64 cur_stream = active_cuda_stream_tag();
            if (!multi_stream_mode) {
                if (PREDICT_BRANCH_NOT_TAKEN(sole_ptds_tag == 0) && is_ptds_tag(cur_stream)) {
                    sole_ptds_tag = cur_stream;
                }
                if (cur_stream == sole_ptds_tag
                        && (block->owner_stream == kStreamAny || block->owner_stream == sole_ptds_tag)
                        && block->recorded_streams.empty()) {
                    block->owner_stream = kStreamAny;
                    block->use_epoch = 0;
                    untagged_ptds_free_epoch = cur_epoch;
                } else {
                    promote_to_multi_stream_locked();
                }
            }
            if (PREDICT_BRANCH_NOT_TAKEN(multi_stream_mode)) {
            if (block->owner_stream == kStreamAny) {
                block->owner_stream = cur_stream;
            } else if (block->owner_stream == kStreamMulti) {
                block->recorded_streams.clear();
            } else if (is_ptds_tag(block->owner_stream) && !is_ptds_tag(cur_stream)) {
                // Allocated on a PTDS thread and freed while a user/external stream
                // is active: protect both streams until their work completes.
                if (cur_stream == kStreamMulti) {
                    // Non-owning external stream: conservatively quarantine to kStreamMulti.
                    block->owner_stream = kStreamMulti;
                    block->recorded_streams.clear();
                } else {
                    try {
                        if (std::find(block->recorded_streams.begin(), block->recorded_streams.end(), cur_stream)
                                == block->recorded_streams.end()) {
                            block->recorded_streams.push_back(cur_stream);
                        }
                    } catch (...) {
                        block->owner_stream = kStreamMulti;
                        block->recorded_streams.clear();
                    }
                }
            }
            if (is_owned_stream_tag(block->owner_stream)
                    && block->recorded_streams.empty()) {
                const uint64 owner_gen = owned_stream_gen_from_tag(block->owner_stream);
                if (block->owner_stream != cur_stream
                        || PREDICT_BRANCH_NOT_TAKEN(cuda_owned_stream_sync_failed(owner_gen))) {
                    const auto st = cuda_owned_stream_status(owner_gen);
                    if (st == OwnedStreamState::RetiredOk) {
                        // Owning stream was cleanly synchronized and destroyed while
                        // this tensor survived: immediately retire block to `kStreamAny`.
                        block->owner_stream = kStreamAny;
                        block->use_epoch = 0;
                    } else if (st == OwnedStreamState::FailedDestroy) {
                        block->owner_stream = kStreamMulti;
                    }
                }
            }
            if (PREDICT_BRANCH_NOT_TAKEN(!block->recorded_streams.empty())) {
                bool retired_all = false;
                bool quarantined_to_pending = false;
                size_t enqueued_queues_count = 0;
#ifdef HAS_ACCELERATOR
                const auto& ops = backend_ops(accelerator_backend_id());
                SmallVector<std::pair<uint64, void*>, 4> recorded_events;
                if (!graph_capture_active() && capture_held_frees == nullptr
                        && block->owner_stream != kStreamMulti
                        && ops.event_record && ops.event_query) {
                    bool recorded_ok = true;
                    try {
                        SmallVector<uint64, 4> fence_streams;
                        for (uint64 s_tag : block->recorded_streams)
                            fence_streams.push_back(s_tag);
                        if (block->owner_stream != kStreamAny
                                && std::find(fence_streams.begin(), fence_streams.end(), block->owner_stream)
                                        == fence_streams.end()) {
                            fence_streams.push_back(block->owner_stream);
                        }
                        Device target{ops.id, dev};
                        block->pending_events.clear();
                        for (const uint64 s_tag : fence_streams) {
                            if (s_tag == kStreamAny) continue;
                            if (s_tag == kStreamMulti) {
                                recorded_ok = false;
                                break;
                            }
                            if (is_ptds_tag(s_tag)) {
                                // Only record on PTDS if freeing on the SAME host thread;
                                // another host thread's `cudaStreamPerThread` is a different
                                // CUDA stream, so fall back to `kStreamMulti` safely.
                                if (s_tag != current_thread_ptds_tag()) {
                                    recorded_ok = false;
                                    break;
                                }
                                void* ev = acquire_event_locked();
                                if (!ev) { recorded_ok = false; break; }
                                try {
                                    ops.event_record(
                                        BackendEvent{target, ev},
                                        BackendStream{target, nullptr});
                                    recorded_events.emplace_back(s_tag, ev);
                                } catch (...) {
                                    release_event_locked(ev);
                                    recorded_ok = false;
                                    break;
                                }
                            } else {
                                const uint64 s_gen = owned_stream_gen_from_tag(s_tag);
                                void* ev = acquire_event_locked();
                                if (!ev) { recorded_ok = false; break; }
                                const auto st = cuda_owned_stream_record_event(dev, s_gen, ev);
                                if (st == OwnedStreamEventStatus::Recorded) {
                                    try {
                                        recorded_events.emplace_back(s_tag, ev);
                                    } catch (...) {
                                        release_event_locked(ev);
                                        recorded_ok = false;
                                        break;
                                    }
                                } else if (st == OwnedStreamEventStatus::RetiredAlready) {
                                    release_event_locked(ev);
                                } else {
                                    release_event_locked(ev);
                                    recorded_ok = false;
                                    break;
                                }
                            }
                        }
                        if (recorded_ok && !recorded_events.empty()) {
                            // Grow `pending_event_blocks` geometrically and enqueue into
                            // per-stream FIFO queues before committing accounting so no
                            // allocation can throw after state updates.
                            const size_t cur_sz = pending_event_blocks.size();
                            const size_t cur_cap = pending_event_blocks.capacity();
                            if (cur_sz == cur_cap) {
                                pending_event_blocks.reserve(cur_cap ? cur_cap * 2 : 16);
                            }
                            for (const auto& pair_ev : recorded_events) {
                                const uint64 s_tag = pair_ev.first;
                                void* ev = pair_ev.second;
                                PendingStreamEventQueue* target_q = nullptr;
                                for (auto& q : pending_event_queues) {
                                    if (q.stream_tag == s_tag) { target_q = &q; break; }
                                }
                                if (!target_q) {
                                    pending_event_queues.push_back(PendingStreamEventQueue{s_tag, {}});
                                    target_q = &pending_event_queues.back();
                                }
                                target_q->events.push_back(PendingStreamEvent{ev, block});
                                ++enqueued_queues_count;
                            }
                            quarantined_to_pending = true;
                        } else if (recorded_ok && recorded_events.empty()) {
                            retired_all = true;
                        }
                    } catch (...) {
                        recorded_ok = false;
                        quarantined_to_pending = false;
                        retired_all = false;
                    }
                    if (!quarantined_to_pending) {
                        // Roll back any partial per-stream FIFO enqueues in LIFO order before releasing events.
                        for (size_t ri = enqueued_queues_count; ri-- > 0; ) {
                            const uint64 s_tag = recorded_events[ri].first;
                            for (size_t qi = 0; qi < pending_event_queues.size(); ++qi) {
                                if (pending_event_queues[qi].stream_tag == s_tag) {
                                    if (!pending_event_queues[qi].events.empty()
                                            && pending_event_queues[qi].events.back().block == block) {
                                        pending_event_queues[qi].events.pop_back();
                                    }
                                    if (pending_event_queues[qi].events.empty()) {
                                        if (qi + 1 != pending_event_queues.size())
                                            pending_event_queues[qi] = std::move(pending_event_queues.back());
                                        pending_event_queues.pop_back();
                                    }
                                    break;
                                }
                            }
                        }
                        for (const auto& pair_ev : recorded_events) release_event_locked(pair_ev.second);
                    }
                }
#endif
                block->recorded_streams.clear();
                if (quarantined_to_pending) {
                    block->occupied = false;
                    block->in_pending_events = true;
                    block->owner_stream = kStreamMulti;
                    block->freed_at = alloc_count;
                    block->blocks = block_pool(block->size, block->origin_size);
                    block->pending_event_remaining = enqueued_queues_count;
                    block->pending_event_idx = pending_event_blocks.size();
                    // Commit non-throwing pending-event bookkeeping BEFORE optional
                    // profiler hooks so an OOM in telemetry cannot desync queues.
                    pending_event_blocks.push_back(block);
                    ++queued_pending_blocks;
                    set_stream_blocks_flag_locked(true);
                    const int64 self_split = inactive_split(block) ? blk_size : -1;
                    record_block_free(dev, blk_pool, blk_size, blk_requested, 0, 0, self_split);
                    if (PREDICT_BRANCH_NOT_TAKEN(step_trace_mode.load(std::memory_order_relaxed) & st_memory))
                        step_trace_mem(stm_pool, dev, -blk_size, this, allocation);
                    if (PREDICT_BRANCH_NOT_TAKEN(memory_history_mode.load(std::memory_order_relaxed)))
                        memory_history_block(mha_free_requested, dev, orig_mem_ptr, blk_requested, (size_t)blk_size);
                    return;
                }
                if (retired_all) {
                    // Every recorded stream (including owner) was an owned stream
                    // that already synchronized and retired cleanly.
                    block->owner_stream = kStreamAny;
                    block->use_epoch = 0;
                } else {
                    // Fallback during graph capture, cross-thread PTDS free, external
                    // stream, or CUDA event creation/record failure: quarantine this
                    // block under `kStreamMulti` in the intrusive free tree until a
                    // verified device sync retires it.
                    block->owner_stream = kStreamMulti;
                }
            }
            }
        }
        if (!PREDICT_BRANCH_NOT_TAKEN(capture_held_frees != nullptr)
                && !retain_free_segments
                && block->owner_stream != kStreamMulti
                && !memory_history_mode.load(std::memory_order_relaxed)) {
            // Keep block->occupied == true during eviction so evict_fast_block
            // cannot coalesce with `block` before it enters fast_bin.
            if (fast_bin_n == FAST_BIN_CAP) {
                evict_fast_block(fast_bin[0]);
            }
            block->occupied = false;
            const int64 self_split = inactive_split(block) ? blk_size : -1;
            record_block_free(dev, blk_pool, blk_size, blk_requested, 0, 0, self_split);
            if (PREDICT_BRANCH_NOT_TAKEN(step_trace_mode.load(std::memory_order_relaxed) & st_memory))
                step_trace_mem(stm_pool, cuda_pool ? dev : -1, -blk_size, this, allocation);
            block->freed_at = alloc_count;
            block->blocks = block_pool(block->size, block->origin_size);
            block->in_fast_bin = true;
            fast_bin[fast_bin_n++] = block;
            if (block->owner_stream != kStreamAny) {
                link_stream_tagged_locked(block);
            }
            return;
        }
        block->occupied = false;
        // The free neighbours it absorbs stop being separate inactive splits;
        // what remains is one, unless it is now the whole segment.
        int64 merged_count = 0;
        int64 merged_bytes = 0;
        while (sfrl_can_coalesce_free_neighbor(block, block->prev)) {
            CachingBlock* p = block->prev;
            if (inactive_split(p)) {
                ++merged_count;
                merged_bytes += (int64)p->size;
            }
            if (p->use_epoch > block->use_epoch) block->use_epoch = p->use_epoch;
            try_merge_two_blocks(block, p);
        }
        while (sfrl_can_coalesce_free_neighbor(block, block->next)) {
            CachingBlock* n = block->next;
            if (inactive_split(n)) {
                ++merged_count;
                merged_bytes += (int64)n->size;
            }
            if (n->use_epoch > block->use_epoch) block->use_epoch = n->use_epoch;
            try_merge_two_blocks(block, n);
        }
        const int64 merged_split_size = inactive_split(block) ? (int64)block->size : -1;
        record_block_free(dev, blk_pool, blk_size, blk_requested,
                          merged_count, merged_bytes, merged_split_size);
        if (PREDICT_BRANCH_NOT_TAKEN(step_trace_mode.load(std::memory_order_relaxed) & st_memory))
            step_trace_mem(stm_pool, cuda_pool ? dev : -1, -blk_size, this, allocation);
        if (PREDICT_BRANCH_NOT_TAKEN(memory_history_mode.load(std::memory_order_relaxed)))
            memory_history_block(mha_free_requested, dev, orig_mem_ptr, blk_requested, (size_t)blk_size);
        block->freed_at = alloc_count;
        block->blocks = block_pool(block->size, block->origin_size);
        block->blocks->insert(block);
        if (block->owner_stream != kStreamAny) {
            link_stream_tagged_locked(block);
        }
    } else {
        --block->share_times;
    }
}

void SFRLAllocator::gc() {
    // gc_all() is reachable both from Python (jt.gc()) and from inside another
    // allocator's alloc() retry, so it must never block: try_lock keeps two
    // threads from taking two instance locks in opposite orders. The recursive
    // mutex makes the same-thread reentry from our own retry path succeed.
    std::unique_lock<std::recursive_mutex> lock(mutex, std::try_to_lock);
    if (!lock.owns_lock()) return;
    release_cached(small_blocks, -1, &lock);
    release_cached(large_blocks, -1, &lock);
}

void SFRLAllocator::note_capture_touch(CachingBlock* block) {
    char* begin = (char*)block->memory_ptr;
    capture_touched.emplace_back(begin, begin + block->size);
}

// Detach [begin, end) of the free block `block` as a block of its own, still
// free and out of every pool, putting what lies outside it back in the pools.
CachingBlock* SFRLAllocator::carve_free(CachingBlock* block, char* begin, char* end) {
    const uint64 orig_stream = block->owner_stream;
    const uint64 orig_epoch = block->use_epoch;
    unlink_stream_tagged_locked(block);
    block->blocks->erase(block);
    unused_memory -= block->size;
    auto split_after = [&](CachingBlock* b, size_t size) {
        auto* rest = new_block(b->size - size, b->origin_size,
            block_pool(b->size - size, b->origin_size), (char*)b->memory_ptr + size);
        rest->allocation = b->allocation;
        rest->owner_stream = orig_stream;
        rest->use_epoch = orig_epoch;
        b->size = size;
        if (b->next) b->next->prev = rest;
        rest->next = b->next;
        rest->prev = b;
        b->next = rest;
        return rest;
    };
    char* b0 = (char*)block->memory_ptr;
    if (begin > b0 && size_t(begin - b0) >= ALIGN_SIZE) {
        auto* rest = split_after(block, begin - b0);
        block->blocks = block_pool(block->size, block->origin_size);
        block->blocks->insert(block);
        if (block->owner_stream != kStreamAny) link_stream_tagged_locked(block);
        unused_memory += block->size;
        block = rest;
    }
    char* b1 = (char*)block->memory_ptr + block->size;
    if (end < b1 && size_t(b1 - end) >= ALIGN_SIZE) {
        auto* rest = split_after(block, end - (char*)block->memory_ptr);
        rest->blocks->insert(rest);
        if (rest->owner_stream != kStreamAny) link_stream_tagged_locked(rest);
        unused_memory += rest->size;
    }
    return block;
}

void SFRLAllocator::fence_capture(vector<Allocation>& held) {
    std::unique_lock<std::recursive_mutex> lock(mutex);
    flush_fast_bin();
    if (capture_touched.empty()) return;
#ifdef HAS_ACCELERATOR
    // A private graph pool already owns its segments exclusively and pins them
    // via `retain_free_segments = true` in `graph_pool_capture_complete()`,
    // which immediately frees every block in `held` belonging to the active
    // pool. Skipping carve+occupy avoids spiking `sfrl_device_peak_bytes` and
    // keeps the pool's free blocks coalesced for subsequent shape captures.
    if (is_cuda() && this == graph_pool_allocator(allocation_device(this))) {
        capture_touched.clear();
        return;
    }
#endif
    auto& spans = capture_touched;
    std::sort(spans.begin(), spans.end());
    size_t n = 0;
    for (auto& span : spans) {
        if (n && span.first <= spans[n - 1].second)
            spans[n - 1].second = std::max(spans[n - 1].second, span.second);
        else
            spans[n++] = span;
    }
    spans.resize(n);
    // The part of [begin, end) the recording touched, as one range.
    auto touched = [&](char* begin, char* end) -> pair<char*, char*> {
        auto it = std::upper_bound(spans.begin(), spans.end(), std::make_pair(begin, begin));
        if (it != spans.begin() && std::prev(it)->second > begin) --it;
        char* lo = nullptr;
        char* hi = nullptr;
        for (; it != spans.end() && it->first < end; ++it) {
            if (!lo) lo = std::max(it->first, begin);
            hi = std::min(it->second, end);
        }
        return {lo, hi};
    };
    vector<CachingBlock*> free_blocks;
    for (auto* pool : {&small_blocks, &large_blocks})
        for (auto& kv : pool->blocks) free_blocks.push_back(kv.second);
    const int dev = device();
    for (auto* block : free_blocks) {
        char* begin = (char*)block->memory_ptr;
        auto range = touched(begin, begin + block->size);
        if (!range.first) continue;
        // The statistics see the free block go and, out of it, a held block
        // and whatever free remainders the carving split off.
        const int64 old_split_size = inactive_split(block) ? (int64)block->size : -1;
        CachingBlock* left = block;
        CachingBlock* right = block->next;
        block = carve_free(block, range.first, range.second);
        block->occupied = true;
        const int64 left_split_size = (left != block && inactive_split(left)) ? (int64)left->size : -1;
        const int64 right_split_size = (block->next != right && inactive_split(block->next)) ? (int64)block->next->size : -1;
        block->requested = block->size;
        record_fence_carve(dev, pool_of(block), (int64)block->size,
                           old_split_size, left_split_size, right_split_size);
        size_t id = block->blocks->insert_occupied(block);
        used_memory += block->size;
        if (PREDICT_BRANCH_NOT_TAKEN(step_trace_mode.load(std::memory_order_relaxed) & st_memory))
            step_trace_mem(stm_pool, is_cuda() ? dev : -1, (int64)block->size, this, id);
        if (PREDICT_BRANCH_NOT_TAKEN(memory_history_mode.load(std::memory_order_relaxed)))
            memory_history_block(mha_alloc, dev, block->memory_ptr, (int64)block->size, (int64)block->size);
        held.emplace_back(block->memory_ptr, id, block->size, this);
    }
    spans.clear();
}

void sfrl_fence_capture(vector<Allocation>& held) {
    std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
    for (auto* allocator : SFRLAllocator::sfrl_allocators)
        allocator->fence_capture(held);
}

uint64 sfrl_advance_stream_epoch() {
    return g_sfrl_sync_epoch.fetch_add(1, std::memory_order_acq_rel);
}

bool sfrl_has_any_user_stream_blocks() {
    return g_sfrl_allocators_with_stream_blocks.load(std::memory_order_acquire) > 0;
}

bool sfrl_cached_block_owner_tag(int device, uint64 ptr, uint64& out_tag) {
    out_tag = 0;
    if (!ptr) return false;
    auto covers = [ptr](const CachingBlock* b) noexcept -> bool {
        if (!b || !b->memory_ptr || !b->size) return false;
        const uint64 lo = reinterpret_cast<uint64>(b->memory_ptr);
        return ptr >= lo && ptr < lo + static_cast<uint64>(b->size);
    };
    std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
    for (auto* allocator : SFRLAllocator::sfrl_allocators) {
        if (!allocator->is_cuda()) continue;
        if (device >= 0 && allocator->device() != device) continue;
        std::unique_lock<std::recursive_mutex> lk(allocator->mutex);
        auto effective_tag = [&](const CachingBlock* b) noexcept -> uint64 {
            if (b->owner_stream == SFRLAllocator::kStreamAny
                    && !allocator->multi_stream_mode
                    && allocator->sole_ptds_tag != 0
                    && allocator->untagged_ptds_free_epoch > load_device_synced_epoch(allocator->device())) {
                return allocator->sole_ptds_tag;
            }
            return b->owner_stream;
        };
        for (int i = 0; i < allocator->fast_bin_n; ++i) {
            if (covers(allocator->fast_bin[i])) {
                out_tag = effective_tag(allocator->fast_bin[i]);
                return true;
            }
        }
        for (auto* b : allocator->pending_event_blocks) {
            if (covers(b)) {
                out_tag = b->owner_stream;
                return true;
            }
        }
        for (auto* pool : {&allocator->small_blocks, &allocator->large_blocks}) {
            for (CachingBlock* b = pool->blocks.first(); b; b = IntrusiveBlockTree::next_node(b)) {
                if (covers(b)) {
                    out_tag = effective_tag(b);
                    return true;
                }
            }
        }
    }
    return false;
}

void sfrl_release_stream_blocks(int device, uint64 stream_tag, uint64 max_epoch) {
    if (stream_tag == SFRLAllocator::kStreamAny) {
        if (device >= 0) {
            sfrl_note_device_synced(device, max_epoch);
        } else {
            for (int d = 0; d < kMaxTrackedSyncDevices; ++d)
                sfrl_note_device_synced(d, max_epoch);
        }
        if (g_sfrl_allocators_with_stream_blocks.load(std::memory_order_acquire) <= 0)
            return;
    } else if (g_sfrl_allocators_with_stream_blocks.load(std::memory_order_acquire) <= 0
            && !SFRLAllocator::is_ptds_tag(stream_tag)) {
        return;
    }
    std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
    for (auto* allocator : SFRLAllocator::sfrl_allocators) {
        if (!allocator->is_cuda()) continue;
        if (device >= 0 && allocator->device() != device) continue;
        std::unique_lock<std::recursive_mutex> lk(allocator->mutex);
        if (!allocator->multi_stream_mode && allocator->untagged_ptds_free_epoch > 0
                && allocator->untagged_ptds_free_epoch <= max_epoch
                && (stream_tag == SFRLAllocator::kStreamAny
                    || stream_tag == allocator->sole_ptds_tag)) {
            allocator->untagged_ptds_free_epoch = 0;
        }
        allocator->clear_stream_blocks_locked(stream_tag, max_epoch);
    }
}

void sfrl_handoff_ptds_stream_blocks(int device, uint64 src_ptds,
                                     uint64 dst_ptds, uint64 max_epoch) {
    if (!SFRLAllocator::is_ptds_tag(src_ptds)
            || !SFRLAllocator::is_ptds_tag(dst_ptds)
            || src_ptds == dst_ptds)
        return;
    const uint64 handoff_epoch = sfrl_advance_stream_epoch();
    std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
    for (auto* allocator : SFRLAllocator::sfrl_allocators) {
        if (!allocator->is_cuda()) continue;
        if (device >= 0 && allocator->device() != device) continue;
        std::unique_lock<std::recursive_mutex> lk(allocator->mutex);
        if (!allocator->multi_stream_mode) {
            if (allocator->sole_ptds_tag == src_ptds) {
                const uint64 synced = load_device_synced_epoch(allocator->device());
                if (allocator->untagged_ptds_free_epoch <= synced) {
                    allocator->untagged_ptds_free_epoch = 0;
                    allocator->sole_ptds_tag = dst_ptds;
                } else if (allocator->untagged_ptds_free_epoch <= max_epoch) {
                    allocator->sole_ptds_tag = dst_ptds;
                    allocator->untagged_ptds_free_epoch = handoff_epoch;
                }
            }
            continue;
        }
        allocator->handoff_ptds_stream_blocks_locked(
            src_ptds, dst_ptds, max_epoch, handoff_epoch);
    }
}

void sfrl_record_block_stream(Allocator* alloc, size_t allocation, uint64 stream_handle) {
    if (!alloc || !allocation) return;
    // Unwrap thin allocator wrappers (`StatAllocator`, `SharedAllocator`) so
    // `Tensor.record_stream` reaches the underlying caching pool cleanly.
    for (int depth = 0; depth < 8 && alloc; ++depth) {
        if (auto* stat = dynamic_cast<StatAllocator*>(alloc)) {
            alloc = stat->underlying;
            continue;
        }
        if (auto* shared = dynamic_cast<SharedAllocator*>(alloc)) {
            std::lock_guard<std::recursive_mutex> slk(shared->mutex);
            auto it = shared->blocks.find(allocation);
            if (it == shared->blocks.end()) return;
            allocation = it->second.allocation;
            alloc = shared->underlying;
            continue;
        }
        break;
    }
    auto* sfrl = dynamic_cast<SFRLAllocator*>(alloc);
    if (!sfrl || !sfrl->is_cuda()) return;
    const int dev = sfrl->device();
    uint64 tag = 0;
    bool external_stream = false;
    if (stream_handle == 0) {
        tag = current_thread_ptds_tag();
    } else {
        const uint64 gen = cuda_user_stream_owned_gen(dev, stream_handle);
        if (gen != 0) {
            tag = SFRLAllocator::owned_stream_tag(gen);
        } else {
            // Non-owning external stream: never retain its raw handle for
            // deferred `cudaEventRecord` in `free()` because external code
            // controls its lifetime; conservatively quarantine to `kStreamMulti`.
            external_stream = true;
        }
    }
    std::unique_lock<std::recursive_mutex> lk(sfrl->mutex);
    if (allocation >= sfrl->id_space.occupied_id_mapper.size()) return;
    auto* block = sfrl->id_space.occupied_id_mapper[allocation];
    if (!block || !block->occupied) return;
    sfrl->promote_to_multi_stream_locked();
    if (external_stream || block->owner_stream == SFRLAllocator::kStreamMulti) {
        block->owner_stream = SFRLAllocator::kStreamMulti;
        block->recorded_streams.clear();
        sfrl->note_stream_tag_locked(SFRLAllocator::kStreamMulti);
        return;
    }
    if (block->owner_stream == tag && block->recorded_streams.empty())
        return;
    if (std::find(block->recorded_streams.begin(), block->recorded_streams.end(), tag)
            == block->recorded_streams.end()) {
        block->recorded_streams.push_back(tag);
    }
    sfrl->set_stream_blocks_flag_locked(true);
}

bool SFRLAllocator::share_with(size_t size, size_t allocation, size_t offset) {
    std::unique_lock<std::recursive_mutex> lock(mutex);
    auto* block = id_space.get_occupied(allocation);
    ASSERT(block->occupied) << "share_with a freed allocation:" << allocation;
    if (offset > block->size || size > block->size - offset) return false;
    ++block->share_times;
    return true;
}

} // jittor
