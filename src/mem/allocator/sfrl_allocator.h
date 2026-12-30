// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <deque>
#include <tuple>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#include "mem/allocator.h"

namespace jittor {
struct CachingBlockPool;
struct SFRLAllocator;

struct CachingBlock {
    size_t size;
    // origin size before split
    size_t origin_size;
    size_t id;
    // allocation handle of the underlying allocator for the whole segment this
    // block was split out of; every piece of one segment carries the same value
    // and it must be handed back verbatim when the segment is released.
    size_t allocation;
    size_t share_times;
    // What the caller asked for, before alignment, while occupied.
    size_t requested = 0;
    void* memory_ptr;
    CachingBlockPool* blocks;
    CachingBlock* prev;
    CachingBlock* next;
    // Intrusive red-black tree links for CachingBlockPool (zero heap alloc/free
    // on insert/erase/pop_block and O(1) lookup on neighbor coalescing).
    CachingBlock* rb_left = nullptr;
    CachingBlock* rb_right = nullptr;
    CachingBlock* rb_parent = nullptr;
    bool rb_red = false;
    bool in_pool = false;
    // Secondary intrusive red-black tree links for per-stream free pools
    // (lazily populated only in multi_stream_mode for O(log N) stream-filtered
    // best-fit lookup, eliminating O(N^2) scans past foreign-stream blocks).
    CachingBlock* sb_left = nullptr;
    CachingBlock* sb_right = nullptr;
    CachingBlock* sb_parent = nullptr;
    bool sb_red = false;
    bool in_stream_pool = false;
    uint64 stream_pool_tag = 0;
    bool occupied;
    bool in_fast_bin = false;
    // The owning allocator's allocation count when this block last became
    // free: how long a free segment has sat unused (see trim_before_growing).
    uint64 freed_at = 0;
    // Globally unique monotonic stream token for CUDA cross-stream isolation
    // (NEVER a raw CUDA stream pointer):
    // 0 (kStreamAny) = retired / idle (reusable by any stream),
    // even > 0 = owned user stream generation token (`gen << 1`),
    // odd >= 3 (< UINT64_MAX) = per-host-thread PTDS tag (`current_thread_ptds_tag()`),
    // UINT64_MAX (kStreamMulti) = quarantined (external-stream origin, cross-stream
    //                             fallback, or failed destroy; retires on device sync).
    uint64 owner_stream = 0;
    // Monotonic sync epoch observed when this block was last allocated/freed,
    // so concurrent stream/device syncs only retire blocks freed before sync.
    uint64 use_epoch = 0;
    bool in_pending_events = false;
    // Index inside SFRLAllocator::pending_event_blocks for O(1) swap-remove,
    // remaining unfinished events across per-stream FIFO event queues, and
    // whether a failed event_query requires verified device sync to retire.
    size_t pending_event_idx = ~size_t(0);
    size_t pending_event_remaining = 0;
    bool has_failed_pending_event = false;
    // Intrusive doubly-linked list of free blocks in `fast_bin` or free pools
    // whose `owner_stream != kStreamAny`, allowing O(K) stream retirement on
    // sync instead of scanning every free block in small_blocks/large_blocks.
    CachingBlock* stream_tagged_prev = nullptr;
    CachingBlock* stream_tagged_next = nullptr;
    bool in_stream_tagged_list = false;
    // Extra monotonic stream tags recorded via `Tensor.record_stream` while
    // occupied (empty on the common single-stream path -> zero heap allocation).
    std::vector<uint64> recorded_streams;
    // Non-blocking backend completion events awaited before returning this block
    // to the free pools (empty except for cross-stream `record_stream` frees).
    std::vector<void*> pending_events;
    
    CachingBlock(size_t size, size_t origin_size);
    CachingBlock(size_t size, size_t origin_size, CachingBlockPool* blocks, void* memory_ptr);
};

// The block ids an allocator hands out as `allocation` handles, and the table
// that maps a live id back to its block.
//
// This used to be a process-wide static: one counter and one eagerly
// allocated 16 MB pointer array (`CachingBlock*[1<<21]`) shared by the CPU
// pool, the CUDA pool, the host pool, the dual staging pools and the temp
// pools alike. Sharing one id space across devices is not merely wasteful:
// an id handed out by one device's pool indexes the same table slot as an id
// from another's, so `free(ptr, size, allocation)` cannot tell which pool an
// allocation came from, and per-device pools (see get_allocator(device, ...))
// could not exist at all. The space now belongs to one allocator instance,
// and the table grows to the number of allocations that instance actually has
// live -- typically a few thousand slots, not two million.
struct BlockIdSpace {
    // Ids start at 1: slot 0 is never a live allocation, so a zero
    // `allocation` handle is always a caller error rather than a hit.
    //
    // Ids are recycled, so this bounds the allocations live *at once*, not
    // the allocations ever made. It used to be 1 << 21 because the pool key
    // packed `origin_size * ID_LIMIT + id` into one word; a lazily built graph
    // can legitimately hold more than two million small buffers at its peak
    // (1024 tensor-network samples of a 30-qubit circuit hold about eight
    // million, ~28 GB), and the run then failed with the process's allocator
    // left unusable. With the key a tuple the limit only guards against a
    // corrupted counter; memory runs out long before it.
    static const size_t ID_LIMIT = size_t(1) << 40;
    // Guarded by the owning allocator's lock, not a lock of its own: every way
    // in -- SFRLAllocator::alloc, free, gc, fence_capture and share_with, and
    // the pool helpers only they call -- already holds `SFRLAllocator::mutex`.
    // A second lock here was taken and dropped up to five times per alloc and
    // free, for nothing it could still exclude.
    // ids released by recycle_block_id, reused before the counter grows
    std::vector<size_t> free_ids;
    size_t tot_block_id = 0;
    // index -> block, sized to tot_block_id+1; every new slot is nullptr, so
    // an id that was never handed out reads as "not found" instead of as
    // whatever the heap happened to hold.
    std::vector<CachingBlock*> occupied_id_mapper;
    // TEMP DIAGNOSTIC (the shared-parameter storage race): id -> the last few things that happened to
    // it, newest last. Only written when KI007_TRACE is set.
    std::unordered_map<size_t, std::vector<string>> id_events;
    void note(size_t id, const char* what, size_t size);

    size_t new_block_id();
    void recycle_block_id(size_t id);
    void set_occupied(size_t id, CachingBlock* block);
    // return a block from the table, validating the id first.
    CachingBlock* get_occupied(size_t allocation);
    // Validate id and remove from occupied table in one pass (avoids double lookup in free).
    CachingBlock* erase_occupied_checked(size_t allocation, CachingBlock* block);
    // delete and return a block from the table and recycle its id.
    CachingBlock* erase_occupied(size_t allocation);
};

template <bool UseStreamLinks>
struct BlockTreeLinks;

template <>
struct BlockTreeLinks<false> {
    static inline CachingBlock*& left(CachingBlock* n) noexcept { return n->rb_left; }
    static inline CachingBlock*& right(CachingBlock* n) noexcept { return n->rb_right; }
    static inline CachingBlock*& parent(CachingBlock* n) noexcept { return n->rb_parent; }
    static inline bool& red(CachingBlock* n) noexcept { return n->rb_red; }
    static inline bool& present(CachingBlock* n) noexcept { return n->in_pool; }
};

template <>
struct BlockTreeLinks<true> {
    static inline CachingBlock*& left(CachingBlock* n) noexcept { return n->sb_left; }
    static inline CachingBlock*& right(CachingBlock* n) noexcept { return n->sb_right; }
    static inline CachingBlock*& parent(CachingBlock* n) noexcept { return n->sb_parent; }
    static inline bool& red(CachingBlock* n) noexcept { return n->sb_red; }
    static inline bool& present(CachingBlock* n) noexcept { return n->in_stream_pool; }
};

template <bool UseStreamLinks>
struct IntrusiveBlockTreeT {
    using L = BlockTreeLinks<UseStreamLinks>;
    CachingBlock* root = nullptr;
    size_t count = 0;

    static inline bool less(const CachingBlock* a, const CachingBlock* b) noexcept {
        if (a->size != b->size) return a->size < b->size;
        if (a->origin_size != b->origin_size) return a->origin_size < b->origin_size;
        if (a->memory_ptr != b->memory_ptr)
            return reinterpret_cast<uintptr_t>(a->memory_ptr) < reinterpret_cast<uintptr_t>(b->memory_ptr);
        return a < b;
    }

    static inline CachingBlock* min_in(CachingBlock* n) noexcept {
        while (n && L::left(n)) n = L::left(n);
        return n;
    }
    static inline CachingBlock* max_in(CachingBlock* n) noexcept {
        while (n && L::right(n)) n = L::right(n);
        return n;
    }
    static inline CachingBlock* next_node(CachingBlock* n) noexcept {
        if (!n) return nullptr;
        if (L::right(n)) return min_in(L::right(n));
        CachingBlock* p = L::parent(n);
        while (p && n == L::right(p)) {
            n = p;
            p = L::parent(p);
        }
        return p;
    }
    static inline CachingBlock* prev_node(CachingBlock* n) noexcept {
        if (!n) return nullptr;
        if (L::left(n)) return max_in(L::left(n));
        CachingBlock* p = L::parent(n);
        while (p && n == L::left(p)) {
            n = p;
            p = L::parent(p);
        }
        return p;
    }

    inline bool empty() const noexcept { return count == 0; }
    inline size_t size() const noexcept { return count; }
    inline CachingBlock* first() const noexcept { return root ? min_in(root) : nullptr; }
    inline CachingBlock* last() const noexcept { return root ? max_in(root) : nullptr; }

    inline CachingBlock* lower_bound(size_t req_size) const noexcept {
        CachingBlock* cur = root;
        CachingBlock* best = nullptr;
        while (cur) {
            if (cur->size >= req_size) {
                best = cur;
                cur = L::left(cur);
            } else {
                cur = L::right(cur);
            }
        }
        return best;
    }

    void rotate_left(CachingBlock* x) noexcept;
    void rotate_right(CachingBlock* y) noexcept;
    void insert(CachingBlock* z) noexcept;
    void erase(CachingBlock* z) noexcept;

    // Range-for and reverse-iterator compatibility (`first` = (size, origin_size, id),
    // `second` = CachingBlock*) for external diagnostics (mem_info.cc, memory_history.cc, step_trace.cc).
    struct Entry {
        std::tuple<size_t, size_t, size_t> first{0, 0, 0};
        CachingBlock* second = nullptr;
        static inline Entry make(CachingBlock* p) noexcept {
            if (!p) return Entry{};
            return Entry{std::tuple<size_t, size_t, size_t>(p->size, p->origin_size, p->id), p};
        }
    };
    struct Iterator {
        CachingBlock* cur = nullptr;
        Entry entry{};
        Iterator() = default;
        explicit Iterator(CachingBlock* p) noexcept : cur(p), entry(Entry::make(p)) {}
        const Entry& operator*() const noexcept { return entry; }
        const Entry* operator->() const noexcept { return &entry; }
        Iterator& operator++() noexcept {
            cur = cur ? next_node(cur) : nullptr;
            entry = Entry::make(cur);
            return *this;
        }
        bool operator!=(const Iterator& o) const noexcept { return cur != o.cur; }
        bool operator==(const Iterator& o) const noexcept { return cur == o.cur; }
    };
    struct ReverseIterator {
        CachingBlock* cur = nullptr;
        Entry entry{};
        ReverseIterator() = default;
        explicit ReverseIterator(CachingBlock* p) noexcept : cur(p), entry(Entry::make(p)) {}
        const Entry& operator*() const noexcept { return entry; }
        const Entry* operator->() const noexcept { return &entry; }
        ReverseIterator& operator++() noexcept {
            cur = cur ? prev_node(cur) : nullptr;
            entry = Entry::make(cur);
            return *this;
        }
        bool operator!=(const ReverseIterator& o) const noexcept { return cur != o.cur; }
        bool operator==(const ReverseIterator& o) const noexcept { return cur == o.cur; }
    };
    Iterator begin() const noexcept { return Iterator(first()); }
    Iterator end() const noexcept { return Iterator(nullptr); }
    ReverseIterator rbegin() const noexcept { return ReverseIterator(last()); }
    ReverseIterator rend() const noexcept { return ReverseIterator(nullptr); }
};

using IntrusiveBlockTree = IntrusiveBlockTreeT<false>;
using IntrusiveStreamTree = IntrusiveBlockTreeT<true>;

struct CachingBlockPool {
    struct StreamTreeBucket {
        uint64 stream_tag = 0;
        IntrusiveStreamTree tree;
    };
    // Intrusive red-black tree ordered by (size, origin_size, memory_ptr, block):
    // lower_bound on a size finds the smallest block that fits with zero heap
    // node alloc/free and O(1) lookup on erase.
    IntrusiveBlockTree blocks;
    // Secondary per-stream intrusive trees activated lazily in multi_stream_mode:
    // gives O(S + log N + K) best-fit lookup across `kStreamAny` and `cur_stream`
    // (where S is the small active stream-bucket count and K is any origin-size
    // skips) without scanning past foreign-stream or `kStreamMulti` blocks, with
    // zero overhead on single-stream workloads (`stream_index_active == false`).
    bool stream_index_active = false;
    IntrusiveStreamTree any_stream_blocks;
    std::vector<StreamTreeBucket> tagged_stream_trees;
    // The id space of the allocator that owns this pool. Both of an
    // allocator's pools (small and large) share one space, because `free`
    // only gets an id and has to find the block in either.
    BlockIdSpace* ids = nullptr;
    static const size_t ID_LIMIT = BlockIdSpace::ID_LIMIT;

    CachingBlockPool();
    ~CachingBlockPool();
    // return a block whose size >= input size and delete it from pool, return nullptr if no block is found.
    CachingBlock* pop_block(size_t size);
    // return a block whose size >= input size and origin_size <= max_origin, or nullptr.
    CachingBlock* pop_block_max_origin(size_t size, size_t max_origin);
    // Best-fit lookup across `kStreamAny` and `cur_stream` (when != kStreamMulti)
    // in O(S + log N + K) time (small stream count S, K origin-filtered skips).
    // If `max_origin > 0`, enforces `origin_size <= max_origin`.
    CachingBlock* pop_block_for_stream(size_t size, uint64 cur_stream, size_t max_origin = 0);
    void enable_stream_index() noexcept;
    void disable_stream_index() noexcept;
    void insert_stream_index(CachingBlock* block) noexcept;
    void erase_stream_index(CachingBlock* block) noexcept;
    void reindex_stream_block(CachingBlock* block) noexcept;
    // insert a free block into the pool.
    void insert(CachingBlock* block);
    // delete a free block from the pool.
    void erase(CachingBlock* block) noexcept;
    // insert an occupied block, id of this block will be obtained and returned in this function.
    size_t insert_occupied(CachingBlock* block);
    // free all unsplit unoccupied blocks.
    // `device` names the device for the memory history's segment_free events.
    // When `skip_stream_tagged` is true, blocks with `owner_stream != 0` are
    // left cached so concurrently freed post-sync blocks are never released early.
    size_t free_all_cached_blocks(Allocator* underlying, long long free_size = -1,
                                  int device = -1, bool skip_stream_tagged = false,
                                  SFRLAllocator* owner = nullptr);
};

// Segregate fit range list allocator
struct SFRLAllocator : Allocator {
    CachingBlockPool small_blocks, large_blocks;
    std::map<void*, CachingBlock*> occupied_blocks;
    Allocator* underlying = nullptr;
    // The ids this allocator hands out. Private to the instance: two SFRL
    // allocators both start at 1, and an id from one is not a valid handle
    // for the other.
    BlockIdSpace id_space;

    static const size_t ALIGN_SIZE = 512;
    static const size_t SMALL_BLOCK_SIZE = 1048576;
    static const size_t LARGE_ALIGN_SIZE = 2097152;
    static constexpr uint64 kStreamAny = 0;
    static constexpr uint64 kStreamMulti = ~uint64(0);
    static inline uint64 owned_stream_tag(uint64 gen) noexcept {
        return gen << 1;
    }
    static inline bool is_owned_stream_tag(uint64 tag) noexcept {
        return tag != kStreamAny && tag != kStreamMulti && (tag & 1ull) == 0;
    }
    static inline uint64 owned_stream_gen_from_tag(uint64 tag) noexcept {
        return tag >> 1;
    }
    static inline bool is_ptds_tag(uint64 tag) noexcept {
        return tag != kStreamMulti && (tag & 1ull) != 0;
    }
    // Opt-in reclaim policy: on a cache miss, if the idle share of this
    // allocator's memory exceeds free_ratio, cached blocks are returned to the
    // underlying allocator until only min_free_size stays cached.
    // free_ratio >= 1 disables it (the condition can never hold), which is the
    // default: reclaiming for the general-purpose allocators would give back
    // the whole cache to cudaMalloc/free on every steady-state training step.
    // The default allocators therefore reclaim only on OOM retry and jt.gc();
    // the dual staging pools opt in with free_ratio=0.3.
    float free_ratio, min_free_size;
    // One lock per allocator instance: a single global lock made every CPU
    // allocation wait behind every GPU allocation. Recursive because the OOM
    // retry path calls gc_all(), which comes back into this instance's gc().
    std::recursive_mutex mutex;
    // Graph arenas lend free ranges to several executable recordings. The
    // addresses remain valid while their arena is live, even when idle.
    std::atomic<bool> retain_free_segments{false};
    static list<SFRLAllocator*> sfrl_allocators;
    // Guards `sfrl_allocators` membership and pool lifetime during iteration.
    // Lock order: sfrl_allocators_mu -> SFRLAllocator::mutex -> leaf locks.
    static std::mutex sfrl_allocators_mu;
    list<SFRLAllocator*>::iterator iter;
    bool registered = false;
    CachingBlockPool* get_blocks(size_t size);
    CachingBlockPool* block_pool(size_t size, size_t origin_size);
    size_t align_size(size_t size);
    size_t allocation_size(size_t size);
    bool should_split(CachingBlock* block, size_t size);
    void try_merge_two_blocks(CachingBlock* b1, CachingBlock* b2);
    // Hand cached blocks of `pool` back to the underlying allocator, keeping
    // `unused_memory` and the per-device reserved counters in step on each free.
    size_t release_cached(CachingBlockPool& pool, long long free_size = -1,
                          std::unique_lock<std::recursive_mutex>* lock = nullptr);
    // The most this allocator has held from the underlying one, and the trim
    // that keeps a new segment from raising it (see `sfrl_trim_before_grow`).
    int64 held_high = 0;
    size_t device_capacity = 0;
    // Allocations served so far, the clock `CachingBlock::freed_at` reads.
    uint64 alloc_count = 0;
    // Recycled CachingBlock structs (guarded by `mutex`) so split/merge avoids
    // global heap alloc/free on the hot path.
    std::vector<CachingBlock*> block_freelist;
    static constexpr size_t BLOCK_FREELIST_CAP = 4096;
    static constexpr int FAST_BIN_CAP = 16;
    CachingBlock* fast_bin[FAST_BIN_CAP]{};
    int fast_bin_n = 0;
    void remove_from_fast_bin(CachingBlock* block);
    void evict_fast_block(CachingBlock* block);
    void flush_fast_bin();
    size_t cached_allocation_padding = 0;
    bool padding_cached = false;
    uint64 cached_flags = 0;
    int cached_device = -1;
    bool underlying_cached = false;
    // Fast single-stream tracking for cached free blocks: when all tagged free
    // blocks belong to `sole_stream_tag` (`!has_multiple_stream_tags`), alloc()
    // on that exact stream/PTDS-thread skips tree stream filtering completely.
    uint64 sole_stream_tag = kStreamAny;
    bool has_multiple_stream_tags = false;
    bool has_stream_blocks_tracked = false;
    CachingBlock* stream_tagged_head = nullptr;
    size_t stream_tagged_count = 0;
    // Lazy-promotion single-stream PTDS fast mode: while only one host thread
    // on default PTDS has touched this CUDA allocator, freed blocks stay
    // untagged (`kStreamAny`) so syncs avoid allocator locking and list walks.
    // Any second thread, user/external stream, or `record_stream` promotes
    // all still-unsynced free blocks once with `sole_ptds_tag`.
    uint64 sole_ptds_tag = 0;
    uint64 untagged_ptds_free_epoch = 0;
    bool multi_stream_mode = false;
    struct PendingStreamEvent {
        void* event = nullptr;
        CachingBlock* block = nullptr;
    };
    struct PendingStreamEventQueue {
        uint64 stream_tag = 0;
        std::deque<PendingStreamEvent> events;
    };
    std::vector<CachingBlock*> pending_event_blocks;
    std::vector<PendingStreamEventQueue> pending_event_queues;
    size_t queued_pending_blocks = 0;
    // Per-instance test hooks accessed strictly under `mutex` (zero global state
    // or cross-allocator interference; null/false in production).
    void (*test_segment_history_override)(int, const void*, int64) = nullptr;
    int (*test_event_query_override)(void* ev) = nullptr;
    uint64 test_event_query_count = 0;
    bool test_event_query_tracking = false;
    std::vector<void*> event_pool;
    void remove_pending_event_block_locked(CachingBlock* block) noexcept;
    uint64 active_cuda_stream_tag() const;
    void promote_to_multi_stream_locked();
    void link_stream_tagged_locked(CachingBlock* block) noexcept;
    void unlink_stream_tagged_locked(CachingBlock* block) noexcept;
    void note_stream_tag_locked(uint64 tag) noexcept;
    void set_stream_blocks_flag_locked(bool has_any) noexcept;
    void* acquire_event_locked() noexcept;
    void release_event_locked(void* ev) noexcept;
    void insert_and_coalesce_retired_block_locked(CachingBlock* block);
    void process_pending_events_locked(bool device_synced = false, uint64 max_epoch = 0);
    void clear_stream_blocks_locked(uint64 stream_tag, uint64 max_epoch);
    void handoff_ptds_stream_blocks_locked(uint64 src_ptds, uint64 dst_ptds, uint64 max_epoch, uint64 handoff_epoch);
    void sync_and_clear_stream_blocks(std::unique_lock<std::recursive_mutex>* lock);
    CachingBlock* new_block(size_t size, size_t origin_size, CachingBlockPool* blocks, void* memory_ptr);
    void recycle_block(CachingBlock* block);
    void release_for_driver(size_t bytes, std::unique_lock<std::recursive_mutex>* lock);
    void trim_before_growing(size_t need, std::unique_lock<std::recursive_mutex>* lock = nullptr);
    // An allocation the driver refused even after the retry, for the memory history.
    void note_history_oom(size_t requested);

    inline SFRLAllocator(float free_ratio = 1, float min_free_size=0) : free_ratio(free_ratio), min_free_size(min_free_size) {
        small_blocks.ids = &id_space;
        large_blocks.ids = &id_space;
    }
    inline SFRLAllocator(Allocator* underlying, float free_ratio = 1, float min_free_size=0) : SFRLAllocator(free_ratio, min_free_size) {
        setup(underlying);
    }
    ~SFRLAllocator();
    // apply the reclaim policy above to this allocator; caller holds the lock.
    // Every block a device recording in progress allocated or freed. Its
    // frees go back to the pools as usual, so the recording reuses its own
    // memory the way a run outside one does -- split, merged -- and at its end
    // `fence_capture` takes whatever of those ranges is free out of the pools
    // for the graph to hold: a recorded kernel keeps its addresses.
    vector<pair<char*, char*>> capture_touched;
    void note_capture_touch(CachingBlock* block);
    CachingBlock* carve_free(CachingBlock* block, char* begin, char* end);
    void fence_capture(vector<Allocation>& held);
    void try_free_this_allocator(std::unique_lock<std::recursive_mutex>* lock = nullptr);
    void setup_unregistered(Allocator* underlying);
    // Caller holds `sfrl_allocators_mu`; splices pre-allocated node without throwing.
    void register_global_node_locked(list<SFRLAllocator*>& pending_node) noexcept;
    void setup(Allocator* underlying);
    uint64 flags() const override { return underlying_cached ? cached_flags : underlying->flags(); }
    int device() const override { return underlying_cached ? cached_device : underlying->device(); }
    const char* name() const override;
    void* alloc(size_t size, size_t& allocation) override;
    void free(void* mem_ptr, size_t size, const size_t& allocation) override;
    void gc() override;
    virtual bool share_with(size_t size, size_t allocation, size_t offset) override;
    bool can_share() const override { return true; }
};

// Called outside the allocator by a device runtime before a lazy program load.
void sfrl_reserve_for_driver(Device device, size_t available, size_t total);

DECLARE_FLAG(int, use_sfrl_allocator);
DECLARE_FLAG(int, sfrl_trim_before_grow);
// Hand every range the recording ending now touched, free in a pool, to `held`.
void sfrl_fence_capture(vector<Allocation>& held);
// Advance and return the pre-sync epoch snapshot. Call BEFORE synchronizing a
// stream or device, and pass the returned value to `sfrl_release_stream_blocks`
// ONLY if synchronization succeeded.
EXTERN_LIB uint64 sfrl_advance_stream_epoch();
// Record that a verified device-wide sync completed for all frees with
// `use_epoch <= sync_epoch`, enabling lock-free single-stream PTDS fast mode.
EXTERN_LIB void sfrl_note_device_synced(int device, uint64 sync_epoch);
// Release stream tags on free cached blocks whose `use_epoch <= max_epoch`
// after `stream_tag` finishes (`kStreamAny` = device sync for all streams,
// `current_thread_ptds_tag()` = calling thread's PTDS stream, or nonzero even
// user stream handle).
EXTERN_LIB void sfrl_release_stream_blocks(int device, uint64 stream_tag,
                                           uint64 max_epoch = ~uint64(0));
// Transfer sole-PTDS free cached blocks with `use_epoch <= max_epoch` from
// `src_ptds` to `dst_ptds` after `dst_ptds` has established a verified GPU
// stream-ordering edge (`cudaStreamWaitEvent` / device sync) on `src_ptds`.
// Never touches owned user streams, `kStreamMulti`, `pending_event_blocks`,
// or post-epoch blocks; both `src_ptds` and `dst_ptds` must be valid PTDS tags.
EXTERN_LIB void sfrl_handoff_ptds_stream_blocks(int device, uint64 src_ptds,
                                                uint64 dst_ptds, uint64 max_epoch);
// Fast lock-free check: true iff any SFRL allocator holds stream-tagged or
// pending-event blocks.
EXTERN_LIB bool sfrl_has_any_user_stream_blocks();
// Diagnostic/test helper: inspect the `owner_stream` tag of a free cached block
// covering `ptr` on CUDA `device` (returns false if no free cached block covers `ptr`).
EXTERN_LIB bool sfrl_cached_block_owner_tag(int device, uint64 ptr, uint64& out_tag);
// Record that an occupied allocation is also being used by `stream_handle`
// (`0` denotes the calling host thread's PTDS stream, nonzero denotes a user
// or external CUDA stream).
EXTERN_LIB void sfrl_record_block_stream(Allocator* alloc, size_t allocation, uint64 stream_handle);
// Internal test hooks for fault-injection & unlocked-sync race verification.
EXTERN_LIB void sfrl_set_test_fail_event_create(bool fail);
EXTERN_LIB void sfrl_set_test_unlocked_sync_hook(void (*hook)());

// Live bytes and their high-water mark per accelerator device, summed over
// every SFRL pool on that device and updated on each alloc/free. A device
// runs several pools, and the sum of their separate peaks is not the peak of
// the sum, so the counters are per device rather than per allocator.
// torch.cuda.max_memory_allocated used to be sampled from Python only when it
// was called, and read 0.1-1.3 GB for training steps that filled 22 GB.
int64 sfrl_device_live_bytes(int device);
int64 sfrl_device_peak_bytes(int device);
// Restart the high-water mark at the current live bytes.
void sfrl_reset_device_peak(int device);
// Every byte handed out so far; it never decreases. Device -1 is the host.
int64 sfrl_device_allocated_bytes(int device);
// A high-water mark of its own: restart it at the live bytes (returned), read
// it later. One measurement at a time.
int64 sfrl_device_window_start(int device);
int64 sfrl_device_window_peak(int device);
// Bytes the pools of one device hold from the underlying allocator (live plus
// cached), and their high-water mark -- torch's `max_memory_reserved`. The
// peak restarts with `sfrl_reset_device_peak`, like the allocated one.
int64 sfrl_device_reserved_bytes(int device);
int64 sfrl_device_reserved_peak_bytes(int device);

// PyTorch's CUDACachingAllocator statistics for one device, as
// `torch.cuda.memory_stats` reports them: every SfrlStat for pools all, small,
// large, each as {current, peak, allocated, freed}, then the SfrlCounters.
// Peaks restart with `sfrl_reset_device_peak`; totals and counters with
// `sfrl_reset_device_accumulated`.
enum SfrlStat {
    sfrl_stat_allocation, sfrl_stat_segment, sfrl_stat_active, sfrl_stat_inactive_split,
    sfrl_stat_allocated_bytes, sfrl_stat_reserved_bytes, sfrl_stat_active_bytes,
    sfrl_stat_inactive_split_bytes, sfrl_stat_requested_bytes,
    sfrl_stat_count
};
enum SfrlPool { sfrl_pool_all, sfrl_pool_small, sfrl_pool_large };
enum SfrlCounter {
    sfrl_counter_alloc_retries, sfrl_counter_ooms, sfrl_counter_device_alloc,
    sfrl_counter_device_free, sfrl_counter_count
};
vector<int64> sfrl_device_memory_stats(int device);
void sfrl_reset_device_accumulated(int device);

}//jittor
