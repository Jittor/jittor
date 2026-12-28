// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include "core/exec_plan.h"
#include "core/exec_runner.h"
#include "runtime/launch_diagnostics.h"
#include "core/var.h"
#include "core/op.h"
#include "core/fuser.h"
#include "ops/reduce_op.h"
#include "runtime/graph_capture.h"
#include "runtime/submission_pipeline.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/profiler/memory_history.h"
#include "core/var_holder.h"
#include "core/graph.h"
#include "mem/swap.h"

namespace jittor {

// Defined by the executor / fuser / runner, read here.
DECLARE_FLAG(int, gopt_disable);
DECLARE_FLAG(int, trace_py_var);
DECLARE_FLAG(int, use_threading);
DECLARE_FLAG(int, reuse_dying_inputs);
DECLARE_FLAG(int, profiler_enable);
DECLARE_FLAG(int, profile_memory_enable);
DECLARE_FLAG(int, keep_graph);
DECLARE_FLAG(int, fuse_op_limit);
DECLARE_FLAG(int, fuse_scalar_chains);
DECLARE_FLAG(int, fuse_tiny_op_limit);
DECLARE_FLAG(int, fuse_op_hard_limit);
DECLARE_FLAG(int, fuse_into_reduce);

std::atomic<int> exec_plan_cache_enable{1};
std::atomic<int> exec_plan_cache_size{512};
std::atomic<int> fused_kernel_cache_size{2048};

namespace {

static constexpr int64 kTinyVarNumel = 16;
static constexpr size_t kMaxPlanCacheOps = 4096;
static constexpr size_t kMaxPlanCacheVars = 8192;
static constexpr size_t kMaxPlanCacheShapeClasses = 256;
static constexpr size_t kMaxPlanCacheBytes = 32ull * 1024 * 1024;

std::atomic<int64> g_plan_hits{0};
std::atomic<int64> g_plan_direct_hits{0};
std::atomic<int64> g_plan_misses{0};
std::atomic<int64> g_plan_bypasses{0};
std::atomic<int64> g_seg_wire_hits{0};
std::atomic<int64> g_seg_kernel_inline_hits{0};
std::atomic<int64> g_seg_kernel_table_hits{0};
std::atomic<int64> g_seg_kernel_misses{0};
std::atomic<int64> g_code_fast_skips{0};

static inline uint64_t hash_bytes_mix(uint64_t h, const void* raw, size_t len) noexcept {
    const uint64_t m = 0xc6a4a7935bd1e995ULL;
    const int r = 47;
    h ^= uint64_t(len) * m;
    const char* p = static_cast<const char*>(raw);
    const char* end = p + (len & ~size_t(7));
    while (p != end) {
        uint64_t k;
        std::memcpy(&k, p, sizeof(k));
        p += 8;
        k *= m;
        k ^= k >> r;
        k *= m;
        h ^= k;
        h *= m;
    }
    const unsigned char* tail = reinterpret_cast<const unsigned char*>(p);
    switch (len & 7) {
        case 7: h ^= uint64_t(tail[6]) << 48; // fallthrough
        case 6: h ^= uint64_t(tail[5]) << 40; // fallthrough
        case 5: h ^= uint64_t(tail[4]) << 32; // fallthrough
        case 4: h ^= uint64_t(tail[3]) << 24; // fallthrough
        case 3: h ^= uint64_t(tail[2]) << 16; // fallthrough
        case 2: h ^= uint64_t(tail[1]) << 8;  // fallthrough
        case 1: h ^= uint64_t(tail[0]);
                h *= m;
        default: break;
    }
    h ^= h >> r;
    h *= m;
    h ^= h >> r;
    return h;
}

static inline uint64_t hash_exec_plan_key(const ExecPlanKey& key) noexcept {
    uint64_t h = 0x84222325cbf29ce4ULL;
    h = hash_bytes_mix(h, &key.hdr, sizeof(PlanHeader));
    if (!key.ops.empty())
        h = hash_bytes_mix(h, key.ops.data(), key.ops.size() * sizeof(PlanOpDesc));
    if (!key.vars.empty())
        h = hash_bytes_mix(h, key.vars.data(), key.vars.size() * sizeof(PlanVarDesc));
    if (!key.op_in_edges.empty())
        h = hash_bytes_mix(h, key.op_in_edges.data(), key.op_in_edges.size() * sizeof(int32_t));
    if (!key.op_out_edges.empty())
        h = hash_bytes_mix(h, key.op_out_edges.data(), key.op_out_edges.size() * sizeof(int32_t));
    if (!key.consumers_edges.empty())
        h = hash_bytes_mix(h, key.consumers_edges.data(), key.consumers_edges.size() * sizeof(uint32_t));
    if (!key.sibling_edges.empty())
        h = hash_bytes_mix(h, key.sibling_edges.data(), key.sibling_edges.size() * sizeof(PlanSiblingEdge));
    return h;
}

// Bounded O(1) LRU open-addressing cache for CachedExecPlan.
// Leaf lock only -- never invokes any Jittor runtime/allocator/graph function
// while holding `mu`.
struct ExecPlanCache {
    struct Entry {
        shared_ptr<CachedExecPlan> plan;
        uint64_t hash = 0;
        size_t bytes = 0;
        int32_t prev = -1;
        int32_t next = -1;
    };
    struct Bucket {
        uint64_t hash = 0;
        int32_t idx = -1;
    };
    static constexpr int32_t kEmpty = -1;

    std::mutex mu;
    vector<Entry> entries;
    vector<Bucket> buckets;
    // Secondary open-addressing index keyed by `quick_hash`, enabling zero-key-build
    // direct candidate verification on steady-state cache hits.
    vector<Bucket> quick_buckets;
    int32_t head = -1; // MRU
    int32_t tail = -1; // LRU
    size_t total_bytes = 0;

    // Lock-free preliminary filter (P1-4):
    // - `resident_bloom` (8192 bits = 1 KiB, 3 hashes): marks quick hashes currently
    //   resident in `entries` so hot plans hit immediately even after thousands of
    //   one-shot scans; periodically rebuilt from `entries` after bounded evictions
    //   so stale evicted bits never saturate the filter.
    // - `quick_seen` (1024 x 2-way atomic relaxed slots = 16 KB): rejects first-seen
    //   one-shot dynamic graphs BEFORE full ExecPlanKey extraction or mutex locking.
    static constexpr size_t kBloomWords = 128;
    static constexpr size_t kBloomBits = kBloomWords * 64;
    std::atomic<uint64_t> resident_bloom[kBloomWords];
    uint64_t evictions_since_bloom_rebuild = 0;

    static constexpr size_t kQuickSets = 1024;
    std::atomic<uint64_t> quick_seen0[kQuickSets];
    std::atomic<uint64_t> quick_seen1[kQuickSets];
    std::atomic<uint32_t> quick_way[kQuickSets];

    // Exact full-hash 2-way admission filter (under `mu`) used when resident_bloom
    // has a rare false positive on an unseen graph.
    static constexpr size_t kSeenSets = 1024;
    struct SeenSet {
        uint64_t h0 = 0;
        uint64_t h1 = 0;
        uint8_t next_way = 0;
    };
    SeenSet seen[kSeenSets] = {};

    ExecPlanCache() {
        for (size_t i = 0; i < kBloomWords; ++i) resident_bloom[i].store(0, std::memory_order_relaxed);
        for (size_t i = 0; i < kQuickSets; ++i) {
            quick_seen0[i].store(0, std::memory_order_relaxed);
            quick_seen1[i].store(0, std::memory_order_relaxed);
            quick_way[i].store(0, std::memory_order_relaxed);
        }
    }

    inline size_t effective_bytes_unlocked() const noexcept {
        return total_bytes
            + (entries.capacity() ? entries.capacity() * sizeof(Entry) + 32u : 0u)
            + (buckets.capacity() ? buckets.capacity() * sizeof(Bucket) + 32u : 0u)
            + (quick_buckets.capacity() ? quick_buckets.capacity() * sizeof(Bucket) + 32u : 0u);
    }

    inline void bloom_add_unlocked(uint64_t qh) noexcept {
        if (!qh) return;
        const size_t b0 = (size_t)(qh & (kBloomBits - 1));
        const size_t b1 = (size_t)((qh >> 17) & (kBloomBits - 1));
        const size_t b2 = (size_t)((qh >> 35) & (kBloomBits - 1));
        resident_bloom[b0 >> 6].fetch_or(1ULL << (b0 & 63), std::memory_order_relaxed);
        resident_bloom[b1 >> 6].fetch_or(1ULL << (b1 & 63), std::memory_order_relaxed);
        resident_bloom[b2 >> 6].fetch_or(1ULL << (b2 & 63), std::memory_order_relaxed);
    }

    inline void bloom_rebuild_unlocked() noexcept {
        uint64_t tmp[kBloomWords] = {};
        for (const auto& e : entries) {
            const uint64_t qh = e.plan->quick_hash;
            if (!qh) continue;
            const size_t b0 = (size_t)(qh & (kBloomBits - 1));
            const size_t b1 = (size_t)((qh >> 17) & (kBloomBits - 1));
            const size_t b2 = (size_t)((qh >> 35) & (kBloomBits - 1));
            tmp[b0 >> 6] |= (1ULL << (b0 & 63));
            tmp[b1 >> 6] |= (1ULL << (b1 & 63));
            tmp[b2 >> 6] |= (1ULL << (b2 & 63));
        }
        for (size_t i = 0; i < kBloomWords; ++i)
            resident_bloom[i].store(tmp[i], std::memory_order_relaxed);
        evictions_since_bloom_rebuild = 0;
    }

    inline void maybe_rebuild_bloom_unlocked() noexcept {
        if (evictions_since_bloom_rebuild == 0) return;
        const size_t lim = max_entries();
        const size_t thresh = std::min<size_t>(64u, std::max<size_t>(16u, lim / 4u));
        if (entries.empty() || evictions_since_bloom_rebuild >= thresh)
            bloom_rebuild_unlocked();
    }

    inline bool bloom_may_contain(uint64_t qh) const noexcept {
        const size_t b0 = (size_t)(qh & (kBloomBits - 1));
        const uint64_t w0 = resident_bloom[b0 >> 6].load(std::memory_order_relaxed);
        if ((w0 & (1ULL << (b0 & 63))) == 0) return false;
        const size_t b1 = (size_t)((qh >> 17) & (kBloomBits - 1));
        const uint64_t w1 = resident_bloom[b1 >> 6].load(std::memory_order_relaxed);
        if ((w1 & (1ULL << (b1 & 63))) == 0) return false;
        const size_t b2 = (size_t)((qh >> 35) & (kBloomBits - 1));
        const uint64_t w2 = resident_bloom[b2 >> 6].load(std::memory_order_relaxed);
        return (w2 & (1ULL << (b2 & 63))) != 0;
    }

    // Lock-free preliminary gate: returns true if the batch may be resident or
    // has already been seen once (so full key extraction + lookup should run).
    // Returns false on first observation of an unseen one-shot dynamic batch.
    inline bool quick_should_probe(uint64_t qh) noexcept {
        const uint64_t sh = qh ? qh : 1ULL;
        if (bloom_may_contain(sh)) return true;
        const size_t set = (size_t)((sh >> 12) & (kQuickSets - 1));
        if (quick_seen0[set].load(std::memory_order_relaxed) == sh
                || quick_seen1[set].load(std::memory_order_relaxed) == sh) {
            return true;
        }
        uint32_t w = quick_way[set].fetch_add(1, std::memory_order_relaxed) & 1u;
        if (w == 0) quick_seen0[set].store(sh, std::memory_order_relaxed);
        else quick_seen1[set].store(sh, std::memory_order_relaxed);
        return false;
    }

    static ExecPlanCache& instance() {
        static auto* cache = new ExecPlanCache();
        return *cache;
    }

    inline size_t max_entries() const noexcept {
        int lim = exec_plan_cache_size.load(std::memory_order_relaxed); return lim > 0 ? (size_t)lim : 1;
    }

    inline int32_t find_index_unlocked(const ExecPlanKey& key, uint64_t h) const noexcept {
        const size_t cap = buckets.size();
        if (!cap) return kEmpty;
        const size_t mask = cap - 1;
        size_t pos = (size_t)h & mask;
        for (;;) {
            const Bucket& b = buckets[pos];
            if (b.idx == kEmpty) return kEmpty;
            if (b.hash == h && entries[b.idx].plan->key == key)
                return b.idx;
            pos = (pos + 1) & mask;
        }
    }

    inline void unlink_unlocked(int32_t idx) noexcept {
        int32_t p = entries[idx].prev;
        int32_t n = entries[idx].next;
        if (p >= 0) entries[p].next = n; else head = n;
        if (n >= 0) entries[n].prev = p; else tail = p;
        entries[idx].prev = -1;
        entries[idx].next = -1;
    }

    inline void push_front_unlocked(int32_t idx) noexcept {
        entries[idx].prev = -1;
        entries[idx].next = head;
        if (head >= 0) entries[head].prev = idx; else tail = idx;
        head = idx;
    }

    inline void touch_unlocked(int32_t idx) noexcept {
        if (idx == head) return;
        unlink_unlocked(idx);
        push_front_unlocked(idx);
    }

    static inline void insert_table_unlocked(
            vector<Bucket>& table, uint64_t h, int32_t idx) noexcept {
        const size_t mask = table.size() - 1;
        size_t pos = (size_t)h & mask;
        while (table[pos].idx != kEmpty) pos = (pos + 1) & mask;
        table[pos].hash = h;
        table[pos].idx = idx;
    }

    static inline void erase_table_unlocked(
            vector<Bucket>& table, uint64_t h, int32_t idx) noexcept {
        const size_t mask = table.size() - 1;
        size_t pos = (size_t)h & mask;
        while (table[pos].idx != idx) pos = (pos + 1) & mask;
        size_t hole = pos;
        size_t cur = (hole + 1) & mask;
        while (table[cur].idx != kEmpty) {
            size_t ideal = (size_t)table[cur].hash & mask;
            if (((hole - ideal) & mask) < ((cur - ideal) & mask)) {
                table[hole] = table[cur];
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        table[hole].idx = kEmpty;
        table[hole].hash = 0;
    }

    static inline void update_table_idx_unlocked(
            vector<Bucket>& table, uint64_t h, int32_t old_idx, int32_t new_idx) noexcept {
        const size_t mask = table.size() - 1;
        size_t pos = (size_t)h & mask;
        while (table[pos].idx != old_idx) pos = (pos + 1) & mask;
        table[pos].idx = new_idx;
    }

    inline void insert_bucket_unlocked(uint64_t h, uint64_t qh, int32_t idx) noexcept {
        insert_table_unlocked(buckets, h, idx);
        insert_table_unlocked(quick_buckets, qh, idx);
    }

    void rehash_unlocked(size_t new_cap) {
        vector<Bucket> new_buckets(new_cap, Bucket{0, kEmpty});
        vector<Bucket> new_quick(new_cap, Bucket{0, kEmpty});
        for (int32_t i = 0; i < (int32_t)entries.size(); ++i) {
            insert_table_unlocked(new_buckets, entries[i].hash, i);
            insert_table_unlocked(new_quick, entries[i].plan->quick_hash, i);
        }
        buckets.swap(new_buckets);
        quick_buckets.swap(new_quick);
    }

    void evict_lru_one_unlocked() {
        if (tail < 0) return;
        int32_t victim = tail;
        unlink_unlocked(victim);
        erase_table_unlocked(buckets, entries[victim].hash, victim);
        erase_table_unlocked(quick_buckets, entries[victim].plan->quick_hash, victim);
        total_bytes -= entries[victim].bytes;
        int32_t last = (int32_t)entries.size() - 1;
        if (victim != last) {
            entries[victim] = std::move(entries[last]);
            if (entries[victim].prev >= 0) entries[entries[victim].prev].next = victim;
            else head = victim;
            if (entries[victim].next >= 0) entries[entries[victim].next].prev = victim;
            else tail = victim;
            update_table_idx_unlocked(buckets, entries[victim].hash, last, victim);
            update_table_idx_unlocked(quick_buckets, entries[victim].plan->quick_hash, last, victim);
        }
        entries.pop_back();
        ++evictions_since_bloom_rebuild;
    }

    void shrink_tables_if_oversized_unlocked() noexcept {
        if (entries.empty()) {
            vector<Entry>().swap(entries);
            vector<Bucket>().swap(buckets);
            vector<Bucket>().swap(quick_buckets);
            head = tail = -1;
            bloom_rebuild_unlocked();
            return;
        }
        if (buckets.size() > 128 && entries.size() * 8 < buckets.size()) {
            size_t new_cap = 64;
            while (entries.size() * 2 > new_cap) new_cap *= 2;
            try {
                rehash_unlocked(new_cap);
                entries.shrink_to_fit();
            } catch (const std::bad_alloc&) {
                // Optional compaction failed: retain existing valid table intact.
            }
            bloom_rebuild_unlocked();
        }
    }

    void enforce_limits_unlocked() noexcept {
        const size_t limit = max_entries();
        bool evicted = false;
        while (!entries.empty()
                && (entries.size() > limit || effective_bytes_unlocked() > kMaxPlanCacheBytes)) {
            evict_lru_one_unlocked();
            evicted = true;
        }
        if (evicted) {
            shrink_tables_if_oversized_unlocked();
            bloom_rebuild_unlocked();
        } else {
            maybe_rebuild_bloom_unlocked();
        }
    }

    // Collect up to `kMaxCand` resident entries matching `qh` and structural
    // header prefix so the caller can verify directly without allocating or
    // hashing a fresh ExecPlanKey.
    static constexpr size_t kMaxQuickCand = 4;
    size_t lookup_quick_candidates(
            uint64_t qh,
            const PlanHeader& hdr_prefix,
            shared_ptr<CachedExecPlan> out[kMaxQuickCand]) {
        std::lock_guard<std::mutex> lock(mu);
        const size_t cap = quick_buckets.size();
        if (!cap) return 0;
        const size_t mask = cap - 1;
        size_t pos = (size_t)qh & mask;
        size_t found = 0;
        for (;;) {
            const Bucket& b = quick_buckets[pos];
            if (b.idx == kEmpty) break;
            if (b.hash == qh) {
                const auto& p = entries[b.idx].plan;
                const auto& ph = p->key.hdr;
                if (ph.op_num == hdr_prefix.op_num
                        && ph.var_num == hdr_prefix.var_num
                        && ph.start_var_num == hdr_prefix.start_var_num
                        && ph.op_inputs_size == hdr_prefix.op_inputs_size
                        && ph.op_outputs_size == hdr_prefix.op_outputs_size
                        && ph.fuse_op_limit == hdr_prefix.fuse_op_limit
                        && ph.fuse_scalar_chains == hdr_prefix.fuse_scalar_chains
                        && ph.fuse_tiny_op_limit == hdr_prefix.fuse_tiny_op_limit
                        && ph.fuse_op_hard_limit == hdr_prefix.fuse_op_hard_limit
                        && ph.fuse_into_reduce == hdr_prefix.fuse_into_reduce
                        && ph.backend == hdr_prefix.backend
                        && ph.uniform_backend == hdr_prefix.uniform_backend) {
                    out[found++] = p;
                    if (found == kMaxQuickCand) break;
                }
            }
            pos = (pos + 1) & mask;
        }
        return found;
    }

    // Exact LRU promotion after a candidate has been fully verified.
    bool promote_if_resident(const CachedExecPlan* plan_ptr) {
        if (!plan_ptr) return false;
        std::lock_guard<std::mutex> lock(mu);
        const size_t cap = buckets.size();
        if (!cap) return false;
        const uint64_t h = plan_ptr->hash;
        const size_t mask = cap - 1;
        size_t pos = (size_t)h & mask;
        for (;;) {
            const Bucket& b = buckets[pos];
            if (b.idx == kEmpty) return false;
            if (b.hash == h && entries[b.idx].plan.get() == plan_ptr) {
                touch_unlocked(b.idx);
                return true;
            }
            pos = (pos + 1) & mask;
        }
    }

    shared_ptr<CachedExecPlan> lookup(
            const ExecPlanKey& key, uint64_t h, bool& admit_on_miss) {
        std::lock_guard<std::mutex> lock(mu);
        int32_t idx = find_index_unlocked(key, h);
        if (idx != kEmpty) {
            touch_unlocked(idx);
            admit_on_miss = false;
            return entries[idx].plan;
        }
        // Strictly require observing the exact full-key hash twice before admission
        // so ambiguous quick hashes can never admit one-shot scans or evict hot plans.
        const uint64_t sh = h ? h : 1ULL;
        SeenSet& st = seen[(size_t)(sh >> 16) & (kSeenSets - 1)];
        if (st.h0 == sh || st.h1 == sh) {
            admit_on_miss = true;
        } else {
            if (st.next_way == 0) st.h0 = sh;
            else st.h1 = sh;
            st.next_way ^= 1;
            admit_on_miss = false;
        }
        return nullptr;
    }

    void insert(shared_ptr<CachedExecPlan> plan) {
        const uint64_t h = plan->hash;
        const uint64_t qh = plan->quick_hash;
        const size_t bytes = plan->approx_bytes;
        if (bytes > kMaxPlanCacheBytes) return;
        std::lock_guard<std::mutex> lock(mu);
        const size_t limit = max_entries();
        int32_t idx = find_index_unlocked(plan->key, h);
        if (idx != kEmpty) {
            const uint64_t old_qh = entries[idx].plan->quick_hash;
            total_bytes -= entries[idx].bytes;
            entries[idx].plan = std::move(plan);
            entries[idx].bytes = bytes;
            total_bytes += bytes;
            if (old_qh != qh) {
                erase_table_unlocked(quick_buckets, old_qh, idx);
                insert_table_unlocked(quick_buckets, qh, idx);
            }
            touch_unlocked(idx);
            bloom_add_unlocked(qh);
            enforce_limits_unlocked();
            return;
        }
        while (!entries.empty()
                && (entries.size() >= limit
                    || effective_bytes_unlocked() + bytes + sizeof(Entry) > kMaxPlanCacheBytes))
            evict_lru_one_unlocked();
        if (buckets.empty() || (entries.size() + 1) * 2 > buckets.size()) {
            size_t new_cap = buckets.empty() ? 64 : buckets.size() * 2;
            while ((entries.size() + 1) * 2 > new_cap) new_cap *= 2;
            rehash_unlocked(new_cap);
        }
        if (effective_bytes_unlocked() + bytes > kMaxPlanCacheBytes && !entries.empty()) {
            while (!entries.empty() && effective_bytes_unlocked() + bytes > kMaxPlanCacheBytes)
                evict_lru_one_unlocked();
        }
        if (effective_bytes_unlocked() + bytes > kMaxPlanCacheBytes) {
            shrink_tables_if_oversized_unlocked();
            maybe_rebuild_bloom_unlocked();
            return;
        }
        idx = (int32_t)entries.size();
        entries.push_back(Entry{std::move(plan), h, bytes, -1, -1});
        total_bytes += bytes;
        insert_bucket_unlocked(h, qh, idx);
        push_front_unlocked(idx);
        bloom_add_unlocked(qh);
        // Enforce strict byte cap AFTER entries.push_back() capacity growth too.
        enforce_limits_unlocked();
    }

    void account_inline_kernel_bytes(
            const CachedExecPlan* plan_ptr, size_t old_bytes, size_t new_bytes) {
        if (!plan_ptr || old_bytes == new_bytes) return;
        std::lock_guard<std::mutex> lock(mu);
        const size_t cap = buckets.size();
        if (!cap) return;
        const uint64_t h = plan_ptr->hash;
        const size_t mask = cap - 1;
        size_t pos = (size_t)h & mask;
        int32_t found = kEmpty;
        for (;;) {
            const Bucket& b = buckets[pos];
            if (b.idx == kEmpty) break;
            if (b.hash == h && entries[b.idx].plan.get() == plan_ptr) {
                found = b.idx;
                break;
            }
            pos = (pos + 1) & mask;
        }
        if (found == kEmpty) return;
        size_t cur = entries[found].bytes;
        size_t adj_old = old_bytes <= cur ? old_bytes : cur;
        entries[found].bytes = cur - adj_old + new_bytes;
        total_bytes = total_bytes - adj_old + new_bytes;
        enforce_limits_unlocked();
    }

    void trim_to_limits() {
        std::lock_guard<std::mutex> lock(mu);
        enforce_limits_unlocked();
    }

    pair<size_t, size_t> stats() {
        std::lock_guard<std::mutex> lock(mu);
        return {entries.size(), effective_bytes_unlocked()};
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mu);
        vector<Entry>().swap(entries);
        vector<Bucket>().swap(buckets);
        vector<Bucket>().swap(quick_buckets);
        head = tail = -1;
        total_bytes = 0;
        for (auto& st : seen) st = SeenSet{};
        for (size_t i = 0; i < kBloomWords; ++i)
            resident_bloom[i].store(0, std::memory_order_relaxed);
        evictions_since_bloom_rebuild = 0;
        for (size_t i = 0; i < kQuickSets; ++i) {
            quick_seen0[i].store(0, std::memory_order_relaxed);
            quick_seen1[i].store(0, std::memory_order_relaxed);
            quick_way[i].store(0, std::memory_order_relaxed);
        }
    }
};

static inline bool is_number_constant_var(Var* var) noexcept {
    for (int depth = 0; depth < 2; depth++) {
        if (var->flag(VarFlags::_python_number)) return true;
        Op* producer = var->input();
        if (!producer || producer->type() != OpType::broadcast
                || producer->inputs().size() != 1)
            return false;
        var = producer->inputs().front();
    }
    return var->flag(VarFlags::_python_number);
}

static inline bool verify_op_id_order(
        const CachedExecPlan& cached,
        const vector<Op*>& ops) noexcept {
    const auto& perm = cached.id_sorted_ops;
    for (size_t k = 1; k < perm.size(); ++k) {
        if (!(ops[perm[k - 1]]->id < ops[perm[k]]->id))
            return false;
    }
    return true;
}

// Match the fuser's concrete ReduceOp check. Other reduce-like operators
// need no registry definition or reduction mask for planning.
static uint32 plan_reduce_mask(const Op* op) noexcept {
    auto* reduce = dynamic_cast<const ReduceOp*>(op);
    return reduce ? reduce->reduce_mask : 0u;
}

static inline uint64_t compute_quick_plan_hash(const ExecPlan& plan, int64 tt) noexcept {
    const auto& ops = plan.ops;
    const auto& all_vars = plan.all_vars;
    const int op_num = plan.op_num;
    const int var_num = (int)all_vars.size();
    uint64_t h = 0x517cc1b727220a95ULL;
    auto mix = [&](uint64_t v) noexcept {
        v *= 0xc6a4a7935bd1e995ULL;
        v ^= v >> 47;
        h ^= v;
        h *= 0xc6a4a7935bd1e995ULL;
    };
    mix(((uint64_t)(uint32_t)op_num << 32) | (uint32_t)var_num);
    mix(((uint64_t)(uint32_t)plan.start_var_num << 32) | (uint32_t)plan.op_inputs.size());
    mix(((uint64_t)(uint32_t)plan.op_outputs.size() << 32) | (uint32_t)plan.backend);
    mix(((uint64_t)(uint32_t)fuse_op_limit << 32) | (uint32_t)fuse_op_hard_limit);
    mix(((uint64_t)(uint32_t)fuse_scalar_chains << 40)
        | ((uint64_t)(uint32_t)fuse_tiny_op_limit << 8)
        | (uint64_t)(fuse_into_reduce & 0xff));
    uint64_t acc = 0;
    for (int i = 0; i < op_num; ++i) {
        Op* o = ops[i];
        uint64_t t = (uint64_t)o->type();
        if (o->type() == OpType::reduce)
            t ^= ((uint64_t)plan_reduce_mask(o) << 8);
        acc = (acc * 1315423911ULL) ^ (t + 0x9e3779b9ULL);
        if ((i & 7) == 7) { mix(acc); acc = 0; }
    }
    if (acc) mix(acc);
    acc = 0;
    for (int i = 0; i < var_num; ++i) {
        Var* v = all_vars[i];
        uint64_t vf = (uint64_t)(v->flag(VarFlags::_stop_fuse) ? 1u : 0u)
            | (uint64_t)(v->flag(VarFlags::_out_hint) ? 2u : 0u)
            | (uint64_t)(v->holder ? 4u : 0u)
            | (uint64_t)((v->dtype() == ns_float16 || v->dtype() == ns_bfloat16) ? 8u : 0u)
            | (uint64_t)(v->dtype() == ns_bool ? 16u : 0u)
            | ((uint64_t)(v->shape.size() & 0x7u) << 5);
        acc = (acc << 8) ^ vf ^ (acc >> 56);
        if ((i & 7) == 7) { mix(acc); acc = 0; }
    }
    if (acc) mix(acc);
    // Fold canonical input wiring (internal batch indices + small stack table for
    // canonical external-input aliasing) so alias-only scans get distinct quick hashes.
    Var* ext_seen[16];
    int ext_cnt = 0;
    acc = 0;
    const size_t n_in = plan.op_inputs.size();
    for (size_t k = 0; k < n_in; ++k) {
        Var* v = plan.op_inputs[k].first;
        const uint64_t is_ctrl = plan.op_inputs[k].second < 0 ? 1ULL : 0ULL;
        uint64_t enc = 0;
        if (v->tflag == tt) {
            enc = ((uint64_t)(uint32_t)v->batch_index_at(tt) << 2) | (is_ctrl << 1);
        } else {
            int eid = -1;
            for (int e = 0; e < ext_cnt; ++e) {
                if (ext_seen[e] == v) { eid = e; break; }
            }
            if (eid < 0) {
                if (ext_cnt < 16) { eid = ext_cnt; ext_seen[ext_cnt++] = v; }
                else eid = 16;
            }
            enc = ((uint64_t)(uint32_t)eid << 2) | (is_ctrl << 1) | 1ULL;
        }
        acc = (acc * 1315423911ULL) ^ (enc + 0x9e3779b9ULL);
        if ((k & 7) == 7) { mix(acc); acc = 0; }
    }
    if (acc) mix(acc);
    h ^= h >> 47;
    h *= 0xc6a4a7935bd1e995ULL;
    h ^= h >> 47;
    return h ? h : 1ULL;
}

// A direct-mapped front end to the existing plan cache. A slot is a weak
// hint, never a second owner of the plan, kernel or graph. For dense unary
// chains the wiring is implicit and we can compare all planning inputs inline.
// All other graphs require the full streaming verifier, including aliasing,
// sibling order, shape classes and id order.
struct MicroGraphKey {
    static constexpr size_t max_ops = 8, max_vars = 24;
    PlanHeader header;
    int device = -1;
    bool chain = false;
    struct ChainNode {
        uint32_t op_flags, var_flags;
        int matmul, cudnn;
        uint32_t dtype;
        uint8_t rank, holder, backward, pad;
    };
    ChainNode nodes[max_ops] = {};

    bool operator==(const MicroGraphKey& b) const noexcept {
        return header == b.header && device == b.device
            && chain == b.chain
            && (!chain || !std::memcmp(nodes, b.nodes, header.op_num * sizeof(ChainNode)));
    }
};

struct MicroGraphCache {
    MicroGraphKey key;
    std::weak_ptr<CachedExecPlan> plan;

    static MicroGraphCache& slot(size_t n) {
        static thread_local MicroGraphCache slots[MicroGraphKey::max_ops];
        return slots[n - 1];
    }
};

std::atomic<int64> micro_hits{0}, micro_misses{0}, micro_bypasses{0};

static bool micro_graph_key(const ExecPlan& plan, MicroGraphKey& key) {
    if (plan.all_vars.empty() || plan.all_vars.size() > MicroGraphKey::max_vars
            || plan.op_outputs.size() != plan.all_vars.size()
            || plan.op_inputs.size() > MicroGraphKey::max_vars
            || save_mem || check_graph || use_threading || trace_py_var || V_ON(1)
            || reuse_dying_inputs == 2 || profiler_enable || profile_memory_enable
            || memory_history_mode.load(std::memory_order_relaxed)
            || step_trace_active() || graph_capture_active() || state_capture_active()
            || runtime_submission_pipeline().step_readout_depth
            || (plan.backend != BackendId::Cpu && plan.backend != BackendId::Cuda))
        return false;
    key.device = plan.all_vars[0]->device_id;
    key.chain = plan.start_var_num == 1 && plan.op_inputs.size() == (size_t)plan.op_num
        && plan.all_vars.size() == (size_t)plan.op_num;
    auto valid = [&](Var* v) {
        if (v->device_id != key.device || v->is_meta || v->capture_owners
                || v->has_dynamic_shape() || v->flag(VarFlags::_is_swapped)
                || v->flag(VarFlags::_execution_failed) || v->flag(VarFlags::_kept)
                || v->flag(VarFlags::_host_resident) || v->flag(VarFlags::_capture_dynamic_input)
                || v->flags.get(NodeFlags::_fetch) || v->loop_options
                || (v->placement.explicit_backend && (v->placement.device.backend != plan.backend
                    || (plan.backend != BackendId::Cpu && v->placement.device.index != key.device))))
            return false;
        // Avoid scanning unbounded external fan-out just to decide eligibility.
        if (v->_outputs.size() >= 16) return false;
        for (auto& e : v->_inputs) if (e.is_control()) return false;
        for (auto& e : v->_outputs) if (e.index < 0) return false;
        return true;
    };
    for (Var* v : plan.all_vars) if (!valid(v)) return false;
    size_t external = 0;
    for (auto& edge : plan.op_inputs) {
        if (edge.second < 0) return false;
        Var* v = edge.first;
        if (v->tflag == plan.stamp) continue;
        // Keep the verifier's external alias map entirely inline.
        if (++external > PlanScratch::FastExtVarMap::kSmallCap
                || !valid(v) || !v->is_finished() || !v->mem_ptr || !v->allocator
                || v->allocator->is_cuda() != (plan.backend == BackendId::Cuda)
                || (plan.backend == BackendId::Cuda && v->allocator->device() != key.device))
            return false;
    }
    for (int i = 0; i < plan.op_num; ++i) {
        Op* op = plan.ops[i];
        if (op->fusion_role() != FusionRole::kFusible || op->is_meta()
                || op->needs_shape_reinfer() || op->has_unresolved_storage_layout()
                || op->flag(OpFlags::_vary_shape) || op->flag(OpFlags::_has_vary_input)
                || op->flag(OpFlags::_manual_device) || op->flag(OpFlags::_must_stay_pending)
                || op->flag(OpFlags::_no_input_storage) || op->flag(OpFlags::_has_gopt)
                || op->flags.get(NodeFlags::_fetch)
                || op->execution_backend_for(plan.backend) != plan.backend
                || op->_outputs.size() != 1 || op->_outputs.front().index < 0
                || op->_outputs.front().node->tflag != plan.stamp)
            return false;
        if (!key.chain) continue;
        // Root-first, strictly descending producer ids, one output at slot
        // zero, and no side readers. With num > 16 none of the scalar, tiny
        // sibling or reduction shape predicates can apply.
        Var* out = plan.all_vars[i];
        if (op->type() != OpType::element || op->_inputs.size() != 1
                || op->_outputs.front().node != out || plan.var_producer[i].first != op
                || plan.var_producer[i].second || out->num <= kTinyVarNumel
                || out->_outputs.size() != size_t(i != 0)
                || (i && (out->_outputs.front().node != plan.ops[i-1]
                    || op->id >= plan.ops[i-1]->id))
                || (i+1 < plan.op_num ? op->input(0) != plan.all_vars[i+1]
                                      : op->input(0)->tflag == plan.stamp)) {
            key.chain = false;
            continue;
        }
        key.nodes[i] = {op->flags.get(NodeFlags::_node_order_low, NodeBits::_node_order_nbits),
            out->flag(VarFlags::_force_fuse, VarFlags::_end - VarFlags::_force_fuse),
            op->float32_precision.matmul, op->float32_precision.cudnn,
            out->dtype().data, uint8_t(out->shape.size()), uint8_t(out->holder != nullptr),
            uint8_t(out->liveness.backward.active()), 0};
    }
    return true;
}

struct PlanScratchCleanup {
    PlanScratch::FastExtVarMap& ext_map;
    vector<pair<uint32_t, Var*>>& tiny;
    vector<NanoVector>& shapes;
    ~PlanScratchCleanup() noexcept {
        ext_map.finish(8192);
        tiny.clear();
        shapes.clear();
    }
};

static bool extract_exec_plan_key(
        ExecPlan& plan,
        int64 tt,
        bool uniform_backend,
        ExecPlanKey& key) {
    const auto& ops = plan.ops;
    const auto& all_vars = plan.all_vars;
    const int op_num = plan.op_num;
    const int var_num = (int)all_vars.size();
    if (op_num <= 1 || (size_t)op_num > kMaxPlanCacheOps || (size_t)var_num > kMaxPlanCacheVars)
        return false;

    auto& scratch = plan.scratch;
    auto& shape_classes = scratch.shape_classes;
    shape_classes.clear();
    auto get_shape_class = [&](const NanoVector& s, uint16_t& out) -> bool {
        const size_t n = shape_classes.size();
        if (n && shape_classes[n - 1] == s) {
            out = (uint16_t)(n - 1);
            return true;
        }
        for (size_t idx = 0; idx < n; ++idx) {
            if (shape_classes[idx] == s) {
                out = (uint16_t)idx;
                return true;
            }
        }
        if (n >= kMaxPlanCacheShapeClasses) return false;
        out = (uint16_t)n;
        shape_classes.push_back(s);
        return true;
    };

    const auto& in_begin = plan.op_inputs_begin;
    const auto& out_begin = plan.op_outputs_begin;
    vector<int>& in_var = scratch.in_var;
    in_var.resize(plan.op_inputs.size());
    vector<int>& producer = scratch.producer;
    producer.resize(var_num);
    vector<int>& out_var = scratch.out_var;
    out_var.resize(plan.op_outputs.size());
    vector<int>& consumers_begin = scratch.consumers_begin;
    consumers_begin.resize(var_num + 1);
    vector<int>& consumers = scratch.consumers;
    consumers.clear();
    consumers.reserve(plan.op_inputs.size());

    key.ops.resize(op_num);
    key.vars.resize(var_num);
    key.op_in_edges.resize(plan.op_inputs.size());
    key.op_out_edges.resize(plan.op_outputs.size());
    key.consumers_edges.clear();
    key.consumers_edges.reserve(plan.op_inputs.size());
    key.sibling_edges.clear();

    auto& op_tiny_numel = scratch.op_tiny_numel;
    op_tiny_numel.resize(op_num);
    auto& tiny_sib_edges = scratch.tiny_sib_edges;
    tiny_sib_edges.clear();

    auto& ext_var_map = scratch.ext_var_map;
    ext_var_map.begin();
    PlanScratchCleanup cleanup{ext_var_map, tiny_sib_edges, scratch.shape_classes};
    int32_t next_ext_id = 0;

    bool ok = true;
    for (int i = 0; i < op_num; ++i) {
        if (i + 8 < op_num) __builtin_prefetch(ops[i + 8]);
        Op* o = ops[i];
        const int in_b = in_begin[i];
        const int in_e = in_begin[i + 1];
        const int out_b = out_begin[i];
        const int out_e = out_begin[i + 1];
        const int in_cnt = in_e - in_b;
        const int out_cnt = out_e - out_b;
        if (out_cnt == 0 || in_cnt > 65535 || out_cnt > 65535) {
            ok = false;
            break;
        }
        const auto otype = o->type();
        PlanOpDesc desc;
        desc.op_type = (uint8_t)otype;
        if (o->float32_precision.matmul < -1 || o->float32_precision.matmul > 14
                || o->float32_precision.cudnn < -1 || o->float32_precision.cudnn > 14) {
            ok = false;
            break;
        }
        desc.float32_precision = (uint8_t)(((o->float32_precision.matmul + 1) & 0xf)
            | (((o->float32_precision.cudnn + 1) & 0xf) << 4));
        desc.op_backend = uniform_backend ? 0 : (uint8_t)o->requested_backend();
        desc.in_count = (uint16_t)in_cnt;
        desc.out_count = (uint16_t)out_cnt;
        if (otype == OpType::reduce)
            desc.reduce_mask = plan_reduce_mask(o);

        // Exact scalar / tiny traits matching fuser.cc:173-216.
        char scalar = 1;
        int8_t scalar_rank = -1;
        int8_t tiny_numel = 0;
        if (otype == OpType::element) {
            int64 numel = -1;
            int rank = -1;
            bool all_same_num = true;
            bool all_same_rank = true;
            for (int k = out_b; k < out_e; ++k) {
                Var* out = plan.op_outputs[k];
                if (out->num != 1) scalar = 0;
                if (numel < 0) {
                    numel = out->num;
                    rank = (int)out->shape.size();
                    if (numel < 1 || numel > kTinyVarNumel) all_same_num = false;
                } else {
                    if (out->num != numel) all_same_num = false;
                    if ((int)out->shape.size() != rank) all_same_rank = false;
                }
                if (!scalar && !all_same_num) break;
            }
            if (all_same_num) {
                for (int k = in_b; k < in_e; ++k) {
                    Var* in = plan.op_inputs[k].first;
                    if (numel < 0) {
                        numel = in->num;
                        rank = (int)in->shape.size();
                        if (numel < 1 || numel > kTinyVarNumel) { all_same_num = false; break; }
                    } else {
                        if (in->num != numel) { all_same_num = false; break; }
                        if (numel == 1 && (int)in->shape.size() != rank) all_same_rank = false;
                    }
                }
                if (all_same_num && numel >= 1 && numel <= kTinyVarNumel) {
                    tiny_numel = (int8_t)numel;
                    if (numel == 1 && all_same_rank && rank >= 0 && rank <= 127)
                        scalar_rank = (int8_t)rank;
                }
            }
        } else {
            for (int k = out_b; k < out_e; ++k)
                if (plan.op_outputs[k]->num != 1) { scalar = 0; break; }
        }
        desc.op_scalar_rank = scalar_rank;
        desc.pad0 = 0;
        op_tiny_numel[i] = tiny_numel;

        uint8_t oflags = 0;
        if (o->flags.get(NodeFlags::_node_order_low)) oflags |= 1u << 0;
        if (o->flags.get(NodeFlags::_node_order_high)) oflags |= 1u << 1;
        if (o->flag(OpFlags::_manual_set_vnbb) && out_cnt >= 3) oflags |= 1u << 2;
        if (scalar) oflags |= 1u << 3;
        if (in_cnt == 0) oflags |= 1u << 4;
        if (in_cnt > 2) oflags |= 1u << 5;
        if (in_cnt == 2) {
            Op* a = plan.op_inputs[in_b].first->input();
            Op* b = plan.op_inputs[in_b + 1].first->input();
            if ((a && a->type() == OpType::broadcast) || (b && b->type() == OpType::broadcast))
                oflags |= 1u << 6;
        }
        if (out_cnt == 1) oflags |= 1u << 7;
        desc.flags = oflags;
        key.ops[i] = desc;

        // Walk live `_inputs` in lockstep with `plan.op_inputs[in_b..in_e)`
        // (protected by `graph_mutation_mutex()`) to populate `in_var`,
        // `op_in_edges` (including canonical external-input aliasing ids), and
        // exact forward sibling adjacency (`with_siblings` in fuser.cc:330).
        int k = in_b;
        for (const auto& e : o->_inputs) {
            Var* v = e.node->var();
            const int is_ctrl = (plan.op_inputs[k].second < 0) ? 1 : 0;
            if (v->tflag == tt) {
                int vi = v->batch_index_at(tt);
                in_var[k] = vi;
                key.op_in_edges[k] = (vi << 1) | is_ctrl;
            } else {
                in_var[k] = -1;
                auto emp = ext_var_map.try_emplace(v, next_ext_id);
                if (emp.second) next_ext_id++;
                int ext_id = emp.first;
                key.op_in_edges[k] = -((ext_id << 1) | is_ctrl) - 1;
            }
            const uint si = e.back_index;
            if (si < v->_outputs.size() && si + 1 < v->_outputs.size()) {
                const auto& self = v->_outputs[si];
                const auto& sib = v->_outputs[si + 1];
                Op* other = sib.node->op();
                if (other && other->tflag == tt) {
                    const int other_id = other->batch_index_at(tt);
                    if (other_id != i) {
                        uint32_t vprops = 0;
                        if (self.index < 0 || sib.index < 0) vprops |= 1u << 0;
                        if (v->flag(VarFlags::_stop_fuse)) vprops |= 1u << 1;
                        if (v->dtype() == ns_float16 || v->dtype() == ns_bfloat16) vprops |= 1u << 2;
                        if (v->outputs().size() >= 16) vprops |= 1u << 3;
                        if (v->tflag == tt) vprops |= 1u << 4;
                        // bit 5 (is_tiny_sibling) is resolved right after this loop
                        // once all ops' op_scalar_rank and op_tiny_numel are populated.
                        const uint32_t edge_idx = (uint32_t)key.sibling_edges.size();
                        key.sibling_edges.push_back({(uint32_t)i, (uint32_t)other_id, vprops});
                        if (fuse_scalar_chains && fuse_tiny_op_limit > 0
                                && v->num >= 1 && v->num <= kTinyVarNumel) {
                            tiny_sib_edges.emplace_back(edge_idx, v);
                        }
                    }
                }
            }
            ++k;
        }
        if (!ok) break;
    }

    if (!ok) return false;

    // Resolve exact 1-bit tiny_sibling_edge predicate (matching fuser.cc:248-264)
    // instead of encoding exact 2..16 element counts on every op and var.
    for (const auto& te : tiny_sib_edges) {
        auto& se = key.sibling_edges[te.first];
        Var* v = te.second;
        bool is_tiny_sib = false;
        if (v->num == 1) {
            const int rank = (int)v->shape.size();
            is_tiny_sib = (int)key.ops[se.op_i].op_scalar_rank == rank
                && (int)key.ops[se.other_id].op_scalar_rank == rank;
        } else if (v->outputs().size() < 16) {
            const int8_t numel = (int8_t)v->num;
            is_tiny_sib = op_tiny_numel[se.op_i] == numel
                && op_tiny_numel[se.other_id] == numel;
        }
        if (is_tiny_sib) se.var_props |= 1u << 5;
    }
    tiny_sib_edges.clear();

    for (int i = 0; i < var_num; ++i) {
        if (i + 8 < var_num) __builtin_prefetch(all_vars[i + 8]);
        Var* v = all_vars[i];
        Op* p = plan.var_producer[i].first;
        const int prod_idx = (p && p->tflag == tt) ? p->batch_index_at(tt) : -1;
        const int prod_slot = plan.var_producer[i].second;
        producer[i] = prod_idx;
        if (prod_slot < 0 || prod_slot > 65535 || v->shape.size() >= 255) {
            shape_classes.clear();
            return false;
        }

        consumers_begin[i] = (int)consumers.size();
        bool has_ext_data_cons = false;
        bool has_int_ctrl_cons = false;
        bool has_terminal_other_cons = false;
        for (auto o : v->_outputs) {
            Op* c = o.node->op();
            const bool is_ctrl = o.index < 0;
            if (c->tflag == tt) {
                int cid = c->batch_index_at(tt);
                consumers.push_back(cid);
                key.consumers_edges.push_back(((uint32_t)cid << 1) | (uint32_t)is_ctrl);
                if (is_ctrl) has_int_ctrl_cons = true;
                if (c->type() == OpType::other && !(key.ops[cid].flags & (1u << 2)))
                    has_terminal_other_cons = true;
            } else if (!is_ctrl) {
                has_ext_data_cons = true;
            }
        }
        const size_t ccount = consumers.size() - (size_t)consumers_begin[i];
        if (ccount > 65535) {
            shape_classes.clear();
            return false;
        }

        PlanVarDesc vdesc;
        vdesc.producer_op_idx = prod_idx;
        uint16_t vflags = 0;
        if (v->dtype() == ns_float16 || v->dtype() == ns_bfloat16) vflags |= 1u << 0;
        if (v->dtype() == ns_bool) vflags |= 1u << 1;
        if (v->flag(VarFlags::_stop_fuse)) vflags |= 1u << 2;
        if (v->flag(VarFlags::_out_hint)) vflags |= 1u << 3;
        if (v->flag(VarFlags::_force_fuse)) vflags |= 1u << 4;
        if (v->flag(VarFlags::_kept)) vflags |= 1u << 5;
        if (v->holder) vflags |= 1u << 6;
        if (v->flag(VarFlags::_fused_before)) vflags |= 1u << 7;
        if (v->flag(VarFlags::_needed_by_backward) && v->liveness.backward.active()) vflags |= 1u << 8;
        if (v->outputs().size() >= 16) vflags |= 1u << 9;
        if (has_ext_data_cons) vflags |= 1u << 10;
        if (has_int_ctrl_cons) vflags |= 1u << 11;
        if (v->num == 1 && is_number_constant_var(v)) vflags |= 1u << 12;
        if (has_terminal_other_cons && v->size >= 16384) vflags |= 1u << 13;
        if (v->num == 0) vflags |= 1u << 14;
        if (v->num <= 1) vflags |= 1u << 15;
        vdesc.flags = vflags;
        vdesc.pad0 = 0;
        vdesc.rank = (uint8_t)v->shape.size();
        vdesc.shape_class = 0;
        vdesc.consumers_count = (uint16_t)ccount;
        vdesc.producer_out_slot = (uint16_t)prod_slot;
        vdesc.flags2 = 0;
        key.vars[i] = vdesc;
    }
    consumers_begin[var_num] = (int)consumers.size();

    for (size_t k = 0; k < plan.op_outputs.size(); ++k) {
        Var* v = plan.op_outputs[k];
        int vi = (v->tflag == tt) ? v->batch_index_at(tt) : -1;
        out_var[k] = vi;
        key.op_out_edges[k] = vi;
    }

    // Exact 1-bit per-_force_fuse-var shape agreement matching fuser.cc:397-420.
    // Avoids recording global output shape classes on ops that never trigger _force_fuse.
    for (int i = 0; i < op_num; ++i) {
        const int out_b = out_begin[i];
        const int out_e = out_begin[i + 1];
        bool any_force_fuse = false;
        for (int k = out_b; k < out_e; ++k) {
            int vi = out_var[k];
            if (vi >= 0 && (key.vars[vi].flags & (1u << 4)) && !(key.vars[vi].flags & (1u << 9))) {
                any_force_fuse = true;
                break;
            }
        }
        if (!any_force_fuse) continue;
        NanoVector forced_shape;
        for (int k = out_b; k < out_e; ++k) {
            int vi = out_var[k];
            if (vi < 0) continue;
            Var* v = all_vars[vi];
            if (!v->flag(VarFlags::_force_fuse) || v->outputs().size() >= 16) continue;
            bool cleared = false;
            for (auto& e : v->_outputs) {
                if (e.index < 0) continue;
                Op* other = e.node->op();
                if (!other || other->tflag != tt) continue;
                if (other->outputs().size() == 0) continue;
                auto shape = other->outputs().front()->shape;
                if (!forced_shape.size()) {
                    forced_shape = shape;
                } else if (forced_shape != shape) {
                    cleared = true;
                    break;
                }
            }
            if (cleared) key.vars[vi].flags2 |= 1u << 0;
        }
    }

    // Localized shape_class for Stage 3c (fuse_into_reduce): fuser.cc:934 only
    // compares shapes among {element, broadcast} ops in the same fusible group
    // feeding a ReduceOp. Computing shape_class per connected {element, broadcast}
    // component eliminates spurious cache splits when unrelated dimensions happen
    // to match (e.g. sequence length S == head_dim D == 64 across a matmul).
    if (fuse_into_reduce) {
        bool has_reduce = false;
        for (int i = 0; i < op_num; ++i) {
            if (ops[i]->type() == OpType::reduce) { has_reduce = true; break; }
        }
        if (has_reduce) {
            vector<int>& uf = scratch.father;
            uf.resize(op_num);
            for (int i = 0; i < op_num; ++i) uf[i] = i;
            auto find_root = [&](int x) -> int {
                int r = x;
                while (uf[r] != r) r = uf[r];
                while (x != r) { int p = uf[x]; uf[x] = r; x = p; }
                return r;
            };
            auto is_eb = [&](int idx) -> bool {
                auto t = ops[idx]->type();
                return t == OpType::element || t == OpType::broadcast;
            };
            auto unite = [&](int a, int b) {
                if (!is_eb(a) || !is_eb(b)) return;
                int ra = find_root(a), rb = find_root(b);
                if (ra != rb) uf[ra] = rb;
            };
            for (int i = 0; i < op_num; ++i) {
                if (!is_eb(i)) continue;
                for (int k = in_begin[i]; k < in_begin[i + 1]; ++k) {
                    if (plan.op_inputs[k].second < 0) continue;
                    int vi = in_var[k];
                    if (vi < 0) continue;
                    int p = producer[vi];
                    if (p >= 0) unite(p, i);
                }
            }
            for (const auto& se : key.sibling_edges) {
                if (!(se.var_props & 1u)) unite((int)se.op_i, (int)se.other_id);
            }
            vector<int>& comp_tag = scratch.fuser_seen;
            comp_tag.assign(op_num, 0);
            bool any_comp = false;
            for (int i = 0; i < op_num; ++i) {
                if (ops[i]->type() != OpType::reduce) continue;
                for (int k = in_begin[i]; k < in_begin[i + 1]; ++k) {
                    if (plan.op_inputs[k].second < 0) continue;
                    int vi = in_var[k];
                    if (vi < plan.start_var_num) continue;
                    int p = producer[vi];
                    if (p >= 0 && is_eb(p)) {
                        comp_tag[find_root(p)] = 1;
                        any_comp = true;
                    }
                }
            }
            if (any_comp) {
                vector<int>& head = scratch.gm_head;
                vector<int>& nxt = scratch.gm_next;
                head.assign(op_num, -1);
                nxt.assign(op_num, -1);
                // Link members in reverse so iterating head->nxt visits in ascending op index order.
                for (int i = op_num - 1; i >= 0; --i) {
                    if (!is_eb(i)) continue;
                    int r = find_root(i);
                    if (!comp_tag[r]) continue;
                    nxt[i] = head[r];
                    head[r] = i;
                }
                for (int r = 0; r < op_num; ++r) {
                    if (!comp_tag[r] || head[r] < 0) continue;
                    shape_classes.clear();
                    for (int u = head[r]; u >= 0; u = nxt[u]) {
                        if (out_begin[u + 1] - out_begin[u] != 1) continue;
                        int ovi = out_var[out_begin[u]];
                        if (ovi < 0 || all_vars[ovi]->num == 1) continue;
                        uint16_t sc = 0;
                        if (!get_shape_class(all_vars[ovi]->shape, sc)) {
                            ok = false;
                            break;
                        }
                        key.vars[ovi].shape_class = (uint16_t)(sc + 1);
                    }
                    if (!ok) break;
                }
                shape_classes.clear();
                if (!ok) return false;
            }
        }
    }
    shape_classes.clear();

    PlanHeader hdr;
    hdr.op_num = (uint32_t)op_num;
    hdr.var_num = (uint32_t)var_num;
    hdr.start_var_num = (uint32_t)plan.start_var_num;
    hdr.op_inputs_size = (uint32_t)plan.op_inputs.size();
    hdr.op_outputs_size = (uint32_t)plan.op_outputs.size();
    hdr.consumers_size = (uint32_t)key.consumers_edges.size();
    hdr.sibling_edges_size = (uint32_t)key.sibling_edges.size();
    hdr.fuse_op_limit = fuse_op_limit;
    hdr.fuse_scalar_chains = fuse_scalar_chains;
    hdr.fuse_tiny_op_limit = fuse_tiny_op_limit;
    hdr.fuse_op_hard_limit = fuse_op_hard_limit;
    hdr.fuse_into_reduce = fuse_into_reduce;
    hdr.backend = (uint8_t)plan.backend;
    hdr.uniform_backend = uniform_backend ? 1 : 0;
    key.hdr = hdr;
    return true;
}

// Streaming exact verifier avoiding full-key construction, hashing, and whole-vector comparisons against
// a resident CachedExecPlan candidate. Checks every field of ExecPlanKey plus
// `verify_op_id_order` in place with early exit on first mismatch.
static bool verify_cached_plan_direct(
        ExecPlan& plan,
        int64 tt,
        bool uniform_backend,
        const CachedExecPlan& cand) {
    const auto& ops = plan.ops;
    const auto& all_vars = plan.all_vars;
    const int op_num = plan.op_num;
    const int var_num = (int)all_vars.size();
    const auto& ckey = cand.key;
    if ((int)ckey.ops.size() != op_num || (int)ckey.vars.size() != var_num)
        return false;
    if (!verify_op_id_order(cand, ops))
        return false;

    const auto& in_begin = plan.op_inputs_begin;
    const auto& out_begin = plan.op_outputs_begin;
    auto& scratch = plan.scratch;
    auto& op_tiny_numel = scratch.op_tiny_numel;
    const bool check_tiny = fuse_scalar_chains && fuse_tiny_op_limit > 0;
    if (check_tiny) op_tiny_numel.resize(op_num);
    auto& tiny_sib_edges = scratch.tiny_sib_edges;
    tiny_sib_edges.clear();
    auto& ext_var_map = scratch.ext_var_map;
    ext_var_map.begin();
    PlanScratchCleanup cleanup{ext_var_map, tiny_sib_edges, scratch.shape_classes};

    int32_t next_ext_id = 0;
    size_t sib_cur = 0;
    const size_t sib_total = ckey.sibling_edges.size();

    // Pass 1: Ops + op_in_edges + sibling_edges.
    for (int i = 0; i < op_num; ++i) {
        if (i + 8 < op_num) __builtin_prefetch(ops[i + 8]);
        Op* o = ops[i];
        const int in_b = in_begin[i];
        const int in_e = in_begin[i + 1];
        const int out_b = out_begin[i];
        const int out_e = out_begin[i + 1];
        const int in_cnt = in_e - in_b;
        const int out_cnt = out_e - out_b;
        if (out_cnt == 0 || in_cnt > 65535 || out_cnt > 65535)
            return false;
        const auto otype = o->type();
        PlanOpDesc desc;
        desc.op_type = (uint8_t)otype;
        if (o->float32_precision.matmul < -1 || o->float32_precision.matmul > 14
                || o->float32_precision.cudnn < -1 || o->float32_precision.cudnn > 14)
            return false;
        desc.float32_precision = (uint8_t)(((o->float32_precision.matmul + 1) & 0xf)
            | (((o->float32_precision.cudnn + 1) & 0xf) << 4));
        desc.op_backend = uniform_backend ? 0 : (uint8_t)o->requested_backend();
        desc.in_count = (uint16_t)in_cnt;
        desc.out_count = (uint16_t)out_cnt;
        if (otype == OpType::reduce)
            desc.reduce_mask = plan_reduce_mask(o);

        char scalar = 1;
        int8_t scalar_rank = -1;
        int8_t tiny_numel = 0;
        if (otype == OpType::element) {
            int64 numel = -1;
            int rank = -1;
            bool all_same_num = true;
            bool all_same_rank = true;
            for (int k = out_b; k < out_e; ++k) {
                Var* out = plan.op_outputs[k];
                if (out->num != 1) scalar = 0;
                if (numel < 0) {
                    numel = out->num;
                    rank = (int)out->shape.size();
                    if (numel < 1 || numel > kTinyVarNumel) all_same_num = false;
                } else {
                    if (out->num != numel) all_same_num = false;
                    if ((int)out->shape.size() != rank) all_same_rank = false;
                }
                if (!scalar && !all_same_num) break;
            }
            if (all_same_num) {
                for (int k = in_b; k < in_e; ++k) {
                    Var* in = plan.op_inputs[k].first;
                    if (numel < 0) {
                        numel = in->num;
                        rank = (int)in->shape.size();
                        if (numel < 1 || numel > kTinyVarNumel) { all_same_num = false; break; }
                    } else {
                        if (in->num != numel) { all_same_num = false; break; }
                        if (numel == 1 && (int)in->shape.size() != rank) all_same_rank = false;
                    }
                }
                if (all_same_num && numel >= 1 && numel <= kTinyVarNumel) {
                    tiny_numel = (int8_t)numel;
                    if (numel == 1 && all_same_rank && rank >= 0 && rank <= 127)
                        scalar_rank = (int8_t)rank;
                }
            }
        } else {
            for (int k = out_b; k < out_e; ++k)
                if (plan.op_outputs[k]->num != 1) { scalar = 0; break; }
        }
        desc.op_scalar_rank = scalar_rank;
        desc.pad0 = 0;
        if (check_tiny) op_tiny_numel[i] = tiny_numel;

        uint8_t oflags = 0;
        if (o->flags.get(NodeFlags::_node_order_low)) oflags |= 1u << 0;
        if (o->flags.get(NodeFlags::_node_order_high)) oflags |= 1u << 1;
        if (o->flag(OpFlags::_manual_set_vnbb) && out_cnt >= 3) oflags |= 1u << 2;
        if (scalar) oflags |= 1u << 3;
        if (in_cnt == 0) oflags |= 1u << 4;
        if (in_cnt > 2) oflags |= 1u << 5;
        if (in_cnt == 2) {
            Op* a = plan.op_inputs[in_b].first->input();
            Op* b = plan.op_inputs[in_b + 1].first->input();
            if ((a && a->type() == OpType::broadcast) || (b && b->type() == OpType::broadcast))
                oflags |= 1u << 6;
        }
        if (out_cnt == 1) oflags |= 1u << 7;
        desc.flags = oflags;
        if (std::memcmp(&desc, &ckey.ops[i], sizeof(PlanOpDesc)) != 0)
            return false;

        int k = in_b;
        for (const auto& e : o->_inputs) {
            Var* v = e.node->var();
            const int is_ctrl = (plan.op_inputs[k].second < 0) ? 1 : 0;
            const int32_t exp = ckey.op_in_edges[k];
            if (v->tflag == tt) {
                const int32_t actual = (v->batch_index_at(tt) << 1) | is_ctrl;
                if (exp != actual) return false;
            } else {
                auto emp = ext_var_map.try_emplace(v, next_ext_id);
                if (emp.second) next_ext_id++;
                const int32_t actual = -((emp.first << 1) | is_ctrl) - 1;
                if (exp != actual) return false;
            }
            const uint si = e.back_index;
            if (si < v->_outputs.size() && si + 1 < v->_outputs.size()) {
                const auto& self = v->_outputs[si];
                const auto& sib = v->_outputs[si + 1];
                Op* other = sib.node->op();
                if (other && other->tflag == tt) {
                    const int other_id = other->batch_index_at(tt);
                    if (other_id != i) {
                        if (sib_cur >= sib_total) return false;
                        uint32_t vprops = 0;
                        if (self.index < 0 || sib.index < 0) vprops |= 1u << 0;
                        if (v->flag(VarFlags::_stop_fuse)) vprops |= 1u << 1;
                        if (v->dtype() == ns_float16 || v->dtype() == ns_bfloat16) vprops |= 1u << 2;
                        if (v->outputs().size() >= 16) vprops |= 1u << 3;
                        if (v->tflag == tt) vprops |= 1u << 4;
                        const auto& cse = ckey.sibling_edges[sib_cur];
                        if (cse.op_i != (uint32_t)i || cse.other_id != (uint32_t)other_id
                                || (cse.var_props & 0x1fu) != vprops)
                            return false;
                        if (check_tiny && v->num >= 1 && v->num <= kTinyVarNumel) {
                            tiny_sib_edges.emplace_back((uint32_t)sib_cur, v);
                        } else if (cse.var_props & (1u << 5)) {
                            return false;
                        }
                        ++sib_cur;
                    }
                }
            }
            ++k;
        }
    }
    if (sib_cur != sib_total) return false;

    for (const auto& te : tiny_sib_edges) {
        const auto& cse = ckey.sibling_edges[te.first];
        Var* v = te.second;
        bool is_tiny_sib = false;
        if (v->num == 1) {
            const int rank = (int)v->shape.size();
            is_tiny_sib = (int)ckey.ops[cse.op_i].op_scalar_rank == rank
                && (int)ckey.ops[cse.other_id].op_scalar_rank == rank;
        } else if (v->outputs().size() < 16) {
            const int8_t numel = (int8_t)v->num;
            is_tiny_sib = op_tiny_numel[cse.op_i] == numel
                && op_tiny_numel[cse.other_id] == numel;
        }
        if (((cse.var_props >> 5) & 1u) != (is_tiny_sib ? 1u : 0u))
            return false;
    }

    // Pass 2: Vars + consumers_edges.
    size_t cons_cur = 0;
    const size_t cons_total = ckey.consumers_edges.size();
    bool any_force_fuse = false;
    bool any_shape_class = false;
    for (int i = 0; i < var_num; ++i) {
        if (i + 8 < var_num) __builtin_prefetch(all_vars[i + 8]);
        Var* v = all_vars[i];
        Op* p = plan.var_producer[i].first;
        const int prod_idx = (p && p->tflag == tt) ? p->batch_index_at(tt) : -1;
        const int prod_slot = plan.var_producer[i].second;
        if (prod_slot < 0 || prod_slot > 65535 || v->shape.size() >= 255)
            return false;

        const size_t cbegin = cons_cur;
        bool has_ext_data_cons = false;
        bool has_int_ctrl_cons = false;
        bool has_terminal_other_cons = false;
        for (auto o : v->_outputs) {
            Op* c = o.node->op();
            const bool is_ctrl = o.index < 0;
            if (c->tflag == tt) {
                int cid = c->batch_index_at(tt);
                if (cons_cur >= cons_total) return false;
                if (ckey.consumers_edges[cons_cur++] != (((uint32_t)cid << 1) | (uint32_t)is_ctrl))
                    return false;
                if (is_ctrl) has_int_ctrl_cons = true;
                if (c->type() == OpType::other && !(ckey.ops[cid].flags & (1u << 2)))
                    has_terminal_other_cons = true;
            } else if (!is_ctrl) {
                has_ext_data_cons = true;
            }
        }
        const size_t ccount = cons_cur - cbegin;
        if (ccount > 65535) return false;

        const PlanVarDesc& cv = ckey.vars[i];
        PlanVarDesc vdesc;
        vdesc.producer_op_idx = prod_idx;
        uint16_t vflags = 0;
        if (v->dtype() == ns_float16 || v->dtype() == ns_bfloat16) vflags |= 1u << 0;
        if (v->dtype() == ns_bool) vflags |= 1u << 1;
        if (v->flag(VarFlags::_stop_fuse)) vflags |= 1u << 2;
        if (v->flag(VarFlags::_out_hint)) vflags |= 1u << 3;
        if (v->flag(VarFlags::_force_fuse)) vflags |= 1u << 4;
        if (v->flag(VarFlags::_kept)) vflags |= 1u << 5;
        if (v->holder) vflags |= 1u << 6;
        if (v->flag(VarFlags::_fused_before)) vflags |= 1u << 7;
        if (v->flag(VarFlags::_needed_by_backward) && v->liveness.backward.active()) vflags |= 1u << 8;
        if (v->outputs().size() >= 16) vflags |= 1u << 9;
        if (has_ext_data_cons) vflags |= 1u << 10;
        if (has_int_ctrl_cons) vflags |= 1u << 11;
        if (v->num == 1 && is_number_constant_var(v)) vflags |= 1u << 12;
        if (has_terminal_other_cons && v->size >= 16384) vflags |= 1u << 13;
        if (v->num == 0) vflags |= 1u << 14;
        if (v->num <= 1) vflags |= 1u << 15;
        vdesc.flags = vflags;
        vdesc.pad0 = 0;
        vdesc.rank = (uint8_t)v->shape.size();
        // `shape_class` and `flags2` are verified in Passes 4 & 5 below once
        // op_out_edges are verified; compare every other field right now.
        vdesc.shape_class = cv.shape_class;
        vdesc.consumers_count = (uint16_t)ccount;
        vdesc.producer_out_slot = (uint16_t)prod_slot;
        vdesc.flags2 = cv.flags2;
        if (std::memcmp(&vdesc, &cv, sizeof(PlanVarDesc)) != 0)
            return false;
        if ((vflags & (1u << 4)) && !(vflags & (1u << 9)))
            any_force_fuse = true;
        if (cv.shape_class != 0)
            any_shape_class = true;
    }
    if (cons_cur != cons_total) return false;

    // Pass 3: op_out_edges.
    const size_t n_out = plan.op_outputs.size();
    for (size_t k = 0; k < n_out; ++k) {
        Var* v = plan.op_outputs[k];
        int vi = (v->tflag == tt) ? v->batch_index_at(tt) : -1;
        if (ckey.op_out_edges[k] != vi) return false;
    }

    // Pass 4: Exact 1-bit per-_force_fuse-var shape agreement (only when present).
    if (PREDICT_BRANCH_NOT_TAKEN(any_force_fuse)) {
        for (int i = 0; i < op_num; ++i) {
            const int out_b = out_begin[i];
            const int out_e = out_begin[i + 1];
            bool op_has_ff = false;
            for (int k = out_b; k < out_e; ++k) {
                int vi = ckey.op_out_edges[k];
                if (vi >= 0 && (ckey.vars[vi].flags & (1u << 4)) && !(ckey.vars[vi].flags & (1u << 9))) {
                    op_has_ff = true;
                    break;
                }
            }
            if (!op_has_ff) continue;
            NanoVector forced_shape;
            for (int k = out_b; k < out_e; ++k) {
                int vi = ckey.op_out_edges[k];
                if (vi < 0) continue;
                Var* v = all_vars[vi];
                if (!v->flag(VarFlags::_force_fuse) || v->outputs().size() >= 16) continue;
                bool cleared = false;
                for (auto& e : v->_outputs) {
                    if (e.index < 0) continue;
                    Op* other = e.node->op();
                    if (!other || other->tflag != tt) continue;
                    if (other->outputs().size() == 0) continue;
                    auto shape = other->outputs().front()->shape;
                    if (!forced_shape.size()) {
                        forced_shape = shape;
                    } else if (forced_shape != shape) {
                        cleared = true;
                        break;
                    }
                }
                if ((ckey.vars[vi].flags2 & 1u) != (cleared ? 1u : 0u))
                    return false;
            }
        }
    }

    // Pass 5: Localized shape_class for Stage 3c (`fuse_into_reduce`).
    // Because hdr, ops, op_in_edges, op_out_edges, vars.flags (including num==1)
    // and sibling_edges are already verified identical to `ckey`, the exact set
    // of vars receiving a non-zero `shape_class` is identical; when none exist
    // (`!any_shape_class`), no work is needed.
    if (PREDICT_BRANCH_NOT_TAKEN(any_shape_class)) {
        auto& shape_classes = scratch.shape_classes;
        auto get_shape_class = [&](const NanoVector& s, uint16_t& out) -> bool {
            const size_t n = shape_classes.size();
            if (n && shape_classes[n - 1] == s) {
                out = (uint16_t)(n - 1);
                return true;
            }
            for (size_t idx = 0; idx < n; ++idx) {
                if (shape_classes[idx] == s) {
                    out = (uint16_t)idx;
                    return true;
                }
            }
            if (n >= kMaxPlanCacheShapeClasses) return false;
            out = (uint16_t)n;
            shape_classes.push_back(s);
            return true;
        };
        vector<int>& uf = scratch.father;
        uf.resize(op_num);
        for (int i = 0; i < op_num; ++i) uf[i] = i;
        auto find_root = [&](int x) -> int {
            int r = x;
            while (uf[r] != r) r = uf[r];
            while (x != r) { int p = uf[x]; uf[x] = r; x = p; }
            return r;
        };
        auto is_eb = [&](int idx) -> bool {
            auto t = ckey.ops[idx].op_type;
            return t == OpType::element || t == OpType::broadcast;
        };
        auto unite = [&](int a, int b) {
            if (!is_eb(a) || !is_eb(b)) return;
            int ra = find_root(a), rb = find_root(b);
            if (ra != rb) uf[ra] = rb;
        };
        for (int i = 0; i < op_num; ++i) {
            if (!is_eb(i)) continue;
            for (int k = in_begin[i]; k < in_begin[i + 1]; ++k) {
                const int32_t enc = ckey.op_in_edges[k];
                if (enc < 0 || (enc & 1)) continue;
                const int vi = enc >> 1;
                const int p = ckey.vars[vi].producer_op_idx;
                if (p >= 0) unite(p, i);
            }
        }
        for (const auto& se : ckey.sibling_edges) {
            if (!(se.var_props & 1u)) unite((int)se.op_i, (int)se.other_id);
        }
        vector<int>& comp_tag = scratch.fuser_seen;
        comp_tag.assign(op_num, 0);
        for (int i = 0; i < op_num; ++i) {
            if (ckey.ops[i].op_type != OpType::reduce) continue;
            for (int k = in_begin[i]; k < in_begin[i + 1]; ++k) {
                const int32_t enc = ckey.op_in_edges[k];
                if (enc < 0 || (enc & 1)) continue;
                const int vi = enc >> 1;
                if (vi < plan.start_var_num) continue;
                const int p = ckey.vars[vi].producer_op_idx;
                if (p >= 0 && is_eb(p))
                    comp_tag[find_root(p)] = 1;
            }
        }
        vector<int>& head = scratch.gm_head;
        vector<int>& nxt = scratch.gm_next;
        head.assign(op_num, -1);
        nxt.assign(op_num, -1);
        for (int i = op_num - 1; i >= 0; --i) {
            if (!is_eb(i)) continue;
            int r = find_root(i);
            if (!comp_tag[r]) continue;
            nxt[i] = head[r];
            head[r] = i;
        }
        for (int r = 0; r < op_num; ++r) {
            if (!comp_tag[r] || head[r] < 0) continue;
            shape_classes.clear();
            for (int u = head[r]; u >= 0; u = nxt[u]) {
                if (out_begin[u + 1] - out_begin[u] != 1) continue;
                int ovi = ckey.op_out_edges[out_begin[u]];
                if (ovi < 0 || all_vars[ovi]->num == 1) continue;
                uint16_t sc = 0;
                if (!get_shape_class(all_vars[ovi]->shape, sc))
                    return false;
                if (ckey.vars[ovi].shape_class != (uint16_t)(sc + 1))
                    return false;
            }
        }
    }
    return true;
}

static void populate_cached_release_and_wires(
        const ExecPlan& plan,
        int64 tt,
        PlanScratch& scratch,
        CachedExecPlan& entry) {
    const int n_seg = (int)plan.queue.size();
    const int var_num = (int)plan.all_vars.size();
    const auto& in_begin = plan.op_inputs_begin;
    const auto& out_begin = plan.op_outputs_begin;
    const auto& in_var = scratch.in_var;
    const auto& out_var = scratch.out_var;

    // 1. Precompute release_after CSR (identical to executor.cc:schedule_hold_release).
    vector<int>& last_use = scratch.last_use;
    last_use.assign(var_num, -1);
    auto touch = [&](int op_index, int rid) {
        for (int k = in_begin[op_index]; k < in_begin[op_index + 1]; ++k) {
            int vi = in_var[k];
            if (vi >= plan.start_var_num) last_use[vi] = rid;
        }
        for (int k = out_begin[op_index]; k < out_begin[op_index + 1]; ++k) {
            int vi = out_var[k];
            if (vi >= plan.start_var_num) last_use[vi] = rid;
        }
    };
    for (int rid = 0; rid < n_seg; ++rid) {
        touch(plan.queue[rid], rid);
        int ll = rid < n_seg - 1 ? plan.range[n_seg - rid - 2] : 0;
        int rr = plan.range[n_seg - rid - 1];
        for (int k = ll; k < rr; ++k) touch(plan.fuse_ops[k], rid);
    }
    entry.release_after_begin.assign(n_seg + 1, 0);
    for (int i = plan.start_var_num; i < var_num; ++i) {
        if (last_use[i] >= 0) entry.release_after_begin[last_use[i] + 1]++;
    }
    for (int rid = 0; rid < n_seg; ++rid)
        entry.release_after_begin[rid + 1] += entry.release_after_begin[rid];
    entry.release_after_flat.resize(entry.release_after_begin[n_seg]);
    vector<int> cursor(entry.release_after_begin.begin(), entry.release_after_begin.begin() + n_seg);
    for (int i = plan.start_var_num; i < var_num; ++i) {
        if (last_use[i] >= 0) entry.release_after_flat[cursor[last_use[i]]++] = i;
    }

    // 2. Precompute per-segment pure-index wiring templates (zero Var*/Op* pointers).
    entry.seg_wires.resize(n_seg);
    entry.seg_kernels.resize(n_seg);
    entry.seg_kernel_bytes.assign(n_seg, 0);
    NodeIndex& wire_op_index = scratch.wire_op_index;
    NodeIndex& wire_var_index = scratch.wire_var_index;
    for (int rid = 0; rid < n_seg; ++rid) {
        int root = plan.queue[rid];
        if (plan.ops[root]->type() == OpType::other) {
            entry.seg_wires[rid].is_fused_segment = false;
            continue;
        }
        int ll = (rid < n_seg - 1) ? plan.range[n_seg - rid - 2] : 0;
        int rr = plan.range[n_seg - rid - 1];
        const uint n_ops = (uint)(rr - ll);
        auto& wire = entry.seg_wires[rid];
        wire.is_fused_segment = true;
        wire.ll = ll;
        wire.rr = rr;

        wire_op_index.reset(n_ops);
        size_t var_bound = 0;
        for (uint i = 0; i < n_ops; ++i) {
            int op_id = plan.fuse_ops[ll + (int)i];
            Op* op = plan.ops[op_id];
            wire_op_index[op] = (int32)i;
            var_bound += (size_t)(in_begin[op_id + 1] - in_begin[op_id]);
            var_bound += (size_t)(out_begin[op_id + 1] - out_begin[op_id]);
            for (int oe = out_begin[op_id]; oe < out_begin[op_id + 1]; ++oe) {
                wire.all_out_edge_indices.push_back((uint32_t)oe);
                int ovi = out_var[oe];
                bool stays = (ovi < 0) || (plan.var_fused[ovi] == 1);
                if (stays) wire.output_edge_indices.push_back((uint32_t)oe);
            }
        }
        wire_var_index.reset(var_bound);
        for (uint fid1 = 0; fid1 < n_ops; ++fid1) {
            int op_id = plan.fuse_ops[ll + (int)fid1];
            int iid = 0;
            for (int ie = in_begin[op_id]; ie < in_begin[op_id + 1]; ++ie) {
                Var* v = plan.op_inputs[ie].first;
                auto inserted = wire_var_index.try_emplace(v, (int32)wire.vars_plan.size());
                if (inserted.second) {
                    wire.vars_plan.push_back({(uint32_t)ie, 1, 0});
                    wire.input_edge_indices.push_back((uint32_t)ie);
                }
                if (plan.op_inputs[ie].second >= 0) {
                    int iop_id;
                    int iv_id;
                    int producer_id = -1;
                    pair<Op*, int> prod{nullptr, 0};
                    if (n_ops > 1) {
                        int vi = in_var[ie];
                        if (vi >= 0) {
                            prod = plan.var_producer[vi];
                            if (prod.first) producer_id = wire_op_index.get(prod.first);
                        }
                    }
                    if (producer_id >= 0) {
                        iop_id = producer_id;
                        iv_id = prod.second;
                    } else {
                        iv_id = inserted.first;
                        iop_id = (int)n_ops + iv_id;
                    }
                    wire.edges_plan.emplace_back((uint)iop_id, (uint)iv_id, fid1, (uint)(iid++));
                }
            }
            for (int oe = out_begin[op_id]; oe < out_begin[op_id + 1]; ++oe) {
                Var* o = plan.op_outputs[oe];
                auto inserted = wire_var_index.try_emplace(o, (int32)wire.vars_plan.size());
                if (inserted.second) {
                    int ovi = out_var[oe];
                    bool stays = (ovi < 0) || (plan.var_fused[ovi] == 1);
                    wire.vars_plan.push_back({(uint32_t)oe, 0, (uint8_t)(stays ? 2 : 1)});
                }
            }
        }
    }
    wire_op_index.clear_and_cap(4096);
    wire_var_index.clear_and_cap(8192);
    (void)tt;

    // Compact retained buffers so allocated capacity matches live size and
    // charge actual capacities + per-allocation allocator overhead.
    entry.key.ops.shrink_to_fit();
    entry.key.vars.shrink_to_fit();
    entry.key.op_in_edges.shrink_to_fit();
    entry.key.op_out_edges.shrink_to_fit();
    entry.key.consumers_edges.shrink_to_fit();
    entry.key.sibling_edges.shrink_to_fit();
    entry.var_fused.shrink_to_fit();
    entry.queue.shrink_to_fit();
    entry.fuse_ops.shrink_to_fit();
    entry.range.shrink_to_fit();
    entry.release_after_flat.shrink_to_fit();
    entry.release_after_begin.shrink_to_fit();
    entry.id_sorted_ops.shrink_to_fit();
    entry.clear_force_fuse_vars.shrink_to_fit();
    entry.set_fused_before_vars.shrink_to_fit();
    entry.seg_wires.shrink_to_fit();
    entry.seg_kernels.shrink_to_fit();
    entry.seg_kernel_bytes.shrink_to_fit();

    auto vbytes = [](size_t cap, size_t esz) noexcept -> size_t {
        return cap ? (cap * esz + 32u) : 0u;
    };
    // `sizeof(CachedExecPlan)` already includes the embedded `ExecPlanKey` struct,
    // so add only `entry.key`'s heap-allocated vector capacities.
    size_t bytes = sizeof(CachedExecPlan) + 64u
        + (entry.key.approx_bytes() - sizeof(ExecPlanKey))
        + vbytes(entry.var_fused.capacity(), sizeof(int))
        + vbytes(entry.queue.capacity(), sizeof(int))
        + vbytes(entry.fuse_ops.capacity(), sizeof(int))
        + vbytes(entry.range.capacity(), sizeof(int))
        + vbytes(entry.release_after_flat.capacity(), sizeof(int))
        + vbytes(entry.release_after_begin.capacity(), sizeof(int))
        + vbytes(entry.id_sorted_ops.capacity(), sizeof(int))
        + vbytes(entry.clear_force_fuse_vars.capacity(), sizeof(int))
        + vbytes(entry.set_fused_before_vars.capacity(), sizeof(int))
        + vbytes(entry.seg_wires.capacity(), sizeof(CachedSegmentWire))
        + vbytes(entry.seg_kernels.capacity(), sizeof(shared_ptr<const CachedSegmentKernel>))
        + vbytes(entry.seg_kernel_bytes.capacity(), sizeof(size_t));
    for (auto& w : entry.seg_wires) {
        w.vars_plan.shrink_to_fit();
        w.input_edge_indices.shrink_to_fit();
        w.output_edge_indices.shrink_to_fit();
        w.all_out_edge_indices.shrink_to_fit();
        w.edges_plan.shrink_to_fit();
        bytes += vbytes(w.vars_plan.capacity(), sizeof(SegmentVarRef))
            + vbytes(w.input_edge_indices.capacity(), sizeof(uint32_t))
            + vbytes(w.output_edge_indices.capacity(), sizeof(uint32_t))
            + vbytes(w.all_out_edge_indices.capacity(), sizeof(uint32_t))
            + vbytes(w.edges_plan.capacity(), sizeof(std::tuple<uint,uint,uint,uint>));
    }
    entry.approx_bytes = bytes;
}

} // namespace

void exec_plan_cache_note_seg_wire_hit() noexcept {
    g_seg_wire_hits.fetch_add(1, std::memory_order_relaxed);
}
void exec_plan_cache_note_seg_kernel_inline_hit() noexcept {
    g_seg_kernel_inline_hits.fetch_add(1, std::memory_order_relaxed);
}
void exec_plan_cache_note_seg_kernel_table_hit() noexcept {
    g_seg_kernel_table_hits.fetch_add(1, std::memory_order_relaxed);
}
void exec_plan_cache_note_seg_kernel_miss() noexcept {
    g_seg_kernel_misses.fetch_add(1, std::memory_order_relaxed);
}
void exec_plan_cache_note_code_fast_skip() noexcept {
    g_code_fast_skips.fetch_add(1, std::memory_order_relaxed);
}

int64 exec_plan_cache_direct_hits() noexcept {
    return g_plan_direct_hits.load(std::memory_order_relaxed);
}

vector<int64> exec_plan_cache_stats() {
    auto pstats = ExecPlanCache::instance().stats();
    return {
        g_plan_hits.load(std::memory_order_relaxed),
        g_plan_misses.load(std::memory_order_relaxed),
        g_plan_bypasses.load(std::memory_order_relaxed),
        (int64)pstats.first,
        (int64)pstats.second,
        g_seg_wire_hits.load(std::memory_order_relaxed),
        g_seg_kernel_inline_hits.load(std::memory_order_relaxed),
        g_seg_kernel_table_hits.load(std::memory_order_relaxed),
        g_seg_kernel_misses.load(std::memory_order_relaxed),
        (int64)fused_kernel_cache_entry_count(),
        g_code_fast_skips.load(std::memory_order_relaxed),
    };
}

vector<int64> micro_graph_cache_stats() {
    return {micro_hits.load(std::memory_order_relaxed), micro_misses.load(std::memory_order_relaxed),
            micro_bypasses.load(std::memory_order_relaxed)};
}

void exec_plan_cache_clear() {
    micro_hits.store(0, std::memory_order_relaxed);
    micro_misses.store(0, std::memory_order_relaxed);
    micro_bypasses.store(0, std::memory_order_relaxed);
    ExecPlanCache::instance().clear();
    fused_kernel_cache_clear();
    prepared_code_entry_cache_clear();
    g_plan_hits.store(0, std::memory_order_relaxed);
    g_plan_direct_hits.store(0, std::memory_order_relaxed);
    g_plan_misses.store(0, std::memory_order_relaxed);
    g_plan_bypasses.store(0, std::memory_order_relaxed);
    g_seg_wire_hits.store(0, std::memory_order_relaxed);
    g_seg_kernel_inline_hits.store(0, std::memory_order_relaxed);
    g_seg_kernel_table_hits.store(0, std::memory_order_relaxed);
    g_seg_kernel_misses.store(0, std::memory_order_relaxed);
    g_code_fast_skips.store(0, std::memory_order_relaxed);
}

void exec_plan_cache_account_inline_kernel_bytes(
        const CachedExecPlan* plan, size_t old_bytes, size_t new_bytes) {
    ExecPlanCache::instance().account_inline_kernel_bytes(plan, old_bytes, new_bytes);
}

void exec_plan_cache_set_config(int enable, int plan_cap, int kernel_cap) {
    exec_plan_cache_enable.store(enable ? 1 : 0, std::memory_order_relaxed);
    if (plan_cap > 0) exec_plan_cache_size.store(plan_cap, std::memory_order_relaxed);
    if (kernel_cap > 0) fused_kernel_cache_size.store(kernel_cap, std::memory_order_relaxed);
    ExecPlanCache::instance().trim_to_limits();
    fused_kernel_cache_trim();
}

// bfs_q below holds vars and ops together, so this question has to be asked of
// a node whose kind is not known yet.
static inline bool has_gopt(Node* node) {
    return !node->is_var() && node->op()->flag(OpFlags::_has_gopt);
}

void ExecPlan::clear() {
    backend = BackendId::Cpu;
    epoch.reset();
    stamp = 0;
    ops.clear();
    all_vars.clear();
    op_outputs.clear();
    op_outputs_begin.clear();
    op_inputs.clear();
    op_inputs_begin.clear();
    var_producer.clear();
    batch_hold_per_var = 0;
    batch_hold = nullptr;
    for (auto& segment : release_after) segment.clear();
    release_bytes.clear();
    op_num = 0;
    start_var_num = 0;
    var_fused.clear();
    queue.clear();
    fuse_ops.clear();
    range.clear();
    cached_plan.reset();
}

// `v.assign(n, x)` on a scratch vector: the same contents, in the storage it
// already has.
template <class T>
static inline vector<T>& refill(vector<T>& v, size_t n, const T& x) {
    v.assign(n, x);
    return v;
}

void mark_failed_batch(const ExecPlan& plan) {
    if (plan.batch_hold) {
        // Only inspect Vars still pinned by `batch_hold`. Slots cleared by
        // `release_after` belong to completed segments and, with thread-local
        // `free_buffer()`, may already have been destroyed once their last
        // external holder dropped on another thread.
        const size_t n = std::min(plan.all_vars.size(), plan.batch_hold->size());
        for (size_t i = 0; i < n; ++i) {
            Var* v = (*plan.batch_hold)[i];
            if (v && !v->is_finished())
                v->set_flag(VarFlags::_execution_failed);
        }
        return;
    }
    for (Var* v : plan.all_vars)
        if (!v->is_finished()) v->set_flag(VarFlags::_execution_failed);
}

void build_exec_plan(vector<Var*>& vars, bool weak_sync, ExecPlan& plan) {
    VarPtrBatch planning_hold;
    planning_hold.own_all(vars);
    build_exec_plan(vars, weak_sync, plan, planning_hold);
}

void build_exec_plan(vector<Var*>& vars, bool weak_sync, ExecPlan& plan,
                     VarPtrBatch& planning_hold, bool static_inputs) {
    plan.clear();
    std::lock_guard<GraphMutationMutex> graph_guard(graph_mutation_mutex());
    auto& scratch = plan.scratch;
    plan.backend = execution_target_backend();
    const bool roots_preheld = !planning_hold.empty();
    bool use_held_set = false;
    vector<Var*>& new_held = scratch.new_planning_vars;
    auto hold_for_planning = [&](Var* value) {
        if (!use_held_set) {
            new_held.push_back(value);
            return;
        }
        NodeIndex& held = scratch.planning_held;
        if (held.has(value)) return;
        if (PREDICT_BRANCH_NOT_TAKEN(held.count >= held.limit)) {
            held.reset(std::max(held.slots.size() * 2,
                                (planning_hold.size() + new_held.size()) * 2 + 16));
            for (Var* existing : planning_hold.vars)
                if (existing) held[existing] = 1;
            for (Var* existing : new_held)
                if (existing) held[existing] = 1;
            if (held.has(value)) return;
        }
        held[value] = 1;
        new_held.push_back(value);
    };
    // == phase 2: collect the batch ==
    // bfs find all ops need to run
    int op_num = 0;
    vector<Node*>& bfs_q = scratch.bfs_q;
    bfs_q.clear();
    bfs_q.reserve(vars.size());
    int start_var_num = 0;
    auto& batch_epoch = plan.epoch;
    while (1) {
        op_num = 0;
        start_var_num = 0;
        bfs_q.clear();
        new_held.clear();
        int need_opt = 0;
        batch_epoch.emplace("Executor::run_sync");
        const bool check_capture_leaf = graph_capture_recording != 0;
        const bool check_step_readout = runtime_submission_pipeline().step_readout_depth != 0;
        auto is_boundary = [check_capture_leaf, check_step_readout](Node* n) -> bool {
            return (PREDICT_BRANCH_NOT_TAKEN(check_capture_leaf) && graph_capture_host_leaf(n))
                || (PREDICT_BRANCH_NOT_TAKEN(check_step_readout) && step_readout_ready(n));
        };
        int64 max_id = 0;
        for (Var* v : vars)
            if (!v->is_meta && !v->is_finished() && !is_boundary(v)
                    && !batch_epoch->marked(v)) {
                batch_epoch->mark(v);
                if (use_held_set || !roots_preheld) hold_for_planning(v);
                start_var_num++;
                bfs_q.push_back(v);
                max_id = std::max(max_id, v->id);
            }
        for (int i=0; i<bfs_q.size(); i++) {
            if (i + 8 < (int)bfs_q.size()) __builtin_prefetch(bfs_q[i + 8]);
            auto node = bfs_q[i];
            if (node->is_var()) {
                for (auto e : node->_inputs) {
                    Node* src = e.node;
                    if (!batch_epoch->marked(src) && !src->is_finished() && !is_boundary(src)) {
                        USER_CHECK(src->is_var() ? !src->var()->is_meta : !src->op()->is_meta())
                            << "Real execution cannot depend on a meta tensor";
                        batch_epoch->mark(src);
                        need_opt += has_gopt(src);
                        if (PREDICT_BRANCH_NOT_TAKEN(src->is_var()))
                            hold_for_planning(src->var());
                        bfs_q.push_back(src);
                    }
                }
            } else {
                op_num++;
                if (!node->op()->flag(OpFlags::_no_input_storage)) {
                    for (auto e : node->_inputs) {
                        Node* src = e.node;
                        if (!batch_epoch->marked(src) && !src->is_finished() && !is_boundary(src)) {
                            USER_CHECK(src->is_var() ? !src->var()->is_meta : !src->op()->is_meta())
                                << "Real execution cannot depend on a meta tensor";
                            batch_epoch->mark(src);
                            if (PREDICT_BRANCH_NOT_TAKEN(!src->is_var()))
                                need_opt += has_gopt(src);
                            else
                                hold_for_planning(src->var());
                            bfs_q.push_back(src);
                        }
                    }
                }
            }
            if (weak_sync || node->flags.get(NodeFlags::_fetch)) {
                for (auto& n : node->_outputs) {
                    Node* dst = n.node;
                    if (dst->is_var() ? dst->var()->is_meta : dst->op()->is_meta()) continue;
                    if (!batch_epoch->marked(dst) &&
                        dst->liveness.pending.active() &&
                        !dst->is_finished() && !is_boundary(dst) &&
                        (dst->id <= max_id ||
                            dst->flags.get(NodeFlags::_fetch))) {
                        batch_epoch->mark(dst);
                        need_opt += has_gopt(dst);
                        if (dst->is_var())
                            hold_for_planning(dst->var());
                        bfs_q.push_back(dst);
                    }
                }
            }
        }
        planning_hold.own_all_locked(new_held);
        new_held.clear();
        if (!need_opt || gopt_disable) break;
        if (!use_held_set) {
            use_held_set = true;
            scratch.planning_held.reset(planning_hold.size() * 2 + 16);
            for (Var* existing : planning_hold.vars)
                if (existing) scratch.planning_held[existing] = 1;
        }
        SetupFreeBuffer defer_rewrites;
        bool optimized = false;
        for (Node* n : bfs_q) {
            if (n->flags.get(NodeFlags::_queued_for_free) || !has_gopt(n))
                continue;
            Op* op = n->op();
            ExecutionBackendScope backend_scope(op->requested_backend());
            TensorPlacementScope placement_scope(op->graph_placement());
            Float32PrecisionScope precision_scope(op->float32_precision);
            LaunchOriginScope origin_scope(op->launch_origin);
            op->set_flag(OpFlags::_has_gopt, 0);
            op->graph_optimize();
            optimized = true;
        }
        ASSERT(optimized) << "Graph optimization was requested but no optimizer was found";
        batch_epoch.reset();
    }
    auto tt = batch_epoch->stamp;
    plan.stamp = tt;
    auto& ops = plan.ops;
    auto& all_vars = plan.all_vars;
    ops.reserve(op_num);
    all_vars.reserve(bfs_q.size() - op_num);
    plan.op_outputs_begin.reserve(op_num + 1);
    plan.op_inputs_begin.reserve(op_num + 1);
    plan.var_producer.reserve(bfs_q.size() - op_num);
    for (size_t q = 0; q < bfs_q.size(); q++) {
        Node* node = bfs_q[q];
        if (q + 8 < bfs_q.size()) __builtin_prefetch(bfs_q[q + 8]);
        if (!node->is_var()) {
            int op_id = ops.size();
            node->set_batch_index(tt, op_id);
            ops.push_back(node->op());
            plan.op_outputs_begin.push_back(plan.op_outputs.size());
            for (Var* o : node->op()->outputs()) plan.op_outputs.push_back(o);
            plan.op_inputs_begin.push_back(plan.op_inputs.size());
            for (auto ve : node->op()->_inputs)
                plan.op_inputs.emplace_back(ve.node->var(), ve.reverse().index);
        } else {
            node->set_batch_index(tt, all_vars.size());
            all_vars.push_back(node->var());
            Var* v = node->var();
            int slot = 0;
            if (!v->_inputs.empty()) slot = v->_inputs.front().reverse().index;
            plan.var_producer.emplace_back(v->input(), slot);
        }
    }
    plan.op_outputs_begin.push_back(plan.op_outputs.size());
    plan.op_inputs_begin.push_back(plan.op_inputs.size());
    int var_num = all_vars.size();
    plan.op_num = op_num;
    plan.start_var_num = start_var_num;

    if (op_num == 0) {
        plan.var_fused.assign(var_num, 1);
        return;
    }

    if (op_num == 1) {
        plan.var_fused.assign(var_num, 0);
        for (Var* out : ops[0]->outputs())
            if (out->tflag == tt) plan.var_fused[out->batch_index_at(tt)] = 1;
        plan.queue.push_back(0);
        plan.fuse_ops.push_back(0);
        plan.range.push_back(1);
        return;
    }

    // == Structured Execution Plan Cache probe ==
    bool plan_cache_eligible = exec_plan_cache_enable.load(std::memory_order_relaxed) && !keep_graph
        && !graph_capture_recording && !V_ON(100) && !V_ON(1000)
        && (size_t)op_num <= kMaxPlanCacheOps && (size_t)var_num <= kMaxPlanCacheVars;
    if (!plan_cache_eligible) micro_bypasses.fetch_add(1, std::memory_order_relaxed);
    bool plan_cache_admit = false;
    bool edges_prebuilt = false;
    uint64_t plan_quick_hash = 0;
    uint64_t plan_key_hash = 0;
    if (plan_cache_eligible) {
        auto& cache = ExecPlanCache::instance();
        const bool uniform_backend = !explicit_tensor_placement_made.load(std::memory_order_relaxed);
        MicroGraphKey micro_key;
        auto& hdr_prefix = micro_key.header;
        hdr_prefix.op_num = (uint32_t)op_num;
        hdr_prefix.var_num = (uint32_t)var_num;
        hdr_prefix.start_var_num = (uint32_t)plan.start_var_num;
        hdr_prefix.op_inputs_size = (uint32_t)plan.op_inputs.size();
        hdr_prefix.op_outputs_size = (uint32_t)plan.op_outputs.size();
        hdr_prefix.fuse_op_limit = fuse_op_limit;
        hdr_prefix.fuse_scalar_chains = fuse_scalar_chains;
        hdr_prefix.fuse_tiny_op_limit = fuse_tiny_op_limit;
        hdr_prefix.fuse_op_hard_limit = fuse_op_hard_limit;
        hdr_prefix.fuse_into_reduce = fuse_into_reduce;
        hdr_prefix.backend = (uint8_t)plan.backend;
        hdr_prefix.uniform_backend = uniform_backend ? 1 : 0;
        MicroGraphCache* slot = nullptr;
        auto finish_plan_hit = [&](shared_ptr<CachedExecPlan> hit) {
            // Reserve every output vector BEFORE mutating any live Var flags
            // or incrementing `g_plan_hits`: if any allocation throws, live
            // graph state and `plan` vectors remain untouched for clean fallback.
            plan.var_fused.reserve(hit->var_fused.size());
            plan.queue.reserve(hit->queue.size());
            plan.fuse_ops.reserve(hit->fuse_ops.size());
            plan.range.reserve(hit->range.size());
            // Everything below operates on trivially copyable ints within
            // reserved capacity and cannot throw.
            plan.var_fused.assign(hit->var_fused.begin(), hit->var_fused.end());
            plan.queue.assign(hit->queue.begin(), hit->queue.end());
            plan.fuse_ops.assign(hit->fuse_ops.begin(), hit->fuse_ops.end());
            plan.range.assign(hit->range.begin(), hit->range.end());
            for (int vi : hit->clear_force_fuse_vars)
                all_vars[vi]->set_flag(VarFlags::_force_fuse, 0);
            for (int vi : hit->set_fused_before_vars)
                all_vars[vi]->set_flag(VarFlags::_fused_before, 1);
            if (slot) {
                slot->key = micro_key;
                slot->plan = hit;
            }
            plan.cached_plan = std::move(hit);
            g_plan_hits.fetch_add(1, std::memory_order_relaxed);
        };

        if (static_inputs && op_num <= (int)MicroGraphKey::max_ops
                && micro_graph_key(plan, micro_key)) {
            slot = &MicroGraphCache::slot(op_num);
            if (slot->key == micro_key) try {
                auto hit = slot->plan.lock();
                if (hit && (micro_key.chain || verify_cached_plan_direct(plan, tt, uniform_backend, *hit))
                        && cache.promote_if_resident(hit.get())) {
                    slot = nullptr; // Already installed.
                    finish_plan_hit(std::move(hit));
                    micro_hits.fetch_add(1, std::memory_order_relaxed);
                    g_plan_direct_hits.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            } catch (const std::bad_alloc&) {
                // A nested batch can have fresh scratch even on a warm slot.
                // The general path already handles scratch allocation failure.
                slot = nullptr;
            }
            micro_misses.fetch_add(1, std::memory_order_relaxed);
        } else {
            micro_bypasses.fetch_add(1, std::memory_order_relaxed);
        }
        plan_quick_hash = compute_quick_plan_hash(plan, tt);

        // Fast direct verification path: when `resident_bloom` indicates a
        // resident quick_hash, verify the candidate(s) directly in place with
        // zero full-key vector construction, zero full-key hashing, and zero whole-vector comparisons.
        if (cache.bloom_may_contain(plan_quick_hash)) {
            shared_ptr<CachedExecPlan> cands[ExecPlanCache::kMaxQuickCand];
            const size_t n_cand = cache.lookup_quick_candidates(
                plan_quick_hash, hdr_prefix, cands);
            for (size_t ci = 0; ci < n_cand; ++ci) {
                try {
                    if (verify_cached_plan_direct(plan, tt, uniform_backend, *cands[ci])) {
                        cache.promote_if_resident(cands[ci].get());
                        finish_plan_hit(std::move(cands[ci]));
                        g_plan_direct_hits.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                } catch (const std::bad_alloc&) {
                    break;
                }
            }
        }

        if (!cache.quick_should_probe(plan_quick_hash)) {
            g_plan_misses.fetch_add(1, std::memory_order_relaxed);
        } else {
            try {
                if (extract_exec_plan_key(plan, tt, uniform_backend, scratch.key_scratch)) {
                    edges_prebuilt = true;
                    plan_key_hash = hash_exec_plan_key(scratch.key_scratch);
                    auto hit = cache.lookup(
                        scratch.key_scratch, plan_key_hash, plan_cache_admit);
                    if (hit && verify_op_id_order(*hit, ops)) {
                        finish_plan_hit(std::move(hit));
                        return;
                    }
                    // If an existing key failed Op::id order verification, refresh it immediately.
                    if (hit) plan_cache_admit = true;
                    g_plan_misses.fetch_add(1, std::memory_order_relaxed);
                } else {
                    plan_cache_eligible = false;
                    g_plan_bypasses.fetch_add(1, std::memory_order_relaxed);
                }
            } catch (const std::bad_alloc&) {
                plan_cache_eligible = false;
                plan_cache_admit = false;
                edges_prebuilt = false;
                g_plan_bypasses.fetch_add(1, std::memory_order_relaxed);
            }
        }
    } else if (exec_plan_cache_enable.load(std::memory_order_relaxed) && !keep_graph
            && !graph_capture_recording && !V_ON(100) && !V_ON(1000)) {
        g_plan_bypasses.fetch_add(1, std::memory_order_relaxed);
    }

    // Snapshot pre-count_fuse flags only when admitting a repeated miss so
    // one-shot dynamic graphs pay zero allocation or copy overhead.
    if (plan_cache_admit) {
        scratch.pre_force_fuse.resize(var_num);
        scratch.pre_fused_before.resize(var_num);
        for (int i = 0; i < var_num; ++i) {
            scratch.pre_force_fuse[i] = all_vars[i]->flag(VarFlags::_force_fuse) ? 1 : 0;
            scratch.pre_fused_before[i] = all_vars[i]->flag(VarFlags::_fused_before) ? 1 : 0;
        }
    }

    // father: father of union-find set
    vector<int>& father = scratch.father;
    father.resize(op_num);
    for (int i=0; i<op_num; i++) {
        father[i] = i;
    }
    auto find_fa = [&](int i) -> int {
        int j=i;
        while (father[j] != j) j = father[j];
        while (i != j) {
            int tmp = father[i];
            father[i] = j;
            i = tmp;
        }
        return j;
    };
    auto& var_fused = plan.var_fused;
    var_fused.assign(var_num, 0);

    if (V_ON(100)) {
        for (uint i=0; i<ops.size(); i++) {
            Op* op = ops[i];
            string st="others";
            if (op->type()==OpType::reduce) st="reduce";
            if (op->type()==OpType::broadcast) st="broadcast";
            if (op->type()==OpType::element) st="element";

            LOGvvv << "id:" << ops[i]->batch_index_at(tt) << " type:" <<
            st << " addr:" << op;
            for (Var* v : op->inputs()) {
                Op* next_op = v->input();
                if (!next_op || next_op->tflag != tt) {
                    LOGvvv << "input:" << v;
                    continue;
                }
                LOGvvv << "input:" << next_op->batch_index_at(tt) << " addr:" << next_op;
            }
            LOGvvv << "";
        }
    }

    // == phase 3: partition into fused segments ==
    count_fuse(tt, start_var_num, ops, all_vars, father, var_fused, &scratch);

    vector<int>& roots = scratch.roots;
    roots.clear();
    vector<int>& next = refill(scratch.next, op_num, -1);
    vector<int>& deps = refill(scratch.deps, op_num, 0);
    roots.reserve(op_num);
    for (int i=0; i<op_num; i++) {
        int fa = find_fa(i);
        if (fa == i)
            roots.push_back(i);
        else {
            next[i] = next[fa];
            next[fa] = i;
        }
    }
    auto& queue = plan.queue;
    queue.reserve(roots.size());

    const auto& in_begin = plan.op_inputs_begin;
    const auto& out_begin = plan.op_outputs_begin;
    vector<int>& in_var = scratch.in_var;
    vector<int>& producer = scratch.producer;
    vector<int>& out_var = scratch.out_var;
    vector<int>& consumers_begin = scratch.consumers_begin;
    vector<int>& consumers = scratch.consumers;
    if (!edges_prebuilt) {
        in_var.resize(plan.op_inputs.size());
        for (size_t k = 0; k < plan.op_inputs.size(); k++) {
            if (k + 8 < plan.op_inputs.size()) __builtin_prefetch(plan.op_inputs[k + 8].first);
            Var* v = plan.op_inputs[k].first;
            in_var[k] = v->tflag == tt ? v->batch_index_at(tt) : -1;
        }
        producer.resize(var_num);
        for (int i = 0; i < var_num; i++) {
            Op* p = plan.var_producer[i].first;
            producer[i] = p && p->tflag == tt ? p->batch_index_at(tt) : -1;
        }
        out_var.resize(plan.op_outputs.size());
        for (size_t k = 0; k < plan.op_outputs.size(); k++) {
            Var* v = plan.op_outputs[k];
            out_var[k] = v->tflag == tt ? v->batch_index_at(tt) : -1;
        }
        consumers_begin.resize(var_num + 1);
        consumers.clear();
        consumers.reserve(plan.op_inputs.size());
        for (int i = 0; i < var_num; i++) {
            if (i + 8 < var_num) __builtin_prefetch(all_vars[i + 8]);
            consumers_begin[i] = consumers.size();
            for (auto o : all_vars[i]->_outputs) {
                Op* c = o.node->op();
                if (c->tflag == tt) consumers.push_back(c->batch_index_at(tt));
            }
        }
        consumers_begin[var_num] = consumers.size();
    }

    // == phase 4: order the segments ==
    {
        #ifndef JT_bfs_executor
        struct ReadyHeap {
            vector<pair<int64,int64>>& heap;
            size_t size() const { return heap.size(); }
            const pair<int64,int64>& top() const { return heap.front(); }
            void emplace(int64 order, int64 segment) {
                heap.emplace_back(order, segment);
                std::push_heap(heap.begin(), heap.end());
            }
            void pop() {
                std::pop_heap(heap.begin(), heap.end());
                heap.pop_back();
            }
        } p_queue{scratch.ready};
        p_queue.heap.clear();
        #endif
        #ifndef JT_bfs_executor
        auto is_optimizer_seg = [&](int seg_root) -> bool {
            return ops[seg_root]->flag(OpFlags::_manual_set_vnbb)
                && ops[seg_root]->outputs().size() >= 3;
        };
        auto segment_order = [&](int seg_root, int trigger_op) -> int64 {
            Op* o = ops[trigger_op];
            int64 ord = o->order();
            if (!o->flags.get(NodeFlags::_node_order_low) &&
                !o->flags.get(NodeFlags::_node_order_high) &&
                is_optimizer_seg(seg_root)) {
                return (1ll << 59) + ord;
            }
            return ord;
        };
        #endif
        for (int root : roots) {
            for (int i=root; i>=0; i=next[i]) {
                for (int k = in_begin[i]; k < in_begin[i + 1]; k++) {
                    int vi = in_var[k];
                    int p = vi < 0 ? -1 : producer[vi];
                    if (p < 0) continue;
                    if (father[p] != root) deps[root]++;
                }
            }
            #ifdef JT_bfs_executor
            if (deps[root] == 0)
                queue.push_back(root);
            #else
            if (deps[root] == 0)
                p_queue.emplace(-segment_order(root, root), root);
            #endif
        }
        #ifndef JT_bfs_executor
        vector<int>& readers = refill(scratch.readers, all_vars.size(), 0);
        vector<int>& read_by = refill(scratch.read_by, all_vars.size(), -1);
        auto for_each_read = [&](int root, auto&& func) {
            for (int i=root; i>=0; i=next[i])
                for (int k = in_begin[i]; k < in_begin[i + 1]; k++) {
                    int vi = in_var[k];
                    if (vi < 0 || read_by[vi] == root) continue;
                    read_by[vi] = root;
                    func(vi);
                }
        };
        for (int root : roots) for_each_read(root, [&](int vi) { readers[vi]++; });
        std::fill(read_by.begin(), read_by.end(), -1);
        vector<char>& done = refill(scratch.done, op_num, (char)0);
        vector<char>& fusible = refill(scratch.fusible, op_num, (char)1);
        for (int root : roots)
            for (int i=root; i>=0; i=next[i])
                if (ops[i]->type() == OpType::other) fusible[root] = 0;
        auto is_non_cascading_terminal = [&](int seg_root) -> bool {
            if (fusible[seg_root] || is_optimizer_seg(seg_root)) return false;
            for (int i = seg_root; i >= 0; i = next[i]) {
                for (int k = out_begin[i]; k < out_begin[i + 1]; k++) {
                    int vi = out_var[k];
                    if (vi < 0) continue;
                    for (int c = consumers_begin[vi]; c < consumers_begin[vi + 1]; c++) {
                        int op2_id = father[consumers[c]];
                        if (op2_id == seg_root || done[op2_id]) continue;
                        if (deps[op2_id] <= 1) {
                            if (!fusible[op2_id]) return false;
                            for (int j = op2_id; j >= 0; j = next[j]) {
                                for (int k2 = out_begin[j]; k2 < out_begin[j + 1]; k2++) {
                                    int vi2 = out_var[k2];
                                    if (vi2 < 0) continue;
                                    for (int c2 = consumers_begin[vi2]; c2 < consumers_begin[vi2 + 1]; c2++) {
                                        int op3_id = father[consumers[c2]];
                                        if (op3_id == op2_id || done[op3_id]) continue;
                                        if (deps[op3_id] <= 1) return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return true;
        };
        int preferred = -1;
        vector<int>& terminal_ready = scratch.terminal_ready;
        terminal_ready.clear();
        #endif
        #ifdef JT_bfs_executor
        for (uint s=0; s<queue.size(); s++)
        #else
        while (p_queue.size() || preferred >= 0 || !terminal_ready.empty())
        #endif
        {
            #ifdef JT_bfs_executor
            int op_id = queue[s];
            #else
            int op_id = preferred;
            preferred = -1;
            while (op_id < 0 && !terminal_ready.empty()) {
                int cand = terminal_ready.back();
                terminal_ready.pop_back();
                if (!done[cand]) op_id = cand;
            }
            if (op_id < 0) {
                if (!p_queue.size()) break;
                op_id = p_queue.top().second;
                p_queue.pop();
                if (done[op_id]) continue;
            }
            done[op_id] = 1;
            queue.push_back(op_id);
            for_each_read(op_id, [&](int vi) {
                if (--readers[vi] == 1 && all_vars[vi]->size >= 16384) {
                    for (int c = consumers_begin[vi]; c < consumers_begin[vi + 1]; c++) {
                        int op2_id = father[consumers[c]];
                        if (op2_id == op_id || done[op2_id] || deps[op2_id]) continue;
                        if (is_non_cascading_terminal(op2_id)) {
                            terminal_ready.push_back(op2_id);
                            break;
                        }
                    }
                }
            });
            int64 preferred_size = -1;
            #endif
            for (int i=op_id; i>=0; i=next[i]) {
                for (int k = out_begin[i]; k < out_begin[i + 1]; k++) {
                    int vi = out_var[k];
                    if (vi < 0) continue;
                    for (int c = consumers_begin[vi]; c < consumers_begin[vi + 1]; c++) {
                        int op2 = consumers[c];
                        int op2_id = father[op2];
                        if (op2_id == op_id) continue;
                        deps[op2_id]--;
                        #ifdef JT_bfs_executor
                        if (deps[op2_id] == 0)
                            queue.push_back(op2_id);
                        #else
                        if (deps[op2_id] == 0)
                            p_queue.emplace(-segment_order(op2_id, op2), op2_id);
                        #endif
                    }
                    #ifndef JT_bfs_executor
                    if (readers[vi] == 1) {
                        for (int c = consumers_begin[vi]; c < consumers_begin[vi + 1]; c++) {
                            int op2_id = father[consumers[c]];
                            if (op2_id == op_id || done[op2_id] || deps[op2_id]) continue;
                            if (fusible[op2_id]) {
                                const int64 sz = all_vars[vi]->size;
                                if (sz > preferred_size) {
                                    preferred = op2_id;
                                    preferred_size = sz;
                                }
                            } else if (all_vars[vi]->size >= 16384 && is_non_cascading_terminal(op2_id)) {
                                terminal_ready.push_back(op2_id);
                            }
                            break;
                        }
                    }
                    #endif
                }
            }
        }
        ASSERTop(queue.size(),==,roots.size());
    }

    // == phase 5: order the ops inside each segment ==
    auto& fuse_ops = plan.fuse_ops;
    fuse_ops.reserve(op_num*2);
    auto& range = plan.range;
    range.assign(queue.size(), 0);
    {
        vector<int>& subgraph = scratch.subgraph;
        subgraph.reserve(16);
        vector<int>& sharegraph = scratch.sharegraph;
        sharegraph.reserve(16);
        vector<int>& sharegraph_q = scratch.sharegraph_q;
        sharegraph_q.reserve(16);
        vector<int>& shared_id = refill(scratch.shared_id, op_num, -1);
        vector<uint8_t>& var_has_control_consumer = refill(scratch.var_has_control_consumer, var_num, (uint8_t)0);
        for (int i = 0; i < op_num; ++i)
            for (int k = in_begin[i]; k < in_begin[i + 1]; ++k)
                if (plan.op_inputs[k].second < 0 && in_var[k] >= 0)
                    var_has_control_consumer[in_var[k]] = 1;

        for (uint rid=0; rid<queue.size(); rid++) {
            int root = queue[queue.size()-rid-1];
            auto& queue = subgraph;
            queue.clear();
            sharegraph.clear();
            int total=0;
            for (int i=root; i>=0; i=next[i], total++) {
                for (int k = in_begin[i]; k < in_begin[i + 1]; k++) {
                    int vi = in_var[k];
                    int opid = vi < 0 ? -1 : producer[vi];
                    if (opid < 0) continue;
                    auto fopid = father[opid];
                    if (fopid == root)
                        deps[i]++;
                    else if (plan.op_inputs[k].second >= 0 && shared_id[opid] != root) {
                        auto& vf = var_fused[vi];
                        if (vf == 1)
                            continue;
                        if (vf == 2) vf = 3;
                        deps[opid] = 0;
                        shared_id[opid] = root;
                        sharegraph.push_back(opid);
                    }
                }
                if (deps[i] == 0)
                    queue.push_back(i);
            }
            uint sn = sharegraph.size();
            for (uint i=0; i<sharegraph.size(); i++) {
                int id = sharegraph[i];
                for (int k = in_begin[id]; k < in_begin[id + 1]; k++) {
                    int vi = in_var[k];
                    if (vi < 0 || plan.op_inputs[k].second < 0) continue;
                    if (var_fused[vi] == 1)
                        continue;
                    if (var_has_control_consumer[vi]) {
                        var_fused[vi] = 1;
                        continue;
                    }
                    if (var_fused[vi] == 2) {
                        if (sharegraph.size() - sn < 32)
                            var_fused[vi] = 3;
                        else {
                            var_fused[vi] = 1;
                            continue;
                        }
                    }
                    int opid = producer[vi];
                    if (opid < 0) continue;
                    int& dep = deps[opid];
                    if (shared_id[opid] != root) {
                        shared_id[opid] = root;
                        dep = 1;
                        sharegraph.push_back(opid);
                    } else
                        dep ++;
                }
            }
            sharegraph_q.clear();
            for (uint i=0; i<sn; i++)
                if (deps[sharegraph[i]]==0)
                    sharegraph_q.push_back(sharegraph[i]);
            for (uint i=0; i<sharegraph_q.size(); i++) {
                int id = sharegraph_q[i];
                for (int k = in_begin[id]; k < in_begin[id + 1]; k++) {
                    int vi = in_var[k];
                    if (vi < 0 || plan.op_inputs[k].second < 0) continue;
                    if (var_fused[vi] == 1)
                        continue;
                    int opid = producer[vi];
                    if (opid < 0) continue;
                    int& dep = deps[opid];
                    dep --;
                    if (dep == 0)
                        sharegraph_q.push_back(opid);
                }
            }
            LOGvvvv << "sharegraph_q" << sharegraph_q;
            ASSERTop(sharegraph.size(),==,sharegraph_q.size());
            for (uint s=0; s<queue.size(); s++) {
                int i = queue[s];
                for (int k = out_begin[i]; k < out_begin[i + 1]; k++) {
                    int vi = out_var[k];
                    if (vi < 0) continue;
                    for (int c = consumers_begin[vi]; c < consumers_begin[vi + 1]; c++) {
                        int op2_id = consumers[c];
                        if (father[op2_id] != root) continue;
                        deps[op2_id]--;
                        if (deps[op2_id] == 0)
                            queue.push_back(op2_id);
                    }
                }
            }
            ASSERTop(queue.size(),==,(uint)total);
            LOGvvvv << "topsort internal" << queue;
            for (int i=(int)sharegraph_q.size()-1; i>=0; i--)
                fuse_ops.push_back(sharegraph_q[i]);
            for (uint i=0; i<queue.size(); i++)
                fuse_ops.push_back(queue[i]);
            range[rid] = fuse_ops.size();
        }
    }

    // == Populate and publish immutable CachedExecPlan on admitted miss ==
    if (plan_cache_admit) {
      try {
        auto entry = std::make_shared<CachedExecPlan>();
        entry->key = scratch.key_scratch;
        entry->hash = plan_key_hash;
        entry->quick_hash = plan_quick_hash;
        entry->var_fused = plan.var_fused;
        entry->queue = plan.queue;
        entry->fuse_ops = plan.fuse_ops;
        entry->range = plan.range;

        // Build exact Op::id order permutation for ops using `id` in `Op::order()`.
        auto& id_buf = scratch.id_order_buf;
        id_buf.clear();
        id_buf.reserve(op_num);
        for (int i = 0; i < op_num; ++i) {
            if (!ops[i]->flags.get(NodeFlags::_node_order_low)
                    && !ops[i]->flags.get(NodeFlags::_node_order_high))
                id_buf.emplace_back(ops[i]->id, i);
        }
        std::sort(id_buf.begin(), id_buf.end());
        entry->id_sorted_ops.resize(id_buf.size());
        for (size_t k = 0; k < id_buf.size(); ++k)
            entry->id_sorted_ops[k] = id_buf[k].second;

        for (int i = 0; i < var_num; ++i) {
            if (scratch.pre_force_fuse[i] && !all_vars[i]->flag(VarFlags::_force_fuse))
                entry->clear_force_fuse_vars.push_back(i);
            if (!scratch.pre_fused_before[i] && all_vars[i]->flag(VarFlags::_fused_before))
                entry->set_fused_before_vars.push_back(i);
        }

        populate_cached_release_and_wires(plan, tt, scratch, *entry);
        if (entry->approx_bytes <= kMaxPlanCacheBytes) {
            plan.cached_plan = entry;
            ExecPlanCache::instance().insert(std::move(entry));
        }
      } catch (const std::bad_alloc&) {
        plan.cached_plan.reset();
      }
    }
}

} // jittor
