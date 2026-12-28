// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/fused_op.h"
#include "core/op.h"
#include "utils/cache_index.h"
#include "utils/jit_cache_map.h"

namespace jittor {

JIT_TEST(jit_cache_key_segments) {
    // Include an unaligned start, all tail lengths, binary bytes and a
    // chain of variable-length records like the plan and kernel tables.
    constexpr uint64_t plan_seed = 0x84222325cbf29ce4ULL;
    constexpr uint64_t fused_seed = 0x9e3779b97f4a7c15ULL;
    unsigned char input[33];
    for (size_t i = 0; i < sizeof(input); ++i) input[i] = (i * 67) % 256;
    auto plan = plan_seed, fused = fused_seed;
    for (size_t n = 0; n < sizeof(input); ++n) {
        const auto* data = reinterpret_cast<const char*>(input + 1);
        ASSERTop(jit_cache_map<int>::hash_bytes(data, n), ==,
                 mix_jit_key_bytes(plan_seed, data, n));
        plan = mix_jit_key_bytes(plan, data, n);
        fused = mix_jit_key_bytes(fused, data, n);
    }
    ASSERTop(mix_jit_key_bytes(plan_seed, nullptr, 0), ==, 0x1489ab319dab0833ULL);
    // The original implementation reads whole words in native byte order.
    uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) == 1) {
        ASSERTop(plan, ==, 0x902de34d196bf4cdULL);
        ASSERTop(fused, ==, 0x8ddb0dff7ddabd92ULL);
    }
}

static string short_key(int i) { return string("k") + S(i); }

// Keys of 15 characters or fewer must survive being stored.
//
// This is the case the predecessor got wrong. `string_view_map` kept
// `string_view`s into a `vector<string>` it appended to, and libstdc++ keeps
// the characters of a string that short *inside* the string object -- so every
// reallocation of that vector moved them and freed the block they were in, and
// every key already in the table went stale. Measured on this box before the
// fix: 2017 of these 4096 keys could no longer be found, and the same program
// under `-fsanitize=address` reports heap-use-after-free inside `find` (see
// tests/codegen/test_jit_cache_map_asan.py, which keeps that check running).
//
// Real jit keys are longer than 15 bytes, which is the only reason this never
// showed up in production -- an invariant no code stated and nothing checked.
JIT_TEST(jit_cache_map_short_keys) {
    jit_cache_map<int> table;
    table.capacity = 1u<<20;        // no eviction: this case is about keys
    const int n = 4096;
    for (int i=0; i<n; i++)
        table[short_key(i)] = i;
    ASSERTop(table.size(),==,(size_t)n);
    // Reuse and overwrite whatever was freed along the way, so a stale key
    // reads scrambled bytes rather than bytes that happen to have survived.
    vector<vector<char>> churn;
    for (int i=0; i<64; i++) churn.emplace_back(1<<16, (char)0xa5);
    int missing = 0;
    for (int i=0; i<n; i++) {
        int* found = table.find(short_key(i));
        if (!found || *found != i) missing++;
    }
    ASSERTop(missing,==,0);
}

// The table is bounded, and what it drops is the least recently used entry.
//
// Unbounded was the other half of the defect: a workload whose shapes change
// gets a new key per shape, and none of the three tables had an `erase`, so
// they grew for the life of the process -- along with, for `jit_fused_ops`, one
// `FusedOpContext` per entry that was never freed either.
JIT_TEST(jit_cache_map_is_bounded) {
    jit_cache_map<int> table;
    table.capacity = 8;
    for (int i=0; i<1000; i++) {
        table[short_key(i)] = i;
        ASSERTop(table.size(),<=,(size_t)8);
    }
    ASSERTop(table.size(),==,(size_t)8);
    // Whatever survived is still correct, not just present.
    for (auto& kv : table.entries)
        ASSERTop(short_key(kv.second.value),==,kv.first);
}

JIT_TEST(jit_cache_map_evicts_least_recently_used) {
    jit_cache_map<int> table;
    table.capacity = 4;
    table["a"] = 1;
    table["b"] = 2;
    table["c"] = 3;
    table["d"] = 4;
    // A hit counts as a use, so "a" is now newer than "b".
    ASSERT(table.find("a"));
    table["e"] = 5;
    ASSERTop(table.size(),==,(size_t)4);
    ASSERT(table.find("a"));
    ASSERT(!table.find("b"));
    ASSERT(table.find("c"));
    ASSERT(table.find("d"));
    ASSERT(table.find("e"));
}

// The three real tables are bounded, not just the template.
//
// `jit_cache_map` being capable of a bound proves nothing about `jit_ops`,
// `jit_key_mapper` and `jit_fused_ops`, which is where the growth was; a
// per-table `capacity` left at 0 with `jit_cache_size` set to 0 or a negative
// number would be a silently unbounded table again.
JIT_TEST(jit_cache_tables_are_bounded) {
    ASSERTop(jit_cache_size,>,0);
    ASSERTop(jit_ops.max_entries(),>,(size_t)0);
    ASSERTop(jit_key_mapper.max_entries(),>,(size_t)0);
    ASSERTop(jit_fused_ops.max_entries(),>,(size_t)0);
    ASSERTop(jit_ops.size(),<=,jit_ops.max_entries());
    ASSERTop(jit_key_mapper.size(),<=,jit_key_mapper.max_entries());
    ASSERTop(jit_fused_ops.size(),<=,jit_fused_ops.max_entries());
}

// A key that is not there reads as absent rather than inserting a default.
// The three tables are consulted with `find` on the hot path and the old
// `iter != end()` shape is now `if (auto* x = table.find(k))`; a `find` that
// inserted would turn every miss into an entry.
JIT_TEST(jit_cache_map_find_does_not_insert) {
    jit_cache_map<int> table;
    ASSERT(!table.find("nothing"));
    ASSERTop(table.size(),==,(size_t)0);
    table["something"] = 7;
    ASSERTop(table.size(),==,(size_t)1);
    ASSERTop(*table.find("something"),==,7);
}

JIT_TEST(jit_cache_map_zero_copy_find) {
    jit_cache_map<int> table;
    table.capacity = 16;
    const char buf[] = "prefix_key42_suffix";
    ASSERT(!table.find(buf + 7, 5));
    ASSERT(!table.find("", 0));
    table["key42"] = 42;
    table[""] = 99;
    int* hit = table.find(buf + 7, 5);
    ASSERT(hit && *hit == 42);
    ASSERT(!table.find(buf + 7, 4));
    ASSERT(!table.find(buf + 7, 6));
    int* empty_hit = table.find("", 0);
    ASSERT(empty_hit && *empty_hit == 99);
    // Eviction with zero-copy lookups keeps surviving keys reachable.
    for (int i = 0; i < 64; ++i)
        table[short_key(i)] = i;
    ASSERTop(table.size(),==,(size_t)16);
    for (int i = 48; i < 64; ++i) {
        string k = short_key(i);
        int* p = table.find(k.data(), k.size());
        ASSERT(p && *p == i);
    }
}

JIT_TEST(jit_cache_map_destroys_retired_values_unlocked) {
    struct Probe {
        jit_cache_map<shared_ptr<Probe>>* table;
        int* total_dtors;
        int* locked_dtors;
        int* reentrant_checks;
        Probe(jit_cache_map<shared_ptr<Probe>>* t, int* tot, int* lck, int* rc)
            : table(t), total_dtors(tot), locked_dtors(lck), reentrant_checks(rc) {}
        ~Probe() {
            (*total_dtors)++;
            if (table->lock.test_and_set(std::memory_order_acquire)) {
                (*locked_dtors)++;
                return;
            }
            table->lock.clear(std::memory_order_release);
            // Re-entrant read proves `lock` is genuinely released without deadlock.
            (void)table->size();
            (void)table->contains("probe_missing");
            (*reentrant_checks)++;
        }
    };

    jit_cache_map<shared_ptr<Probe>> table;
    table.capacity = 2;
    int total = 0, locked = 0, reentrant = 0;
    auto make_probe = [&]() {
        return std::make_shared<Probe>(&table, &total, &locked, &reentrant);
    };

    // 1. Overwrite existing key via set().
    table.set("a", make_probe());
    table.set("a", make_probe());
    ASSERTop(total, ==, 1);
    ASSERTop(locked, ==, 0);
    ASSERTop(reentrant, ==, 1);

    // 2. Evict oldest via set() at capacity.
    table.set("b", make_probe());
    table.set("c", make_probe());
    ASSERTop(total, ==, 2);
    ASSERTop(locked, ==, 0);
    ASSERTop(reentrant, ==, 2);

    // 3. Evict oldest via operator[] at capacity.
    table["d"] = make_probe();
    ASSERTop(total, ==, 3);
    ASSERTop(locked, ==, 0);
    ASSERTop(reentrant, ==, 3);

    // 4. find_copy() miss preserves `out`; hit overwrites caller-held last ref unlocked.
    {
        shared_ptr<Probe> out = make_probe();
        const Probe* before_ptr = out.get();
        ASSERT(!table.find_copy("absent_key", out));
        ASSERT(out.get() == before_ptr);
        ASSERT(table.find_copy("d", out));
        ASSERT(out.get() != before_ptr);
    }
    ASSERTop(total, ==, 4);
    ASSERTop(locked, ==, 0);
    ASSERTop(reentrant, ==, 4);

    // 5. Direct evict_down_to() shrinking the table preserves the newest survivor ("f").
    table.capacity = 4;
    table.set("e", make_probe());
    table.set("f", make_probe());
    ASSERTop(table.size(), ==, (size_t)4);
    table.evict_down_to(1);
    ASSERTop(table.size(), ==, (size_t)1);
    ASSERT(table.contains("f"));
    ASSERT(!table.contains("e"));
    ASSERTop(total, ==, 7);
    ASSERTop(locked, ==, 0);
    ASSERTop(reentrant, ==, 7);

    // 6. clear() retiring remaining entries.
    table.clear();
    ASSERTop(table.size(), ==, (size_t)0);
    ASSERTop(total, ==, 8);
    ASSERTop(locked, ==, 0);
    ASSERTop(reentrant, ==, 8);

    // 7. Mutating reentrant destructor (`clear()`) during `operator[]` eviction
    //    must NOT invalidate the reference returned by `operator[]` (P1-1).
    struct MutatingProbe {
        jit_cache_map<shared_ptr<MutatingProbe>>* table;
        int id;
        bool clear_on_dtor;
        MutatingProbe(jit_cache_map<shared_ptr<MutatingProbe>>* t, int i, bool c)
            : table(t), id(i), clear_on_dtor(c) {}
        ~MutatingProbe() {
            if (clear_on_dtor) table->clear();
        }
    };
    {
        jit_cache_map<shared_ptr<MutatingProbe>> mtable;
        mtable.capacity = 1;
        mtable.set("old", std::make_shared<MutatingProbe>(&mtable, 1, true));
        mtable["fresh"] = std::make_shared<MutatingProbe>(&mtable, 2, false);
        ASSERTop(mtable.size(), ==, (size_t)1);
        shared_ptr<MutatingProbe> got;
        ASSERT(mtable.find_copy("fresh", got));
        ASSERT(got && got->id == 2);
    }

    // 8. Evicted destructor mutating caller's key string during `operator[]`
    //    must still insert and index under the original snapshotted key ("fresh").
    struct KeyMutatingProbe {
        string* caller_key;
        int id;
        KeyMutatingProbe(string* k, int i) : caller_key(k), id(i) {}
        ~KeyMutatingProbe() {
            if (caller_key) *caller_key = "changed";
        }
    };
    {
        jit_cache_map<shared_ptr<KeyMutatingProbe>> ktable;
        ktable.capacity = 1;
        string key = "fresh";
        ktable.set("old", std::make_shared<KeyMutatingProbe>(&key, 1));
        ktable[key] = std::make_shared<KeyMutatingProbe>(nullptr, 2);
        ASSERTop(key, ==, string("changed"));
        ASSERTop(ktable.size(), ==, (size_t)1);
        ASSERT(ktable.contains("fresh"));
        ASSERT(!ktable.contains("changed"));
        shared_ptr<KeyMutatingProbe> got;
        ASSERT(ktable.find_copy("fresh", got));
        ASSERT(got && got->id == 2);
    }
}

JIT_TEST(cache_index_wraparound_and_shared_hash) {
    cache_index::Table table;
    auto lookup = [&](uint64_t hash, int32_t idx) {
        return cache_index::find(table, hash, [idx](int32_t i) { return i == idx; });
    };
    ASSERTop(lookup(7, 0), ==, cache_index::kEmpty);
    table.resize(8);
    // The cluster starts at the final bucket. Slot zero holds a key at its
    // ideal position. Deletion must pass over it and shift the colliding keys.
    cache_index::insert(table, 7, 0);
    cache_index::insert(table, 0, 1);
    cache_index::insert(table, 15, 2);
    cache_index::insert(table, 7, 3);
    ASSERTop(lookup(7, 3), ==, 3);
    ASSERTop(lookup(7, 2), ==, cache_index::kEmpty);
    cache_index::erase(table, 7, 0);
    ASSERTop(lookup(7, 0), ==, cache_index::kEmpty);
    ASSERTop(lookup(0, 1), ==, 1);
    ASSERTop(lookup(15, 2), ==, 2);
    cache_index::relocate(table, 7, 3, 0);
    ASSERTop(lookup(7, 0), ==, 0);
    ASSERTop(lookup(7, 3), ==, cache_index::kEmpty);
    cache_index::erase(table, 15, 2);
    cache_index::erase(table, 0, 1);
    ASSERTop(lookup(7, 0), ==, 0);
    cache_index::erase(table, 7, 0);
    for (const auto& slot : table) {
        ASSERTop(slot.idx, ==, cache_index::kEmpty);
        ASSERTop(slot.hash, ==, uint64_t(0));
    }
}

JIT_TEST(cache_index_link_repair_after_compaction) {
    struct Link { int32_t prev = -1, next = -1; };
    vector<Link> nodes(4);
    cache_index::Recency order;
    for (int i = 0; i < 4; ++i) order.push_front(nodes, i);
    order.touch(nodes, 2);
    order.touch(nodes, 2);
    // 2 -> 3 -> 1 -> 0. Move the interior record into the evicted tail.
    auto drop = [&] {
        int32_t victim = order.tail;
        order.unlink(nodes, victim);
        if (static_cast<size_t>(victim) != nodes.size() - 1) {
            nodes[victim] = nodes.back();
            order.link(nodes, victim);
        }
        nodes.pop_back();
    };
    drop();
    ASSERTop(order.head, ==, 2);
    ASSERTop(order.tail, ==, 1);
    ASSERTop(nodes[2].next, ==, 0);
    ASSERTop(nodes[0].prev, ==, 2);
    ASSERTop(nodes[0].next, ==, 1);
    ASSERTop(nodes[1].prev, ==, 0);
    drop();  // The head moves from index 2 to 1.
    ASSERTop(order.head, ==, 1);
    ASSERTop(order.tail, ==, 0);
    ASSERTop(nodes[0].prev, ==, 1);
    drop();
    ASSERTop(order.head, ==, 0);
    ASSERTop(order.tail, ==, 0);
    ASSERTop(nodes[0].prev, ==, -1);
    ASSERTop(nodes[0].next, ==, -1);
    drop();
    ASSERTop(order.head, ==, -1);
    ASSERTop(order.tail, ==, -1);
}

} // jittor
