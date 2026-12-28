// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace jittor {
namespace cache_index {

// Shared by the JIT product, execution plan and fused kernel caches. Callers
// hold their own lock and own the keys, values and admission policy. A table
// indexes a dense vector of entries. Its size is zero or a power of two,
// and callers grow it before the load exceeds one half.
constexpr int32_t kEmpty = -1;
struct Bucket {
    uint64_t hash = 0;
    int32_t idx = kEmpty;
};
using Table = std::vector<Bucket>;

template <class Match>
inline int32_t find(const Table& table, uint64_t hash, Match matches) noexcept {
    if (table.empty()) return kEmpty;
    const size_t mask = table.size() - 1;
    size_t pos = hash & mask;
    while (table[pos].idx != kEmpty) {
        const auto& b = table[pos];
        if (b.hash == hash && matches(b.idx)) return b.idx;
        pos = (pos + 1) & mask;
    }
    return kEmpty;
}

inline void insert(Table& table, uint64_t hash, int32_t idx) noexcept {
    const size_t mask = table.size() - 1;
    size_t pos = hash & mask;
    while (table[pos].idx != kEmpty) pos = (pos + 1) & mask;
    table[pos] = {hash, idx};
}

// The entry must already be resident. A plan's quick hash may identify
// many distinct plans, so only the entry index disambiguates the bucket.
inline size_t position(const Table& table, uint64_t hash, int32_t idx) noexcept {
    const size_t mask = table.size() - 1;
    size_t pos = hash & mask;
    while (table[pos].idx != idx) {
        assert(table[pos].idx != kEmpty);
        pos = (pos + 1) & mask;
    }
    return pos;
}

inline void relocate(Table& table, uint64_t hash, int32_t from, int32_t to) noexcept {
    table[position(table, hash, from)].idx = to;
}

inline void erase(Table& table, uint64_t hash, int32_t idx) noexcept {
    const size_t mask = table.size() - 1;
    size_t hole = position(table, hash, idx);
    for (size_t cur = (hole + 1) & mask; table[cur].idx != kEmpty; cur = (cur + 1) & mask) {
        // Shift only if the hole lies on this key's circular probe path.
        const size_t ideal = table[cur].hash & mask;
        if (((hole - ideal) & mask) < ((cur - ideal) & mask)) {
            table[hole] = table[cur];
            hole = cur;
        }
    }
    table[hole] = {};
}

// Plan and fused caches store links alongside the value to avoid separate
// allocations. The product cache uses timestamps and needs only the table.
struct Recency {
    int32_t head = kEmpty;
    int32_t tail = kEmpty;

    template <class Entries>
    void unlink(Entries& entries, int32_t i) noexcept {
        auto& e = entries[i];
        if (e.prev >= 0) entries[e.prev].next = e.next; else head = e.next;
        if (e.next >= 0) entries[e.next].prev = e.prev; else tail = e.prev;
        e.prev = e.next = kEmpty;
    }

    // Reconnect a record after moving the vector's last entry to a vacant slot.
    template <class Entries>
    void link(Entries& entries, int32_t i) noexcept {
        const auto& e = entries[i];
        if (e.prev >= 0) entries[e.prev].next = i; else head = i;
        if (e.next >= 0) entries[e.next].prev = i; else tail = i;
    }

    template <class Entries>
    void push_front(Entries& entries, int32_t i) noexcept {
        entries[i].prev = kEmpty;
        entries[i].next = head;
        link(entries, i);
    }

    template <class Entries>
    void touch(Entries& entries, int32_t i) noexcept {
        if (i == head) return;
        unlink(entries, i);
        push_front(entries, i);
    }
};

} // namespace cache_index
} // namespace jittor
