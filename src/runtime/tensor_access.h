// Copyright (c) 2026 Jittor. All Rights Reserved.
// See LICENSE.txt for license information.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace jittor {

// Only compare contiguous tensors on the same physical device. Independent
// DLPack imports may have unrelated storage tokens and different data pointers
// even when part of one buffer is writable through both imports.
struct TensorAccess {
    uintptr_t begin;
    size_t bytes;
    bool write;

    TensorAccess() = default;
    TensorAccess(const void* ptr, size_t numel, size_t width, bool write)
        : begin(reinterpret_cast<uintptr_t>(ptr)), bytes(0), write(write) {
        constexpr size_t limit = std::numeric_limits<size_t>::max();
        bytes = width && numel > limit / width ? limit : numel * width;
    }
};

// Sort disposable metadata, never the caller's actual operation order.
// Adjacent intervals and any number of overlapping reads are safe.
inline bool has_overlapping_writes(TensorAccess* spans, size_t count) {
    if (!count) return false;
    std::sort(spans, spans + count,
              [](const TensorAccess& a, const TensorAccess& b) { return a.begin < b.begin; });
    uintptr_t end = 0, write_end = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& s = spans[i];
        if (!s.bytes) continue;
        if (s.begin < (s.write ? end : write_end)) return true;
        if (!s.begin || s.bytes > std::numeric_limits<uintptr_t>::max() - s.begin) return true;
        end = std::max(end, s.begin + s.bytes);
        if (s.write) write_end = end;
    }
    return false;
}

} // namespace jittor
