// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Shared inplace-writability and share-ring validation helpers for CUDA eager
// optimizer and gradient-clipping dispatchers.
#pragma once

#include "bindings/pyjt/fast/py_fast_internal.h"
#include <algorithm>
#include <cstdint>

namespace jittor {
namespace cuda_optim_eager_detail {

inline bool holder_views_are_physical(VarHolder* h) noexcept {
    if (!PREDICT_BRANCH_NOT_TAKEN(h->view || h->views)) return true;
    if (h->view && !h->storage_view_is_physical()) return false;
    VarHolder* base = (h->view && h->view->base) ? h->view->base : h;
    for (auto* record = base->views; record; record = record->next) {
        if (!record->owner->storage_view_is_physical()) return false;
    }
    return true;
}

inline bool is_pure_view_op_optim(Op* op) {
    if (!op) return false;
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    return op->is_op(op_ids::getitem())
        || (has_op("reshape") && op->is_op(reshape_id))
        || (has_op("clone") && op->is_op(clone_id));
}

inline bool finished_view_op_blocks_inplace_write(Op* op, int depth = 0) {
    if (depth > 8 || !op || !op->is_finished() || !is_pure_view_op_optim(op))
        return true;
    for (Var* ov : op->outputs()) {
        if (!ov) continue;
        if (!ov->is_finished() || ov->capture_owners || ov->flag(VarFlags::_kept))
            return true;
        if (!ov->mem_ptr && (ov->holder || ov->flag(VarFlags::_needed_by_backward)))
            return true;
        for (Op* next_op : ov->_outputs) {
            if (finished_view_op_blocks_inplace_write(next_op, depth + 1))
                return true;
        }
    }
    return false;
}

inline bool var_outputs_block_inplace_write(Var* v) {
    for (Op* out_op : v->_outputs) {
        if (finished_view_op_blocks_inplace_write(out_op))
            return true;
    }
    return false;
}

inline bool var_input_blocks_inplace_write(Var* v) {
    if (!v->input() || v->input()->saved_storage_versions.empty()) return false;
    return !(v->is_finished() && v->mem_ptr
             && v->input()->is_finished() && is_pure_view_op_optim(v->input()));
}

inline bool check_var_self_writable_fast(Var* v) {
    if (PREDICT_BRANCH_NOT_TAKEN(v->capture_owners != 0)) return false;
    if (PREDICT_BRANCH_NOT_TAKEN(!v->_outputs.empty())) {
        if (var_outputs_block_inplace_write(v)) return false;
    }
    if (PREDICT_BRANCH_NOT_TAKEN(v->input() != nullptr)) {
        if (var_input_blocks_inplace_write(v)) return false;
    }
    return true;
}

struct CudaWritableShareTarget {
    Allocator* allocator;
    size_t allocation;
    Var* var;
    uintptr_t lo;
    uintptr_t hi;
};

// Group shared writable targets by `(allocator, allocation)` and traverse each
// share ring at most ONCE (O(N log N) total instead of O(N^2) per-target ring
// walks), while pre-collecting overlapping peer StorageVersions so post-kernel
// invalidation performs zero additional mutex locks or ring walks.
inline bool validate_and_collect_cuda_share_rings(
        vector<CudaWritableShareTarget>& shared_targets,
        vector<Var*>& written_vars,
        vector<StorageVersionPtr>& peers_to_invalidate) {
    if (!PREDICT_BRANCH_NOT_TAKEN(!shared_targets.empty())) return true;
    std::sort(shared_targets.begin(), shared_targets.end(),
              [](const CudaWritableShareTarget& a, const CudaWritableShareTarget& b) {
                  if (a.allocator != b.allocator) return a.allocator < b.allocator;
                  if (a.allocation != b.allocation) return a.allocation < b.allocation;
                  return a.lo < b.lo;
              });
    vector<Var*> group_vars;
    vector<const void*> group_vers;
    vector<Var*> visited_targets;
    size_t idx = 0;
    const size_t total = shared_targets.size();
    while (idx < total) {
        Allocator* const alloc = shared_targets[idx].allocator;
        const size_t allocation = shared_targets[idx].allocation;
        size_t end = idx + 1;
        while (end < total
                && shared_targets[end].allocator == alloc
                && shared_targets[end].allocation == allocation) {
            ++end;
        }
        // Reject overlapping writable targets within the same allocation.
        for (size_t k = idx + 1; k < end; ++k) {
            if (shared_targets[k - 1].hi > shared_targets[k].lo) return false;
        }
        const size_t gsize = end - idx;
        group_vars.clear();
        group_vers.clear();
        group_vars.reserve(gsize);
        group_vers.reserve(gsize);
        for (size_t k = idx; k < end; ++k) {
            Var* tv = shared_targets[k].var;
            group_vars.push_back(tv);
            auto tver = tv->peek_storage_version();
            if (tver) group_vers.push_back(tver.get());
        }
        std::sort(group_vars.begin(), group_vars.end());
        std::sort(group_vers.begin(), group_vers.end());

        std::lock_guard<std::mutex> guard(share_ring_mutex());
        visited_targets.clear();
        for (size_t k = idx; k < end; ++k) {
            Var* start = shared_targets[k].var;
            if (!start->share_next) continue;
            if (!visited_targets.empty()
                    && std::binary_search(visited_targets.begin(), visited_targets.end(), start))
                continue;
            bool saw_other_target = false;
            for (Var* m = start->share_next; m != start; m = m->share_next) {
                if (std::binary_search(group_vars.begin(), group_vars.end(), m)) {
                    visited_targets.push_back(m);
                    saw_other_target = true;
                    continue;
                }
                if (!m->mem_ptr || m->allocator != alloc || m->allocation != allocation)
                    continue;
                const uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
                const size_t m_span = static_cast<size_t>(m->storage_span_bytes());
                const uintptr_t m_hi = m_lo + m_span;
                bool overlaps = (m_span == 0);
                if (!overlaps) {
                    auto it = std::lower_bound(
                        shared_targets.begin() + static_cast<ptrdiff_t>(idx),
                        shared_targets.begin() + static_cast<ptrdiff_t>(end),
                        m_lo,
                        [](const CudaWritableShareTarget& s, uintptr_t x) { return s.hi <= x; });
                    overlaps = (it != shared_targets.begin() + static_cast<ptrdiff_t>(end)
                                && it->lo < m_hi);
                }
                if (!overlaps) continue;
                if (!check_var_self_writable_fast(m)) return false;
                written_vars.push_back(m);
                auto peer = m->peek_storage_version();
                if (peer && !std::binary_search(group_vers.begin(), group_vers.end(), peer.get())) {
                    peers_to_invalidate.push_back(std::move(peer));
                }
            }
            if (saw_other_target && visited_targets.size() + 1 >= gsize) {
                break;
            }
            if (saw_other_target) {
                std::sort(visited_targets.begin(), visited_targets.end());
            }
        }
        idx = end;
    }
    return true;
}

inline void invalidate_collected_peer_versions(
        const vector<StorageVersionPtr>& peers_to_invalidate) noexcept {
    for (const auto& peer : peers_to_invalidate) {
        if (peer) peer->externally_visible.store(true, std::memory_order_relaxed);
    }
}

} // namespace cuda_optim_eager_detail
} // namespace jittor
