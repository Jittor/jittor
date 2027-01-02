// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <atomic>
#include <cstring>
#include <new>
#include <tuple>
#include "core/common.h"
#include "runtime/traversal_epoch.h"
#include "runtime/backend.h"
#include "runtime/node_index.h"
#include "type/nano_vector.h"

namespace jittor {

struct VarPtrBatch;
struct CachedSegmentKernel;

EXTERN_LIB std::atomic<int> exec_plan_cache_enable;
EXTERN_LIB std::atomic<int> exec_plan_cache_size;
EXTERN_LIB std::atomic<int> fused_kernel_cache_size;

// Exact, pointer-free structural signature of a planned batch (Phases 3-5 +
// hold release schedule). Stores ONLY pure value descriptors and dense integer
// indices -- ZERO Var*/Op*/Node*/VarHolder* or device pointers.
struct PlanHeader {
    uint32_t op_num = 0;
    uint32_t var_num = 0;
    uint32_t start_var_num = 0;
    uint32_t op_inputs_size = 0;
    uint32_t op_outputs_size = 0;
    uint32_t consumers_size = 0;
    uint32_t sibling_edges_size = 0;
    int32_t fuse_op_limit = 0;
    int32_t fuse_scalar_chains = 0;
    int32_t fuse_tiny_op_limit = 0;
    int32_t fuse_op_hard_limit = 0;
    int32_t fuse_into_reduce = 0;
    int32_t fuse_reduce_epilogue = 0;
    uint8_t backend = 0;
    uint8_t uniform_backend = 1;
    uint16_t pad = 0;

    bool operator==(const PlanHeader& o) const noexcept {
        return std::memcmp(this, &o, sizeof(PlanHeader)) == 0;
    }
};

struct PlanOpDesc {
    uint8_t op_type = 0;
    uint8_t float32_precision = 0;
    uint8_t op_backend = 0;
    // bit0: order_low, bit1: order_high, bit2: is_optimizer_seg, bit3: op_scalar,
    // bit4: inputs_empty, bit5: inputs_gt_2, bit6: two_in_bcast_prod, bit7: outputs_eq_1
    uint8_t flags = 0;
    int8_t op_scalar_rank = -1;
    uint8_t pad0 = 0;
    uint16_t in_count = 0;
    uint32_t reduce_mask = 0;
    uint16_t out_count = 0;
    uint16_t pad = 0;
};

struct PlanVarDesc {
    int32_t producer_op_idx = -1;
    // bit0: is_half, bit1: is_bool, bit2: stop_fuse, bit3: out_hint,
    // bit4: force_fuse, bit5: is_kept, bit6: has_holder, bit7: fused_before,
    // bit8: needed_by_bwd_active, bit9: outputs_ge_16, bit10: has_ext_data_cons,
    // bit11: has_int_ctrl_cons, bit12: is_number_const, bit13: terminal_size_ge_16k,
    // bit14: num_eq_0, bit15: num_le_1
    uint16_t flags = 0;
    uint8_t pad0 = 0;
    uint8_t rank = 0;
    // Local shape equality class within a reduce-feeding {element,broadcast}
    // component (only when fuse_into_reduce != 0; 0 otherwise).
    uint16_t shape_class = 0;
    uint16_t consumers_count = 0;
    uint16_t producer_out_slot = 0;
    // bit0: force_fuse_cleared_by_shape_mismatch
    uint16_t flags2 = 0;
};

struct PlanSiblingEdge {
    uint32_t op_i = 0;
    uint32_t other_id = 0;
    uint32_t var_props = 0;
};

struct ExecPlanKey {
    PlanHeader hdr;
    vector<PlanOpDesc> ops;
    vector<PlanVarDesc> vars;
    // Non-negative: (in_var_idx << 1) | is_control
    // Strictly negative: -((ext_var_canonical_id << 1) | is_control) - 1
    vector<int32_t> op_in_edges;
    vector<int32_t> op_out_edges;
    vector<uint32_t> consumers_edges;
    vector<PlanSiblingEdge> sibling_edges;

    bool operator==(const ExecPlanKey& o) const noexcept {
        if (!(hdr == o.hdr)) return false;
        if (ops.size() != o.ops.size()
                || vars.size() != o.vars.size()
                || op_in_edges.size() != o.op_in_edges.size()
                || op_out_edges.size() != o.op_out_edges.size()
                || consumers_edges.size() != o.consumers_edges.size()
                || sibling_edges.size() != o.sibling_edges.size())
            return false;
        if (!ops.empty() && std::memcmp(ops.data(), o.ops.data(), ops.size() * sizeof(PlanOpDesc)) != 0)
            return false;
        if (!vars.empty() && std::memcmp(vars.data(), o.vars.data(), vars.size() * sizeof(PlanVarDesc)) != 0)
            return false;
        if (!op_in_edges.empty() && std::memcmp(op_in_edges.data(), o.op_in_edges.data(), op_in_edges.size() * sizeof(int32_t)) != 0)
            return false;
        if (!op_out_edges.empty() && std::memcmp(op_out_edges.data(), o.op_out_edges.data(), op_out_edges.size() * sizeof(int32_t)) != 0)
            return false;
        if (!consumers_edges.empty() && std::memcmp(consumers_edges.data(), o.consumers_edges.data(), consumers_edges.size() * sizeof(uint32_t)) != 0)
            return false;
        if (!sibling_edges.empty() && std::memcmp(sibling_edges.data(), o.sibling_edges.data(), sibling_edges.size() * sizeof(PlanSiblingEdge)) != 0)
            return false;
        return true;
    }

    static inline size_t vec_bytes(size_t cap, size_t elem_sz) noexcept {
        return cap ? (cap * elem_sz + 32u) : 0u;
    }

    size_t approx_bytes() const noexcept {
        return sizeof(ExecPlanKey)
            + vec_bytes(ops.capacity(), sizeof(PlanOpDesc))
            + vec_bytes(vars.capacity(), sizeof(PlanVarDesc))
            + vec_bytes(op_in_edges.capacity(), sizeof(int32_t))
            + vec_bytes(op_out_edges.capacity(), sizeof(int32_t))
            + vec_bytes(consumers_edges.capacity(), sizeof(uint32_t))
            + vec_bytes(sibling_edges.capacity(), sizeof(PlanSiblingEdge));
    }
};

struct SegmentVarRef {
    uint32_t edge_idx = 0; // flat index into plan.op_inputs (from_input=1) or plan.op_outputs (0)
    uint8_t from_input = 0;
    uint8_t var_type = 0;  // 0: input, 1: intermediate, 2: output
};

// Pure-index wiring template for one segment of a cached execution plan.
// Allows `FusedOp::load_from_wire` to populate `ops`, `vars`, `_inputs`, and
// `_outputs` in O(segment_size) with ZERO NodeIndex hash tables and ZERO edge
// construction on kernel cache hits.
struct CachedSegmentWire {
    bool is_fused_segment = false;
    int ll = 0;
    int rr = 0;
    vector<SegmentVarRef> vars_plan;
    vector<uint32_t> input_edge_indices;
    vector<uint32_t> output_edge_indices;
    vector<uint32_t> all_out_edge_indices;
    vector<std::tuple<uint,uint,uint,uint>> edges_plan;
};

// Immutable cached output of Phases 3-5 + hold-release schedule + per-segment
// wiring templates. Holds ZERO Var*/Op*/Node*/VarHolder* or device pointers.
struct CachedExecPlan {
    ExecPlanKey key;
    uint64_t hash = 0;
    uint64_t quick_hash = 0;
    size_t approx_bytes = 0;

    vector<int> var_fused;
    vector<int> queue;
    vector<int> fuse_ops;
    vector<int> range;

    // Flattened CSR of `release_after[0 .. queue.size()-1]`
    vector<int> release_after_flat;
    vector<int> release_after_begin;

    // Exact Phase 4 ordering verification predicate:
    vector<int> id_sorted_ops;

    // Exact count_fuse flag side-effect replay lists:
    vector<int> clear_force_fuse_vars;
    vector<int> set_fused_before_vars;

    // Immutable per-segment wiring templates (indexed by rid):
    vector<CachedSegmentWire> seg_wires;

    // Per-segment inline cached kernel handles (immutable CachedSegmentKernel
    // holding only weak_ptr<FusedOpContext>, zero extra VRAM/lifetime).
    mutable std::atomic_flag seg_kernel_lock = ATOMIC_FLAG_INIT;
    vector<shared_ptr<const CachedSegmentKernel>> seg_kernels;
    vector<size_t> seg_kernel_bytes;

    shared_ptr<const CachedSegmentKernel> load_seg_kernel(size_t rid) const noexcept {
        if (rid >= seg_kernels.size()) return nullptr;
        while (seg_kernel_lock.test_and_set(std::memory_order_acquire)) {}
        shared_ptr<const CachedSegmentKernel> res = seg_kernels[rid];
        seg_kernel_lock.clear(std::memory_order_release);
        return res;
    }

    // Swaps slot `rid` under `seg_kernel_lock` and returns {old_bytes, new_bytes}
    // so callers update ExecPlanCache byte accounting AFTER releasing the spinlock.
    pair<size_t, size_t> swap_seg_kernel(
            size_t rid, shared_ptr<const CachedSegmentKernel> sk, size_t new_bytes) noexcept {
        if (rid >= seg_kernels.size() || rid >= seg_kernel_bytes.size()) return {0, 0};
        while (seg_kernel_lock.test_and_set(std::memory_order_acquire)) {}
        size_t old_bytes = seg_kernel_bytes[rid];
        seg_kernels[rid] = std::move(sk);
        seg_kernel_bytes[rid] = new_bytes;
        seg_kernel_lock.clear(std::memory_order_release);
        return {old_bytes, new_bytes};
    }
};

// Working storage of `build_exec_plan`, `count_fuse` and the hold schedule:
// nothing in it is read once the plan is built. It lives in the plan so that
// a plan reused for the next batch (see `ExecPlan::clear`) plans it without
// allocating, until a batch outgrows the largest one so far. Planning a batch
// of one operator -- every `item()`, every mask's `nonzero` -- otherwise
// allocated and freed some forty vectors.
struct PlanScratch {
    vector<Node*> bfs_q;
    vector<Var*> new_planning_vars;
    NodeIndex planning_held;
    vector<int> roots, next, deps;
    vector<int> in_var, producer, out_var, consumers_begin, consumers;
    vector<int> readers, read_by;
    vector<char> done, fusible;
    vector<pair<int64,int64>> ready;
    vector<int> terminal_ready;
    vector<int> subgraph, sharegraph, sharegraph_q, shared_id;
    vector<uint8_t> var_has_control_consumer;
    // count_fuse
    vector<int> father, fuse_level, fuse_queue, unvisited_consumers, group_size;
    vector<BackendId> op_backend;
    vector<char> op_scalar;
    vector<int8_t> op_scalar_rank, op_tiny_numel;
    vector<char> forced_material, half_union, bounded;
    vector<int> gm_head, gm_tail, gm_next;
    vector<int> fuser_seen, fuser_stack, fuser_component, fuser_topo;
    vector<int> fuser_fwd_groups, fuser_bwd_groups, fuser_merged_vals;
    vector<char> fuser_tree;
    vector<int> fuser_tree_sinks;
    vector<pair<int, Var*>> fuser_children;
    // schedule_hold_release
    vector<int> last_use;
    // Compact external-var canonical ID mapper: inline stack-sized scan for
    // <= 16 external inputs (zero hash, zero memset), open-addressing table
    // with touched-slot-only clearing for > 16 inputs (zero full-table memset,
    // zero retained Node* pointers past planning).
    struct FastExtVarMap {
        static constexpr size_t kSmallCap = 16;
        struct Slot {
            Node* key = nullptr;
            int32_t value = 0;
        };
        Node* small_keys[kSmallCap] = {};
        uint32_t small_count = 0;
        bool spilled = false;
        vector<Slot> slots;
        vector<uint32_t> touched;
        size_t mask = 0;
        size_t limit = 0;

        inline void begin() noexcept {
            small_count = 0;
            spilled = false;
        }
        inline void grow_spilled() {
            const size_t new_cap = slots.size() ? slots.size() * 2 : 64;
            const size_t new_limit = (new_cap / 4) * 3;
            vector<Slot> next_slots(new_cap, Slot{nullptr, 0});
            const size_t new_mask = new_cap - 1;
            vector<uint32_t> next_touched;
            next_touched.reserve(new_limit);
            // All allocations succeeded above; relocation below is noexcept.
            for (uint32_t pos : touched) {
                Slot s = slots[pos];
                slots[pos] = Slot{nullptr, 0};
                size_t p = ((((size_t)s.key) >> 4) * (size_t)0x9E3779B97F4A7C15ull) & new_mask;
                while (next_slots[p].key != nullptr) p = (p + 1) & new_mask;
                next_slots[p] = s;
                next_touched.push_back((uint32_t)p);
            }
            slots.swap(next_slots);
            touched.swap(next_touched);
            mask = new_mask;
            limit = new_limit;
        }
        inline void spill() {
            if (slots.size() < 64) slots.assign(64, Slot{nullptr, 0});
            mask = slots.size() - 1;
            limit = (slots.size() / 4) * 3;
            // Reserve the table's full load limit once BEFORE publishing any
            // slot so migration and subsequent inserts up to `limit` do not
            // reallocate or leave untracked keys on bad_alloc.
            touched.clear();
            if (touched.capacity() < limit) touched.reserve(limit);
            for (uint32_t i = 0; i < small_count; ++i) {
                Node* node = small_keys[i];
                size_t p = ((((size_t)node) >> 4) * (size_t)0x9E3779B97F4A7C15ull) & mask;
                while (slots[p].key != nullptr) p = (p + 1) & mask;
                touched.push_back((uint32_t)p);
                slots[p].key = node;
                slots[p].value = (int32_t)i;
                small_keys[i] = nullptr;
            }
            small_count = 0;
            spilled = true;
        }
        inline pair<int32_t, bool> try_emplace(Node* node, int32_t new_val) {
            if (!spilled) {
                for (uint32_t i = 0; i < small_count; ++i) {
                    if (small_keys[i] == node) return {(int32_t)i, false};
                }
                if (small_count < kSmallCap) {
                    small_keys[small_count++] = node;
                    return {new_val, true};
                }
                spill();
            }
            if (PREDICT_BRANCH_NOT_TAKEN(touched.size() >= limit)) grow_spilled();
            size_t p = ((((size_t)node) >> 4) * (size_t)0x9E3779B97F4A7C15ull) & mask;
            while (slots[p].key != nullptr) {
                if (slots[p].key == node) return {slots[p].value, false};
                p = (p + 1) & mask;
            }
            // Record the touched slot BEFORE publishing `node` so a bad_alloc
            // can never leave an untracked pointer in `slots`, while preserving
            // std::vector's amortized O(1) geometric growth.
            touched.push_back((uint32_t)p);
            slots[p].key = node;
            slots[p].value = new_val;
            return {new_val, true};
        }
        inline void finish(size_t max_slots = 8192) noexcept {
            // Always wipe any populated inline keys regardless of `spilled`.
            for (uint32_t i = 0; i < small_count; ++i) small_keys[i] = nullptr;
            small_count = 0;
            if (!spilled && touched.empty()) return;
            if (slots.size() > max_slots) {
                vector<Slot>().swap(slots);
                vector<uint32_t>().swap(touched);
                mask = 0;
                limit = 0;
            } else {
                for (uint32_t pos : touched) slots[pos] = Slot{nullptr, 0};
                touched.clear();
            }
            spilled = false;
        }
    };

    // ExecPlanCache scratch (reused across batches, never retains Node* past planning)
    ExecPlanKey key_scratch;
    FastExtVarMap ext_var_map;
    vector<NanoVector> shape_classes;
    vector<pair<uint32_t, Var*>> tiny_sib_edges;
    vector<uint8_t> pre_force_fuse;
    vector<uint8_t> pre_fused_before;
    vector<pair<int64, int>> id_order_buf;
    NodeIndex wire_op_index;
    NodeIndex wire_var_index;
};

// What the Planner hands the Runner: one batch, already cut into fused
// segments and ordered. Everything here is *indices into `ops`*, never
// pointers into the graph beyond `ops`/`all_vars` themselves, so the plan can
// be read without walking the graph a second time.
//
// The plan is a value. Building it reads the graph and writes only the batch
// numbering (`Node::batch_index` under `stamp`); it allocates nothing on the
// device, runs no kernel, and moves no memory. Everything that does is the
// Runner's job. That split is what lets `run_sync` be read as two halves and
// is the precondition for reusing a plan across steps.
struct ExecPlan {
    BackendId backend = BackendId::Cpu;
    // The batch's claim on `Node::tflag`, and the stamp every index below is
    // relative to: `Node::batch_index_at(stamp)` is only answerable while this
    // epoch is alive. Compilation is its last reader, so the Runner releases
    // it before executing -- executing can destroy nodes of this batch, and a
    // node must not be destroyed while an epoch still has it marked.
    // Inline C++14 optional storage for TraversalEpoch: eliminates per-batch
    // heap allocation while preserving `epoch->...` and `epoch.reset()`.
    struct InlineTraversalEpoch {
        alignas(TraversalEpoch) unsigned char storage[sizeof(TraversalEpoch)];
        bool active = false;

        InlineTraversalEpoch() noexcept = default;
        ~InlineTraversalEpoch() noexcept { reset(); }
        InlineTraversalEpoch(const InlineTraversalEpoch&) = delete;
        InlineTraversalEpoch& operator=(const InlineTraversalEpoch&) = delete;

        inline void emplace(const char* name) {
            reset();
            new (static_cast<void*>(storage)) TraversalEpoch(name);
            active = true;
        }
        inline void reset() noexcept {
            if (active) {
                active = false;
                reinterpret_cast<TraversalEpoch*>(storage)->~TraversalEpoch();
            }
        }
        inline TraversalEpoch* operator->() noexcept {
            return reinterpret_cast<TraversalEpoch*>(storage);
        }
        inline const TraversalEpoch* operator->() const noexcept {
            return reinterpret_cast<const TraversalEpoch*>(storage);
        }
        inline explicit operator bool() const noexcept { return active; }
    } epoch;
    int64 stamp = 0;

    // The batch, split by kind and numbered: `ops[i]->batch_index_at(stamp)`
    // is `i`, likewise for `all_vars`.
    vector<Op*> ops;
    vector<Var*> all_vars;
    // The edges the batch was collected from, recorded *then*.
    //
    // Indexed by an op's batch index, flattened: op `i`'s outputs are
    // `op_outputs[op_outputs_begin[i] .. op_outputs_begin[i+1])`.
    vector<Var*> op_outputs;
    vector<int> op_outputs_begin;
    // Same, per op: its input vars and the argument position each occupies on
    // the producing side (`output_t::index`), which is what separates a real
    // data edge from a control dependency (see `reverse().index < 0`).
    vector<pair<Var*, int>> op_inputs;
    vector<int> op_inputs_begin;
    // For every var the BFS touched, by its batch index (like `all_vars`), the
    // op that produces it and the slot it occupies in that op's output list.
    vector<pair<Op*, int>> var_producer;
    // Backward liveness `Executor::run_sync` contributes to every var above,
    // for the batch's duration.
    int batch_hold_per_var = 0;
    // The hold itself, and when each part of it may go.
    VarPtrBatch* batch_hold = nullptr;
    vector<vector<int>> release_after;
    vector<int64> release_bytes;
    int op_num = 0;
    int start_var_num = 0;

    // Per var (indexed like `all_vars`), whether it may stay inside a kernel:
    //   0 can be fused   1 cannot be fused
    //   2 weak shared    3 strong shared
    vector<int> var_fused;

    // The fused segments, identified by their union-find root, in execution order.
    vector<int> queue;
    vector<int> fuse_ops;
    vector<int> range;

    // Optional immutable cached plan matched or populated for this batch.
    // Always cleared in `ExecPlan::clear()` before recycling `BatchState`.
    shared_ptr<CachedExecPlan> cached_plan;

    PlanScratch scratch;

    // Empty the plan for another batch, keeping the storage of every vector.
    void clear();
};

// Planner: graph -> plan.
void build_exec_plan(vector<Var*>& vars, bool weak_sync, ExecPlan& plan);
void build_exec_plan(vector<Var*>& vars, bool weak_sync, ExecPlan& plan,
                     VarPtrBatch& planning_hold, bool static_inputs = true);

void mark_failed_batch(const ExecPlan& plan);

// Internal diagnostic counters & cache reset for tests/benchmarks.
// Returns: [plan_hits, plan_misses, plan_bypasses, plan_entries, plan_bytes,
//           seg_wire_hits, seg_kernel_inline_hits, seg_kernel_table_hits,
//           seg_kernel_misses, seg_kernel_entries, code_fast_skips]
// @pyjt(_exec_plan_cache_stats)
vector<int64> exec_plan_cache_stats();

// Hits, misses, bypasses for multi-op batches. Reset with the plan cache.
// @pyjt(_micro_graph_cache_stats)
vector<int64> micro_graph_cache_stats();

// @pyjt(_exec_plan_cache_clear)
void exec_plan_cache_clear();

// @pyjt(_exec_plan_cache_set_config)
void exec_plan_cache_set_config(int enable, int plan_cap = 512, int kernel_cap = 2048);

// Internal counter hooks used by fused_op.cc / exec_runner.cc / parallel_compiler.cc
void exec_plan_cache_note_seg_wire_hit() noexcept;
void exec_plan_cache_note_seg_kernel_inline_hit() noexcept;
void exec_plan_cache_note_seg_kernel_table_hit() noexcept;
void exec_plan_cache_note_seg_kernel_miss() noexcept;
void exec_plan_cache_note_code_fast_skip() noexcept;
int64 exec_plan_cache_direct_hits() noexcept;
void exec_plan_cache_account_inline_kernel_bytes(
    const CachedExecPlan* plan, size_t old_bytes, size_t new_bytes);
size_t fused_kernel_cache_entry_count() noexcept;
void fused_kernel_cache_clear();
void fused_kernel_cache_trim();

} // jittor
