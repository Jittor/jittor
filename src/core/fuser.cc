// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers:
//     Guowei Yang <471184555@qq.com>
//     Dun Liang <randonlang@gmail.com>.
//
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <memory>
#include "core/fuser.h"
#include "core/var.h"
#include "core/op.h"
#include "mem/allocator.h"
#include "core/graph.h"
#include "core/fused_op.h"
#include "runtime/graph_capture.h"
#include "ops/reduce_op.h"
#include "ops/unary_op.h"
#include "ops/op_register.h"
#include <unordered_map>
#include <algorithm>

namespace jittor {

DECLARE_FLAG(int, keep_graph);

// Operators one fused kernel may hold, for a chain of half-precision vars.
//
// Measured on the MiniMax-H3 video VAE decode under `autocast(float16)`, which
// is the graph that made the question worth asking (section 47 of
// docs/results/2026-09-14-vllm-omni-h3-enablement.md). Unbounded, that decode
// builds kernels of up to 361 operators and takes 15.97 s; the same decode in
// float32 caps itself at 17 operators and takes 8.32 s. The bound, by value:
//
//   limit    0     128    64     32     24     16     8
//   decode   15.97 12.53  10.67  9.65   9.21   8.87   8.62
//
// 16 is the default because it takes 93% of the regression and costs nothing
// measurable anywhere else. Going further is available and is not free: at 8
// the float32 arm of the same decode drifts 8.32 -> 8.42.
//
// The bound applies to half-precision chains only, and that restriction is the
// reason it is free. Applied to every dtype it costs 8.1% on a 40-operator
// float32 elementwise chain (3.649 -> 3.944 ms) and 1.8% on a convolutional
// training step, for no benefit -- a float32 chain stops itself, because the
// casts that break it are there. Under `autocast` the chain is uniformly half
// precision and nothing breaks it. 0 is unbounded, the behaviour before this.
DEFINE_FLAG(int, fuse_op_limit, 16,
    "Operators one fused kernel may hold when the vars between them are half "
    "precision. Fusing a long elementwise chain into one kernel saves memory "
    "traffic; a very wide one has to keep every live intermediate in registers, "
    "and under autocast nothing breaks the chain. 0 is unbounded.");

// A chain of one-element ops -- a circuit gate's angle: p[k] -> cast -> /2 ->
// cos, sin -- ran as one kernel per op, each ~7 us of launch for one flop
// (400 gates: 3,200 forward kernels). Such edges may fuse when every var on
// both sides is one element of the same rank; a broadcast of the result still
// reads it from memory (fusing into one mixes ranks the codegen cannot index).
// Readers of one tiny var (a gate's 2x2 constants, the loss gradient) may also
// share a kernel. A group joined through such edges is bounded by
// `fuse_tiny_op_limit`, so `x += a[i]` in a loop still cannot grow one kernel
// per iteration.
DEFINE_FLAG(int, fuse_scalar_chains, 1,
    "Let elementwise ops over one-element vars fuse with each other, and "
    "elementwise readers of one tiny var share kernels (bounded by "
    "fuse_tiny_op_limit). 0 disables it.");

// Operators a group of such tiny ops may hold. Every one of them is a few
// flops, so a launch is the whole cost: 400 gates built from one parameter
// each, at 16 operators a kernel, were still two kernels a gate.
DEFINE_FLAG(int, fuse_tiny_op_limit, 64,
    "Operators one fused kernel of one-element and tiny elementwise ops may "
    "hold (see fuse_scalar_chains).");

// The largest var a tiny sibling edge may share.
static constexpr int64 tiny_var_numel = 16;

// Operators any one fused kernel may hold, whatever its dtype. Float32 chains
// usually stop themselves (see fuse_op_limit), but independent subgraphs that
// share only constants do not: forty gates' backward passes, no longer kept
// apart by a chain of per-slice setitems, joined into one ~700-operator
// kernel that the code generator did not finish in twenty minutes (145
// operators at eight gates compiled in seconds). The widest kernels the
// tests and benchmarks otherwise build hold about a hundred.
DEFINE_FLAG(int, fuse_op_hard_limit, 128,
    "Operators any one fused kernel may hold, whatever its dtype. 0 is "
    "unbounded.");

DEFINE_FLAG(int, fuse_into_reduce, 1,
    "Let a reduction take in the elementwise group producing its input even "
    "when that input is also read by an op that cannot fuse; the group then "
    "writes the input and reduces it in one pass. 0 disables it.");

DEFINE_FLAG(int, fuse_reduce_epilogue, 1,
    "Fuse eligible elementwise epilogue chains into single-pass reductions "
    "without materializing the reduced intermediate (CPU register loop / "
    "CUDA single-thread, warp, or block-per-row reduction with zero cross-block "
    "atomics). 0 disables it.");

bool reduce_epilogue_eligible(Op* op, BackendId backend) noexcept {
    if (!op || op->type() != OpType::reduce || !op->is_op(op_ids::reduce()))
        return false;
    if (backend != BackendId::Cpu && backend != BackendId::Cuda)
        return false;
    auto* r = static_cast<ReduceOp*>(op);
    if (!r->x || !r->y) return false;
    if (r->x->num <= 0 || r->y->num <= 1) return false;
    const size_t xrank = r->x->shape.size();
    const size_t yrank = r->y->shape.size();
    if (xrank == 0 || xrank > 8 || yrank == 0 || r->reduce_mask == 0)
        return false;
    for (size_t d = 0; d < xrank; ++d)
        if (r->x->shape[d] <= 0) return false;
    for (size_t d = 0; d < yrank; ++d)
        if (r->y->shape[d] <= 0) return false;
    // Require uniform keepdims across reduced axes (all kept or all squeezed),
    // matching standard keepdims=True/False semantics so output rank uniquely
    // identifies the axis mapping.
    const uint32 km = r->keepdims_mask & r->reduce_mask;
    if (km != 0 && km != r->reduce_mask) return false;
    if (backend == BackendId::Cuda) {
        // Native CUDA `ns_mean` ReduceOps are only emitted when
        // `can_use_cuda_fast_mean` selected the precompiled overflow-safe
        // `ReduceLastdim` / `ReduceStrided` kernel; keep them intact.
        // Non-standalone means (e.g. `(x*x).mean(-1)`) already lower to
        // `ns_add + divide` and still fuse cleanly.
        if (r->ns == ns_mean) return false;
        const int64 inner = r->x->num / r->y->num;
        // Refuse near-scalar giant reductions that need cross-block reduction
        // on GPU (matches NVRTC's single-block-per-row guard).
        if (r->y->num < 16 && inner > 65536) return false;
        const uint32 full_mask = (1u << xrank) - 1u;
        const uint32 prefix = full_mask ^ r->reduce_mask;
        const bool is_suffix = prefix != 0 && !(prefix & (prefix + 1u));
        // Non-suffix CUDA reductions run 1-thread-per-output on the generated
        // path; avoid serializing huge inner loops onto very few threads.
        if (!is_suffix && r->y->num < 64 && inner > 4096) return false;
    }
    return true;
}

bool reduce_epilogue_consumer_allowed(Op* op) noexcept {
    if (!op || op->outputs().size() != 1) return false;
    if (op->type() == OpType::element) {
        if (op->is_op(op_ids::reindex()) || op->is_op(op_ids::reindex_reduce()))
            return false;
        return true;
    }
    if (op->type() == OpType::broadcast && op->is_op(op_ids::broadcast_to())) {
        if (op->inputs().size() == 1 && op->inputs().front()->num == 1)
            return true;
    }
    return false;
}
// count_fuse decides, for one execution batch, which ops end up inside the
// same fused op and which intermediate vars survive as real memory.
//
// Vocabulary used throughout this function:
//   * "this batch"     -- a node belongs to the batch iff node->tflag == tt.
//                         Nodes outside the batch are boundaries: they neither
//                         fuse nor propagate.
//   * batch_index_at(tt) -- position of the op in `ops` or of the var in
//                         `vars`, stamped by the caller with this batch's tt.
//                         It used to be `node->custom_data`, a per-node int
//                         shared with every other traversal in the tree, so a
//                         traversal running in between renumbered the graph.
//   * "control edge"   -- an edge whose output_t::index is negative. Those are
//                         created by VarHolder::_add_dependency and by the
//                         setitem graph optimizer to order two ops without
//                         passing data, so they must never cause fusion.
//
// Outputs:
//   * father    -- union-find forest over op indices; ops in one tree become
//                  one fused op. The caller passes it in initialized to the
//                  identity and reuses its own find() afterwards.
//   * var_fused -- per var: 0 fusable (the var never materializes), 1 not
//                  fusable, 2 weakly shared, 3 strongly shared. The exact
//                  meaning of 2 and 3 is owned by the caller (executor.cc may
//                  still promote 2 to 3 or demote it to 1).
void count_fuse(int64_t tt, int start_var_num, const vector<Op*>& ops, const vector<Var*>& vars, vector<int>& father, vector<int>& var_fused, PlanScratch* scratch) {
    // Built only for a caller without scratch of its own: the planner passes
    // its own, and constructing and destroying the unused one cost every
    // batch as much as the small ones spend on a pass below.
    std::unique_ptr<PlanScratch> local;
    if (!scratch) {
        local.reset(new PlanScratch());
        scratch = local.get();
    }
    PlanScratch& work = *scratch;
    // fuse_level[i]: how many un-fusable edges lie between op i and the sinks
    // of this batch, along the worst path. Two neighbouring ops may only fuse
    // when their levels are equal.
    vector<int>& fuse_level = work.fuse_level;
    fuse_level.assign(ops.size(), -1);

    // union-find over op indices, with path compression
    auto find_father = [&](int i) -> int {
        int root = i;
        while (father[root] != root) root = father[root];
        while (i != root) {
            int next = father[i];
            father[i] = root;
            i = next;
        }
        return root;
    };

    // Can `var` stay inside a kernel instead of being written to memory?
    // relation == 1: `other` writes `var` and `op` reads it (a real data edge,
    //                so the question is whether the two ops may merge).
    // relation == 0: `op` and `other` both read `var` (siblings, so the
    //                question is only whether they may share one kernel).
    // `requested_backend()` walks an op's outputs for a placement, and the
    // passes below ask it of both ends of every edge they look at, several
    // times over. Skip it altogether when no tensor has an explicit placement
    // (every op shares `execution_target_backend()`), and otherwise ask once
    // per op.
    const bool uniform_backend = !explicit_tensor_placement_made.load(std::memory_order_relaxed);
    vector<BackendId>& op_backend = work.op_backend;
    if (!uniform_backend) op_backend.resize(ops.size());
    // Per-op scalar/tiny traits precomputed once so edge predicates are O(1):
    //   op_scalar[i]      1 iff op has >=1 outputs and all outputs have num==1
    //   op_scalar_rank[i] rank (0..127) iff op is elementwise and every input
    //                     & output has num==1 and that rank; else -1
    //   op_tiny_numel[i]  numel (1..tiny_var_numel) iff op is elementwise and
    //                     every input & output has that num; else 0
    vector<char>& op_scalar = work.op_scalar;
    op_scalar.resize(ops.size());
    vector<int8_t>& op_scalar_rank = work.op_scalar_rank;
    op_scalar_rank.resize(ops.size());
    vector<int8_t>& op_tiny_numel = work.op_tiny_numel;
    op_tiny_numel.resize(ops.size());
    int reduction_count = 0;
    for (uint i = 0; i < ops.size(); i++) {
        if (i + 8 < ops.size()) __builtin_prefetch(ops[i + 8]);
        Op* o = ops[i];
        reduction_count += o->type() == OpType::reduce;
        if (!uniform_backend) op_backend[i] = o->requested_backend();
        char scalar = o->outputs().size() != 0;
        int8_t scalar_rank = -1;
        int8_t tiny_numel = 0;
        if (o->type() == OpType::element) {
            int64 numel = -1;
            int rank = -1;
            bool all_same_num = true;
            bool all_same_rank = true;
            for (Var* out : o->outputs()) {
                if (out->num != 1) scalar = 0;
                if (numel < 0) {
                    numel = out->num;
                    rank = (int)out->shape.size();
                    if (numel < 1 || numel > tiny_var_numel) all_same_num = false;
                } else {
                    if (out->num != numel) all_same_num = false;
                    if ((int)out->shape.size() != rank) all_same_rank = false;
                }
                if (!scalar && !all_same_num) break;
            }
            if (all_same_num) {
                for (Var* in : o->inputs()) {
                    if (numel < 0) {
                        numel = in->num;
                        rank = (int)in->shape.size();
                        if (numel < 1 || numel > tiny_var_numel) { all_same_num = false; break; }
                    } else {
                        if (in->num != numel) { all_same_num = false; break; }
                        if (numel == 1 && (int)in->shape.size() != rank) all_same_rank = false;
                    }
                }
                if (all_same_num && numel >= 1 && numel <= tiny_var_numel) {
                    tiny_numel = (int8_t)numel;
                    if (numel == 1 && all_same_rank && rank >= 0 && rank <= 127)
                        scalar_rank = (int8_t)rank;
                }
            }
        } else {
            for (Var* out : o->outputs())
                if (out->num != 1) { scalar = 0; break; }
        }
        op_scalar[i] = scalar;
        op_scalar_rank[i] = scalar_rank;
        op_tiny_numel[i] = tiny_numel;
    }
    // A Python number an operator was handed (`x.min() - r`), as it reaches
    // `var`: the number itself, or the number broadcast to the operator's
    // shape. Never a tensor anyone holds.
    auto is_number_constant = [](Var* var) -> bool {
        for (int depth = 0; depth < 2; depth++) {
            if (var->flag(VarFlags::_python_number)) return true;
            Op* producer = var->input();
            if (!producer || producer->type() != OpType::broadcast
                    || producer->inputs().size() != 1) return false;
            var = producer->inputs().front();
        }
        return var->flag(VarFlags::_python_number);
    };
    // `other` writes the one-element `var` and `op` reads it, both elementwise
    // over one-element vars of var's rank: see fuse_scalar_chains.
    auto scalar_chain_edge = [&](Var* var, Op* op, Op* other) -> bool {
        if (!fuse_scalar_chains || var->num != 1 || fuse_tiny_op_limit <= 0) return false;
        // A constant (`jt.array(1)` someone holds) is not recomputed into
        // its readers: it is written once and read (tests/core/test_fuser.py
        // test_for_fuse); a Python number already fuses by the rule below.
        if (other->_inputs.empty()) return false;
        const int rank = (int)var->shape.size();
        return (int)op_scalar_rank[op->batch_index_at(tt)] == rank
            && (int)op_scalar_rank[other->batch_index_at(tt)] == rank;
    };
    // `op` and `other` both read the tiny `var`, both elementwise over vars
    // of its size: the per-slice gradients of one parameter all read the loss
    // gradient, and every gate multiplies the same 2x2 constants -- a kernel
    // each. Any number of readers may share kernels this way (a tiny read is
    // no recomputation), in groups bounded by fuse_tiny_op_limit.
    auto tiny_sibling_edge = [&](Var* var, Op* op, Op* other) -> bool {
        if (!fuse_scalar_chains || var->num < 1 || var->num > tiny_var_numel
                || fuse_tiny_op_limit <= 0) return false;
        if (var->num == 1) {
            const int rank = (int)var->shape.size();
            return (int)op_scalar_rank[op->batch_index_at(tt)] == rank
                && (int)op_scalar_rank[other->batch_index_at(tt)] == rank;
        }
        // A multi-element tiny var shared by many readers (a 2x2 constant
        // every gate multiplies) joins every reader into one component whose
        // bounded re-merge then dominates planning; leave those to the
        // ordinary sibling rule, which stops at sixteen readers.
        if (var->outputs().size() >= 16) return false;
        const int8_t numel = (int8_t)var->num;
        return op_tiny_numel[op->batch_index_at(tt)] == numel
            && op_tiny_numel[other->batch_index_at(tt)] == numel;
    };
    auto tiny_bounded_edge = [&](Var* var, Op* op, Op* other, int relation) -> bool {
        if (var->num > tiny_var_numel) return false;
        // `op` walks to `other`: for a data edge `op` writes `var`.
        return relation == 1 ? scalar_chain_edge(var, other, op)
             : relation == 0 && tiny_sibling_edge(var, op, other);
    };
    auto edge_fusable = [&](Var* var, Op* op, Op* other, int relation) -> bool {
        if (op->float32_precision != other->float32_precision) return false;
        if (!uniform_backend
                && op_backend[op->batch_index_at(tt)] != op_backend[other->batch_index_at(tt)])
            return false;
        if (var->flag(VarFlags::_stop_fuse)) return false;
        if (relation == 1) {
            // vars before start_var_num are the batch's inputs: they already
            // exist in memory and are never fused away
            if (var->batch_index_at(tt) < start_var_num) return false;
            if (op->type() == OpType::other || other->type() == OpType::other) return false;
            // a single element only pays for a kernel if it feeds a broadcast.
            // Except a Python number read by an op that is a single element
            // too: that op reads it once, so fusing recomputes nothing, and
            // `x.min() - r` stops running r as a kernel of its own that writes
            // the constant out for the subtraction to read. Only a number:
            // chaining scalar ops into one another would let `x += a[i]` in a
            // loop grow one kernel per chain length.
            bool scalar_chain = scalar_chain_edge(var, op, other);
            if (var->num <= 1 && op->type() != OpType::broadcast && !scalar_chain
                    && !(var->num == 1 && op_scalar[op->batch_index_at(tt)]
                         && is_number_constant(var))) return false;
            if (var->flag(VarFlags::_force_fuse)) return true;
            if (scalar_chain) return true;
            // producer is a reduce: its output has to be written out
            if (other->type() == OpType::reduce) return false;
            // consumer is a broadcast: it reads the var many times
            if (op->type() == OpType::broadcast) return false;
            return other->type() == OpType::element || other->type() == OpType::broadcast;
        } else if (relation == 0) {
            if (tiny_sibling_edge(var, op, other)) return true;
            // a var read by many ops would be recomputed inside each of them
            if (var->outputs().size() >= 16) return false;
            if (op->type() == OpType::other || other->type() == OpType::other) return false;
            if (other->type() == OpType::broadcast || op->type() == OpType::broadcast) return false;
            // Two sibling reductions over DIFFERENT axes cannot share a single
            // register-accumulated inner loop: fusing them forces per-element
            // global atomicAdd on the orthogonal axis (3-6x slower on CUDA).
            // Same-mask reductions (e.g. softmax max+sum, LayerNorm sum+sum_sq)
            // still fuse cleanly.
            if (op->type() == OpType::reduce && other->type() == OpType::reduce) {
                auto* r1 = dynamic_cast<ReduceOp*>(op);
                auto* r2 = dynamic_cast<ReduceOp*>(other);
                if (r1 && r2 && r1->reduce_mask != r2->reduce_mask) return false;
            }
            return true;
        }
        return false;
    };

    // Visit the neighbours of `op` inside this batch.
    //   forward == 1  -- walk to the consumers of op's outputs
    //   forward == 0  -- walk to the producers of op's inputs
    //   with_siblings -- additionally visit the ops that read the same input
    //                    var as `op` and sit next to `op` in that var's
    //                    consumer table (edge order mirrors creation order,
    //                    which is a topological order for this batch)
    // func(var, other, relation, is_control_dep), `relation` as in edge_fusable.
    auto for_each_neighbor = [&](Op* op, int forward, int with_siblings, auto&& func) {
        if (with_siblings) {
            for (auto e : op->_inputs) {
                auto var = e.node->var();
                uint self_index = e.back_index;
                // The upper bound belongs on both directions. Backward only
                // asked for `self_index > 0`, which says nothing about the end
                // of a list that `erase_output` can have shortened since this
                // edge recorded its index.
                if (self_index < var->_outputs.size() &&
                    ((forward && self_index + 1 < var->_outputs.size()) ||
                     (!forward && self_index > 0))) {
                    auto& self = var->_outputs[self_index];
                    auto& sibling = var->_outputs[forward ? self_index + 1 : self_index - 1];
                    Op* other = sibling.node->op();
                    if (other && other->tflag == tt &&
                        other->batch_index_at(tt) != op->batch_index_at(tt) &&
                        edge_fusable(var, other, op, 0))
                        func(var, other, 0, self.index < 0 || sibling.index < 0);
                }
            }
        }
        if (forward) {
            for (auto e : op->_outputs) {
                auto var = e.node->var();
                if (var && var->tflag == tt)
                    for (auto o : var->_outputs) {
                        Op* other = o.node->op();
                        if (other && other->tflag == tt)
                            func(var, other, 1, o.index < 0);
                    }
            }
        } else {
            for (auto e : op->_inputs) {
                auto var = e.node->var();
                if (!var || var->tflag != tt) continue;
                // The producer, not "whatever `input()` answers": a var in this
                // batch need not have one. A leaf has none, and a var whose
                // producer edge was released -- `release_inputs` runs when a
                // finished var's producer is no longer pending, which a
                // materialised forward followed by a second `jt.grad(...,
                // retain_graph=True)` reaches -- has none either. The callback
                // immediately asks for `other->batch_index_at(tt)`, so a null
                // producer segfaults in the planner, far from the release that
                // caused it. The forward walk above already filters its
                // neighbours this way, and the two passes have to agree on
                // which edges exist or pass 2's consumer counts go negative.
                Op* other = var->input();
                if (other && other->tflag == tt)
                    func(var, other, 1, e.reverse().index < 0);
            }
        }
    };

    // Pass 1: number of consumers inside the batch, and the seeds of the
    // reverse topological walk (the ops nothing in this batch consumes).
    vector<int>& queue = work.fuse_queue;
    queue.clear();
    vector<int>& unvisited_consumers = work.unvisited_consumers;
    unvisited_consumers.clear();
    unvisited_consumers.reserve(ops.size());
    queue.reserve(ops.size());
    for (uint i = 0; i < ops.size(); i++) {
        unvisited_consumers.push_back(0);
        Op* op = ops[i];
        // A _force_fuse var only stays forced while every consumer of this op
        // agrees on the output shape; otherwise one fused kernel would need
        // two different iteration spaces. Drop the hint on the first mismatch.
        NanoVector forced_shape;
        for_each_neighbor(op, 1, 0, [&](Var* var, Op* other, int relation, int is_control_dep) {
            unvisited_consumers[i]++;
            if (is_control_dep) return;
            if (var->flag(VarFlags::_force_fuse) && var->outputs().size() >= 16) {
                // A constant read by many kernels is written once and read:
                // forced into each reader it joins all of them into one
                // component (a loss seed read by every gate's backward made
                // one ~700-operator kernel of forty gates).
                var->set_flag(VarFlags::_force_fuse, 0);
            }
            if (var->flag(VarFlags::_force_fuse)) {
                // `front()` on an op with no outputs is undefined, and an op
                // can have none: `erase_output` removes the last one when a
                // consumer releases its inputs. Such an op produces nothing
                // this batch could fuse with, so there is no shape to agree on.
                if (other->outputs().size() == 0) return;
                auto shape = other->outputs().front()->shape;
                if (!forced_shape.size()) {
                    forced_shape = shape;
                } else if (forced_shape != shape) {
                    var->set_flag(VarFlags::_force_fuse, 0);
                }
            }
        });
        if (!unvisited_consumers[i]) {
            queue.push_back(i);
            fuse_level[i] = 0;
            // outputs of a sink op leave the batch, so they must materialize
            for (auto var : op->outputs()) {
                if (var->tflag != tt) continue;
                var_fused[var->batch_index_at(tt)] = 1;
            }
        }
    }

    // Pass 2: reverse topological walk. The fuse_level of a producer is the
    // worst fuse_level among its consumers, plus one for every edge that
    // cannot fuse. Control edges order ops without fusing, so they must also
    // cut a level: skipping them leaves a producer at or below its control
    // consumer, letting pass 3 union it with ops downstream of that consumer
    // into a cycle.
    uint head = 0;
    while (head < queue.size()) {
        int oi = queue[head++];
        Op* op = ops[oi];
        for_each_neighbor(op, 0, 0, [&](Var* var, Op* other, int relation, int is_control_dep) {
            int other_id = other->batch_index_at(tt);
            int cut = 0;
            if (!--unvisited_consumers[other_id]) queue.push_back(other_id);
            if (is_control_dep || (relation && !edge_fusable(var, op, other, 1))) cut = 1;
            if (fuse_level[oi] + cut > fuse_level[other_id])
                fuse_level[other_id] = fuse_level[oi] + cut;
        });
    }

    // Pass 3: union neighbours that sit on the same fuse level.
    //
    // The partition this produces has one hard invariant, owned by
    // `build_exec_plan` phase 4: the fused groups, taken as nodes, must form a
    // DAG. An unbounded union of same-level neighbours gives that, because a
    // path between two ops of one level-connected component only passes
    // through ops of that component, and the whole component becomes one group.
    //
    // (A chain of one-element ops joined through `fuse_scalar_chains` edges
    // is bounded the same way; `half_union` marks either kind.)
    //
    // `fuse_op_limit` is what breaks it. It bounds how many operators one
    // fused kernel may hold -- see the top of this file for the measurements
    // that set it: the MiniMax-H3 video VAE decode under `autocast(float16)`
    // built kernels of 361 operators, because a uniformly half-precision
    // chain has no dtype boundary to break it. Bounding a component means
    // keeping only *part* of it together, and a greedy edge-by-edge bound
    // happily unions A with C while refusing the B on the path A -> B -> C.
    // Then {A, C} waits for B and B waits for {A, C}: phase 4 dequeues nothing
    // of the cycle and dies on `queue.size() == roots.size()`. That is what an
    // autocast forward + backward reached (`nn.Sequential(Linear, GELU,
    // Linear)`, reading the gradients), and five float16 elementwise ops reach
    // it with `fuse_op_limit=2` (tests/core/test_fuser.py).
    //
    // So pass 3 runs in two stages:
    //   3a -- the unbounded union, as before the limit existed. It also records
    //         which components a half-precision edge was unioned through.
    //   3b -- only components that are over the limit *and* half precision
    //         (float32 is never bounded; see `fuse_op_limit`) are split back
    //         into single ops and re-merged in the same edge order, with two
    //         refusals: the limit, and any merge that would put a path through
    //         a third group between the two groups being merged.
    // Every other component keeps exactly the grouping it had before.
    vector<int>& group_size = work.group_size;
    group_size.assign(ops.size(), 1);
    vector<char>& forced_material = work.forced_material;
    forced_material.assign(vars.size(), 0);
    vector<char>& half_union = work.half_union;
    half_union.assign(ops.size(), 0);
    auto is_half = [](Var* var) {
        return var->dtype() == ns_float16 || var->dtype() == ns_bfloat16;
    };
    for (uint i = 0; i < ops.size(); i++) {
        Op* op = ops[i];
        for_each_neighbor(op, 1, 1, [&](Var* var, Op* other, int relation, int is_control_dep) {
            if (is_control_dep) return;
            int other_id = other->batch_index_at(tt);
            if (fuse_level[other_id] != fuse_level[i]) return;
            // Re-find on every edge: an earlier edge of this same op may have
            // already merged `i` into another tree, so the root read before the
            // walk goes stale.
            int root = find_father(i);
            int other_root = find_father(other_id);
            // bit 0: joined through a half-precision var, bit 1: through a
            // tiny edge; each kind is bounded by its own limit below.
            char half = (char)(is_half(var) | (tiny_bounded_edge(var, op, other, relation) << 1));
            if (root != other_root) {
                father[other_root] = root;
                group_size[root] += group_size[other_root];
                half |= half_union[other_root];
            }
            half_union[root] |= half;
        });
    }

    vector<char>& bounded = work.bounded;
    bounded.assign(ops.size(), 0);
    int any_bounded = 0;
    for (uint i = 0; i < ops.size(); i++) {
        int root = find_father(i);
        if ((fuse_op_limit > 0 && (half_union[root] & 1) && group_size[root] > fuse_op_limit)
                || (fuse_tiny_op_limit > 0 && (half_union[root] & 2)
                    && group_size[root] > fuse_tiny_op_limit)
                || (fuse_op_hard_limit > 0 && group_size[root] > fuse_op_hard_limit)) {
            bounded[i] = 1;
            any_bounded = 1;
        }
    }
    if (any_bounded) {
        // Stage 3b. The question a merge has to answer is about groups, not
        // ops: a group is entered at one member and left from another, and the
        // two need not be connected inside it. So the search walks groups --
        // from `src`, through any group but the two being merged, to `dst`.
        // It stays inside the level component: a group path that left the
        // component and came back would be a cycle of the unbounded partition
        // too, which the argument above rules out.
        vector<int>& component = work.fuser_component;
        component.resize(ops.size());
        for (uint i = 0; i < ops.size(); i++) component[i] = find_father(i);
        // Single-sink expression tree fast path: pack bottom-up, attaching
        // smaller input groups first to avoid stranding scalar/broadcast leaves.
        vector<char>& tree = work.fuser_tree;
        vector<int>& tree_sinks = work.fuser_tree_sinks;
        tree.assign(ops.size(), 0);
        tree_sinks.assign(ops.size(), 0);
        for (uint i = 0; i < ops.size(); i++) {
            if (bounded[i] && component[i] == (int)i && !half_union[i])
                tree[i] = 1;
        }
        for (uint i = 0; i < ops.size(); i++) {
            int comp = component[i];
            if (!tree[comp]) continue;
            Op* op = ops[i];
            if ((op->type() != OpType::element && op->type() != OpType::broadcast)
                    || op->outputs().size() != 1) {
                tree[comp] = 0;
                continue;
            }
            for (auto& e : op->_inputs)
                if (e.reverse().index < 0) tree[comp] = 0;
            Var* out = op->outputs().front();
            if (out->tflag != tt) { tree[comp] = 0; continue; }
            int inner = 0;
            bool outer = false;
            for (auto& e : out->_outputs) {
                Op* consumer = e.node->op();
                if (e.index < 0 || !consumer) { tree[comp] = 0; break; }
                if (consumer->tflag == tt && component[consumer->batch_index_at(tt)] == comp) {
                    ++inner;
                    if (!edge_fusable(out, consumer, op, 1)) tree[comp] = 0;
                } else {
                    outer = true;
                }
            }
            if (inner > 1 || (inner && outer)) tree[comp] = 0;
            if (!inner) ++tree_sinks[comp];
        }
        for (uint i = 0; i < tree.size(); i++)
            if (tree_sinks[i] != 1) tree[i] = 0;
        for (uint i = 0; i < ops.size(); i++) {
            if (!tree[component[i]]) continue;
            father[i] = i;
            group_size[i] = 1;
        }
        vector<std::pair<int, Var*>>& children = work.fuser_children;
        for (auto it = queue.rbegin(); it != queue.rend(); ++it) {
            int i = *it;
            if (!tree[component[i]]) continue;
            children.clear();
            for (auto& e : ops[i]->_inputs) {
                Var* input = e.node->var();
                if (!input || input->tflag != tt) continue;
                Op* producer = input->input();
                if (!producer || producer->tflag != tt) continue;
                int child = producer->batch_index_at(tt);
                if (component[child] != component[i]) continue;
                children.emplace_back(find_father(child), input);
            }
            std::stable_sort(children.begin(), children.end(), [&](const auto& a, const auto& b) {
                bool af = a.second->flag(VarFlags::_force_fuse);
                bool bf = b.second->flag(VarFlags::_force_fuse);
                if (af != bf) return af;
                return group_size[a.first] < group_size[b.first];
            });
            for (auto& child : children) {
                int root = child.first;
                Var* input = child.second;
                const int merged = group_size[i] + group_size[root];
                if (merged > fuse_op_hard_limit && !input->flag(VarFlags::_force_fuse)) {
                    forced_material[input->batch_index_at(tt)] = 1;
                    continue;
                }
                father[root] = i;
                group_size[i] = merged;
            }
            bounded[i] = 0;
        }

        vector<int>& gm_head = work.gm_head;
        vector<int>& gm_tail = work.gm_tail;
        vector<int>& gm_next = work.gm_next;
        gm_head.assign(ops.size(), -1);
        gm_tail.assign(ops.size(), -1);
        gm_next.assign(ops.size(), -1);
        for (uint i = 0; i < ops.size(); i++) {
            if (!bounded[i]) continue;
            father[i] = i;
            group_size[i] = 1;
            gm_head[i] = gm_tail[i] = (int)i;
        }
        // The consumers of `op` in this batch, over exactly the edges phase 4
        // counts: control edges order ops as surely as data edges do.
        auto for_each_consumer = [&](Op* op, auto&& func) {
            for (auto e : op->_outputs) {
                auto var = e.node->var();
                if (!var || var->tflag != tt) continue;
                for (auto o : var->_outputs) {
                    Op* other = o.node->op();
                    if (other && other->tflag == tt) func(other->batch_index_at(tt));
                }
            }
        };
        vector<int>& seen = work.fuser_seen;
        seen.assign(ops.size(), 0);
        int seen_stamp = 0;
        vector<int>& stack = work.fuser_stack;
        stack.clear();
        // Pass 2's queue lists consumers before producers, so an op's position
        // in it strictly decreases along every edge. Each group in a bounded
        // component maintains an exact group-level topological rank `topo[g]`
        // (strictly decreasing along every inter-group edge in the component),
        // updated incrementally (Pearce-Kelly) on each merge. Unlike static op
        // ranks -- which a merged group can jump upward across when entered at
        // a low-ranked member and left from a high-ranked one -- `topo` stays
        // sound on the current quotient DAG, prunes tightly, and only needs to
        // search the high->low direction.
        ASSERTop(queue.size(), ==, ops.size());
        vector<int>& topo = work.fuser_topo;
        topo.assign(ops.size(), 0);
        for (uint p = 0; p < queue.size(); p++) topo[queue[p]] = (int)p;
        auto for_each_producer = [&](Op* op, auto&& func) {
            for (auto e : op->_inputs) {
                auto var = e.node->var();
                if (!var || var->tflag != tt) continue;
                Op* other = var->input();
                if (other && other->tflag == tt) func(other->batch_index_at(tt));
            }
        };
        // Past this many edges a walk gives up and the merge is refused:
        // refusing is always safe, it only leaves one more kernel. (Counted in
        // edges, not groups: a group's members can read vars that hundreds of
        // ops read.)
        constexpr int walk_budget = 1024;
        vector<int>& fwd_groups = work.fuser_fwd_groups;
        vector<int>& bwd_groups = work.fuser_bwd_groups;
        vector<int>& merged_vals = work.fuser_merged_vals;
        // Does a group path `hi -> (a third group) -> ... -> lo` exist (given
        // `topo[hi] > topo[lo]`), or does either walk exceed `walk_budget`? A
        // direct `hi -> lo` edge is fine: it becomes internal. On false,
        // `fwd_groups` and `bwd_groups` hold the exact affected regions in
        // `(topo[lo], topo[hi])` needed to keep `topo` valid after the merge.
        auto would_cycle_or_overflow = [&](int hi, int lo) -> bool {
            int comp = component[hi];
            int lo_rank = topo[lo];
            int hi_rank = topo[hi];
            fwd_groups.clear();
            bwd_groups.clear();
            seen_stamp++;
            stack.assign(1, hi);
            seen[hi] = seen_stamp;
            int visited = 0;
            while (stack.size()) {
                int g = stack.back();
                stack.pop_back();
                for (int m = gm_head[g]; m >= 0; m = gm_next[m]) {
                    bool found = false;
                    for_each_consumer(ops[m], [&](int y) {
                        if (found) return;
                        if (++visited > walk_budget) { found = true; return; }
                        if (component[y] != comp) return;
                        int r = find_father(y);
                        if (r == lo) { found = g != hi; return; }
                        if (seen[r] == seen_stamp) return;
                        seen[r] = seen_stamp;
                        if (topo[r] <= lo_rank) return;
                        fwd_groups.push_back(r);
                        stack.push_back(r);
                    });
                    if (found) return true;
                }
            }
            seen_stamp++;
            stack.assign(1, lo);
            seen[lo] = seen_stamp;
            visited = 0;
            while (stack.size()) {
                int g = stack.back();
                stack.pop_back();
                for (int m = gm_head[g]; m >= 0; m = gm_next[m]) {
                    bool overflow = false;
                    for_each_producer(ops[m], [&](int y) {
                        if (overflow) return;
                        if (++visited > walk_budget) { overflow = true; return; }
                        if (component[y] != comp) return;
                        int r = find_father(y);
                        if (r == hi || r == lo) return;
                        if (seen[r] == seen_stamp) return;
                        seen[r] = seen_stamp;
                        if (topo[r] >= hi_rank) return;
                        bwd_groups.push_back(r);
                        stack.push_back(r);
                    });
                    if (overflow) return true;
                }
            }
            return false;
        };
        for (uint i = 0; i < ops.size(); i++) {
            if (!bounded[i]) continue;
            Op* op = ops[i];
            for_each_neighbor(op, 1, 1, [&](Var* var, Op* other, int relation, int is_control_dep) {
                if (is_control_dep) return;
                int other_id = other->batch_index_at(tt);
                if (fuse_level[other_id] != fuse_level[i]) return;
                int root = find_father(i);
                int other_root = find_father(other_id);
                if (root == other_root) return;
                const int merged = group_size[root] + group_size[other_root];
                bool refuse = is_half(var) && fuse_op_limit > 0 && merged > fuse_op_limit;
                refuse = refuse || (tiny_bounded_edge(var, op, other, relation)
                                    && fuse_tiny_op_limit > 0 && merged > fuse_tiny_op_limit);
                refuse = refuse || (fuse_op_hard_limit > 0 && merged > fuse_op_hard_limit);
                // A forced constant only exists inside the kernel reading it
                // (ArrayOp on a device), so no limit splits it from that
                // kernel. One read by sixteen or more ops is no longer forced
                // (pass 2), which bounds what forced edges can join.
                if (relation == 1 && var->flag(VarFlags::_force_fuse)) refuse = false;
                int hi = topo[root] > topo[other_root] ? root : other_root;
                int lo = hi == root ? other_root : root;
                if (!refuse) refuse = would_cycle_or_overflow(hi, lo);
                if (refuse) {
                    // Producer/consumer only, and the restriction is
                    // load-bearing twice over.
                    //
                    // It is what the mark is for. The two ops stay in
                    // different kernels, so the var between them has to exist
                    // in memory. The verdict loop does set it to 1 on the root
                    // mismatch -- and then, if every individual edge was
                    // fusable, falls into its `else if (var_fused[i])` arm and
                    // re-decides that 1 into a 2 or a 3, i.e. recompute the
                    // producer inside each consumer instead of writing it out.
                    // A group whose every output went that way reaches the
                    // executor with no outputs at all (`fused_op.cc: [check
                    // failed: outputs().size()]`, which is what
                    // `fuse_op_limit=16` hit). Forcing 1 here is what that arm
                    // cannot undo.
                    //
                    // It is also the only safe spelling. `relation == 0` is
                    // the sibling walk, whose `var` is an *input* of `op` --
                    // and that is the one branch of for_each_neighbor that does
                    // not filter on `var->tflag == tt`. It can hand us a var
                    // outside the batch: `build_exec_plan` enqueues an input
                    // node only when it is unfinished, so an already-computed
                    // shared input is never stamped, and `batch_index_at`
                    // asserts rather than returning a stale index. Nothing is
                    // lost by skipping it -- separating two *consumers* of a
                    // var cannot empty a group's outputs, and the verdict loop
                    // materialises that var on its own, since one of the two
                    // consumers now fails the `find_father(consumer) != root`
                    // test.
                    if (relation == 1)
                        forced_material[var->batch_index_at(tt)] = 1;
                    return;
                }
                auto by_topo = [&](int a, int b) { return topo[a] < topo[b]; };
                std::sort(fwd_groups.begin(), fwd_groups.end(), by_topo);
                std::sort(bwd_groups.begin(), bwd_groups.end(), by_topo);
                merged_vals.clear();
                merged_vals.reserve(fwd_groups.size() + bwd_groups.size() + 2);
                merged_vals.push_back(topo[lo]);
                for (int g : fwd_groups) merged_vals.push_back(topo[g]);
                for (int g : bwd_groups) merged_vals.push_back(topo[g]);
                merged_vals.push_back(topo[hi]);
                std::sort(merged_vals.begin(), merged_vals.end());
                size_t k = 0;
                for (int g : fwd_groups) topo[g] = merged_vals[k++];
                topo[root] = merged_vals[k++];
                k++; // freed slot from merging `hi` and `lo`
                for (int g : bwd_groups) topo[g] = merged_vals[k++];
                father[other_root] = root;
                group_size[root] += group_size[other_root];
                if (gm_head[other_root] >= 0) {
                    if (gm_tail[root] >= 0) gm_next[gm_tail[root]] = gm_head[other_root];
                    else gm_head[root] = gm_head[other_root];
                    gm_tail[root] = gm_tail[other_root];
                    gm_head[other_root] = gm_tail[other_root] = -1;
                }
            });
        }
    }

    // Stage 3c: a reduction takes in the elementwise group that produces its
    // input when that group computes nothing else -- even though the input is
    // also read by something that cannot fuse (a matmul, a custom kernel),
    // which is what keeps them on different fuse levels. The group then writes
    // the input out and reduces it in the same pass: a bias gradient, the
    // column sum of a GELU backward whose result also feeds the weight
    // gradient, took a second full read of it -- 72 kernels and 3.5 ms of a
    // ViT-B/16 training step. Levels are what made pass 3 acyclic, so a merge
    // across them checks it: no path may leave one of the two groups and
    // reach the other through a third.
    // Only a reduction whose input comes from another fusable group can take
    // anything in; most batches have none, and the member lists below cost an
    // allocation per group to build.
    bool reduce_candidate = false;
    if (fuse_into_reduce)
        for (uint i = 0; i < ops.size() && !reduce_candidate; i++) {
            Op* reduce = ops[i];
            if (reduce->type() != OpType::reduce) continue;
            for (auto& e : reduce->_inputs) {
                // A control edge orders, it does not feed: see the merge below.
                if (e.reverse().index < 0) continue;
                Var* var = e.node->var();
                if (var->tflag != tt || var->batch_index_at(tt) < start_var_num) continue;
                Op* producer = var->input();
                if (!producer || producer->tflag != tt) continue;
                if (find_father(producer->batch_index_at(tt)) == find_father(i)) continue;
                if (!edge_fusable(var, reduce, producer, 1)) continue;
                reduce_candidate = true;
                break;
            }
        }
    if (reduce_candidate) {
        vector<int>& gm_head = work.gm_head;
        vector<int>& gm_tail = work.gm_tail;
        vector<int>& gm_next = work.gm_next;
        gm_head.assign(ops.size(), -1);
        gm_tail.assign(ops.size(), -1);
        gm_next.assign(ops.size(), -1);
        for (uint i = 0; i < ops.size(); i++) {
            int r = find_father(i);
            if (gm_tail[r] >= 0) gm_next[gm_tail[r]] = (int)i;
            else gm_head[r] = (int)i;
            gm_tail[r] = (int)i;
        }
        auto consumers_of = [&](int op_index, auto&& func) {
            for (auto e : ops[op_index]->_outputs) {
                auto var = e.node->var();
                if (!var || var->tflag != tt) continue;
                for (auto o : var->_outputs) {
                    Op* other = o.node->op();
                    if (other && other->tflag == tt) func(other->batch_index_at(tt));
                }
            }
        };
        vector<int>& seen = work.fuser_seen;
        seen.assign(ops.size(), 0);
        int stamp = 0;
        vector<int>& stack = work.fuser_stack;
        stack.clear();
        auto reaches_via_third = [&](int src, int dst) -> bool {
            stamp++;
            stack.clear();
            auto visit = [&](int y) {
                int r = find_father(y);
                if (r == src || r == dst || seen[r] == stamp) return;
                seen[r] = stamp;
                stack.push_back(r);
            };
            for (int m = gm_head[src]; m >= 0; m = gm_next[m]) consumers_of(m, visit);
            while (stack.size()) {
                int g = stack.back();
                stack.pop_back();
                bool found = false;
                for (int m = gm_head[g]; m >= 0; m = gm_next[m]) consumers_of(m, [&](int y) {
                    if (find_father(y) == dst) found = true;
                    else visit(y);
                });
                if (found) return true;
            }
            return false;
        };
        for (uint i = 0; i < ops.size(); i++) {
            Op* reduce = ops[i];
            if (reduce->type() != OpType::reduce) continue;
            for (auto& e : reduce->_inputs) {
                // `inputs()` lists control edges too, and the in-place setitem
                // adds one from the buffer it writes into to the op computing
                // the value, precisely so the buffer is filled first. Taken as
                // a data input, that buffer's fill (`zeros` -- a broadcast, of
                // the reduction's shape whenever the value is a whole slice)
                // passed every test here and was merged into the reduction's
                // kernel, where nothing orders the two: `z[1] = (p * q).sum(-1)`
                // on a fresh `z` came back with its first element zeroed, and
                // so did every non-MKL CPU matmul gradient taken through `x[t]`.
                if (e.reverse().index < 0) continue;
                Var* var = e.node->var();
                if (var->tflag != tt || var->batch_index_at(tt) < start_var_num) continue;
                Op* producer = var->input();
                if (!producer || producer->tflag != tt) continue;
                int gp = find_father(producer->batch_index_at(tt)), gr = find_father(i);
                if (gp == gr || !edge_fusable(var, reduce, producer, 1)) continue;
                // Only a group that runs over the reduction's own input, so it
                // shares the reduction's loop: elementwise work and the
                // broadcasts that feed it constants.
                bool shares_loop = true;
                for (int m = gm_head[gp]; m >= 0; m = gm_next[m]) {
                    Op* o = ops[m];
                    if ((o->type() != OpType::element && o->type() != OpType::broadcast)
                            || o->outputs().size() != 1) { shares_loop = false; break; }
                    Var* out = o->outputs().front();
                    if (out->num != 1 && out->shape != var->shape) { shares_loop = false; break; }
                    for (auto oe : out->_outputs) {
                        if (oe.index < 0 && oe.node->op()->tflag == tt
                                && find_father(oe.node->op()->batch_index_at(tt)) == gr) {
                            shares_loop = false;
                            break;
                        }
                    }
                    if (!shares_loop) break;
                }
                if (!shares_loop) continue;
                if (reaches_via_third(gp, gr) || reaches_via_third(gr, gp)) continue;
                father[gp] = gr;
                group_size[gr] += group_size[gp];
                if (gm_head[gp] >= 0) {
                    if (gm_tail[gr] >= 0) gm_next[gm_tail[gr]] = gm_head[gp];
                    else gm_head[gr] = gm_head[gp];
                    gm_tail[gr] = gm_tail[gp];
                    gm_head[gp] = gm_tail[gp] = -1;
                }
            }
        }
    }

    // Stage 3d. Readers separated by another consumer, or followed by
    // different epilogues (e.g. a mean lowered to sum/divide), can still
    // share a pass. Restrict cross-level unions to groups rooted exclusively
    // at one finished tensor. No other group can reach either candidate,
    // even indirectly: reject every control or external producer edge.
    auto has_separate_reductions = [&]() {
        int first = -1;
        for (uint i = 0; i < ops.size(); ++i) {
            if (ops[i]->type() != OpType::reduce) continue;
            int g = find_father(i);
            if (first >= 0 && first != g) return true;
            first = g;
        }
        return false;
    };
    auto sibling_reduce_backend = [](BackendId b) {
        return b == BackendId::Cuda || b == BackendId::Acl;
    };
    if (reduction_count >= 2 && (!uniform_backend || sibling_reduce_backend(execution_target_backend()))
        && has_separate_reductions()) {
        auto& head = work.gm_head;
        auto& next = work.gm_next;
        head.assign(ops.size(), -1);
        next.resize(ops.size());
        for (uint i = 0; i < ops.size(); ++i) {
            int g = find_father(i);
            next[i] = head[g];
            head[g] = i;
        }
        struct RowGroup {
            ReduceOp* first = nullptr;
            Var* input = nullptr;
            int count = 0;
            int root = -1;
        };
        auto inspect = [&](int g, RowGroup& row) {
            row.root = g;
            for (int i = head[g]; i >= 0; i = next[i]) {
                Op* o = ops[i];
                if (!uniform_backend && !sibling_reduce_backend(op_backend[i])) return false;
                if (o->outputs().size() != 1) return false;
                auto dt = o->output(0)->dtype();
                if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) return false;
                if (o->is_op(op_ids::reduce())) {
                    auto* r = static_cast<ReduceOp*>(o);
                    if (r->ns != ns_add && r->ns != ns_mean && r->ns != ns_maximum &&
                        r->ns != ns_minimum && r->ns != ns_multiply) return false;
                    if (!row.first) row.first = r;
                    if (++row.count > 4 || r->reduce_mask != row.first->reduce_mask ||
                        r->x->shape != row.first->x->shape || r->y->shape != row.first->y->shape)
                        return false;
                } else if (!(o->is_op(op_ids::unary()) && o->ns == ns_cast) &&
                           !(o->is_op(op_ids::binary()) && o->ns == ns_multiply &&
                             o->input(0) == o->input(1))) return false;
                for (auto e : o->_inputs) {
                    Var* v = e.node->var();
                    if (!v || e.is_control() || v->flag(VarFlags::_stop_fuse)) return false;
                    if (v->is_finished()) {
                        if (row.input && row.input != v) return false;
                        row.input = v;
                    } else {
                        Op* p = v->input();
                        if (!p || p->tflag != tt || find_father(p->batch_index_at(tt)) != g ||
                            p->type() == OpType::reduce || v->_inputs.size() != 1 ||
                            v->_inputs.front().is_control()) return false;
                    }
                }
            }
            Var* v = row.input;
            if (!row.first || !v || v->num <= 1 || v->shape.size() > 8 ||
                v->shape != row.first->x->shape || (!is_half(v) && v->dtype() != ns_float32))
                return false;
            unsigned mask = row.first->reduce_mask;
            unsigned prefix = ((1u << v->shape.size()) - 1) ^ mask;
            return mask && prefix && !(prefix & (prefix + 1));
        };
        std::unordered_map<Var*, RowGroup> rows;
        for (uint i = 0; i < ops.size(); ++i) {
            if (ops[i]->type() != OpType::reduce) continue;
            int g = find_father(i);
            if (head[g] < 0) continue;
            RowGroup row;
            bool eligible = inspect(g, row);
            head[g] = -1;
            if (!eligible) continue;
            auto entry = rows.emplace(row.input, row);
            if (entry.second) continue;
            auto& prev = entry.first->second;
            int size = group_size[prev.root] + group_size[g];
            // Widened half reductions followed by narrowing casts on
            // different levels would keep both FP32 results live across
            // the earlier cast. Preserve their original peak allocation.
            if (is_half(row.input) && prev.first->y->dtype() == ns_float32 &&
                row.first->y->dtype() == ns_float32 &&
                fuse_level[prev.first->batch_index_at(tt)] != fuse_level[i]) continue;
            if (prev.count + row.count > 4 ||
                prev.first->reduce_mask != row.first->reduce_mask ||
                prev.first->y->shape != row.first->y->shape ||
                !edge_fusable(row.input, prev.first, row.first, 0) ||
                (fuse_op_hard_limit > 0 && size > fuse_op_hard_limit) ||
                (is_half(row.input) && fuse_op_limit > 0 && size > fuse_op_limit)) continue;
            father[g] = prev.root;
            group_size[prev.root] = size;
            prev.count += row.count;
        }
    }

    // Stage 3e: fuse eligible elementwise epilogue groups into reduction groups
    // so patterns like `x.sum(-1) * scale + bias`, `(x*x).mean(-1).sqrt()`, and
    // `reduce -> cast -> elem` execute in a single kernel without materializing
    // the reduced intermediate.
    //
    // Soundness invariant: nonlinear/non-distributive epilogues must never run
    // on partial cross-block sums. Every absorbed reduction executes either on
    // CPU (per-output register loop) or on CUDA with zero cross-block atomics
    // (one thread, one warp, or one block per output element, running the
    // epilogue only after the full reduction finishes for that output).
    // Acyclicity is enforced by checking no path through a third group connects
    // the reduction group and the absorbed epilogue group.
    if (fuse_reduce_epilogue && reduction_count > 0) {
        bool epilogue_candidate = false;
        for (uint i = 0; i < ops.size() && !epilogue_candidate; ++i) {
            Op* o = ops[i];
            if (o->type() != OpType::reduce) continue;
            BackendId b = uniform_backend ? execution_target_backend() : op_backend[i];
            if (!reduce_epilogue_eligible(o, b)) continue;
            Var* y = o->output(0);
            if (!y || y->tflag != tt || y->flag(VarFlags::_stop_fuse)) continue;
            int gr = find_father(i);
            for (auto oe : y->_outputs) {
                if (oe.index < 0) continue;
                Op* cons = oe.node->op();
                if (!cons || cons->tflag != tt) continue;
                if (find_father(cons->batch_index_at(tt)) != gr) {
                    epilogue_candidate = true;
                    break;
                }
            }
        }
        if (epilogue_candidate) {
            vector<int>& gm_head = work.gm_head;
            vector<int>& gm_tail = work.gm_tail;
            vector<int>& gm_next = work.gm_next;
            gm_head.assign(ops.size(), -1);
            gm_tail.assign(ops.size(), -1);
            gm_next.assign(ops.size(), -1);
            for (uint i = 0; i < ops.size(); ++i) {
                int r = find_father(i);
                if (gm_tail[r] >= 0) gm_next[gm_tail[r]] = (int)i;
                else gm_head[r] = (int)i;
                gm_tail[r] = (int)i;
            }
            auto consumers_of = [&](int op_index, auto&& func) {
                for (auto e : ops[op_index]->_outputs) {
                    auto var = e.node->var();
                    if (!var || var->tflag != tt) continue;
                    for (auto o : var->_outputs) {
                        Op* other = o.node->op();
                        if (other && other->tflag == tt) func(other->batch_index_at(tt));
                    }
                }
            };
            vector<int>& seen = work.fuser_seen;
            seen.assign(ops.size(), 0);
            int stamp = 0;
            vector<int>& stack = work.fuser_stack;
            stack.clear();
            auto reaches_via_third = [&](int src, int dst) -> bool {
                stamp++;
                stack.clear();
                auto visit = [&](int y) {
                    int r = find_father(y);
                    if (r == src || r == dst || seen[r] == stamp) return;
                    seen[r] = stamp;
                    stack.push_back(r);
                };
                for (int m = gm_head[src]; m >= 0; m = gm_next[m]) consumers_of(m, visit);
                while (stack.size()) {
                    int g = stack.back();
                    stack.pop_back();
                    bool found = false;
                    for (int m = gm_head[g]; m >= 0; m = gm_next[m]) consumers_of(m, [&](int y) {
                        if (find_father(y) == dst) found = true;
                        else visit(y);
                    });
                    if (found) return true;
                }
                return false;
            };

            auto inspect_reduce_group = [&](int gr, const ReduceOp*& first_out) -> bool {
                first_out = nullptr;
                for (int m = gm_head[gr]; m >= 0; m = gm_next[m]) {
                    Op* o = ops[m];
                    if (o->type() == OpType::other) return false;
                    if (o->is_op(op_ids::reindex()) || o->is_op(op_ids::reindex_reduce()))
                        return false;
                    if (o->type() == OpType::reduce) {
                        BackendId b = uniform_backend ? execution_target_backend() : op_backend[m];
                        if (!reduce_epilogue_eligible(o, b)) return false;
                        const auto* r = static_cast<const ReduceOp*>(o);
                        if (!first_out) {
                            first_out = r;
                        } else {
                            if (r->reduce_mask != first_out->reduce_mask
                                    || (r->keepdims_mask & r->reduce_mask)
                                        != (first_out->keepdims_mask & first_out->reduce_mask)
                                    || r->x->shape != first_out->x->shape
                                    || r->y->shape != first_out->y->shape
                                    || r->float32_precision != first_out->float32_precision)
                                return false;
                            if (!uniform_backend
                                    && op_backend[m] != op_backend[first_out->batch_index_at(tt)])
                                return false;
                        }
                    }
                }
                return first_out != nullptr;
            };

            for (uint i = 0; i < ops.size(); ++i) {
                Op* rop = ops[i];
                if (rop->type() != OpType::reduce) continue;
                int gr = find_father(i);
                const ReduceOp* r0 = nullptr;
                if (!inspect_reduce_group(gr, r0)) continue;
                Var* y = rop->output(0);
                if (!y || y->tflag != tt || y->flag(VarFlags::_stop_fuse)) continue;
                BackendId gr_backend = uniform_backend ? execution_target_backend() : op_backend[i];
                bool bf16_add_fast_cuda = false;
                if (gr_backend == BackendId::Cuda && r0->ns == ns_add) {
                    if (r0->x->dtype() == ns_bfloat16) {
                        bf16_add_fast_cuda = true;
                    } else if (r0->x->dtype() == ns_float32) {
                        Op* prod = r0->x->input();
                        if (prod && prod->is_op(op_ids::unary())) {
                            auto* uop = static_cast<UnaryOp*>(prod);
                            if (uop->ns == ns_cast && uop->x
                                    && uop->x->dtype() == ns_bfloat16) {
                                bf16_add_fast_cuda = true;
                            }
                        }
                    }
                }
                for (auto oe : y->_outputs) {
                    if (oe.index < 0) continue;
                    Op* cons = oe.node->op();
                    if (!cons || cons->tflag != tt) continue;
                    gr = find_father(i);
                    int ge = find_father(cons->batch_index_at(tt));
                    if (ge == gr) continue;

                    // Verify every member of `ge` is a valid epilogue op over
                    // `r0->y->shape` (or a scalar constant ArrayOp), with no
                    // reductions, no control edges to/from `gr`, and matching
                    // precision/backend.
                    bool valid_epilogue = true;
                    bool ge_all_cast = true;
                    bool ge_has_half = is_half(y) || (half_union[gr] & 1) || (half_union[ge] & 1);
                    for (int m = gm_head[ge]; m >= 0 && valid_epilogue; m = gm_next[m]) {
                        Op* o = ops[m];
                        if (!reduce_epilogue_consumer_allowed(o)) {
                            valid_epilogue = false;
                            break;
                        }
                        if (!(o->is_op(op_ids::unary())
                                && static_cast<UnaryOp*>(o)->ns == ns_cast)) {
                            ge_all_cast = false;
                        }
                        if (o->float32_precision != r0->float32_precision) {
                            valid_epilogue = false;
                            break;
                        }
                        if (!uniform_backend && op_backend[m] != gr_backend) {
                            valid_epilogue = false;
                            break;
                        }
                        Var* out = o->outputs().front();
                        if (is_half(out)) ge_has_half = true;
                        const bool is_scalar_array = (out->num == 1 && o->is_op(op_ids::array()));
                        if (!is_scalar_array && out->shape != r0->y->shape) {
                            valid_epilogue = false;
                            break;
                        }
                        for (auto ie : o->_inputs) {
                            Var* iv = ie.node->var();
                            if (!iv) continue;
                            if (ie.reverse().index < 0) {
                                Op* prod = iv->input();
                                if (prod && prod->tflag == tt
                                        && find_father(prod->batch_index_at(tt)) == gr) {
                                    valid_epilogue = false;
                                    break;
                                }
                                continue;
                            }
                            if (iv->tflag == tt && iv->flag(VarFlags::_stop_fuse)) {
                                Op* prod = iv->input();
                                if (prod && prod->tflag == tt
                                        && find_father(prod->batch_index_at(tt)) == gr) {
                                    valid_epilogue = false;
                                    break;
                                }
                            }
                        }
                        for (auto ooe : out->_outputs) {
                            if (ooe.node->op()->tflag == tt
                                    && find_father(ooe.node->op()->batch_index_at(tt)) == gr) {
                                valid_epilogue = false;
                                break;
                            }
                        }
                    }
                    if (bf16_add_fast_cuda && ge_all_cast) valid_epilogue = false;
                    if (!valid_epilogue) continue;
                    // Also check no control edge from any op in `gr` to `ge`.
                    for (int m = gm_head[gr]; m >= 0 && valid_epilogue; m = gm_next[m]) {
                        for (auto ooe : ops[m]->_outputs) {
                            Var* v = ooe.node->var();
                            if (!v || v->tflag != tt) continue;
                            for (auto co : v->_outputs) {
                                if (co.index < 0 && co.node->op()->tflag == tt
                                        && find_father(co.node->op()->batch_index_at(tt)) == ge) {
                                    valid_epilogue = false;
                                    break;
                                }
                            }
                            if (!valid_epilogue) break;
                        }
                    }
                    if (!valid_epilogue) continue;

                    const int merged_size = group_size[gr] + group_size[ge];
                    if (fuse_op_hard_limit > 0 && merged_size > fuse_op_hard_limit) continue;
                    if (ge_has_half && fuse_op_limit > 0 && merged_size > fuse_op_limit) continue;
                    if (reaches_via_third(gr, ge) || reaches_via_third(ge, gr)) continue;

                    father[ge] = gr;
                    group_size[gr] = merged_size;
                    half_union[gr] |= half_union[ge] | (ge_has_half ? 1 : 0) | 4;
                    if (gm_head[ge] >= 0) {
                        if (gm_tail[gr] >= 0) gm_next[gm_tail[gr]] = gm_head[ge];
                        else gm_head[gr] = gm_head[ge];
                        gm_tail[gr] = gm_tail[ge];
                        gm_head[ge] = gm_tail[ge] = -1;
                    }
                }
            }
        }
    }

    if (V_ON(1000)) {
        for (uint i = 0; i < ops.size(); i++)
            LOGvvvv << ops[i] << fuse_level[i] << unvisited_consumers[i]
                << "group" << find_father(i) << "bounded" << (int)bounded[i];
    }
    // Every op must have been dequeued exactly once. A smaller queue means the
    // walk above stopped early, i.e. the batch is not a DAG.
    ASSERTop(queue.size(), ==, ops.size());

    // Decide the fate of every var of the batch.
    for (uint i = 0; i < vars.size(); i++) {
        Var* var = vars[i];
        if (!var || var->tflag != tt) {
            var_fused[i] = 1;
            continue;
        }
        // A var on a boundary `fuse_op_limit` refused to cross is written out,
        // whatever the edges say about it.
        if (forced_material[i]) {
            var_fused[i] = 1;
            continue;
        }
        if (var_fused[i]) continue;
        int all_consumers_fusable = 1;
        int all_consumers_reduce = 1;
        Op* producer = var->input();
        // A var in the batch need not have a producer: a leaf has none, and so
        // does one whose producer edge `release_inputs` has removed -- which is
        // what a materialised forward followed by a second backward over the
        // retained graph reaches. Nothing in this batch writes it, so it cannot
        // be fused away, exactly like the vars above that are not in the batch
        // at all. Reading `producer->batch_index_at(tt)` off a null producer
        // segfaults in the planner, a long way from the release that caused it.
        if (!producer || producer->tflag != tt) {
            var_fused[i] = 1;
            continue;
        }
        const bool track_cross_batch_holder = (int)i >= start_var_num
            && !keep_graph && !graph_capture_recording
            && !var->flag(VarFlags::_kept) && var->holder
            && producer->type() != OpType::broadcast;
        if (track_cross_batch_holder && var->flag(VarFlags::_fused_before)) {
            var_fused[i] = 1;
            continue;
        }
        int root = find_father(producer->batch_index_at(tt));
        // Whether an op of this batch waits on the var through a control
        // edge (`order_after_readers`), whether one reads its data, and
        // whether anything outside the batch still will.
        bool ordered_before = false, read_here = false, read_later = var->holder
            || (var->flag(VarFlags::_needed_by_backward)
                && var->liveness.backward.active());
        for (auto o : var->_outputs) {
            if (o.index < 0) {
                if (o.node->op()->tflag == tt) ordered_before = true;
                continue;
            }
            auto consumer = o.node->op();
            if (consumer->tflag != tt) read_later = true;
            if (consumer->tflag == tt) {
                read_here = true;
                if (all_consumers_fusable && !edge_fusable(var, consumer, producer, 1))
                    all_consumers_fusable = 0;
                if (consumer->type() != OpType::reduce) all_consumers_reduce = 0;
                // producer and consumer landed in different fused ops, so the
                // var has to cross a kernel boundary
                if (find_father(consumer->batch_index_at(tt)) != root)
                    var_fused[i] = 1;
            }
        }
        // A var an op waits on through a control edge is materialized unless
        // every data consumer of it runs inside the producer's own group (so
        // the whole group runs before the waiting op) and nothing outside the
        // batch will read it: recomputed inside a later group or read later,
        // it would read inputs the waiting in-place op may have overwritten.
        const bool needed_by_bwd = var->flag(VarFlags::_needed_by_backward)
            && var->liveness.backward.active();
        const bool fused_reduce_epilogue_var = fuse_reduce_epilogue
            && producer->type() == OpType::reduce
            && producer->is_op(op_ids::reduce())
            && read_here && var_fused[i] == 0
            && !var->flag(VarFlags::_stop_fuse)
            && !var->flag(VarFlags::_out_hint)
            && !needed_by_bwd
            && !ordered_before;
        if (fused_reduce_epilogue_var) {
            // Every in-batch consumer of this reduction output landed in the
            // same fused reduce+epilogue kernel, and backward does not save it:
            // keep var_fused[i] == 0 so it stays in a register with zero
            // intermediate allocation.
        } else if (all_consumers_fusable == 0 || var->flag(VarFlags::_out_hint)
                || (ordered_before && (var_fused[i] || !read_here || read_later))) {
            var_fused[i] = 1;
        } else if (var_fused[i]) {
            // The var crosses a kernel boundary but every individual edge is
            // fusable, so the producer may instead be recomputed inside each
            // consumer kernel ("sharing"). Decide how cheap that recompute is.
            // Never mark a non-constant output leaving a fused reduce+epilogue
            // group (half_union bit 2) as shared: build_exec_plan's sharegraph
            // walks backward through var_fused == 0 edges and would pull the
            // ReduceOp + epilogue into a downstream kernel (e.g. a second
            // reduction).
            if ((half_union[root] & 4) && !producer->_inputs.empty())
                var_fused[i] = 1;
            else if (producer->type() == OpType::broadcast || all_consumers_reduce ||
                var->flag(VarFlags::_force_fuse))
                var_fused[i] = 3;
            else {
                if (var->dtype() == ns_bool || producer->inputs().size() > 2)
                    var_fused[i] = 1;
                else if (producer->inputs().size() == 2) {
                    auto a = producer->inputs().front()->input();
                    auto b = producer->inputs().back()->input();
                    if ((a && a->type() == OpType::broadcast) ||
                        (b && b->type() == OpType::broadcast))
                        var_fused[i] = 2;
                    else
                        var_fused[i] = 1;
                } else
                    var_fused[i] = 2;
            }
        }
        if (track_cross_batch_holder && var_fused[i] != 1)
            var->set_flag(VarFlags::_fused_before);
    }
    // the batch's input vars already exist in memory
    for (int i = 0; i < start_var_num; i++) var_fused[i] = 1;
}

} // jittor
