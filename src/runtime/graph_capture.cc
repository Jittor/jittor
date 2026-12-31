// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "runtime/graph_capture.h"
#include "runtime/graph_pool.h"
#include "runtime/executor_entry.h"
#include "runtime/async_exec.h"
#include "runtime/backend_streams.h"
#include "runtime/backend.h"
#include "runtime/device.h"
#include "mem/allocator.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/launch_diagnostics.h"
#include <unordered_map>
#include <sstream>
#include <unordered_set>
#include "core/var.h"
#include "core/op.h"
#include "ops/op_register.h"
#include "ops/composite/tape_op.h"
#include "ops/composite/device_copy_op.h"
#include "ops/composite/where_op.h"
#include "ops/composite/indexed_storage_write_op.h"
#include "core/executor.h"
#include <limits>

namespace jittor {

DECLARE_FLAG(int, keep_graph);

bool graph_capture_supported() { return backend_graph_supported(); }

// The frees each live recording holds, by handle; see `capture_held_frees`.
// Destroying an entry performs them.
static std::unordered_map<int64, vector<Allocation>> held_by_graph;

// The leaves each recording reads and where they were; see `graph_bind_leaves`.
// Native liveness pins are enumerated for graph_check below; creating a
// second VarHolder would overwrite the Var's primary holder representative.
struct RecordedMutation {
    uint64 op_id;
    VarPtr target;
};

struct GraphLeaves {
    vector<VarPtr> vars;
    vector<void*> addresses;
    vector<RecordedMutation> mutated_targets;
};
static std::unordered_map<int64, GraphLeaves> leaves_by_graph;
static vector<RecordedMutation> recording_mutated_targets;


// Host work is never silently frozen. A closed CPU/H2D prefix, or an admitted
// read-only device expression ending in dynamic Where indices, runs outside
// recording on every launch. Its device outputs are guarded batch boundaries.
struct HostPrefix {
    // Analysis is borrowed only. Once accepted, roots own every pending
    // ancestor through its unchanged graph edges; cpu_vars adds no pins and
    // must not change which intermediates the fuser materializes.
    vector<Var*> roots;
    vector<Var*> cpu_vars;
    vector<VarPtr> root_owners;
    std::unordered_set<Node*> boundaries;
    vector<void*> boundary_addresses;
    vector<NanoVector> boundary_shapes;
    vector<Var*> dynamic_roots;
    int64 bytes = 0;
};
static unique_ptr<HostPrefix> recording_host_prefix;
static std::unordered_map<int64, unique_ptr<HostPrefix>> host_prefix_by_graph;
static std::unordered_map<int64, unique_ptr<HostPrefix>> step_shape_prefixes;
static int64 next_step_shape_prefix = 1;

bool graph_capture_host_leaf(Node* node) {
    return graph_capture_recording && recording_host_prefix
        && recording_host_prefix->boundaries.count(node);
}

namespace {
bool host_prefix_builtin(Op* op) {
    // An explicit inventory of ordinary tensor math, not a purity assertion
    // from placement or _is_constant. In particular code/random/foreign ops
    // must not be pulled across a recording boundary.
    static const std::unordered_set<string> names{
        "array", "unary", "binary", "ternary", "broadcast_to", "reduce",
        "reindex", "reindex_reduce", "reshape", "transpose", "getitem",
        "setitem", "index", "concat", "contiguous", "clone", "copy", "fuse_transpose", "fast_gather"};
    return names.count(op->name());
}

bool explicit_cpu(Var* value) {
    return value->placement.explicit_backend
        && value->placement.device.backend == BackendId::Cpu
        && (!value->allocator || !value->allocator->is_cuda());
}

bool add_prefix_bytes(HostPrefix& prefix, Var* value) {
    if (value->num < 0) return false;
    const int64 size = value->storage_span_bytes();
    if (size < 0 || prefix.bytes > std::numeric_limits<int64>::max() - size)
        return false;
    prefix.bytes += size;
    return true;
}

bool collect_cpu_prefix(Var* root, HostPrefix& prefix,
                        std::unordered_set<Var*>& seen) {
    vector<Var*> stack{root};
    while (!stack.empty()) {
        Var* value = stack.back();
        stack.pop_back();
        if (!seen.insert(value).second) continue;
        // Finished leaves count too: a CPU operation must not hide an input
        // still placed on an accelerator, even when it has a host mirror.
        if (!explicit_cpu(value) || !add_prefix_bytes(prefix, value)) {
            LOGvv << "Host-prefix CPU placement/size declined" << value
                  << "backend" << int(value->placement.device.backend)
                  << "explicit" << value->placement.explicit_backend;
            return false;
        }
        prefix.cpu_vars.push_back(value);
        Op* op = value->input();
        if (value->is_finished() || !op) continue;
        const auto* copy = dynamic_cast<DeviceCopyOp*>(op);
        const bool cpu_copy = copy && copy->device < 0 && explicit_cpu(copy->x);
        if (op->executes_on_accelerator()
                || (op->flag(OpFlags::_manual_device) && !cpu_copy)
                || op->flag(OpFlags::_has_gopt) || (!cpu_copy && !host_prefix_builtin(op))) {
            LOGvv << "Host-prefix CPU operator declined" << op->name()
                  << "accelerator" << op->executes_on_accelerator()
                  << "manual" << op->flag(OpFlags::_manual_device)
                  << "gopt" << op->flag(OpFlags::_has_gopt)
                  << "copy target" << (copy ? copy->device : -99)
                  << "copy source backend" << (copy ? int(copy->x->placement.device.backend) : -99);
            if (copy) {
                LOGvv << "Host-prefix declined copy source" << copy->x
                      << "producer" << (copy->x->input() ? copy->x->input()->name() : "finished leaf");
                LaunchOrigin origin;
                if (runtime_launch_history().origin(op->launch_origin, origin))
                    LOGvv << "Host-prefix declined copy origin" << origin.file << origin.line;
            }
            return false;
        }
        for (Var* input : op->inputs()) stack.push_back(input);
    }
    return true;
}

// CUDA Where / fast_nonzero produce data-dependent coordinate extents and
// synchronize the count back to the host, so they must run in the dynamic
// host prefix outside CUDA Graph recording under the same shape guard.
Var* dynamic_where_condition(Op* op) {
    if (auto* where = dynamic_cast<WhereOp*>(op)) return where->cond;
    if (op->executes_on_accelerator()) {
        const auto cub_where = op_registry().definition("cub_where", false);
        if (cub_where && op->is_op(cub_where->id)) return *op->inputs().begin();
        const auto fast_nz = op_registry().definition("fast_nonzero", false);
        if (fast_nz && op->is_op(fast_nz->id)) return *op->inputs().begin();
    }
    return nullptr;
}

bool include_dynamic_where(HostPrefix& prefix, Op* op, Var* condition) {
    if (!op->executes_on_accelerator() || condition->num < 0) return false;
    for (Var* output : op->outputs()) {
        if (!prefix.boundaries.insert(output).second) continue;
        // Compaction allocates for the capacity of the mask. Retain nested
        // coordinate outputs too, so their extents are checked before replay
        // even when the outer selection returns the same number of entries.
        int64 cols = (output->shape.size() == 2 && output->shape[1] > 1) ? output->shape[1] : 1;
        int64 elem_bytes = cols * output->dsize();
        if (condition->num > (std::numeric_limits<int64>::max()
                - prefix.bytes) / elem_bytes) return false;
        prefix.bytes += condition->num * elem_bytes;
        prefix.roots.push_back(output);
        prefix.dynamic_roots.push_back(output);
    }
    return true;
}

bool collect_dynamic_prefix(Var* root, HostPrefix& prefix,
                            std::unordered_set<Var*>& seen) {
    vector<Var*> stack{root};
    while (!stack.empty()) {
        Var* value = stack.back();
        stack.pop_back();
        if (!seen.insert(value).second) continue;
        // Only read-only device tensor expressions may move before the
        // recording. In particular an update, random draw or opaque kernel
        // must not execute here before the training step is admitted.
        if ((value->placement.explicit_backend
                && value->placement.device.backend == BackendId::Cpu)
                || !add_prefix_bytes(prefix, value)) {
            LOGvv << "Dynamic-prefix placement/size declined" << value;
            return false;
        }
        Op* op = value->input();
        if (value->is_finished() || !op) continue;
        if (Var* condition = dynamic_where_condition(op)) {
            if (!include_dynamic_where(prefix, op, condition)) return false;
            stack.push_back(condition);
            continue;
        }
        static OpId fast_gather_id = 0;
        if (!fast_gather_id && has_op("fast_gather"))
            fast_gather_id = get_op_id("fast_gather");
        const bool read_only_optimizer = op->is_storage_view()
            || ((op->is_op(op_ids::getitem()) || op->is_op(fast_gather_id))
                && !op->flag(OpFlags::_grads));
        if (!op->executes_on_accelerator() || op->flag(OpFlags::_manual_device)
                || (op->flag(OpFlags::_has_gopt) && !read_only_optimizer) || !host_prefix_builtin(op)
                || op->is_op(op_ids::setitem())) {
            LOGvv << "Dynamic-prefix operator declined" << op->name()
                  << "accelerator" << op->executes_on_accelerator()
                  << "manual" << op->flag(OpFlags::_manual_device)
                  << "gopt" << op->flag(OpFlags::_has_gopt);
            return false;
        }
        for (Var* input : op->inputs()) stack.push_back(input);
    }
    return true;
}

unique_ptr<HostPrefix> find_host_prefix(const vector<VarHolder*>& roots, bool dynamic) {
    auto prefix = std::make_unique<HostPrefix>();
    std::unordered_set<Var*> seen, cpu_seen, dynamic_seen;
    vector<Var*> stack;
    for (auto* holder : roots) stack.push_back(holder->var);
    while (!stack.empty()) {
        Var* value = stack.back();
        stack.pop_back();
        if (!seen.insert(value).second) continue;
        Op* op = value->input();
        if (value->is_finished() || !op) continue;
        if (Var* condition = dynamic_where_condition(op)) {
            if (!dynamic || !collect_dynamic_prefix(condition, *prefix, dynamic_seen)
                    || !include_dynamic_where(*prefix, op, condition))
                return nullptr;
            continue;
        }
        auto* copy = dynamic_cast<DeviceCopyOp*>(op);
        if (copy && copy->device >= 0 && explicit_cpu(copy->x)) {
            // No implicit migration or aliased host view enters the recording.
            // The explicit copy owns a distinct device destination.
            if (value != copy->y || !value->placement.explicit_backend
                    || value->placement.device.backend == BackendId::Cpu
                    || !collect_cpu_prefix(copy->x, *prefix, cpu_seen)
                    || !add_prefix_bytes(*prefix, value)) return nullptr;
            prefix->roots.push_back(value);
            prefix->boundaries.insert(value);
            continue;
        }
        if (!op->executes_on_accelerator() && !graph_capture_launches_nothing(op)) {
            LOGvv << "Host-prefix uncovered host operator" << op->name() << value;
            return nullptr;
        }
        for (Var* input : op->inputs()) stack.push_back(input);
    }
    if (prefix->roots.empty()) return nullptr;
    return prefix;
}

bool prefix_still_cpu(const HostPrefix& prefix) {
    for (const auto& value : prefix.cpu_vars)
        if (!explicit_cpu(value)) return false;
    return true;
}

void run_prefix_roots(const vector<Var*>& roots) {
    struct KeepGraph {
        int previous;
        KeepGraph() : previous(keep_graph) { keep_graph = 1; }
        ~KeepGraph() { keep_graph = previous; }
    } keep;
    // Strong sync: no unrelated pending graph or bystander side effect.
    runtime_executor().run_sync(roots, false, false);
}

bool prefix_boundaries_match(const HostPrefix& prefix) {
    for (size_t i = 0; i < prefix.roots.size(); ++i)
        if (prefix.roots[i]->mem_ptr != prefix.boundary_addresses[i]
                || prefix.roots[i]->shape != prefix.boundary_shapes[i]) return false;
    return true;
}
} // namespace

int64 graph_host_prefix_bytes(const vector<VarHolder*>& roots, bool dynamic) {
    auto prefix = find_host_prefix(roots, dynamic);
    return prefix ? prefix->bytes : -1;
}

vector<int64> graph_host_prefix_boundary_ids(const vector<VarHolder*>& roots, bool dynamic) {
    auto prefix = find_host_prefix(roots, dynamic);
    if (!prefix) return {};
    std::unordered_set<Var*> boundary_set(prefix->roots.begin(), prefix->roots.end());
    vector<int64> ids;
    std::unordered_set<int64> emitted;
    auto record = [&](Var* v) {
        if (v && emitted.insert(v->id).second) ids.push_back(v->id);
    };
    for (Var* r : prefix->roots) record(r);
    // Also include any root that only reaches prefix boundaries/finished leaves
    // through zero-launch ops (e.g. view/reshape of a host-prefix DeviceCopyOp
    // output), so step capture copies into a dedicated graph output buffer
    // instead of aliasing prefix staging with zero recorded device work.
    for (auto* holder : roots) {
        Var* v = holder ? holder->var : nullptr;
        if (!v || emitted.count(v->id)) continue;
        vector<Var*> stack{v};
        std::unordered_set<Var*> visited;
        bool hits_boundary = false;
        bool has_device_launch = false;
        while (!stack.empty()) {
            Var* cur = stack.back();
            stack.pop_back();
            if (!visited.insert(cur).second) continue;
            if (boundary_set.count(cur)) {
                hits_boundary = true;
                continue;
            }
            Op* op = cur->input();
            if (cur->is_finished() || !op) continue;
            if (!graph_capture_launches_nothing(op)) {
                has_device_launch = true;
                break;
            }
            for (Var* inp : op->inputs()) stack.push_back(inp);
        }
        if (hits_boundary && !has_device_launch) record(v);
    }
    return ids;
}

bool graph_dynamic_condition_supported(Var* condition) {
    HostPrefix prefix;
    std::unordered_set<Var*> seen;
    return collect_dynamic_prefix(condition, prefix, seen);
}

vector<int64> gradient_producer_orders(const vector<VarHolder*>& gradients) {
    ExecutorEntryScope entry;
    // Creation IDs are not a readiness order: autograd can create a gradient
    // early even though it depends on the entire backward. Sending its
    // bucket first then blocks every following collective. Rank dependencies
    // instead, memoizing shared subgraphs across all gradients. This is warmup
    // metadata only; it does not evaluate a tensor or change the graph.
    std::unordered_map<Var*, int64> depth;
    std::unordered_set<Var*> visiting;
    vector<std::pair<Var*, bool>> stack;
    vector<int64> result;
    for (auto* holder : gradients) {
        stack.emplace_back(holder->var, false);
        while (!stack.empty()) {
            auto frame = stack.back();
            stack.pop_back();
            Var* value = frame.first;
            if (depth.count(value)) continue;
            Op* op = value->input();
            if (value->is_finished() || !op) {
                depth[value] = 0;
                continue;
            }
            if (frame.second) {
                int64 prior = 0;
                for (Var* input : op->inputs()) prior = std::max(prior, depth.at(input));
                depth[value] = prior + !(op->is_storage_view() || dynamic_cast<TapeOp*>(op));
                visiting.erase(value);
                continue;
            }
            USER_CHECK(visiting.insert(value).second)
                << "gradient readiness metadata encountered a dependency cycle";
            stack.emplace_back(value, true);
            for (Var* input : op->inputs())
                if (!depth.count(input)) stack.emplace_back(input, false);
        }
        result.push_back(depth.at(holder->var));
    }
    return result;
}

int64 step_shape_prefix_create(const vector<VarHolder*>& roots) {
    ExecutorEntryScope entry;
    // Shape specialization is also present in executor replay, before any
    // device recording exists or when recording is disabled/budget-limited.
    std::unordered_set<Var*> seen;
    vector<Var*> stack;
    auto prefix = std::make_unique<HostPrefix>();
    std::unordered_set<Var*> conditions;
    for (auto* holder : roots) stack.push_back(holder->var);
    while (!stack.empty()) {
        Var* value = stack.back(); stack.pop_back();
        if (!seen.insert(value).second) continue;
        Op* op = value->input();
        if (value->is_finished() || !op) continue;
        if (Var* condition = dynamic_where_condition(op)) {
            if (!collect_dynamic_prefix(condition, *prefix, conditions)
                    || !include_dynamic_where(*prefix, op, condition)) return -1;
            continue;
        }
        for (Var* input : op->inputs()) stack.push_back(input);
    }
    if (prefix->dynamic_roots.empty()) return 0;
    // Only the read-only dynamic subgraph is needed before optimizer hooks.
    // CPU/H2D roots can depend on the hooks and belong to the normal replay.
    prefix->roots = prefix->dynamic_roots;
    prefix->cpu_vars.clear();
    prefix->boundaries.clear();
    for (Var* value : prefix->roots) {
        prefix->root_owners.emplace_back(value);
        prefix->boundaries.insert(value);
    }
    const int64 token = next_step_shape_prefix++;
    step_shape_prefixes[token] = std::move(prefix);
    return token;
}

void step_shape_prefix_seal(int64 token) {
    ExecutorEntryScope entry;
    auto found = step_shape_prefixes.find(token);
    USER_CHECK(found != step_shape_prefixes.end()) << "Unknown step shape prefix";
    auto& prefix = *found->second;
    prefix.boundary_shapes.clear();
    for (Var* value : prefix.roots) {
        USER_CHECK(value->num >= 0) << "A captured dynamic extent is unresolved";
        prefix.boundary_shapes.push_back(value->shape);
    }
}

bool step_shape_prefix_check(int64 token) {
    ExecutorEntryScope entry;
    auto found = step_shape_prefixes.find(token);
    USER_CHECK(found != step_shape_prefixes.end()) << "Unknown step shape prefix";
    auto& prefix = *found->second;
    USER_CHECK(prefix.roots.size() == prefix.boundary_shapes.size())
        << "A step shape prefix must be sealed after its first execution";
    for (Var* value : prefix.roots)
        if (value->is_finished()) return false;
    graph_wait();
    run_prefix_roots(prefix.roots);
    for (size_t i=0; i<prefix.roots.size(); ++i)
        if (prefix.roots[i]->shape != prefix.boundary_shapes[i]) return false;
    return true;
}

void step_shape_prefix_release(int64 token) {
    ExecutorEntryScope entry;
    step_shape_prefixes.erase(token);
}

vector<Var*> graph_capture_held_vars() {
    vector<Var*> roots;
    for (const auto& item : leaves_by_graph) {
        for (const auto& value : item.second.vars) roots.push_back(value.ptr);
        for (const auto& entry : item.second.mutated_targets) roots.push_back(entry.target.ptr);
    }
    for (const auto& entry : recording_mutated_targets) roots.push_back(entry.target.ptr);
    auto prefix_roots = [&](const HostPrefix& prefix) {
        for (const auto& value : prefix.root_owners) roots.push_back(value.ptr);
    };
    if (recording_host_prefix) prefix_roots(*recording_host_prefix);
    for (const auto& item : host_prefix_by_graph) prefix_roots(*item.second);
    for (const auto& item : step_shape_prefixes) prefix_roots(*item.second);
    // Preserve duplicates: two actual native pins mean two liveness claims.
    return roots;
}

void graph_record_mutated_storage(uint64 op_id, Var* target) {
    if (!graph_capture_recording || !target) return;
    for (const auto& entry : recording_mutated_targets) {
        if (entry.op_id && entry.op_id == op_id) return;
    }
    recording_mutated_targets.push_back({op_id, VarPtr(target)});
}

void graph_bind_leaves(int64 graph, const vector<VarHolder*>& roots,
                       const vector<VarHolder*>& exclude_leaves) {
    GraphLeaves leaves;
    auto existing = leaves_by_graph.find(graph);
    if (existing != leaves_by_graph.end())
        leaves.mutated_targets = std::move(existing->second.mutated_targets);
    struct ExcludedSpan {
        Allocator* allocator;
        size_t allocation;
        uint64 lo;
        uint64 hi;
    };
    auto extract_span = [](Var* v, ExcludedSpan& out) -> bool {
        const int64 span = v->storage_span_bytes();
        if (!v->allocator || !v->allocation || span <= 0) return false;
        const uint64 lo = static_cast<uint64>(v->storage_offset_bytes);
        const uint64 uspan = static_cast<uint64>(span);
        if (uspan > std::numeric_limits<uint64>::max() - lo) return false;
        out = {v->allocator, v->allocation, lo, lo + uspan};
        return true;
    };
    std::unordered_set<Var*> excluded;
    vector<ExcludedSpan> excluded_spans;
    excluded_spans.reserve(exclude_leaves.size());
    for (auto* holder : exclude_leaves) {
        if (!holder || !holder->var) continue;
        Var* ev = holder->var;
        excluded.insert(ev);
        ExcludedSpan es;
        if (extract_span(ev, es)) excluded_spans.push_back(es);
    }
    auto is_excluded = [&](Var* v) -> bool {
        if (excluded.count(v)) return true;
        ExcludedSpan vs;
        if (!excluded_spans.empty() && extract_span(v, vs)) {
            for (const auto& es : excluded_spans) {
                if (vs.allocator == es.allocator && vs.allocation == es.allocation
                        && vs.lo >= es.lo && vs.hi <= es.hi)
                    return true;
            }
        }
        return false;
    };
    std::unordered_set<Var*> seen;
    std::unordered_set<Op*> seen_ops;
    vector<Var*> stack;
    for (auto* holder : roots)
        if (seen.insert(holder->var).second) stack.push_back(holder->var);
    while (stack.size()) {
        Var* v = stack.back();
        stack.pop_back();
        Op* op = v->input();
        auto prefix = host_prefix_by_graph.find(graph);
        const bool boundary = prefix != host_prefix_by_graph.end()
            && prefix->second->boundaries.count(v);
        // A kept ArrayOp may already have placed its constant during warmup.
        // Recording skips that producer. Pin its bytes even when the caller
        // drops the kept graph immediately after binding (e.g. VJP seeds).
        if (v->is_finished() || !op || boundary || (v->mem_ptr && op->is_op(op_ids::array()))) {
            if (!is_excluded(v)) {
                leaves.vars.emplace_back(v);
                leaves.addresses.push_back(v->mem_ptr);
            }
            continue;
        }
        if (seen_ops.insert(op).second) {
            if (auto* store = dynamic_cast<IndexedStorageWriteOp*>(op)) {
                if (store->x) {
                    bool already_recorded = false;
                    for (const auto& entry : leaves.mutated_targets) {
                        if (entry.op_id && entry.op_id == store->mutation_id) {
                            already_recorded = true;
                            break;
                        }
                    }
                    if (!already_recorded)
                        leaves.mutated_targets.push_back({store->mutation_id, VarPtr(store->x)});
                }
            }
            for (Var* in : op->inputs())
                if (seen.insert(in).second) stack.push_back(in);
        }
    }
    leaves_by_graph[graph] = std::move(leaves);
}

void graph_note_mutated_storage(int64 graph) {
    auto found = leaves_by_graph.find(graph);
    if (found == leaves_by_graph.end()) return;
    const auto& leaves = found->second;
    for (const auto& entry : leaves.mutated_targets) {
        entry.target.ptr->note_storage_mutation();
        if (entry.target.ptr->autograd_alias && entry.target.ptr->autograd_alias->version)
            ++*entry.target.ptr->autograd_alias->version;
    }
}

bool graph_leaves_moved(int64 graph) {
    auto found = leaves_by_graph.find(graph);
    if (found == leaves_by_graph.end()) return false;
    auto& leaves = found->second;
    for (size_t i = 0; i < leaves.vars.size(); i++)
        if (leaves.vars[i]->mem_ptr != leaves.addresses[i]) return true;
    return false;
}

bool graph_capture_recording = false;
bool graph_capture_saw_host_work = false;

static string graph_capture_refusal_reason;
static bool graph_capture_refusal_retryable = false;

bool graph_capture_active() { return graph_capture_recording; }

void graph_capture_refuse(const string& reason, bool retryable) {
    if (!graph_capture_recording) return;
    if (!graph_capture_saw_host_work || graph_capture_refusal_reason.empty()) {
        graph_capture_refusal_reason = reason;
        graph_capture_refusal_retryable = retryable;
    }
    graph_capture_saw_host_work = true;
}

string graph_capture_refusal() {
    if (graph_capture_refusal_reason.empty()) return "";
    return (graph_capture_refusal_retryable ? "retryable: " : "") + graph_capture_refusal_reason;
}

bool graph_capture_launches_nothing(Op* op) {
    return op->is_storage_view() || op->is_op(op_ids::array())
        || dynamic_cast<TapeOp*>(op) || dynamic_cast<Tapes*>(op);
}

string graph_host_work(const vector<VarHolder*>& roots) {
    std::unordered_set<Var*> seen;
    vector<Var*> stack;
    for (auto* holder : roots)
        if (seen.insert(holder->var).second) stack.push_back(holder->var);
    while (stack.size()) {
        Var* v = stack.back();
        stack.pop_back();
        Op* op = v->input();
        if (v->is_finished() || !op) continue;
        if (dynamic_where_condition(op)
                || (!op->executes_on_accelerator() && !graph_capture_launches_nothing(op))) {
            std::stringstream ss;
            ss << op->name() << v->shape;
            return ss.str();
        }
        for (Var* in : op->inputs())
            if (seen.insert(in).second) stack.push_back(in);
    }
    return "";
}

// A batch running on the worker thread (runtime/async_exec.h) is finished
// first, and this thread's stream ordered after it: a recording must not take
// the worker's launches in, nor a launch run ahead of what it reads.
static void join_async_batch() {
    async_exec_wait();
    backend_compute_stream_acquire();
}

bool graph_capture_begin() {
    join_async_batch();
    if (!backend_graph_capture_begin()) return false;
    begin_capture_hold();
    recording_mutated_targets.clear();
    graph_capture_recording = true;
    graph_capture_saw_host_work = false;
    graph_capture_refusal_reason.clear();
    graph_capture_refusal_retryable = false;
    return true;
}

bool graph_capture_begin_host_prefix(const vector<VarHolder*>& roots, bool dynamic) {
    USER_CHECK(!graph_capture_recording && !recording_host_prefix)
        << "A graph capture is already active";
    auto prefix = find_host_prefix(roots, dynamic);
    if (!prefix) return false;
    for (Var* value : prefix->roots) prefix->root_owners.emplace_back(value);
    // Publish native pins before any run_sync/graph_check can observe them.
    // recording is still false, so the CPU prefix itself is not cut.
    recording_host_prefix = std::move(prefix);
    try {
        join_async_batch();
        // The preceding graph/copy-out must finish before staging is reused.
        // All-device recordings never take this path or its extra wait.
        graph_wait();
        run_prefix_roots(recording_host_prefix->roots);
        if (!prefix_still_cpu(*recording_host_prefix) || !graph_capture_begin()) {
            recording_host_prefix.reset();
            return false;
        }
        for (Var* root : recording_host_prefix->roots) {
            recording_host_prefix->boundary_addresses.push_back(root->mem_ptr);
            recording_host_prefix->boundary_shapes.push_back(root->shape);
        }
        return true;
    } catch (...) {
        recording_host_prefix.reset();
        throw;
    }
}

int64 graph_capture_end() {
    int64 graph;
    try {
        // Let the backend report why recording failed while refusal is active.
        graph = reinterpret_cast<int64>(backend_graph_capture_end());
    } catch (...) {
        graph_capture_recording = false;
        recording_mutated_targets.clear();
        recording_host_prefix.reset();
        auto held = end_capture_hold();
        throw;
    }
    graph_capture_recording = false;
    if (graph_capture_saw_host_work && graph_capture_refusal_reason.empty())
        graph_capture_refusal_reason = "host work ran inside the recording";
    if (graph && graph_capture_saw_host_work) {
        // Host work ran once, now, and a launch would not repeat it.
        backend_graph_release(reinterpret_cast<void*>(graph));
        graph = 0;
    }
    // Out of the pools' reach before anything is freed; without a graph to
    // own them, the held blocks are freed right here.
    auto held = end_capture_hold();
    if (graph) {
        graph_pool_capture_complete(graph, held);
        held_by_graph[graph] = std::move(held);
        if (!recording_mutated_targets.empty())
            leaves_by_graph[graph].mutated_targets = std::move(recording_mutated_targets);
        recording_mutated_targets.clear();
        if (recording_host_prefix)
            host_prefix_by_graph[graph] = std::move(recording_host_prefix);
    } else {
        recording_mutated_targets.clear();
        recording_host_prefix.reset();
    }
    return graph;
}

bool graph_prepare_host_prefix(int64 graph, bool dynamic_only) {
    auto found = host_prefix_by_graph.find(graph);
    USER_CHECK(found != host_prefix_by_graph.end()) << "Graph has no host prefix";
    join_async_batch();
    // Only synchronize the device when CPU staging buffers are about to be
    // overwritten by the host; pure-device dynamic prefixes execute in stream
    // order on the compute stream after the preceding graph launch.
    if (!found->second->cpu_vars.empty())
        graph_wait();
    for (Var* value : found->second->dynamic_roots)
        if (value->is_finished()) return false;
    if (!prefix_still_cpu(*found->second)) return false;
    // Shape preflight precedes optimizer hooks. CPU/H2D work can depend on
    // those hooks' live scalars, so defer it to the actual launch instead of
    // redundantly executing and transferring it during shape preflight too.
    const auto& roots = dynamic_only ? found->second->dynamic_roots : found->second->roots;
    if (!roots.empty()) run_prefix_roots(roots);
    // Check AFTER the CPU computation/H2D copy. The recorded device graph
    // must never launch using an address that its prefix just replaced.
    if (!prefix_still_cpu(*found->second) || graph_leaves_moved(graph)) return false;
    // The low-level begin/end/launch API must be safe even if a caller has
    // not bound the remaining graph leaves through graph_bind_leaves.
    return prefix_boundaries_match(*found->second);
}

bool graph_has_dynamic_prefix(int64 graph) {
    auto found = host_prefix_by_graph.find(graph);
    return found != host_prefix_by_graph.end() && !found->second->dynamic_roots.empty();
}

bool graph_launch_host_prefix(int64 graph) {
    const int dev = current_device();
    LegacyPerThreadStreamRelayScope ptds_relay(dev);
    if (!graph_prepare_host_prefix(graph)) {
        ptds_relay.finish();
        return false;
    }
    note_graph_launch_begin();
    backend_graph_launch(reinterpret_cast<void*>(graph));
    note_graph_launch_end();
    graph_note_mutated_storage(graph);
    if (dev >= 0 && dev < 64)
        backend_compute_stream_release(1ull << dev);
    ptds_relay.finish();
    return true;
}

void graph_launch(int64 graph) {
    ExecutorEntryScope entry;
    int64 pool_scope = graph_pool_enter_launch(graph);
    try {
        const int dev = current_device();
        LegacyPerThreadStreamRelayScope ptds_relay(dev);
        // Low-level callers cannot bypass the required CPU prefix either.
        if (host_prefix_by_graph.count(graph)) {
            USER_CHECK(graph_launch_host_prefix(graph))
                << "A host prefix or graph leaf moved; the recording must be released";
            ptds_relay.finish();
            graph_pool_leave_launch(pool_scope);
            return;
        }
        // Counted, and traced when a step trace is open: a replayed step runs no
        // executor batch, so without this record its profile is simply empty.
        join_async_batch();
        note_graph_launch_begin();
        backend_graph_launch(reinterpret_cast<void*>(graph));
        note_graph_launch_end();
        graph_note_mutated_storage(graph);
        if (dev >= 0 && dev < 64)
            backend_compute_stream_release(1ull << dev);
        ptds_relay.finish();
    } catch (...) {
        graph_pool_leave_launch(pool_scope);
        throw;
    }
    graph_pool_leave_launch(pool_scope);
}

void graph_wait() {
    async_exec_wait();
    if (backend_graph_supported())
        backend_synchronize({accelerator_backend_id(), current_device()});
}

namespace {
bool constant_fold_pure_op(Op* op) {
    if (!op || op->outputs().size() != 1) return false;
    if (dynamic_cast<TapeOp*>(op)) return false;
    if (auto* copy = dynamic_cast<DeviceCopyOp*>(op))
        return copy->device >= 0;
    if (op->flag(OpFlags::_manual_device)) return false;
    if (op->is_op(op_ids::setitem())) {
        // Pure functional slice-write into a freshly traced pending tensor
        // (e.g. shifted-window attention masks built from zeros + slice assigns).
        return op->inputs().size() > 0 && !op->inputs().front()->is_finished();
    }
    static const std::unordered_set<string> names{
        "array", "unary", "binary", "ternary", "broadcast_to", "reduce",
        "reindex", "reindex_reduce", "reshape", "transpose", "getitem",
        "index", "concat", "contiguous", "clone", "copy", "fuse_transpose",
        "where", "cub_where", "cub_sort", "cub_cumsum", "cublas_matmul",
        "cublas_batched_matmul", "cublas_acc_matmul",
        "hipblas_matmul", "hipblas_batched_matmul", "hipblas_linear_bias",
        "rocprim_cumsum", "rocm_arg_reduce",
        "fast_cat2", "fast_cat_n", "fast_layer_norm", "fast_rms_norm",
        "fast_silu", "reinterpret_view", "safe_clip", "stack_scalars",
        "arg_reduce", "cub_arg_reduce"
    };
    return names.count(op->name());
}

bool constant_fold_trivial_op(Op* op) {
    if (!op) return true;
    return op->is_op(op_ids::array())
        || op->is_op(op_ids::broadcast_to())
        || op->is_storage_view()
        || op->is_op(get_op_id("clone"));
}
} // namespace

vector<int64> fold_graph_constants(const vector<VarHolder*>& outputs,
                                   const vector<VarHolder*>& inputs,
                                   const vector<VarHolder*>& guarded_leaves,
                                   int64 max_total_bytes,
                                   int64 max_var_bytes,
                                   const vector<VarHolder*>& pure_code) {
    ExecutorEntryScope entry;
    if (outputs.empty() || max_total_bytes <= 0 || max_var_bytes <= 0) return {};

    std::unordered_set<Var*> output_set, input_set, guarded_set, pure_code_set;
    for (auto* h : outputs) if (h && h->var) output_set.insert(h->var);
    for (auto* h : inputs) if (h && h->var) input_set.insert(h->var);
    for (auto* h : guarded_leaves) if (h && h->var) guarded_set.insert(h->var);
    for (auto* h : pure_code) if (h && h->var) pure_code_set.insert(h->var);

    // Collect reachable pending Vars in topological order (inputs before outputs)
    // and track their in-subgraph consumers.
    std::unordered_set<Var*> visited, visiting;
    vector<Var*> topo;
    std::unordered_map<Var*, vector<Op*>> consumers;
    vector<std::pair<Var*, bool>> stack;
    for (auto* h : outputs) {
        if (h && h->var && !h->var->is_finished() && h->var->input())
            stack.emplace_back(h->var, false);
    }
    while (!stack.empty()) {
        auto frame = stack.back();
        stack.pop_back();
        Var* v = frame.first;
        if (visited.count(v)) continue;
        Op* op = v->input();
        if (v->is_finished() || !op) {
            visited.insert(v);
            continue;
        }
        if (frame.second) {
            visiting.erase(v);
            visited.insert(v);
            topo.push_back(v);
            continue;
        }
        if (!visiting.insert(v).second) continue;
        stack.emplace_back(v, true);
        for (Var* in : op->inputs()) {
            consumers[in].push_back(op);
            if (!visited.count(in) && !in->is_finished() && in->input())
                stack.emplace_back(in, false);
        }
    }
    if (topo.empty()) return {};

    // Bottom-up purity and non-triviality analysis.
    std::unordered_map<Var*, bool> is_const;
    std::unordered_map<Var*, bool> has_work;
    for (Var* v : topo) {
        if (input_set.count(v)) {
            is_const[v] = false;
            has_work[v] = false;
            continue;
        }
        Op* op = v->input();
        bool pure = constant_fold_pure_op(op)
            || (op->is_op(op_ids::code()) && op->outputs().size() == 1
                && !op->flag(OpFlags::_manual_device) && pure_code_set.count(v));
        bool work = !constant_fold_trivial_op(op);
        if (pure) {
            for (Var* in : op->inputs()) {
                if (input_set.count(in)) { pure = false; break; }
                if (in->is_finished() || !in->input()) {
                    // Only fold over leaves the caller guards against
                    // replacement and in-place mutation.
                    if (!guarded_set.count(in)) { pure = false; break; }
                } else {
                    auto it = is_const.find(in);
                    if (it == is_const.end() || !it->second) { pure = false; break; }
                    if (has_work[in]) work = true;
                }
            }
        }
        is_const[v] = pure;
        has_work[v] = pure && work;
    }

    // Collect maximal constant frontier nodes directly consumed by dynamic ops.
    // Unwrap outer broadcast_to wrappers so scalar/small broadcasts stay fused
    // instead of materializing expanded buffers.
    vector<Var*> frontier;
    std::unordered_set<Var*> frontier_seen;
    int64 total_bytes = 0;
    for (Var* v : topo) {
        if (!is_const[v] || output_set.count(v)) continue;
        bool feeds_dynamic = false;
        auto cit = consumers.find(v);
        if (cit != consumers.end()) {
            for (Op* c : cit->second) {
                for (Var* out : c->outputs()) {
                    auto oit = is_const.find(out);
                    if (oit == is_const.end() || !oit->second || output_set.count(out)) {
                        feeds_dynamic = true;
                        break;
                    }
                }
                if (feeds_dynamic) break;
            }
        }
        if (!feeds_dynamic) continue;

        Var* target = v;
        while (target && !target->is_finished() && target->input()
                && target->input()->is_op(op_ids::broadcast_to())) {
            if (target->input()->inputs().size() == 0) break;
            target = target->input()->inputs().front();
        }
        if (!target || target->is_finished() || !target->input()) continue;
        if (output_set.count(target) || !is_const[target] || !has_work[target]) continue;
        if (target->input()->is_op(op_ids::array())) continue;
        if (target->num <= 0 || target->size <= 0 || target->size > max_var_bytes) continue;
        if (total_bytes > max_total_bytes - target->size) continue;
        if (frontier_seen.insert(target).second) {
            frontier.push_back(target);
            total_bytes += target->size;
        }
    }
    if (frontier.empty()) return {};

    // Only leaves read by the folded frontier need a version check on replay.
    // Find them before execution releases the frontier's producer edges.
    vector<int64> dependencies;
    vector<Var*> pending(frontier);
    visited.clear();
    while (!pending.empty()) {
        auto* value = pending.back();
        pending.pop_back();
        if (!visited.insert(value).second) continue;
        if (value->is_finished() || !value->input()) {
            if (guarded_set.count(value)) dependencies.push_back(value->id);
        } else {
            for (auto* source : value->input()->inputs()) pending.push_back(source);
        }
    }

    struct ClearKeepGraph {
        int previous;
        ClearKeepGraph() : previous(keep_graph) { keep_graph = 0; }
        ~ClearKeepGraph() { keep_graph = previous; }
    } clear_keep;
    runtime_executor().run_sync(frontier, false, false);
    return dependencies;
}

namespace {
thread_local Var* g_capture_h2d_source_var = nullptr;
} // namespace

ScopedCaptureH2DSourceVar::ScopedCaptureH2DSourceVar(Var* src)
    : prev(g_capture_h2d_source_var) {
    g_capture_h2d_source_var = src;
}

ScopedCaptureH2DSourceVar::~ScopedCaptureH2DSourceVar() {
    g_capture_h2d_source_var = prev;
}

Var* current_capture_h2d_source_var() {
    return g_capture_h2d_source_var;
}

void graph_release(int64 graph) {
    ExecutorEntryScope entry;
    backend_graph_release(reinterpret_cast<void*>(graph));
    held_by_graph.erase(graph);
    leaves_by_graph.erase(graph);
    host_prefix_by_graph.erase(graph);
    graph_pool_release_graph(graph);
}

} // jittor
