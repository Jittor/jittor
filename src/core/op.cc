// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <atomic>
#include <limits>
#include <cstring>

#include "core/node.h"
#include "core/op.h"
#include "ops/composite/setitem_op.h"
#include <algorithm>
#include <unordered_set>
#include "core/var.h"
#include "codegen/op_compiler.h"
#include "codegen/nvrtc_compiler.h"
#include "ops/composite/code_op.h"
#include "runtime/profiler/profiler.h"
#include "mem/allocator.h"
#include "mem/allocator/foreign_allocator.h"
#include "runtime/device.h"
#include "runtime/async_exec.h"
#include "runtime/jit_policy.h"
#include "runtime/tier0_ops.h"
#include "runtime/launch_diagnostics.h"
#include "bindings/pybind/py_var_tracer.h"
#include "core/exec_runner.h"
#include "core/executor.h"
#include "core/var_holder.h"
#include "core/fused_op.h"
#include "core/graph.h"
#include "core/grad.h"
#include "ops/op_register.h"
#include "ops/composite/contiguous_op.h"
#include "utils/graph_build_profile.h"
#include "runtime/rematerialization_scope.h"
#include "runtime/profiler/memory_history.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/traversal_epoch.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
EXTERN_LIB list<VarPtr> fetcher;

DECLARE_FLAG(string, cache_path);

DEFINE_FLAG(int, try_use_32bit_index, 0,
    "If not overflow, try to use 32 bit type as index type.");

DEFINE_FLAG(int, jit_cache_size, 4096,
    "Entries each of the three kernel caches keeps (jit_ops, jit_key_mapper, "
    "jit_fused_ops). Reaching it drops the least recently used entry, which "
    "costs one disk-cache lookup the next time that key comes back, not a "
    "recompile from source. These tables had no bound at all before 3.03, so a "
    "workload whose shapes keep changing grew them -- and one never-freed "
    "FusedOpContext per fused entry -- for the life of the process.");

jit_cache_map<jit_op_entry_t> jit_ops;
jit_cache_map<string> jit_key_mapper;
static std::atomic<uint64_t> g_jit_key_mapper_publish_gen{0};

uint64_t jit_key_mapper_publish_generation() {
    return g_jit_key_mapper_publish_gen.load(std::memory_order_acquire);
}

void publish_jit_key_mapping(const string& prev_key, const string& new_key) {
    jit_key_mapper.set(prev_key, new_key);
    g_jit_key_mapper_publish_gen.fetch_add(1, std::memory_order_release);
}

std::atomic<int64> Op::number_of_lived_ops{0};
std::atomic<int64> Op::number_of_created_ops{0};
std::atomic<int64> g_unresolved_layout_ops{0};
std::atomic<int64> g_pending_collective_ops{0};
std::atomic<int32> g_host_execution_scope_depth{0};

std::atomic<int32> backward_storage_read_active_count{0};

namespace {
struct ConditionalFloat32PrecisionScope {
    Float32PrecisionPolicy previous;
    explicit ConditionalFloat32PrecisionScope(Float32PrecisionPolicy policy)
        : previous(current_float32_precision_policy()) {
        if (PREDICT_BRANCH_NOT_TAKEN(previous != policy))
            set_float32_precision_policy(policy);
    }
    ~ConditionalFloat32PrecisionScope() {
        // Restore whenever the ambient policy differs from `previous` at exit,
        // preserving exact restoration even if a callback mutated policy.
        if (PREDICT_BRANCH_NOT_TAKEN(current_float32_precision_policy() != previous))
            set_float32_precision_policy(previous);
    }
    ConditionalFloat32PrecisionScope(const ConditionalFloat32PrecisionScope&) = delete;
    ConditionalFloat32PrecisionScope& operator=(const ConditionalFloat32PrecisionScope&) = delete;
};
} // namespace
struct OpThreadState {
    const BackwardStorageReadScope* backward_storage_reads = nullptr;
    int execution_target_override = -1;
    bool host_execution_forced = false;
};
static thread_local OpThreadState op_tls;

BackwardStorageReadScope::BackwardStorageReadScope(const Op* op)
    : op(op), previous(op_tls.backward_storage_reads) {
    backward_storage_read_active_count.fetch_add(1, std::memory_order_relaxed);
    op_tls.backward_storage_reads = this;
}
BackwardStorageReadScope::~BackwardStorageReadScope() {
    op_tls.backward_storage_reads = previous;
    backward_storage_read_active_count.fetch_sub(1, std::memory_order_relaxed);
}

void rebase_saved_storage_versions(Var* value) {
    if (!value) return;
    auto token = value->storage_version_token();
    uint64 version = token->value.load(std::memory_order_relaxed);
    auto rebase = [&](Op* consumer) {
        if (!consumer) return;
        for (auto& saved : consumer->saved_storage_versions)
            if (saved.original_id == value->id) {
                saved.token = token;
                saved.version = version;
            }
    };
    // The entry can belong to a consumer (the value was an op input) or to
    // the producing op itself (it saved its own output).
    rebase(value->input());
    for (Op* consumer : value->outputs()) rebase(consumer);
}

void propagate_deferred_view_saved_versions(
        Op* op, Var* source, Var* view, const StorageVersionPtr& old_token) {
    if (!op || !source || !view) return;
    auto live_token = view->peek_storage_version();
    if (!live_token || live_token == old_token) return;
    auto target_token = live_token;
    uint64 target_version = live_token->value.load(std::memory_order_relaxed);
    for (const auto& saved : op->saved_storage_versions) {
        if (saved.original_id == source->id) {
            if (saved.token) {
                target_token = saved.token;
                target_version = saved.version;
            } else {
                // Source had no storage token at construction time; initial
                // post-materialization version is 0 so later in-place writes fail.
                target_version = 0;
            }
            break;
        }
    }
    const uint64 old_version = old_token
        ? old_token->value.load(std::memory_order_relaxed) : 0;
    auto update_op = [&](Op* consumer, int64 var_id) {
        if (!consumer) return;
        for (auto& saved : consumer->saved_storage_versions) {
            if (saved.original_id != var_id) continue;
            // Only repair entries that had no token yet or held the untouched
            // provisional token replaced by this deferred share_with(). Never
            // rebase unrelated tokens or a provisional token that was mutated.
            if (!saved.token
                    || (old_token && saved.token == old_token && saved.version == old_version)) {
                saved.token = target_token;
                saved.version = target_version;
            }
        }
    };
    unordered_set<Var*> visited;
    vector<Var*> stack;
    visited.insert(view);
    stack.push_back(view);
    while (!stack.empty()) {
        Var* cur = stack.back();
        stack.pop_back();
        update_op(cur->input(), cur->id);
        for (Op* consumer : cur->outputs()) {
            update_op(consumer, cur->id);
            for (Var* out : consumer->outputs()) {
                if (!out || out->share_src != cur) continue;
                auto out_tok = out->peek_storage_version();
                // Do not overwrite or traverse past an alias that owns an
                // independent storage-version token (e.g. deferred `.data`).
                if (out_tok && (!old_token || out_tok != old_token))
                    continue;
                out->set_storage_version(live_token);
                if (visited.insert(out).second)
                    stack.push_back(out);
            }
        }
    }
}

void check_backward_storage_read_slow(Var* value) {
    auto* reads = op_tls.backward_storage_reads;
    if (!reads || !value) return;
    auto token = value->peek_storage_version();
    const bool is_inf = PREDICT_BRANCH_NOT_TAKEN(value->flag(VarFlags::_inference_tensor));
    for (auto* scope = reads; scope; scope = scope->previous) {
        if (scope->op && (!scope->read_saved_var || is_inf)) {
            const Op* op = scope->op;
            bool belongs = false;
            for (const auto& e : op->_inputs) {
                if (!e.is_control() && e.node == value) {
                    belongs = true;
                    break;
                }
            }
            if (!belongs) {
                for (const auto& e : op->_outputs) {
                    if (e.node == value) {
                        belongs = true;
                        break;
                    }
                }
            }
            if (belongs) {
                scope->read_saved_var = true;
                if (PREDICT_BRANCH_NOT_TAKEN(is_inf)) {
                    USER_CHECK(false)
                        << "Inference tensors cannot be saved for backward. Please do not use "
                           "Tensors created in inference mode in computation tracked by autograd. "
                           "To work around this, you can make a clone to get a normal tensor and "
                           "use it in autograd.";
                }
            }
        }
        if (!token) continue;
        for (const auto& saved : scope->op->saved_storage_versions) {
            if (saved.token) {
                if (saved.token == token || saved.original_id == value->id)
                    USER_CHECK(saved.token == token &&
                            saved.version == saved.token->value.load(std::memory_order_relaxed))
                        << "one of the variables needed for gradient computation has been modified by an inplace operation; saved Var"
                        << saved.original_id << "read by" << scope->op->name();
            } else if (saved.original_id == value->id || token->origin_var_id == saved.original_id) {
                USER_CHECK(token->origin_var_id == saved.original_id &&
                        token->value.load(std::memory_order_relaxed) == 0)
                    << "one of the variables needed for gradient computation has been modified by an inplace operation; saved Var"
                    << saved.original_id << "read by" << scope->op->name();
            }
        }
    }
}

// Only Ops with disabled inputs have an entry. Node flag bits record whether
// an Op has already snapshotted and provide the common no-map-lookup fast path.
struct DisabledGradientEdge {
    int64 source_id;
    bool unrecorded_view;
};

static unordered_map<int64, vector<DisabledGradientEdge>>& requires_grad_disabled_edges() {
    static auto* edges = new unordered_map<int64, vector<DisabledGradientEdge>>();
    return *edges;
}

bool lookup_requires_grad_disabled_edge(Node* source, Node* target) {
    if (target->is_var()) return false;
    const Op* op = target->op();
    const uint32_t delta = op->inline_disabled_edge_delta;
    if (delta == 0) return false;
    if (delta != Op::kDisabledEdgeSpilled)
        return op->matches_inline_disabled_edge(source->id);
    auto& edges = requires_grad_disabled_edges();
    auto found = edges.find(target->id);
    if (found == edges.end()) return false;
    for (const auto& edge : found->second)
        if (edge.source_id == source->id) return true;
    return false;
}

bool lookup_unrecorded_view_edge(Node* source, Node* target) {
    if (target->is_var()) return false;
    const Op* op = target->op();
    const uint32_t delta = op->inline_disabled_edge_delta;
    if (delta == 0) return false;
    if (delta != Op::kDisabledEdgeSpilled)
        return op->matches_inline_disabled_edge(source->id) && op->has_inline_unrecorded_view_edge();
    auto& edges = requires_grad_disabled_edges();
    auto found = edges.find(target->id);
    if (found == edges.end()) return false;
    for (const auto& edge : found->second)
        if (edge.source_id == source->id && edge.unrecorded_view) return true;
    return false;
}

int producer_fusion_role(VarHolder* value) {
    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
    const Op* op = value && value->var ? value->var->input() : nullptr;
    return op ? static_cast<int>(op->fusion_role()) : -1;
}

Op::Op() {
    rematerialization_owner = rematerialization_construction_owner();
    launch_origin = capture_launch_origin();
    if (PREDICT_BRANCH_NOT_TAKEN(capture_op_stacks.load(std::memory_order_relaxed)))
        memory_stack = capture_memory_stack();
    if (PREDICT_BRANCH_NOT_TAKEN(step_trace_mode.load(std::memory_order_relaxed) & st_ops))
        step_trace_note_op_built(this);
    float32_precision = current_float32_precision_policy();
    set_flag(OpFlags::_cpu, 1);
    // The seven amp bits are one field, so they move as one. A fresh Op starts
    // with all amp bits zero, so skip the flag update when `amp_reg == 0`.
    if (PREDICT_BRANCH_NOT_TAKEN(amp_reg != 0)) {
        set_flag(OpFlags::_prefer_32, amp_reg & ((1<<OpFlags::_amp_nbits)-1),
            OpFlags::_amp_nbits);
    }
    number_of_lived_ops.fetch_add(1, std::memory_order_relaxed);
    number_of_created_ops.fetch_add(1, std::memory_order_relaxed);
    notify_node_created(this);
}

Op::~Op() {
    if (PREDICT_BRANCH_NOT_TAKEN(has_spilled_disabled_edges()))
        requires_grad_disabled_edges().erase(id);
    if (PREDICT_BRANCH_NOT_TAKEN(init_tracking_flags & kTrackedUnresolvedLayout))
        g_unresolved_layout_ops.fetch_sub(1, std::memory_order_acq_rel);
    release_pending_collective_tracking();
    if (PREDICT_BRANCH_NOT_TAKEN(has_packed_saved_tensors()))
        cleanup_op_autograd_hooks(id);
    number_of_lived_ops.fetch_sub(1, std::memory_order_relaxed);
}

void Op::bind_definition(bool required) const {
    if (!registered_definition) {
        registered_definition = get_op_definition(name(), required);
        if (registered_definition) registered_op_id = registered_definition->id;
    }
}

BackendId execution_target_backend() {
    int ov = op_tls.execution_target_override;
    return ov < 0
        ? (runtime_use_cuda() ? accelerator_backend_id() : BackendId::Cpu)
        : static_cast<BackendId>(ov);
}

extern thread_local bool meta_construction;

BackendId construction_target_backend(const Var* input) {
    // Meta construction uses shape inference only, including when the ambient
    // runtime selects an accelerator with constructor-time capabilities.
    if (meta_construction || (input && input->is_meta)) return BackendId::Cpu;
    if (input && input->placement.explicit_backend) return input->placement.device.backend;
    auto placement = current_tensor_placement();
    return placement.explicit_backend ? placement.device.backend : execution_target_backend();
}

ExecutionBackendScope::ExecutionBackendScope(BackendId backend)
    : previous(op_tls.execution_target_override) {
    op_tls.execution_target_override = static_cast<int>(backend);
}

ExecutionBackendScope::~ExecutionBackendScope() { op_tls.execution_target_override = previous; }

HostExecutionScope::HostExecutionScope() : previous(op_tls.host_execution_forced) {
    g_host_execution_scope_depth.fetch_add(1, std::memory_order_relaxed);
    op_tls.host_execution_forced = true;
}

HostExecutionScope::~HostExecutionScope() {
    op_tls.host_execution_forced = previous;
    g_host_execution_scope_depth.fetch_sub(1, std::memory_order_relaxed);
}

TensorPlacement Op::graph_placement() const {
    return own_graph_placement();
}

BackendId Op::requested_backend() const {
    auto placement = graph_placement();
    return placement.explicit_backend ? placement.device.backend : execution_target_backend();
}

BackendId Op::execution_backend() const {
    if (PREDICT_BRANCH_NOT_TAKEN(
            g_host_execution_scope_depth.load(std::memory_order_relaxed) != 0)
            && op_tls.host_execution_forced)
        return BackendId::Cpu;
    return execution_backend_for(requested_backend());
}

BackendId Op::execution_backend_for_slow(BackendId requested) const {
    if (op_tls.host_execution_forced) return BackendId::Cpu;
    return flag(OpFlags::_cuda) && requested != BackendId::Cpu
        ? requested : BackendId::Cpu;
}

const OpImplementation& Op::implementation() const {
    return implementation_on(execution_backend());
}

const OpImplementation& Op::implementation_on_slow(BackendId backend) const {
    static_assert(alignof(OpImplementation) >= 8, "the backend id is kept in the low bits");
    const auto& owner = definition();
    auto found = owner.implementations.find(backend);
    USER_CHECK(found != owner.implementations.end())
        << "No kernel registered for" << owner.name << "on" << backend_ops(backend).name;
    static_assert((uintptr_t)BackendId::Corex < 8, "backend ids fit the low three bits");
    implementation_cache.store(reinterpret_cast<uintptr_t>(&found->second) | (uintptr_t)backend,
                               std::memory_order_relaxed);
    return found->second;
}

const Codegen& Op::codegen() const { return implementation().codegen; }

void Op::prepare_fragment(JK& key) {
    prepare_fragment_on(key, execution_backend());
}

void Op::prepare_fragment_on(JK& key, BackendId backend) {
    auto callback = implementation_on(backend).codegen.fragment;
    USER_CHECK(callback) << "Missing codegen fragment for" << name();
    callback(this, key);
}

void Op::optimize_generated_source(string& source) {
    auto callback = codegen().optimize;
    if (callback) callback(this, source);
}

void Op::forward(Var* input) {
    set_flag(OpFlags::_forwarded);
    outputs_holder.emplace_back(input);
}

VarPtr Op::duplicate() {
    return nullptr;
}

VarPtr Op::grad(Var* out, Var* dout, Var* v, int v_index) {
    LOGw << "Grad of" << name() << "return zeros";
    return nullptr;
}

void Op::grads(Var** douts, VarPtr* dins) {
    LOGw << "Grads of" << name() << "return zeros";
}

Var* Op::create_output(NanoVector shape, NanoString dtype) {
    JT_GBP_SCOPE(gbp_var_create);
    VarPtr vp(shape, dtype);
    Var* output = vp.ptr;
    outputs_holder.emplace_back(move(vp));
    return output;
}

// A pending Var marked _is_scalar or _is_constant is torch's CPU scalar: it
// has no data anywhere yet, and it is the `2` in `x * 2`, the `1` a gradient
// starts from, or a broadcast/unary/device-copy of one. A rank-zero ArrayOp
// sets both bits (array_op.cc); broadcast_to_op.cc, unary_op.cc and
// device_copy_op.cc carry them forward. Such a value follows the operand it
// meets instead of forcing a device error.
//
// Both halves of that test are load-bearing, and each has a test:
// element count alone sweeps in a real one-element user tensor that already
// holds data; pendingness alone retargets a `jt.array(np.ones(1000))` the
// caller deliberately built on cuda:0 and merely has not synced yet --
// silently, where torch raises. See tests/backends/cuda/test_cuda_multi_device.py.
//
// One edge remains and is accepted: `jt.zeros(n)` is `unary(0).broadcast(n)`.
// A factory result clears `_is_scalar` on the full-shape result so it promotes
// as a tensor, but `_is_constant` still comes through the
// broadcast, so an unsynced zeros/ones does follow its operand. It is a
// constant with no data anywhere, produced bit-identically on either card, so
// this is constant placement rather than moving something the caller computed.
// device-placement.md section 5 has the reasoning and why a third condition
// would cost more than it buys.
static inline bool is_pending_scalar(Var* v) {
    return !v->is_finished()
        && (v->flag(VarFlags::_is_scalar) || v->flag(VarFlags::_is_constant))
        && !v->flag(VarFlags::_placement_published);
}

// A Python number an operator was handed -- the `1.0` in `1.0 - mask` --
// possibly cast or broadcast since: a constant, which no gradient flows into.
// Neither a scalar computed from a tensor (`x.sum()`) nor a 0-d tensor the
// caller made (`torch.tensor(2.0, requires_grad=True)`) is one.
static bool is_constant_scalar(Var* v) {
    for (;;) {
        if (v->flag(VarFlags::_python_number)) return true;
        if (!v->flag(VarFlags::_is_scalar)) return false;
        Op* op = v->input();
        if (!op || op->inputs().size() != 1) return false;
        v = op->inputs().front();
    }
}

static inline BackendId effective_implicit_backend(Var* v) {
    // Unplaced native Vars follow the runtime backend even when temporarily
    // staged on the host via migrate_to_cpu().
    if (v->flag(VarFlags::_host_resident))
        return BackendId::Cpu;
    return runtime_use_cuda() ? accelerator_backend_id() : BackendId::Cpu;
}

// Validate whether a pending scalar and its producer subgraph can be moved
// onto `dev`/`placement` without disturbing any existing consumer or crossing
// a manual-device/published boundary. Populates `out_seen` on success without
// mutating any Var so callers can validate all operands atomically first.
static bool collect_retarget_pending(
    Var* v, int dev, const Op* current_op, vector<Var*>& out_seen,
    TensorPlacement placement = {}) {
    if (v->device_id == dev && (!placement.explicit_backend || v->placement == placement)) return true;
    if (v->is_finished()) return false;
    vector<Var*> seen;
    vector<Node*> queue{v};
    for (size_t i = 0; i < queue.size(); i++) {
        auto node = queue[i];
        if (!node->is_var()) {
            // Never walk across an explicit device-copy op boundary.
            if (node->op()->flag(OpFlags::_manual_device)) return false;
        } else {
            Var* var = node->var();
            if (var->flag(VarFlags::_placement_published)) {
                if (placement.explicit_backend) {
                    if (var->placement.explicit_backend) {
                        if (var->placement != placement) return false;
                    } else if (effective_implicit_backend(var) != placement.device.backend
                            || (dev >= 0 && var->device_id >= 0 && var->device_id != dev)) {
                        return false;
                    }
                } else {
                    if (var->placement.explicit_backend && var->placement.device.backend == BackendId::Cpu)
                        return false;
                    if (var->device_id != dev) return false;
                }
                continue;
            }
            if (var->is_finished()) {
                if (placement.explicit_backend) {
                    if (var->placement.explicit_backend) {
                        if (var->placement != placement) return false;
                    } else if (effective_implicit_backend(var) != placement.device.backend
                            || (dev >= 0 && var->device_id >= 0 && var->device_id != dev)) {
                        return false;
                    }
                } else if (var->device_id != dev) {
                    return false;
                }
                continue;
            }
            seen.push_back(var);
        }
        // A scalar's producer chain is a handful of nodes (array, broadcast,
        // unary). A long walk means this is not one, so stop rather than pay
        // for it on every op.
        if (seen.size() > 32) return false;
        for (auto& e : node->_inputs) {
            bool dup = false;
            for (auto* q : queue) if (q == e.node) { dup = true; break; }
            if (!dup) queue.push_back(e.node);
        }
    }
    // Refuse mutating a shared pending constant that already has another
    // consumer outside this subgraph (retarging it in place would invalidate
    // the earlier consumer's device assignment).
    for (Var* var : seen) {
        for (auto& e : var->_outputs) {
            Node* consumer = e.node;
            if (consumer == static_cast<const Node*>(current_op)) continue;
            bool in_subgraph = false;
            for (auto* q : queue) if (q == consumer) { in_subgraph = true; break; }
            if (!in_subgraph) return false;
        }
    }
    for (Var* var : seen) out_seen.push_back(var);
    return true;
}

static const char* format_backend_title(BackendId backend) {
    switch (backend) {
        case BackendId::Cpu: return "CPU";
        case BackendId::Cuda: return "CUDA";
        case BackendId::Acl: return "ACL";
        case BackendId::Rocm: return "ROCm";
        case BackendId::Corex: return "CoreX";
        default: return "accelerator";
    }
}

static string format_device_label(BackendId backend, int index) {
    if (backend == BackendId::Cpu) return "cpu";
    const char* name = backend_ops(backend).name;
    string label = (name && name[0]) ? string(name) : string("accelerator");
    if (index >= 0) label += ":" + S(index);
    return label;
}

static void fail_mixed_placement(const Op* op, TensorPlacement expected, TensorPlacement found) {
    string expected_label = format_device_label(expected.device.backend, expected.device.index);
    string found_label = format_device_label(found.device.backend, found.device.index);
    if (expected.device.backend == found.device.backend
            && expected.device.backend != BackendId::Cpu) {
        USER_ERROR << "Expected all inputs to be on the same" << format_backend_title(expected.device.backend)
            << "device for op '" >> op->name() >> "', but found " >> expected_label
            << "and " >> found_label >> "."
            >> "\nMove one side with .to(\"" >> expected_label >> "\") / .to_device() first.";
    }
    USER_ERROR << "Expected all inputs to be on the same device for op '" >> op->name()
        >> "', but found " >> expected_label << "and " >> found_label
        << "(mixing CPU and accelerator tensors requires an explicit device copy, e.g. .to(\""
        >> expected_label >> "\") or .cpu()).";
}

void Op::propagate_device() {
    if (explicit_tensor_placement_made.load(std::memory_order_relaxed)) {
        // Fast single-pass path: when every non-control input carries the same
        // explicit placement (the common steady-state case), there are no mixed
        // devices and nothing to retarget -- even if an input is a pending
        // scalar, its placement already equals `fast_target`, so the full path
        // picks the identical target and stamps every output identically.
        const size_t n_in = _inputs.size();
        if (!PREDICT_BRANCH_NOT_TAKEN(n_in == 0)) {
            TensorPlacement fast_target;
            bool uniform_explicit = true;
            for (size_t i = 0; i < n_in; ++i) {
                const auto& edge = _inputs[i];
                if (PREDICT_BRANCH_NOT_TAKEN(edge.is_control())) continue;
                const TensorPlacement& p = edge.node->var()->placement;
                if (!p.explicit_backend) {
                    uniform_explicit = false;
                    break;
                }
                if (!fast_target.explicit_backend) {
                    fast_target = p;
                } else if (PREDICT_BRANCH_NOT_TAKEN(p != fast_target)) {
                    uniform_explicit = false;
                    break;
                }
            }
            if (!PREDICT_BRANCH_NOT_TAKEN(!uniform_explicit || !fast_target.explicit_backend)) {
                const int dev = fast_target.device.backend == BackendId::Cpu
                    ? -1 : fast_target.device.index;
                for (Var* v : outputs()) {
                    v->placement = fast_target;
                    v->device_id = dev;
                }
                return;
            }
        }
    } else {
        // No explicit placement exists anywhere in this process (including
        // `current_tensor_placement()`), so only multi-GPU implicit propagation
        // can have work to do.
        static int device_count = get_device_count();
        if (device_count < 2) return;
    }
    TensorPlacement target;
    for (auto& edge : _inputs) {
        if (edge.is_control()) continue;
        Var* v = edge.node->var();
        if (!v->placement.explicit_backend || is_pending_scalar(v)) continue;
        if (target.explicit_backend && target != v->placement)
            fail_mixed_placement(this, target, v->placement);
        target = v->placement;
    }
    if (!target.explicit_backend)
        for (auto& edge : _inputs) {
            if (edge.is_control()) continue;
            Var* v = edge.node->var();
            if (v->placement.explicit_backend) { target = v->placement; break; }
        }
    if (!target.explicit_backend) {
        // Reconcile an active explicit construction placement scope (stamped
        // onto outputs in Var::Var) with operand placements so output metadata,
        // dispatch, and allocation never diverge.
        TensorPlacement scoped = current_tensor_placement();
        if (scoped.explicit_backend) target = scoped;
    }
    if (target.explicit_backend) {
        const int dev = target.device.backend == BackendId::Cpu ? -1 : target.device.index;
        vector<Var*> to_retarget;
        // Phase 1: validate every input atomically before mutating any node.
        for (auto& edge : _inputs) {
            if (edge.is_control()) continue;
            Var* v = edge.node->var();
            if (v->placement == target) continue;
            if (!v->placement.explicit_backend) {
                BackendId v_backend = effective_implicit_backend(v);
                if (v_backend != target.device.backend) {
                    if (is_pending_scalar(v) && collect_retarget_pending(v, dev, this, to_retarget, target)) continue;
                    string expected_label = format_device_label(target.device.backend, dev);
                    string found_label = format_device_label(v_backend, v->device_id);
                    USER_ERROR << "Expected all inputs to be on the same device for op '" >> name()
                        >> "', but found " >> expected_label << "and " >> found_label
                        << "(mixing CPU and accelerator tensors requires an explicit device copy, e.g. .to(\""
                        >> expected_label >> "\") or .cpu()).";
                }
                if (dev < 0 || v->device_id < 0 || v->device_id == dev) continue;
                if (is_pending_scalar(v) && collect_retarget_pending(v, dev, this, to_retarget, target)) continue;
                string expected_label = format_device_label(target.device.backend, dev);
                string found_label = format_device_label(target.device.backend, v->device_id);
                USER_ERROR << "Expected all inputs to be on the same" << format_backend_title(target.device.backend)
                    << "device for op '" >> name() >> "', but found " >> expected_label
                    << "and " >> found_label >> "."
                    >> "\nMove one side with .to(\"" >> expected_label >> "\") / .to_device() first.";
            }
            if (!(is_pending_scalar(v) && collect_retarget_pending(v, dev, this, to_retarget, target)))
                fail_mixed_placement(this, target, v->placement);
        }
        // Phase 2: commit retargeted pending scalars and stamp outputs.
        for (Var* var : to_retarget) {
            var->device_id = dev;
            var->placement = target;
        }
        for (Var* v : outputs()) {
            v->placement = target;
            v->device_id = dev;
        }
        return;
    }
    // Placement only has a question to answer when more than one device is
    // visible; with one, every Var already carries the same index.
    static int device_count = get_device_count();
    if (device_count < 2) return;
    int dev = -1;
    for (Var* v : inputs()) {
        if (v->device_id < 0 || is_pending_scalar(v)) continue;
        if (dev < 0) dev = v->device_id;
        else if (dev != v->device_id) {
            BackendId b = accelerator_backend_id();
            string expected_label = format_device_label(b, dev);
            string found_label = format_device_label(b, v->device_id);
            USER_ERROR << "Expected all inputs to be on the same" << format_backend_title(b)
                << "device for op '" >> name() >> "', but found " >> expected_label
                << "and " >> found_label >> "."
                >> "\nMove one side with .to(\"" >> expected_label >> "\") / .to_device() first.";
        }
    }
    if (dev < 0)
        // Every input is a pending scalar (or device-less): the first one
        // decides and the rest follow it.
        for (Var* v : inputs())
            if (v->device_id >= 0) { dev = v->device_id; break; }
    if (dev < 0) return;
    vector<Var*> to_retarget;
    for (Var* v : inputs())
        if (v->device_id != dev && v->device_id >= 0
                && !(is_pending_scalar(v) && collect_retarget_pending(v, dev, this, to_retarget)))
            USER_ERROR << "Expected all inputs to be on the same CUDA device, but found"
                << "cuda:" >> dev << "and cuda:" >> v->device_id << "for op" << name() >> "."
                << "\nMove one side with Var.to_device() / .to(\"cuda:N\") first.";
    for (Var* var : to_retarget)
        var->device_id = dev;
    for (Var* v : outputs())
        v->device_id = dev;
}

bool Op::is_meta_slow() const {
    for (const auto& edge : _inputs)
        if (!edge.is_control() && edge.node->is_var() && edge.node->var()->is_meta) return true;
    for (const auto& edge : _outputs)
        if (edge.node->is_var() && edge.node->var()->is_meta) return true;
    return false;
}

void Op::init() {
    ConditionalFloat32PrecisionScope precision_scope(float32_precision);
    JT_GBP_SCOPE(gbp_op_init);
    // Graph-only diagnostic Ops may deliberately be unregistered. Execution
    // still requires a definition; registered instances pin one coherent
    // constructor/codegen/kernel generation for their entire lifetime.
    bind_definition(false);
    const bool first_init = !flag(OpFlags::_requires_grad_snapshot);
    const bool no_input_storage = flag(OpFlags::_no_input_storage);
    const bool no_grad = runtime_flag_no_grad();
    const bool check_unresolved_layout = !no_input_storage
        && has_active_unresolved_storage_layouts();
    bool has_disabled_input = false;
    bool has_unrecorded_view_input = false;
    bool has_first_order_only_input = false;
    bool all_inputs_stopped = !_inputs.empty();
    bool metadata_only = false;
    bool any_dynamic_input = false;
    int64 first_disabled_id = 0;
    bool first_disabled_unrecorded = false;
    int disabled_distinct_count = 0;

    if (!PREDICT_BRANCH_NOT_TAKEN(!first_init)) {
        if (PREDICT_BRANCH_NOT_TAKEN(
                step_backward_probe_active_count.load(std::memory_order_relaxed) != 0)
                && !no_grad)
            note_step_backward_probe_grad_enabled_work();
        set_flag(OpFlags::_requires_grad_snapshot);
        const bool check_alias = !no_grad && !is_stop_grad();
        const bool stop_when_inputs_stopped = autograd_policy.stop_outputs_when_inputs_stopped;
        for (const auto& edge : _inputs) {
            Var* v = edge.node->var();
            if (PREDICT_BRANCH_NOT_TAKEN(v->autograd_alias != nullptr)) {
                v->refresh_alias_requires_grad();
                if (check_alias) v->check_alias_history();
            }
            const bool disabled = bool(v->flag(VarFlags::_requires_grad_disabled));
            const bool unrec = bool(v->flag(VarFlags::_unrecorded_view));
            if (PREDICT_BRANCH_NOT_TAKEN(disabled || unrec)) {
                has_disabled_input |= disabled;
                has_unrecorded_view_input |= unrec;
                if (disabled_distinct_count == 0) {
                    first_disabled_id = v->id;
                    first_disabled_unrecorded = unrec;
                    disabled_distinct_count = 1;
                } else if (v->id == first_disabled_id) {
                    first_disabled_unrecorded |= unrec;
                } else {
                    disabled_distinct_count = 2;
                }
            }
            if (PREDICT_BRANCH_NOT_TAKEN(v->flag(VarFlags::_first_order_only)))
                has_first_order_only_input = true;
            // Under torch's rule a Python scalar never asks for a gradient,
            // so `1.0 - mask` does not either. Counted as one, it made every
            // float attention mask Transformers builds "require grad", and
            // the fused attention kernels, which take no mask gradient,
            // declined it for the O(L^2) math path.
            if (all_inputs_stopped && !disabled && !v->is_stop_grad()
                    && !(stop_when_inputs_stopped && is_constant_scalar(v))) {
                all_inputs_stopped = false;
            }
            if (PREDICT_BRANCH_NOT_TAKEN(!edge.is_control() && edge.node->is_var() && v->is_meta))
                metadata_only = true;
            if (!no_input_storage && !any_dynamic_input) {
                if (PREDICT_BRANCH_NOT_TAKEN(v->has_dynamic_shape())
                        || (PREDICT_BRANCH_NOT_TAKEN(check_unresolved_layout)
                            && v->has_unresolved_storage_layout())) {
                    any_dynamic_input = true;
                }
            }
        }
        if (PREDICT_BRANCH_NOT_TAKEN(has_disabled_input || has_unrecorded_view_input)) {
            set_flag(OpFlags::_requires_grad_disabled);
            const int64 delta = id - first_disabled_id;
            if (!PREDICT_BRANCH_NOT_TAKEN(disabled_distinct_count != 1)
                    && delta > 0
                    && static_cast<uint64>(delta) < static_cast<uint64>(kDisabledEdgeSpilled)) {
                inline_disabled_edge_delta = static_cast<uint32_t>(delta);
                if (first_disabled_unrecorded)
                    init_tracking_flags |= kInlineDisabledUnrecorded;
            } else {
                inline_disabled_edge_delta = kDisabledEdgeSpilled;
                auto& sources = requires_grad_disabled_edges()[id];
                for (Var* v : inputs()) {
                    const bool unrec = bool(v->flag(VarFlags::_unrecorded_view));
                    if (v->flag(VarFlags::_requires_grad_disabled) || unrec)
                        sources.push_back({v->id, unrec});
                }
            }
        }
    } else {
        for (const auto& edge : _inputs) {
            Var* v = edge.node->var();
            if (PREDICT_BRANCH_NOT_TAKEN(!edge.is_control() && edge.node->is_var() && v->is_meta))
                metadata_only = true;
            if (!no_input_storage && !any_dynamic_input) {
                if (PREDICT_BRANCH_NOT_TAKEN(v->has_dynamic_shape())
                        || (PREDICT_BRANCH_NOT_TAKEN(check_unresolved_layout)
                            && v->has_unresolved_storage_layout())) {
                    any_dynamic_input = true;
                }
            }
        }
    }
    if (!metadata_only) {
        for (const auto& edge : _outputs) {
            if (PREDICT_BRANCH_NOT_TAKEN(edge.node->is_var() && edge.node->var()->is_meta)) {
                metadata_only = true;
                break;
            }
        }
    }
    if (PREDICT_BRANCH_NOT_TAKEN(metadata_only)) {
        if (!allows_real_inputs_in_meta()) {
            static OpId concat_id = has_op("concat") ? get_op_id("concat") : OpId{};
            static OpId ternary_id = has_op("ternary") ? get_op_id("ternary") : OpId{};
            const bool is_concat_op = has_op("concat") && is_op(concat_id);
            const bool is_ternary_op = has_op("ternary") && is_op(ternary_id);
            const bool is_read_indexing_op = is_op(op_ids::getitem())
                || is_op(op_ids::reindex())
                || is_op(op_ids::reindex_reduce());
            const bool allow_cpu_scalar = !is_concat_op && (
                is_op(op_ids::binary()) || is_ternary_op
                || is_op(op_ids::broadcast_to()) || is_op(op_ids::unary())
                || is_read_indexing_op || is_op(op_ids::setitem()));
            auto is_cpu_zero_dim_scalar = [](Var* value) {
                if (!value || value->shape.size() != 0) return false;
                if (value->placement.explicit_backend)
                    return value->placement.device.backend == BackendId::Cpu;
                return value->flag(VarFlags::_host_resident) || !runtime_use_cuda();
            };
            bool first_input_meta = false;
            for (const auto& edge : _inputs) {
                if (edge.is_control() || !edge.node->is_var()) continue;
                first_input_meta = edge.node->var()->is_meta;
                break;
            }
            const bool is_setitem_op = is_op(op_ids::setitem());
            const size_t setitem_first_index_arg = is_setitem_op
                ? (static_cast<const SetitemOp*>(this)->has_const_val ? 1u : 2u)
                : 0u;
            size_t data_idx = 0;
            for (const auto& edge : _inputs) {
                if (edge.is_control() || !edge.node->is_var()) continue;
                Var* v = edge.node->var();
                size_t cur_idx = data_idx++;
                if (v->is_meta) continue;
                // Internal Python numeric literals (e.g. `m + 2.0`) arrive as
                // scalar constant Vars and follow the meta operand cleanly.
                if (!is_concat_op && (is_constant_scalar(v)
                        || (v->flag(VarFlags::_is_scalar) && v->flag(VarFlags::_is_constant)
                            && !v->flag(VarFlags::_placement_published)
                            && !v->placement.explicit_backend
                            && v->num == 1 && v->shape.size() <= 1)))
                    continue;
                // 0-D CPU scalars are permitted with meta operands in elementwise,
                // ternary, and indexing ops (never in concat/stack or matmul/conv).
                if (allow_cpu_scalar && is_cpu_zero_dim_scalar(v))
                    continue;
                // Reading a meta tensor with real index tensors keeps meta output.
                if (is_read_indexing_op && cur_idx > 0 && first_input_meta)
                    continue;
                // SetitemOp inputs are [dst, (val if !has_const_val), index_vars...].
                // Index operands may be real int/bool tensors when writing into a
                // meta destination, while non-scalar real value operands (`cur_idx == 1`
                // when `!has_const_val`) are rejected.
                if (is_setitem_op && first_input_meta
                        && cur_idx >= setitem_first_index_arg
                        && (v->dtype().is_int() || v->dtype() == ns_bool))
                    continue;
                string dev_label = "cpu";
                if (v->placement.explicit_backend) {
                    if (v->placement.device.backend != BackendId::Cpu) {
                        const char* bname = backend_ops(v->placement.device.backend).name;
                        dev_label = (bname && bname[0]) ? string(bname) : string("cuda");
                        if (v->placement.device.index >= 0)
                            dev_label += ":" + S(v->placement.device.index);
                    }
                } else if (effective_implicit_backend(v) != BackendId::Cpu) {
                    dev_label = "cuda:" + S(v->device_id >= 0 ? v->device_id : 0);
                }
                USER_ERROR << "Tensor on device" << dev_label
                           << "is not on the expected device meta! (op" << name() >> ")";
            }
        }
        for (Var* v : outputs()) {
            USER_CHECK(!v->mem_ptr && !v->allocator)
                << "Meta inference cannot replace allocated output storage for" << name();
            v->is_meta = true;
            v->device_id = -1;
            v->placement = TensorPlacement{};
        }
    }
    if (PREDICT_BRANCH_NOT_TAKEN(any_dynamic_input))
        pending_dynamic_inputs = true;
    infer_shape();
    if (!(init_tracking_flags & kTrackedUnresolvedLayout)
            && PREDICT_BRANCH_NOT_TAKEN(has_unresolved_storage_layout())) {
        init_tracking_flags |= kTrackedUnresolvedLayout;
        g_unresolved_layout_ops.fetch_add(1, std::memory_order_acq_rel);
    }
    if (PREDICT_BRANCH_NOT_TAKEN(metadata_only)) {
        constexpr int64 max_i64 = std::numeric_limits<int64>::max();
        constexpr int64 max_packed = int64(1) << 61;
        for (Var* v : outputs()) {
            const bool check_dense_strides = !v->storage_strides.size();
            int64 numel = 1;
            int64 dense_stride = 1;
            for (int i = (int)v->shape.size() - 1; i >= 0; --i) {
                int64 extent = v->shape[i];
                USER_CHECK(extent >= 0)
                    << "Meta tensor does not support data-dependent output shape for" << name();
                USER_CHECK(extent < max_packed)
                    << "Storage size calculation overflowed for" << name();
                if (numel > 0 && extent > 0) {
                    USER_CHECK(extent <= max_i64 / numel)
                        << "Storage size calculation overflowed for" << name();
                }
                numel *= extent;
                if (check_dense_strides) {
                    USER_CHECK(dense_stride < max_packed)
                        << "Stride calculation overflowed for" << name();
                    int64 factor = extent ? extent : int64(1);
                    USER_CHECK(factor <= max_i64 / dense_stride)
                        << "Stride calculation overflowed for" << name();
                    dense_stride *= factor;
                }
            }
            int64 itemsize = static_cast<int64>(v->dsize());
            if (itemsize > 0) {
                USER_CHECK(numel <= max_i64 / itemsize)
                    << "Storage size calculation overflowed for" << name();
            }
        }
    }
    if (!no_input_storage && PREDICT_BRANCH_NOT_TAKEN(
            backward_storage_read_active_count.load(std::memory_order_relaxed) != 0))
        for (Var* value : inputs()) check_backward_storage_read_slow(value);
    const size_t post_n_inputs = _inputs.size();
    if (!metadata_only && first_init && post_n_inputs && !flag(OpFlags::_manual_device))
        propagate_device();
    // Evaluate `manual_set_vnbb` before `stop_outputs` mutates output stop-grad.
    const bool manual_set_vnbb = flag(OpFlags::_manual_set_vnbb)
        || post_n_inputs == 0
        || (_outputs.size() == 1 && _outputs.front().node->is_stop_grad());
    // Record values, never owning the saved Vars. The read scope below the
    // native backward builder decides which of these the derivative uses.
    // Native assignment/rebinding remains unchanged.
    const bool record_saved_versions = first_init && !no_grad && !all_inputs_stopped
        && autograd_policy.preserve_requires_grad_on_assignment;
    if (record_saved_versions)
        saved_storage_versions.reserve(post_n_inputs + _outputs.size());
    if (!manual_set_vnbb || record_saved_versions) {
        const bool check_eager_inf = record_saved_versions && !is_storage_view();
        int inp_idx = 0;
        for (Var* v : inputs()) {
            if (!manual_set_vnbb)
                v->set_flag(VarFlags::_needed_by_backward);
            if (PREDICT_BRANCH_NOT_TAKEN(
                    check_eager_inf && v->flag(VarFlags::_inference_tensor)
                    && saves_input_for_backward(inp_idx))) {
                USER_CHECK(false)
                    << "Inference tensors cannot be saved for backward. Please do not use "
                       "Tensors created in inference mode in computation tracked by autograd. "
                       "To work around this, you can make a clone to get a normal tensor and "
                       "use it in autograd.";
            }
            if (record_saved_versions) {
                auto token = v->peek_storage_version();
                uint64 ver = token ? token->value.load(std::memory_order_relaxed) : 0;
                saved_storage_versions.push_back({move(token), ver, v->id});
            }
            ++inp_idx;
        }
    }
    // A negative extent is an allocation upper bound until execution resolves
    // the data-dependent shape. Construction only publishes that graph state;
    // the Python result/submission boundary materializes it when required.
    const bool set_first_order = first_init && has_first_order_only_input;
    // A temporary freeze is reversible on the input leaf. The edges
    // recorded during that freeze stay disabled even after it thaws.
    // Propagating the leaf's reversible flag through a frozen subgraph
    // keeps its producers forward-live and retains their activations.
    const bool stop_outputs = first_init && post_n_inputs && all_inputs_stopped
        && autograd_policy.stop_outputs_when_inputs_stopped;
    const bool disable_outputs = !stop_outputs && first_init && post_n_inputs
        && all_inputs_stopped && has_disabled_input;
    bool output_meta = metadata_only;
    for (Var* v : outputs()) {
        if (PREDICT_BRANCH_NOT_TAKEN(v->is_meta)) output_meta = true;
        if (PREDICT_BRANCH_NOT_TAKEN(set_first_order))
            v->set_flag(VarFlags::_first_order_only);
        if (!manual_set_vnbb)
            v->set_flag(VarFlags::_needed_by_backward);
        if (stop_outputs)
            v->set_stop_grad();
        else if (PREDICT_BRANCH_NOT_TAKEN(disable_outputs))
            v->set_flag(VarFlags::_requires_grad_disabled);
        if (record_saved_versions) {
            auto token = v->peek_storage_version();
            uint64 ver = token ? token->value.load(std::memory_order_relaxed) : 0;
            saved_storage_versions.push_back({move(token), ver, v->id});
        }
    }
    cached_meta_state = output_meta ? 1 : 0;
    if (PREDICT_BRANCH_NOT_TAKEN(
            saved_tensors_hooks_active_count.load(std::memory_order_relaxed) != 0)
            && first_init && !no_grad && !all_inputs_stopped && !metadata_only
            && !is_storage_view() && !flag(OpFlags::_grads)) {
        if (maybe_pack_op_saved_tensors(this))
            init_tracking_flags |= kTrackedPackedSaved;
    }
    if (first_init && is_storage_view() && !_inputs.empty() && !_inputs[0].is_control()
            && _inputs[0].node->is_var()) {
        const int inf = _inputs[0].node->var()->flag(VarFlags::_inference_tensor);
        for (Var* v : outputs())
            v->set_flag(VarFlags::_inference_tensor, inf);
    }
    if (first_init && !metadata_only && is_storage_view()) {
        if (_inputs.size() == 1 && !_inputs[0].is_control()
                && !all_inputs_stopped && !runtime_flag_no_grad())
            mark_storage_view_input_holders(_inputs[0].node->var());
        if (try_eager_materialize_storage_view(this))
            return;
    }
    if (first_init && type() == OpType::other && !is_storage_view()
            && !_inputs.empty() && !_outputs.empty()) {
        try_eager_dispatch_cuda_other_op(this);
    }
    if (PREDICT_BRANCH_NOT_TAKEN(!metadata_only && !is_finished() && is_collective())
            && !(init_tracking_flags & kTrackedPendingCollective)) {
        init_tracking_flags |= kTrackedPendingCollective;
        g_pending_collective_ops.fetch_add(1, std::memory_order_acq_rel);
    }
}

namespace {

bool node_depends_on_failed(Node* root, unordered_map<Node*, uint8_t>& failed_dep) {
    if (!root) return false;
    auto it = failed_dep.find(root);
    if (it != failed_dep.end()) return it->second == 2;
    struct Frame { Node* node; bool expanded; };
    vector<Frame> st;
    unordered_set<Node*> in_stack;
    st.push_back(Frame{root, false});
    while (!st.empty()) {
        Frame fr = st.back();
        st.pop_back();
        Node* cur = fr.node;
        if (failed_dep.count(cur)) continue;
        if (!fr.expanded) {
            if (cur->is_var()) {
                Var* var = static_cast<Var*>(cur);
                if (var->flag(VarFlags::_execution_failed)) {
                    failed_dep[cur] = 2;
                    continue;
                }
                if (var->is_finished() || !var->input()) {
                    failed_dep[cur] = 1;
                    continue;
                }
                if (!in_stack.insert(cur).second) continue;
                st.push_back(Frame{cur, true});
                Node* prod = var->input();
                if (!failed_dep.count(prod))
                    st.push_back(Frame{prod, false});
            } else {
                Op* cur_op = static_cast<Op*>(cur);
                bool out_failed = false;
                for (Var* out : cur_op->outputs()) {
                    if (out->flag(VarFlags::_execution_failed)) {
                        out_failed = true;
                        break;
                    }
                }
                if (out_failed) {
                    failed_dep[cur] = 2;
                    continue;
                }
                if (!in_stack.insert(cur).second) continue;
                st.push_back(Frame{cur, true});
                for (auto& edge : cur_op->_inputs) {
                    if (edge.node && !failed_dep.count(edge.node))
                        st.push_back(Frame{edge.node, false});
                }
            }
        } else {
            in_stack.erase(cur);
            bool any_fail = false;
            if (cur->is_var()) {
                Op* prod = static_cast<Var*>(cur)->input();
                auto pit = prod ? failed_dep.find(prod) : failed_dep.end();
                any_fail = (pit != failed_dep.end() && pit->second == 2);
            } else {
                for (auto& edge : static_cast<Op*>(cur)->_inputs) {
                    auto pit = edge.node ? failed_dep.find(edge.node) : failed_dep.end();
                    if (pit != failed_dep.end() && pit->second == 2) {
                        any_fail = true;
                        break;
                    }
                }
            }
            failed_dep[cur] = any_fail ? 2 : 1;
        }
    }
    auto rit = failed_dep.find(root);
    return rit != failed_dep.end() && rit->second == 2;
}

bool compute_var_phys_span(const Var* v, uintptr_t& lo_out, uintptr_t& hi_out) {
    if (!v || !v->is_finished() || !v->mem_ptr || !v->allocator || v->num <= 0 || v->size <= 0)
        return false;
    const uintptr_t base = reinterpret_cast<uintptr_t>(v->mem_ptr);
    const size_t itemsize = static_cast<size_t>(v->dsize());
    if (itemsize == 0)
        return false;
    if (!v->storage_strides.size()) {
        const size_t sz = static_cast<size_t>(v->size);
        if (base > std::numeric_limits<uintptr_t>::max() - sz)
            return false;
        lo_out = base;
        hi_out = base + sz;
        return true;
    }
    const int64 span = v->storage_span_bytes();
    if (span > 0) {
        const size_t sz = static_cast<size_t>(span);
        if (base > std::numeric_limits<uintptr_t>::max() - sz)
            return false;
        lo_out = base;
        hi_out = base + sz;
        return true;
    }
    if (v->storage_strides.size() != v->shape.size())
        return false;
    uint64 neg_elems = 0;
    uint64 pos_elems = 0;
    for (uint i = 0; i < v->shape.size(); ++i) {
        int64 dim = v->shape[i];
        if (dim <= 1) continue;
        int64 st = v->storage_strides[i];
        if (st == std::numeric_limits<int64>::min()) return false;
        uint64 ext = static_cast<uint64>(dim - 1);
        uint64 abs_st = static_cast<uint64>(st < 0 ? -st : st);
        if (abs_st > 0 && ext > std::numeric_limits<uint64>::max() / abs_st)
            return false;
        uint64 delta = ext * abs_st;
        if (st < 0) {
            if (neg_elems > std::numeric_limits<uint64>::max() - delta) return false;
            neg_elems += delta;
        } else {
            if (pos_elems > std::numeric_limits<uint64>::max() - delta) return false;
            pos_elems += delta;
        }
    }
    if (neg_elems > std::numeric_limits<uint64>::max() / itemsize
            || pos_elems > (std::numeric_limits<uint64>::max() / itemsize) - 1)
        return false;
    const uint64 neg_bytes = neg_elems * itemsize;
    const uint64 pos_bytes = (pos_elems + 1) * itemsize;
    if (neg_bytes > base || base > std::numeric_limits<uintptr_t>::max() - pos_bytes)
        return false;
    lo_out = base - static_cast<uintptr_t>(neg_bytes);
    hi_out = base + static_cast<uintptr_t>(pos_bytes);
    return lo_out < hi_out;
}

template <class OnAlias>
void discover_foreign_storage_aliases(
    const vector<Var*>& seeds,
    Op* skip_op,
    unordered_map<Node*, uint8_t>& failed_dep,
    OnAlias&& on_alias
) {
    if (live_foreign_allocations.load(std::memory_order_acquire) <= 0)
        return;
    struct PhysSpan {
        int dev;
        uintptr_t lo;
        uintptr_t hi;
        bool is_foreign;
    };
    vector<PhysSpan> written_spans;
    written_spans.reserve(seeds.size());
    bool any_foreign_overlap = false;
    for (Var* v : seeds) {
        uintptr_t lo = 0, hi = 0;
        if (!compute_var_phys_span(v, lo, hi))
            continue;
        const int dev = v->allocator->is_cuda() ? v->allocator->device() : -1;
        const bool is_f = dynamic_cast<const ForeignAllocator*>(v->allocator) != nullptr;
        if (is_f || foreign_allocation_overlaps(dev, lo, hi))
            any_foreign_overlap = true;
        written_spans.push_back(PhysSpan{dev, lo, hi, is_f});
    }
    if (written_spans.empty() || !any_foreign_overlap)
        return;
    vector<Node*> walk_stack;
    unordered_set<Node*> walk_seen;
    auto push_walk = [&](Node* node) {
        if (node && walk_seen.insert(node).second)
            walk_stack.push_back(node);
    };
    runtime_holder_state().for_each_pending([&](VarHolder* vh) -> bool {
        Var* v = vh->var;
        if (!v || v->is_meta || v->is_finished()) return false;
        if (!v->flag(VarFlags::_kept) && !node_depends_on_failed(v, failed_dep))
            push_walk(v);
        return true;
    });
    for (const auto& f : fetcher) {
        if (f.ptr && !f.ptr->is_finished() && !node_depends_on_failed(f.ptr, failed_dep))
            push_walk(f.ptr);
    }
    while (!walk_stack.empty()) {
        Node* cur = walk_stack.back();
        walk_stack.pop_back();
        if (cur->is_var()) {
            Var* iv = static_cast<Var*>(cur);
            if (iv->is_finished()) {
                uintptr_t lo = 0, hi = 0;
                if (compute_var_phys_span(iv, lo, hi)) {
                    const int dev = iv->allocator->is_cuda() ? iv->allocator->device() : -1;
                    const bool iv_f = dynamic_cast<const ForeignAllocator*>(iv->allocator) != nullptr;
                    for (const auto& ws : written_spans) {
                        if ((iv_f || ws.is_foreign) && dev == ws.dev
                                && lo < ws.hi && ws.lo < hi) {
                            on_alias(iv);
                            break;
                        }
                    }
                }
            } else if (!node_depends_on_failed(iv, failed_dep)) {
                if (Op* prod = iv->input()) {
                    if (prod != skip_op) push_walk(prod);
                }
            }
        } else {
            Op* cur_op = static_cast<Op*>(cur);
            for (auto& edge : cur_op->_inputs) {
                if (edge.node) push_walk(edge.node);
            }
        }
    }
}

} // namespace

vector<Var*> saved_storage_readers(const vector<Var*>& written, Op* writer) {
    std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        ring_lock.lock();
    vector<Var*> pending(written), saved;
    unordered_map<Node*, uint8_t> failed_dep;
    auto preserve = [&](Var* value) {
        if (std::find(saved.begin(), saved.end(), value) == saved.end())
            saved.push_back(value);
    };
    // A fused optimizer has hundreds of inputs and outputs. Reuse a scan
    // with no pending output or sharing expansion for any written input.
    // This cache belongs only to this read-only walk.
    unordered_set<Op*> settled_readers;
    // Wide batches use one reversible owner for queue and ring expansion.
    // Treating these states as nested traversals logged and restored every
    // node even when no outer traversal existed.
    unique_ptr<TraversalQueueMarks> marks;
    auto index_pending = [&](bool shared_ring = false) {
        if (!marks && (shared_ring || pending.size() >= 256)) {
            marks.reset(new TraversalQueueMarks("saved_storage_readers"));
            for (Var* value : pending) marks->mark_queued(value);
        }
    };
    auto visit = [&](Var* value, bool ring_expanded=false) {
        index_pending();
        bool unseen = marks ? !marks->contains(value)
            : std::find(pending.begin(), pending.end(), value) == pending.end();
        if (unseen) {
            if (marks) marks->mark_queued(value);
            pending.push_back(value);
        }
        if (marks && ring_expanded) marks->mark_expanded(value);
    };
    bool foreign_scanned = false;
    for (size_t i=0; i<pending.size(); ++i) {
        Var* value = pending[i];
        index_pending();
        if (value->share_next && !marks) {
            // Expanding each member of a medium-sized ring repeatedly never
            // trips the 256-entry queue threshold, despite the large search.
            // Index the ring early and keep the small unshared path cheap.
            Var* member = value->share_next;
            for (int count = 1; member != value && count < 16; ++count)
                member = member->share_next;
            if (member != value) index_pending(true);
        }
        if (value->share_src)
            visit(value->share_src);
        if (value->share_next && (!marks || !marks->expanded(value))) {
            for (Var* member=value->share_next; member!=value; member=member->share_next)
                visit(member, true);
            if (marks) marks->mark_expanded(value);
        }
        for (Op* reader : value->outputs()) {
            if (reader == writer || reader->flag(OpFlags::_no_input_storage)) continue;
            if (node_depends_on_failed(reader, failed_dep)) continue;
            bool memoize = !writer && written.size() > 1 && reader->_outputs.size() > 1;
            if (memoize && settled_readers.count(reader)) continue;
            bool settled = true;
            for (Var* out : reader->outputs()) {
                // Kept graphs run only through their replay owner, including
                // when an imperative write commits an already executed step.
                if (out->flag(VarFlags::_kept)) continue;
                const bool active_reader = !out->is_finished()
                    && (out->liveness.backward.active()
                        || (!writer && out->liveness.pending.active()));
                // A sharing source may match a different written input on a
                // later visit. Such a reader cannot be memoized here.
                if (out->share_src || (!out->mem_ptr && active_reader))
                    settled = false;
                if (out->share_src == value) {
                    if (!writer && (out->holder || out->flags.get(NodeFlags::_fetch))
                            && !out->mem_ptr && !out->is_finished()) {
                        // A pending snapshot may be held only through views
                        // of its copy (for example a detached Parameter).
                        // Preserve the copy, while direct aliases of the
                        // written storage continue to observe the write.
                        Var* source = value;
                        while (source->share_src) source = source->share_src;
                        if (!source->mem_ptr && !source->is_finished()
                                && std::find(written.begin(), written.end(), source) == written.end())
                            preserve(source);
                    }
                    visit(out);
                } else if (!out->mem_ptr && active_reader) {
                    if (out->flag(VarFlags::_needed_by_backward)
                            || (!writer && !out->is_finished()
                                && (out->holder || out->flags.get(NodeFlags::_fetch)))) {
                        // Before a physical write, held readouts and pending
                        // fetch inputs/outputs also save forward-time bytes.
                        // Do not turn their copy nodes into control inputs of
                        // a pending update: unlike a backward-saved activation,
                        // a copied gradient can be rematerialized after that
                        // update during capture.
                        preserve(out);
                    } else {
                        // A nonsaved intermediate such as x+1 still connects
                        // the written allocation to a later saved/readout value.
                        visit(out);
                    }
                }
            }
            if (memoize && settled) settled_readers.insert(reader);
        }
        if (i + 1 == pending.size() && !foreign_scanned) {
            foreign_scanned = true;
            if (live_foreign_allocations.load(std::memory_order_acquire) > 0) {
                vector<Var*> seeds(pending.begin(), pending.end());
                discover_foreign_storage_aliases(
                    seeds, writer, failed_dep,
                    [&](Var* iv) { visit(iv); }
                );
            }
        }
    }
    return saved;
}

bool is_pure_view_op(Op* op) {
    if (!op) return false;
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    return op->is_op(op_ids::getitem())
        || (has_op("reshape") && op->is_op(reshape_id))
        || (has_op("clone") && op->is_op(clone_id));
}

bool finished_view_op_blocks_inplace_write(Op* op, bool& saw_saved_ver, int depth) {
    if (depth > 8 || !op || !op->is_finished() || !is_pure_view_op(op))
        return true;
    if (!op->saved_storage_versions.empty()) saw_saved_ver = true;
    for (Var* ov : op->outputs()) {
        if (!ov) continue;
        if (!ov->is_finished() || ov->capture_owners || ov->flag(VarFlags::_kept))
            return true;
        if (!ov->mem_ptr && (ov->holder || ov->flag(VarFlags::_needed_by_backward)))
            return true;
        for (Op* next_op : ov->_outputs) {
            if (finished_view_op_blocks_inplace_write(next_op, saw_saved_ver, depth + 1))
                return true;
        }
    }
    return false;
}

void order_after_readers(Op* op, const vector<Var*>& written) {
    // A view of a written var reads it wherever its own readers do, so their
    // readers count too: an output still asking to share its storage
    // (`share_src`) or one already in its share ring -- a broadcast's expand
    // that has run and left the graph, whose consumer has not.
    vector<Node*> after;
    unordered_set<Node*> after_members;
    auto push_after = [&](Node* node) {
        if (after_members.insert(node).second) after.push_back(node);
    };
    {
        std::unique_lock<std::mutex> ring_lock(share_ring_mutex(), std::defer_lock);
        if (async_exec_inflight.load(std::memory_order_acquire) != 0)
            ring_lock.lock();
        vector<Var*> aliases;
        unordered_map<Node*, uint8_t> failed_dep;
        TraversalQueueMarks marks("order_after_readers");
        auto alias = [&](Var* value) {
            if (marks.contains(value)) return;
            marks.mark_queued(value);
            aliases.push_back(value);
        };
        for (Var* value : written) alias(value);
        for (size_t k = 0; k < aliases.size(); ++k) {
            Var* v = aliases[k];
            if (v->share_src)
                alias(v->share_src);
            if (v->share_next && !marks.expanded(v)) {
                // Every member leads to the same ring. Queue it only once,
                // then visit each member's readers in the original order.
                for (Var* member = v->share_next; member != v; member = member->share_next) {
                    alias(member);
                    marks.mark_expanded(member);
                }
                marks.mark_expanded(v);
            }
        }
        // Independent zero-copy external allocations (e.g. from_dlpack(copy=False))
        // share raw addresses without joining Jittor's share_ring. When any live
        // ForeignAllocator exists, discover overlapping finished inputs of pending
        // graphs so control edges order their readers before `op` even inside
        // step/graph capture.
        if (live_foreign_allocations.load(std::memory_order_acquire) > 0) {
            vector<Var*> seeds(aliases.begin(), aliases.end());
            discover_foreign_storage_aliases(
                seeds, op, failed_dep,
                [&](Var* iv) { if (!marks.contains(iv)) alias(iv); }
            );
            // Expand share_src / share_next on any newly discovered aliases.
            for (size_t k = 0; k < aliases.size(); ++k) {
                Var* v = aliases[k];
                if (v->share_src) alias(v->share_src);
                if (v->share_next && !marks.expanded(v)) {
                    for (Var* member = v->share_next; member != v; member = member->share_next) {
                        alias(member);
                        marks.mark_expanded(member);
                    }
                    marks.mark_expanded(v);
                }
            }
        }
        for (size_t k = 0; k < aliases.size(); ++k) {
            Var* v = aliases[k];
            for (Op* reader : v->outputs()) {
                if (reader == op) continue;
                const bool reader_failed = node_depends_on_failed(reader, failed_dep);
                bool stands_for_reader = false;
                for (Var* out : reader->outputs()) {
                    if (out->share_src == v) {
                        alias(out);
                        continue;
                    }
                    // Kept graphs run only when their replay owner requests them.
                    // Ordering a new write after one would replay an old training
                    // step, including its optimizer update, merely because both
                    // captures share parameters. Still follow storage aliases
                    // above: a new ordinary reader of an alias must be preserved.
                    //
                    // An unfinished output whose pending liveness is already zero
                    // was fused away into a finished consumer and is retained only
                    // for backward graph topology (not value -- any value needed
                    // by backward is preserved by `saved_storage_readers` below,
                    // which also retains its inputs via `propagate_needed_flags`).
                    // Ordering after it would resurrect the fused-away op after its
                    // other inputs have already released their storage.
                    if (reader_failed || stands_for_reader || out->is_finished()
                            || !out->liveness.pending.active()
                            || out->flag(VarFlags::_kept)) continue;
                    stands_for_reader = true;
                    push_after(out);
                }
            }
        }
    }
    for (Var* saved : saved_storage_readers(written, op))
        push_after(saved);
    if (after.empty()) return;
    // A reader upstream of the op -- the forward a gradient is computed
    // from -- is ordered already by the data it feeds it, and an edge would
    // only keep its output alive until the update: a captured step, whose
    // whole forward is pending when the optimizer is built, held every
    // activation to the end, half as much memory again.
    {
        // Queued marks denote the pending readers we are looking for.
        // Expanded marks denote producers already visited in the upstream walk.
        TraversalQueueMarks upstream("ordered write upstream readers");
        size_t remaining = 0;
        bool inputless_reader = false;
        for (Node* out : after) {
            Op* reader = ((Var*)out)->input();
            if (!reader) {
                inputless_reader = true;
            } else if (!upstream.contains(reader)) {
                upstream.mark_queued(reader);
                ++remaining;
            }
        }
        vector<Node*> stack;
        for (auto& edge : op->_inputs) stack.push_back(edge.node);
        while (remaining && !stack.empty()) {
            Node* v = stack.back();
            stack.pop_back();
            if (v->is_finished()) continue;
            Op* producer = ((Var*)v)->input();
            if (!producer || upstream.expanded(producer)) continue;
            bool is_reader = upstream.contains(producer);
            upstream.mark_expanded(producer);
            if (is_reader && --remaining == 0) break;
            for (auto& edge : producer->_inputs) stack.push_back(edge.node);
        }
        if (!remaining && !inputless_reader) return;
        size_t kept = 0;
        for (Node* out : after) {
            Op* reader = ((Var*)out)->input();
            if (!reader || !upstream.expanded(reader)) after[kept++] = out;
        }
        after.resize(kept);
    }
    if (after.empty()) return;
    op->add_inputs(after);
    // Control edges: they order the two ops and carry no data.
    {
        std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
        auto edge = op->_inputs.end();
        for (size_t i = 0; i < after.size(); i++) {
            edge = std::prev(edge);
            edge->mark_control();
        }
    }
}

void Op::compile_optimize(string& src) {}

void Op::infer_shape() {}
void Op::run() {}
void Op::jit_prepare(JK& jk) {}
void Op::graph_optimize() {}

string Op::name_ex() const {
    string a=name();
    if (ns.data) {
        a += '.';
        a += ns.to_cstring();
    }
    return a;
}

string Op::get_jit_key(JK& jk) {
    JT_GBP_SCOPE(gbp_jit_key);
    jk.clear();
    do_jit_prepare(jk);
    return jk.to_string();
}

vector<pair<string,string>> Op::get_jit_define(bool fused_member) {
    if (fused_member) {
        JK& jk = get_jk();
        jk.clear();
        prepare_codegen_key(jk, true);
        const auto& identity = definition().compile_identity;
        if (!jk.empty() && !identity.empty()) {
            add_jit_define(jk, "op_definition", identity);
            jk.finilize();
        }
        return parse_jit_keys(jk.to_string());
    }
    return parse_jit_keys(get_jit_key(get_jk()));
}

string Op::get_hash_name() {
    JT_GBP_SCOPE(gbp_jit_key);
    string hash_name;
    std::stringstream ss;
    JK& jk = get_jk();
    do_prepare(jk);
    ss << std::hex << std::hash<string>()(jk.to_string());
    hash_name = ss.str();
    return hash_name;
}

bool Op::uses_int64_index() {
    for (Var* var : inputs()) {
        if (var->num >= std::numeric_limits<int32_t>::max()
                || (var->storage_strides.size() && var->num
                    && var->storage_span_bytes() / var->dsize() >= std::numeric_limits<int32_t>::max()))
            return true;
    }
    for (Var* var : outputs()) {
        if (var->num >= std::numeric_limits<int32_t>::max()
                || (var->storage_strides.size() && var->num
                    && var->storage_span_bytes() / var->dsize() >= std::numeric_limits<int32_t>::max()))
            return true;
    }
    return false;
}

void Op::prepare_codegen_key(JK& jk, bool fused_member) {
    JT_GBP_SCOPE(gbp_jit_key);
    memcheck_all_exist();
    jk << name();
    auto pre_size = jk.size;
    const auto backend = execution_backend();
    const bool native_contiguous = !fused_member && is_op(op_ids::contiguous())
        && (backend == BackendId::Cpu
            || (backend == BackendId::Cuda && static_cast<ContiguousOp*>(this)->can_native_cuda_run()));
    if (!native_contiguous)
        prepare_fragment_on(jk, backend);
    if (jk.size == pre_size) {
        // not a jit op
        bool has_cuda = flag(OpFlags::_cuda);
        bool has_cpu = flag(OpFlags::_cpu);
        CHECK(has_cuda || has_cpu);
        jk.clear();
    } else {
        // TODO: fused op do not have inputs,
        //   check use_cuda_op from outputs may not be enough
        bool use_cuda_op = backend != BackendId::Cpu;
        if (backend == BackendId::Cuda && is_op(op_ids::contiguous())
                && static_cast<ContiguousOp*>(this)->cuda_transpose_axis >= 0)
            jk << "«TILED_TRANSPOSE=1";
        bool use_int64_t = uses_int64_index();
        jk << "«JIT:1";
        if (use_cuda_op) {
            jk << "«JIT_cuda:1";
            add_cuda_math_jit_define(jk);
            // TODO: 64bit index in CUDA
            // use_int64_t = false;
        } else {
            if (!op_tls.host_execution_forced && runtime_use_cuda()==2 && requested_backend() != BackendId::Cpu) {
                if (flag(OpFlags::_cuda))
                    LOGf << "Op" << name() >> "'s vars are not allocated in cuda";
                else
                    LOGf << "Op" << name() << "doesn't have cuda version";
            }
            ASSERT(flag(OpFlags::_cpu))
                << "Op" << name() << "doesn't have cpu version";
            jk << "«JIT_cpu:1";
        }
        if (use_int64_t)
            jk << "«index_t:int64";
        else
            jk << "«index_t:int32";
    }
    jk.finilize();
}

void Op::prepare_execution(JK& jk) {
    prepare_execution_on(jk, execution_backend());
}

void Op::prepare_execution_on(JK& jk, BackendId backend) {
    USER_CHECK(!is_meta()) << "Cannot execute meta tensor operation:" << name();
    ConditionalFloat32PrecisionScope precision_scope(float32_precision);
    JT_GBP_SCOPE(gbp_jit_key);
    jk.clear();
    if (is_storage_view()) return;
    auto callback = implementation_on(backend).codegen.prepare;
    USER_CHECK(callback) << "Missing codegen preparation for" << name();
    callback(this, jk);
    const auto& identity = definition().compile_identity;
    if (!jk.empty() && !identity.empty()) {
        add_jit_define(jk, "op_definition", identity);
        jk.finilize();
    }
}

void Op::execute_prepared(JK& jk) {
    execute_prepared_on(jk, execution_backend());
}

void Op::execute_prepared_on(JK& jk, BackendId backend) {
    USER_CHECK(!is_meta()) << "Cannot execute meta tensor operation:" << name();
    ConditionalFloat32PrecisionScope precision_scope(float32_precision);
    if (is_storage_view()) return;
    const auto& kernel = implementation_on(backend).kernel;
    if (!jk.empty()) {
        USER_CHECK(kernel.jit) << "Missing JIT kernel for" << name();
        kernel.jit(this, jk);
    } else {
        USER_CHECK(kernel.native) << "Missing native kernel for" << name();
        kernel.native(this);
    }
}

void Op::do_jit_prepare(JK& jk) { prepare_execution(jk); }
void Op::do_prepare(JK& jk) { prepare_execution(jk); }
void Op::do_run_after_prepare(JK& jk) { execute_prepared(jk); }

void prepare_registered_codegen(Op* op, JK& key) { op->prepare_codegen_key(key); }
void execute_registered_jit(Op* op, JK& key) { op->jit_run(key); }

void Op::run_registered() {
    JK& jk = get_jk();
    prepare_execution(jk);
    execute_prepared(jk);
}

void Op::do_run() { run_registered(); }

string Op::get_filename_from_jit_key(const string& jit_key, const string& suffix) {
    string s;
    if (!jit_key_mapper.find_copy(jit_key, s)) s = jit_key;
    std::stringstream ss;
    if (s.size() > 100) {
        ss << s.substr(0, 90) << "...hash_"
            << std::hex << std::hash<string>()(s);
    } else {
        ss << s << "_hash_" << 
            std::hex << std::hash<string>()(s);
    }
    s = ss.str();
    for (char& c : s) {
        if (!((c>='a' && c<='z') || (c>='A' && c<='Z') || (c>='0' && c<='9')))
            c = '_';
    }
    #ifndef _WIN32
    string filename = cache_path + "/jit/";
    #else
    string filename = cache_path + "\\jit\\";
    #endif
    filename += s;
    filename += "_op";
    filename += suffix;
    return filename;
}

// convert xxx.yyy -> xxx
string Op::op_name_to_file_name(const string& s) {
    auto pos = s.find('.');
    return pos == string::npos ? s : s.substr(0, pos);
}
// convert xxx_xxx -> XxxXxx
string Op::file_name_to_class_name(const string& s) {
    char prev = '_';
    string res;
    res.reserve(s.size());
    for (char c : s) {
        if (c != '_') {
            if (prev == '_')
                res += c-'a'+'A';
            else
                res += c;
        }
        prev = c;
    }
    return res;
}

void Op::jit_run(JK& jk) {
    if (PREDICT_BRANCH_NOT_TAKEN(jit_tier_mode() == 0) && tier0_try_execute_op(this, jk))
        return;
    CodeOp* code_op = is_op(op_ids::code()) ? static_cast<CodeOp*>(this) : nullptr;
    if (code_op && !profiler_enable && code_op->cached_entry_matches(execution_backend())) {
        code_op->cached_jit_entry(this);
        return;
    }
    jit_op_entry_t entry = nullptr;
    if (jit_ops.find_copy(jk.to_cstring(), (size_t)jk.size, entry)) {
        if (code_op) {
            if (entry == &nvrtc_code_op_entry) {
                code_op->nvrtc_code_kernel = nvrtc_find_code_kernel(jk.to_cstring(), (size_t)jk.size);
            } else {
                code_op->nvrtc_code_kernel = nullptr;
            }
            if (code_op->entry_cache_slot && !code_op->has_custom_loop_options()) {
                const BackendId actual_backend = execution_backend();
                code_op->entry_cache_slot->try_publish(
                    entry,
                    code_op->nvrtc_code_kernel,
                    static_cast<int>(actual_backend),
                    uses_int64_index() ? 1 : 0,
                    actual_backend != BackendId::Cpu ? current_code_math_policy_tag() : 0);
            }
        }
        if (PREDICT_BRANCH_NOT_TAKEN(profiler_enable)) {
            // Own the key before running: subsequent preparation can reuse `jk`.
            string jit_key = jk.to_string();
            LOGvvv <<  "Jit op key found:" << jit_key << "jit op entry:" << (void*)entry;
            Profiler::record_and_run(entry, this, jit_key.c_str());
            return;
        }
        LOGvvv <<  "Jit op key found:" << jk.to_cstring() << "jit op entry:" << (void*)entry;
        entry(this);
        return;
    }
    if (tier0_try_execute_op(this, jk))
        return;
    string jit_key = jk.to_string();
    LOGvv << "Jit op key not found:" << jit_key;
    // Serial compilation reaches this path without the parallel compiler's
    // operator context. Capture the name before compilation can release the
    // GIL, and add context only on a cache miss/failure.
    const string description = name();
    jit_op_entry_t op_entry;
    try {
        op_entry = OpCompiler::do_compile(this);
    } catch (const std::exception& error) {
        throw_same_kind(error, "Compiling operator " + description
            + " failed.\n\nReason: " + error.what());
    }
    CHECK(get_jit_key(jk) == jit_key) << "Non-fused compilation changed its JIT key";
    jit_ops.set(jit_key, op_entry);
    publish_jit_key_mapping(jit_key, jit_key);
    if (code_op && code_op->entry_cache_slot && !code_op->has_custom_loop_options()) {
        const BackendId actual_backend = execution_backend();
        code_op->entry_cache_slot->try_publish(
            op_entry,
            code_op->nvrtc_code_kernel,
            static_cast<int>(actual_backend),
            uses_int64_index() ? 1 : 0,
            actual_backend != BackendId::Cpu ? current_code_math_policy_tag() : 0);
    }
    LOGvv << "Get jit op entry:" << (void*)op_entry;
    Profiler::record_and_run(op_entry, this, jit_key.c_str());
}

void Op::statistics(uint64_t& in, uint64_t& out, uint64_t& compute) {
    in = out = compute = 0;
    for (auto& e : _inputs) {
        auto var = e.node->var();
        if (e.reverse().index<0) continue;
        in += var->size;
        compute = std::max(compute, (uint64_t)var->num);
    }
    for (auto& e : _outputs) {
        auto var = e.node->var();
        if (e.index<0) continue;
        out += var->size;
        compute = std::max(compute, (uint64_t)var->num);
    }
}

std::ostream& operator<<(std::ostream& os, const Op* op) {
    if (!op) return os << "Op(0)";
    os << "Op(" << op->id
        << ':' << op->liveness.forward.count()
        << ':' << op->liveness.backward.count()
        << ':' << op->liveness.pending.count()
        << ":i" << op->_inputs.size()
        << ":o" << op->_outputs.size()
        << ":s" << op->is_finished()
        << ":g" << !op->is_stop_grad()
        << "," << op->name_ex();
    if (op->_outputs.size()>1)
        os << "->...";
    else if (op->_outputs.size() == 1) {
        auto v = (Var*)op->_outputs.front().node;
        if (v->name.size())
            os << "->" << v->name;
        else
            os << "->" << v->id;
    }
    os << ')';
    if (trace_py_var) {
        os << '{';
        print_node_trace(op, os);
        os << '}';
    }
    if (op->is_op(op_ids::fused())) {
        os << ((FusedOp*)op)->ops;
    }
    return os;
}

} // jittor
