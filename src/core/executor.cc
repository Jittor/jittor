// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Dun Liang <randonlang@gmail.com>. 
//     Guoye Yang <498731903@qq.com>
//
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <mutex>
#include <algorithm>
#include <functional>
#include <queue>
#ifdef HAS_ACCELERATOR
#include "core/event_queue.h"
#endif
#include "runtime/device.h"
#include "runtime/executor_entry.h"
#include "runtime/rematerialization_scope.h"
#include "runtime/async_exec.h"
#include "runtime/graph_capture.h"
#include "runtime/submission_pipeline.h"
#include "runtime/backend.h"
#include "runtime/backend_fallback.h"
#include "runtime/backend_streams.h"
#include "ops/op_register.h"
#include "ops/composite/contiguous_op.h"
#include "core/executor.h"
#include "core/exec_plan.h"
#include "core/exec_runner.h"
#include "core/var.h"
#include "core/op.h"
#include "mem/allocator.h"
#include "core/graph.h"
#include "core/fused_op.h"
#include "core/fuser.h"
#include "runtime/profiler/profiler_guard.h"
#include "runtime/profiler/step_trace.h"
#include "core/parallel_compiler.h"
#include "core/memory_profiler.h"
#include "debug/nan_checker.h"
#include "core/memory_profiler.h"
#include "utils/seh.h"
#include "utils/cache_compile.h"
#include "core/var_holder.h"
#include "mem/swap.h"
#include "bindings/pybind/py_var_tracer.h"
#include "mem/mem_info.h"

namespace jittor {

EXTERN_LIB MemoryProfiler memory_profiler;
DEFINE_FLAG(int, lazy_execution, 1, "Default enabled, if disable, use immediately eager execution rather than lazy execution, This flag makes error message and traceback information better. But this flag will raise memory consumption and lower the performance.");
DEFINE_FLAG(int, auto_flush_ops, 128, "Pipeline graph construction with device execution on CUDA. Once this many operators have been created since the executor last ran, launch everything pending -- IF that pending work is also worth at least `auto_flush_bytes` (see there). 0 keeps fully lazy execution. Fusion and dead-code elimination still apply within each launched segment; CPU execution is synchronous and never flushes early.");
DEFINE_FLAG(int64, auto_flush_bytes, 8<<20, "How much pending output a flush must be carrying before it is worth taking. A flush CUTS the step's graph into two batches, and fusion is decided within a batch -- so an elementwise chain that straddles the cut becomes two kernels and the second batch pays planning again. That is only worth paying when there is real device work to overlap with. Counting operators cannot tell the two apart: a batch-1 decode step and a batch-8 sequence-256 step build the SAME ~100 operators, but the first has 200 KB of pending output and the second has tens of MB. Measured: gating on operators alone cost 1.09-1.16x on every host-bound case, while removing the flush entirely cost 1.11x on Resnet50 training and 1.16x on a batched transformer. 0 disables the size gate.");
DECLARE_FLAG(int, profile_memory_enable);
DEFINE_FLAG(int, gopt_disable, 0, "Disable graph optimizer.");
DEFINE_FLAG(int, use_threading, 0, "Allow to use python threading with jittor.");

DEFINE_FLAG(int, exec_called, 0, "exec sync called");
DEFINE_FLAG(int, async_execution, 1, "Run an auto-flushed inference or training-forward batch on a worker thread while Python keeps building the graph, where admitted by the CUDA, ROCm, or ACL backend policy. ACL requires `backend_fallback=error`. Every executor entry, and so every read of a Var's data, waits for it first. See runtime/async_exec.h. Backward graph construction stays on the calling thread. 0 executes every batch on the calling thread. Without the worker such a flush also has to carry `auto_flush_bytes` of output to be taken; with it, any auto-flush is. On ACL nothing is auto-flushed at all unless the worker takes it (`async_auto_flush_only`): an inline flush there was measured slower at every batch size.");
DEFINE_FLAG(int, async_flush_ops, 64, "With `async_execution`, such a graph is also flushed to the worker when a module call returns and this many operators have been created since the last flush (`auto_flush_ops` still applies between). 0 flushes at `auto_flush_ops` only.");
DECLARE_FLAG(int, async_min_caller_us);
DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, keep_graph);
DECLARE_FLAG(int, profiler_enable);
DECLARE_FLAG(int, trace_py_var);
EXTERN_LIB list<VarPtr> fetcher_to_free;

struct PendingSubmissionScope {
    SubmissionPipeline& pipeline;
    explicit PendingSubmissionScope(SubmissionPipeline& pipeline)
        : pipeline(pipeline) {
        pipeline.flush_active = true;
    }
    ~PendingSubmissionScope() { pipeline.flush_active = false; }
};

// Memoized DAG query over unfinished ancestors (plus pending FetchOp bridges)
// to detect whether executing `root` would pull in an unfinished collective op
// (NCCL/HCCL/MPI).
// Caller must hold `graph_mutation_mutex()` while calling `depends_on_collective`.
class CollectiveDependencyCache {
public:
    bool depends_on_collective(Node* root) {
        if (!root || root->is_finished()) return false;
        auto it = state_.find(root);
        if (it != state_.end()) return it->second == kHasCollective;

        SmallVector<Frame, 32> stack;
        state_[root] = kVisiting;
        stack.push_back({root, 0, 0, false});

        while (!stack.empty()) {
            Frame& top = stack.back();
            Node* cur = top.node;
            if (!cur->is_var()) {
                Op* op = cur->op();
                if (op->is_collective()) {
                    state_[cur] = kHasCollective;
                    stack.pop_back();
                    if (!stack.empty())
                        propagate_found(stack);
                    return true;
                }
                if (op->flag(OpFlags::_no_input_storage)) {
                    top.next_input = cur->_inputs.size();
                }
            }
            if (top.next_input < cur->_inputs.size()) {
                Node* src = cur->_inputs[top.next_input++].node;
                if (!src || src->is_finished()) continue;
                auto sit = state_.find(src);
                if (sit != state_.end()) {
                    if (sit->second == kHasCollective) {
                        propagate_found(stack);
                        return true;
                    }
                    if (sit->second == kVisiting)
                        top.saw_visiting = true;
                    continue;
                }
                state_[src] = kVisiting;
                stack.push_back({src, 0, 0, false});
                continue;
            }
            // Mirror `build_exec_plan`: a Var with a queued FetchOp pulls that
            // FetchOp (and all of the FetchOp's other inputs, which may include
            // a pending collective) into any batch that collects this Var.
            if (PREDICT_BRANCH_NOT_TAKEN(cur->flags.get(NodeFlags::_fetch))
                    && top.next_fetch_output < cur->_outputs.size()) {
                Node* dst = cur->_outputs[top.next_fetch_output++].node;
                if (!dst || dst->is_finished()
                        || !dst->flags.get(NodeFlags::_fetch)
                        || !dst->liveness.pending.active())
                    continue;
                auto sit = state_.find(dst);
                if (sit != state_.end()) {
                    if (sit->second == kHasCollective) {
                        propagate_found(stack);
                        return true;
                    }
                    if (sit->second == kVisiting)
                        top.saw_visiting = true;
                    continue;
                }
                state_[dst] = kVisiting;
                stack.push_back({dst, 0, 0, false});
                continue;
            }
            const bool saw_visiting = top.saw_visiting;
            stack.pop_back();
            if (saw_visiting) {
                state_.erase(cur);
                if (!stack.empty())
                    stack.back().saw_visiting = true;
            } else {
                state_[cur] = kClean;
            }
        }
        return false;
    }

private:
    struct Frame {
        Node* node;
        size_t next_input;
        size_t next_fetch_output;
        bool saw_visiting;
    };
    static constexpr uint8_t kVisiting = 1;
    static constexpr uint8_t kClean = 2;
    static constexpr uint8_t kHasCollective = 3;

    void propagate_found(const SmallVector<Frame, 32>& stack) {
        for (const auto& f : stack)
            state_[f.node] = kHasCollective;
    }

    unordered_map<Node*, uint8_t> state_;
};

// Whether an auto-flush may hand its batch to the worker thread
// (runtime/async_exec.h): then it costs this thread only the planning, and is
// taken without the size gate below and, at module boundaries, sooner.
//
// Not once a second Python thread has used jittor: the worker stands down for
// good (async_exec.cc), and so do the extra flushes it was taken for -- every
// flush releases the GIL inside the executor, and two threads building one
// graph is not something the executor serializes. Nor where the worker does
// not run at all (anywhere but CUDA, ROCm and ACL, see `may_run_async`): there the
// extra flushes would only cut fusion.
static bool worker_admits_accelerator() {
    const BackendId accelerator = accelerator_backend_id();
    if (accelerator != BackendId::Cuda && accelerator != BackendId::Rocm
            && accelerator != BackendId::Acl) return false;
    const auto& policy = backend_ops(accelerator).execution;
    if (policy.async_requires_strict_fallback
            && runtime_backend_fallback().policy != "error")
        return false;
    // Asked here rather than in `may_run_async` alone so that a backend which
    // only flushes for the worker (`async_auto_flush_only`) stops flushing
    // too, instead of paying for a cut nobody takes.
    return !policy.async_handover_must_pay || !async_min_caller_us
        || async_exec_handover_pays();
}

// Whether the graph being built is one the worker may take. An inference
// graph always; a training forward's where the backend's policy admits fresh
// submission (`async_admits_grad`). The backward's own
// construction window is excluded either way, in `auto_flush`.
static bool worker_admits_grad() {
    return runtime_flag_no_grad()
        || backend_ops(accelerator_backend_id()).execution.async_admits_grad;
}

static bool deferrable_flush() {
    return async_execution && worker_admits_grad()
        && auto_flush_ops > 0 && async_flush_ops > 0 && lazy_execution
        && !keep_graph && !save_mem && !check_graph
        && !graph_capture_active() && !state_capture_active()
        && !profiler_enable && !profile_memory_enable
        && !trace_py_var && !step_trace_active()
        && async_exec_single_thread() && worker_admits_accelerator();
}

#ifdef HAS_ACCELERATOR
static inline bool is_non_fusing_async_train() {
    if (runtime_flag_no_grad()) return false;
    const auto& policy = backend_ops(accelerator_backend_id()).execution;
    return !policy.supports_generated_device_kernels && policy.async_admits_grad;
}
#endif

bool step_readout_ready(Node* node) {
    if (!runtime_submission_pipeline().step_readout_depth || !node->is_var()) return false;
    auto* value = node->var();
    // Allocation alone is not proof of execution (e.g. a preallocated CodeOp
    // output). _kept is set by the runner after successful execution.
    return value->flag(VarFlags::_kept) && value->num >= 0
        && (value->mem_ptr || !value->size)
        && !value->flag(VarFlags::_execution_failed);
}

void Executor::auto_flush() {
#ifdef HAS_ACCELERATOR
    auto& pipeline = runtime_submission_pipeline();
    const bool global_cuda = runtime_use_cuda() != 0;
    const BackendId accel = accelerator_backend_id();
    if (pipeline.flush_active || accel == BackendId::Cpu
            || (!global_cuda && !explicit_tensor_placement_made.load(std::memory_order_relaxed))
            || pipeline.grad_construction_depth
            || pipeline.step_readout_depth)
        return;
    // Inside Optimizer.step() (`node_order != 0`), let `flush_after_step` hand
    // off backward + optimizer updates as one batch instead of splitting them.
    if (is_non_fusing_async_train() && construction_node_order() != 0)
        return;
    const auto& policy = backend_ops(accel).execution;
    const bool deferrable = deferrable_flush();
    if (!policy.supports_auto_flush && !(policy.async_auto_flush_only && deferrable))
        return;
    // If the previous accelerator inference batch still has work, let Python
    // build a little more before entering the executor and waiting on it.
    // Bound the extension in operators. Explicit synchronization still submits
    // its roots immediately, and capture keeps its fixed boundaries.
    const int64 inflight_limit = is_non_fusing_async_train()
        ? 4LL * std::max(auto_flush_ops, async_flush_ops)
        : 2LL * std::max(auto_flush_ops, async_flush_ops);
    if (deferrable && worker_admits_grad() && !keep_graph && lazy_execution
            && (accel == BackendId::Cuda || accel == BackendId::Acl || accel == BackendId::Rocm)
            && async_exec_inflight.load(std::memory_order_acquire)
            && Op::number_of_created_ops - pipeline.last_run_ops < inflight_limit)
        return;
    vector<Var*> vars;
    int64 pending_bytes = 0;
    auto& holder_state = runtime_holder_state();
    {
        const bool check_collectives = PREDICT_BRANCH_NOT_TAKEN(has_pending_collective_ops());
        CollectiveDependencyCache collective_deps;
        std::unique_lock<GraphMutationMutex> graph_guard(graph_mutation_mutex(), std::defer_lock);
        if (check_collectives) graph_guard.lock();
        holder_state.for_each_pending([&](VarHolder* holder) -> bool {
            auto var = holder->var;
            if (var->is_meta || var->is_finished()) return false;
            if (var->_outputs.size()) return true;
            // Recovery work must not implicitly retry a failed, unrelated graph.
            // Explicit roots and their data dependencies still run normally.
            if (var->flag(VarFlags::_execution_failed)) return true;
            // The third place a kept graph must not be picked up as a
            // bystander (see `top_weak_sync` and `sync_all`), and the easiest
            // to miss: this fires in the middle of the NEXT call's
            // construction, so the kept graph is re-executed while the caller
            // is still building the work that was going to replace it.
            if (var->flag(VarFlags::_kept)) return true;
            if (!global_cuda
                    && !(var->placement.explicit_backend
                         && var->placement.device.backend != BackendId::Cpu))
                return true;
            auto op = var->input();
            if (op && op->flag(OpFlags::_must_stay_pending)) return true;
            // Nor a var an elementwise op is still to compute. Launched now it
            // is written out, and a training forward keeps it for the backward,
            // where it would otherwise have fused into its readers and never
            // existed: where the cut fell decided how many of them a ViT-B/16
            // step kept, and its peak moved by 0.33 GB between
            // `auto_flush_ops` 120 and 136. What such a var reads is launched
            // when something that must be written out -- a matmul, a
            // convolution, a reduction -- needs it.
            // In inference a storage view can be consumed as a slice of a
            // pending expression. Submitting the view early writes the entire
            // expression even when all of its consumers read individual slices.
            if (runtime_flag_no_grad()) {
                while (op && op->is_storage_view() && op->inputs().size() == 1)
                    op = op->inputs().front()->input();
            }
            if (op && (op->type() == OpType::element || op->type() == OpType::broadcast))
                return true;
            // Rank-local op-count/byte thresholds can diverge across ranks under
            // dynamic padding or data-dependent control flow. Never launch an
            // unfinished collective subgraph speculatively from auto_flush.
            if (check_collectives && collective_deps.depends_on_collective(var))
                return true;
            vars.push_back(var);
            pending_bytes += var->size;
            return true;
        });
    }
    // Enough operators, but is there enough work? Cutting the graph costs
    // a fusion boundary and a second planning pass; that only pays for
    // itself when the device has something substantial to chew on
    // meanwhile. Re-arm rather than flush when it does not, so the next
    // decision is another `auto_flush_ops` away instead of every op.
    if (vars.size() && (auto_flush_bytes <= 0 || pending_bytes >= auto_flush_bytes
                        || deferrable)) {
        PendingSubmissionScope scope(pipeline);
        run_sync(vars, false, false, deferrable);
    } else {
        pipeline.last_run_ops = Op::number_of_created_ops;
    }
#endif
}

void Executor::flush_at_module_boundary() {
    // Counted in operators, never timed: the cut points have to repeat
    // identically from step to step (see `SubmissionPipeline::last_run_ops`).
    // At a module's return rather than mid-module, so a block -- a residual
    // unit, a transformer layer -- stays in one batch where it can.
    auto& pipeline = runtime_submission_pipeline();
    int64 threshold = async_flush_ops;
#ifdef HAS_ACCELERATOR
    if (auto_flush_ops > 0 && is_non_fusing_async_train())
        threshold = std::max<int64>(threshold, 2LL * auto_flush_ops);
#endif
    if (async_flush_ops > 0
            && Op::number_of_created_ops - pipeline.last_run_ops >= threshold
            && deferrable_flush()) {
        const auto previous = pipeline.last_run_ops;
        const int calls = exec_called;
        auto_flush();
        // An elementwise-only module has no eligible root to submit. Keep
        // its pending work in the accelerator budget so the next module's
        // matmul or conv can hand it off. Per-op auto_flush still re-arms
        // empty scans; module boundaries must not pretend such a scan ran.
        const BackendId accel = accelerator_backend_id();
        if (exec_called == calls && !has_pending_collective_ops()
                && (accel == BackendId::Cuda || accel == BackendId::Acl || accel == BackendId::Rocm))
            pipeline.last_run_ops = previous;
    }
}

static bool has_dynamic_inputs(const vector<Var*>& roots);

#ifdef HAS_ACCELERATOR
static bool can_async_pipeline_train() {
    auto& pipeline = runtime_submission_pipeline();
    if (pipeline.flush_active || !runtime_use_cuda() || !lazy_execution
            || pipeline.grad_construction_depth || pipeline.step_readout_depth
            || keep_graph || save_mem || check_graph
            || graph_capture_active() || state_capture_active()
            || auto_flush_ops <= 0 || profiler_enable || profile_memory_enable
            || trace_py_var || step_trace_active())
        return false;
    const auto& policy = backend_ops(accelerator_backend_id()).execution;
    // Only on backends where cutting before backward loses no forward/backward
    // fusion (supports_generated_device_kernels == false, e.g. ACL) and the
    // worker admits training graphs.
    if (policy.supports_generated_device_kernels || !policy.async_admits_grad)
        return false;
    return deferrable_flush() && use_pinned_host_memory()
        && !backend_compute_stream_has_active_user_stream();
}

static bool is_deferrable_root(Var* v) {
    if (!v || v->is_finished() || v->flag(VarFlags::_kept)
            || v->flag(VarFlags::_execution_failed)
            || v->flag(VarFlags::_graph_freed))
        return false;
    Op* producer = v->input();
    return producer && !producer->flag(OpFlags::_must_stay_pending);
}

static bool has_at_least_n_pending_ops(Var* root, int limit) {
    if (!root || root->is_finished() || !root->input()) return false;
    TraversalEpoch epoch("flush_before_grad");
    SmallVector<Op*, 16> stack;
    Op* start = root->input();
    epoch.mark(start);
    stack.push_back(start);
    int count = 0;
    while (!stack.empty()) {
        Op* op = stack.back();
        stack.pop_back();
        if (++count >= limit) return true;
        if (op->flag(OpFlags::_no_input_storage)) continue;
        for (Var* in : op->inputs()) {
            if (!in->is_finished() && in->input() && !epoch.marked(in->input())) {
                epoch.mark(in->input());
                stack.push_back(in->input());
            }
        }
    }
    return false;
}
#endif

void Executor::flush_before_grad(Var* loss) {
#ifdef HAS_ACCELERATOR
    if (!is_deferrable_root(loss) || !can_async_pipeline_train())
        return;
    // Never stall on an earlier async batch that is still running.
    if (async_exec_inflight.load(std::memory_order_acquire))
        return;
    // Skip tiny micro-graphs where handover overhead outweighs backward build.
    if (!has_at_least_n_pending_ops(loss, 8))
        return;
    if (has_dynamic_inputs({loss}))
        return;
    if (PREDICT_BRANCH_NOT_TAKEN(has_pending_collective_ops())) {
        std::lock_guard<GraphMutationMutex> graph_guard(graph_mutation_mutex());
        CollectiveDependencyCache collective_deps;
        if (collective_deps.depends_on_collective(loss))
            return;
    }
    PendingSubmissionScope scope(runtime_submission_pipeline());
    run_sync({loss}, false, false, /*may_defer=*/true, /*defer_only=*/true);
#else
    (void)loss;
#endif
}

void Executor::sync_before_backward(vector<Var*> grad_targets, Var* loss) {
#ifdef HAS_ACCELERATOR
    if (can_async_pipeline_train()) {
        if (is_deferrable_root(loss))
            grad_targets.push_back(loss);
        PendingSubmissionScope scope(runtime_submission_pipeline());
        run_sync(move(grad_targets), /*device_sync=*/false, /*weak_sync=*/true,
                 /*may_defer=*/true, /*defer_only=*/false);
        return;
    }
#else
    (void)loss;
#endif
    run_sync(move(grad_targets), /*device_sync=*/false, /*weak_sync=*/true);
}

void Executor::flush_after_step(vector<Var*> params) {
#ifdef HAS_ACCELERATOR
    if (params.empty() || !can_async_pipeline_train())
        return;
    // Never stall the caller if the worker is still finishing the forward.
    if (async_exec_inflight.load(std::memory_order_acquire))
        return;
    vector<Var*> pending;
    pending.reserve(params.size());
    for (Var* v : params) {
        if (is_deferrable_root(v))
            pending.push_back(v);
    }
    if (pending.empty() || has_dynamic_inputs(pending))
        return;
    if (PREDICT_BRANCH_NOT_TAKEN(has_pending_collective_ops())) {
        std::lock_guard<GraphMutationMutex> graph_guard(graph_mutation_mutex());
        CollectiveDependencyCache collective_deps;
        for (Var* v : pending) {
            if (collective_deps.depends_on_collective(v))
                return;
        }
    }
    PendingSubmissionScope scope(runtime_submission_pipeline());
    run_sync(move(pending), /*device_sync=*/false, /*weak_sync=*/false,
             /*may_defer=*/true, /*defer_only=*/true);
#else
    (void)params;
#endif
}

void Executor::flush_pending_non_kept() {
#ifdef HAS_ACCELERATOR
    auto& pipeline = runtime_submission_pipeline();
    const bool global_cuda = runtime_use_cuda() != 0;
    if (pipeline.flush_active || accelerator_backend_id() == BackendId::Cpu
            || (!global_cuda && !explicit_tensor_placement_made.load(std::memory_order_relaxed))
            || pipeline.grad_construction_depth
            || pipeline.step_readout_depth || keep_graph || graph_capture_active())
        return;
    vector<Var*> vars;
    auto& holder_state = runtime_holder_state();
    {
        const bool check_collectives = PREDICT_BRANCH_NOT_TAKEN(has_pending_collective_ops());
        CollectiveDependencyCache collective_deps;
        std::unique_lock<GraphMutationMutex> graph_guard(graph_mutation_mutex(), std::defer_lock);
        if (check_collectives) graph_guard.lock();
        holder_state.for_each_pending([&](VarHolder* holder) -> bool {
            auto var = holder->var;
            if (var->is_meta || var->is_finished()) return false;
            if (var->_outputs.size()) return true;
            if (var->flag(VarFlags::_execution_failed)) return true;
            if (var->flag(VarFlags::_kept)) return true;
            if (!global_cuda
                    && !(var->placement.explicit_backend
                         && var->placement.device.backend != BackendId::Cpu))
                return true;
            auto op = var->input();
            if (op && op->flag(OpFlags::_must_stay_pending)) return true;
            if (runtime_flag_no_grad()) {
                while (op && op->is_storage_view() && op->inputs().size() == 1)
                    op = op->inputs().front()->input();
            }
            if (op && (op->type() == OpType::element || op->type() == OpType::broadcast))
                return true;
            if (check_collectives && collective_deps.depends_on_collective(var))
                return true;
            vars.push_back(var);
            return true;
        });
    }
    if (!vars.empty()) {
        PendingSubmissionScope scope(pipeline);
        run_sync(vars, false, false, false);
    }
#endif
}

void flush_at_module_boundary_entry() {
    runtime_executor().flush_at_module_boundary();
}

void flush_pending_non_kept_entry() {
    runtime_executor().flush_pending_non_kept();
}

void Executor::submit_pending(Var* target, bool force) {
    auto& pipeline = runtime_submission_pipeline();
    if (target && target->is_meta) {
        USER_CHECK(!force) << "Cannot submit meta tensor: no data storage";
        return;
    }
    if (!target || pipeline.flush_active || target->is_finished()) return;

    const bool defer_dynamic = lazy_execution && !keep_graph
        && !graph_capture_active() && !state_capture_active();
    if (force || (target->has_dynamic_shape() && !defer_dynamic)) {
        PendingSubmissionScope scope(pipeline);
        run_sync({target}, false, false);
        CHECK(!target->has_dynamic_shape()) << target << "has an unresolved dynamic shape";
        return;
    }

#ifdef HAS_ACCELERATOR
    if (auto_flush_ops > 0) {
        const int64 threshold = is_non_fusing_async_train()
            ? 2LL * auto_flush_ops : int64(auto_flush_ops);
        if (Op::number_of_created_ops - pipeline.last_run_ops >= threshold)
            auto_flush();
    }
#endif

    // Under `keep_graph`, flushing leaves every captured op unfinished and
    // cannot reduce `number_of_lived_ops`; forcing a sync on every subsequent
    // holder creation would re-execute the growing kept graph O(N^2) times.
    if (target->is_finished()
            || (lazy_execution && (keep_graph || Op::number_of_lived_ops < 100000))) return;
    if (lazy_execution && PREDICT_BRANCH_NOT_TAKEN(has_pending_collective_ops())) {
        std::lock_guard<GraphMutationMutex> graph_guard(graph_mutation_mutex());
        CollectiveDependencyCache collective_deps;
        if (collective_deps.depends_on_collective(target))
            return;
    }
    auto eager_target = target;
    for (int i=0; i<5; i++) {
        auto op = eager_target->input();
        if (!op) break;
        if (i==0 && op->flag(OpFlags::_must_stay_pending)) return;
        if (op->type() == OpType::other || op->type() == OpType::reduce
                || op->inputs().size() == 0)
            break;
        if (op->type() == OpType::broadcast) return;
        eager_target = op->inputs().front();
    }
    PendingSubmissionScope scope(pipeline);
    run_sync({target}, true);
}

Op* load_fused_op(FusedOp& fused_op, vector<int>& fuse_ops, vector<Op*>& ops, int ll, int rr, int64 tt) {
    (void)tt;
    if (rr - ll == 1) {
        Op* op = ops[fuse_ops[ll]];
        if (op->is_op(op_ids::contiguous())) {
            const auto backend = op->execution_backend();
            if (backend == BackendId::Cpu)
                return op;
            if (backend == BackendId::Cuda) {
                const auto* contiguous = static_cast<ContiguousOp*>(op);
                if (contiguous->can_native_cuda_run()
                        || contiguous->cuda_copy_width > 1 || contiguous->cuda_transpose_axis >= 0)
                    return op;
            }
        }
    }

    fused_op.ops.clear();
    fused_op.edges.clear();
    // Membership through the segment's own index rather than a traversal
    // mark: a mark writes every node's `tflag`, and on the async worker this
    // runs while the Python thread builds the graph, outside the graph lock.
    for (int i=ll; i<rr; i++) {
        int opid = fuse_ops[i];
        Op* op = ops[opid];
        fused_op.ops.push_back(op);
    }
    LOGvvv << "Prepare fused_op" << fused_op.ops;
    fused_op.update_ops_and_edges();
    return &fused_op;
}

static void top_weak_sync(vector<Var*>& vars) {
    if (vars.size() == 1 && !vars[0]->is_finished()) {
        auto& roots = runtime_holder_state();
        auto* holder = roots.peek_pending();
        if (!holder || holder->var->id > vars[0]->id)
            return;
        if (holder->var == vars[0]) {
            roots.consume_pending();
            auto* next = roots.peek_pending();
            if (!next || next->var->id > vars[0]->id)
                return;
        }
    }
    TraversalEpoch epoch("top_weak_sync");
    int64 max_id=0;
    for (auto v : vars) {
        if (v->is_finished()) continue;
        max_id = std::max(v->id, max_id);
        epoch.mark(v);
    }
    const bool check_collectives = PREDICT_BRANCH_NOT_TAKEN(has_pending_collective_ops());
    CollectiveDependencyCache collective_deps;
    std::unique_lock<GraphMutationMutex> graph_guard(graph_mutation_mutex(), std::defer_lock);
    if (check_collectives) graph_guard.lock();
    while (true) {
        auto& roots = runtime_holder_state();
        auto holder = roots.peek_pending();
        if (!holder) break;
        auto v = holder->var;
        if (v->id > max_id) break;
        roots.consume_pending();
        if (v->is_meta || epoch.marked(v)) continue;
        if (v->_outputs.size()) continue;
        if (v->is_finished()) continue;
        // A failed root belongs to its explicit caller, not this batch.
        if (v->flag(VarFlags::_execution_failed)) continue;
        // A kept graph is run on purpose, by whoever kept it, and never as a
        // bystander of somebody else's sync. Widening a batch with one costs a
        // full re-execution of a graph nobody asked for -- traced on a
        // step-sized capture, every one of these three paths ran the whole
        // 316-operator graph again behind the caller's back.
        //
        // And re-execution is not always merely wasted. `share_with` lets an
        // operator's output land in a buffer the same graph reads, which is
        // how a replay advances state in place; for such a graph an
        // unrequested run is a silent state change, with the operator counts
        // and every statistic still looking right. So the rule is strict:
        // only the owner runs it.
        //
        // Consumers are unaffected. This only widens the ROOTS, and phase 2
        // still collects any unfinished input of what was actually requested,
        // kept or not.
        if (v->flag(VarFlags::_kept)) continue;
        // A custom backward can hold an input tape only for its gradient.
        // Like auto_flush, weak sync must not turn that saved holder into a
        // forward data request. Explicit roots and real input edges still run.
        Op* producer = v->input();
        if (producer && producer->flag(OpFlags::_must_stay_pending)) continue;
        // Never widen a rank-local weak sync (e.g., `bool(mask.all())` ->
        // `.item()`) with a bystander root that depends on an unfinished
        // collective op; otherwise ranks can launch collectives out of order
        // or on mismatched shapes and deadlock/corrupt NCCL/HCCL/MPI state.
        if (check_collectives && collective_deps.depends_on_collective(v)) continue;
        vars.push_back(v);
    }
}

// One batch, in seven phases. The phase boundaries are marked below with
// `// == phase n ==`; the split between planning and running is between
// phases 5 and 6 (see the contract in executor.h).
//
//   1 setup     pick the batch's allocators, remember the entry device, and
//               (weak sync) widen `vars` with older pending holder Vars.
//   2 collect   BFS from `vars` over unfinished inputs -- plus outputs, so a
//               fetch already queued on a collected Var joins this batch --
//               then run graph optimizers and redo the BFS until no op still
//               asks for one. Splits the result into `ops` and `all_vars` and
//               numbers both under the batch stamp `tt`.
//   3 fuse      `count_fuse` partitions `ops` into fused segments (union-find
//               in `father`) and marks, per var, whether it may stay inside a
//               kernel (`var_fused`).
//   4 order     topological sort over the segments -> `queue`, the order the
//               segments will be executed in. Ties break on `Op::order`.
//   5 order     topological sort inside each segment -> `fuse_ops`, all
//               segments' ops concatenated, with `range` holding the split
//               points. Ops shared by several segments are duplicated into
//               each (`sharegraph`) rather than being cut out.
//   ~ compile   `parallel_compile_all_ops` compiles every segment before any
//               of them runs, so no compilation happens mid-execution. This
//               is the last reader of the batch numbering; the batch stamp is
//               released right after it.
//   6 execute   per segment: load it into `fused_op`, select the device,
//               allocate outputs, migrate across the host/device boundary,
//               launch, then release the liveness the batch held.
//   7 finish    assert the requested Vars are backed, wait for every device
//               the batch launched on if asked, restore the entry device.
// Whether the walk below would find anything to resolve: an op it visits that
// reads a var of unknown shape. Same ops, same test, but no order and no
// containers of its own -- a stamp on each node and a stack reused across
// calls. Almost no batch has such an input, and building the ordered walk's
// hash set and vectors for every one of them was a cost on every sync. The
// stack can be shared because nothing here re-enters the executor.
static bool has_dynamic_inputs(const vector<Var*>& roots) {
    // A single-input path needs neither a traversal stamp nor a stack.
    // Bound the walk so cycles and branches always go to the marked traversal.
    if (roots.size() == 1 && !runtime_submission_pipeline().step_readout_depth) {
        Var* v = roots.front();
        for (int depth = 0; depth < 8; ++depth) {
            if (v->is_finished() || !v->input()) return false;
            Op* op = v->input();
            if (op->_inputs.size() != 1 || op->_outputs.size() != 1
                    || op->_inputs.front().is_control() || op->flag(OpFlags::_no_input_storage)) break;
            v = op->input(0);
            if (op->needs_shape_reinfer() || op->output(0)->has_dynamic_shape()
                    || v->has_dynamic_shape() || v->has_unresolved_storage_layout())
                return true;
        }
        if (v->is_finished()) return false;
    }
    thread_local vector<Op*> stack;
    TraversalEpoch epoch("resolve_dynamic_inputs");
    stack.clear();
    for (auto* var : roots)
        if (!var->is_finished() && !step_readout_ready(var)
                && var->input() && !epoch.marked(var->input())) {
            epoch.mark(var->input());
            stack.push_back(var->input());
        }
    while (!stack.empty()) {
        Op* op = stack.back();
        stack.pop_back();
        if (op->flag(OpFlags::_no_input_storage)) continue;
        if (op->needs_shape_reinfer()) return true;
        for (auto* output : op->outputs())
            if (output->has_dynamic_shape()) return true;
        for (auto* input : op->inputs()) {
            if (input->has_dynamic_shape() || input->has_unresolved_storage_layout()) return true;
            if (!input->is_finished() && !step_readout_ready(input)
                    && input->input() && !epoch.marked(input->input())) {
                epoch.mark(input->input());
                stack.push_back(input->input());
            }
        }
    }
    return false;
}

static void mark_downstream_vars_failed(
        const vector<Op*>& ordered, size_t start_idx, const unordered_set<Var*>& seed_failed) {
    unordered_set<Var*> failed_vars = seed_failed;
    for (size_t j = start_idx; j < ordered.size(); ++j) {
        Op* o = ordered[j];
        bool depends_on_failed = false;
        for (auto* in : o->inputs()) {
            if (failed_vars.count(in) || in->flag(VarFlags::_execution_failed)) {
                depends_on_failed = true;
                break;
            }
        }
        if (!depends_on_failed) continue;
        for (auto* out : o->outputs()) {
            if (!out->is_finished())
                out->set_flag(VarFlags::_execution_failed);
            failed_vars.insert(out);
        }
    }
}

void infer_shape_or_mark_failed(Op* op, const vector<Op*>& ordered, size_t op_index) {
    try {
        op->infer_shape();
    } catch (...) {
        // Mark unfinished outputs of the failing op and its forward dependents
        // `_execution_failed` so unrelated weak_sync / auto_flush / sync_all
        // calls recover cleanly while explicit sync on the failed var still
        // re-raises (pending_dynamic_inputs stays armed).
        unordered_set<Var*> seed_failed;
        for (auto* out : op->outputs()) {
            if (!out->is_finished())
                out->set_flag(VarFlags::_execution_failed);
            seed_failed.insert(out);
        }
        mark_downstream_vars_failed(ordered, op_index + 1, seed_failed);
        throw;
    }
    // Clear only after infer_shape() succeeds with concrete inputs so a thrown
    // validation error (e.g. empty max/min or invalid reshape) stays armed.
    op->pending_dynamic_inputs = false;
}

bool resolve_dynamic_inputs(Executor& executor, const vector<Var*>& roots) {
    // Resolve data-dependent extents in wavefront batches before fusion or
    // kernel compilation. Independent dynamic producers on the same frontier
    // execute in a single batched `run_sync` instead of one-by-one syncs,
    // and downstream ops propagate concrete shapes via `infer_shape()` without
    // forcing intermediate materializations.
    if (!has_dynamic_inputs(roots)) return false;
    unordered_set<Var*> initially_dynamic;
    unordered_set<Var*> dirty_vars;
    for (;;) {
        vector<std::pair<Op*, bool>> pending;
        unordered_set<Op*> seen;
        vector<Op*> ordered;
        for (auto* var : roots)
            if (!var->is_finished() && !step_readout_ready(var) && var->input())
                pending.emplace_back(var->input(), false);
        while (!pending.empty()) {
            auto entry = pending.back();
            pending.pop_back();
            auto* op = entry.first;
            if (entry.second) {
                ordered.push_back(op);
                continue;
            }
            if (!seen.insert(op).second) continue;
            pending.emplace_back(op, true);
            if (op->flag(OpFlags::_no_input_storage)) continue;
            for (auto* input : op->inputs())
                if (!input->is_finished() && !step_readout_ready(input) && input->input())
                    pending.emplace_back(input->input(), false);
        }

        vector<Var*> frontier;
        unordered_set<Var*> frontier_set;
        unordered_set<Op*> blocked_ops;
        for (size_t idx = 0; idx < ordered.size(); ++idx) {
            auto* op = ordered[idx];
            if (op->is_finished() || op->flag(OpFlags::_no_input_storage)) continue;
            bool has_dyn_in = false;
            bool has_dyn_out = false;
            for (auto* out : op->outputs())
                if (out->has_dynamic_shape()) { has_dyn_out = true; break; }
            bool op_dirty = op->needs_shape_reinfer() || has_dyn_out;
            for (auto* input : op->inputs()) {
                if (dirty_vars.count(input)) op_dirty = true;
                Op* prod = input->input();
                bool prod_blocked = prod && blocked_ops.count(prod);
                if (input->has_dynamic_shape()) {
                    initially_dynamic.insert(input);
                    has_dyn_in = true;
                    if (!prod_blocked && frontier_set.insert(input).second) {
                        frontier.push_back(input);
                    }
                } else if (prod_blocked || input->has_unresolved_storage_layout()) {
                    // Input has a concrete logical shape but its producer is
                    // still blocked behind an unresolved frontier or still
                    // carries provisional storage layout; defer re-inference
                    // until the producer resolves its concrete layout.
                    has_dyn_in = true;
                } else if (initially_dynamic.count(input)) {
                    // Resolved as a side effect of an earlier wavefront sync
                    // (e.g., sibling output of a multi-output WhereOp).
                    dirty_vars.insert(input);
                    op_dirty = true;
                }
            }
            if (has_dyn_in) {
                blocked_ops.insert(op);
                continue;
            }
            if (op_dirty) {
                infer_shape_or_mark_failed(op, ordered, idx);
                for (auto* out : op->outputs()) {
                    if (out->has_dynamic_shape())
                        initially_dynamic.insert(out);
                    else
                        dirty_vars.insert(out);
                }
            }
        }

        if (frontier.empty()) break;

        try {
            executor.run_sync(frontier, false, false);
        } catch (...) {
            unordered_set<Var*> seed_failed;
            for (auto* v : frontier) {
                if (!v->is_finished())
                    v->set_flag(VarFlags::_execution_failed);
                seed_failed.insert(v);
            }
            mark_downstream_vars_failed(ordered, 0, seed_failed);
            throw;
        }
        for (auto* v : frontier) {
            CHECK(!v->has_dynamic_shape()) << "Dynamic input shape was not resolved";
            dirty_vars.insert(v);
        }
    }
    return true;
}

// When each var of the batch has been used for the last time, as a queue
// position: the Runner drops the var's hold after that segment (see
// `ExecPlan::release_after`). A segment is read exactly as `run_exec_plan`
// reads it -- its `fuse_ops` range, plus the root op itself -- and a var is
// counted as used by every op that has it as an input or an output, from the
// edge snapshot the planner recorded. The vars the caller asked for head
// `all_vars` and are never scheduled: phase 7 checks them, and they stay held
// to the end, as does anything no segment names.
static void schedule_hold_release(ExecPlan& plan) {
    const int n = plan.queue.size();
    if (plan.cached_plan && (int)plan.cached_plan->release_after_begin.size() == n + 1) {
        const auto& beg = plan.cached_plan->release_after_begin;
        const auto& flat = plan.cached_plan->release_after_flat;
        plan.release_after.resize(n);
        plan.release_bytes.assign(n, 0);
        for (int rid = 0; rid < n; ++rid) {
            const int b = beg[rid];
            const int e = beg[rid + 1];
            auto& dst = plan.release_after[rid];
            if (b < e) {
                dst.assign(flat.begin() + b, flat.begin() + e);
                int64 rbytes = 0;
                for (int k = b; k < e; ++k) {
                    Var* v = plan.all_vars[flat[k]];
                    if (!v->holder && (v->is_stop_grad()
                            || !v->flag(VarFlags::_needed_by_backward)
                            || v->liveness.backward.count() <= plan.batch_hold_per_var))
                        rbytes += v->size;
                }
                plan.release_bytes[rid] = rbytes;
            }
        }
        return;
    }
    vector<int>& last_use = plan.scratch.last_use;
    last_use.assign(plan.all_vars.size(), -1);
    // A var's batch index is its position in `all_vars`; one that is not of
    // this batch, or among the vars the caller asked for, is not scheduled.
    auto index_of = [&](Var* v) {
        int i = v->batch_index_in(plan.stamp);
        return i >= plan.start_var_num && i < (int)plan.all_vars.size()
            && plan.all_vars[i] == v ? i : -1;
    };
    auto touch = [&](int op_index, int rid) {
        for (int k = plan.op_inputs_begin[op_index]; k < plan.op_inputs_begin[op_index + 1]; k++) {
            int i = index_of(plan.op_inputs[k].first);
            if (i >= 0) last_use[i] = rid;
        }
        for (int k = plan.op_outputs_begin[op_index]; k < plan.op_outputs_begin[op_index + 1]; k++) {
            int i = index_of(plan.op_outputs[k]);
            if (i >= 0) last_use[i] = rid;
        }
    };
    for (int rid = 0; rid < n; rid++) {
        touch(plan.queue[rid], rid);
        int ll = rid < n - 1 ? plan.range[n - rid - 2] : 0;
        int rr = plan.range[n - rid - 1];
        for (int k = ll; k < rr; k++) touch(plan.fuse_ops[k], rid);
    }
    // `ExecPlan::clear` emptied each segment's list and kept its storage.
    plan.release_after.resize(n);
    plan.release_bytes.assign(n, 0);
    for (int i = 0; i < (int)last_use.size(); i++) {
        if (last_use[i] >= 0) {
            plan.release_after[last_use[i]].push_back(i);
            Var* v = plan.all_vars[i];
            if (!v->holder && (v->is_stop_grad()
                    || !v->flag(VarFlags::_needed_by_backward)
                    || v->liveness.backward.count() <= plan.batch_hold_per_var))
                plan.release_bytes[last_use[i]] += v->size;
        }
    }
}

// Everything a batch is, kept together so that its execution can be handed
// to the worker thread (runtime/async_exec.h) as one object.
//
// Recycled rather than freed (see `acquire_batch_state`): a plan is some
// twenty vectors and its scratch twenty more, and a batch that reuses a
// finished one's plans without allocating any of them. The fusion is not
// recycled -- it is an op, built afresh for every batch as it always was.
struct BatchState {
    ExecPlan plan;
    VarPtrBatch planning_hold;
    VarPtrBatch batch_hold;
    // Reconstruct the Node on each use (new id, flags, context and lifetime),
    // keeping only the empty backing storage used by load_from_wire.
    alignas(FusedOp) unsigned char storage[sizeof(FusedOp)];
    FusedOp* fused_op = nullptr;
    vector<Op*> ops;
    vector<VarInfo> var_info;
    decltype(FusedOp::edges) edges;

    void start_fusion() {
        fused_op = new (storage) FusedOp();
        fused_op->ops.swap(ops);
        fused_op->vars.swap(var_info);
        fused_op->edges.swap(edges);
    }

    void end_fusion() noexcept {
        if (!fused_op) return;
        fused_op->ops.swap(ops);
        fused_op->vars.swap(var_info);
        fused_op->edges.swap(edges);
        ops.clear();
        var_info.clear();
        edges.clear();
        fused_op->~FusedOp();
        fused_op = nullptr;
    }
    vector<Var*> vars;
};

namespace {
// Finished batches whose storage the next ones reuse. Returned from whichever
// thread drops the last reference -- the worker, for a batch that ran there.
// A batch past `pooled_ops_limit` operators goes back to the heap instead: a
// backward pass would otherwise leave its megabytes of plan behind for the
// rest of the process.
struct BatchStatePool {
    static constexpr size_t capacity = 4;
    static constexpr size_t pooled_ops_limit = 16384;
    std::mutex mutex;
    vector<BatchState*> free;
};

BatchStatePool& batch_state_pool() {
    // Never destroyed: a batch may still be finishing on the worker while the
    // process exits.
    static auto* pool = new BatchStatePool();
    return *pool;
}

void recycle_batch_state(BatchState* state) {
    state->end_fusion();
    state->vars.clear();
    state->batch_hold.clear();
    state->planning_hold.clear();
    bool keep = state->plan.ops.capacity() <= BatchStatePool::pooled_ops_limit
        && state->plan.all_vars.capacity() <= 2 * BatchStatePool::pooled_ops_limit;
    if (keep) {
        state->plan.clear();
        auto& pool = batch_state_pool();
        std::lock_guard<std::mutex> lock(pool.mutex);
        if (pool.free.size() < BatchStatePool::capacity) {
            pool.free.push_back(state);
            return;
        }
    }
    delete state;
}

using BatchOwner = std::unique_ptr<BatchState, decltype(&recycle_batch_state)>;

BatchOwner acquire_batch_state() {
    BatchState* state = nullptr;
    {
        auto& pool = batch_state_pool();
        std::lock_guard<std::mutex> lock(pool.mutex);
        if (!pool.free.empty()) {
            state = pool.free.back();
            pool.free.pop_back();
        }
    }
    if (!state) state = new BatchState();
    BatchOwner owner(state, recycle_batch_state);
    state->start_fusion();
    return owner;
}
} // namespace

// Whether a planned batch may run on the worker: an auto-flushed batch of a
// graph the worker is allowed to take (`worker_admits_grad`), every operator
// of it on the accelerator, and nothing
// watching the executor that expects it on this thread -- step traces,
// profilers, recordings, kept graphs, swapping. A dynamic shape is resolved
// before planning (`resolve_dynamic_inputs`), so none is left to sync from
// inside the batch.
//
// Nor without pinned host memory: then `jt.array` stages through the dual
// allocator, whose delayed frees go back in the order their stream callbacks
// fire -- an order that only holds while every free is on one stream.
static bool may_run_async(const ExecPlan& plan) {
    // Admit batches on CUDA, ROCm, and ACL once every op executes natively on
    // the accelerator (`op_may_fallback` rejects any plan with a host fallback).
    // Backends that still require strict fallback policy opt in via
    // `async_requires_strict_fallback`. The worker needs no device binding of
    // its own; `BackendOps::set_device` says why. `use_cuda` alone is set on
    // every accelerator.
    if (!async_execution || !worker_admits_grad() || keep_graph || save_mem
            || check_graph || use_threading
            || !runtime_use_cuda() || !worker_admits_accelerator()
            || graph_capture_recording || graph_capture_active()
            || state_capture_active() || profiler_enable
            || profile_memory_enable || trace_py_var || step_trace_active()
            || !use_pinned_host_memory())
        return false;
    static const OpId numpy_code = get_op_id("numpy_code");
    static const OpId fetch = get_op_id("fetch");
    static const OpId external_kernel = get_op_id("external_kernel");
    const auto op_may_fallback = backend_ops(accelerator_backend_id()).op_may_fallback;
    for (Op* op : plan.ops) {
        if (!op->executes_on_accelerator() || op->is_op(numpy_code) || op->is_op(fetch)
                || op->is_op(external_kernel) || op->is_collective())
            return false;
        if (op_may_fallback && op_may_fallback(op))
            return false;
        for (Var* out : op->outputs())
            if (out->has_dynamic_shape()) return false;
    }
    return plan.ops.size() > 0 && async_exec_single_thread() && async_exec_placed();
}

void Executor::run_sync(vector<Var*> vars, bool device_sync, bool weak_sync,
                        bool may_defer, bool defer_only) {
    for (auto* v : vars) v->require_storage("sync/execution");
    // Waiting can release Python-owned Function contexts left by the worker.
    // Their saved tensors may be roots collected by sync_all, so own those
    // roots before draining callbacks or releasing the graph lock. The batch
    // hold below starts only after planning, too late to protect this window.
    VarPtrBatch root_hold;
    root_hold.own_all(vars);
    // The batch on the worker, if one is in flight, comes first: this one may
    // need what it produces, and only one runs at a time.
    async_exec_wait();
    // == phase 1: setup ==
    // One batch at a time. Until the device waits inside started releasing the
    // GIL, the GIL *was* this exclusion for Python threads; now that another
    // Python thread can run during phase 7, the "not reentrant" contract above
    // has to be a lock. Explicit dynamic-input prerequisite submissions are
    // on this thread and pass straight through; constructors never submit.
    ExecutorEntryScope entry;
    // Automatic flush selected pending roots while the preceding batch was
    // in flight. Some of them may have finished while we waited for it; drop
    // already-materialized healthy roots so the deferred batch neither pins
    // their memory nor plans an empty run, while preserving exceptional roots
    // (kept, failed, unbacked, unresolved shape) for ordinary handling.
    if (may_defer && !device_sync) {
        vars.erase(std::remove_if(vars.begin(), vars.end(), [](Var* root) {
            return root->is_finished() && !root->flag(VarFlags::_kept)
                && !root->flag(VarFlags::_execution_failed) && root->num >= 0
                && (root->mem_ptr || !root->size);
        }), vars.end());
        if (vars.empty())
            return;
    }
    // A nonblocking sync of successfully materialized roots has no work to
    // submit (even with `weak_sync=true`, `top_weak_sync` computes max_id=0
    // when every requested root is already finished and adds nothing).
    // Keep the worker wait and entry lock above, but do not plan an empty
    // batch or reset the pending-operator budget. A keep_graph=2 replay also
    // synchronizes its already-materialized copy buffers while staging inputs
    // and results; those roots have no kept work to re-execute.
    if (!device_sync && !may_defer
            && (!keep_graph || (keep_graph == 2 && !weak_sync && fetcher_to_free.empty()))
            && !graph_capture_active() && !vars.empty()
            && std::all_of(vars.begin(), vars.end(), [](Var* v) {
                return v->is_finished() && !v->flag(VarFlags::_kept)
                    && !v->flag(VarFlags::_execution_failed) && v->num >= 0
                    && (v->mem_ptr || !v->size);
            })) {
        // The worker finished submitting, but its kernels can still be
        // running on its own stream. A readback on this thread must join
        // that stream even when there is no new plan to execute.
        #ifdef HAS_ACCELERATOR
        if (accelerator_backend_id() != BackendId::Cpu
                && (runtime_use_cuda()
                    || explicit_tensor_placement_made.load(std::memory_order_relaxed))
                && !backend_compute_stream_owned_here())
            backend_compute_stream_acquire();
        #endif
        return;
    }
    RematerializationExecutionScope rematerialization;
    StepTraceBatchScope trace_batch;
    exec_called ++;
    auto& pipeline = runtime_submission_pipeline();
    const int64 prev_last_run_ops = pipeline.last_run_ops;
    pipeline.last_run_ops = Op::number_of_created_ops;
    const size_t roots_before_weak_sync = vars.size();
    if (weak_sync && !use_threading)
        top_weak_sync(vars);
    if (vars.size() > roots_before_weak_sync) {
        vector<Var*> added_roots(vars.begin() + roots_before_weak_sync, vars.end());
        root_hold.own_all(added_roots);
    }
    int entry_device = -1;
    #ifdef HAS_ACCELERATOR
    entry_device = current_device();
    #endif
    if ((!may_defer || device_sync) && !vars.empty()) {
        Op* single_op = nullptr;
        bool single_candidate = true;
        for (Var* v : vars) {
            if (v->is_finished()) continue;
            Op* producer = v->input();
            if (!producer || (single_op && producer != single_op)) {
                single_candidate = false;
                break;
            }
            single_op = producer;
        }
        if (single_candidate && single_op
                && try_run_single_cuda_op_fast(*this, single_op, vars, device_sync, weak_sync, entry_device)) {
            // A non-weak EmptyOp sync (e.g. GraphReplay output staging) does
            // not flush unrelated pending ops, so preserve the auto-flush count.
            pipeline.last_run_ops = (!weak_sync && !may_defer && single_op->is_op(op_ids::empty()))
                ? prev_last_run_ops : int64(Op::number_of_created_ops);
            return;
        }
    }
    const bool dynamic_inputs = resolve_dynamic_inputs(*this, vars);
    this->allocator = get_allocator();
    this->temp_allocator = get_allocator(true);
    // Each op allocates from and launches on the device its outputs live on;
    // the caller gets its own current device back when the run is over, and
    // every device the run touched is waited on rather than just one.
    // == phases 2-5: graph -> execution plan ==
    auto owner = acquire_batch_state();
    BatchState* state = owner.get();
    shared_ptr<BatchState> deferred;
    ExecPlan& plan = state->plan;
    // Planning and graph optimization use raw node pointers. Own the roots
    // immediately, then let the planner extend this hold to every Var it
    // reaches before any graph rewrite can release their producer Ops.
    VarPtrBatch& planning_hold = state->planning_hold;
    // Transfer claims without discarding a pooled hold's grown capacity.
    planning_hold.vars = root_hold.vars;
    root_hold.vars.clear();
    build_exec_plan(vars, weak_sync, plan, planning_hold, !dynamic_inputs);
    // Hold the batch's vars for its duration -- and with them the ops that
    // produce them, since an op's liveness comes from its outputs, so an op
    // whose output var is held cannot be freed either.
    //
    // The batch plans and executes from raw `Op*`/`Var*`. It used to rely on
    // `TraversalEpoch`'s unenforced contract ("a traversal must not have a node
    // it marked destroyed before its epoch ends"), and a concurrent
    // `Node::free()` on another thread -- vLLM loads weights from four of them
    // -- destroyed a node the plan still pointed at.
    //
    // Measured on `H3_FUSE_DUMP=1 probe_loader_race.py threads 4 6` (20 runs
    // each, baseline is ~2 dumps in 6):
    //   no hold             : the "no in-memory output" assert in fused_op.cc
    //   keep the node alive : 3/12 runs die on a liveness underflow (node.h:279)
    //   hold the graph lock : deadlock, killed at the timeout
    //   edge snapshot only  : 0 dumps but 7/20 segfault in the execution-time
    //                         relay walk (`VarRelayManager::get_op_relay_info`)
    //   snapshot + this hold: 20/20 ok, 0 dumps, 0 segfaults, 0 underflows
    // The hold is the missing piece: the plan has to own what it is about to
    // use. The edge snapshot stays because a *live* var can still have its
    // edges released (`release_inputs`, which the shim uses to park tensors),
    // and the planner reads them.
    VarPtrBatch* batch_hold = &state->batch_hold;
    // Multi-output ops reached through only one output (for example `topk`
    // reached via `idxs` during backward while `vals` is skipped by
    // `auto_flush`) still allocate, inspect `allocator->is_cuda()`, write, and
    // finish every Var in `op->outputs()` inside `run_exec_plan`. Hold any
    // unreached sibling outputs so the main thread cannot concurrently drop
    // their pending liveness and call `free_var_mem` while the async worker is
    // executing that op.
    auto& extra_vars = plan.scratch.new_planning_vars;
    extra_vars.clear();
    for (Var* o : plan.op_outputs) {
        if (!plan.epoch->marked(o))
            extra_vars.push_back(o);
    }
    if (vars.size() != static_cast<size_t>(plan.start_var_num)) {
        // Dynamic-input resolution (or non-deferred calls / exceptional roots)
        // can leave some requested roots unmarked by the planner. The runner
        // still checks every entry of `vars` at the end, after the caller has
        // resumed and can rebind their holders, so retain them on both paths.
        for (Var* v : vars)
            if (!plan.epoch->marked(v)) extra_vars.push_back(v);
    }
    if (extra_vars.size() > 1) {
        std::sort(extra_vars.begin(), extra_vars.end(), std::less<Var*>{});
        extra_vars.erase(std::unique(extra_vars.begin(), extra_vars.end()), extra_vars.end());
    }
    if (planning_hold.size() == plan.all_vars.size()
            && std::equal(plan.all_vars.begin(), plan.all_vars.end(), planning_hold.vars.begin())) {
        // The traversal can own exactly the runner's Vars in release-slot
        // order. Transfer those claims without a second liveness pass.
        batch_hold = &planning_hold;
        if (!extra_vars.empty()) {
            batch_hold->own_all(extra_vars);
            extra_vars.clear();
        }
    } else {
        std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
        batch_hold->own_all_locked(plan.all_vars);
        if (!extra_vars.empty()) {
            batch_hold->own_all_locked(extra_vars);
            extra_vars.clear();
        }
        // The final batch hold now owns every pointer the plan keeps. Releasing
        // traversal-only holds may discard superseded nodes from earlier graph
        // optimization passes, but cannot invalidate this plan.
        planning_hold.clear_locked();
    }
    // What phase 7 has to discount: this hold is bookkeeping, not a consumer.
    plan.batch_hold_per_var = 1;
    schedule_hold_release(plan);
    plan.batch_hold = batch_hold;
    ExecutionBackendScope backend_scope(plan.backend);

    // The fusion verdict goes to FusedOp as the vector it already is, instead
    // of being written into bit 0 of every var's custom_data for update_ops()
    // to read back out of the field it packs its own indices into.
    FusedOp& fused_op = *state->fused_op;
    fused_op.batch_var_fused = &plan.var_fused;
    fused_op.batch_stamp_wanted = plan.stamp;
    // The batch's own record of the edges it was collected from; see
    // `ExecPlan::op_outputs`.
    fused_op.batch_plan = &plan;

    // compile all ops, prevent compiling during running
    trace_batch.mark(stb_planned);
    try {
        parallel_compile_all_ops(plan.queue, plan.range, fused_op,
                                 plan.fuse_ops, plan.ops, plan.stamp);
    } catch (...) {
        // A compile failure is a failed batch too: none of its ops ran.
        mark_failed_batch(plan);
        throw;
    }
    trace_batch.mark(stb_compiled);

    // Planning is the last consumer of the batch tflags. Restore any outer
    // traversal before SetupFreeBuffer can destroy nodes from this batch.
    plan.epoch.reset();

    // == phases 6-7: execution plan -> executed kernels ==
    if (may_defer && !device_sync && !backend_compute_stream_has_active_user_stream()
            && may_run_async(plan)) {
        // On the worker, while this thread returns to building the graph. The
        // bindings this thread is inside of keep running C++ after it returns,
        // so they take the graph lock first.
        state->vars = move(vars);
        async_exec_hold_active_bindings();
        // Only a real handoff needs a reference-counted owner. Keep it here
        // as well so a refused submission can still run synchronously.
        deferred = std::move(owner);
        if (async_exec_try_submit([state = deferred, entry_device]() mutable {
                #ifdef HAS_ACCELERATOR
                if (entry_device >= 0 && entry_device != current_device())
                    set_current_device(entry_device);
                #endif
                run_exec_plan(runtime_executor(), state->plan, *state->fused_op, state->vars,
                              false, entry_device);
                state.reset();
            })) {
            pipeline.last_run_ops = Op::number_of_created_ops;
            return;
        }
        vars = move(state->vars);
    }
    if (defer_only) {
        pipeline.last_run_ops = prev_last_run_ops;
        return;
    }
    run_exec_plan(*this, plan, fused_op, vars, device_sync, entry_device);

    pipeline.last_run_ops = Op::number_of_created_ops;
}

// Allocations handed to foreign libraries (cupy, cutt) through the hooks
// below. This used to be two parallel maps read with operator[], so an
// unknown pointer silently inserted a zero size and a zero allocation and then
// released *that* -- and nothing was ever erased, so the maps only grew.
//
// The allocator is recorded too: `runtime_executor().allocator` is now the pool of the
// device the executor is on, so it is not the same object at free time as it
// was at alloc time. Freeing into the wrong pool hands it an id it never
// issued, which is a lost block at best and someone else's block at worst.
struct ForeignCudaAllocation { size_t size, allocation; Allocator* allocator; };
static unordered_map<void*, ForeignCudaAllocation> foreign_cuda_allocations;
static std::mutex foreign_cuda_allocations_mutex;

extern "C" void* jittor_cuda_malloc(void*, size_t size, int device_id) {
    size_t allocation;
    Allocator* allocator = runtime_executor().allocator;
#ifdef HAS_ACCELERATOR
    if (device_id >= 0)
        allocator = get_allocator({accelerator_backend_id(), device_id}, false);
#endif
    void* ptr = allocator->alloc(size, allocation);
    if (ptr) {
        std::lock_guard<std::mutex> guard(foreign_cuda_allocations_mutex);
        foreign_cuda_allocations[ptr] = {size, allocation, allocator};
    }
    return ptr;
}

extern "C" void jittor_cuda_free(void*, void* ptr, int device_id) {
    if (!ptr) return;
    ForeignCudaAllocation info;
    {
        std::lock_guard<std::mutex> guard(foreign_cuda_allocations_mutex);
        auto iter = foreign_cuda_allocations.find(ptr);
        CHECK(iter != foreign_cuda_allocations.end())
            << "jittor_cuda_free: pointer was not allocated by jittor_cuda_malloc" << ptr;
        info = iter->second;
        foreign_cuda_allocations.erase(iter);
    }
    info.allocator->free(ptr, info.size, info.allocation);
}

extern "C" void* get_jittor_cuda_malloc() {
    return (void*)jittor_cuda_malloc;
}

extern "C" void* get_jittor_cuda_free() {
    return (void*)jittor_cuda_free;
}
    
} // jittor
