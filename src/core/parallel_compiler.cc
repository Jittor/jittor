// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <Python.h>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <thread>
#include <mutex>

#include <csignal>
#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#include "mem/mem_info.h"
#include "utils/cgroup_memory.h"
#endif
#include "core/parallel_compiler.h"
#include "runtime/launch_diagnostics.h"
#include "bindings/pyjt/gil.h"
#include "codegen/op_compiler.h"
#include "codegen/nvrtc_compiler.h"
#include "core/exec_runner.h"
#include "core/executor.h"
#include "ops/op_register.h"
#include "runtime/lock.h"
#include "runtime/tier0_ops.h"
#include "codegen/opt/jit_searcher.h"
#include "core/fused_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/contiguous_op.h"
#include "runtime/backend.h"


namespace jittor {

DEFINE_FLAG(int, use_parallel_op_compiler, 16, "Number of threads that parallel op comiler used, default 16, set this value to 0 will disable parallel op compiler.");

// from log.cc
EXTERN_LIB volatile sig_atomic_t segfault_happen;

int parse_parallel_compile_cpu_max(const string& value) {
    std::istringstream stream(value);
    string quota_text;
    int64 period = 0;
    stream >> quota_text >> period;
    if (!stream || quota_text == "max") return std::numeric_limits<int>::max();
    errno = 0;
    char* end = nullptr;
    int64 quota = std::strtoll(quota_text.c_str(), &end, 10);
    if (errno || end != quota_text.c_str() + quota_text.size())
        return std::numeric_limits<int>::max();
    if (quota <= 0 || period <= 0) return std::numeric_limits<int>::max();
    int64 rounded = std::max<int64>(1, (quota + period - 1) / period);
    return std::min<int64>(rounded, std::numeric_limits<int>::max());
}

static int cgroup_cpu_limit() {
#ifdef __linux__
    string cgroup_path;
    std::ifstream cgroup("/proc/self/cgroup");
    for (string line; std::getline(cgroup, line);) {
        auto marker = line.find("::");
        if (marker != string::npos) {
            cgroup_path = line.substr(marker + 2);
            break;
        }
    }
    int limit = std::numeric_limits<int>::max();
    string current = "/sys/fs/cgroup" + cgroup_path;
    while (current.size() >= string("/sys/fs/cgroup").size()) {
        std::ifstream cpu_max(current + "/cpu.max");
        string value;
        if (cpu_max && std::getline(cpu_max, value))
            limit = std::min(limit, parse_parallel_compile_cpu_max(value));
        if (current == "/sys/fs/cgroup") break;
        auto slash = current.find_last_of('/');
        if (slash == string::npos) break;
        current.resize(slash);
    }
    return limit;
#else
    return std::numeric_limits<int>::max();
#endif
}

int parallel_compile_worker_count(int requested) {
    int available = std::max(requested, 1);
#ifdef __linux__
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0)
        available = std::min(available, std::max(CPU_COUNT(&affinity), 1));
#else
    unsigned int hardware = std::thread::hardware_concurrency();
    if (hardware) available = std::min(available, (int)hardware);
#endif
    available = std::min(available, cgroup_cpu_limit());
#ifdef __linux__
    // Keep CPU affinity, quota and user caps, and apply the same three-GiB
    // compilation budget as the Python compiler pool. Re-read limits for
    // each batch: a process can move cgroups or receive a new limit.
    auto memory = cgroup_memory::limit_memory(mem_info.total_cpu_ram);
    auto memory_workers = std::max<uint64_t>(1, memory / (3ull*1024*1024*1024));
    available = (int)std::min<uint64_t>(available, memory_workers);
#endif
    return std::max(available, 1);
}

struct CompileTask {
    int rid;
    string previous_jit_key;
    // What to call this op if it fails to compile, formatted **here**, on the
    // main thread, while the Op pointers are known live.
    //
    // The worker's failure handler used to format the name from the pointers
    // themselves -- `((FusedOp*)op)->ops` for a fused op -- which dereferences
    // every sub-Op at the moment of the error. Under two Python threads those
    // pointers can already be freed (`run_sync` carries the same history: "a
    // concurrent Node::free() on another thread destroyed a node the plan still
    // pointed at"), so the handler segfaulted instead of reporting, and took
    // the only description of the real failure with it. Reproduction 9 in the
    // H3 results doc crashes this way in about half of its runs:
    //
    //     Op::name_ex() <- operator<<(ostream&, Op const*)
    //                   <- operator<<(ostream&, vector<Op*>)
    //                   <- parallel_compile_all_ops [clone .cold]
    //
    // Formatting it up front costs nothing in practice: a CompileTask only
    // exists for a cache miss, and a cache miss is about to invoke a C++
    // compiler.
    string description;
    bool is_user_code = false;
};

struct CompileResult {
    string previous_jit_key;
    jit_op_entry_t op_entry = nullptr;
    shared_ptr<FusedOpContext> fused_context;
    string new_jit_key;
};

static uint64_t last_compiled_gen = 0;
static int not_compile_window = 0;
// Queued segments in a row with no new kernel, after which the up-front check
// is skipped. Every check loads each segment and builds its jit key only to
// find it compiled -- in a warm loop, every segment of every batch. 100000 took
// a DeepMill run about four shapes to reach. The skip no longer lasts for the
// rest of the process, so it can come sooner: a kernel compiled meanwhile on
// the execution path advances `jit_key_mapper_publish_generation()` even when
// `jit_key_mapper` is saturated at `jit_cache_size`, and the next batch checks
// again.
static const int quiet_window = 10000;

void parallel_compile_all_ops(vector<int>& queue, vector<int>& range, FusedOp& fused_op, vector<int>& fuse_ops, vector<Op*>& ops, int64 tt, int force_compile) {
    if (!backend_ops(accelerator_backend_id()).execution.supports_parallel_compile)
        return;
    // jit_search_kernel require compile at runtime
    if (!force_compile) {
        if (jit_search_kernel || !use_parallel_op_compiler)
            return;
    }

    const uint64_t current_gen = jit_key_mapper_publish_generation();
    if (current_gen != last_compiled_gen) {
        not_compile_window = 0;
        last_compiled_gen = current_gen;
    } else {
        if (!force_compile && not_compile_window > quiet_window)
            return;
        const int remaining = (quiet_window + 1) - not_compile_window;
        if (remaining > 0) {
            const size_t step = std::min<size_t>(queue.size(), (size_t)remaining);
            not_compile_window += (int)step;
        }
    }
    

    vector<CompileTask> tasks;
    unordered_set<string> seen_jit_keys;
    vector<unique_ptr<FusedOp>> fop_needs_compile;
    auto& jkl = get_jk();
    
    const ExecPlan* batch_plan = fused_op.batch_plan;
    CachedExecPlan* cached_plan = (!force_compile && batch_plan) ? batch_plan->cached_plan.get() : nullptr;
    const bool uniform_placement = !explicit_tensor_placement_made.load(std::memory_order_relaxed);
    for (uint rid=0; rid<queue.size(); rid++) {
        int root = queue[rid];
        Op* op = ops[root];
        bool is_fused_op = false;
        const CachedSegmentWire* seg_wire = nullptr;
        // Filled below, as soon as the operator is settled and while its
        // pointers are known live. Both failure handlers in this function print
        // this string instead of walking `Op*`s of their own; see CompileTask.
        // Declared out here because the catch needs it and the load happens
        // inside the try -- empty means we failed before there was anything to
        // name, which the handler says rather than guesses.
        string op_desc;
        // Its kind, which costs nothing to take: what the handler names when
        // the full description was never formatted.
        const char* op_kind = nullptr;
        try {
        if (op->type() != OpType::other) {
            int ll = (rid<queue.size()-1)?range[queue.size()-rid-2]:0, rr = range[queue.size()-rid-1];
            root = fuse_ops[rr-1];
            if (!force_compile && rr - ll == 1) {
                Op* sop = ops[fuse_ops[ll]];
                const auto spl = sop->graph_placement();
                const auto sreq = spl.explicit_backend ? spl.device.backend : execution_target_backend();
                const auto sexec = sop->execution_backend_for(sreq);
                if (sreq == sexec && can_precompiled_direct_dispatch_in_plan(sop, sexec))
                    continue;
            } else if (!force_compile && rr - ll == 2) {
                Op* sop0 = ops[fuse_ops[ll]];
                Op* sop1 = ops[fuse_ops[ll + 1]];
                const auto spl = sop1->graph_placement();
                const auto sreq = spl.explicit_backend ? spl.device.backend : execution_target_backend();
                const auto sexec = sop1->execution_backend_for(sreq);
                if (sreq == sexec && can_precompiled_cast_reduce_in_plan(sop0, sop1, sexec))
                    continue;
            }
            bool use_wire = false;
            if (cached_plan && rid < cached_plan->seg_wires.size()) {
                const auto& cand_wire = cached_plan->seg_wires[rid];
                bool single_contig = false;
                if (rr - ll == 1) {
                    Op* sop = ops[fuse_ops[ll]];
                    if (sop->is_op(op_ids::contiguous())) {
                        const auto cb = sop->execution_backend();
                        if (cb == BackendId::Cpu) single_contig = true;
                        else if (cb == BackendId::Cuda) {
                            const auto* contig = static_cast<ContiguousOp*>(sop);
                            if (contig->can_native_cuda_run()
                                    || contig->cuda_copy_width > 1 || contig->cuda_transpose_axis >= 0)
                                single_contig = true;
                        }
                    }
                }
                if (!single_contig && fused_op.load_from_wire(*batch_plan, cand_wire)) {
                    op = &fused_op;
                    is_fused_op = true;
                    seg_wire = &cand_wire;
                    use_wire = true;
                }
            }
            if (!use_wire) {
                op = load_fused_op(fused_op, fuse_ops, ops, ll, rr, tt);
                is_fused_op = op == &fused_op;
            }
        }
        // `op`, never `fused_op.ops`. Printing the sub-operator list walks
        // every `Op*` in it, and that is exactly what was crashing in both
        // failure handlers. Hoisting the walk to here did not make it safe:
        // with the handlers fixed the crash moved to this line -- normal
        // path, no exception in sight -- which is the finding rather than a
        // setback. The sub-Op pointers are already dead by the time
        // `load_fused_op` has filled the batch, so *no* placement of this
        // walk is safe while their liveness is not guaranteed.
        //
        // The fused operator itself is a local and always valid, so its own
        // name cannot fault. It is less detail than the sub-operator list; it
        // is also a description that survives being printed. Formatted only
        // for an operator that needs compiling or failed: formatting it for
        // every operator of every batch was a fifth of this pass.
        op_kind = op->name();
        // The operator's name is what the user can act on; its internal
        // representation (`Op(1:0:1:1:i0:o1:s0:g1,code->2)`) only at log_v>=1.
        auto describe = [&]() {
            if (op_desc.empty()) {
                std::stringstream desc_ss;
                if (log_v >= 1) desc_ss << op;
                else desc_ss << op->name();
                op_desc = desc_ss.str();
            }
            return op_desc;
        };
        LOGvvv << "Check op needs compile:" << op;
        // One read of the placement for the scopes and the lookup, as in
        // `run_exec_plan`.
        const auto placement = op->graph_placement();
        const auto requested_backend = placement.explicit_backend
            ? placement.device.backend : execution_target_backend();
        ExecutionBackendScope operation_backend_scope(requested_backend);
        TensorPlacementScope placement_scope(placement);
        Float32PrecisionScope precision_scope(op->float32_precision);
        LaunchOriginScope origin_scope(op->launch_origin);
        const auto exec_backend = op->execution_backend_for(requested_backend);
        if (!force_compile && is_fused_op && exec_plan_cache_enable.load(std::memory_order_relaxed)
                && fused_op.try_resolve_cached_kernel(
                    exec_backend, uniform_placement, requested_backend,
                    cached_plan, rid, seg_wire)) {
            continue;
        }
        if (!force_compile && !is_fused_op && jit_tier_mode() != 0
                && exec_plan_cache_enable.load(std::memory_order_relaxed)
                && op->is_op(op_ids::code())
                && static_cast<CodeOp*>(op)->cached_entry_matches(exec_backend)) {
            exec_plan_cache_note_code_fast_skip();
            continue;
        }
        if (is_fused_op && seg_wire) {
            if (!fused_op.edges_valid) {
                fused_op.edges = seg_wire->edges_plan;
                fused_op.edges_valid = true;
            }
            if (!fused_op.indices_valid) fused_op.ensure_indices();
        }
        op->prepare_execution_on(jkl, exec_backend);
        if (jkl.empty()) continue;

        if (jit_key_mapper.contains(jkl.to_cstring(), (size_t)jkl.size)) {
            if (!force_compile && is_fused_op && exec_plan_cache_enable.load(std::memory_order_relaxed)) {
                shared_ptr<FusedOpContext> resolved_ctx;
                if (jit_fused_ops.find_copy(jkl.to_cstring(), (size_t)jkl.size, resolved_ctx) && resolved_ctx) {
                    fused_op.context_owner = std::move(resolved_ctx);
                    fused_op.context = fused_op.context_owner.get();
                    fused_op.store_resolved_kernel(
                        exec_backend, uniform_placement, requested_backend,
                        cached_plan, rid, seg_wire);
                }
            }
            continue;
        }
        if (tier0_should_skip_parallel_compile(op, is_fused_op)) continue;

        // Copy the key only on cache miss; JK is reusable scratch storage
        // and must not escape this preparation step.
        string jit_key = jkl.to_string();
        if (!seen_jit_keys.emplace(jit_key).second) continue;

        int task_rid;
        if (is_fused_op) {
            task_rid = -1-(int)fop_needs_compile.size();
            fop_needs_compile.emplace_back(std::make_unique<FusedOp>(fused_op));
        } else {
            task_rid = rid;
        }
        bool is_user_code = !is_fused_op && op->is_op(op_ids::code());
        tasks.push_back({task_rid, string(jit_key), describe(), is_user_code});


        LOGvv << "Op needs compile:" << op;
        } catch (const std::exception& e) {
            // do_prepare itself can be the throwing operation. Re-running it
            // here used to replace the original exception or repeat a
            // side-effect; the partial key is the only honest diagnostic.
            string prepared_key = jkl.to_string();
            // The generated source path goes *after* the reason. It used to be
            // emitted first, as its own `LOGe` line, so ~260 characters of
            // cache directory stood between the reader and the sentence that
            // says what went wrong. It is where to look next, not the answer.
            string source_note;
            if (prepared_key.size())
                source_note = "\n\ngenerated source: " +
                    Op::get_filename_from_jit_key(prepared_key, ".cc");
            // `op_desc`, not the live pointers. This handler is the sibling of
            // the worker's and had the same defect: `<< fused_op.ops` walks
            // every sub-Op for its name, and once the worker's copy was fixed
            // this became the crash -- resolved to parallel_compiler.cc:215 ->
            // Op::name_ex (op.cc:379). prepare_execution can release the GIL,
            // so another Python thread gets to free nodes between the load and
            // the throw.
            if (op_desc.empty() && is_fused_op) {
                // The local fused operator: see `describe` above.
                std::stringstream desc_ss;
                if (log_v >= 1) desc_ss << (Op*)&fused_op;
                else desc_ss << fused_op.name();
                op_desc = desc_ss.str();
            }
            const char* named = op_desc.size() ? op_desc.c_str()
                : op_kind ? op_kind : "(operator not yet identified)";
            string reason = e.what();
            bool is_user_code_err = (!is_fused_op && op_kind && !std::strcmp(op_kind, "code"))
                || reason.find("jt.code source:") != string::npos
                || reason.find("jt.code header:") != string::npos;
            std::stringstream ss;
            ss << "Compiling " << (is_fused_op ? "fused operator " : "operator ")
               << named << " (" << (rid+1) << " of " << queue.size() << ") failed.";
            if (!is_user_code_err && !dynamic_cast<const UserError*>(&e)) {
                ss << "\nThis is a Jittor internal generated-kernel compilation failure, "
                      "not a syntax error in your Python code.";
            }
            ss << "\n\nReason: " << reason << source_note;
            throw_same_kind(e, ss.str());
        }
    }
    if (tasks.empty()) return;

    int thread_num = parallel_compile_worker_count(use_parallel_op_compiler);
    #ifdef NODE_MEMCHECK
    // only use one thread in debug mode
    // because global id map has no lock
    thread_num = 1;
    #endif
    int n = tasks.size();
    int active_threads = std::min(thread_num, n);
    LOGvv << "Total number of op needs compile" << tasks.size()
        << "thread_num:" << thread_num;

    // No batch-wide build lock here any more. It used to wrap every worker
    // for the whole batch, which meant a batch of pure cache hits -- the
    // normal case once the cache is warm -- serialized against every other
    // process on the machine, and a batch with one miss held the lock for the
    // hits too. Each worker now takes the lock inside jit_compiler::compile(),
    // and only when it has something to build; lock_guard counts holders, so
    // several workers building at once share one flock and the last one out
    // releases it.
    std::atomic<int> next_task(0);
    std::atomic<bool> cancelled(false);
    std::mutex entry_lock;
    unordered_set<string> relay_keys_compiling;
    const auto requested_backend = execution_target_backend();
    auto func = [&](int tid) -> vector<CompileResult> {
        ExecutionBackendScope backend_scope(requested_backend);
        get_thread_name() = "C"+S(tid);
        vector<CompileResult> entries;
        auto& jkl = get_jk();
        while (!cancelled.load(std::memory_order_acquire) && !segfault_happen) {
            int i = next_task.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) break;
            const CompileTask& task = tasks[i];
            int rid = task.rid;
            Op* op = nullptr;
            bool is_fused_op = rid<0;
            try {
            if (!is_fused_op) {
                int root = queue[rid];
                op = ops[root];
                LOGvv << "Compile Op:" << op;
                ExecutionBackendScope operation_backend_scope(op->requested_backend());
                TensorPlacementScope placement_scope(op->graph_placement());
                Float32PrecisionScope precision_scope(op->float32_precision);
                LaunchOriginScope origin_scope(op->launch_origin);
                op->prepare_execution(jkl);
                auto op_entry = OpCompiler::do_compile(op);
                CompileResult result;
                result.previous_jit_key = task.previous_jit_key;
                result.op_entry = op_entry;
                result.new_jit_key = op->get_jit_key(jkl);
                CHECK(result.new_jit_key == result.previous_jit_key)
                    << "Non-fused compilation changed its JIT key";
                entries.emplace_back(std::move(result));
            } else {
                FusedOp& fused_op = *fop_needs_compile[-rid-1];
                op = &fused_op;
                ExecutionBackendScope operation_backend_scope(op->requested_backend());
                TensorPlacementScope placement_scope(op->graph_placement());
                Float32PrecisionScope precision_scope(op->float32_precision);
                LaunchOriginScope origin_scope(op->launch_origin);
                LOGvv << "Compile FusedOp:" << op;
                LOGV(11) << "FusedOps:" << fused_op.ops;
                auto context = std::make_shared<FusedOpContext>();
                fused_op.context = context.get();
                fused_op.context_owner = context;
                if (nvrtc_try_compile(&fused_op, *context, task.previous_jit_key)) {
                    CompileResult result;
                    result.previous_jit_key = task.previous_jit_key;
                    result.fused_context = std::move(context);
                    result.new_jit_key = task.previous_jit_key;
                    entries.emplace_back(std::move(result));
                } else {
                context->setup(&fused_op);
                fused_op.do_prepare(jkl);
                auto op_entry = OpCompiler::do_compile(op);
                context->entry = op_entry;
                string new_jit_key = op->get_jit_key(jkl);
                const bool new_compiled_shapes = fused_op.get_loop_option("compile_shapes") != 0;
                const bool prev_had_shapes = task.previous_jit_key.find("«shapes:") != string::npos;
                CHECK(!new_compiled_shapes || prev_had_shapes)
                    << "Shape-specialized fused kernel cannot be cached under a shape-agnostic key";

                // compile relay operators
                for (auto& vrg : context->vrm.relay_groups) {
                    for (auto& orc : vrg.oprcs) {
                        orc.op->prepare_execution(jkl);
                        string relay_jit_key = jkl.to_string();
                        bool needs_compile;
                        {
                            std::lock_guard<std::mutex> lock(entry_lock);
                            needs_compile = !jit_ops.contains(relay_jit_key)
                                && relay_keys_compiling.emplace(relay_jit_key).second;
                        }
                        if (!needs_compile) continue;
                        auto op_entry = OpCompiler::do_compile(orc.op);
                        {
                            std::lock_guard<std::mutex> lock(entry_lock);
                            jit_ops.set(relay_jit_key, op_entry);
                        }
                    }
                }
                CompileResult result;
                result.previous_jit_key = task.previous_jit_key;
                result.fused_context = std::move(context);
                result.new_jit_key = std::move(new_jit_key);
                entries.emplace_back(std::move(result));
                }
            }
            } catch (const std::exception& e) {
                cancelled.store(true, std::memory_order_release);
                std::stringstream ss;
                string prepared_key = jkl.to_string();
                // Reason first, path after -- see the note at the sibling site
                // above.
                // `task.description`, not the Op pointers: see CompileTask.
                // Dereferencing them here is what turned a reportable compile
                // error into a segfault.
                string reason = e.what();
                bool is_user_code_err = task.is_user_code
                    || reason.find("jt.code source:") != string::npos
                    || reason.find("jt.code header:") != string::npos;
                ss << "Compiling " << (is_fused_op ? "fused operator " : "operator ")
                    << task.description << " (" << i+1 << " of " << n << ") failed.";
                if (!is_user_code_err && !dynamic_cast<const UserError*>(&e)) {
                    ss << "\nThis is a Jittor internal generated-kernel compilation failure, "
                          "not a syntax error in your Python code.";
                }
                ss << "\n\nReason: " << reason;
                if (prepared_key.size())
                    ss << "\n\ngenerated source: "
                        << Op::get_filename_from_jit_key(prepared_key, ".cc");
                ss << '\n';
                throw_same_kind(e, ss.str());
            } catch (...) {
                cancelled.store(true, std::memory_order_release);
                throw;
            }
        }
        return entries;
    };

    vector<vector<CompileResult>> worker_results(active_threads);
    std::exception_ptr worker_error;
    // Drop the GIL so compile workers can take it inside py_caller (see
    // GILReleaseScope). Every future is consumed before leaving this block, so
    // no worker can retain references to this stack frame.
    {
        GILReleaseScope gil_release;
        vector<std::future<vector<CompileResult>>> futures;
        futures.reserve(active_threads);
        for (int tid = 0; tid < active_threads; ++tid)
            futures.emplace_back(std::async(std::launch::async, func, tid));
        for (int tid = 0; tid < active_threads; ++tid) {
            try {
                worker_results[tid] = futures[tid].get();
            } catch (...) {
                cancelled.store(true, std::memory_order_release);
                if (!worker_error) worker_error = std::current_exception();
            }
        }
    } // end GILReleaseScope: GIL reacquired on the main thread here

    if (worker_error) {
        // As thrown: it already says which operator failed and why, and a
        // wrapper here only put "parallel_compiler.cc:410: Error happened
        // during compilation:" in front of that.
        std::rethrow_exception(worker_error);
    }

    // fill all op entry
    for (auto& entries : worker_results) {
        for (auto& result : entries) {
            if (result.fused_context) {
                if (result.fused_context->nvrtc_kernel)
                    nvrtc_preload_kernel(*result.fused_context->nvrtc_kernel);
                jit_fused_ops.set(result.previous_jit_key, result.fused_context);
                jit_fused_ops.set(result.new_jit_key, result.fused_context);
            } else {
                jit_ops.set(result.previous_jit_key, result.op_entry);
            }
            publish_jit_key_mapping(result.previous_jit_key, result.new_jit_key);
        }
    }
} 

    
} // jittor
