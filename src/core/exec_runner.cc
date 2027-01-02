// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <unordered_set>
#ifdef HAS_ACCELERATOR
#include "core/event_queue.h"
#endif
#include "runtime/async_exec.h"
#include "runtime/device.h"
#include "runtime/backend_streams.h"
#include "runtime/executor_entry.h"
#include "runtime/backend.h"
#include "runtime/graph_capture.h"
#include "runtime/backend_fallback.h"
#include "runtime/jit_policy.h"
#include "runtime/launch_diagnostics.h"
#include "ops/op_register.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_linear_epilogue.h"
#include "ops/composite/code_op.h"
#include "ops/composite/contiguous_op.h"
#include "codegen/nvrtc_compiler.h"
#include "ops/composite/fetch_op.h"
#include "ops/composite/tape_op.h"
#include "core/exec_runner.h"
#include "core/executor.h"
#include "core/graph.h"
#include "core/var.h"
#include "core/op.h"
#include "ops/unary_op.h"
#include "ops/binary_op.h"
#include "ops/ternary_op.h"
#include "ops/reduce_op.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/rocm_precompiled_ops.h"
#include "runtime/submission_pipeline.h"
#include "runtime/tensor_placement.h"
#include "runtime/tier0_ops.h"
#include "mem/allocator.h"
#include "mem/allocator/sfrl_allocator.h"
#include "core/fused_op.h"
#include "runtime/profiler/profiler_guard.h"
#include "runtime/profiler/step_trace.h"
#include "core/memory_profiler.h"
#include "debug/nan_checker.h"
#include "utils/cache_compile.h"
#include "core/var_holder.h"
#include "type/floor_divide_compute.h"
#include "runtime/rematerialization_scope.h"
#include "mem/swap.h"
#include "bindings/pybind/py_var_tracer.h"
#include "mem/mem_info.h"
#include "runtime/profiler/memory_history.h"

namespace jittor {

EXTERN_LIB MemoryProfiler memory_profiler;
static std::atomic<int64> g_precompiled_in_plan_dispatch_count{0};
static std::atomic<int64> g_precompiled_direct_dispatch_count{0};
#ifdef HAS_ACCELERATOR
static std::atomic<uint64> outstanding_accelerator_devices{0};

static inline void release_sfrl_user_stream_blocks_for_mask(uint64 synced, uint64 max_epoch) {
    if (!synced) return;
    const bool has_tracked = PREDICT_BRANCH_NOT_TAKEN(sfrl_has_any_user_stream_blocks());
    uint64 mask = synced;
    for (int d = 0; mask; ++d, mask >>= 1) {
        if (!(mask & 1ull)) continue;
        sfrl_note_device_synced(d, max_epoch);
        if (has_tracked)
            sfrl_release_stream_blocks(d, SFRLAllocator::kStreamAny, max_epoch);
    }
}

#ifdef IS_CUDA
// Explicit allowlist of CUDA ops audited to launch exclusively on the active
// compute stream (`cuda_compute_stream` / `fast_ops_stream` / `cublas_bind_stream`
// / `cudnn_bind_stream` / NVRTC). Any unlisted or future op conservatively runs
// inside `LegacyPerThreadStreamRelayScope` (event-fenced PTDS relay) whenever a
// non-default user stream is active.
static bool op_name_is_stream_aware_cuda(const char* n) {
    if (!n) return false;
    static constexpr const char* kAllowlist[] = {
        // Core runtime / copy ops
        "copy", "array", "device_copy", "empty", "indexed_storage_write",
        // Audited cuBLAS ops (`cublas_bind_stream` + `cuda_compute_stream`)
        "cublas_matmul", "cublas_batched_matmul", "cublas_acc_matmul",
        "cublas_solve_batched", "cublas_trsm",
        // Audited cuDNN ops (`cudnn_bind_stream`)
        "cudnn_conv", "cudnn_conv_backward_x", "cudnn_conv_backward_w",
        "cudnn_conv3d", "cudnn_conv3d_backward_x", "cudnn_conv3d_backward_w",
        "cudnn_rnn", "cudnn_rnn_backward_x",
        // Audited precompiled `fast_ops` kernels (`fast_ops_stream` + event-fenced scratch)
        "fast_unary_ext", "fast_binary_ext", "fast_silu", "fast_glu", "fast_prelu",
        "fast_softmax", "fast_softmax_bwd", "fast_loss", "fast_nll_loss",
        "fast_cross_entropy", "fast_cross_entropy_bwd",
        "fast_multi_tensor_l2_norm", "fast_multi_tensor_clip_scale",
        "fast_cosine_sim", "fast_layer_norm", "fast_rms_norm",
        "fast_reduce_ext", "fast_arg_reduce", "fast_scan", "fast_cumminmax",
        "fast_cumprod_bwd", "fast_count_nonzero", "fast_order",
        "fast_unique", "fast_nonzero", "fast_masked_select", "fast_searchsorted",
        "fast_embedding", "fast_gather", "fast_scatter", "fast_masked_fill",
        "fast_shape", "fast_repeat", "fast_cat2", "fast_cat_n", "fast_slice_fill",
        "fast_avg_pool", "fast_avg_pool_bwd", "fast_max_pool", "fast_max_pool_bwd",
        "fast_resize", "fast_resize_bwd", "fast_grid_sample", "fast_grid_sample_bwd",
        "fast_affine_grid", "fast_pad4d", "fast_pad4d_bwd",
        "fast_dot", "fast_linalg_pair", "fast_linalg",
    };
    for (const char* name : kAllowlist)
        if (std::strcmp(name, n) == 0) return true;
    return false;
}

static inline bool op_uses_active_cuda_stream(const Op* op, bool is_fused_op, bool is_nvrtc) {
    if (is_nvrtc) return true;
    if (is_fused_op || !op) return false;
    if (op->is_storage_view()) return true;
    // A dynamic layout can still select a legacy JIT kernel for this OpId.
    if (op->is_op(op_ids::contiguous()))
        return static_cast<const ContiguousOp*>(op)->can_native_cuda_run();
    // Cache allowlist membership per OpId (1=allowed, 2=relay) in an O(1) table.
    // ExecutorEntryScope serializes callers; an atomic array stays data-race-free.
    // Direct-mapped overflow entries tag the answer with the complete id.
    // A collision can only force a new cold lookup, never suppress the relay.
    static constexpr size_t kMaxCachedOpIds = 1024;
    static std::atomic<uint8_t> kCache[kMaxCachedOpIds]{};
    const size_t id = static_cast<size_t>(op->type_id());
    if (PREDICT_BRANCH_NOT_TAKEN(id >= kMaxCachedOpIds)) {
        static std::atomic<uint64_t> overflow[kMaxCachedOpIds]{};
        auto& slot = overflow[id % kMaxCachedOpIds];
        const uint64_t tag = uint64_t(id) << 1;
        const uint64_t cached = slot.load(std::memory_order_relaxed);
        if ((cached & ~uint64_t(1)) == tag) return cached & 1;
        const bool allowed = op_name_is_stream_aware_cuda(op->name());
        slot.store(tag | uint64_t(allowed), std::memory_order_relaxed);
        return allowed;
    }
    uint8_t state = kCache[id].load(std::memory_order_relaxed);
    if (state != 0) return state == 1;
    const bool ok = op_name_is_stream_aware_cuda(op->name());
    kCache[id].store(ok ? 1 : 2, std::memory_order_relaxed);
    return ok;
}
#endif

struct OutstandingDevicesPublishGuard {
    uint64& touched;
    bool published = false;
    void publish() noexcept {
        if (!published && touched) {
            outstanding_accelerator_devices.fetch_or(touched, std::memory_order_acq_rel);
            published = true;
        }
    }
    ~OutstandingDevicesPublishGuard() noexcept { publish(); }
};

struct EntryDeviceRestoreGuard {
    int entry_device;
    bool restored = false;
    void restore() {
        restored = true;
        if (entry_device >= 0 && entry_device != current_device())
            set_current_device(entry_device);
    }
    ~EntryDeviceRestoreGuard() noexcept {
        if (restored) return;
        try {
            restore();
        } catch (const std::exception& e) {
            LOGw << "Failed to restore entry device " << entry_device
                 << " while unwinding execution error: " << e.what();
        } catch (...) {
            LOGw << "Failed to restore entry device " << entry_device
                 << " while unwinding execution error";
        }
    }
};
#endif
struct OptionalLaunchErrorScope {
    bool active = false;
    alignas(LaunchErrorScope) unsigned char storage[sizeof(LaunchErrorScope)];
    OptionalLaunchErrorScope(bool enable, Device device, bool exact_stream = false, uintptr_t stream = 0)
        : active(enable) {
        if (active) new (storage) LaunchErrorScope(device, exact_stream, stream);
    }
    ~OptionalLaunchErrorScope() {
        if (active) reinterpret_cast<LaunchErrorScope*>(storage)->~LaunchErrorScope();
    }
    OptionalLaunchErrorScope(const OptionalLaunchErrorScope&) = delete;
    OptionalLaunchErrorScope& operator=(const OptionalLaunchErrorScope&) = delete;
};

DECLARE_FLAG(int, profile_memory_enable);
DECLARE_FLAG(int, gopt_disable);
DECLARE_FLAG(int, use_threading);
DECLARE_FLAG(int, profiler_enable);
DECLARE_FLAG(int, trace_py_var);
DECLARE_RUNTIME_FLAG(bool, no_grad);

DEFINE_FLAG(int, eager_other_op_dispatch, 0,
    "Directly dispatch ready native CUDA or ROCm OpType::other ops at Op::init() tail "
    "without building a full BFS/ExecPlan. 0=off (default, preserves full batch "
    "coalescing for micro-op fwbw), 1=opt-in training-safe eager overlap "
    "(keeps Op attached to out->input() so autograd and saved_storage_versions "
    "stay 100% intact), 2=also dispatch safe non-fusion no_grad ops.");
DEFINE_FLAG(int, eager_storage_views, 1,
    "Materialize eligible storage-view ops (reshape, strided/slice views, "
    "stride-0 expand, reinterpret, detach/clone, opt-in transpose views) "
    "immediately at Op::init() tail when their single source already has "
    "resident storage on the matching backend/device. Keeps the Op attached "
    "for differentiable views and releases it immediately for stop_grad views; "
    "lazy (unfinished) inputs stay lazy to preserve full operator fusion.");

// from fetch_op.cc
EXTERN_LIB list<VarPtr> fetcher_to_free;
// from cuda_managed_allocator
#ifdef HAS_ACCELERATOR
DECLARE_FLAG(int, use_cuda_managed_allocator);
#endif


// Every input a launch is about to read has to have memory. Reported here,
// where the var and its op are still in hand, rather than as a null
// dereference inside the generated kernel.
static inline void check_input_is_backed(Var* v, Op* op) {
    if (PREDICT_BRANCH_NOT_TAKEN(!v->mem_ptr && v->size != 0
                                 && !v->flag(VarFlags::_is_swapped)))
        LOGf << "input" << v << "of" << op->name()
             << "has no memory at launch time. Its storage was released while a"
             << "graph that still reads it was retained.";
}


static void propagate_needed_flags(Op* const* ops, size_t count, const FusedOp& fused) {
    for (size_t i = count; i-- > 0;) {
        bool has_need = 0;
        auto op = ops[i];
        for (auto o : op->outputs())
            if (o->flag(VarFlags::_needed_by_backward) &&
                !fused.var_stays_in_memory((Node*)o)) {
                has_need = 1;
            }
        if (has_need)
            for (auto i : op->inputs()) {
                i->set_flag(VarFlags::_needed_by_backward);
            }
    }
}

static inline void propergate_needed_flags(FusedOp& fused_op) {
    propagate_needed_flags(fused_op.ops.data(), fused_op.ops.size(), fused_op);
}


// A failed operator, reported so that the reason comes first.
//
// The previous order was: JIT source path (a ~260-character cache filename),
// op type, inputs, outputs, backtrace, and only then `[Reason]`. On a plain
// out-of-range index the sentence the user needed was the eighth line of
// twelve, and it arrived carrying a second `[f <timestamp> <thread>
// <file:line>]` prefix inside the outer one -- two timestamps and two source
// locations for one error. Everything below the reason is still here; it is
// just below it.
static string format_var_device(const Var* v) {
    auto backend_label = [](BackendId backend, int index) -> string {
        if (backend == BackendId::Cpu) return "cpu";
        const char* name = backend_ops(backend).name;
        string label = (name && name[0]) ? string(name) : string("accelerator");
        if (index >= 0) label += ":" + S(index);
        return label;
    };
    if (v->placement.explicit_backend) {
        string label = backend_label(v->placement.device.backend, v->placement.device.index);
        if (v->placement.device.backend != BackendId::Cpu && v->mem_ptr && v->allocator
                && !v->allocator->is_cuda()) {
            label += "(host-staged)";
        }
        return label;
    }
    if (v->mem_ptr && v->allocator) {
        if (!v->allocator->is_cuda()) {
            if (v->flag(VarFlags::_host_resident) || !runtime_use_cuda()) return "cpu";
            return backend_label(accelerator_backend_id(), v->device_id) + "(host-staged)";
        }
        int dev = v->device_id >= 0 ? v->device_id : v->allocator->device();
        return backend_label(accelerator_backend_id(), dev);
    }
    if (v->flag(VarFlags::_host_resident) || !runtime_use_cuda()) return "cpu";
    int dev = v->device_id >= 0 ? v->device_id : current_device();
    return backend_label(accelerator_backend_id(), dev);
}

static string describe_vars(const vector<Var*>& vars) {
    string out;
    for (auto v : vars) {
        if (out.size()) out += ", ";
        std::stringstream ss;
        ss << v->dtype() << v->shape << '@' << format_var_device(v);
        // `Var::name` is a `cstr`, not a `std::string`; stream it rather than
        // concatenating.
        if (v->name.size()) ss << ' ' << v->name;
        out += ss.str();
    }
    return out.size() ? out : "(none)";
}

// Read one source line for error reporting only (zero cost on the hot path).
static string read_source_line(const char* path, int line) {
    if (!path || !path[0] || line <= 0) return "";
    if (path[0] == '<') return "";
    std::ifstream ifs(path);
    if (!ifs.is_open()) return "";
    string text;
    for (int cur = 1; cur <= line; ++cur) {
        if (!std::getline(ifs, text)) return "";
    }
    size_t start = text.find_first_not_of(" \t\r\n");
    if (start == string::npos) return "";
    size_t end = text.find_last_not_of(" \t\r\n");
    text = text.substr(start, end - start + 1);
    if (text.size() > 160) text = text.substr(0, 157) + "...";
    return text;
}

// The Python lines that built the operator, from the origin every op records
// at construction (`Op::launch_origin`, no tracing needed). A fused op names
// each distinct line of its members alongside the fused member op names and
// source snippets.
static string creation_sites(Op* op, bool is_fused_op, string* detail_block = nullptr) {
    struct OriginEntry {
        uint64 id;
        vector<string> ops;
    };
    vector<OriginEntry> entries;
    auto record = [&](uint64 id, const string& name) {
        if (!id) return;
        for (auto& entry : entries) {
            if (entry.id == id) {
                if (std::find(entry.ops.begin(), entry.ops.end(), name) == entry.ops.end())
                    entry.ops.push_back(name);
                return;
            }
        }
        entries.push_back({id, {name}});
    };
    if (is_fused_op) {
        for (auto* sub : ((FusedOp*)op)->ops)
            record(sub->launch_origin, sub->name_ex());
    } else {
        record(op->launch_origin, op->name_ex());
    }
    string summary;
    std::ostringstream detail;
    int shown = 0;
    int extra = 0;
    for (const auto& entry : entries) {
        LaunchOrigin where;
        if (!runtime_launch_history().origin(entry.id, where)) continue;
        if (shown >= 6) {
            extra++;
            continue;
        }
        string loc = string(where.file) + ":" + S(where.line);
        if (shown < 4) {
            if (summary.size()) summary += ", ";
            summary += loc;
        } else if (shown == 4) {
            summary += ", ...";
        }
        if (detail_block) {
            string src_line = read_source_line(where.file, where.line);
            if (is_fused_op) {
                detail << "    " << loc << " (";
                for (size_t i = 0; i < entry.ops.size(); ++i) {
                    if (i) detail << ", ";
                    detail << entry.ops[i];
                }
                detail << ")\n";
                if (src_line.size()) detail << "      > " << src_line << "\n";
            } else if (src_line.size()) {
                detail << "    > " << src_line << "\n";
            }
        }
        shown++;
    }
    if (detail_block && extra > 0) {
        detail << "    ... and " << extra << " more fused site(s)\n";
    }
    if (detail_block) *detail_block = detail.str();
    return summary;
}

void check_op_async_error(Op* op, bool is_fused_op, const std::exception& e,
                          const string& jit_src_path) {
    vector<Stack> stack;
    string op_name;
    vector<Var*> ins, outs;
    if (is_fused_op) {
        FusedOp& fused_op = *((FusedOp*)op);
        op_name = "fused_op(";
        for (auto& sub : fused_op.ops) {
            if (op_name.back() != '(') op_name += ", ";
            op_name += sub->name_ex();
        }
        op_name += ")";
        for (auto& vi : fused_op.vars) {
            if (vi.type == 0) ins.push_back(vi.var);
            if (vi.type == 2) outs.push_back(vi.var);
        }
    } else {
        op_name = op->name_ex();
        for (auto v : op->inputs()) ins.push_back(v);
        for (auto v : op->outputs()) outs.push_back(v);
    }
    if (outs.size()) stack = get_node_trace(outs.back());

    // No log-line prefix: the first line is the reason, so that it is what a
    // Python traceback ends with.
    std::ostringstream report;
    report << message_without_log_prefix(string(e.what())) << "\n";

    // The Python frames are the second thing a reader wants and the only part
    // that names their own code: the traceback points at the line that needed
    // the result, not the one that built the operator.
    string site_detail;
    string sites = stack.size() ? "" : creation_sites(op, is_fused_op, &site_detail);
    if (stack.size()) {
        report << "\n[Async Backtrace]: ---";
        for (auto& s : stack) {
            report << "\n    " << s.file_path << ":" << s.lineno;
            if (s.module_type.size()) report << " <" << s.module_type << '>';
            if (s.module_name.size() && s.module_name.find(":") == string::npos)
                report << " [" << s.module_name << ']';
        }
        report << "\n";
    } else if (sites.size()) {
        report << "\nThe failing operator was created at: " << sites << "\n";
        if (site_detail.size()) report << site_detail;
    } else {
        report << "\n[Async Backtrace]: unavailable\n";
    }

    report << "\nop: " << op_name;
    report << "\n  in:  " << describe_vars(ins);
    report << "\n  out: " << describe_vars(outs);
    // A ~260-character cache filename: where a framework developer looks
    // next, not what happened.
    if (jit_src_path.size() && V_ON(1)) report << "\n  jit source: " << jit_src_path;
    report << "\n";
    if (!stack.size() && !sites.size()) {
        // Not JT_SYNC: that is a build macro (compiler.py JT_CONFIG_MACROS),
        // and changing it rebuilds the core.
        report << "\nJittor runs operators lazily, so the traceback above points at the line "
            "that needed the result, not the line that created the failing operator. "
            "To record where operators are created, rerun with:\n"
            #ifdef _WIN32
            ">>> set JT_TRACE_PY_VAR=3          (cmd)\n"
            ">>> $env:JT_TRACE_PY_VAR=3         (powershell)\n"
            #else
            ">>> export JT_TRACE_PY_VAR=3\n"
            #endif
            "If the error came from an accelerator kernel, also set JT_SYNC_RUN=1 so "
            "that each operator is waited for before the next one starts.\n";
    }
    throw_same_kind(e, report.str(), /*executed=*/true);
}


// Where an op's outputs are allocated. Every op places them on its own device
// except the host copy behind `x.cpu()`, whose output is marked host-resident:
// allocating that on the device first cost the tensor's size in device memory
// for a transfer that exists to release it.
static inline Allocator* output_allocator(Var* v, Allocator* op_allocator) {
    if (v->flag(VarFlags::_host_resident)) return cpu_allocator;
    return op_allocator;
}

#ifdef HAS_ACCELERATOR
// The device an op runs on: where its outputs are placed. Op::propagate_device
// has already made the outputs agree with the inputs, so either end answers;
// outputs first because device_copy is the one op where they differ.
// A Var's memory belongs on the Var's own device, which is the op's device
// for every op except device_copy -- the one op whose input deliberately
// lives on another card. Migrating such an input into the op's pool moves the
// bytes to the wrong device while Var::device_id still says otherwise, and
// the next kernel that reads it faults with an illegal address.
static inline Allocator* var_allocator(Var* v, Allocator* op_allocator) {
    if (v->placement.explicit_backend)
        return get_regular_allocator(v->placement.device, false);
    return get_regular_allocator({accelerator_backend_id(),
        v->device_id >= 0 ? v->device_id : op_allocator->device()}, false);
}

static inline int op_target_device(Op* op) {
    for (Var* v : op->outputs())
        if (v->placement.explicit_backend && v->placement.device.backend != BackendId::Cpu)
            return v->placement.device.index;
    for (Var* v : op->outputs())
        if (v->device_id >= 0) return v->device_id;
    for (Var* v : op->inputs())
        if (v->placement.explicit_backend && v->placement.device.backend != BackendId::Cpu)
            return v->placement.device.index;
    for (Var* v : op->inputs())
        if (v->device_id >= 0) return v->device_id;
    return current_device();
}
#endif


// Opt-in: leave the batch's nodes unfinished so the same graph can be run
// again. Normally the Runner ends each op with `finish_pending_liveness()`,
// which sets `_finished` and releases the pending liveness of that op's inputs
// -- that release is how intermediates are reclaimed, and it is also what makes
// a graph single-use.
//
// Undoing it afterwards is NOT an option: `finish_pending_liveness` opens with
// `if (is_finished()) return;`, so clearing the flag and running again would
// release the same inputs a second time -- a refcount underflow and then a
// use-after-free. The only safe form is to never finish in the first place,
// which is what this does. The caller is then responsible for holding the
// graph's vars; nothing is reclaimed while it is set.
DEFINE_FLAG(int, keep_graph, 0, "Leave a batch's nodes unfinished so the same graph can be executed again. The caller must hold the graph. Every leaf the graph reads must already be materialized before the graph is built, because a re-run re-executes whatever is still pending -- including a leaf's own producer, whose host staging is gone by then. 1 keeps every node's memory as well, so each re-run writes the same buffers (what a recorded device graph needs). 2 keeps the nodes but returns an intermediate's memory once the batch has no further use for it, as a normal batch does; the next run allocates it again. 0 is the normal single-use behaviour.");

// Read from python (`jittor/_runtime/graph_replay.py`), not from here: it is
// the policy switch for re-running a repeated inference graph instead of
// rebuilding it. It lives beside `keep_graph` because that is the mechanism it
// drives.
DEFINE_FLAG(int, auto_graph_replay, 1, "Re-run a repeated inference graph instead of rebuilding it every call. Applies only under no_grad, only to the outermost module call, only to a call whose Var inputs total under `auto_graph_replay_bytes`, only after the same shapes have been seen twice in a row, and recorded as a device graph only up to `auto_graph_replay_retain_bytes`. A call that also passes objects -- a KV cache -- is captured with the in-place updates it makes to them, and only while their host-side state stays the same (see graph_replay.py). Anything else, and anything the capture cannot serve, runs normally. 0 disables it.");
DEFINE_FLAG(int64, auto_graph_replay_bytes, 4<<20, "How large the inputs of a call may be before it is left to run normally. Replay removes graph construction, which costs the same whatever the tensors weigh, and adds a copy of the inputs and outputs, which does not -- so input size is the cheap proxy for which of the two wins. Measured at 4 MB: a 2048x1024 four-layer mlp forward (8 MB of input, device-bound) replays 0.49 -> 0.52 ms and stays out; a 256x1024 one (1 MB) 0.14 -> 0.05 ms, ResNet-50 at batch 1 (0.6 MB) 5.9 -> 0.7 ms and an SD1.5 UNet denoising step (0.3 MB) 42 -> 20 ms go in. At the earlier 64 KB only the decode-sized calls did. It does not bound what a capture retains -- see `auto_graph_replay_retain_bytes`.");
DEFINE_FLAG(int64, auto_graph_replay_retain_bytes, 256<<20, "The largest graph the automatic policy records as a device graph. A capture replays through the executor, which frees intermediates as it goes with keep_graph=2, while a recording re-issues fixed pointers and so keeps every buffer for as long as the capture lives, and the size of a call's inputs says nothing about that: an SD1.5 VAE decode takes a 32 KB latent and allocates 6.2 GB, where it peaks at 0.5 GB. Measured as the most the eager call that precedes a capture holds at once beyond what was live before it -- workspaces included, since a recording bakes their addresses in too -- which is what a recording keeps: it hands a block the call frees to a later allocation of the same recording. Counting every byte the call was handed instead refused BERT-base inference at batch 1 (640 MiB handed out, 12 MiB kept). Above it the capture still replays, through the executor. 0 removes the bound. An explicit jt.graph_replay is not bounded.");

// `keep_graph == 2`: a kept var's memory goes once the batch has made its last
// use of it; the node stays, unfinished, and the next run of the graph
// allocates it again. Holding every buffer instead made a kept graph cost the
// sum of its intermediates rather than their peak -- 6.2 GB for an SD1.5 VAE
// decode that peaks at 0.5 GB run normally.
//
// A storage view (reshape) does not run: its output is its input's buffer, so
// a later run must alias that buffer again rather than get a fresh one, and
// the share request its op made at construction -- consumed by the first
// allocation -- is put back. The same goes for any other var that aliases one
// of its producer's inputs: an in-place update writes into its input again on
// the next run, and a pass-through such as `tape` (GroupNorm's backward runs
// through one) launches nothing at all, so in a fresh buffer of its own it
// would answer with uninitialized memory.
//
// Whatever else shares the allocation decides whether it may go. A var the
// batch does not release -- its result, typically -- is not re-aliased, so it
// would go on pointing at the old buffer while the graph recomputes into a new
// one, and answer with the first run's bytes; and a view keeps its whole chain
// of bases alive with it, because a base freed under a live view leaves the
// view on the old buffer just the same. Every auto-replayed CUDA call ending
// in `jt.stack` (a code op, reshaped) did this, and so did `nn.RNN`'s hidden
// state (a reshape of a clone of the last step), and so did a loss computed by
// the full-reduce fast path, a `tape` over a reshape. `pinned` is that set,
// followed through every alias (`aliased_input`), not only views.
//
// Within the batch's releases, a shared allocation goes as a group, once its
// last member has had its last use: each alias is freed and asks again for
// its base, at the offset it had. A group goes only if exactly one member
// aliases nothing -- the one the others re-attach to. `setitem_gopt` computes
// a concat operand straight into its slice of the destination and turns the
// setitem into a no-op; that operand aliases nothing either, and freed, a
// re-run would compute it into a buffer of its own that nothing copies, so
// such a group stays. Freeing only the members that were all views, as this
// once did, never freed the base of a `tape` or of an in-place `setitem`: a
// captured training step held every `jt.Function` input and the embedding's
// scatter-added gradient, 1.2 GB on a four-layer Qwen3.
// Whether every op of this segment is a constant (`array`) whose output
// already holds it: an earlier run of this kept graph wrote it there, either
// by handing over the data (ArrayOp::run) or, for a scalar fused into a
// kernel, by running that kernel, and release_kept_storage never frees it.
static bool constants_already_placed(Op* op, bool is_fused_op, FusedOp& fused_op) {
    auto placed = [](Op* o) {
        if (!o->is_op(op_ids::array())) return false;
        auto* array = static_cast<ArrayOp*>(o);
        return array->output->mem_ptr || !array->output->size;
    };
    if (!is_fused_op) return placed(op);
    for (Op* o : fused_op.ops)
        if (!placed(o)) return false;
    return fused_op.ops.size() > 0;
}

// The input whose storage `v` is: a storage view's, or the one an alias
// shares -- an in-place update's, a pass-through's (`tape`). Null otherwise.
// Answerable before `v` is allocated, from the share its op requested, which
// matters: the first run of a kept graph is where a view's base is otherwise
// freed under it, and nothing re-attaches them afterwards.
static Var* aliased_input(Var* v) {
    Op* producer = v->input();
    if (!producer || !producer->inputs().size()) return nullptr;
    if (producer->is_storage_view()) return producer->inputs().front();
    for (Var* in : producer->inputs()) {
        if (v->share_src == in) return in;
        if (v->share_next && v->shares_allocation_with(in)) return in;
    }
    return nullptr;
}

static bool may_release_kept(Var* v, const std::unordered_set<Var*>* pinned) {
    if (!v->flag(VarFlags::_kept) || v->is_finished() || !v->mem_ptr) return false;
    if (!rematerialization_allows_release(v)) return false;
    if (v->flag(VarFlags::_host_resident)) return false;
    Op* producer = v->input();
    if (!producer) return false;
    if (pinned && pinned->count(v)) return false;
    // A constant built inside the graph (`jt.array`) has one copy of its data,
    // which its first run moves into the var: freed, a re-run has nothing to
    // fill the fresh buffer with.
    return !producer->is_op(op_ids::array());
}

static void release_kept_storage(Var* v, const std::unordered_set<Var*>& released,
                                 const std::unordered_set<Var*>& pinned,
                                 std::unordered_set<Var*>& waiting) {
    if (!may_release_kept(v, &pinned)) return;
    if (!v->share_next) {
        Var* view_of = aliased_input(v);
        int64 offset = view_of
            ? static_cast<int64>(v->storage_offset_bytes) - static_cast<int64>(view_of->storage_offset_bytes)
            : 0;
        free_var_mem(v);
        if (view_of) v->share_with(view_of, offset);
        return;
    }
    vector<Var*> group{v};
    for (Var* m = v->share_next; m != v; m = m->share_next) {
        if (!released.count(m)) return;
        group.push_back(m);
    }
    waiting.insert(v);
    struct Rebind { Var* var; Var* base; int64 offset; };
    vector<Rebind> rebinds;
    int roots = 0;
    for (Var* m : group) {
        if (!waiting.count(m)) return;
        if (!may_release_kept(m, &pinned)) return;
        Var* base = aliased_input(m);
        if (!base) { ++roots; continue; }
        rebinds.push_back({
            m, base,
            static_cast<int64>(m->storage_offset_bytes) - static_cast<int64>(base->storage_offset_bytes)
        });
    }
    if (roots != 1) return;
    for (Var* m : group) {
        waiting.erase(m);
        free_var_mem(m);
    }
    for (auto& r : rebinds) r.var->share_with(r.base, r.offset);
}

// Whether a host op about to run can read memory a device is still writing,
// so that the devices have to be waited on first. Only device memory can be:
// host memory is written by host ops, or by a readback that has waited for
// its producer (the backends' device-to-host copy does). Waiting on every
// device before *any* host op made a scalar computed on the host --
// `prev_timestep >= 0` in a diffusers scheduler -- wait for the whole UNet
// launched just before it, 22 ms a denoising step, where PyTorch's CPU
// tensors never wait on a stream.
#ifdef HAS_ACCELERATOR
static bool host_op_reads_device_memory(Op* op) {
    // Tapes only groups a custom VJP. Its forward is Op::run(), which is
    // empty, and _no_input_storage keeps its control edges data-free. A
    // device wait here serializes transposed GEMMs and is illegal while
    // recording their training step. Other manual-device ops still wait.
    if (dynamic_cast<Tapes*>(op)) return false;
    if (use_cuda_managed_allocator || op->flag(OpFlags::_manual_device)) return true;
    for (Var* v : op->inputs())
        if (v->allocator && v->allocator->is_cuda()) return true;
    return false;
}
#endif

// Publishes this batch's record of released vars for the duration of the
// batch, and takes it down on every exit path. See `batch_released_vars` in
// var.h and phase 7 below.
namespace {
struct BatchReleaseRecord {
    vector<Var*> released;
    BatchReleaseRecord() {
        std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
        batch_released_vars = &released;
    }
    ~BatchReleaseRecord() {
        std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
        batch_released_vars = nullptr;
    }
    bool holds(Var* v) {
        std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
        return std::find(released.begin(), released.end(), v) != released.end();
    }
};
}

#ifdef HAS_ACCELERATOR
namespace {
// Publishes the batch's device work for the next thread into the executor, on
// every exit including an exception. Destructors do not throw, and a failure
// here must not replace whatever error is already unwinding.
struct ComputeHandoffScope {
    const uint64& devices;
    ~ComputeHandoffScope() {
        try {
            // Never record the global handoff event while the compute stream is
            // under CUDA Graph capture: a capture-local event cannot be waited
            // on by another thread's uncaptured stream (`cudaErrorInvalidValue`).
            if (!graph_capture_active())
                backend_compute_stream_release(devices);
        } catch (const std::exception& error) {
            LOGe << "Compute handoff failed:" << error.what();
        }
    }
};
}
#endif

DEFINE_FLAG(int, reuse_dying_inputs, 1, "Let an elementwise kernel write an output into the memory of an input it reads for the last time, as PyTorch's inductor does with its in/out buffers. The output takes over a block the allocator was about to free, so the peak does not carry both, and the kernel writes cache lines it has just read instead of evicting others for new ones: a 12.6 M-element GELU backward reading a gradient the previous GEMM just wrote runs in 118 us in place against 153 us into a fresh buffer on a 4090. 2 also checks, after every segment that reused one, that the input's memory did go. 0 always allocates.");

// Whether an op of the segment stops keeping its inputs pending once the
// segment has run. The segment finishes its outputs that stay in memory; one
// it computes in registers stays pending while anything but the segment and
// the batch's hold on its last use wants it -- a holder, a consumer elsewhere
// -- and then so does its producer, which will run again to recompute it,
// reading the same inputs.
// Reusable host-only scratch for `dying_stream_mask` and `reuse_dying_inputs_of`,
// leased per `run_exec_plan` via a bounded re-entrant `thread_local` slot.
// Holds exclusively integer indices/stamps (zero Var*/Op*/Node* pointers, zero
// GPU memory, capped capacity on lease exit) and builds a segment-local consumer
// CSR from `fused.ops` so `dies_after`, `releases_pending`, and
// `reads_before_writing` run in O(|fused_edges|) independent of global fanout.
struct ReuseScratch {
    bool in_use = false;
    bool local_consumers_built = false;
    vector<int8_t> releases_memo;
    vector<uint32_t> op_feeds_stamp;
    vector<uint32_t> op_seen_stamp;
    vector<uint32_t> var_last_used_stamp;
    vector<uint32_t> var_taken_stamp;
    vector<int> var_cons_begin;
    vector<int> var_cons_ops;
    vector<int> var_cons_cursor;
    vector<int> op_idx_stack;
    vector<int> var_idx_stack;
    uint32_t feeds_gen = 0;
    uint32_t seen_gen = 0;
    uint32_t last_used_gen = 0;
    uint32_t taken_gen = 0;

    template <class Vec>
    static inline void clear_and_cap(Vec& v, size_t max_cap = 65536) {
        v.clear();
        if (v.capacity() > max_cap) Vec().swap(v);
    }

    static inline void cap_stamp_vec(vector<uint32_t>& arr, uint32_t& gen, size_t max_cap = 65536) {
        if (arr.capacity() > max_cap) {
            vector<uint32_t>().swap(arr);
            gen = 0;
        }
    }

    void release() {
        local_consumers_built = false;
        clear_and_cap(releases_memo);
        clear_and_cap(var_cons_begin);
        clear_and_cap(var_cons_ops);
        clear_and_cap(var_cons_cursor);
        clear_and_cap(op_idx_stack);
        clear_and_cap(var_idx_stack);
        cap_stamp_vec(op_feeds_stamp, feeds_gen);
        cap_stamp_vec(op_seen_stamp, seen_gen);
        cap_stamp_vec(var_last_used_stamp, last_used_gen);
        cap_stamp_vec(var_taken_stamp, taken_gen);
    }

    static inline uint32_t bump_stamp(vector<uint32_t>& arr, uint32_t& gen, size_t n) {
        if (arr.size() < n) arr.resize(n, 0);
        if (++gen == 0) {
            std::fill(arr.begin(), arr.end(), 0);
            gen = 1;
        }
        return gen;
    }

    inline void mark_last_used(const FusedOp& fused, const vector<int>& release_indices,
                               const vector<Var*>& all_vars) {
        const uint32_t gen = bump_stamp(var_last_used_stamp, last_used_gen, fused.vars.size());
        for (int index : release_indices) {
            int vi = fused.var_index.get(all_vars[index]);
            if (vi >= 0) var_last_used_stamp[vi] = gen;
        }
    }

    inline bool is_last_used(int var_idx) const {
        return var_idx >= 0 && (size_t)var_idx < var_last_used_stamp.size()
            && var_last_used_stamp[var_idx] == last_used_gen;
    }

    inline void begin_reuse(size_t n_ops, size_t n_vars) {
        local_consumers_built = false;
        releases_memo.assign(n_ops, -1);
        bump_stamp(var_taken_stamp, taken_gen, n_vars);
    }

    // Build segment-local Var -> consuming Op indices CSR from `fused.ops`
    // (preserving duplicate input edges and control edges identically to
    // scanning `for (Op* op : fused.ops) for (Var* in : op->inputs())`).
    inline void ensure_local_consumers(const FusedOp& fused) {
        if (local_consumers_built) return;
        const int n_ops = (int)fused.ops.size();
        const int n_vars = (int)fused.vars.size();
        var_cons_begin.assign(n_vars + 1, 0);
        for (int op_idx = 0; op_idx < n_ops; ++op_idx) {
            for (Var* in : fused.ops[op_idx]->inputs()) {
                int vi = fused.var_index.get(in);
                if (vi >= 0) var_cons_begin[vi + 1]++;
            }
        }
        for (int vi = 0; vi < n_vars; ++vi)
            var_cons_begin[vi + 1] += var_cons_begin[vi];
        var_cons_ops.resize(var_cons_begin[n_vars]);
        var_cons_cursor.assign(var_cons_begin.begin(), var_cons_begin.begin() + n_vars);
        for (int op_idx = 0; op_idx < n_ops; ++op_idx) {
            for (Var* in : fused.ops[op_idx]->inputs()) {
                int vi = fused.var_index.get(in);
                if (vi >= 0) var_cons_ops[var_cons_cursor[vi]++] = op_idx;
            }
        }
        local_consumers_built = true;
    }

    inline bool is_taken(int var_idx) const {
        return var_idx >= 0 && (size_t)var_idx < var_taken_stamp.size()
            && var_taken_stamp[var_idx] == taken_gen;
    }

    inline void mark_taken(int var_idx) {
        var_taken_stamp[var_idx] = taken_gen;
    }

    inline uint32_t next_feeds_stamp(size_t n_ops) {
        return bump_stamp(op_feeds_stamp, feeds_gen, n_ops);
    }

    inline uint32_t next_seen_stamp(size_t n_ops) {
        return bump_stamp(op_seen_stamp, seen_gen, n_ops);
    }
};

struct ReuseScratchLease {
    ReuseScratch* ptr = nullptr;
    unique_ptr<ReuseScratch> owned;

    ReuseScratchLease() {
        static thread_local ReuseScratch tl_scratch;
        if (!tl_scratch.in_use) {
            tl_scratch.in_use = true;
            ptr = &tl_scratch;
        } else {
            owned.reset(new ReuseScratch());
            ptr = owned.get();
        }
    }
    ~ReuseScratchLease() {
        if (!owned && ptr) {
            ptr->release();
            ptr->in_use = false;
        }
    }
    ReuseScratchLease(const ReuseScratchLease&) = delete;
    ReuseScratchLease& operator=(const ReuseScratchLease&) = delete;
    ReuseScratch& operator*() { return *ptr; }
};

static bool releases_pending(Op* op, int op_idx, FusedOp& fused, ReuseScratch& scratch) {
    int8_t cached = scratch.releases_memo[op_idx];
    if (cached >= 0) return cached != 0;
    scratch.releases_memo[op_idx] = 0;
    bool releases = true;
    for (Var* out : op->outputs()) {
        int index = fused.var_index.get(out);
        if (index < 0) { releases = false; break; }
        int type = fused.vars[index].type;
        if (type == 2) {
            if (out->flag(VarFlags::_kept)) { releases = false; break; }
            continue;
        }
        if (type != 1 || out->holder) { releases = false; break; }
        const int begin = scratch.var_cons_begin[index];
        const int end = scratch.var_cons_begin[index + 1];
        const int edges = end - begin;
        const int hold = scratch.is_last_used(index);
        // `fused.ops` has distinct Ops and `op->_inputs` <-> `out->_outputs` is
        // a 1-to-1 bijection, so any consumer outside `fused.ops` makes
        // `out->outputs().size() != edges` in O(1) without walking global outputs.
        if ((int)out->outputs().size() != edges || out->liveness.pending.count() != edges + hold) {
            releases = false;
            break;
        }
        for (int e = begin; e < end; ++e) {
            int c_idx = scratch.var_cons_ops[e];
            if (!releases_pending(fused.ops[c_idx], c_idx, fused, scratch)) {
                releases = false;
                break;
            }
        }
        if (!releases) break;
    }
    scratch.releases_memo[op_idx] = releases ? 1 : 0;
    return releases;
}

// Whether `v`'s memory goes as soon as the segment has run, so that an output
// may take it over now. `last_used` (stamped in `scratch`): what the segment is
// the last in the batch to read. In a kept graph (keep_graph=2) that is the
// whole question, asked as release_kept_storage asks it. Otherwise nothing may
// keep it pending -- a holder, a consumer outside the segment, a reader in it
// that will run again: its pending count is one per edge from the segment, plus
// the batch's own hold if this is its last use -- and then one of:
//  - backward does not need it: the pending release frees the memory;
//  - it cannot be recomputed (forward-dead): the node itself is freed.
// Anything the backward keeps alive stays out, even where its backward
// liveness looks spent: the output of a `jt.Function` -- a loss through the
// full-reduce fast path -- reads that way and is not.
static bool dies_after(Var* v, int v_idx, FusedOp& fused,
                       const std::unordered_set<Var*>* kept_pinned,
                       ReuseScratch& scratch) {
    bool last_use = scratch.is_last_used(v_idx);
    if (keep_graph == 2) return last_use && may_release_kept(v, kept_pinned);
    if (v->holder || v->flag(VarFlags::_needed_by_backward)) return false;
    scratch.ensure_local_consumers(fused);
    const int begin = scratch.var_cons_begin[v_idx];
    const int end = scratch.var_cons_begin[v_idx + 1];
    const int edges = end - begin;
    const int hold = last_use;
    if (v->liveness.pending.count() != edges + hold) return false;
    for (int e = begin; e < end; ++e) {
        int op_idx = scratch.var_cons_ops[e];
        if (!releases_pending(fused.ops[op_idx], op_idx, fused, scratch)) return false;
    }
    return true;
}

// Stamp every op inside `fused` that feeds `out` (reachable backward from
// `out->input()`). Computed lazily once per candidate output `out`.
static bool compute_feeds_for_output(Var* out, FusedOp& fused, ReuseScratch& scratch,
                                     uint32_t& feeds_stamp) {
    Op* producer = out->input();
    if (!producer || producer->type() != OpType::element)
        return false;
    int prod_idx = fused.op_index.get(producer);
    if (prod_idx < 0)
        return false;
    feeds_stamp = scratch.next_feeds_stamp(fused.ops.size());
    auto& op_stack = scratch.op_idx_stack;
    op_stack.clear();
    scratch.op_feeds_stamp[prod_idx] = feeds_stamp;
    op_stack.push_back(prod_idx);
    while (!op_stack.empty()) {
        Op* op = fused.ops[op_stack.back()];
        op_stack.pop_back();
        for (Var* in : op->inputs()) {
            Op* p = in->input();
            if (!p) continue;
            int p_idx = fused.op_index.get(p);
            if (p_idx >= 0 && scratch.op_feeds_stamp[p_idx] != feeds_stamp) {
                scratch.op_feeds_stamp[p_idx] = feeds_stamp;
                op_stack.push_back(p_idx);
            }
        }
    }
    op_stack.clear();
    return true;
}

// Whether the kernel reads every element of `v` only in the iteration that
// writes the same element of `out`, and before that write: every op inside the
// segment reachable forward from `v` (up to `out`) is elementwise over `v`'s
// own shape and feeds `out`. A read after the store would see the new value,
// and an intervening transpose/reindex would read another thread's index.
static bool reads_before_writing(int v_idx, Var* v, Var* out, FusedOp& fused,
                                 ReuseScratch& scratch, uint32_t feeds_stamp) {
    scratch.ensure_local_consumers(fused);
    const uint32_t seen_stamp = scratch.next_seen_stamp(fused.ops.size());
    auto& var_stack = scratch.var_idx_stack;
    var_stack.clear();
    var_stack.push_back(v_idx);
    bool has_reader = false;
    while (!var_stack.empty()) {
        int cur_idx = var_stack.back();
        var_stack.pop_back();
        const int begin = scratch.var_cons_begin[cur_idx];
        const int end = scratch.var_cons_begin[cur_idx + 1];
        if (cur_idx == v_idx && begin < end) has_reader = true;
        for (int e = begin; e < end; ++e) {
            int op_idx = scratch.var_cons_ops[e];
            if (scratch.op_seen_stamp[op_idx] == seen_stamp) continue;
            scratch.op_seen_stamp[op_idx] = seen_stamp;
            Op* op = fused.ops[op_idx];
            if (op->type() != OpType::element || scratch.op_feeds_stamp[op_idx] != feeds_stamp) {
                var_stack.clear();
                return false;
            }
            for (Var* o : op->outputs()) {
                if (o->shape != v->shape) {
                    var_stack.clear();
                    return false;
                }
                if (o != out) {
                    int o_idx = fused.var_index.get(o);
                    if (o_idx >= 0) var_stack.push_back(o_idx);
                }
            }
        }
    }
    var_stack.clear();
    return has_reader;
}

// Give each output of an elementwise segment the block of an input the
// segment reads for the last time, where that is safe; see reuse_dying_inputs.
// The output holds the block by the allocator's share count, not as an alias
// of the input: the input is released right after, as it would have been, and
// the block stays with the output.
// Below this an output is not worth it -- its bytes are neither the peak nor
// the traffic -- and small values are where the special cases live: scalars
// with host mirrors, fetched losses.
static const int64 reuse_min_bytes = 256 << 10;

// Whether any output of the segment is large enough and unallocated, the
// first thing `reuse_dying_inputs_of` asks: most segments have none.
static bool has_reuse_candidate(FusedOp& fused) {
    for (auto& info : fused.vars)
        if (info.type == 2 && info.var->size >= reuse_min_bytes && !info.var->mem_ptr)
            return true;
    return false;
}

static int64 largest_reuse_candidate(FusedOp& fused) {
    int64 bytes = 0;
    for (auto& info : fused.vars)
        if (info.type == 2 && info.var->size >= reuse_min_bytes && !info.var->mem_ptr)
            bytes = std::max<int64>(bytes, info.var->size);
    return bytes;
}

// Whether `v` shares its storage with nothing but the value its tape wraps.
// A `jt.Function`'s output is a tape: no kernel, the storage of what the
// Function computed, which only the tape reads -- and the tape's backward does
// not read it either. So when the tape dies the buffer has no reader left,
// although the wrapped value stays pending as long as the tape's graph does,
// and the ring the two form used to keep every Function output -- a linear
// layer's product, a batch norm's -- from being taken over by the elementwise
// kernel reading it.
static bool shares_only_with_its_tape_source(Var* v) {
    if (!v->share_next || v->share_next->share_next != v) return false;
    Op* op = v->input();
    if (!op || !dynamic_cast<TapeOp*>(op)) return false;
    Var* source = v->share_next;
    return op->inputs().front() == source && !source->holder && source->outputs().size() == 1
        && !source->flag(VarFlags::_needed_by_backward) && !source->liveness.pending.active()
        && source->mem_ptr == v->mem_ptr && source->size == v->size
        && !source->flag(VarFlags::_host_resident);
}

static void reuse_dying_inputs_of(FusedOp& fused,
                                  const std::unordered_set<Var*>* kept_pinned,
                                  Allocator* allocator, vector<Var*>& taken,
                                  ReuseScratch& scratch) {
    scratch.begin_reuse(fused.ops.size(), fused.vars.size());
    for (Var* prev : taken) {
        int vi = fused.var_index.get(prev);
        if (vi >= 0) scratch.mark_taken(vi);
    }
    for (auto& out_info : fused.vars) {
        Var* out = out_info.var;
        // Dense, in any layout: a channels-last activation takes over a
        // channels-last input laid out the same way.
        if (out_info.type != 2 || out->mem_ptr || out->is_sharing()
                || out->storage_span_bytes() != out->size
                || out->flag(VarFlags::_host_resident) || out->size < reuse_min_bytes)
            continue;
        // Fast reject outputs that cannot satisfy reads_before_writing().
        Op* producer = out->input();
        if (!producer || producer->type() != OpType::element || !fused.op_index.has(producer))
            continue;
        // Of several, the newest: most likely the one the previous kernel
        // wrote, whose lines are still in the cache, dirty -- overwritten
        // there, they never go back to memory at all.
        bool feeds_ready = false;
        uint32_t feeds_stamp = 0;
        Var* best = nullptr;
        int best_idx = -1;
        for (int in_idx = 0; in_idx < (int)fused.vars.size(); ++in_idx) {
            auto& in_info = fused.vars[in_idx];
            Var* v = in_info.var;
            if (in_info.type != 0 || !v->mem_ptr || v->allocator != allocator
                    || v->borrowed_storage
                    || v->size != out->size || v->dsize() != out->dsize() || v->shape != out->shape
                    || v->storage_strides != out->storage_strides || v->storage_span_bytes() != v->size
                    || v->storage_offset_bytes || v->is_sharing()
                    || (v->share_next && !shares_only_with_its_tape_source(v))
                    || (v->storage && v->storage->ref_count() != (v->share_next ? 2u : 1u))
                    || (best && v->id < best->id)
                    || scratch.is_taken(in_idx))
                continue;
            if (!dies_after(v, in_idx, fused, kept_pinned, scratch)) continue;
            if (!feeds_ready) {
                if (!compute_feeds_for_output(out, fused, scratch, feeds_stamp)) break;
                feeds_ready = true;
            }
            if (reads_before_writing(in_idx, v, out, fused, scratch, feeds_stamp)) {
                best = v;
                best_idx = in_idx;
            }
        }
        if (!best) continue;
        bool reused = false;
        {
            std::lock_guard<std::mutex> ring_guard(share_ring_mutex());
            if (best->share_next) {
                if (shares_only_with_its_tape_source(best))
                    reused = bind_reused_storage_locked(out, best, 2u);
            } else {
                reused = bind_reused_storage_locked(out, best, 1u);
            }
        }
        if (!reused) continue;
        scratch.mark_taken(best_idx);
        taken.push_back(best);
    }
}

DEFINE_FLAG(int, stream_dying_inputs, 1 << 20, "Bytes from which a CUDA kernel loads an input it reads for the last time evict-first, the way inductor's reductions load theirs. Streamed through the cache like any other, such an input evicts the lines the kernel is about to read -- a gradient the previous GEMM has just written -- though nothing reads it again: BERT-base's GELU backward with its bias gradient, over 12.6 M elements, took 155 us a call without and 123 with on a 4090 (PyTorch 117). 0 never streams.");

// The inputs of a segment its CUDA kernel may load evict-first: large, read
// once per element -- a broadcast operand is read by every row -- and read
// here for the last time in the batch, by nothing Python holds. What a later
// batch reads -- the backward, a saved activation -- is too far away to find
// its lines still cached. As a mask over `fused.vars`; see
// FusedOp::streamed_inputs.
static uint64 dying_stream_mask(FusedOp& fused,
                                const std::unordered_set<Var*>* kept_pinned,
                                const ReuseScratch& scratch) {
    int64 widest = 0;
    for (auto& info : fused.vars) widest = std::max(widest, info.var->num);
    uint64 mask = 0;
    for (uint k = 0; k < fused.vars.size() && k < 64; k++) {
        auto& info = fused.vars[k];
        Var* v = info.var;
        if (info.type != 0 || v->size < stream_dying_inputs || v->num != widest || !v->mem_ptr)
            continue;
        if (!scratch.is_last_used((int)k)) continue;
        if (keep_graph == 2 ? may_release_kept(v, kept_pinned) : !v->holder) mask |= uint64(1) << k;
    }
    return mask;
}

static bool has_stream_candidate(FusedOp& fused) {
    for (auto& info : fused.vars)
        if (info.type == 0 && info.var->size >= stream_dying_inputs) return true;
    return false;
}

// What finishing a segment does to the graph: the outputs it wrote stop
// keeping their inputs pending. Shared by the calling thread, which does it as
// each segment ends, and the async worker, which queues it (see below).
static void finish_fused_outputs(Var* const* outputs, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        Var* var = outputs[i];
        if (var->flag(VarFlags::_kept)) continue;
        var->finish_pending_liveness();
    }
}

static void finish_unfused(Op* op, vector<Var*>& outputs_bk) {
    for (Var* var : op->outputs())
        if (var->flag(VarFlags::_kept)) return;
    // release liveness when op is finished
    // outputs may change during free, we need to backup it;
    outputs_bk.clear();
    for (Var* var : op->outputs()) {
        /* only free not need_free output var.
        For example o1, o2 = op1(i1)
        o2 is not used, so its f:b:p liveness == 0
        when o1 is freed, op2 will be freed, o2 will be freed too.
        so no need to free o2 again.
        */
        if (!var->need_free())
            outputs_bk.push_back(var);
        else {
            // TODO: will this cause bug?
            var->flags.set(NodeFlags::_finished);
        }
    }
    op->finish_pending_liveness();
    for (Var* var : outputs_bk)
        var->finish_pending_liveness();
}

DEFINE_FLAG(int64, async_release_lag_bytes, 16<<20, "On the async worker (see `async_execution`), how much memory the releases it has queued behind its launches may hold back before it waits for the graph lock to apply them. An output that could take over a dying input's memory waits for the lock too when it is a quarter of this or more, rather than being allocated afresh.");

namespace {
// The async worker's graph bookkeeping, applied behind its launches.
//
// A batch on the worker shares the graph with the Python thread, which holds
// the graph lock inside every binding while the batch is in flight. Taking it
// around every operator -- to release what the previous segment used last, and
// to finish what this one wrote -- had the worker wait out the Python thread's
// bindings 0.9 ms of a 3.0 ms ResNet-50 inference step at batch 1, and the
// Python thread wait on the worker in turn, until the step was no faster than
// with no worker at all. A launch reads none of that bookkeeping (a segment is
// loaded from the batch's own snapshot), so the worker launches without the
// lock and queues the releases and finishes in their order. The queue is
// applied in groups when the lock happens to be free, before anything reads
// liveness again (the dying-input reuse), once the releases it holds back
// pass `async_release_lag_bytes`, and when the loop is over -- on an
// exception too.
struct DeferredGraphWork {
    struct Item {
        int released_segment = -1;  // the batch's hold on what this segment used last
        Op* op = nullptr;           // an operator to finish
        size_t first_op = 0, op_count = 0;
        size_t first_output = 0, output_count = 0;
    };
    ExecPlan& plan;
    FusedOp& fused;
    SmallVector<Item, 16> items;
    // One reusable buffer per batch, including all of its pending segments.
    SmallVector<Op*, 32> fused_ops;
    SmallVector<Var*, 16> fused_outputs;
    size_t front = 0;
    int64 lag_bytes = 0;
    vector<Var*> outputs_bk;

    DeferredGraphWork(ExecPlan& plan, FusedOp& fused) : plan(plan), fused(fused) {}
    bool empty() const { return front == items.size(); }

    void release(int segment) {
        if (plan.release_after[segment].empty()) return;
        items.emplace_back();
        items.back().released_segment = segment;
        if (segment < (int)plan.release_bytes.size()) {
            lag_bytes += plan.release_bytes[segment];
        } else {
            for (int index : plan.release_after[segment])
                lag_bytes += plan.all_vars[index]->size;
        }
    }
    void finish(Op* op) {
        items.emplace_back();
        items.back().op = op;
    }
    void finish(FusedOp& segment) {
        Item item;
        item.first_op = fused_ops.size();
        item.op_count = segment.ops.size();
        for (auto* op : segment.ops) fused_ops.push_back(op);
        item.first_output = fused_outputs.size();
        for (Var* var : segment.outputs()) fused_outputs.push_back(var);
        item.output_count = fused_outputs.size() - item.first_output;
        items.push_back(item);
    }
    // The caller holds the graph lock.
    void apply() {
        while (front < items.size()) {
            Item& item = items[front++];
            if (item.released_segment >= 0) {
                plan.batch_hold->release_indices_locked(plan.release_after[item.released_segment]);
            } else if (item.op) {
                finish_unfused(item.op, outputs_bk);
            } else {
                propagate_needed_flags(fused_ops.begin() + item.first_op, item.op_count, fused);
                if (item.output_count)
                    finish_fused_outputs(fused_outputs.begin() + item.first_output, item.output_count);
            }
        }
        items.clear();
        fused_ops.clear();
        fused_outputs.clear();
        front = 0;
        lag_bytes = 0;
    }
    // Apply what is queued if the lock is free, transferring ownership of the
    // held lock to `graph_lock` so unwinding on any exception releases it.
    bool try_apply_and_hold(std::unique_lock<GraphMutationMutex>& graph_lock) {
        if (!graph_lock.try_lock()) return false;
        apply();
        return true;
    }
    void apply_now() {
        std::lock_guard<GraphMutationMutex> graph(graph_mutation_mutex());
        apply();
    }
    // Amortize handoffs of the graph lock across small operators. Large
    // batches of bytes still drain immediately at the existing memory limit.
    void step() {
        if (lag_bytes > async_release_lag_bytes) {
            apply_now();
        } else if (items.size() - front >= 32) {
            std::unique_lock<GraphMutationMutex> graph_lock(graph_mutation_mutex(), std::defer_lock);
            try_apply_and_hold(graph_lock);
        }
    }
    ~DeferredGraphWork() {
        if (empty()) return;
        try {
            apply_now();
        } catch (const std::exception& error) {
            LOGe << "Applying the async batch's graph bookkeeping failed:" << error.what();
        }
    }
};
#if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
using PrecompiledKind = RocmPrecompiledKind;

enum class CudaExtraPrecompiledKind : uint8_t {
    None = 0,
    Cast = 1,
};

struct PrecompiledDesc {
    PrecompiledKind kind = PrecompiledKind::None;
    CudaExtraPrecompiledKind cuda_extra = CudaExtraPrecompiledKind::None;
    int op_code = 0;
    int dtype_id = 0;
    int extra = 0; // out_i64, elem_bytes, or dst_dtype_id
    int64_t n = 0; // element count, rows, or outer
    int64_t width = 0; // lastdim width or strided dim_size
    int64_t inner = 0; // strided inner extent
    Var* a = nullptr;
    Var* b = nullptr;
    Var* c = nullptr;
    Var* out = nullptr;
};

static inline bool precompiled_loop_options_ok(const loop_options_t* options) {
    if (!options || options->empty()) return true;
    // BinaryOp injects this flag for IEEE comparisons and scalar arithmetic.
    // Precompiled CUDA/ROCm kernels already use strict FP math. Other loop
    // overrides must still go through the ordinary compiler.
    return options->size() == 1 && options->count("FLAGS: -O3 ")
        && options->at("FLAGS: -O3 ") == 1;
}

#ifdef IS_CUDA
static inline bool cuda_precompiled_math_strict() {
    return runtime_flag_cuda_kernel_math() == "strict";
}
#endif

static bool match_precompiled_single_op(Op* op, PrecompiledDesc& d, bool rocm = false);
#ifdef IS_CUDA
static bool match_precompiled_cast_reduce_cuda_op(FusedOp& fused_op, PrecompiledDesc& d);
static void launch_precompiled_single_cuda_op(const PrecompiledDesc& d);
#endif
#ifdef IS_ROCM
static bool match_precompiled_single_rocm_op(Op* op, PrecompiledDesc& d);
static void launch_precompiled_single_rocm_op(const PrecompiledDesc& d, BackendStream stream);
#endif
#endif

struct BatchCastCseEntry {
    Var* src = nullptr;
    void* src_ptr = nullptr;
    size_t src_alloc = 0;
    NanoString dst_dtype;
    Var* out = nullptr;
    void* out_ptr = nullptr;
    size_t out_alloc = 0;
    Allocator* out_allocator = nullptr;
};

static bool is_cast_cse_readonly_op(const Op* c) {
    if (!c) return false;
    static const OpId kMappedMatmul = get_op_id("mapped_matmul");
    static const OpId kMappedPackedMatmul = get_op_id("mapped_packed_matmul");
    static const OpId kMappedConv2d = get_op_id("mapped_conv2d");
    static const OpId kMappedRmsNorm = get_op_id("mapped_rms_norm");
    static const OpId kMappedLayerNorm = get_op_id("mapped_layer_norm");
    static const OpId kMappedConcat = get_op_id("mapped_concat");
    static const OpId kTernary = get_op_id("ternary");
    const OpId tid = c->type_id();
    return tid == kMappedMatmul || tid == kMappedPackedMatmul || tid == kMappedConv2d
        || tid == kMappedRmsNorm || tid == kMappedLayerNorm || tid == kMappedConcat
        || tid == op_ids::unary() || tid == op_ids::binary() || tid == kTernary
        || tid == op_ids::reduce() || tid == op_ids::contiguous()
        || tid == op_ids::reindex() || tid == op_ids::reindex_reduce();
}

static bool is_cast_cse_safe_var(const Var* v, int depth = 0) {
    if (!v || depth > 2 || v->holder != nullptr || v->capture_owners != 0
            || v->flag(VarFlags::_host_resident) || v->flag(VarFlags::_capture_dynamic_input))
        return false;
    if (depth == 0) {
        if (!v->is_contiguous() || v->storage_offset_bytes != 0 || v->num < 4096)
            return false;
    }
    if (v->_outputs.empty()) return false;
    static const OpId kReshape = get_op_id("reshape");
    for (const auto& e : v->_outputs) {
        if (e.index < 0) continue;
        Op* c = static_cast<Op*>(e.node);
        if (is_cast_cse_readonly_op(c)) continue;
        const OpId tid = c->type_id();
        if (tid == kReshape || tid == op_ids::transpose() || tid == op_ids::broadcast_to()) {
            if (c->_outputs.size() != 1) return false;
            if (!is_cast_cse_safe_var(c->_outputs[0].node->var(), depth + 1)) return false;
            continue;
        }
        return false;
    }
    return true;
}

static void rebase_cast_cse_saved_versions(
        Var* v, const StorageVersionPtr& old_tok, int depth = 0) {
    if (!v || depth > 2) return;
    auto new_tok = v->storage_version_token();
    uint64 new_ver = new_tok->value.load(std::memory_order_relaxed);
    auto rebase_op = [&](Op* consumer) {
        if (!consumer) return;
        for (auto& saved : consumer->saved_storage_versions) {
            if (saved.original_id == v->id || (old_tok && saved.token == old_tok)) {
                saved.token = new_tok;
                saved.version = new_ver;
            }
        }
    };
    rebase_op(v->input());
    for (Op* consumer : v->outputs()) rebase_op(consumer);
    static const OpId kReshape = get_op_id("reshape");
    for (const auto& e : v->_outputs) {
        if (e.index < 0) continue;
        Op* c = static_cast<Op*>(e.node);
        const OpId tid = c->type_id();
        if ((tid == kReshape || tid == op_ids::transpose() || tid == op_ids::broadcast_to())
                && c->_outputs.size() == 1) {
            Var* out = c->_outputs[0].node->var();
            if (out && out->share_src == v) {
                auto child_old = out->peek_storage_version();
                out->set_storage_version(new_tok);
                rebase_cast_cse_saved_versions(out, child_old ? child_old : old_tok, depth + 1);
            }
        }
    }
}

static void cast_cse_invalidate_for_op(BatchCastCseEntry* table, int& n, Op* op, bool is_fused_op, FusedOp& fused_op) {
    if (n == 0) return;
    // Any non-pure op (e.g., CodeOp, SetitemOp, CopyOp, WriteBackOp) may mutate inputs in place.
    bool pure = true;
    if (is_fused_op) {
        for (Op* sub : fused_op.ops) {
            if (!is_cast_cse_readonly_op(sub)) {
                static const OpId kReshape = get_op_id("reshape");
                const OpId tid = sub->type_id();
                if (tid != kReshape && tid != op_ids::transpose() && tid != op_ids::broadcast_to() && tid != op_ids::array()) {
                    pure = false;
                    break;
                }
            }
        }
    } else if (!is_cast_cse_readonly_op(op)) {
        static const OpId kReshape = get_op_id("reshape");
        const OpId tid = op->type_id();
        if (tid != kReshape && tid != op_ids::transpose() && tid != op_ids::broadcast_to() && tid != op_ids::array())
            pure = false;
    }
    if (!pure) {
        n = 0;
        return;
    }
    int write_idx = 0;
    for (int i = 0; i < n; ++i) {
        auto& e = table[i];
        bool ok = e.src && e.src->mem_ptr == e.src_ptr && e.src->allocation == e.src_alloc
            && e.out && e.out->mem_ptr == e.out_ptr && e.out->allocation == e.out_alloc
            && e.out->holder == nullptr;
        if (ok) {
            for (Var* o : op->outputs()) {
                if (!o || !o->mem_ptr) continue;
                if (o->mem_ptr == e.src_ptr || (o->allocation && o->allocation == e.src_alloc)
                        || o->mem_ptr == e.out_ptr || (o->allocation && o->allocation == e.out_alloc)) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) table[write_idx++] = e;
    }
    n = write_idx;
}

static void cast_cse_record(BatchCastCseEntry* table, int& n, Var* src, Var* out) {
    if (!src || !out || !src->mem_ptr || !out->mem_ptr || !out->allocator || out->holder != nullptr)
        return;
    static constexpr int kCastCseCap = 16;
    for (int i = 0; i < n; ++i) {
        if (table[i].src == src && table[i].dst_dtype == out->dtype()) {
            table[i] = {src, src->mem_ptr, src->allocation, out->dtype(), out, out->mem_ptr, out->allocation, out->allocator};
            return;
        }
    }
    if (n == kCastCseCap) {
        for (int i = 1; i < kCastCseCap; ++i) table[i - 1] = table[i];
        n = kCastCseCap - 1;
    }
    table[n++] = {src, src->mem_ptr, src->allocation, out->dtype(), out, out->mem_ptr, out->allocation, out->allocator};
}
} // namespace

namespace {

// Bounded, process-lifetime compiled-entry cache for interned C++ CodeOps
// (`prepared_cuda_source` / `prepared_cpu_source` != nullptr). Avoids per-op
// JitKey string formatting and `jit_ops` mutex/string-hash lookups while
// verifying every field `CodeOp::jit_prepare()` and `Op::prepare_execution_on()`
// depend on. Holds ONLY immutable compiled entry pointers (zero Var*/Op*/VRAM).
struct PreparedCodeKey {
    const string* prepared_token = nullptr;
    uint8_t exec_backend = 0;
    uint8_t source_backend_tag = 0;
    // bit0: use_int64, bit1: acl_const_data, bits2..4: math_tag (0..3)
    uint8_t flags = 0;
    uint8_t n_in = 0;
    uint8_t n_out = 0;
    uint8_t pad[3] = {0, 0, 0};
    // Low 8 bits: rank, high 8 bits: dtype.index()
    uint16_t var_sig[16] = {};

    inline uint64_t hash() const noexcept {
        uint64_t h = (uint64_t)reinterpret_cast<uintptr_t>(prepared_token) * 0x9E3779B97F4A7C15ULL;
        uint64_t meta = (uint64_t)exec_backend
            | ((uint64_t)source_backend_tag << 8)
            | ((uint64_t)flags << 16)
            | ((uint64_t)n_in << 24)
            | ((uint64_t)n_out << 32);
        h ^= meta * 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 30;
        const size_t total = (size_t)n_in + (size_t)n_out;
        for (size_t i = 0; i < total; ++i) {
            h = (h ^ (uint64_t)var_sig[i]) * 0x94D049BB133111EBULL;
        }
        h ^= h >> 31;
        return h ? h : 1ULL;
    }

    inline bool equals(const PreparedCodeKey& o) const noexcept {
        if (prepared_token != o.prepared_token
                || exec_backend != o.exec_backend
                || source_backend_tag != o.source_backend_tag
                || flags != o.flags
                || n_in != o.n_in || n_out != o.n_out)
            return false;
        const size_t total = (size_t)n_in + (size_t)n_out;
        return total == 0 || std::memcmp(var_sig, o.var_sig, total * sizeof(uint16_t)) == 0;
    }
};

struct PreparedCodeVal {
    jit_op_entry_t entry = nullptr;
    const void* nvrtc_kernel = nullptr;
};

struct PreparedCodeEntryCache {
    static constexpr size_t kSets = 1024;
    static constexpr size_t kTlsSlots = 256;
    struct Slot {
        uint64_t hash = 0;
        PreparedCodeKey key;
        PreparedCodeVal val;
    };
    struct TlsSlot {
        uint64_t gen = 0;
        uint64_t hash = 0;
        PreparedCodeKey key;
        PreparedCodeVal val;
    };
    struct Set {
        Slot ways[2];
        uint8_t next_way = 0;
    };
    std::atomic<uint64_t> clear_gen{1};
    std::mutex mu;
    Set sets[kSets];

    static PreparedCodeEntryCache& instance() {
        static auto* cache = new PreparedCodeEntryCache();
        return *cache;
    }

    static inline TlsSlot* tls_slots() noexcept {
        thread_local TlsSlot cache[kTlsSlots];
        return cache;
    }

    inline bool lookup(const PreparedCodeKey& key, uint64_t h, PreparedCodeVal& out) {
        const uint64_t gen = clear_gen.load(std::memory_order_acquire);
        TlsSlot& ts = tls_slots()[h & (kTlsSlots - 1)];
        if (ts.gen == gen && ts.hash == h && ts.val.entry && ts.key.equals(key)) {
            out = ts.val;
            return true;
        }
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t gen_locked = clear_gen.load(std::memory_order_relaxed);
        const Set& st = sets[(h >> 8) & (kSets - 1)];
        for (int w = 0; w < 2; ++w) {
            if (st.ways[w].hash == h && st.ways[w].val.entry && st.ways[w].key.equals(key)) {
                out = st.ways[w].val;
                ts.gen = gen_locked;
                ts.hash = h;
                ts.key = key;
                ts.val = out;
                return true;
            }
        }
        return false;
    }

    inline void store(const PreparedCodeKey& key, uint64_t h, PreparedCodeVal val) {
        if (!val.entry) return;
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t gen_locked = clear_gen.load(std::memory_order_relaxed);
        Set& st = sets[(h >> 8) & (kSets - 1)];
        bool updated = false;
        for (int w = 0; w < 2; ++w) {
            if (st.ways[w].hash == h && st.ways[w].key.equals(key)) {
                st.ways[w].val = val;
                updated = true;
                break;
            }
        }
        if (!updated) {
            uint8_t w = st.next_way & 1u;
            st.next_way = w ^ 1u;
            st.ways[w].hash = h;
            st.ways[w].key = key;
            st.ways[w].val = val;
        }
        TlsSlot& ts = tls_slots()[h & (kTlsSlots - 1)];
        ts.gen = gen_locked;
        ts.hash = h;
        ts.key = key;
        ts.val = val;
    }

    void clear() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        clear_gen.fetch_add(1, std::memory_order_release);
        for (size_t i = 0; i < kSets; ++i) {
            sets[i] = Set{};
        }
    }
};

static inline bool try_build_prepared_code_key(
        CodeOp* cand,
        BackendId execution_backend,
        BackendId requested_backend,
        PreparedCodeKey& out) {
    // Keep PreparedCodeEntryCache strictly disjoint from CodeEntrySlot /
    // cached_jit_entry ops so retained-graph slot coherence is never disturbed.
    if (!cand || cand->native_cuda_code.launch
            || cand->entry_cache_slot || cand->cached_jit_entry)
        return false;
    const bool accel = execution_backend != BackendId::Cpu;
    // Preserve `runtime_use_cuda() == 2` accelerator-fallback check in prepare_codegen_key.
    if (!accel && requested_backend != BackendId::Cpu) return false;
    const string* prepared = accel ? cand->prepared_cuda_source : cand->prepared_cpu_source;
    if (!prepared) return false;
    if (cand->has_custom_loop_options()) return false;
    if (!cand->definition().compile_identity.empty()) return false;
    const size_t n_in = cand->_inputs.size();
    const size_t n_out = cand->_outputs.size();
    if (n_in + n_out > 16) return false;
    uint8_t src_tag = 0;
    if (!cand->backend.empty()) {
        BackendId expected = BackendId::Cpu;
        if (cand->backend == "cuda") { src_tag = 1; expected = BackendId::Cuda; }
        else if (cand->backend == "acl") { src_tag = 2; expected = BackendId::Acl; }
        else if (cand->backend == "rocm") { src_tag = 3; expected = BackendId::Rocm; }
        else if (cand->backend == "corex") { src_tag = 4; expected = BackendId::Corex; }
        else return false;
        if (accel && execution_backend != expected) return false;
    }
    size_t idx = 0;
    for (size_t i = 0; i < n_in; ++i) {
        Var* v = cand->_inputs[i];
        if (v->shape.size() > 255) return false;
        out.var_sig[idx++] = (uint16_t(v->dtype().index()) << 8) | uint16_t(v->shape.size());
    }
    for (size_t i = 0; i < n_out; ++i) {
        Var* v = cand->_outputs[i];
        if (!v->is_contiguous() || v->shape.size() > 255) return false;
        out.var_sig[idx++] = (uint16_t(v->dtype().index()) << 8) | uint16_t(v->shape.size());
    }
    uint8_t math_tag = 0;
    if (accel) {
        const string& m = runtime_flag_cuda_kernel_math();
        if (m == "default") math_tag = 0;
        else if (m == "strict") math_tag = 1;
        else if (m == "fast") math_tag = 2;
        else if (m == "backend") math_tag = 3;
        else return false;
    }
    const bool use_int64 = cand->uses_int64_index();
    const bool acl_const = (src_tag == 2 && cand->shared_data != nullptr && cand->data.empty());
    out.prepared_token = prepared;
    out.exec_backend = (uint8_t)execution_backend;
    out.source_backend_tag = src_tag;
    out.flags = (uint8_t)((use_int64 ? 1u : 0u) | (acl_const ? 2u : 0u) | (math_tag << 2));
    out.n_in = (uint8_t)n_in;
    out.n_out = (uint8_t)n_out;
    return true;
}

struct OptionalExecScopes {
    bool active = false;
    TensorPlacement prev_placement;
    Float32PrecisionPolicy prev_precision;
    bool precision_changed = false;

    OptionalExecScopes(bool enable, BackendId backend, TensorPlacement placement,
                       Float32PrecisionPolicy precision)
        : active(enable) {
        if (!active) return;
        prev_placement = current_tensor_placement();
        set_tensor_placement(placement);
        prev_precision = current_float32_precision_policy();
        precision_changed = (prev_precision != precision);
        if (PREDICT_BRANCH_NOT_TAKEN(precision_changed))
            set_float32_precision_policy(precision);
        // ExecutionBackendScope is entered via placement-new below only when active.
        new (static_cast<void*>(backend_scope_buf)) ExecutionBackendScope(backend);
    }
    ~OptionalExecScopes() {
        if (!active) return;
        reinterpret_cast<ExecutionBackendScope*>(backend_scope_buf)->~ExecutionBackendScope();
        if (PREDICT_BRANCH_NOT_TAKEN(precision_changed))
            set_float32_precision_policy(prev_precision);
        set_tensor_placement(prev_placement);
    }
    alignas(ExecutionBackendScope) unsigned char backend_scope_buf[sizeof(ExecutionBackendScope)];
    OptionalExecScopes(const OptionalExecScopes&) = delete;
    OptionalExecScopes& operator=(const OptionalExecScopes&) = delete;
};

} // namespace

void prepared_code_entry_cache_clear() noexcept {
    PreparedCodeEntryCache::instance().clear();
}

void run_exec_plan(Executor& exe, ExecPlan& plan, FusedOp& fused_op,
                   vector<Var*>& vars, bool device_sync, int entry_device) {
    ExecutionBackendScope backend_scope(plan.backend);
    BatchReleaseRecord released_here;
    BatchCastCseEntry cast_cse_table[16];
    int cast_cse_n = 0;
    // == phase 6: execute the plan ==
    auto& ops = plan.ops;
    auto& queue = plan.queue;
    auto& fuse_ops = plan.fuse_ops;
    auto& range = plan.range;
    auto tt = plan.stamp;
    auto allocator = exe.allocator;
    auto temp_allocator = exe.temp_allocator;
    const bool on_worker = on_async_worker();
    #ifdef HAS_ACCELERATOR
    // Isolate the async worker's device selection to this thread so multi-device
    // switches (and entry-device restoration on exit/unwind) never mutate the
    // process-global RuntimeDeviceState::{current_device, device_id} while the
    // main thread constructs new tensors concurrently.
    unique_ptr<ScopedThreadDeviceOverride> worker_device_scope;
    if (on_worker)
        worker_device_scope.reset(new ScopedThreadDeviceOverride(entry_device));
    uint64 touched_devices = 0;
    // Nothing this batch launches is ordered against work another thread left
    // on its own compute stream -- that stream is per-thread and the graph is
    // not. Wait for it before issuing anything, and publish what this batch
    // issued on the way out so the next thread in can do the same.
    //
    // On the way out even if the batch threw: the kernels launched before the
    // throw are still in flight, and a thread that never publishes them leaves
    // the next one free to read what they are still writing.
    backend_compute_stream_acquire();
    ComputeHandoffScope compute_handoff{touched_devices};
    OutstandingDevicesPublishGuard outstanding_guard{touched_devices};
    EntryDeviceRestoreGuard entry_device_guard{entry_device};
    #else
    (void)entry_device;
    #endif
    // running
    SetupFreeBuffer setup_free_buffer;
    vector<Var*> outputs_bk;
    SmallVector<Var*, 8> fused_outputs_buf;
    ReuseScratchLease reuse_scratch_lease;
    auto& reuse_scratch = *reuse_scratch_lease;
    #ifdef HAS_ACCELERATOR
    int sync_times = 0;
    #endif
    auto& jkl = get_jk();
    // What this batch releases after a last use -- never the vars the caller
    // asked for (see `schedule_hold_release`) -- and what must keep its memory
    // because a var outside that set views it. Only `keep_graph == 2` asks;
    // see `release_kept_storage`.
    struct KeptStorageState {
        std::unordered_set<Var*> released, pinned, waiting;
    };
    unique_ptr<KeptStorageState> kept_state;
    if (PREDICT_BRANCH_NOT_TAKEN(keep_graph == 2 && plan.batch_hold)) {
        kept_state.reset(new KeptStorageState());
        for (auto& segment : plan.release_after)
            for (int index : segment)
                kept_state->released.insert(plan.all_vars[index]);
        for (Var* v : plan.all_vars) {
            if (kept_state->released.count(v)) continue;
            while (Var* base = aliased_input(v)) {
                v = base;
                if (!kept_state->pinned.insert(v).second) break;
            }
        }
    }
    vector<Var*> reused_inputs;
    // The key each operator was prepared with, for the failure report below:
    // copied only when V_ON(1), because check_op_async_error only prints the
    // generated source path when V_ON(1).
    string prepared_jit_key;
    // On the worker the loop runs without the graph lock; see
    // DeferredGraphWork. Declared in this order so that on the way out the
    // lock is back before the queue is applied.
    DeferredGraphWork deferred(plan, fused_op);
    unique_ptr<GraphLockSuspend> loop_unlocked;
    if (on_worker) loop_unlocked.reset(new GraphLockSuspend());
    for (uint rid=0; rid<queue.size(); rid++) {
        // Segment rid-1 has run, whichever `continue` it left by: nothing later
        // in the batch uses the vars scheduled after it, so their memory goes
        // now rather than when the whole batch is done. The last segment's are
        // dropped with the hold itself.
        if (rid && plan.batch_hold) {
            if (on_worker) deferred.release(rid - 1);
            else {
                const auto& rel = plan.release_after[rid - 1];
                if (!rel.empty()) {
                    if (PREDICT_BRANCH_NOT_TAKEN((bool)kept_state)) {
                        for (int index : rel) {
                            release_kept_storage(plan.all_vars[index], kept_state->released, kept_state->pinned, kept_state->waiting);
                            plan.batch_hold->release_index(index);
                        }
                    } else {
                        plan.batch_hold->release_indices(rel);
                    }
                }
            }
        }
        // Every input a segment took over has been released by now.
        if (PREDICT_BRANCH_NOT_TAKEN(reuse_dying_inputs == 2) && !reused_inputs.empty()) {
            if (on_worker) {
                // Keep graph_mutation_mutex() held across deferred.apply() and
                // the diagnostic assertion: nodes freed by `deferred.apply()`
                // remain alive in this worker's thread-local free buffer, while
                // holding the lock prevents another thread from freeing and
                // deleting a reused input before `v->mem_ptr` is inspected.
                std::lock_guard<GraphMutationMutex> graph(graph_mutation_mutex());
                deferred.apply();
                for (Var* v : reused_inputs)
                    ASSERT(!v->mem_ptr) << "an output took over" << v << "whose memory stayed";
            } else {
                for (Var* v : reused_inputs)
                    ASSERT(!v->mem_ptr) << "an output took over" << v << "whose memory stayed";
            }
        }
        reused_inputs.clear();
        // One trace record per launched operator; see step_trace.h.
        StepTraceOpScope trace_op;
        int root = queue[rid];
        Op* op = ops[root];
        bool is_fused_op = false;
        const CachedSegmentWire* seg_wire = nullptr;
        int seg_ll = 0, seg_rr = 0;
        bool direct_precompiled_single = false;
        if (PREDICT_BRANCH_NOT_TAKEN(V_ON(1))) prepared_jit_key.clear();
        try {
        if (op->type() != OpType::other) {
            int ll = (rid<queue.size()-1)?range[queue.size()-rid-2]:0, rr = range[queue.size()-rid-1];
            seg_ll = ll;
            seg_rr = rr;
            root = fuse_ops[rr-1];
#if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
            if (rr - ll == 1) {
                Op* sop = ops[fuse_ops[ll]];
                const auto spl = sop->graph_placement();
                const auto sreq = spl.explicit_backend ? spl.device.backend : execution_target_backend();
                const auto sexec = sop->execution_backend_for(sreq);
                if (sreq == sexec && can_precompiled_direct_dispatch_in_plan(sop, sexec)) {
                    op = sop;
                    is_fused_op = false;
                    direct_precompiled_single = true;
                }
            }
#endif
            if (!direct_precompiled_single) {
            bool use_wire = false;
            if (plan.cached_plan && rid < plan.cached_plan->seg_wires.size()) {
                const auto& cand_wire = plan.cached_plan->seg_wires[rid];
                bool single_contig = false;
                if (rr - ll == 1) {
                    Op* sop = ops[fuse_ops[ll]];
                    if (sop->is_op(op_ids::contiguous())) {
                        const auto cb = sop->execution_backend();
                        if (cb == BackendId::Cpu) {
                            single_contig = true;
                        } else if (cb == BackendId::Cuda) {
                            const auto* contig = static_cast<ContiguousOp*>(sop);
                            if (contig->can_native_cuda_run()
                                    || contig->cuda_copy_width > 1 || contig->cuda_transpose_axis >= 0)
                                single_contig = true;
                        }
                    }
                }
                if (!single_contig && fused_op.load_from_wire(plan, cand_wire)) {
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
        }
        // A kept graph run again: an in-graph constant has already moved its
        // data into its output (ArrayOp::run), so there is nothing to run --
        // and a host-side constant would otherwise go through the host path,
        // migration and all, which a device recording cannot contain.
        if (keep_graph && constants_already_placed(op, is_fused_op, fused_op)) {
            for (Var* var : op->outputs()) rematerialization_mark_kept(var);
            if (is_fused_op) {
                fused_outputs_buf.clear();
                for (Var* var : op->outputs()) fused_outputs_buf.push_back(var);
                finish_fused_outputs(fused_outputs_buf.begin(), fused_outputs_buf.size());
            } else finish_unfused(op, outputs_bk);
            continue;
        }
        // `requested_backend()` and `execution_backend()`, from one read of
        // the placement: each would walk it again, and so would every lookup
        // of the implementation below.
        const auto placement = op->graph_placement();
        const auto requested_backend = placement.explicit_backend
            ? placement.device.backend : execution_target_backend();
        const auto execution_backend = op->execution_backend_for(requested_backend);
        const bool storage_view = !is_fused_op && op->is_storage_view();
        int execution_device = 0;
        #ifdef HAS_ACCELERATOR
        if (requested_backend != BackendId::Cpu) {
            int dev = op_target_device(op);
            if (dev >= 0) {
                if (dev != current_device()) set_current_device(dev);
                execution_device = dev;
                if (dev < 64) touched_devices |= 1ull << dev;
            }
        }
        #endif
        #if !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
        // Fast path for resident storage views (clone/reshape/transpose):
        // performs no compute, transfer, or driver call, so run before paying
        // for the 5 TLS RAII scopes when source already shares the active allocator.
        if (storage_view && !save_mem && !keep_graph && !trace_py_var
                && !profile_memory_enable && !graph_capture_recording
                && !capture_op_stacks.load(std::memory_order_relaxed)
                && requested_backend == execution_backend
                && op->_inputs.size() == 1 && op->_outputs.size() == 1) {
            Var* source = op->input(0);
            Var* view = op->output(0);
            const bool device_storage = execution_backend != BackendId::Cpu;
            if (view->share_src == source && source->mem_ptr && allocator
                    && source->allocator == allocator
                    && allocator->is_cuda() == device_storage
                    && (!device_storage || allocator->device() == execution_device)) {
                trace_op.named(op, false,
                               requested_backend == BackendId::Cpu ? -1 : execution_device);
                CHECK(view->alloc(allocator)) << "Unable to allocate memory for" << view;
                trace_op.allocated();
                exe.last_is_cuda = device_storage;
                if (on_worker) {
                    deferred.finish(op);
                    deferred.step();
                } else {
                    finish_unfused(op, outputs_bk);
                }
                continue;
            }
        }
        #endif
        ExecutionBackendScope operation_backend_scope(requested_backend);
        TensorPlacementScope placement_scope(placement);
        Float32PrecisionScope precision_scope(op->float32_precision);
        LaunchOriginScope origin_scope(op->launch_origin);
        MemoryHistoryOpScope memory_stack_scope(is_fused_op ? ops[root] : op);
        trace_op.named(op, is_fused_op,
                       requested_backend == BackendId::Cpu ? -1 : execution_device);
        bool cast_cse_skip_launch = false;
        Op* cast_cse_single_op = nullptr;
        UnaryOp* cast_cse_record_uop = nullptr;
        const bool need_launch_record = execution_backend != BackendId::Cpu
            || requested_backend != BackendId::Cpu
            || op->flag(OpFlags::_manual_device);
        LaunchRecord launch(LaunchRecord::uninitialized);
        if (need_launch_record) {
            launch.origin = op->launch_origin;
            if (is_fused_op) {
                launch.op_id = 0;
                std::memcpy(launch.name, "fused_op", 9);
                const size_t fcount = fused_op.ops.size();
                launch.fused_count = fcount;
                const size_t fcap = fcount < 8 ? fcount : 8;
                for (size_t member = 0; member < fcap; ++member)
                    launch.fused_ids[member] = fused_op.ops[member]->type_id();
            } else {
                launch.op_id = op->type_id();
                launch.fused_count = 0;
                const char* oname = op->name();
                size_t nlen = 0;
                while (nlen < sizeof(launch.name) - 1 && oname[nlen]) ++nlen;
                std::memcpy(launch.name, oname, nlen);
                launch.name[nlen] = '\0';
            }
        }
        LaunchOperationScope launch_scope(need_launch_record ? &launch : nullptr);
        Device allocation_target{execution_backend, execution_device};
        #ifdef HAS_ACCELERATOR
        // A genuine accelerator fallback may execute a CPU kernel against
        // managed storage. Explicit CPU graphs instead always own host memory.
        if (execution_backend == BackendId::Cpu && requested_backend != BackendId::Cpu
                && use_cuda_managed_allocator)
            allocation_target.backend = requested_backend;
        #endif
        allocator = get_allocator(allocation_target, false);
        // The accelerator workspace and tensors use the same pool. Only the
        // CPU can choose a separate temporary allocator.
        temp_allocator = allocation_target.backend == BackendId::Cpu
            ? get_allocator(allocation_target, true) : allocator;
        exe.allocator = allocator;
        exe.temp_allocator = temp_allocator;
        if (save_mem) {
            TraversalEpoch swap_epoch("Executor::swap");
            swap_timestamp = swap_epoch.stamp;
            for (auto* var : op->inputs()) {
                swap_epoch.mark(var);
            }
            for (auto* var : op->inputs()) {
                check_and_swap_out(var, allocator);
            }
            for (auto* var : op->outputs()) {
                alloc_with_swap(var, output_allocator(var, allocator), true);
                swap_epoch.mark(var);
            }
        } else {
            // Only where a fused op is one generated kernel, each element read
            // before it is written (`reads_before_writing`). A backend without
            // generated device kernels (ACL) runs the group as a sequence of
            // library calls, and a later one may still read the input the
            // output has taken over.
            bool reuse = reuse_dying_inputs && is_fused_op && keep_graph != 1 && plan.batch_hold
                && has_reuse_candidate(fused_op)
                && (requested_backend == BackendId::Cpu
                    || backend_ops(requested_backend).execution.supports_generated_device_kernels);
            bool stream = stream_dying_inputs && is_fused_op && keep_graph != 1 && plan.batch_hold
                && requested_backend == BackendId::Cuda && has_stream_candidate(fused_op);
            // These read liveness: on the worker, only with the queue applied
            // under the lock. When the Python thread has it, the segment goes
            // without them rather than wait -- unless the output that would
            // then be allocated afresh is a quarter of
            // `async_release_lag_bytes` or more. A Qwen3-0.6B prefill
            // otherwise peaked 24 MiB higher; waiting for every reuse instead
            // (or a smaller lag) slowed a batch-1 ResNet-50 step 2.29 ->
            // 2.42 ms, whose largest activation is 1.6 MB.
            {
                std::unique_lock<GraphMutationMutex> reuse_lock(graph_mutation_mutex(), std::defer_lock);
                if (on_worker && (reuse || stream)) {
                    bool holding = deferred.try_apply_and_hold(reuse_lock);
                    if (!holding && reuse
                            && largest_reuse_candidate(fused_op) * 4 >= async_release_lag_bytes) {
                        reuse_lock.lock();
                        deferred.apply();
                        holding = true;
                    }
                    if (!holding) reuse = stream = false;
                }
                if (reuse || stream) {
                    if (!fused_op.indices_valid) fused_op.ensure_indices();
                    reuse_scratch.mark_last_used(fused_op, plan.release_after[rid], plan.all_vars);
                    // What running the segment would flag anyway (see below), so
                    // that `_needed_by_backward` is final when it is read.
                    propergate_needed_flags(fused_op);
                    const std::unordered_set<Var*>* pinned_ptr = kept_state ? &kept_state->pinned : nullptr;
                    if (stream) fused_op.streamed_inputs = dying_stream_mask(fused_op, pinned_ptr, reuse_scratch);
                    if (reuse) reuse_dying_inputs_of(fused_op, pinned_ptr, allocator, reused_inputs, reuse_scratch);
                }
            }
            // Safe batch-local CSE for duplicate read-only UnaryOp(cast) intermediates:
            // eliminates redundant full-tensor casts (e.g. LoRA Q/K/V/gate/up bf16->fp32)
            // only when outputs have no Python holder and exclusively read-only consumers.
            bool cast_cse_handled_alloc = false;
            if (!on_worker && !storage_view && !graph_capture_recording
                    && !profile_memory_enable && !trace_py_var && !V_ON(1)
                    && execution_backend != BackendId::Cpu
                    && requested_backend == execution_backend
                    && (is_fused_op || op->type() == OpType::element)) {
                UnaryOp* first_cast = nullptr;
                bool all_same_cast = true;
                size_t cast_cnt = 0;
                if (is_fused_op && !fused_op.ops.empty()) {
                    cast_cnt = fused_op.ops.size();
                    for (Op* sub : fused_op.ops) {
                        if (sub->type_id() != op_ids::unary()) { all_same_cast = false; break; }
                        auto* u = static_cast<UnaryOp*>(sub);
                        if (u->ns != ns_cast || u->layout_value || !u->x || !u->y
                                || !u->x->mem_ptr || !u->x->is_contiguous()
                                || u->y->mem_ptr || u->y->share_src
                                || !is_cast_cse_safe_var(u->y)) {
                            all_same_cast = false; break;
                        }
                        if (!first_cast) first_cast = u;
                        else if (u->x != first_cast->x || u->y->dtype() != first_cast->y->dtype()
                                || u->y->shape != first_cast->y->shape) {
                            all_same_cast = false; break;
                        }
                    }
                    if (all_same_cast && first_cast && op->outputs().size() != cast_cnt)
                        all_same_cast = false;
                } else if (!is_fused_op && op->type_id() == op_ids::unary()) {
                    auto* u = static_cast<UnaryOp*>(op);
                    if (u->ns == ns_cast && !u->layout_value && u->x && u->y
                            && u->x->mem_ptr && u->x->is_contiguous()
                            && !u->y->mem_ptr && !u->y->share_src
                            && is_cast_cse_safe_var(u->y)) {
                        first_cast = u;
                        cast_cnt = 1;
                    } else {
                        all_same_cast = false;
                    }
                } else {
                    all_same_cast = false;
                }
                if (all_same_cast && first_cast) {
                    Allocator* dst_alloc = output_allocator(first_cast->y, allocator);
                    Var* hit_out = nullptr;
                    for (int ci = 0; ci < cast_cse_n; ++ci) {
                        auto& e = cast_cse_table[ci];
                        if (e.src == first_cast->x
                                && e.src_ptr == first_cast->x->mem_ptr
                                && e.src_alloc == first_cast->x->allocation
                                && e.dst_dtype == first_cast->y->dtype()
                                && e.out && e.out->mem_ptr == e.out_ptr
                                && e.out->allocation == e.out_alloc
                                && e.out_allocator == dst_alloc
                                && e.out->holder == nullptr
                                && e.out->shape == first_cast->y->shape
                                && e.out->dtype() == first_cast->y->dtype()) {
                            hit_out = e.out;
                            break;
                        }
                    }
                    if (hit_out) {
                        for (auto* var : op->outputs()) {
                            auto old_tok = var->peek_storage_version();
                            var->share_with(hit_out);
                            rebase_cast_cse_saved_versions(var, old_tok);
                            CHECK(var->alloc(dst_alloc))
                                << "Unable to allocate shared cast CSE memory for" << var;
                        }
                        cast_cse_handled_alloc = true;
                        cast_cse_skip_launch = true;
                    } else if (cast_cnt >= 2) {
                        Var* y0 = first_cast->y;
                        CHECK(y0->alloc(dst_alloc))
                            << "Unable to allocate memory for" << y0;
                        for (auto* var : op->outputs()) {
                            if (var == y0) continue;
                            auto old_tok = var->peek_storage_version();
                            var->share_with(y0);
                            rebase_cast_cse_saved_versions(var, old_tok);
                            CHECK(var->alloc(dst_alloc))
                                << "Unable to allocate shared cast CSE memory for" << var;
                        }
                        cast_cse_handled_alloc = true;
                        cast_cse_single_op = first_cast;
                        cast_cse_record_uop = first_cast;
                    } else {
                        cast_cse_record_uop = first_cast;
                    }
                }
            }
            if (!cast_cse_handled_alloc) {
                for (auto* var : op->outputs()) {
                    // the return value used to be discarded: a CPU OOM reached the
                    // generated kernel as a null pointer and crashed there
                    // Kept constants are initialized during warmup and skipped by
                    // recording. Earlier graphs may overwrite any shared scratch
                    // address, including a fused scalar gradient seed.
                    auto* output_alloc = keep_graph && var->input() && var->input()->is_op(op_ids::array())
                        ? get_regular_allocator(allocation_target, false) : allocator;
                    CHECK(var->alloc(output_allocator(var, output_alloc)))
                        << "Unable to allocate memory for" << var;
                }
            }
        }
        if (PREDICT_BRANCH_NOT_TAKEN(profile_memory_enable))
            memory_profiler.check();
        trace_op.allocated();
        LOGvvv << "Run" << op << "inputs:" << op->inputs() << "outputs:" << op->outputs();
        #if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
        PrecompiledDesc precompiled_in_plan;
        bool use_precompiled_in_plan = false;
        #ifdef IS_CUDA
        if (!storage_view && !cast_cse_skip_launch && execution_backend == BackendId::Cuda
                && cuda_precompiled_math_strict()
                && !V_ON(1) && !trace_py_var && !profiler_enable) {
            if (!is_fused_op || (fused_op.ops.size() == 1 && fused_op.streamed_inputs == 0)) {
                Op* single_cand = is_fused_op ? fused_op.ops[0] : op;
                if (single_cand
                        && !single_cand->flag(OpFlags::_has_gopt)
                        && !single_cand->flag(OpFlags::_no_input_storage)
                        && !single_cand->flag(OpFlags::_manual_device)
                        && !single_cand->flag(OpFlags::_must_stay_pending)
                        && match_precompiled_single_op(single_cand, precompiled_in_plan)
                        && precompiled_in_plan.n > 0
                        && precompiled_in_plan.a && precompiled_in_plan.out
                        && precompiled_in_plan.out->mem_ptr && precompiled_in_plan.out->allocator
                        && precompiled_in_plan.out->allocator->is_cuda()
                        && precompiled_in_plan.out->allocator->device() == execution_device
                        && !precompiled_in_plan.out->flag(VarFlags::_host_resident)
                        && precompiled_in_plan.out->storage_offset_bytes == 0
                        && precompiled_loop_options_ok(precompiled_in_plan.out->loop_options
                            ? &precompiled_in_plan.out->loop_options.data() : nullptr)) {
                    bool inputs_ok = true;
                    for (Var* iv : {precompiled_in_plan.a, precompiled_in_plan.b, precompiled_in_plan.c}) {
                        if (!iv) continue;
                        if (!iv->mem_ptr || !iv->allocator || !iv->allocator->is_cuda()
                                || iv->allocator->device() != execution_device
                                || iv->flag(VarFlags::_host_resident)
                                || iv->storage_offset_bytes != 0
                                || iv->mem_ptr == precompiled_in_plan.out->mem_ptr
                                || iv->same_backing_storage(precompiled_in_plan.out)) {
                            inputs_ok = false;
                            break;
                        }
                    }
                    if (inputs_ok)
                        use_precompiled_in_plan = true;
                }
            } else if (is_fused_op && fused_op.ops.size() == 2) {
                if (match_precompiled_cast_reduce_cuda_op(fused_op, precompiled_in_plan)
                        && precompiled_in_plan.a && precompiled_in_plan.out
                        && precompiled_in_plan.a->mem_ptr && precompiled_in_plan.out->mem_ptr
                        && !precompiled_in_plan.out->flag(VarFlags::_host_resident)
                        && precompiled_in_plan.a->storage_offset_bytes == 0
                        && precompiled_in_plan.out->storage_offset_bytes == 0
                        && precompiled_in_plan.a->mem_ptr != precompiled_in_plan.out->mem_ptr) {
                    use_precompiled_in_plan = true;
                }
            }
        }
        #endif
        #ifdef IS_ROCM
        if (!storage_view && execution_backend == BackendId::Rocm
                && !V_ON(1) && !trace_py_var && !profiler_enable && !profile_memory_enable
                && !step_trace_active() && !check_graph && !save_mem
                && (!is_fused_op || (fused_op.ops.size() == 1 && fused_op.streamed_inputs == 0
                    && precompiled_loop_options_ok(fused_op.loop_options)))) {
            Op* single = is_fused_op ? fused_op.ops[0] : op;
            if (match_precompiled_single_rocm_op(single, precompiled_in_plan)) {
                auto& d = precompiled_in_plan;
                use_precompiled_in_plan = d.out->mem_ptr && d.out->allocator
                    && d.out->allocator->is_cuda() && d.out->allocator->device() == execution_device;
                for (Var* v : {d.a, d.b, d.c}) {
                    if (!v) continue;
                    if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
                            || v->allocator->device() != execution_device
                            || v->same_backing_storage(d.out) || v->mem_ptr == d.out->mem_ptr)
                        use_precompiled_in_plan = false;
                }
            }
        }
        #endif
        if (direct_precompiled_single && !use_precompiled_in_plan
                && !storage_view && !cast_cse_skip_launch) {
            op = load_fused_op(fused_op, fuse_ops, ops, seg_ll, seg_rr, tt);
            is_fused_op = (op == &fused_op);
        }
        #else
        (void)seg_ll; (void)seg_rr; (void)direct_precompiled_single;
        #endif
        bool use_cached_fused_kernel = false;
        bool should_store_fused_kernel = false;
        bool use_cached_code_op = false;
        bool should_store_prepared_code = false;
        CodeOp* fast_code_op = nullptr;
        jit_op_entry_t fast_code_entry = nullptr;
        PreparedCodeKey prepared_code_key;
        uint64_t prepared_code_hash = 0;
        const bool uniform_placement = !explicit_tensor_placement_made.load(std::memory_order_relaxed);
        const bool fast_key_allowed = !storage_view && !cast_cse_skip_launch && !cast_cse_single_op
        #if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
            && !use_precompiled_in_plan
        #endif
            && !V_ON(1) && !profiler_enable && trace_py_var < 2;
        if (fast_key_allowed && is_fused_op && exec_plan_cache_enable.load(std::memory_order_relaxed)) {
            if (fused_op.try_resolve_cached_kernel(
                    execution_backend, uniform_placement, requested_backend,
                    plan.cached_plan.get(), rid, seg_wire)) {
                use_cached_fused_kernel = true;
            } else {
                should_store_fused_kernel = true;
                if (seg_wire && !fused_op.edges_valid) {
                    fused_op.edges = seg_wire->edges_plan;
                    fused_op.edges_valid = true;
                }
                if (!fused_op.indices_valid) fused_op.ensure_indices();
            }
        } else if (is_fused_op && seg_wire) {
            if (!fused_op.edges_valid) {
                fused_op.edges = seg_wire->edges_plan;
                fused_op.edges_valid = true;
            }
            if (!fused_op.indices_valid) fused_op.ensure_indices();
        } else if (fast_key_allowed && !is_fused_op && jit_tier_mode() != 0
                && exec_plan_cache_enable.load(std::memory_order_relaxed)
                && op->is_op(op_ids::code())) {
            CodeOp* cand = static_cast<CodeOp*>(op);
            if (cand->cached_entry_matches(execution_backend)) {
                fast_code_op = cand;
                fast_code_entry = cand->cached_jit_entry;
                use_cached_code_op = true;
                exec_plan_cache_note_code_fast_skip();
            } else if (try_build_prepared_code_key(
                    cand, execution_backend, requested_backend, prepared_code_key)) {
                prepared_code_hash = prepared_code_key.hash();
                PreparedCodeVal hit;
                if (PreparedCodeEntryCache::instance().lookup(
                        prepared_code_key, prepared_code_hash, hit)) {
                    cand->nvrtc_code_kernel = hit.nvrtc_kernel;
                    fast_code_op = cand;
                    fast_code_entry = hit.entry;
                    use_cached_code_op = true;
                    exec_plan_cache_note_code_fast_skip();
                } else {
                    fast_code_op = cand;
                    should_store_prepared_code = true;
                }
            }
        }
        if (storage_view || cast_cse_skip_launch
        #if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
                || use_precompiled_in_plan
        #endif
                || use_cached_fused_kernel || use_cached_code_op
           )
            jkl.clear();
        else if (cast_cse_single_op)
            cast_cse_single_op->prepare_execution_on(jkl, execution_backend);
        else
            op->prepare_execution_on(jkl, execution_backend);
        if (PREDICT_BRANCH_NOT_TAKEN(V_ON(1)))
            prepared_jit_key.assign(jkl.to_cstring(), jkl.size);
        bool is_cuda = execution_backend != BackendId::Cpu;
        if (PREDICT_BRANCH_NOT_TAKEN(graph_capture_recording) && !is_cuda
                && !graph_capture_launches_nothing(op))
            graph_capture_refuse(string("a host kernel ran inside the recording: ") + op->name());
        // Array staging and explicit transfers are not CPU implementations of
        // a requested accelerator computation. Reject a real fallback before
        // moving its inputs or executing any CPU kernel.
        if (requested_backend != BackendId::Cpu && !is_cuda && !op->flag(OpFlags::_manual_device)
                && op->type_id() != op_ids::array()) {
            check_backend_fallback(op->name_ex(), requested_backend, BackendId::Cpu,
                "operator has no accelerator execution path for this invocation");
        }
        #ifdef HAS_ACCELERATOR
        if (!is_cuda) {
            // Accelerator-only non-JIT ops (e.g. fast_layer_norm, fast_rms_norm,
            // fast_softmax) have _cuda set and _cpu clear. Rejecting them here on
            // the cold CPU branch avoids migrating inputs to host memory and
            // launching device kernels on CPU pointers with zero CUDA hot-path cost.
            if (PREDICT_BRANCH_NOT_TAKEN(op->flag(OpFlags::_cuda) && !op->flag(OpFlags::_cpu)
                    && !op->flag(OpFlags::_manual_device) && op->type_id() != op_ids::array())) {
                USER_ERROR << "Accelerator-only operator" << op->name()
                           << "cannot run when accelerator execution is disabled";
            }
            if (exe.last_is_cuda && host_op_reads_device_memory(op)) {
                // if prev op in gpu and this op in cpu
                //  cuda sync -- on every device that has been launched on,
                //  not only the one that happens to be current
                const uint64 sync_epoch = sfrl_advance_stream_epoch();
                {
                    DeviceWaitScope wait;
                    sync_devices(touched_devices);
                }
                release_sfrl_user_stream_blocks_for_mask(touched_devices, sync_epoch);
                sync_times++;
            }
            for (auto& edge : op->_inputs) {
                if (op->flag(OpFlags::_no_input_storage)) break;
                // A control edge orders two ops and carries no data: what it
                // comes from may have no memory of its own (fused away).
                if (edge.is_control()) continue;
                Var* v = edge.node->var();
                // An input with no allocator has no memory to read, and the
                // launch below would dereference the null one -- a segfault
                // inside the kernel, with nothing naming the var. It happens:
                // a source op's outputs are not marked `_needed_by_backward`
                // (op.cc treats an input-less op as recomputable), so their
                // memory is released once nothing is pending, and a second
                // backward over a retained graph asks for them again after
                // `release_inputs` has removed the producer that could have
                // rebuilt them.
                check_input_is_backed(v, op);
                if (v->allocator->is_cuda() && !op->flag(OpFlags::_manual_device))
                    migrate_to_cpu(v, allocator);
            }
            if (!use_cuda_managed_allocator) {
                for (auto* var : op->outputs()) 
                    if (var->allocator->is_cuda())
                        migrate_to_cpu(var, allocator);
            }
        } else {
            const bool alloc_is_cuda = allocator && allocator->is_cuda();
            const int alloc_dev = alloc_is_cuda ? allocator->device() : -1;
            const bool alloc_matches_dev = alloc_is_cuda
                && (execution_device < 0 || alloc_dev < 0
                    || alloc_dev == execution_device);
            if (!op->flag(OpFlags::_no_input_storage)) {
                const bool manual_dev = op->flag(OpFlags::_manual_device);
                for (auto& edge : op->_inputs) {
                    if (edge.is_control()) continue;  // a control edge
                    Var* v = edge.node->var();
                    check_input_is_backed(v, op);
                    if (alloc_matches_dev && v->allocator == allocator) continue;
                    // device_copy deliberately accepts a host-resident input and
                    // owns its H2D transfer. Migrating it here first would mutate
                    // the source of x.cpu().cuda(), violating copy semantics.
                    if (v->allocator && !v->allocator->is_cuda() && !manual_dev)
                        migrate_to_gpu(v, var_allocator(v, allocator));
                    else if (v->allocator && v->allocator->is_cuda() && !manual_dev
                            && execution_device >= 0 && v->allocator->device() >= 0
                            && v->allocator->device() != execution_device)
                        USER_ERROR << "Input tensor resides on accelerator device"
                            << v->allocator->device() << "but op" << op->name()
                            << "is executing on device" << execution_device;
                }
            }
            for (Var* v : op->outputs()) {
                if (alloc_is_cuda && v->allocator == allocator) continue;
                if (!v->allocator->is_cuda() && !v->flag(VarFlags::_host_resident))
                    migrate_to_gpu(v, var_allocator(v, allocator));
            }
        }
        #endif
        #ifdef NODE_MEMCHECK
        // a zero-sized var legitimately has no memory (see the size==0 branch
        // in the raw allocators), so only non-empty vars must be backed
        if (is_fused_op) {
            for (auto& vi : fused_op.vars)
                if (vi.type == 0)
                    ASSERT(vi.var->mem_ptr || vi.var->size == 0) << vi.var;
        } else if (!op->flag(OpFlags::_no_input_storage)) {
            for (auto& edge : op->_inputs)
                if (!edge.is_control())
                    ASSERT(edge.node->var()->mem_ptr || edge.node->var()->size == 0)
                        << edge.node->var();
        }
        #endif
        exe.last_is_cuda = is_cuda;
        // _JT_SEH_START2;
        // A storage view shares its allocation above. Transfers, if needed,
        // keep the operation's attribution, but the view itself has no kernel.
        if (!storage_view && !cast_cse_skip_launch) {
            BackendStream compute_stream{};
            #ifdef HAS_ACCELERATOR
            if (is_cuda && PREDICT_BRANCH_NOT_TAKEN(backend_compute_stream_needs_recovery())) {
                backend_compute_stream_acquire();
            }
            #endif
            #ifdef IS_CUDA
            bool need_legacy_ptds_relay = false;
            if (is_cuda && execution_backend == BackendId::Cuda
                    && PREDICT_BRANCH_NOT_TAKEN(backend_compute_stream_has_active_user_stream())) {
                bool is_nvrtc = (use_cached_fused_kernel && fused_op.context
                                    && fused_op.context->entry == &nvrtc_fused_entry)
                             || (use_cached_code_op && fast_code_entry == &nvrtc_code_op_entry);
                bool precompiled_ok = false;
                #if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
                precompiled_ok = use_precompiled_in_plan;
                #endif
                if (!precompiled_ok && !op_uses_active_cuda_stream(op, is_fused_op, is_nvrtc))
                    need_legacy_ptds_relay = true;
            }
            LegacyPerThreadStreamRelayScope legacy_ptds_scope(
                need_legacy_ptds_relay ? execution_device : -1);
            #endif
            if (is_cuda) {
                compute_stream = backend_stream({execution_backend, execution_device}, BackendStreamKind::Compute);
                record_active_launch(compute_stream);
            } else
                int_division_by_zero.store(0, std::memory_order_relaxed);
            OptionalLaunchErrorScope launch_error_scope(
                is_cuda, {execution_backend, execution_device});
            #if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
            if (use_precompiled_in_plan) {
                #ifdef IS_ROCM
                if (execution_backend == BackendId::Rocm)
                    launch_precompiled_single_rocm_op(precompiled_in_plan, compute_stream);
                #endif
                #ifdef IS_CUDA
                if (execution_backend == BackendId::Cuda) {
                    launch_precompiled_single_cuda_op(precompiled_in_plan);
                    g_precompiled_in_plan_dispatch_count.fetch_add(1, std::memory_order_relaxed);
                }
                #endif
            } else
            #endif
            if (use_cached_fused_kernel) {
                fused_op.context->entry(&fused_op);
            } else if (use_cached_code_op) {
                fast_code_entry(op);
            } else if (cast_cse_single_op) {
                cast_cse_single_op->execute_prepared_on(jkl, execution_backend);
            } else {
                string prepared_code_jit_key;
                if (should_store_prepared_code && !jkl.empty()) {
                    prepared_code_jit_key.assign(jkl.to_cstring(), (size_t)jkl.size);
                }
                op->execute_prepared_on(jkl, execution_backend);
                if (should_store_fused_kernel) {
                    fused_op.store_resolved_kernel(
                        execution_backend, uniform_placement, requested_backend,
                        plan.cached_plan.get(), rid, seg_wire);
                } else if (should_store_prepared_code && fast_code_op && !prepared_code_jit_key.empty()) {
                    jit_op_entry_t resolved_entry = nullptr;
                    if (jit_ops.find_copy(
                                prepared_code_jit_key.data(), prepared_code_jit_key.size(),
                                resolved_entry)
                            && resolved_entry) {
                        const void* resolved_nvrtc = nullptr;
#if defined(IS_CUDA) && !defined(IS_COREX)
                        if (execution_backend == BackendId::Cuda
                                && resolved_entry == &nvrtc_code_op_entry) {
                            resolved_nvrtc = nvrtc_find_code_kernel(
                                prepared_code_jit_key.data(), prepared_code_jit_key.size());
                        }
#endif
                        if (resolved_entry != &nvrtc_code_op_entry || resolved_nvrtc != nullptr) {
                            PreparedCodeEntryCache::instance().store(
                                prepared_code_key, prepared_code_hash,
                                PreparedCodeVal{resolved_entry, resolved_nvrtc});
                        }
                    }
                }
            }
            #ifdef IS_CUDA
            legacy_ptds_scope.finish();
            #endif
            // An integer `//`, `%` or fmod by zero in a host kernel (see
            // type/floor_divide_compute.h) must surface at that operation.
            if (!is_cuda && PREDICT_BRANCH_NOT_TAKEN(
                    int_division_by_zero.exchange(0, std::memory_order_relaxed)))
                throw std::runtime_error("ZeroDivisionError: integer division or modulo by zero");
        }
        // _JT_SEH_END2;
        #ifdef HAS_ACCELERATOR
        // migrate to gpu
        if (PREDICT_BRANCH_NOT_TAKEN((!is_cuda && requested_backend != BackendId::Cpu && !use_cuda_managed_allocator))) {
            for (Var* v : op->outputs()) {
                if (v->flag(VarFlags::_host_resident)) continue;
                migrate_to_gpu(v, var_allocator(v, get_allocator({requested_backend, execution_device}, false)));
            }
        }
        #endif
        // record trace data
        if (PREDICT_BRANCH_NOT_TAKEN(trace_py_var>=2)) {
            trace_data.record_execution(op, is_fused_op, jkl);
            #ifdef HAS_ACCELERATOR
            if (runtime_use_cuda())
                backend_synchronize({accelerator_backend_id(), current_device()});
            #endif
        }
        #ifdef JT_CHECK_NAN
        for (Var* var : op->outputs())
            check_nan(var, op);
        #endif
        #ifdef JT_SYNC
        #ifdef HAS_ACCELERATOR
        backend_synchronize({accelerator_backend_id(), current_device()});
        #endif
        #endif
        if (!on_worker && !cast_cse_skip_launch) {
            cast_cse_invalidate_for_op(cast_cse_table, cast_cse_n, op, is_fused_op, fused_op);
            if (cast_cse_record_uop && cast_cse_record_uop->x && cast_cse_record_uop->y) {
                cast_cse_record(cast_cse_table, cast_cse_n, cast_cse_record_uop->x, cast_cse_record_uop->y);
            }
        }
                LOGvvv << "Finished Op(" >> op->name() << rid >> 
            "/" >> queue.size() >> ") output:" << op->outputs();
        // A batch is never kept on the worker (`may_run_async`).
        if (on_worker) {
            if (is_fused_op) deferred.finish(fused_op);
            else deferred.finish(op);
            deferred.step();
            continue;
        }
        if (is_fused_op) {
            propergate_needed_flags(fused_op);
            if (keep_graph) {
                // An inlined intermediate is still part of the kept graph.
                // In particular ternary marks its bool condition as saved for
                // backward. Without _kept, an input copy's saved-reader barrier
                // materializes/finishes that condition from the PREVIOUS input,
                // turning every later replay into a stale conditional branch.
                for (Op* member : fused_op.ops)
                    for (Var* var : member->outputs()) rematerialization_mark_kept(var);
            }
            fused_outputs_buf.clear();
            for (Var* var : op->outputs()) fused_outputs_buf.push_back(var);
            finish_fused_outputs(fused_outputs_buf.begin(), fused_outputs_buf.size());
            continue;
        }
        // Leave everything alive and re-runnable; see the `keep_graph` flag
        // and the `_kept` bit it sets, which is what makes a kept graph
        // survive a batch that runs without the flag.
        if (keep_graph)
            for (Var* var : op->outputs()) rematerialization_mark_kept(var);
        finish_unfused(op, outputs_bk);
        } catch (const std::exception& e) {
            // Never with red_color: that mode throws its own "memory is
            // overflow" error whenever an allocator holds 95% of a device,
            // and that error would replace the one this op failed with.
            if (V_ON(1)) display_memory_info(__FILELINE__, false, false);
            for (Var* v : op->outputs())
                v->set_flag(VarFlags::_execution_failed);
            // The rest of the batch never ran; keep its pending liveness
            // from outliving the failure (see `mark_failed_batch`).
            mark_failed_batch(plan);
            // do_prepare may itself be the throwing operation. Preserve its
            // first exception and whatever key it produced instead of running
            // the failing, potentially stateful preparation a second time.
            string jit_src_path;
            if (V_ON(1)) {
                if (prepared_jit_key.empty()) prepared_jit_key = jkl.to_string();
                if (prepared_jit_key.size()) {
                    auto candidate = Op::get_filename_from_jit_key(
                        prepared_jit_key, ".cc");
                    if (jit_compiler::file_exist(candidate)) jit_src_path = candidate;
                }
            }
            check_op_async_error(op, is_fused_op, e, jit_src_path);
        }
    }
    if (on_worker) {
        loop_unlocked.reset();
        deferred.apply();
    }
    // The last segment's vars are otherwise released with the hold, which
    // frees nothing for a kept var: its node is still alive.
    if (kept_state && queue.size())
        for (int index : plan.release_after[queue.size() - 1])
            release_kept_storage(plan.all_vars[index], kept_state->released, kept_state->pinned, kept_state->waiting);
    // == phase 7: finish the batch ==
    LOGvv << "All" << plan.op_num << "ops finished, return vars:" << vars;
    // a zero-sized var has no memory to point at (see the size==0 branch in
    // the raw allocators), which is not the same as an unallocated var.
    //
    // The last clause is "nobody needs this any more, so its memory was
    // allowed to go" -- which another thread can make true mid-batch by
    // rebinding the holder this var was reached through.
    //
    // It used to be spelled as a count: `backward.count() <= batch_hold_per_var`,
    // subtracting `run_sync`'s own hold so that the clause could still fire.
    // That is an approximation, because a var carries backward liveness from
    // its consumers as well as from its holders, so the subtraction does not
    // always reach zero -- and a 1-in-20 failure survived it (KI-EXEC-005).
    // The question phase 7 is actually asking is whether *this batch* saw the
    // storage go, which is a fact about an event; `batch_released_vars`
    // records the event, at the one place that can (`free_var_mem`), and only
    // while a batch is running. The count stays as well: it is the cheaper
    // test and it covers the case where the release happened before the batch
    // began.
    const int held = plan.batch_hold_per_var;
    for (Var* v : vars)
        ASSERT(v->mem_ptr || v->size == 0 || v->flag(VarFlags::_is_swapped)
               || v->liveness.backward.count() <= held
               || released_here.holds(v)) << v;
    // clean fetcher free buffer
    fetcher_to_free.clear();
    if (device_sync && !runtime_use_cuda())
        backend_ops(BackendId::Cpu).synchronize(0);
    #ifdef HAS_ACCELERATOR
    outstanding_guard.publish();
    uint64 wait_devices = touched_devices;
    if (device_sync) {
        // Include devices of requested, already-materialized roots so a second
        // `sync(device_sync=True)` after an async submission still waits on the
        // tensor's actual device even when the plan itself is empty.
        for (Var* v : vars) {
            if (v->allocator && v->allocator->is_cuda()) {
                int d = v->allocator->device();
                if (d >= 0 && d < 64) wait_devices |= 1ull << d;
            } else if (v->placement.explicit_backend
                    && v->placement.device.backend != BackendId::Cpu) {
                int d = v->placement.device.index;
                if (d >= 0 && d < 64) wait_devices |= 1ull << d;
            }
        }
        uint64 fetch_devices = pending_fetch_device_mask();
        // Preserve the implicit current-device wait of an empty batch when
        // adding fetch's copy device makes the mask nonempty. Compute handoff
        // still records only devices this batch actually launched on.
        if (fetch_devices && !wait_devices && runtime_use_cuda()
                && entry_device >= 0 && entry_device < 64)
            wait_devices |= 1ull << entry_device;
        wait_devices |= fetch_devices;
    }
    if (device_sync && (runtime_use_cuda() || wait_devices)) {
        exe.last_is_cuda = false;
        sync_times++;
        // Snapshot the stream-retirement epoch BEFORE device synchronization so
        // blocks allocated/freed concurrently after sync starts are not retired.
        const uint64 sync_epoch = sfrl_advance_stream_epoch();
        try {
            // The batch's whole device wait, and the single largest block of a
            // step: 9.78 ms of a 14.21 ms diffusion-UNet step, all of it spent
            // with the CPU idle. Nothing on this thread needs the GIL while it
            // waits, so hand it to whoever else wants it -- safe because the
            // entry lock (see run_sync) keeps every other thread out of the
            // executor for the duration.
            DeviceWaitScope wait;
            sync_devices(wait_devices);
        } catch (const std::exception& e) {
            // Not red_color, for the same reason as the op-level catch above.
            if (V_ON(1)) display_memory_info(__FILELINE__, false, false);
            throw;
        }
        uint64 synced = wait_devices;
        if (!synced && runtime_use_cuda() && entry_device >= 0 && entry_device < 64)
            synced = 1ull << entry_device;
        if (synced) {
            outstanding_accelerator_devices.fetch_and(~synced, std::memory_order_acq_rel);
            release_sfrl_user_stream_blocks_for_mask(synced, sync_epoch);
        }
        // Outside the wait on purpose: these are fetch callbacks, and they
        // touch Python objects.
        event_queue.flush();
    }
    entry_device_guard.restore();
    LOGvv << "cudaDeviceSynchronize times:" << sync_times << "/" <<queue.size() << "device_sync:" << device_sync;
    #endif
    // Release remaining batch holds (including last-segment dead intermediates)
    // before `~SetupFreeBuffer()` and `~ComputeHandoffScope()` so their blocks
    // are freed prior to `backend_compute_stream_release()` snapshotting its
    // handoff epoch.
    if (plan.batch_hold) {
        plan.batch_hold->clear();
    }
}

uint64 pending_outstanding_accelerator_devices() {
    #ifdef HAS_ACCELERATOR
    return outstanding_accelerator_devices.load(std::memory_order_acquire);
    #else
    return 0;
    #endif
}

void clear_outstanding_accelerator_devices(uint64 synced) {
    #ifdef HAS_ACCELERATOR
    if (synced)
        outstanding_accelerator_devices.fetch_and(~synced, std::memory_order_acq_rel);
    #else
    (void)synced;
    #endif
}

void publish_outstanding_accelerator_devices(uint64 devices) noexcept {
    #ifdef HAS_ACCELERATOR
    if (devices)
        outstanding_accelerator_devices.fetch_or(devices, std::memory_order_acq_rel);
    #else
    (void)devices;
    #endif
}

void sync_outstanding_accelerator_devices() {
    #ifdef HAS_ACCELERATOR
    uint64 pending = outstanding_accelerator_devices.load(std::memory_order_acquire);
    if (!pending) return;
    ExecutorEntryScope entry;
    pending = outstanding_accelerator_devices.load(std::memory_order_acquire);
    if (!pending) return;
    const uint64 sync_epoch = sfrl_advance_stream_epoch();
    {
        DeviceWaitScope wait;
        sync_devices(pending);
    }
    outstanding_accelerator_devices.fetch_and(~pending, std::memory_order_acq_rel);
    release_sfrl_user_stream_blocks_for_mask(pending, sync_epoch);
    event_queue.flush();
    #endif
}

namespace {

#if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
static inline int fast_dtype_id(NanoString dt, bool rocm) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    if (rocm && dt == ns_uint8) return 6;
    return -1;
}

static inline int fast_unary_op_id(NanoString ns) {
    if (ns == ns_exp) return (int)FastUnaryOp::Exp;
    if (ns == ns_log) return (int)FastUnaryOp::Log;
    if (ns == ns_log1p) return (int)FastUnaryOp::Log1p;
    if (ns == ns_sqrt) return (int)FastUnaryOp::Sqrt;
    if (ns == ns_abs) return (int)FastUnaryOp::Abs;
    if (ns == ns_negative) return (int)FastUnaryOp::Neg;
    if (ns == ns_sin) return (int)FastUnaryOp::Sin;
    if (ns == ns_cos) return (int)FastUnaryOp::Cos;
    if (ns == ns_tan) return (int)FastUnaryOp::Tan;
    if (ns == ns_tanh) return (int)FastUnaryOp::Tanh;
    if (ns == ns_sigmoid) return (int)FastUnaryOp::Sigmoid;
    if (ns == ns_relu) return (int)FastUnaryOp::Relu;
    if (ns == ns_erf) return (int)FastUnaryOp::Erf;
    if (ns == ns_floor) return (int)FastUnaryOp::Floor;
    if (ns == ns_ceil) return (int)FastUnaryOp::Ceil;
    if (ns == ns_round) return (int)FastUnaryOp::Round;
    if (ns == ns_asin) return (int)FastUnaryOp::Asin;
    if (ns == ns_acos) return (int)FastUnaryOp::Acos;
    if (ns == ns_atan) return (int)FastUnaryOp::Atan;
    if (ns == ns_sinh) return (int)FastUnaryOp::Sinh;
    if (ns == ns_cosh) return (int)FastUnaryOp::Cosh;
    if (ns == ns_asinh) return (int)FastUnaryOp::Asinh;
    if (ns == ns_acosh) return (int)FastUnaryOp::Acosh;
    if (ns == ns_atanh) return (int)FastUnaryOp::Atanh;
    if (ns == ns_erfinv) return (int)FastUnaryOp::Erfinv;
    return -1;
}

static inline int fast_binary_fp_op_id(NanoString ns) {
    if (ns == ns_add) return (int)FastBinaryOp::Add;
    if (ns == ns_subtract) return (int)FastBinaryOp::Sub;
    if (ns == ns_multiply) return (int)FastBinaryOp::Mul;
    if (ns == ns_divide) return (int)FastBinaryOp::Div;
    if (ns == ns_pow) return (int)FastBinaryOp::Pow;
    if (ns == ns_maximum) return (int)FastBinaryOp::Maximum;
    if (ns == ns_minimum) return (int)FastBinaryOp::Minimum;
    if (ns == ns_floor_divide) return (int)FastBinaryOp::FloorDiv;
    if (ns == ns_fmod) return (int)FastBinaryOp::Fmod;
    if (ns == ns_mod) return (int)FastBinaryOp::Remainder;
    return -1;
}

static inline int fast_compare_op_id(NanoString ns) {
    if (ns == ns_equal) return 0;
    if (ns == ns_not_equal) return 1;
    if (ns == ns_less) return 2;
    if (ns == ns_less_equal) return 3;
    if (ns == ns_greater) return 4;
    if (ns == ns_greater_equal) return 5;
    return -1;
}

static inline int fast_bitwise_binary_op_id(NanoString ns) {
    if (ns == ns_bitwise_and) return 0;
    if (ns == ns_bitwise_or) return 1;
    if (ns == ns_bitwise_xor) return 2;
    if (ns == ns_left_shift) return 3;
    if (ns == ns_right_shift) return 4;
    return -1;
}

static inline int fast_logical_binary_op_id(NanoString ns) {
    if (ns == ns_logical_and) return 6;
    if (ns == ns_logical_or) return 7;
    if (ns == ns_logical_xor) return 8;
    return -1;
}

// Only ROCm's launch ABI carries a scalar-broadcast mask.
static bool precompiled_input_layout(Var* v, bool rocm, int& mask, int bit) {
    if (v->is_contiguous()) return true;
    if (!rocm || v->num <= 0) return false;
    for (uint i = 0; i < v->shape.size(); ++i)
        if (v->shape[i] > 1 && v->storage_stride(i) != 0) return false;
    mask |= bit;
    return true;
}

static bool match_precompiled_single_op(Op* op, PrecompiledDesc& d, bool rocm) {
    static const OpId ternary_id = get_op_id("ternary");
    const OpId tid = op->type_id();
    if (tid == op_ids::unary()) {
        auto* uop = static_cast<UnaryOp*>(op);
        if (uop->layout_value) return false;
        Var* x = uop->x;
        Var* y = uop->y;
        if (!precompiled_input_layout(x, rocm, d.extra, 1)
                || !y->is_contiguous() || y->num != x->num) return false;
        int dt = fast_dtype_id(x->dtype(), rocm);
        if (dt < 0) return false;
        if (x->dtype() == y->dtype() && dt <= 2) {
            int fid = fast_unary_op_id(uop->ns);
            if (fid >= 0) {
                d.kind = PrecompiledKind::UnaryFp;
                d.op_code = fid;
                d.dtype_id = dt;
                d.n = x->num;
                d.a = x;
                d.out = y;
                return true;
            }
        }
        if (y->dtype() == ns_bool && dt <= 2) {
            int pred = (uop->ns == ns_isnan) ? 0
                     : (uop->ns == ns_isinf) ? 1
                     : (uop->ns == ns_isfinite) ? 2 : -1;
            if (pred >= 0) {
                d.kind = PrecompiledKind::Predicate;
                d.op_code = pred;
                d.dtype_id = dt;
                d.n = x->num;
                d.a = x;
                d.out = y;
                return true;
            }
        }
        if (uop->ns == ns_bitwise_not && x->dtype() == y->dtype() && dt >= 3) {
            d.kind = PrecompiledKind::BitwiseUnary;
            d.op_code = 5;
            d.dtype_id = dt;
            d.n = x->num;
            d.a = x;
            d.out = y;
            return true;
        }
        if (uop->ns == ns_logical_not && y->dtype() == ns_bool) {
            d.kind = PrecompiledKind::BitwiseUnary;
            d.op_code = 9;
            d.dtype_id = dt;
            d.n = x->num;
            d.a = x;
            d.out = y;
            return true;
        }
        if (!rocm && uop->ns == ns_cast && dt <= 2 && x->num > 0 && x->num <= (2LL << 20)) {
            int dst_dt = fast_dtype_id(y->dtype(), false);
            if (dst_dt >= 0 && dst_dt <= 2 && dst_dt != dt) {
                d.kind = PrecompiledKind::None;
                d.cuda_extra = CudaExtraPrecompiledKind::Cast;
                d.dtype_id = dt;
                d.extra = dst_dt;
                d.n = x->num;
                d.a = x;
                d.out = y;
                return true;
            }
        }
        return false;
    }
    if (tid == op_ids::binary()) {
        auto* bop = static_cast<BinaryOp*>(op);
        if (bop->layout_value) return false;
        Var* x = bop->x;
        Var* y = bop->y;
        Var* z = bop->z;
        if (!precompiled_input_layout(x, rocm, d.extra, 1)
                || !precompiled_input_layout(y, rocm, d.extra, 2)
                || !z->is_contiguous()
                || x->num != z->num || y->num != z->num
                || x->dtype() != y->dtype())
            return false;
        int dt = fast_dtype_id(x->dtype(), rocm);
        if (dt < 0) return false;
        if (z->dtype() == x->dtype() && dt <= 2) {
            int fid = fast_binary_fp_op_id(bop->ns);
            if (fid >= 0) {
                d.kind = PrecompiledKind::BinaryFp;
                d.op_code = fid;
                d.dtype_id = dt;
                d.n = z->num;
                d.a = x;
                d.b = y;
                d.out = z;
                return true;
            }
        }
        if (z->dtype() == ns_bool) {
            int cmp = fast_compare_op_id(bop->ns);
            if (cmp >= 0) {
                d.kind = PrecompiledKind::Compare;
                d.op_code = cmp;
                d.dtype_id = dt;
                d.n = z->num;
                d.a = x;
                d.b = y;
                d.out = z;
                return true;
            }
            int log_op = fast_logical_binary_op_id(bop->ns);
            if (log_op >= 0) {
                d.kind = PrecompiledKind::BitwiseBinary;
                d.op_code = log_op;
                d.dtype_id = dt;
                d.n = z->num;
                d.a = x;
                d.b = y;
                d.out = z;
                return true;
            }
        }
        if (z->dtype() == x->dtype() && dt >= 3) {
            int bit_op = fast_bitwise_binary_op_id(bop->ns);
            if (bit_op >= 0 && (dt != 5 || bit_op <= 2)) {
                d.kind = PrecompiledKind::BitwiseBinary;
                d.op_code = bit_op;
                d.dtype_id = dt;
                d.n = z->num;
                d.a = x;
                d.b = y;
                d.out = z;
                return true;
            }
        }
        return false;
    }
    if (tid == ternary_id) {
        auto* top = static_cast<TernaryOp*>(op);
        Var* cond = top->cond;
        Var* x = top->x;
        Var* y = top->y;
        Var* z = top->z;
        if (cond->dtype() != ns_bool || x->dtype() != y->dtype() || y->dtype() != z->dtype())
            return false;
        int mask = 0;
        if (!precompiled_input_layout(cond, rocm, mask, 1)
                || !precompiled_input_layout(x, rocm, mask, 2)
                || !precompiled_input_layout(y, rocm, mask, 4))
            return false;
        d.inner = mask;
        if (!z->is_contiguous() || cond->num != z->num || x->num != z->num || y->num != z->num)
            return false;
        int elem_bytes = z->dsize();
        if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8)
            return false;
        d.kind = PrecompiledKind::Where;
        d.extra = elem_bytes;
        d.n = z->num;
        d.a = cond;
        d.b = x;
        d.c = y;
        d.out = z;
        return true;
    }
    if (tid == op_ids::reduce()) {
        auto* rop = static_cast<ReduceOp*>(op);
        Var* x = rop->x;
        Var* y = rop->y;
        if (!x->is_contiguous() || !y->is_contiguous() || x->num <= 0 || y->num <= 0) return false;
        const int rank = (int)x->shape.size();
        if (rank <= 0 || rank > 30) return false;
        const uint32 mask = rop->reduce_mask;
        if (mask == 0) return false;
        // Check whether non-trivial reduced dims form a contiguous trailing suffix
        // (lastdim) OR a single contiguous interior block (strided).
        int first_red = -1, last_red = -1;
        for (int i = 0; i < rank; ++i) {
            if (((mask >> i) & 1u) && x->shape[i] != 1) {
                if (first_red < 0) first_red = i;
                last_red = i;
            }
        }
        if (first_red >= 0) {
            bool contiguous_block = true;
            for (int i = first_red; i <= last_red; ++i) {
                if (!((mask >> i) & 1u) && x->shape[i] != 1) {
                    contiguous_block = false;
                    break;
                }
            }
            if (!contiguous_block) return false;
            int64_t outer = 1, dim_size = 1, inner = 1;
            for (int i = 0; i < first_red; ++i) outer *= x->shape[i];
            for (int i = first_red; i <= last_red; ++i) dim_size *= x->shape[i];
            for (int i = last_red + 1; i < rank; ++i) inner *= x->shape[i];
            if (inner > 1) {
                const int dt = fast_dtype_id(x->dtype(), rocm);
                if (dt >= 0 && dt <= 2 && y->dtype() == x->dtype()
                        && outer * inner == y->num && outer * dim_size * inner == x->num) {
                    int op_code = -1;
                    if (rop->ns == ns_add) op_code = 0;
                    else if (rop->ns == ns_mean) op_code = 1;
                    else if (rop->ns == ns_maximum) op_code = 2;
                    else if (rop->ns == ns_minimum) op_code = 3;
                    const int64_t col_tiles = outer * ((inner + 31) >> 5);
                    const bool within_budget = (col_tiles >= 16 || dim_size <= 8192)
                        || (dt >= 1 && op_code <= 1 && col_tiles >= 4 && dim_size <= 32768);
                    if (op_code >= 0 && within_budget) {
                        d.kind = PrecompiledKind::ReduceStrided;
                        d.op_code = op_code;
                        d.dtype_id = dt;
                        d.n = outer;
                        d.width = dim_size;
                        d.inner = inner;
                        d.a = x;
                        d.out = y;
                        return true;
                    }
                }
                return false;
            }
        }
        // Check that all non-trivial reduced dims form a contiguous trailing suffix.
        int64_t width = 1;
        int dim = rank - 1;
        while (dim >= 0 && ((mask >> dim) & 1u)) {
            width *= x->shape[dim];
            --dim;
        }
        if (width <= 0) return false;
        for (int i = 0; i <= dim; ++i) {
            if (((mask >> i) & 1u) && x->shape[i] != 1)
                return false;
        }
        const int64_t rows = x->num / width;
        if (rows != y->num || rows * width != x->num) return false;
        const int dt = fast_dtype_id(x->dtype(), rocm);
        if (dt < 0) return false;
        if (rop->ns == ns_add) {
            if (dt <= 2 && y->dtype() == x->dtype()
                    && (rows >= 16 || width <= 65536 || (!rocm && rows == 1))) {
                d.kind = PrecompiledKind::ReduceLastdim;
                d.op_code = 0;
                d.dtype_id = dt;
                d.extra = 0;
                d.n = rows;
                d.width = width;
                d.a = x;
                d.out = y;
                return true;
            }
            if ((dt == 3 || dt == 4) && (rows >= 16 || width <= 8192)) {
                if ((dt == 3 && (y->dtype() == ns_int32 || y->dtype() == ns_int64))
                        || (dt == 4 && y->dtype() == ns_int64)) {
                    d.kind = PrecompiledKind::ReduceLastdim;
                    d.op_code = 0;
                    d.dtype_id = dt;
                    d.extra = (y->dtype() == ns_int64) ? 1 : 0;
                    d.n = rows;
                    d.width = width;
                    d.a = x;
                    d.out = y;
                    return true;
                }
            }
            if (dt == 5 && y->dtype() == ns_int64 && (rows >= 16 || width <= 8192)) {
                d.kind = PrecompiledKind::ReduceLastdim;
                d.op_code = 7;
                d.dtype_id = 5;
                d.extra = 1;
                d.n = rows;
                d.width = width;
                d.a = x;
                d.out = y;
                return true;
            }
            return false;
        }
        if (rop->ns == ns_mean && dt <= 2 && y->dtype() == x->dtype()
                && (rows >= 16 || width <= 65536 || (!rocm && rows == 1))) {
            d.kind = PrecompiledKind::ReduceLastdim;
            d.op_code = 1;
            d.dtype_id = dt;
            d.extra = 0;
            d.n = rows;
            d.width = width;
            d.a = x;
            d.out = y;
            return true;
        }
        if ((rop->ns == ns_maximum || rop->ns == ns_minimum)
                && y->dtype() == x->dtype() && dt <= 4
                && ((dt <= 2 && (rows >= 16 || width <= 65536))
                    || (dt >= 3 && (rows >= 16 || width <= 8192)))) {
            d.kind = PrecompiledKind::ReduceLastdim;
            d.op_code = (rop->ns == ns_maximum) ? 2 : 3;
            d.dtype_id = dt;
            d.extra = 0;
            d.n = rows;
            d.width = width;
            d.a = x;
            d.out = y;
            return true;
        }
        if (rop->ns == ns_multiply && y->dtype() == x->dtype() && dt <= 4
                && (rows >= 16 || width <= 8192)) {
            d.kind = PrecompiledKind::ReduceProd;
            d.dtype_id = dt;
            d.n = rows;
            d.width = width;
            d.a = x;
            d.out = y;
            return true;
        }
        if ((rop->ns == ns_logical_or || rop->ns == ns_logical_and)
                && y->dtype() == ns_bool && (rows >= 16 || width <= 8192)) {
            d.kind = PrecompiledKind::ReduceLastdim;
            d.op_code = (rop->ns == ns_logical_or) ? 5 : 6;
            d.dtype_id = dt;
            d.extra = 0;
            d.n = rows;
            d.width = width;
            d.a = x;
            d.out = y;
            return true;
        }
        return false;
    }
    return false;
}

#ifdef IS_ROCM
static bool match_precompiled_single_rocm_op(Op* op, PrecompiledDesc& d) {
    if (!rocm_precompiled_launcher() || !op || op->flag(OpFlags::_has_gopt)
            || op->flag(OpFlags::_manual_device) || op->flag(OpFlags::_no_input_storage)
            || op->flag(OpFlags::_must_stay_pending)
            || !match_precompiled_single_op(op, d, true)) return false;
    if (d.n <= 0 || !d.out->is_contiguous()
            || (d.out->loop_options && !precompiled_loop_options_ok(&d.out->loop_options.data()))
            || d.out->flag(VarFlags::_host_resident) || d.out->share_src
            || d.out->storage_offset_bytes) return false;
    for (Var* v : {d.a, d.b, d.c}) {
        if (!v) continue;
        if (v->num <= 0 || v->flag(VarFlags::_host_resident)
                || v->flag(VarFlags::_execution_failed) || v->flag(VarFlags::_is_swapped)) return false;
    }
    // Leave shifts on the existing path (out-of-width counts are backend specific).
    if (d.kind == PrecompiledKind::BitwiseBinary && d.op_code >= 3 && d.op_code <= 4)
        return false;
    return true;
}
static void launch_precompiled_single_rocm_op(const PrecompiledDesc& d, BackendStream stream) {
    for (Var* v : {d.a, d.b, d.c}) if (v) check_backward_storage_read(v);
    RocmPrecompiledCall call{d.kind, d.op_code, d.dtype_id, d.extra,
        d.n, d.width, d.inner, d.a->mem_ptr, d.b ? d.b->mem_ptr : nullptr,
        d.c ? d.c->mem_ptr : nullptr, d.out->mem_ptr};
    launch_rocm_precompiled(call, stream.handle);
}
#endif

#ifdef IS_CUDA
// Matches the default `amp_reg=0` fp16/bf16 reduction segment
// `[UnaryOp(cast fp16/bf16 -> fp32), ReduceOp(add|mean, fp32 -> fp32)]`
// so it executes directly on the vectorized FP32-accumulating (with cold FP64
// overflow fallback) precompiled kernels instead of a generated JIT kernel.
static bool match_precompiled_cast_reduce_cuda_op(FusedOp& fused_op, PrecompiledDesc& d) {
    if (fused_op.ops.size() != 2) return false;
    Op* op0 = fused_op.ops[0];
    Op* op1 = fused_op.ops[1];
    if (!op0 || !op1 || op0->type_id() != op_ids::unary() || op1->type_id() != op_ids::reduce())
        return false;
    if (op0->flag(OpFlags::_has_gopt) || op0->flag(OpFlags::_no_input_storage) || op0->flag(OpFlags::_manual_device)
            || op1->flag(OpFlags::_has_gopt) || op1->flag(OpFlags::_no_input_storage) || op1->flag(OpFlags::_manual_device))
        return false;
    auto* uop = static_cast<UnaryOp*>(op0);
    auto* rop = static_cast<ReduceOp*>(op1);
    if (uop->ns != ns_cast) return false;
    if (rop->ns != ns_add && rop->ns != ns_mean) return false;
    Var* in_x = uop->x;
    Var* mid = uop->y;
    Var* out_y = rop->y;
    if (!in_x || !mid || !out_y || rop->x != mid) return false;
    const int in_dt = fast_dtype_id(in_x->dtype(), false);
    if ((in_dt != 1 && in_dt != 2) || mid->dtype() != ns_float32 || out_y->dtype() != ns_float32)
        return false;
    if (!in_x->is_contiguous() || !out_y->is_contiguous() || in_x->num <= 0 || out_y->num <= 0)
        return false;
    if (in_x->shape != mid->shape || in_x->num != mid->num) return false;

    // Require `in_x` to be the sole external input and `out_y` the sole external output.
    int n_in = 0, n_out = 0;
    for (const auto& vi : fused_op.vars) {
        if (vi.type == 0) {
            if (vi.var != in_x) return false;
            ++n_in;
        } else if (vi.type == 2) {
            if (vi.var != out_y) return false;
            ++n_out;
        }
    }
    if (n_in != 1 || n_out != 1) return false;

    const int rank = (int)in_x->shape.size();
    if (rank <= 0 || rank > 30) return false;
    const uint32 mask = rop->reduce_mask;
    if (mask == 0) return false;
    const int op_code = (rop->ns == ns_mean) ? 1 : 0;
    const int mixed_dt = in_dt | 16; // 17 = fp16->fp32, 18 = bf16->fp32

    int first_red = -1, last_red = -1;
    for (int i = 0; i < rank; ++i) {
        if (((mask >> i) & 1u) && in_x->shape[i] != 1) {
            if (first_red < 0) first_red = i;
            last_red = i;
        }
    }
    if (first_red >= 0) {
        bool contiguous_block = true;
        for (int i = first_red; i <= last_red; ++i) {
            if (!((mask >> i) & 1u) && in_x->shape[i] != 1) {
                contiguous_block = false;
                break;
            }
        }
        if (!contiguous_block) return false;
        int64_t outer = 1, dim_size = 1, inner = 1;
        for (int i = 0; i < first_red; ++i) outer *= in_x->shape[i];
        for (int i = first_red; i <= last_red; ++i) dim_size *= in_x->shape[i];
        for (int i = last_red + 1; i < rank; ++i) inner *= in_x->shape[i];
        if (inner > 1) {
            if (outer * inner != out_y->num || outer * dim_size * inner != in_x->num) return false;
            const int64_t col_tiles = outer * ((inner + 31) >> 5);
            const bool within_budget = (col_tiles >= 16 || dim_size <= 8192);
            if (!within_budget) return false;
            d.kind = PrecompiledKind::ReduceStrided;
            d.op_code = op_code;
            d.dtype_id = mixed_dt;
            d.n = outer;
            d.width = dim_size;
            d.inner = inner;
            d.a = in_x;
            d.out = out_y;
            return true;
        }
    }
    int64_t width = 1;
    int dim = rank - 1;
    while (dim >= 0 && ((mask >> dim) & 1u)) {
        width *= in_x->shape[dim];
        --dim;
    }
    if (width <= 0) return false;
    for (int i = 0; i <= dim; ++i) {
        if (((mask >> i) & 1u) && in_x->shape[i] != 1) return false;
    }
    const int64_t rows = in_x->num / width;
    if (rows != out_y->num || rows * width != in_x->num) return false;
    if (!(rows >= 16 || width <= 65536 || rows == 1)) return false;
    d.kind = PrecompiledKind::ReduceLastdim;
    d.op_code = op_code;
    d.dtype_id = mixed_dt;
    d.extra = 0;
    d.n = rows;
    d.width = width;
    d.a = in_x;
    d.out = out_y;
    return true;
}
static void launch_precompiled_single_cuda_op(const PrecompiledDesc& d) {
    if (d.n <= 0) return;
    if (d.cuda_extra == CudaExtraPrecompiledKind::Cast) {
        cuda_fast_cast_copy(d.out->mem_ptr, d.extra, d.a->mem_ptr, d.dtype_id, d.n);
        return;
    }
    switch (d.kind) {
        case PrecompiledKind::UnaryFp:
            if (d.dtype_id == 0)
                cuda_fast_unary_f32((FastUnaryOp)d.op_code,
                    static_cast<const float*>(d.a->mem_ptr),
                    static_cast<float*>(d.out->mem_ptr), d.n, 0.0f, 0.0f, 0);
            else
                cuda_fast_unary_16f((FastUnaryOp)d.op_code,
                    d.a->mem_ptr, d.out->mem_ptr, d.n, 0.0f, 0.0f, 0, d.dtype_id == 2 ? 1 : 0);
            return;
        case PrecompiledKind::Predicate:
            cuda_fast_predicate(d.a->mem_ptr, static_cast<uint8_t*>(d.out->mem_ptr),
                d.n, d.op_code, d.dtype_id);
            return;
        case PrecompiledKind::BitwiseUnary:
            cuda_fast_bitwise(d.a->mem_ptr, nullptr, d.out->mem_ptr, d.n, d.op_code, d.dtype_id);
            return;
        case PrecompiledKind::BinaryFp:
            if (d.dtype_id == 0)
                cuda_fast_binary_f32((FastBinaryOp)d.op_code,
                    static_cast<const float*>(d.a->mem_ptr),
                    static_cast<const float*>(d.b->mem_ptr),
                    static_cast<float*>(d.out->mem_ptr), d.n);
            else
                cuda_fast_binary_16f((FastBinaryOp)d.op_code,
                    d.a->mem_ptr, d.b->mem_ptr, d.out->mem_ptr, d.n, d.dtype_id == 2 ? 1 : 0);
            return;
        case PrecompiledKind::Compare:
            cuda_fast_compare(d.a->mem_ptr, d.b->mem_ptr,
                static_cast<uint8_t*>(d.out->mem_ptr), d.n, d.op_code, d.dtype_id);
            return;
        case PrecompiledKind::BitwiseBinary:
            cuda_fast_bitwise(d.a->mem_ptr, d.b->mem_ptr, d.out->mem_ptr, d.n, d.op_code, d.dtype_id);
            return;
        case PrecompiledKind::Where:
            cuda_fast_where(static_cast<const uint8_t*>(d.a->mem_ptr),
                d.b->mem_ptr, d.c->mem_ptr, d.out->mem_ptr, d.n, d.extra);
            return;
        case PrecompiledKind::ReduceLastdim:
            if (d.n == 1 && d.width > 4096 && (d.op_code == 0 || d.op_code == 1)
                    && (d.dtype_id <= 2 || d.dtype_id == 17 || d.dtype_id == 18)) {
                const int eff_dt = (d.dtype_id == 17) ? 1 : ((d.dtype_id == 18) ? 2 : d.dtype_id);
                const int out_f32 = (d.dtype_id == 17 || d.dtype_id == 18) ? 1 : 0;
                const size_t sbytes = cuda_fast_reduce_full_scratch_bytes(d.width);
                if (sbytes > 0) {
                    Allocator* alloc = get_allocator(Device{BackendId::Cuda, d.out->device_id}, false);
                    Allocation scratch(alloc, sbytes);
                    cuda_fast_reduce_full_fp(
                        d.a->mem_ptr, d.out->mem_ptr, scratch.ptr,
                        d.width, d.op_code, eff_dt, out_f32);
                } else {
                    cuda_fast_reduce_full_fp(
                        d.a->mem_ptr, d.out->mem_ptr, nullptr,
                        d.width, d.op_code, eff_dt, out_f32);
                }
            } else {
                cuda_fast_reduce_lastdim(d.a->mem_ptr, d.out->mem_ptr,
                    d.n, d.width, d.op_code, d.dtype_id, d.extra);
            }
            return;
        case PrecompiledKind::ReduceProd:
            if (d.dtype_id == 0)
                cuda_fast_prod_lastdim_f32(static_cast<const float*>(d.a->mem_ptr),
                    static_cast<float*>(d.out->mem_ptr), d.n, d.width);
            else if (d.dtype_id <= 2)
                cuda_fast_prod_lastdim_16f(d.a->mem_ptr, d.out->mem_ptr,
                    d.n, d.width, d.dtype_id == 2 ? 1 : 0);
            else
                cuda_fast_prod_lastdim_int(d.a->mem_ptr, d.out->mem_ptr,
                    d.n, d.width, d.dtype_id == 4 ? 1 : 0);
            return;
        case PrecompiledKind::ReduceStrided:
            cuda_fast_reduce_strided(d.a->mem_ptr, d.out->mem_ptr,
                d.n, d.width, d.inner, d.op_code, d.dtype_id);
            return;
        default:
            return;
    }
}
#endif // IS_CUDA
#endif

} // namespace

bool try_run_single_cuda_op_fast(
    Executor& exe, Op* op, const vector<Var*>& vars,
    bool device_sync, bool weak_sync, int entry_device
) {
#if !defined(HAS_ACCELERATOR) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)exe; (void)op; (void)vars; (void)device_sync; (void)weak_sync; (void)entry_device;
    return false;
#else
    const BackendId accel = accelerator_backend_id();
    if (!op || check_graph || keep_graph || save_mem || use_threading
            || graph_capture_active() || profiler_enable || profile_memory_enable
            || trace_py_var || step_trace_active() || reuse_dying_inputs == 2
            || V_ON(1)
            || (accel != BackendId::Cuda && accel != BackendId::Acl && accel != BackendId::Rocm))
        return false;
    // Fast single-op collapse for an exclusive planning-time cuBLASLt linear +
    // activation consumer when all three linear operands are already finished.
    // Respects `gopt_disable` and declines cleanly without mutating state
    // whenever any exclusivity, policy, or operand-readiness check fails.
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (accel == BackendId::Cuda && !gopt_disable
            && op->flag(OpFlags::_has_gopt) && vars.size() == 1
            && op->is_op(op_ids::code())) {
        auto* cop = static_cast<CodeOp*>(op);
        if (code_has_active_linear_epilogue_consumer(cop)) {
            std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
            SetupFreeBuffer defer_rewrites;
            if (code_try_fuse_linear_epilogue(cop, /*planning_held=*/false)) {
                cop->set_flag(OpFlags::_has_gopt, 0);
            }
        }
    }
#endif
    // A pending first data input already rules out single-op dispatch.
    // Avoid the device, allocator and placement probes for a lazy chain.
    if (!op->_inputs.empty() && !op->_inputs.front().is_control()
            && !op->_inputs.front().node->is_finished()) return false;
#if !defined(IS_CUDA)
    if (accel == BackendId::Cuda)
        return false;
#endif
#if !defined(IS_ROCM)
    if (accel == BackendId::Rocm)
        return false;
#endif
    if (op->is_finished()
            || op->needs_shape_reinfer()
            || op->flag(OpFlags::_has_gopt)
            || op->flag(OpFlags::_must_stay_pending)
            || op->flag(OpFlags::_no_input_storage)
            || op->flag(OpFlags::_manual_device))
        return false;
    if (accel == BackendId::Acl && op->is_op(op_ids::array()))
        return false;
    // `graph_capture_active()` was already rejected above, so `graph_capture_host_leaf`
    // is false; hoist `step_readout_depth` once out of all edge checks.
    const bool check_step_readout = runtime_submission_pipeline().step_readout_depth != 0;
    auto is_step_readout = [check_step_readout](Node* n) -> bool {
        return PREDICT_BRANCH_NOT_TAKEN(check_step_readout) && step_readout_ready(n);
    };

    int64 max_root_id = 0;
    if (weak_sync) {
        for (Var* v : vars) {
            if (!v->is_finished())
                max_root_id = std::max(max_root_id, v->id);
        }
    }
    for (Var* out : op->outputs()) {
        const bool out_dyn = out->has_dynamic_shape();
        if (out->is_finished() || out->flag(VarFlags::_kept)
                || out->flag(VarFlags::_execution_failed)
                || out->flag(VarFlags::_is_swapped)
                || out->flag(VarFlags::_host_resident)
                || (out_dyn && op->type() != OpType::other)
                || out->flags.get(NodeFlags::_fetch)
                || is_step_readout(out))
            return false;
        if (!out->_outputs.empty()) {
            for (auto& edge : out->_outputs) {
                if (!edge.node->is_finished() && !is_step_readout(edge.node)
                        && (out_dyn
                            || edge.node->flags.get(NodeFlags::_fetch)
                            || (weak_sync && edge.node->liveness.pending.active()
                                && edge.node->id <= max_root_id)))
                    return false;
            }
        }
    }

    const auto placement = op->graph_placement();
    const auto requested_backend = placement.explicit_backend
        ? placement.device.backend : execution_target_backend();
    if (requested_backend != accel)
        return false;
    const auto execution_backend = op->execution_backend_for(requested_backend);
    if (execution_backend != accel)
        return false;
    const auto op_may_fallback = backend_ops(accel).op_may_fallback;
    if (op_may_fallback && op_may_fallback(op))
        return false;
    const int execution_device = op_target_device(op);
    if (execution_device < 0 || execution_device >= 64)
        return false;

    Allocator* allocator = get_allocator({accel, execution_device}, false);
    const bool alloc_ok = allocator && allocator->is_cuda()
        && allocator->device() == execution_device;

    // Single fused input validation pass: finished Vars never have unresolved
    // storage layouts, and `in->allocator == allocator` avoids 2 virtual calls.
    for (auto& edge : op->_inputs) {
        Var* in = edge.node->var();
        if (PREDICT_BRANCH_NOT_TAKEN(edge.is_control())) {
            if (in->has_dynamic_shape() || in->has_unresolved_storage_layout())
                return false;
            if (!edge.node->is_finished() && !is_step_readout(edge.node))
                return false;
            continue;
        }
        if (!in->is_finished() || in->flag(VarFlags::_kept)
                || in->flag(VarFlags::_is_swapped) || in->has_dynamic_shape()
                || in->flags.get(NodeFlags::_fetch))
            return false;
        if (in->size > 0) {
            if (!in->mem_ptr || !in->allocator)
                return false;
            if (PREDICT_BRANCH_NOT_TAKEN(!alloc_ok || in->allocator != allocator)) {
                if (!in->allocator->is_cuda())
                    return false;
                if (in->allocator->device() != execution_device)
                    return false;
            }
            if (in->device_id >= 0 && in->device_id != execution_device)
                return false;
        }
    }

    enum class FastMode : uint8_t { StorageView, Empty, Precompiled, NativeOther, CachedJitOther };
    FastMode mode = FastMode::StorageView;
#if (defined(IS_CUDA) || defined(IS_ROCM)) && !defined(IS_COREX)
    PrecompiledDesc precompiled;
#endif
    using native_fn_t = decltype(op->implementation_on(accel).kernel.native);
    native_fn_t native_fn = nullptr;
    jit_op_entry_t jit_entry = nullptr;

    if (op->is_storage_view()) {
        if (op->_inputs.size() != 1 || op->_outputs.size() != 1)
            return false;
        Var* source = op->input(0);
        Var* view = op->output(0);
        if (view->share_src != source
                || (source->size > 0 && (!source->mem_ptr || source->allocator != allocator)))
            return false;
        mode = FastMode::StorageView;
    } else if (op->is_op(op_ids::empty()) && op->_outputs.size() == 1) {
        mode = FastMode::Empty;
#if defined(IS_CUDA) && !defined(IS_COREX)
    } else if (accel == BackendId::Cuda && cuda_precompiled_math_strict()
            && match_precompiled_single_op(op, precompiled)
            && precompiled.out && !precompiled.out->share_src
            && precompiled.out->storage_offset_bytes == 0
            && precompiled_loop_options_ok(precompiled.out->loop_options
                ? &precompiled.out->loop_options.data() : nullptr)
            && (!precompiled.a || precompiled.a->storage_offset_bytes == 0)
            && (!precompiled.b || precompiled.b->storage_offset_bytes == 0)
            && (!precompiled.c || precompiled.c->storage_offset_bytes == 0)) {
        mode = FastMode::Precompiled;
#endif
#if defined(IS_ROCM) && !defined(IS_COREX)
    } else if (accel == BackendId::Rocm && match_precompiled_single_rocm_op(op, precompiled)
            && !precompiled.out->mem_ptr) {
        mode = FastMode::Precompiled;
#endif
    } else if (accel == BackendId::Acl && !op->is_op(op_ids::code())
            && op->implementation_on(BackendId::Acl).kernel.native
            && !op->implementation_on(BackendId::Acl).kernel.fallback_only) {
        native_fn = op->implementation_on(BackendId::Acl).kernel.native;
        mode = FastMode::NativeOther;
    } else if (op->type() == OpType::other) {
        const auto& kernel = op->implementation_on(accel).kernel;
        if (!kernel.jit && kernel.native) {
            native_fn = kernel.native;
            mode = FastMode::NativeOther;
        } else if (kernel.jit == execute_registered_jit && jit_tier_mode() != 0) {
            CodeOp* code_op = op->is_op(op_ids::code()) ? static_cast<CodeOp*>(op) : nullptr;
            bool use_cached_code = (code_op && code_op->cached_entry_matches(accel));
            PreparedCodeKey single_code_key;
            uint64_t single_code_hash = 0;
            bool single_code_cacheable = false;
            if (use_cached_code) {
                jit_entry = code_op->cached_jit_entry;
                mode = FastMode::CachedJitOther;
            } else if (code_op && exec_plan_cache_enable.load(std::memory_order_relaxed)
                    && try_build_prepared_code_key(code_op, accel, accel, single_code_key)) {
                single_code_hash = single_code_key.hash();
                PreparedCodeVal hit;
                if (PreparedCodeEntryCache::instance().lookup(
                        single_code_key, single_code_hash, hit)) {
                    code_op->nvrtc_code_kernel = hit.nvrtc_kernel;
                    jit_entry = hit.entry;
                    use_cached_code = true;
                    exec_plan_cache_note_code_fast_skip();
                    mode = FastMode::CachedJitOther;
                } else {
                    single_code_cacheable = true;
                }
            }
            if (!use_cached_code) {
                ExecutionBackendScope op_backend_scope(accel);
                TensorPlacementScope placement_scope(placement);
                Float32PrecisionScope precision_scope(op->float32_precision);
                JK& jkl = get_jk();
                try {
                    op->prepare_execution_on(jkl, accel);
                } catch (const std::exception& e) {
                    for (Var* v : op->outputs())
                        v->set_flag(VarFlags::_execution_failed);
                    check_op_async_error(op, false, e, "");
                }
                if (jkl.empty()) {
                    if (!kernel.native) return false;
                    native_fn = kernel.native;
                    mode = FastMode::NativeOther;
                } else {
                    if (!jit_ops.find_copy(jkl.to_cstring(), (size_t)jkl.size, jit_entry))
                        return false;
                    if (code_op) {
#if defined(IS_CUDA) && !defined(IS_COREX)
                        if (accel == BackendId::Cuda && jit_entry == &nvrtc_code_op_entry) {
                            code_op->nvrtc_code_kernel = nvrtc_find_code_kernel(jkl.to_cstring(), (size_t)jkl.size);
                        } else
#endif
                        {
                            code_op->nvrtc_code_kernel = nullptr;
                        }
                        if (code_op->entry_cache_slot && !code_op->has_custom_loop_options()) {
                            code_op->entry_cache_slot->try_publish(
                                jit_entry,
                                code_op->nvrtc_code_kernel,
                                static_cast<int>(accel),
                                code_op->uses_int64_index() ? 1 : 0,
                                current_code_math_policy_tag());
                        }
                        if (single_code_cacheable
                                && (jit_entry != &nvrtc_code_op_entry
                                    || code_op->nvrtc_code_kernel != nullptr)) {
                            PreparedCodeEntryCache::instance().store(
                                single_code_key, single_code_hash,
                                PreparedCodeVal{jit_entry, code_op->nvrtc_code_kernel});
                        }
                    }
                    mode = FastMode::CachedJitOther;
                }
            }
        } else {
            return false;
        }
    } else {
        return false;
    }

    // Hold inputs and outputs across launch + finish_unfused in ONE batched
    // mutex acquisition / release instead of 2*(n_in + n_out) per-VarPtr locks.
    VarPtrBatch op_hold;
    {
        SmallVector<Var*, 8> hold_raw;
        for (auto& edge : op->_inputs)
            if (!edge.is_control()) hold_raw.push_back(edge.node->var());
        for (Var* out : op->outputs())
            hold_raw.push_back(out);
        if (!hold_raw.empty()) {
            op_hold.vars.reserve(hold_raw.size());
            own_both_liveness_batch(hold_raw.begin(), hold_raw.size());
            for (Var* v : hold_raw) op_hold.vars.push_back(v);
        }
    }

    EntryDeviceRestoreGuard entry_device_guard{entry_device};
    if (execution_device != current_device())
        set_current_device(execution_device);
    exe.allocator = allocator;
    exe.temp_allocator = allocator;

    uint64 touched_devices = 0;
    uint64 wait_only_devices = 0;
    OutstandingDevicesPublishGuard outstanding_guard{touched_devices};
    thread_local vector<Var*> fast_outputs_bk;
    const bool scope_primary_ctx =
#if defined(IS_CUDA) && !defined(IS_COREX)
        (accel == BackendId::Cuda) && (
            mode == FastMode::Precompiled
            || mode == FastMode::CachedJitOther
            || mode == FastMode::Empty
            || (mode == FastMode::NativeOther && op_uses_active_cuda_stream(op, false, false)));
#else
        false;
#endif
    {
    PrimaryCtxVerifiedScope primary_ctx_scope(scope_primary_ctx ? execution_device : -1);
    if (mode == FastMode::StorageView || mode == FastMode::Empty) {
        // Nonblocking lazy storage-view materialization (e.g. `y = x.reshape(...)`
        // followed by `y._storage_address` with `eager_storage_views=0`) exposes
        // the input's device storage on the caller's stream. Acquire any pending
        // cross-thread producer dependency here while keeping `FastMode::Empty`
        // allocation-only.
        if (mode == FastMode::StorageView && !device_sync
                && !backend_compute_stream_owned_here()) {
            backend_compute_stream_acquire();
        }
        Var* out = op->output(0);
        CHECK(out->alloc(allocator)) << "Unable to allocate memory for" << out;
        if (execution_device >= 0 && execution_device < 64)
            wait_only_devices |= 1ull << execution_device;
        exe.last_is_cuda = true;
        finish_unfused(op, fast_outputs_bk);
    } else {
        const bool stream_fast_owned = !device_sync
            && backend_compute_stream_fast_owned_here(execution_device);
        uint64 handoff_devices_local = 0;
        if (PREDICT_BRANCH_NOT_TAKEN(!stream_fast_owned))
            backend_compute_stream_acquire();
        ComputeHandoffScope compute_handoff{handoff_devices_local};
        // Precompiled direct kernels read only pointer arguments and never
        // consult TLS backend/placement/precision policies.
        OptionalExecScopes exec_scopes(
            mode != FastMode::Precompiled, accel, placement, op->float32_precision);
        LaunchOriginScope origin_scope(op->launch_origin);
        LaunchRecord launch(LaunchRecord::uninitialized);
        launch.origin = op->launch_origin;
        launch.op_id = op->type_id();
        launch.fused_count = 0;
        const char* oname = op->name();
        size_t nlen = 0;
        while (nlen < sizeof(launch.name) - 1 && oname[nlen]) ++nlen;
        std::memcpy(launch.name, oname, nlen);
        launch.name[nlen] = '\0';
        LaunchOperationScope launch_scope(&launch);
        try {
            for (Var* out : op->outputs()) {
                CHECK(out->alloc(output_allocator(out, allocator)))
                    << "Unable to allocate memory for" << out;
            }
            touched_devices |= 1ull << execution_device;
            if (PREDICT_BRANCH_NOT_TAKEN(!stream_fast_owned))
                handoff_devices_local |= 1ull << execution_device;
            exe.last_is_cuda = true;
            #ifdef IS_CUDA
            bool need_legacy_ptds_relay = false;
            if (accel == BackendId::Cuda
                    && PREDICT_BRANCH_NOT_TAKEN(backend_compute_stream_has_active_user_stream())) {
                const bool is_nvrtc = (mode == FastMode::CachedJitOther && jit_entry == &nvrtc_code_op_entry);
                const bool stream_native = (mode == FastMode::Precompiled)
                    || op_uses_active_cuda_stream(op, false, is_nvrtc);
                if (!stream_native) need_legacy_ptds_relay = true;
            }
            LegacyPerThreadStreamRelayScope legacy_ptds_scope(
                need_legacy_ptds_relay ? execution_device : -1);
            #endif
            const auto compute_stream = backend_stream({accel, execution_device}, BackendStreamKind::Compute);
            record_active_launch(compute_stream);
            LaunchErrorScope launch_error_scope({accel, execution_device});
            if (mode == FastMode::Precompiled) {
#if defined(IS_ROCM) && !defined(IS_COREX)
                if (accel == BackendId::Rocm)
                    launch_precompiled_single_rocm_op(precompiled, compute_stream);
#endif
#if defined(IS_CUDA) && !defined(IS_COREX)
                if (accel == BackendId::Cuda)
                    launch_precompiled_single_cuda_op(precompiled);
#endif
            } else if (mode == FastMode::NativeOther) {
                native_fn(op);
            } else {
                jit_entry(op);
            }
            #ifdef IS_CUDA
            legacy_ptds_scope.finish();
            #endif
            if (!finish_single_op_fast(op))
                finish_unfused(op, fast_outputs_bk);
        } catch (const std::exception& e) {
            for (Var* v : op->outputs())
                v->set_flag(VarFlags::_execution_failed);
            check_op_async_error(op, false, e, "");
        }
    }

    op_hold.clear();
    if (!fetcher_to_free.empty())
        fetcher_to_free.clear();

    outstanding_guard.publish();
    if (device_sync) {
        uint64 wait_devices = touched_devices | wait_only_devices;
        for (Var* v : vars) {
            if (v->allocator && v->allocator->is_cuda()) {
                int d = v->allocator->device();
                if (d >= 0 && d < 64) wait_devices |= 1ull << d;
            } else if (v->placement.explicit_backend
                    && v->placement.device.backend != BackendId::Cpu) {
                int d = v->placement.device.index;
                if (d >= 0 && d < 64) wait_devices |= 1ull << d;
            }
        }
        uint64 fetch_devices = pending_fetch_device_mask();
        if (fetch_devices && !wait_devices && entry_device >= 0 && entry_device < 64)
            wait_devices |= 1ull << entry_device;
        wait_devices |= fetch_devices;
        exe.last_is_cuda = false;
        const uint64 sync_epoch = sfrl_advance_stream_epoch();
        try {
            DeviceWaitScope wait;
            sync_devices(wait_devices);
        } catch (const std::exception&) {
            throw;
        }
        uint64 synced = wait_devices;
        if (!synced && runtime_use_cuda() && entry_device >= 0 && entry_device < 64)
            synced = 1ull << entry_device;
        if (synced) {
            outstanding_accelerator_devices.fetch_and(~synced, std::memory_order_acq_rel);
            release_sfrl_user_stream_blocks_for_mask(synced, sync_epoch);
        }
    }
    }
    if (device_sync) {
        event_queue.flush();
    }
    entry_device_guard.restore();
    return true;
#endif
}

namespace {
std::atomic<int64> g_eager_other_dispatch_count{0};
std::atomic<int64> g_eager_storage_view_count{0};
} // namespace

// A plain, already materialized ROCm tensor with no gradient edge needs
// only new storage and a same-stream copy. Do not drain pending graphs to
// make a tensor eligible. In particular, capture must see the normal CopyOp.
VarPtr try_eager_rocm_clone(Var* value) {
#if defined(IS_ROCM) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
    if (!runtime_use_cuda() || check_graph || keep_graph || save_mem || use_threading
            || profiler_enable || profile_memory_enable || trace_py_var || V_ON(1)
            || graph_capture_active() || state_capture_active() || step_trace_active()
            || rematerialization_has_recording_owner() || !value->is_finished()
            || !value->size || !value->mem_ptr || !value->allocator
            || value->flag(VarFlags::_kept) || value->flag(VarFlags::_execution_failed)
            || value->flag(VarFlags::_first_order_only) || value->capture_owners
            || !value->placement.explicit_backend || !value->is_contiguous()
            || value->storage_offset_bytes
            || (value->autograd_alias && (value->autograd_alias->inherit_requires_grad
                                          || value->autograd_alias->custom_backward_view
                                          || value->autograd_alias->multi_output_view))
            || (!runtime_flag_no_grad() && !value->is_stop_grad())) return {};
    const Device device = value->placement.device;
    if (device.backend != BackendId::Rocm || device.index < 0 || device.index >= 64
            || device.index != value->device_id || device.index != current_device()) return {};
    if (async_exec_inflight.load(std::memory_order_acquire) != 0) return {};
    TryExecutorEntryScope entry;
    if (!entry.owns || async_exec_inflight.load(std::memory_order_acquire) != 0) return {};
    auto* allocator = get_regular_allocator(device, false);
    if (value->allocator != allocator) return {}; // excludes external and graph-pool storage
    check_backward_storage_read(value);
    VarPtr out(value->shape, value->dtype());
    out->storage_strides = value->storage_strides;
    out->name = value->name;
    out->placement = value->placement;
    out->device_id = value->device_id;
    out->set_stop_grad();
    CHECK(out->alloc(allocator));
    DirectLaunchScope launch_guard;
    const auto stream = launch_guard.begin_compute(device, true);
    LaunchErrorScope launch_error_scope(device, true, reinterpret_cast<uintptr_t>(stream.handle));
    backend_copy_async(out->mem_ptr, device, value->mem_ptr, device, value->size, stream);
    launch_guard.complete();
    out->finish_pending_liveness();
    return out;
#else
    (void)value;
    return {};
#endif
}

int64 eager_other_dispatch_count() {
    return g_eager_other_dispatch_count.load(std::memory_order_relaxed);
}

int64 eager_storage_view_count() {
    return g_eager_storage_view_count.load(std::memory_order_relaxed);
}

bool try_eager_materialize_storage_view(Op* op) {
#if defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)op;
    return false;
#else
    if (!eager_storage_views || !op)
        return false;
    if (op->_inputs.size() != 1 || op->_outputs.size() != 1)
        return false;
    if (op->_inputs[0].is_control())
        return false;
    Var* source = op->input(0);
    Var* view = op->output(0);
    // Cheapest early rejection first: lazy (unfinished) inputs return in two
    // atomic flag loads before touching async/executor state or mutable
    // storage pointers. Do not read mutable `mem_ptr`/`allocator`/`placement`
    // until concurrent async worker execution is excluded below.
    if (!source || !source->is_finished())
        return false;
    if (!view || source == view || view->is_finished())
        return false;
    if (check_graph || keep_graph || save_mem || use_threading
            || profiler_enable || profile_memory_enable
            || trace_py_var || reuse_dying_inputs == 2 || V_ON(1)
            || graph_capture_active() || state_capture_active()
            || step_trace_active()
            || rematerialization_has_recording_owner()
            || op->rematerialization_owner != 0
            || on_async_worker() || inside_executor()
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;

    thread_local bool in_eager_storage_view = false;
    if (in_eager_storage_view)
        return false;

    if (!op->is_storage_view() || !op->supports_eager_storage_view()
            || op->needs_shape_reinfer())
        return false;
    if (source->has_dynamic_shape() || view->has_dynamic_shape())
        return false;
    if (op->is_finished()
            || op->flag(OpFlags::_must_stay_pending)
            || op->flag(OpFlags::_no_input_storage)
            || op->flag(OpFlags::_manual_device))
        return false;

    if (source->is_meta || view->is_meta)
        return false;

    // Exclude concurrent executor / async worker entry before reading mutable
    // storage pointers (`mem_ptr`, `allocator`) or inspecting placement.
    TryExecutorEntryScope entry;
    if (!entry.owns)
        return false;
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;

    if (!source->mem_ptr || !source->allocator
            || source->flag(VarFlags::_kept)
            || source->flag(VarFlags::_is_swapped)
            || source->flag(VarFlags::_execution_failed)
            || source->flags.get(NodeFlags::_fetch)
            || source->num <= 0 || source->storage_span_bytes() <= 0)
        return false;
    if (view->mem_ptr || view->allocator
            || view->share_src != source
            || view->flag(VarFlags::_kept)
            || view->flag(VarFlags::_is_swapped)
            || view->flag(VarFlags::_execution_failed)
            || view->flag(VarFlags::_host_resident)
            || view->flags.get(NodeFlags::_fetch)
            || view->num <= 0 || view->storage_span_bytes() <= 0
            || view->loop_options || !view->_outputs.empty()
            || !view->liveness.backward.active()
            || !view->liveness.pending.active()
            || graph_capture_host_leaf(view) || step_readout_ready(view))
        return false;

    const auto placement = source->placement.explicit_backend
        ? source->placement : op->graph_placement();
    const auto requested_backend = placement.explicit_backend
        ? placement.device.backend : execution_target_backend();
    const auto execution_backend = op->execution_backend_for(requested_backend);
    if (requested_backend != execution_backend)
        return false;
    if (source->flag(VarFlags::_host_resident)
            && (!placement.explicit_backend || placement.device.backend != BackendId::Cpu))
        return false;
    const bool device_storage = execution_backend != BackendId::Cpu;
#ifdef HAS_ACCELERATOR
    if (device_storage) {
        const int execution_device = op_target_device(op);
        if (execution_device < 0 || execution_device >= 64)
            return false;
        if (!source->allocator->is_cuda()
                || source->allocator->device() != execution_device)
            return false;
        if (source->device_id >= 0 && source->device_id != execution_device)
            return false;
        if (view->device_id >= 0 && view->device_id != execution_device)
            return false;
    } else {
        if (source->allocator->is_cuda())
            return false;
    }
#else
    if (device_storage)
        return false;
#endif

    struct ReentryGuard {
        bool& flag;
        explicit ReentryGuard(bool& f) : flag(f) { flag = true; }
        ~ReentryGuard() { flag = false; }
    } reentry(in_eager_storage_view);

    if (!materialize_shared_storage_alias(
            view, source, view->share_offset,
            /*share_version=*/false, /*inherit_placement=*/false))
        return false;

    if (!finish_eager_storage_view_fast(op, source, view)) {
        // Fallback path (e.g. stop_grad output releasing `op`, or source
        // pending count == 1): hold both Vars across finish_unfused().
        VarPtr src_hold(source);
        VarPtr view_hold(view);
        thread_local vector<Var*> eager_view_outputs_bk;
        finish_unfused(op, eager_view_outputs_bk);
        src_hold.free_liveness();
        view_hold.free_liveness();
    }
    // `op` may have been freed when view is stop_grad; do not dereference
    // `op` past this point.
    g_eager_storage_view_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#endif
}

bool try_eager_dispatch_cuda_other_op(Op* op) {
#if (!defined(IS_CUDA) && !defined(IS_ROCM)) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)op;
    return false;
#else
    const int mode = eager_other_op_dispatch;
    if (mode <= 0 || !op)
        return false;
    const auto accelerator = accelerator_backend_id();
    if (op->type() != OpType::other || op->is_storage_view()
            || op->_inputs.empty() || op->_outputs.empty())
        return false;
    if (check_graph || keep_graph || save_mem || use_threading
            || profiler_enable || profile_memory_enable
            || trace_py_var || reuse_dying_inputs == 2 || V_ON(1)
            || (accelerator != BackendId::Cuda && accelerator != BackendId::Rocm)
            || graph_capture_active() || state_capture_active()
            || step_trace_active()
            || rematerialization_has_recording_owner()
            || op->rematerialization_owner != 0
            || on_async_worker() || inside_executor()
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;

    thread_local bool in_eager_other_dispatch = false;
    if (in_eager_other_dispatch)
        return false;

    if (op->is_finished()
            || op->flag(OpFlags::_has_gopt)
            || op->flag(OpFlags::_must_stay_pending)
            || op->flag(OpFlags::_no_input_storage)
            || op->flag(OpFlags::_manual_device)
            || op->is_collective()
            || op->is_op(op_ids::code()))
        return false;

    if (mode == 1) {
        if (runtime_flag_no_grad() || !op->liveness.forward.active())
            return false;
    } else if (runtime_flag_no_grad()) {
        // Mode 2 also allows no_grad ops except ones whose pending producer
        // name is matched by inference fusions or structure checks.
        const char* oname = op->name();
        if (std::strcmp(oname, "fast_cat2") == 0
                || std::strcmp(oname, "fast_cat_n") == 0
                || std::strcmp(oname, "sdpa_decode") == 0)
            return false;
    }

    bool has_trainable_output = false;
    for (Var* out : op->outputs()) {
        if (out->is_finished() || out->flag(VarFlags::_kept)
                || out->flag(VarFlags::_execution_failed)
                || out->flag(VarFlags::_is_swapped)
                || out->flag(VarFlags::_host_resident)
                || out->share_src || out->share_next
                || out->num < 0 || out->loop_options
                || out->flags.get(NodeFlags::_fetch)
                || !out->_outputs.empty()
                || graph_capture_host_leaf(out) || step_readout_ready(out))
            return false;
        if (!out->is_stop_grad())
            has_trainable_output = true;
    }
    if (mode == 1 && !has_trainable_output)
        return false;

    const auto placement = op->graph_placement();
    const auto requested_backend = placement.explicit_backend
        ? placement.device.backend : execution_target_backend();
    if (requested_backend != accelerator)
        return false;
    const auto execution_backend = op->execution_backend_for(requested_backend);
    if (execution_backend != requested_backend)
        return false;
    const int execution_device = op_target_device(op);
    if (execution_device < 0 || execution_device >= 64
            || execution_device != current_device())
        return false;

    const auto& kernel = op->implementation_on(execution_backend).kernel;
    if (kernel.jit || !kernel.native)
        return false;

    for (auto& edge : op->_inputs) {
        if (edge.is_control()) {
            if (!edge.node->is_finished() && !graph_capture_host_leaf(edge.node)
                    && !step_readout_ready(edge.node))
                return false;
            continue;
        }
        Var* in = edge.node->var();
        if (!in->is_finished() || in->flag(VarFlags::_kept)
                || in->flag(VarFlags::_is_swapped) || in->has_dynamic_shape()
                || in->flags.get(NodeFlags::_fetch))
            return false;
        if (in->size > 0) {
            if (!in->mem_ptr || !in->allocator || !in->allocator->is_cuda())
                return false;
            if (in->allocator->device() != execution_device)
                return false;
            if (in->device_id >= 0 && in->device_id != execution_device)
                return false;
        }
    }

    TryExecutorEntryScope entry;
    if (!entry.owns)
        return false;
    if (async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;

    struct ReentryGuard {
        bool& flag;
        explicit ReentryGuard(bool& f) : flag(f) { flag = true; }
        ~ReentryGuard() { flag = false; }
    } reentry(in_eager_other_dispatch);

    Allocator* allocator = get_allocator({execution_backend, execution_device}, false);
    Executor& exe = runtime_executor();
    exe.allocator = allocator;
    exe.temp_allocator = allocator;

    SmallVector<VarPtr, 8> op_hold;
    for (auto& edge : op->_inputs)
        if (!edge.is_control()) op_hold.push_back(edge.node->var());
    for (Var* out : op->outputs())
        op_hold.push_back(out);

    uint64 touched_devices = 0;
    OutstandingDevicesPublishGuard outstanding_guard{touched_devices};
    thread_local vector<Var*> eager_outputs_bk;
    backend_compute_stream_acquire();
    ComputeHandoffScope compute_handoff{touched_devices};
    ExecutionBackendScope op_backend_scope(execution_backend);
    TensorPlacementScope placement_scope(placement);
    Float32PrecisionScope precision_scope(op->float32_precision);
    LaunchOriginScope origin_scope(op->launch_origin);
    LaunchRecord launch(LaunchRecord::uninitialized);
    launch.origin = op->launch_origin;
    launch.op_id = op->type_id();
    launch.fused_count = 0;
    const char* oname = op->name();
    size_t nlen = 0;
    while (nlen < sizeof(launch.name) - 1 && oname[nlen]) ++nlen;
    std::memcpy(launch.name, oname, nlen);
    launch.name[nlen] = '\0';
    LaunchOperationScope launch_scope(&launch);
    try {
        for (Var* out : op->outputs()) {
            CHECK(out->alloc(allocator))
                << "Unable to allocate memory for" << out;
        }
        touched_devices |= 1ull << execution_device;
        exe.last_is_cuda = true;
        #ifdef IS_CUDA
        bool need_legacy_ptds_relay = false;
        if (execution_backend == BackendId::Cuda
                && PREDICT_BRANCH_NOT_TAKEN(backend_compute_stream_has_active_user_stream())
                && !op_uses_active_cuda_stream(op, false, false)) {
            need_legacy_ptds_relay = true;
        }
        LegacyPerThreadStreamRelayScope legacy_ptds_scope(
            need_legacy_ptds_relay ? execution_device : -1);
        #endif
        record_active_launch(
            backend_stream({execution_backend, execution_device}, BackendStreamKind::Compute));
        LaunchErrorScope launch_error_scope({execution_backend, execution_device});
        kernel.native(op);
        #ifdef IS_CUDA
        legacy_ptds_scope.finish();
        #endif
        finish_unfused(op, eager_outputs_bk);
    } catch (const std::exception& e) {
        for (Var* v : op->outputs())
            v->set_flag(VarFlags::_execution_failed);
        check_op_async_error(op, false, e, "");
    }

    op_hold.clear();
    if (!fetcher_to_free.empty())
        fetcher_to_free.clear();
    outstanding_guard.publish();
    g_eager_other_dispatch_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#endif
}

int64 precompiled_in_plan_dispatch_count() {
    return g_precompiled_in_plan_dispatch_count.load(std::memory_order_relaxed);
}

int64 precompiled_direct_dispatch_count() {
    return g_precompiled_direct_dispatch_count.load(std::memory_order_relaxed);
}

bool can_precompiled_direct_dispatch_in_plan(Op* op, BackendId exec_backend) {
#if (!defined(IS_CUDA) && !defined(IS_ROCM)) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)op; (void)exec_backend;
    return false;
#else
    if (!op || V_ON(1) || trace_py_var || profiler_enable || profile_memory_enable
            || step_trace_active() || check_graph || save_mem || keep_graph
            || reuse_dying_inputs == 2)
        return false;
    if (op->flag(OpFlags::_has_gopt)
            || op->flag(OpFlags::_no_input_storage)
            || op->flag(OpFlags::_manual_device)
            || op->flag(OpFlags::_must_stay_pending))
        return false;
    const int target_dev = op_target_device(op);
    if (target_dev < 0 || target_dev >= 64)
        return false;
    PrecompiledDesc d;
#ifdef IS_CUDA
    if (exec_backend == BackendId::Cuda) {
        if (!cuda_precompiled_math_strict())
            return false;
        if (!match_precompiled_single_op(op, d, false))
            return false;
        if (d.n <= 0 || !d.a || !d.out || !d.out->is_contiguous()
                || d.out->mem_ptr || d.out->share_src
                || d.out->flag(VarFlags::_host_resident)
                || d.out->storage_offset_bytes != 0
                || !precompiled_loop_options_ok(d.out->loop_options
                    ? &d.out->loop_options.data() : nullptr))
            return false;
        // Preserve in-place dying-input buffer reuse on large 1-op elementwise
        // segments so peak VRAM does not double on large activations/residuals.
        const bool check_dying_reuse = (op->type() == OpType::element
            && reuse_dying_inputs != 0 && d.out->size >= reuse_min_bytes);
        for (Var* v : {d.a, d.b, d.c}) {
            if (!v) continue;
            if (v->num <= 0 || v->flag(VarFlags::_host_resident)
                    || v->flag(VarFlags::_execution_failed)
                    || v->flag(VarFlags::_is_swapped)
                    || v->storage_offset_bytes != 0
                    || (v->share_src && v->share_offset != 0))
                return false;
            if (check_dying_reuse && !v->holder
                    && v->size == d.out->size && v->dsize() == d.out->dsize()
                    && v->shape == d.out->shape)
                return false;
            if (v->is_finished()) {
                if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
                        || v->allocator->device() != target_dev)
                    return false;
            } else if (Op* prod = v->input()) {
                if (prod->is_op(op_ids::array()))
                    return false;
                const auto ppl = prod->graph_placement();
                const auto preq = ppl.explicit_backend ? ppl.device.backend : execution_target_backend();
                if (preq != BackendId::Cuda)
                    return false;
            }
        }
        return true;
    }
#endif
#ifdef IS_ROCM
    if (exec_backend == BackendId::Rocm) {
        if (!match_precompiled_single_rocm_op(op, d))
            return false;
        if (!d.out || d.out->mem_ptr)
            return false;
        const bool check_dying_reuse = (op->type() == OpType::element
            && reuse_dying_inputs != 0 && d.out->size >= reuse_min_bytes);
        for (Var* v : {d.a, d.b, d.c}) {
            if (!v) continue;
            if (v->storage_offset_bytes != 0 || (v->share_src && v->share_offset != 0))
                return false;
            if (check_dying_reuse && !v->holder
                    && v->size == d.out->size && v->dsize() == d.out->dsize()
                    && v->shape == d.out->shape)
                return false;
            if (v->is_finished()) {
                if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda()
                        || v->allocator->device() != target_dev)
                    return false;
            } else if (Op* prod = v->input()) {
                if (prod->is_op(op_ids::array()))
                    return false;
            }
        }
        return true;
    }
#endif
    (void)d;
    return false;
#endif
}

bool can_precompiled_cast_reduce_in_plan(Op* op0, Op* op1, BackendId exec_backend) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)op0; (void)op1; (void)exec_backend;
    return false;
#else
    if (exec_backend != BackendId::Cuda || !cuda_precompiled_math_strict() || !op0 || !op1
            || V_ON(1) || trace_py_var || profiler_enable || profile_memory_enable
            || step_trace_active() || check_graph || save_mem || keep_graph)
        return false;
    if (op0->type_id() != op_ids::unary() || op1->type_id() != op_ids::reduce())
        return false;
    if (op0->flag(OpFlags::_has_gopt) || op0->flag(OpFlags::_no_input_storage)
            || op0->flag(OpFlags::_manual_device) || op0->flag(OpFlags::_must_stay_pending)
            || op1->flag(OpFlags::_has_gopt) || op1->flag(OpFlags::_no_input_storage)
            || op1->flag(OpFlags::_manual_device) || op1->flag(OpFlags::_must_stay_pending))
        return false;
    auto* uop = static_cast<UnaryOp*>(op0);
    auto* rop = static_cast<ReduceOp*>(op1);
    if (uop->ns != ns_cast || (rop->ns != ns_add && rop->ns != ns_mean))
        return false;
    Var* in_x = uop->x;
    Var* mid = uop->y;
    Var* out_y = rop->y;
    if (!in_x || !mid || !out_y || rop->x != mid)
        return false;
    // Ensure `mid` is strictly an internal intermediate (sole consumer is `rop`).
    if (mid->holder != nullptr || mid->flag(VarFlags::_stop_fuse)
            || mid->_outputs.size() != 1 || mid->_outputs[0].node != op1)
        return false;
    const int in_dt = fast_dtype_id(in_x->dtype(), false);
    if ((in_dt != 1 && in_dt != 2) || mid->dtype() != ns_float32 || out_y->dtype() != ns_float32)
        return false;
    if (!in_x->is_contiguous() || !out_y->is_contiguous() || in_x->num <= 0 || out_y->num <= 0
            || in_x->shape != mid->shape || in_x->num != mid->num
            || in_x->flag(VarFlags::_host_resident) || out_y->flag(VarFlags::_host_resident)
            || in_x->storage_offset_bytes != 0 || out_y->storage_offset_bytes != 0
            || (in_x->share_src && in_x->share_offset != 0)
            || out_y->mem_ptr || out_y->share_src)
        return false;
    const int target_dev = op_target_device(op1);
    if (target_dev < 0 || target_dev >= 64)
        return false;
    if (in_x->is_finished()) {
        if (!in_x->mem_ptr || !in_x->allocator || !in_x->allocator->is_cuda()
                || in_x->allocator->device() != target_dev)
            return false;
    } else if (Op* prod = in_x->input()) {
        if (prod->is_op(op_ids::array()))
            return false;
    }
    const int rank = (int)in_x->shape.size();
    if (rank <= 0 || rank > 30) return false;
    const uint32 mask = rop->reduce_mask;
    if (mask == 0) return false;
    int first_red = -1, last_red = -1;
    for (int i = 0; i < rank; ++i) {
        if (((mask >> i) & 1u) && in_x->shape[i] != 1) {
            if (first_red < 0) first_red = i;
            last_red = i;
        }
    }
    if (first_red >= 0) {
        for (int i = first_red; i <= last_red; ++i) {
            if (!((mask >> i) & 1u) && in_x->shape[i] != 1)
                return false;
        }
        int64_t outer = 1, dim_size = 1, inner = 1;
        for (int i = 0; i < first_red; ++i) outer *= in_x->shape[i];
        for (int i = first_red; i <= last_red; ++i) dim_size *= in_x->shape[i];
        for (int i = last_red + 1; i < rank; ++i) inner *= in_x->shape[i];
        if (inner > 1) {
            if (outer * inner != out_y->num || outer * dim_size * inner != in_x->num) return false;
            const int64_t col_tiles = outer * ((inner + 31) >> 5);
            return col_tiles >= 16 || dim_size <= 8192;
        }
    }
    int64_t width = 1;
    int dim = rank - 1;
    while (dim >= 0 && ((mask >> dim) & 1u)) {
        width *= in_x->shape[dim];
        --dim;
    }
    if (width <= 0) return false;
    for (int i = 0; i <= dim; ++i) {
        if (((mask >> i) & 1u) && in_x->shape[i] != 1) return false;
    }
    const int64_t rows = in_x->num / width;
    if (rows != out_y->num || rows * width != in_x->num) return false;
    return rows >= 16 || width <= 65536 || rows == 1;
#endif
}

bool try_launch_precompiled_single_cuda_op(Op* op) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)op;
    return false;
#else
    if (!op || !cuda_precompiled_math_strict()
            || op->flag(OpFlags::_has_gopt)
            || op->flag(OpFlags::_no_input_storage)
            || op->flag(OpFlags::_manual_device))
        return false;
    PrecompiledDesc d;
    if (!match_precompiled_single_op(op, d, false))
        return false;
    if (d.n <= 0 || !d.a || !d.out || !d.out->mem_ptr || !d.out->allocator
            || !d.out->allocator->is_cuda()
            || d.out->share_src
            || d.out->flag(VarFlags::_host_resident)
            || d.out->storage_offset_bytes != 0
            || !precompiled_loop_options_ok(d.out->loop_options
                ? &d.out->loop_options.data() : nullptr))
        return false;
    const int dev = d.out->allocator->device();
    if (dev != current_device())
        return false;
    for (Var* iv : {d.a, d.b, d.c}) {
        if (!iv) continue;
        if (!iv->mem_ptr || !iv->allocator || !iv->allocator->is_cuda()
                || iv->allocator->device() != dev
                || iv->flag(VarFlags::_host_resident)
                || iv->storage_offset_bytes != 0
                || iv->mem_ptr == d.out->mem_ptr
                || iv->same_backing_storage(d.out))
            return false;
    }
    launch_precompiled_single_cuda_op(d);
    return true;
#endif
}

DECLARE_FLAG(fast_shared_ptr<loop_options_t>, compile_options);
TensorPlacement frontend_placement_request();

bool can_direct_dispatch_cuda_env(bool require_no_grad) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)require_no_grad;
    return false;
#else
    if (keep_graph || save_mem || profiler_enable || profile_memory_enable
            || check_graph || use_threading || trace_py_var || V_ON(1)
            || graph_capture_active() || state_capture_active()
            || step_trace_active() || rematerialization_has_recording_owner()
            || on_async_worker() || inside_executor()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda
            || !cuda_precompiled_math_strict()
            || !precompiled_loop_options_ok(compile_options ? &compile_options.data() : nullptr))
        return false;
    if (require_no_grad && !runtime_flag_no_grad())
        return false;
    return true;
#endif
}

bool can_direct_dispatch_cuda_var(Var* v, int& dev_id, bool check_stop_grad,
                                  bool require_zero_offset) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)v; (void)dev_id; (void)check_stop_grad; (void)require_zero_offset;
    return false;
#else
    if (!v || v->is_meta || !v->mem_ptr || !v->is_finished()
            || !v->allocator || !v->allocator->is_cuda()
            || !v->is_contiguous() || v->device_id < 0 || v->device_id >= 64
            || v->num <= 0
            || v->flag(VarFlags::_kept)
            || v->flag(VarFlags::_execution_failed)
            || v->flag(VarFlags::_is_swapped)
            || v->flag(VarFlags::_host_resident))
        return false;
    if (require_zero_offset && v->storage_offset_bytes != 0)
        return false;
    if (v->placement.explicit_backend) {
        if (v->placement.device.backend != BackendId::Cuda)
            return false;
    } else if (!runtime_use_cuda() || frontend_placement_request().explicit_backend) {
        return false;
    }
    if (v->autograd_alias && v->autograd_alias->inherit_requires_grad)
        v->refresh_alias_requires_grad();
    if (!runtime_flag_no_grad() && v->autograd_alias && !v->autograd_alias->created_without_grad
            && v->autograd_alias->source
            && v->autograd_alias->creation_version != *v->autograd_alias->version)
        return false;
    if (check_stop_grad && !runtime_flag_no_grad()
            && !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled))
        return false;
    dev_id = v->device_id;
    return true;
#endif
}

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(JT_CHECK_NAN) && !defined(JT_SYNC)
namespace {

constexpr int64 kCoreDirectElementwiseMaxNumel = 2LL << 20;

inline int core_direct_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}

inline VarPtr alloc_direct_cuda_var(const NanoVector& shape, NanoString dtype,
                                    int dev_id, bool is_scalar = false) {
    VarPtr vp(shape, dtype);
    if (is_scalar) vp->set_flag(VarFlags::_is_scalar, 1);
    Device dev{BackendId::Cuda, dev_id};
    Allocator* alloc = get_allocator(dev, false);
    Allocation buf(alloc, vp->size);
    adopt_var_allocation(vp.ptr, buf);
    vp->placement = TensorPlacement(dev);
    vp->device_id = dev_id;
    vp->set_flag(VarFlags::_stop_fuse, 1);
    vp->set_stop_grad();
    vp->finish_pending_liveness();
    return vp;
}

struct CoreDirectCudaScope {
    PrimaryCtxVerifiedScope primary_ctx_scope;
    TryExecutorEntryScope try_entry;
    std::unique_ptr<ExecutorEntryScope> slow_entry;
    ScopedDeviceSwitchGuard device_guard;
    DirectLaunchScope launch_guard;
    LaunchErrorScope error_scope;
    bool entered = true;

    CoreDirectCudaScope(int d, bool non_blocking_entry = false)
        : primary_ctx_scope(d),
          error_scope({BackendId::Cuda, d}) {
        if (!PREDICT_BRANCH_NOT_TAKEN(!(try_entry.owns && d == current_device()
                && backend_compute_stream_fast_owned_here(d)))) {
            launch_guard.begin_compute({BackendId::Cuda, d}, false);
            return;
        }
        if (!try_entry.owns) {
            if (non_blocking_entry) {
                slow_entry.reset(new ExecutorEntryScope(ExecutorEntryScope::NonBlocking{}));
                if (!slow_entry->entered) {
                    entered = false;
                    return;
                }
            } else {
                slow_entry.reset(new ExecutorEntryScope());
            }
        }
        device_guard.switch_to(d, current_device());
        launch_guard.begin_compute({BackendId::Cuda, d}, true);
    }

    ~CoreDirectCudaScope() = default;
    CoreDirectCudaScope(const CoreDirectCudaScope&) = delete;
    CoreDirectCudaScope& operator=(const CoreDirectCudaScope&) = delete;
};

} // namespace
#endif

VarPtr try_direct_dispatch_cuda_unary(Var* x, int op_id, float p0, float p1,
                                      int flags, bool allow_large,
                                      bool non_blocking_entry) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)x; (void)op_id; (void)p0; (void)p1; (void)flags; (void)allow_large; (void)non_blocking_entry;
    return {};
#else
    if (op_id < 0 || op_id > static_cast<int>(FastUnaryOp::Trigamma))
        return {};
    if (!can_direct_dispatch_cuda_env(false))
        return {};
    int dev_id = -1;
    if (!can_direct_dispatch_cuda_var(x, dev_id, true, false))
        return {};
    if (!allow_large && x->num > kCoreDirectElementwiseMaxNumel)
        return {};
    const NanoString dt = x->dtype();
    const int dt_id = core_direct_dtype_id(dt);
    if (dt_id < 0 || dt_id > 2)
        return {};
    CoreDirectCudaScope scope(dev_id, non_blocking_entry);
    if (!scope.entered) return {};
    VarPtr out = alloc_direct_cuda_var(x->shape, dt, dev_id, x->shape.size() == 0);
    const auto effective_op = static_cast<FastUnaryOp>(op_id);
    if (dt_id == 0) {
        cuda_fast_unary_f32(
            effective_op, static_cast<const float*>(x->mem_ptr),
            static_cast<float*>(out->mem_ptr), x->num, p0, p1, flags);
    } else {
        cuda_fast_unary_16f(
            effective_op, x->mem_ptr, out->mem_ptr,
            x->num, p0, p1, flags, dt_id == 2 ? 1 : 0);
    }
    scope.launch_guard.complete();
    g_precompiled_direct_dispatch_count.fetch_add(1, std::memory_order_relaxed);
    return out;
#endif
}

VarPtr try_direct_dispatch_cuda_binary(Var* x, Var* y, int op_id) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)x; (void)y; (void)op_id;
    return {};
#else
    if (op_id < 0 || op_id > static_cast<int>(FastBinaryOp::Remainder))
        return {};
    if (!can_direct_dispatch_cuda_env(false))
        return {};
    int dev_x = -1, dev_y = -1;
    if (!can_direct_dispatch_cuda_var(x, dev_x, true, false)
            || !can_direct_dispatch_cuda_var(y, dev_y, true, false))
        return {};
    if (dev_x != dev_y || x->num > kCoreDirectElementwiseMaxNumel
            || x->dtype() != y->dtype() || x->shape != y->shape)
        return {};
    const NanoString dt = x->dtype();
    const int dt_id = core_direct_dtype_id(dt);
    if (dt_id < 0 || dt_id > 2)
        return {};
    CoreDirectCudaScope scope(dev_x);
    VarPtr out = alloc_direct_cuda_var(x->shape, dt, dev_x, x->shape.size() == 0);
    PrecompiledDesc d;
    d.kind = PrecompiledKind::BinaryFp;
    d.op_code = op_id;
    d.dtype_id = dt_id;
    d.n = x->num;
    d.a = x;
    d.b = y;
    d.out = out.ptr;
    launch_precompiled_single_cuda_op(d);
    scope.launch_guard.complete();
    g_precompiled_direct_dispatch_count.fetch_add(1, std::memory_order_relaxed);
    return out;
#endif
}

VarPtr try_direct_dispatch_cuda_bitwise(Var* x, Var* y, int op_id) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)x; (void)y; (void)op_id;
    return {};
#else
    if (op_id < 0 || op_id > 9)
        return {};
    if (!can_direct_dispatch_cuda_env(false))
        return {};
    int dev_x = -1;
    if (!can_direct_dispatch_cuda_var(x, dev_x, true, false))
        return {};
    if (x->num > kCoreDirectElementwiseMaxNumel)
        return {};
    const NanoString dt = x->dtype();
    const int dt_id = core_direct_dtype_id(dt);
    if (dt_id < 0)
        return {};
    const bool is_unary = (op_id == 5 || op_id == 9);
    if (is_unary) {
        if (y != nullptr) return {};
        if (op_id == 5 && dt_id < 3) return {};
        const NanoString out_dt = (op_id == 9) ? ns_bool : dt;
        CoreDirectCudaScope scope(dev_x);
        VarPtr out = alloc_direct_cuda_var(x->shape, out_dt, dev_x, x->shape.size() == 0);
        PrecompiledDesc d;
        d.kind = PrecompiledKind::BitwiseUnary;
        d.op_code = op_id;
        d.dtype_id = dt_id;
        d.n = x->num;
        d.a = x;
        d.out = out.ptr;
        launch_precompiled_single_cuda_op(d);
        scope.launch_guard.complete();
        g_precompiled_direct_dispatch_count.fetch_add(1, std::memory_order_relaxed);
        return out;
    }
    if (!y) return {};
    int dev_y = -1;
    if (!can_direct_dispatch_cuda_var(y, dev_y, true, false))
        return {};
    if (dev_x != dev_y || y->dtype() != dt || x->shape != y->shape)
        return {};
    if (op_id <= 2 && dt_id < 3) return {};
    if ((op_id == 3 || op_id == 4) && dt_id != 3 && dt_id != 4) return {};
    const NanoString out_dt = (op_id >= 6) ? ns_bool : dt;
    CoreDirectCudaScope scope(dev_x);
    VarPtr out = alloc_direct_cuda_var(x->shape, out_dt, dev_x, x->shape.size() == 0);
    PrecompiledDesc d;
    d.kind = PrecompiledKind::BitwiseBinary;
    d.op_code = op_id;
    d.dtype_id = dt_id;
    d.n = x->num;
    d.a = x;
    d.b = y;
    d.out = out.ptr;
    launch_precompiled_single_cuda_op(d);
    scope.launch_guard.complete();
    g_precompiled_direct_dispatch_count.fetch_add(1, std::memory_order_relaxed);
    return out;
#endif
}

VarPtr try_direct_dispatch_cuda_predicate(Var* x, int op_id) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)x; (void)op_id;
    return {};
#else
    if (op_id < 0 || op_id > 2)
        return {};
    if (!can_direct_dispatch_cuda_env(false))
        return {};
    int dev_x = -1;
    if (!can_direct_dispatch_cuda_var(x, dev_x, true, false))
        return {};
    if (x->num > kCoreDirectElementwiseMaxNumel)
        return {};
    const int dt_id = core_direct_dtype_id(x->dtype());
    if (dt_id < 0 || dt_id > 2)
        return {};
    CoreDirectCudaScope scope(dev_x);
    VarPtr out = alloc_direct_cuda_var(x->shape, ns_bool, dev_x, x->shape.size() == 0);
    PrecompiledDesc d;
    d.kind = PrecompiledKind::Predicate;
    d.op_code = op_id;
    d.dtype_id = dt_id;
    d.n = x->num;
    d.a = x;
    d.out = out.ptr;
    launch_precompiled_single_cuda_op(d);
    scope.launch_guard.complete();
    g_precompiled_direct_dispatch_count.fetch_add(1, std::memory_order_relaxed);
    return out;
#endif
}

VarPtr try_direct_dispatch_cuda_compare(Var* x, Var* y, int op_id) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)x; (void)y; (void)op_id;
    return {};
#else
    if (op_id < 0 || op_id > 5)
        return {};
    if (!can_direct_dispatch_cuda_env(false))
        return {};
    int dev_x = -1, dev_y = -1;
    if (!can_direct_dispatch_cuda_var(x, dev_x, true, false)
            || !can_direct_dispatch_cuda_var(y, dev_y, true, false))
        return {};
    if (x->num > kCoreDirectElementwiseMaxNumel)
        return {};
    const NanoString dt = x->dtype();
    const int dt_id = core_direct_dtype_id(dt);
    if (dt_id < 0 || dev_x != dev_y || y->dtype() != dt || x->shape != y->shape)
        return {};
    CoreDirectCudaScope scope(dev_x);
    VarPtr out = alloc_direct_cuda_var(x->shape, ns_bool, dev_x, x->shape.size() == 0);
    PrecompiledDesc d;
    d.kind = PrecompiledKind::Compare;
    d.op_code = op_id;
    d.dtype_id = dt_id;
    d.n = x->num;
    d.a = x;
    d.b = y;
    d.out = out.ptr;
    launch_precompiled_single_cuda_op(d);
    scope.launch_guard.complete();
    g_precompiled_direct_dispatch_count.fetch_add(1, std::memory_order_relaxed);
    return out;
#endif
}

VarPtr try_direct_dispatch_cuda_where(Var* cond, Var* a, Var* b) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)cond; (void)a; (void)b;
    return {};
#else
    if (!can_direct_dispatch_cuda_env(false))
        return {};
    int dev_c = -1, dev_a = -1, dev_b = -1;
    if (!can_direct_dispatch_cuda_var(cond, dev_c, false, false)
            || !can_direct_dispatch_cuda_var(a, dev_a, true, false)
            || !can_direct_dispatch_cuda_var(b, dev_b, true, false))
        return {};
    if (dev_c != dev_a || dev_a != dev_b)
        return {};
    if (cond->dtype() != ns_bool && cond->dtype() != ns_uint8)
        return {};
    if (a->dtype() != b->dtype())
        return {};
    const int eb = static_cast<int>(a->dsize());
    if (eb != 1 && eb != 2 && eb != 4 && eb != 8)
        return {};
    if (cond->shape != a->shape || a->shape != b->shape)
        return {};
    CoreDirectCudaScope scope(dev_a);
    VarPtr out = alloc_direct_cuda_var(a->shape, a->dtype(), dev_a, a->shape.size() == 0);
    PrecompiledDesc d;
    d.kind = PrecompiledKind::Where;
    d.extra = eb;
    d.n = a->num;
    d.a = cond;
    d.b = a;
    d.c = b;
    d.out = out.ptr;
    launch_precompiled_single_cuda_op(d);
    scope.launch_guard.complete();
    g_precompiled_direct_dispatch_count.fetch_add(1, std::memory_order_relaxed);
    return out;
#endif
}

VarPtr try_direct_dispatch_cuda_clone(Var* x) {
#if !defined(IS_CUDA) || defined(IS_COREX) || defined(JT_CHECK_NAN) || defined(JT_SYNC)
    (void)x;
    return {};
#else
    if (!can_direct_dispatch_cuda_env(false))
        return {};
    int dev_id = -1;
    if (!can_direct_dispatch_cuda_var(x, dev_id, true, true))
        return {};
    Device dev{BackendId::Cuda, dev_id};
    CoreDirectCudaScope scope(dev_id);
    VarPtr out = alloc_direct_cuda_var(x->shape, x->dtype(), dev_id, x->shape.size() == 0);
    if (x->size > 0) {
        backend_copy_async(out->mem_ptr, dev, x->mem_ptr, dev, x->size,
                           backend_stream(dev, BackendStreamKind::Compute));
    }
    scope.launch_guard.complete();
    g_precompiled_direct_dispatch_count.fetch_add(1, std::memory_order_relaxed);
    return out;
#endif
}

} // jittor
