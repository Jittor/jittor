// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "core/exec_plan.h"
#include "core/executor.h"
#include "runtime/backend.h"
#include "runtime/device.h"
#include "runtime/backend_streams.h"
#include "runtime/graph_capture.h"
#include "runtime/launch_diagnostics.h"

namespace jittor {

// Runner: plan -> executed kernels. Walks `plan.queue` in order and, for each
// segment, allocates its outputs, moves its inputs to the side of the
// host/device boundary the segment runs on, launches it, and releases the
// liveness the batch was holding on its outputs. Then waits, if asked.
//
// This is the half of `run_sync` that mutates state: memory, the current
// device, `Var::mem_ptr`, node liveness. It makes no scheduling decisions --
// every "what runs, in what order, fused with what" question was answered by
// the planner, and the runner only reads the answers.
//
// The batch must already be compiled: the runner never compiles, so that a
// compilation failure cannot leave a half-executed batch behind. `plan.epoch`
// must already be released, because executing can destroy nodes of the batch.
//
//   exe            supplies the pools to allocate from and carries
//                  `last_is_cuda` across batches; re-pointed per segment on a
//                  multi-device batch.
//   fused_op       the scratch FusedOp segments are loaded into. Compilation
//                  bound its context to this object, so it has to be the same
//                  one that was compiled.
//   vars           the Vars the caller asked for, checked to be backed on the
//                  way out.
//   device_sync    wait for every device this batch launched on before
//                  returning.
//   entry_device   the device the caller was on, restored on the way out.
//                  -1 when not running on an accelerator.
void run_exec_plan(Executor& exe, ExecPlan& plan, FusedOp& fused_op,
                   vector<Var*>& vars, bool device_sync, int entry_device);

// Clear process-global and thread-local PreparedCodeEntryCache entries.
void prepared_code_entry_cache_clear() noexcept;

// Wait for any accelerator devices with asynchronously submitted work that
// has not yet been synchronized (e.g. explicit CUDA runs submitted while
// use_cuda=0 before a global sync_all(true) barrier).
void sync_outstanding_accelerator_devices();
uint64 pending_outstanding_accelerator_devices();
void clear_outstanding_accelerator_devices(uint64 synced);
void publish_outstanding_accelerator_devices(uint64 devices) noexcept;

// Shared work-completion and launch-attribution guard for direct accelerator
// launches outside `run_exec_plan` (single-op fast paths, eager C++ kernels,
// ROCm/CUDA direct dispatches).
//
// Call `begin_compute(device)` immediately before enqueueing work once the
// caller holds executor ownership and has selected the device (and any PTDS
// relay). Explicit arming prevents allocation-only or declined fast paths from
// falsely publishing work, while the destructor guarantees outstanding-device
// publication and compute-stream handoff release on both normal return and
// exceptions.
struct DirectLaunchScope {
    uint64 touched_devices = 0;
    bool need_release = false;

    DirectLaunchScope() = default;
    ~DirectLaunchScope() noexcept { finish_noexcept(); }

    BackendStream begin_compute(Device device, bool acquire_stream = true) {
#ifdef HAS_ACCELERATOR
        if (acquire_stream && !backend_compute_stream_owned_here())
            backend_compute_stream_acquire();
        BackendStream stream = backend_stream(device, BackendStreamKind::Compute);
        if (device.backend != BackendId::Cpu
                && device.index >= 0 && device.index < 64) {
            touched_devices |= 1ull << device.index;
            need_release = true;
            record_active_launch(stream);
        }
        return stream;
#else
        (void)acquire_stream;
        return BackendStream{device, nullptr};
#endif
    }

    // Checked completion for normal execution paths: on handoff failure,
    // synchronizes the launched devices first so the next executor thread
    // cannot observe unsynchronized work, then rethrows the original error.
    void complete() {
#ifdef HAS_ACCELERATOR
        if (!touched_devices) return;
        const uint64 mask = touched_devices;
        const bool release = need_release;
        touched_devices = 0;
        need_release = false;
        publish_outstanding_accelerator_devices(mask);
        if (release && !graph_capture_active()) {
            try {
                backend_compute_stream_release(mask);
            } catch (...) {
                try {
                    sync_devices(mask);
                } catch (const std::exception& sync_error) {
                    LOGe << "Direct launch fallback sync failed:" << sync_error.what();
                } catch (...) {
                    LOGe << "Direct launch fallback sync failed with unknown error";
                }
                throw;
            }
        }
#endif
    }

    // Non-throwing cleanup for destructor / exception unwinding so an active
    // exception is never replaced by std::terminate.
    void finish_noexcept() noexcept {
#ifdef HAS_ACCELERATOR
        if (!touched_devices) return;
        const uint64 mask = touched_devices;
        const bool release = need_release;
        touched_devices = 0;
        need_release = false;
        publish_outstanding_accelerator_devices(mask);
        if (release && !graph_capture_active()) {
            try {
                backend_compute_stream_release(mask);
            } catch (const std::exception& error) {
                LOGe << "Direct launch compute handoff failed:" << error.what();
                try {
                    sync_devices(mask);
                } catch (const std::exception& sync_error) {
                    LOGe << "Direct launch fallback sync failed:" << sync_error.what();
                } catch (...) {
                    LOGe << "Direct launch fallback sync failed with unknown error";
                }
            } catch (...) {
                LOGe << "Direct launch compute handoff failed with unknown error";
                try {
                    sync_devices(mask);
                } catch (const std::exception& sync_error) {
                    LOGe << "Direct launch fallback sync failed:" << sync_error.what();
                } catch (...) {
                    LOGe << "Direct launch fallback sync failed with unknown error";
                }
            }
        }
#endif
    }

    DirectLaunchScope(const DirectLaunchScope&) = delete;
    DirectLaunchScope& operator=(const DirectLaunchScope&) = delete;
};

// Fast unified execution path for a single ready CUDA op (both training and
// inference, preserving all autograd edges, stream handoff, error reporting,
// and device sync). Returns true if handled, false to fall back to full plan.
bool try_run_single_cuda_op_fast(
    Executor& exe, Op* op, const vector<Var*>& vars,
    bool device_sync, bool weak_sync, int entry_device);

// Opt-in Ready-Input Direct Dispatch: execute a ready native CUDA OpType::other
// op inline at the tail of Op::init() without queuing into BFS/ExecPlan.
// Default is 0 (preserves batch coalescing); mode 1 enables training-safe eager
// overlap while keeping Op attached to out->input() so autograd and
// saved_storage_versions remain 100% intact.
bool try_eager_dispatch_cuda_other_op(Op* op);
int64 eager_other_dispatch_count();

// Materialize an eligible storage-view Op inline at the tail of Op::init() when
// its single source input already has resident storage on the matching backend
// and device. Finishes the op and output immediately while keeping the op in
// output->_inputs for autograd whenever the output requires gradients.
bool try_eager_materialize_storage_view(Op* op);
int64 eager_storage_view_count();

// Unified Precompiled Single-Op Fast-Track (shared by parallel_compiler,
// run_exec_plan, try_run_single_cuda_op_fast, tier0_ops, and front-door
// bindings so guard validation, stream handoff, and kernel launch live ONCE
// in core).
bool can_precompiled_direct_dispatch_in_plan(Op* op, BackendId exec_backend);
bool can_precompiled_cast_reduce_in_plan(Op* op0, Op* op1, BackendId exec_backend);
bool try_launch_precompiled_single_cuda_op(Op* op);
int64 precompiled_in_plan_dispatch_count();
int64 precompiled_direct_dispatch_count();

// Shared core direct-dispatch guard & precompiled CUDA launchers.
// Validates runtime flags, capture, rematerialization, tracing, profiling,
// async inflight, autograd/stop_grad, contiguity, placement, device, and
// storage offset ONCE in core rather than duplicating across py_fast_*.cc.
bool can_direct_dispatch_cuda_env(bool require_no_grad = true);
bool can_direct_dispatch_cuda_var(Var* v, int& dev_id,
                                  bool check_stop_grad = true,
                                  bool require_zero_offset = true);
VarPtr try_direct_dispatch_cuda_unary(Var* x, int op_id, float p0, float p1,
                                      int flags, bool allow_large = false,
                                      bool non_blocking_entry = false);
VarPtr try_direct_dispatch_cuda_binary(Var* x, Var* y, int op_id);
VarPtr try_direct_dispatch_cuda_bitwise(Var* x, Var* y, int op_id);
VarPtr try_direct_dispatch_cuda_predicate(Var* x, int op_id);
VarPtr try_direct_dispatch_cuda_compare(Var* x, Var* y, int op_id);
VarPtr try_direct_dispatch_cuda_where(Var* cond, Var* a, Var* b);
VarPtr try_direct_dispatch_cuda_clone(Var* x);

} // jittor
