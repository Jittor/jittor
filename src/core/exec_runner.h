// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "core/exec_plan.h"
#include "core/executor.h"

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

// Wait for any accelerator devices with asynchronously submitted work that
// has not yet been synchronized (e.g. explicit CUDA runs submitted while
// use_cuda=0 before a global sync_all(true) barrier).
void sync_outstanding_accelerator_devices();
uint64 pending_outstanding_accelerator_devices();
void clear_outstanding_accelerator_devices(uint64 synced);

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

} // jittor
