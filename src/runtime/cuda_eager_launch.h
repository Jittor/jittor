// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <cstddef>
#include <cstdint>
#include "core/common.h"

namespace jittor {

// Callback invoked by `jittor_cuda_eager_launch` while holding
// `TryExecutorEntryScope`, `DirectLaunchScope`, `LaunchOperationScope`,
// `LaunchErrorScope`, and `StepTraceDirectOpScope`.
//
// Returns 0 on success, or a negative error code on launch failure.
using CudaEagerLaunchFn = int (*)(void* cuda_stream,
                                  void* const* in_ptrs,
                                  size_t n_inputs,
                                  void* const* out_ptrs,
                                  size_t n_outputs,
                                  void* user_ctx);

constexpr int kCudaEagerLaunchOk = 0;
constexpr int kCudaEagerLaunchDeclined = 1;

} // namespace jittor

extern "C" {

// Supported core eager CUDA launch entry point for external CUDA kernel
// extensions (e.g. `fa2_d128_eager.cu`).
//
// Enforces:
// 1. Executor-entry serialization (`TryExecutorEntryScope`) around the entire
//    recheck + stream acquire + kernel launch + stream release transaction.
// 2. Rechecks runtime flags, async execution inflight, graph/step capture,
//    active device, primary CUDA context, user stream absence, and pending
//    side-stream joins inside the executor-entry lock.
// 3. Validates every input and output `Var*` for true CUDA physical residency
//    (`allocator->is_cuda()`), matching device & explicit placement, finished
//    state, zero storage offset, contiguity, alignment, storage capacity,
//    output non-aliasing, and backward saved-storage read guards.
//
// Returns:
//   0  (`kCudaEagerLaunchOk`)       -> launched and released cleanly
//   1  (`kCudaEagerLaunchDeclined`) -> preconditions not met; fall back safely
//  <0                               -> launch error (optional message in err_buf)
EXTERN_LIB int jittor_cuda_eager_launch(
    int dev_id,
    const char* op_name,
    const void* const* in_vars,
    size_t n_inputs,
    const void* const* out_vars,
    size_t n_outputs,
    const size_t* in_aligns,
    const size_t* out_aligns,
    const size_t* in_min_bytes,
    const size_t* out_min_bytes,
    jittor::CudaEagerLaunchFn launch_fn,
    void* user_ctx,
    char* err_buf,
    size_t err_buf_len);

} // extern "C"
