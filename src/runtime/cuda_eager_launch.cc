// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "runtime/cuda_eager_launch.h"

#if defined(IS_CUDA) && !defined(IS_COREX)
#include <atomic>
#include <cstring>
#include <exception>
#include "core/exec_runner.h"
#include "core/storage_version.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "mem/swap.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/cuda_streams.h"
#include "runtime/device.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/launch_diagnostics.h"
#include "runtime/profiler/profiler.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/runtime.h"
#include "runtime/tensor_placement.h"
#include "utils/flags.h"

namespace jittor {

DECLARE_FLAG(int, keep_graph);
bool state_capture_active();
TensorPlacement frontend_placement_request();

namespace {

constexpr size_t kMaxEagerLaunchVars = 16;

void write_err(char* err_buf, size_t err_buf_len, const char* msg) noexcept {
    if (!err_buf || err_buf_len == 0) return;
    if (!msg) {
        err_buf[0] = '\0';
        return;
    }
    std::strncpy(err_buf, msg, err_buf_len - 1);
    err_buf[err_buf_len - 1] = '\0';
}

bool check_eager_runtime_state(int dev_id) {
    if (!runtime_use_cuda() || accelerator_backend_id() != BackendId::Cuda)
        return false;
    if (keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    const auto ambient = current_tensor_placement();
    if (ambient.explicit_backend
            && (ambient.device.backend != BackendId::Cuda
                || ambient.device.index != dev_id))
        return false;
    if (current_device() != dev_id)
        return false;
    if (cuda_user_stream_get_current(dev_id) != 0)
        return false;
    if (cuda_stream_join_pending(0, dev_id) || cuda_stream_join_pending(1, dev_id))
        return false;
    return true;
}

bool validate_cuda_var_storage(const void* raw_var, int dev_id, size_t req_align,
                               size_t min_bytes, bool is_output,
                               void*& out_ptr, int64& out_bytes) {
    const auto* v = static_cast<const Var*>(raw_var);
    if (!v) return false;
    if (v->is_meta || v->borrowed_storage) return false;
    if (v->flag(VarFlags::_is_swapped)
            || v->flag(VarFlags::_kept)
            || v->flag(VarFlags::_execution_failed)
            || v->flag(VarFlags::_host_resident))
        return false;
    if (!v->is_finished()) return false;
    if (v->share_src != nullptr) return false;
    if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda()) return false;
    if (v->device_id != dev_id) return false;
    if (v->placement.explicit_backend
            && (v->placement.device.backend != BackendId::Cuda
                || v->placement.device.index != dev_id))
        return false;
    if (v->storage_offset_bytes != 0) return false;
    if (!v->is_contiguous()) return false;
    if (v->num <= 0 || v->size <= 0) return false;
    if (v->size != v->num * static_cast<int64>(v->dsize())) return false;
    if (static_cast<size_t>(v->size) < min_bytes) return false;
    if (v->storage_capacity_bytes >= 0
            && (v->storage_capacity_bytes < v->size
                || static_cast<size_t>(v->storage_capacity_bytes) < min_bytes))
        return false;
    if (is_output) {
        if (v->capture_owners != 0) return false;
        if (v->share_next != nullptr || v->share_prev != nullptr) return false;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(v->mem_ptr);
    if (req_align > 1 && (addr & (req_align - 1)) != 0) return false;
    out_ptr = v->mem_ptr;
    out_bytes = v->size;
    return true;
}

} // namespace
} // namespace jittor
#endif

extern "C" int jittor_cuda_eager_launch(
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
        size_t err_buf_len) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    using namespace jittor;
    if (err_buf && err_buf_len > 0) err_buf[0] = '\0';
    if (dev_id < 0 || dev_id >= 64 || !launch_fn)
        return kCudaEagerLaunchDeclined;
    if (n_inputs > kMaxEagerLaunchVars || n_outputs > kMaxEagerLaunchVars)
        return kCudaEagerLaunchDeclined;
    if ((n_inputs > 0 && !in_vars) || (n_outputs > 0 && !out_vars))
        return kCudaEagerLaunchDeclined;

    try {
        // Check frontend ContextVar placement before entering TryExecutorEntryScope
        // (mirrors py_fast_nvrtc_cublas.cc so no Python C-API runs under entry_mutex).
        const auto frontend_req = frontend_placement_request();
        if (frontend_req.explicit_backend
                && (frontend_req.device.backend != BackendId::Cuda
                    || frontend_req.device.index != dev_id))
            return kCudaEagerLaunchDeclined;

        if (!check_eager_runtime_state(dev_id))
            return kCudaEagerLaunchDeclined;

        TryExecutorEntryScope entry;
        if (!entry.owns)
            return kCudaEagerLaunchDeclined;

        // Recheck all volatile/async/stream/capture/device state inside the
        // executor-entry lock so no concurrent executor worker can race with
        // stream ownership or storage residency.
        if (!check_eager_runtime_state(dev_id))
            return kCudaEagerLaunchDeclined;
        if (!cuda_is_primary_context(dev_id))
            return kCudaEagerLaunchDeclined;

        void* in_ptrs[kMaxEagerLaunchVars] = {};
        void* out_ptrs[kMaxEagerLaunchVars] = {};
        int64 total_out_bytes = 0;

        for (size_t i = 0; i < n_inputs; ++i) {
            const size_t req_align = in_aligns ? in_aligns[i] : 1u;
            const size_t min_bytes = in_min_bytes ? in_min_bytes[i] : 0u;
            int64 in_bytes = 0;
            if (!validate_cuda_var_storage(in_vars[i], dev_id, req_align, min_bytes, false,
                                           in_ptrs[i], in_bytes))
                return kCudaEagerLaunchDeclined;
            try {
                check_backward_storage_read(
                    const_cast<Var*>(static_cast<const Var*>(in_vars[i])));
            } catch (...) {
                // Fall back to normal executor so standard saved-storage
                // version diagnostics are raised cleanly.
                return kCudaEagerLaunchDeclined;
            }
        }

        for (size_t i = 0; i < n_outputs; ++i) {
            const size_t req_align = out_aligns ? out_aligns[i] : 1u;
            const size_t min_bytes = out_min_bytes ? out_min_bytes[i] : 0u;
            int64 out_bytes = 0;
            if (!validate_cuda_var_storage(out_vars[i], dev_id, req_align, min_bytes, true,
                                           out_ptrs[i], out_bytes))
                return kCudaEagerLaunchDeclined;
            for (size_t j = 0; j < n_inputs; ++j) {
                if (out_vars[i] == in_vars[j] || out_ptrs[i] == in_ptrs[j])
                    return kCudaEagerLaunchDeclined;
            }
            for (size_t j = 0; j < i; ++j) {
                if (out_vars[i] == out_vars[j] || out_ptrs[i] == out_ptrs[j])
                    return kCudaEagerLaunchDeclined;
            }
            total_out_bytes += out_bytes;
        }

        const char* safe_name = (op_name && op_name[0]) ? op_name : "cuda_eager_launch";
        LaunchRecord launch;
        launch.origin = capture_launch_origin();
        std::strncpy(launch.name, safe_name, sizeof(launch.name) - 1);
        launch.name[sizeof(launch.name) - 1] = '\0';
        LaunchOperationScope launch_scope(launch);

        const Device device{BackendId::Cuda, dev_id};
        DirectLaunchScope launch_guard;
        const auto compute_stream = launch_guard.begin_compute(device, true);
        LaunchErrorScope error_scope(device, true,
                                     reinterpret_cast<uintptr_t>(compute_stream.handle));
        StepTraceDirectOpScope trace(launch.name, dev_id, total_out_bytes);

        const int rc = launch_fn(compute_stream.handle,
                                 in_ptrs, n_inputs,
                                 out_ptrs, n_outputs,
                                 user_ctx);
        launch_guard.complete();
        if (rc != 0)
            return rc < 0 ? rc : -1;
        return kCudaEagerLaunchOk;
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    } catch (...) {
        write_err(err_buf, err_buf_len, "unknown exception in jittor_cuda_eager_launch");
        return -1;
    }
#else
    (void)dev_id;
    (void)op_name;
    (void)in_vars;
    (void)n_inputs;
    (void)out_vars;
    (void)n_outputs;
    (void)in_aligns;
    (void)out_aligns;
    (void)in_min_bytes;
    (void)out_min_bytes;
    (void)launch_fn;
    (void)user_ctx;
    if (err_buf && err_buf_len > 0) err_buf[0] = '\0';
    return jittor::kCudaEagerLaunchDeclined;
#endif
}
