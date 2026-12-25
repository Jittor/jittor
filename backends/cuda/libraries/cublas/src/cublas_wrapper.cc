// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <mutex>
#include <unordered_map>
#include "cublas_wrapper.h"
#include "stream_compat.h"
#include "runtime/device.h"
#include "runtime/cuda_streams.h"
#include "runtime/backend_streams.h"
#include "runtime/graph_capture.h"

namespace jittor {

namespace {
struct CublasPrimaryHandleEntry {
    int device = -1;
    cublasHandle_t handle = nullptr;
    int8_t atomics_deterministic = -1;
};

void cublas_destroy_primary_handle(cublasHandle_t h, int device) {
    if (!h) return;
    PrimaryCtxCleanupScope ctx_scope(device);
    if (ctx_scope.active) {
        peekCudaErrorsAlways(cublasDestroy(h));
    }
}
} // namespace

cublasHandle_t cublas_handle;
// Cached cuBLAS handles and workspaces exclusively belong to each device's
// primary CUDA context; secondary CUcontexts are rejected fail-closed in
// `cublas_bind_stream()` via `cuda_assert_primary_context()`.
static std::mutex cublas_handles_mu;
static vector<cublasHandle_t> cublas_handles;
// Dedicated per-device primary-context handle for non-owning external streams
// (`_ExternalStream`), rebound via `cublasSetStream` without unbounded caching.
static vector<CublasPrimaryHandleEntry> cublas_ext_handles;
static vector<uint64> cublas_stream_binds;

// The stream each primary default handle is bound to.
static vector<cudaStream_t> cublas_bound_streams;
// Per-owned-user-stream primary-context cuBLAS handles so concurrent owned
// user streams never serialize or race on a single handle's internal workspace.
static std::unordered_map<uint64, CublasPrimaryHandleEntry> cublas_user_handles;
static bool cublas_destroy_cb_registered = false;

static void cublas_on_user_stream_destroy(int device, uint64 stream_handle) {
    CublasPrimaryHandleEntry entry{};
    entry.device = device;
    {
        std::lock_guard<std::mutex> lock(cublas_handles_mu);
        auto it = cublas_user_handles.find(stream_handle);
        if (it == cublas_user_handles.end()) return;
        entry = it->second;
        cublas_user_handles.erase(it);
        if (cublas_handle == entry.handle) cublas_handle = nullptr;
    }
    cublas_destroy_primary_handle(entry.handle, entry.device);
}
#ifndef IS_ROCM
// Per-device cached atomics mode (-1 unset, 0 allowed, 1 not allowed).
static vector<int8_t> cublas_atomics_deterministic;

static void cublas_apply_atomics_mode_handle(cublasHandle_t h, int device, int8_t& cached) {
    const int8_t want = backend_deterministic_algorithms_enabled() ? 1 : 0;
    if (cached == want) return;
    const cublasAtomicsMode_t mode =
        want ? CUBLAS_ATOMICS_NOT_ALLOWED : CUBLAS_ATOMICS_ALLOWED;
    checkCudaErrors(cublasSetAtomicsMode(h, mode));
    cublasAtomicsMode_t actual = mode;
    checkCudaErrors(cublasGetAtomicsMode(h, &actual));
    CHECK(actual == mode)
        << "cuBLAS atomics mode readback mismatch on device" << device;
    cached = want;
}

static void cublas_apply_atomics_mode(int device) {
    if ((int)cublas_atomics_deterministic.size() <= device)
        cublas_atomics_deterministic.resize(device + 1, -1);
    cublas_apply_atomics_mode_handle(
        cublas_handles[device], device, cublas_atomics_deterministic[device]);
}
#endif

// A workspace of the handle's own, once a device graph is recorded. Left on
// its default pool, cuBLAS took a new block for it while the stream was being
// captured, and the device graph held 32 MiB more than the same graph without
// its matmuls (BERT-base inference, automatically replayed: 944 MiB against
// 912). Outside a recording the default pool costs nothing measurable, so a
// process that never records does not pay for this one either.
struct CublasWorkspace { void* ptr = nullptr; size_t bytes = 0; };
static vector<CublasWorkspace> cublas_workspaces;

static void cublas_set_workspace(int device) {
    if ((int)cublas_workspaces.size() <= device) cublas_workspaces.resize(device + 1);
    auto& ws = cublas_workspaces[device];
    if (!ws.ptr) {
        int major = 0;
        checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        const size_t default_bytes = (size_t)(major >= 9 ? 32 : 4) << 20;
        size_t bytes = default_bytes;
        if (major == 8) {
            int minor = 0;
            checkCudaErrors(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
            // With 4 MiB, some FP32 GEMMs on Ada use an in-kernel split-K
            // reduction. More workspace lets cuBLAS reduce the partials in a
            // separate kernel, roughly halving time on narrow, long-K GEMMs.
            if (minor == 9) bytes = size_t{8} << 20;
        }
        auto status = cudaMalloc(&ws.ptr, bytes);
        if (status == cudaErrorMemoryAllocation && bytes > default_bytes) {
            cudaGetLastError();
            bytes = default_bytes;
            status = cudaMalloc(&ws.ptr, bytes);
        }
        checkCudaErrors(status);
        ws.bytes = bytes;
    }
    checkCudaErrors(cublasSetWorkspace(cublas_handles[device], ws.ptr, ws.bytes));
}

static void cublas_switch_device(int device) {
    if ((int)cublas_handles.size() <= device) {
        cublas_handles.resize(device + 1, nullptr);
    }
    if (!cublas_handles[device]) {
        checkCudaErrors(cublasCreate(&cublas_handles[device]));
        // Every library handle must agree with jittor's own launches on the
        // stream; see `compute_stream` in backends/cuda/runtime/driver.cc.
        // `cudaStreamPerThread` does not synchronise with the legacy stream,
        // so a handle left on the default would race with no error.
        checkCudaErrors(cublasSetStream(cublas_handles[device], cudaStreamPerThread));
        if ((int)cublas_bound_streams.size() <= device) cublas_bound_streams.resize(device + 1, nullptr);
        cublas_bound_streams[device] = cudaStreamPerThread;
#ifndef IS_ROCM
        cublas_apply_atomics_mode(device);
#endif
        LOGv << "cublasCreate finished for device" << device << (void*)cublas_handles[device];
    }
    cublas_handle = cublas_handles[device];
}

cublasHandle_t cublas_bind_stream() {
    cuda_assert_primary_context(-1);
    int device = current_device();
    cuda_assert_primary_context(device);
    auto stream = (cudaStream_t)cuda_compute_stream(device);
    std::lock_guard<std::mutex> lock(cublas_handles_mu);
    if (PREDICT_BRANCH_NOT_TAKEN(stream != cudaStreamPerThread)) {
        const uint64 key = reinterpret_cast<uint64>(stream);
        cublasHandle_t h = nullptr;
        if (cuda_user_stream_is_owned(device, key)) {
            auto it = cublas_user_handles.find(key);
            if (it != cublas_user_handles.end() && it->second.device != device) {
                CublasPrimaryHandleEntry stale = it->second;
                cublas_user_handles.erase(it);
                cublas_destroy_primary_handle(stale.handle, stale.device);
                it = cublas_user_handles.end();
            }
            if (it == cublas_user_handles.end()) {
                if (!cublas_destroy_cb_registered) {
                    register_cuda_user_stream_destroy_callback(&cublas_on_user_stream_destroy);
                    cublas_destroy_cb_registered = true;
                }
                cublasHandle_t created = nullptr;
                checkCudaErrors(cublasCreate(&created));
                checkCudaErrors(cublasSetStream(created, stream));
                auto ins = cublas_user_handles.emplace(
                    key, CublasPrimaryHandleEntry{device, created, -1});
                it = ins.first;
            }
#ifndef IS_ROCM
            cublas_apply_atomics_mode_handle(
                it->second.handle, device, it->second.atomics_deterministic);
#endif
            h = it->second.handle;
        } else {
            // Non-owning external stream in the device primary context:
            // reuse a single bounded per-device primary handle rebound via cublasSetStream.
            if ((int)cublas_ext_handles.size() <= device)
                cublas_ext_handles.resize(device + 1);
            auto& ext = cublas_ext_handles[device];
            if (!ext.handle) {
                checkCudaErrors(cublasCreate(&ext.handle));
                ext.device = device;
                ext.atomics_deterministic = -1;
            }
            checkCudaErrors(cublasSetStream(ext.handle, stream));
#ifndef IS_ROCM
            cublas_apply_atomics_mode_handle(ext.handle, device, ext.atomics_deterministic);
#endif
            h = ext.handle;
        }
        cublas_handle = h;
        if ((int)cublas_stream_binds.size() <= device)
            cublas_stream_binds.resize(device + 1);
        cublas_stream_binds[device]++;
        return h;
    }
    cublas_switch_device(device);
    // Only when it changes: `cublasSetStream` puts the handle back on its
    // default workspace pool -- and a second `cublasSetWorkspace` with the
    // same buffer is then refused (CUBLAS_STATUS_INVALID_VALUE). The default
    // compute stream is cudaStreamPerThread.
    if ((int)cublas_bound_streams.size() <= device) cublas_bound_streams.resize(device + 1, nullptr);
    bool rebound = cublas_bound_streams[device] != stream;
    if (rebound) {
        checkCudaErrors(cublasSetStream(cublas_handle, stream));
        cublas_bound_streams[device] = stream;
    }
#ifndef IS_ROCM
    cublas_apply_atomics_mode(device);
#endif
    bool owned = device < (int)cublas_workspaces.size() && cublas_workspaces[device].ptr;
    if (owned) {
        if (rebound) cublas_set_workspace(device);
    } else {
        // Recordings are captured in relaxed mode, which allows the cudaMalloc.
        // Fail closed if `cudaStreamIsCapturing` itself reports an error.
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        checkCudaErrors(cudaStreamIsCapturing(stream, &status));
        if (status != cudaStreamCaptureStatusNone) cublas_set_workspace(device);
    }
    if ((int)cublas_stream_binds.size() <= device)
        cublas_stream_binds.resize(device + 1);
    cublas_stream_binds[device]++;
    return cublas_handle;
}

uint64 cublas_stream_bind_count(int device) {
    std::lock_guard<std::mutex> lock(cublas_handles_mu);
    return device >= 0 && device < (int)cublas_stream_binds.size()
        ? cublas_stream_binds[device] : 0;
}

uint64 cublas_cached_handle_count() {
    std::lock_guard<std::mutex> lock(cublas_handles_mu);
    uint64 total = cublas_user_handles.size();
    for (auto h : cublas_handles)
        if (h) ++total;
    for (const auto& ext : cublas_ext_handles)
        if (ext.handle) ++total;
    return total;
}

// Handle teardown is its own named step rather than an implicit consequence of
// static destruction order, and its failure path is written once: report, do
// not raise. All cached handles and workspaces belong to device primary
// contexts and tear down in their respective primary context cleanly.
void cublas_shutdown() {
    std::lock_guard<std::mutex> lock(cublas_handles_mu);
    for (auto& kv : cublas_user_handles) {
        cublas_destroy_primary_handle(kv.second.handle, kv.second.device);
    }
    cublas_user_handles.clear();
    for (auto& ext : cublas_ext_handles) {
        if (ext.handle) {
            cublas_destroy_primary_handle(ext.handle, ext.device);
        }
    }
    cublas_ext_handles.clear();
    for (int d = 0; d < (int)cublas_handles.size(); ++d) {
        auto h = cublas_handles[d];
        if (!h) continue;
        LOGv << "cublasDestroy:" << (void*)h;
        cublas_destroy_primary_handle(h, d);
    }
    cublas_handles.clear();
    cublas_stream_binds.clear();
    for (int d = 0; d < (int)cublas_workspaces.size(); ++d) {
        if (!cublas_workspaces[d].ptr) continue;
        PrimaryCtxCleanupScope ctx_scope(d);
        if (ctx_scope.active) {
            peekCudaErrorsAlways(cudaFree(cublas_workspaces[d].ptr));
        }
    }
    cublas_workspaces.clear();
    cublas_bound_streams.clear();
#ifndef IS_ROCM
    cublas_atomics_deterministic.clear();
#endif
    cublas_handle = nullptr;
    LOGv << "cublasDestroy finished";
}

struct cublas_initer {

inline ~cublas_initer() {
    cublas_shutdown();
}

} init;

} // jittor
