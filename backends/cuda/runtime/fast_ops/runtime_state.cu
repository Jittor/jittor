// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <atomic>
#include <dlfcn.h>
#include "common.cuh"
#include "mem/allocator.h"
#include "runtime/backend_streams.h"

namespace jittor {
namespace fast_ops_detail {

namespace {
constexpr int kMaxFastOpsDevices = 16;
std::mutex g_scratch_mu[kMaxFastOpsDevices];
FastOpsScratch g_scratch[kMaxFastOpsDevices];
std::once_flag g_scratch_gc_hook_once;

struct FastOpsCudaDriverApi {
    int (*ctx_get_current)(void**) = nullptr;
    int (*ctx_get_device)(int*) = nullptr;
    int (*primary_ctx_get_state)(int, unsigned int*, int*) = nullptr;

    FastOpsCudaDriverApi() {
        // Resolve driver symbols from an explicit libcuda handle: Jittor loads
        // libcuda.so.1 with RTLD_LOCAL, so RTLD_DEFAULT misses these symbols.
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!lib) lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = RTLD_DEFAULT;
        ctx_get_current = reinterpret_cast<int (*)(void**)>(dlsym(lib, "cuCtxGetCurrent"));
        ctx_get_device = reinterpret_cast<int (*)(int*)>(dlsym(lib, "cuCtxGetDevice"));
        primary_ctx_get_state = reinterpret_cast<int (*)(int, unsigned int*, int*)>(
            dlsym(lib, "cuDevicePrimaryCtxGetState"));
    }

    static const FastOpsCudaDriverApi& instance() {
        static const FastOpsCudaDriverApi api;
        return api;
    }
};

void gc_release_fast_ops_scratch() {
    if (capture_hold_active.load(std::memory_order_acquire))
        return;
    int caller_dev = -1;
    const CallerDeviceQuery dev_query = query_bound_cuda_device_no_bind(caller_dev);
    const auto allow_blocking_sync = [&](int dev) noexcept {
        if (dev_query == CallerDeviceQuery::Bound) return dev == caller_dev;
        if (dev_query == CallerDeviceQuery::Unbound) return true;
        return false; // Unknown driver state: conservative, never block.
    };
    for (int dev = 0; dev < kMaxFastOpsDevices; ++dev) {
        std::unique_lock<std::mutex> lk(g_scratch_mu[dev], std::try_to_lock);
        if (!lk.owns_lock()) continue;
        if (capture_hold_active.load(std::memory_order_acquire))
            return;
        auto& sc = g_scratch[dev];
        if (!sc.buf || sc.current_borrow_capturing) continue;
        PrimaryCtxCleanupScope ctx_scope(dev);
        if (!ctx_scope.active) continue;
        // Query PTDS directly without calling fast_ops_stream(dev), avoiding any
        // indirect read of non-atomic graph capture state.
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &cap_status) != cudaSuccess
                || cap_status != cudaStreamCaptureStatusNone) {
            cudaGetLastError();
            continue;
        }
        if (capture_hold_active.load(std::memory_order_acquire))
            return;
        if (sc.needs_device_sync) {
            if (!allow_blocking_sync(dev)) continue;
            if (cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            sc.needs_device_sync = false;
            sc.has_pending = false;
            sc.last_stream_tag = 0;
        } else if (sc.has_pending) {
            cudaError_t err = cudaSuccess;
            if (sc.done_event) {
                err = cudaEventQuery(sc.done_event);
                if (err == cudaErrorNotReady) {
                    // Only block on the active device's pending scratch event
                    // (or when the caller has no bound CUDA context).
                    if (!allow_blocking_sync(dev)) continue;
                    err = cudaEventSynchronize(sc.done_event);
                }
            } else {
                if (!allow_blocking_sync(dev)) continue;
                if (capture_hold_active.load(std::memory_order_acquire))
                    return;
                err = cudaDeviceSynchronize();
            }
            if (err != cudaSuccess) {
                cudaGetLastError();
                if (err == cudaErrorCudartUnloading) {
                    sc.buf = nullptr;
                    sc.cap = 0;
                    sc.has_pending = false;
                    sc.last_stream_tag = 0;
                    continue;
                }
                if (!allow_blocking_sync(dev)) {
                    sc.needs_device_sync = true;
                    continue;
                }
                if (capture_hold_active.load(std::memory_order_acquire))
                    return;
                err = cudaDeviceSynchronize();
                if (err != cudaSuccess) {
                    cudaGetLastError();
                    sc.needs_device_sync = true;
                    continue;
                }
            }
            sc.has_pending = false;
            sc.last_stream_tag = 0;
        }
        if (capture_hold_active.load(std::memory_order_acquire))
            return;
        cudaError_t free_err = cudaFree(sc.buf);
        if (free_err != cudaSuccess) {
            cudaGetLastError();
            if (free_err == cudaErrorCudartUnloading) {
                sc.buf = nullptr;
                sc.cap = 0;
            }
            continue;
        }
        sc.buf = nullptr;
        sc.cap = 0;
    }
}

void ensure_fast_ops_scratch_gc_hook() {
    std::call_once(g_scratch_gc_hook_once, []() {
        (void)FastOpsCudaDriverApi::instance();
        register_pinned_gc_hook(&gc_release_fast_ops_scratch);
    });
}

std::mutex g_lib_path_mu;
std::string g_lib_paths[3]; // 0=cublas, 1=cudnn, 2=cusolver
std::atomic<int> g_test_fail_scratch_event_record{0};
std::atomic<int> g_test_scratch_fallback_count{0};
std::atomic<int> g_test_scratch_wait_event_count{0};
constexpr uint64_t kScratchStreamMulti = ~uint64_t(0);
} // namespace

void* FastOpsScratch::ensure_buf(size_t bytes) {
    // Never hand out shared mutable scratch during CUDA graph capture: captured
    // graphs would bake in a raw pointer that can neither be safely reclaimed
    // nor fenced against concurrent eager callers on replay.
    if (current_borrow_capturing) return nullptr;
    ensure_fast_ops_scratch_gc_hook();
    if (bytes == 0) bytes = 256;
    if (bytes > cap) {
        if (buf) {
            if (needs_device_sync) {
                cudaError_t err = cudaDeviceSynchronize();
                if (err != cudaSuccess) {
                    cudaGetLastError();
                    return nullptr;
                }
                needs_device_sync = false;
                has_pending = false;
                last_stream_tag = 0;
            } else if (has_pending) {
                cudaError_t err = done_event
                    ? cudaEventSynchronize(done_event)
                    : cudaDeviceSynchronize();
                if (err != cudaSuccess) {
                    cudaGetLastError();
                    if (err == cudaErrorCudartUnloading) {
                        buf = nullptr;
                        cap = 0;
                        has_pending = false;
                        last_stream_tag = 0;
                        return nullptr;
                    }
                    err = cudaDeviceSynchronize();
                    if (err != cudaSuccess) {
                        cudaGetLastError();
                        needs_device_sync = true;
                        return nullptr;
                    }
                }
                has_pending = false;
                last_stream_tag = 0;
            }
            cudaError_t free_err = cudaFree(buf);
            if (free_err != cudaSuccess) {
                cudaGetLastError();
                if (free_err == cudaErrorCudartUnloading) {
                    buf = nullptr;
                    cap = 0;
                }
                // Preserve ownership of `buf` on unexpected operational free
                // failure rather than dropping and leaking it.
                return nullptr;
            }
        }
        buf = nullptr;
        cap = 0;
        size_t alloc_sz = std::max<size_t>(bytes, 64 * 1024);
        if (cudaMalloc(&buf, alloc_sz) != cudaSuccess) {
            cudaGetLastError();
            buf = nullptr;
            return nullptr;
        }
        cap = alloc_sz;
    }
    return buf;
}

void FastOpsScratch::wait_for_previous(int dev_id, cudaStream_t cur_stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    // Fail closed if stream capture status query itself fails.
    checkCudaErrors(cudaStreamIsCapturing(cur_stream, &status));
    const bool is_capturing = (status != cudaStreamCaptureStatusNone);
    if (is_capturing) {
        // Reject capturing borrows cleanly via ensure_buf/ensure_counts without
        // throwing here (so ScratchStreamGuard's destructor always resets state).
        current_borrow_capturing = true;
        return;
    }
    current_borrow_capturing = false;
    if (needs_device_sync) {
        checkCudaErrors(cudaDeviceSynchronize());
        needs_device_sync = false;
        has_pending = false;
        last_stream_tag = 0;
    }
    // Pre-create `done_event` before launching scratch work so `record_done`
    // avoids late event allocation failures whenever possible.
    if (!done_event) {
        if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            done_event = nullptr;
        }
    }
    if (!has_pending) return;
    // Compare globally unique monotonic stream tokens: per-thread PTDS tags
    // distinguish host threads, owned-stream tags (`gen << 1`) distinguish
    // lifetimes across recycled pointers, and non-owning external streams
    // (`kScratchStreamMulti`) NEVER skip `cudaStreamWaitEvent`.
    const uint64_t cur_tag = cuda_active_compute_stream_tag(dev_id);
    const bool same_stream = (cur_tag != kScratchStreamMulti && cur_tag == last_stream_tag);
    if (same_stream) return;
    if (done_event) {
        checkCudaErrors(cudaStreamWaitEvent(cur_stream, done_event, 0));
        g_test_scratch_wait_event_count.fetch_add(1, std::memory_order_relaxed);
    } else {
        checkCudaErrors(cudaDeviceSynchronize());
        has_pending = false;
        last_stream_tag = 0;
    }
}

void FastOpsScratch::record_done(int dev_id, cudaStream_t cur_stream) {
    current_borrow_capturing = false;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(cur_stream, &status);
    if (cap_err == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        return;
    }
    if (cap_err != cudaSuccess) {
        cudaGetLastError();
        has_pending = false;
        last_stream_tag = 0;
        needs_device_sync = true;
        return;
    }
    const int fail_mode = g_test_fail_scratch_event_record.load(std::memory_order_acquire);
    if (!done_event && fail_mode == 0) {
        if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            done_event = nullptr;
        }
    }
    if (fail_mode == 0 && done_event && cudaEventRecord(done_event, cur_stream) == cudaSuccess) {
        last_stream_tag = cuda_active_compute_stream_tag(dev_id);
        has_pending = true;
        return;
    }
    // Fail closed: never discard pending work or retain a stale `done_event`.
    // Synchronize `cur_stream` immediately; if even that fails, require a
    // device-wide synchronize before the next borrower touches scratch.
    cudaGetLastError();
    has_pending = false;
    last_stream_tag = 0;
    g_test_scratch_fallback_count.fetch_add(1, std::memory_order_relaxed);
    if (fail_mode == 2 || cudaStreamSynchronize(cur_stream) != cudaSuccess) {
        cudaGetLastError();
        needs_device_sync = true;
    }
}

bool FastOpsScratch::ensure_counts() {
    if (current_borrow_capturing) return false;
    if (!d_count) {
        if (cudaMalloc(&d_count, sizeof(int)) != cudaSuccess) {
            cudaGetLastError();
            d_count = nullptr;
            return false;
        }
    }
    if (!h_count) {
        if (cudaHostAlloc(&h_count, sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            h_count = nullptr;
            return false;
        }
    }
    if (!d_range) {
        if (cudaMalloc(&d_range, 2 * sizeof(unsigned long long)) != cudaSuccess) {
            cudaGetLastError();
            d_range = nullptr;
            return false;
        }
    }
    if (!h_range) {
        if (cudaHostAlloc(&h_range, 2 * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            h_range = nullptr;
            return false;
        }
    }
    return true;
}

void ensure_cuda_driver_api_loaded() noexcept {
    (void)FastOpsCudaDriverApi::instance();
}

int cuda_ctx_get_current(void** out_ctx) noexcept {
    if (!out_ctx) return -1;
    *out_ctx = nullptr;
    const auto& api = FastOpsCudaDriverApi::instance();
    if (!api.ctx_get_current) return -1;
    return api.ctx_get_current(out_ctx);
}

CallerDeviceQuery query_bound_cuda_device_no_bind(int& out_dev) noexcept {
    out_dev = -1;
    const auto& api = FastOpsCudaDriverApi::instance();
    if (!api.ctx_get_current || !api.ctx_get_device)
        return CallerDeviceQuery::Unknown;
    void* cur = nullptr;
    const int cur_rc = api.ctx_get_current(&cur);
    constexpr int kCudaSuccess = 0;
    constexpr int kCudaErrorNotInitialized = 3;
    constexpr int kCudaErrorDeinitialized = 4;
    if (cur_rc == kCudaErrorNotInitialized || cur_rc == kCudaErrorDeinitialized)
        return CallerDeviceQuery::Unbound;
    if (cur_rc != kCudaSuccess)
        return CallerDeviceQuery::Unknown;
    if (!cur)
        return CallerDeviceQuery::Unbound;
    int dev = -1;
    if (api.ctx_get_device(&dev) != kCudaSuccess || dev < 0)
        return CallerDeviceQuery::Unknown;
    out_dev = dev;
    return CallerDeviceQuery::Bound;
}

bool is_primary_ctx_confirmed_inactive_or_terminal(int dev) noexcept {
    if (dev < 0) return true;
    const auto& api = FastOpsCudaDriverApi::instance();
    if (!api.primary_ctx_get_state) return false;
    unsigned int flags = 0;
    int active = 0;
    const int rc = api.primary_ctx_get_state(dev, &flags, &active);
    constexpr int kCudaSuccess = 0;
    constexpr int kCudaErrorNotInitialized = 3;
    constexpr int kCudaErrorDeinitialized = 4;
    if (rc == kCudaErrorNotInitialized || rc == kCudaErrorDeinitialized)
        return true;
    return rc == kCudaSuccess && active == 0;
}

std::mutex& scratch_mutex(int dev_id) {
    CHECK(dev_id >= 0 && dev_id < kMaxFastOpsDevices)
        << "Invalid CUDA device id for fast_ops scratch: " << dev_id;
    return g_scratch_mu[dev_id];
}
FastOpsScratch& device_scratch(int dev_id) {
    CHECK(dev_id >= 0 && dev_id < kMaxFastOpsDevices)
        << "Invalid CUDA device id for fast_ops scratch: " << dev_id;
    return g_scratch[dev_id];
}

std::mutex& lib_path_mutex() { return g_lib_path_mu; }
const std::string& registered_lib_path(int kind) {
    static const std::string kEmpty;
    if (kind < 0 || kind >= 3) return kEmpty;
    return g_lib_paths[kind];
}

void* try_open_shared_lib(const std::string& custom, const char* const* names, int count) {
    if (!custom.empty()) {
        void* h = dlopen(custom.c_str(), RTLD_LAZY | RTLD_GLOBAL);
        if (h) return h;
    }
    for (int i = 0; i < count; ++i) {
        void* h = dlopen(names[i], RTLD_LAZY | RTLD_NOLOAD);
        if (h) return h;
    }
    for (int i = 0; i < count; ++i) {
        void* h = dlopen(names[i], RTLD_LAZY | RTLD_GLOBAL);
        if (h) return h;
    }
    return nullptr;
}

} // namespace fast_ops_detail

void cuda_fast_memcpy_d2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0 || dst == src) return;
    checkCudaErrors(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, fast_ops_detail::fast_ops_stream()));
}

void cuda_fast_set_lib_path(int kind, const char* path) {
    if (!path || !*path || kind < 0 || kind >= 3) return;
    std::lock_guard<std::mutex> lk(fast_ops_detail::lib_path_mutex());
    const_cast<std::string&>(fast_ops_detail::registered_lib_path(kind)) = path;
}

void cuda_fast_ops_test_set_fail_scratch_event_record(int fail_mode) {
    fast_ops_detail::g_test_fail_scratch_event_record.store(fail_mode, std::memory_order_release);
}

int cuda_fast_ops_test_scratch_fallback_count() {
    return fast_ops_detail::g_test_scratch_fallback_count.load(std::memory_order_acquire);
}

int cuda_fast_ops_test_scratch_wait_event_count() {
    return fast_ops_detail::g_test_scratch_wait_event_count.load(std::memory_order_acquire);
}

} // namespace jittor
