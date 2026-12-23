// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <atomic>
#include <dlfcn.h>
#include "common.cuh"
#include "runtime/backend_streams.h"

namespace jittor {
namespace fast_ops_detail {

namespace {
std::mutex g_scratch_mu;
FastOpsScratch g_scratch[16];

std::mutex g_lib_path_mu;
std::string g_lib_paths[3]; // 0=cublas, 1=cudnn, 2=cusolver
std::atomic<int> g_test_fail_scratch_event_record{0};
std::atomic<int> g_test_scratch_fallback_count{0};
std::atomic<int> g_test_scratch_wait_event_count{0};
constexpr uint64_t kScratchStreamMulti = ~uint64_t(0);
} // namespace

void* FastOpsScratch::ensure_buf(size_t bytes) {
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
            cudaFree(buf);
        }
        buf = nullptr;
        cap = 0;
        size_t alloc_sz = std::max<size_t>(bytes, 64 * 1024);
        if (cudaMalloc(&buf, alloc_sz) != cudaSuccess) return nullptr;
        cap = alloc_sz;
    }
    return buf;
}

void FastOpsScratch::wait_for_previous(int dev_id, cudaStream_t cur_stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    // Fail closed if stream capture status query itself fails.
    checkCudaErrors(cudaStreamIsCapturing(cur_stream, &status));
    const bool is_capturing = (status != cudaStreamCaptureStatusNone);
    if (needs_device_sync) {
        CHECK(!is_capturing)
            << "Cannot reuse unsynchronized shared CUDA scratch during CUDA graph capture";
        checkCudaErrors(cudaDeviceSynchronize());
        needs_device_sync = false;
        has_pending = false;
        last_stream_tag = 0;
    }
    // Pre-create `done_event` before launching scratch work so `record_done`
    // avoids late event allocation failures whenever possible.
    if (!done_event && !is_capturing) {
        if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            done_event = nullptr;
        }
    }
    if (!has_pending || is_capturing) return;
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
    if (!d_count) {
        if (cudaMalloc(&d_count, sizeof(int)) != cudaSuccess) return false;
    }
    if (!h_count) {
        if (cudaHostAlloc(&h_count, sizeof(int), cudaHostAllocDefault) != cudaSuccess) return false;
    }
    if (!d_range) {
        if (cudaMalloc(&d_range, 2 * sizeof(unsigned long long)) != cudaSuccess) return false;
    }
    if (!h_range) {
        if (cudaHostAlloc(&h_range, 2 * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess) return false;
    }
    return true;
}

std::mutex& scratch_mutex() { return g_scratch_mu; }
FastOpsScratch& device_scratch(int dev_id) { return g_scratch[dev_id]; }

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
