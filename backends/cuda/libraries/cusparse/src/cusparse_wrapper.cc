// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers:  Shizhan Lu <578752274@qq.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "stream_compat.h"
#include "cusparse_wrapper.h"
#include "runtime/device.h"
#include "runtime/cuda_streams.h"
#include <mutex>

namespace jittor {

cusparseHandle_t cusparse_handle;
// One handle per device; the global is the current device's. See
// cublas_wrapper.cc for why.
static vector<cusparseHandle_t> cusparse_handles;
static std::mutex handle_mutex;
static vector<uint64> cusparse_stream_binds;

static cusparseHandle_t cusparse_handle_for_device_locked(int device) {
    if ((int)cusparse_handles.size() <= device) cusparse_handles.resize(device+1, nullptr);
    if (!cusparse_handles[device]) {
        checkCudaErrors(cusparseCreate(&cusparse_handles[device]));
        // Every library handle must agree with jittor's own launches on the
        // stream; see `compute_stream` in backends/cuda/runtime/driver.cc.
        // `cudaStreamPerThread` does not synchronise with the legacy stream,
        // so a handle left on the default would race with no error.
        checkCudaErrors(cusparseSetStream(cusparse_handles[device], cudaStreamPerThread));
        LOGv << "cusparseCreate finished for device" << device << (void*)cusparse_handles[device];
    }
    return cusparse_handles[device];
}

static void cusparse_switch_device(int device) {
    std::lock_guard<std::mutex> lock(handle_mutex);
    cusparse_handle = cusparse_handle_for_device_locked(device);
}

cusparseHandle_t cusparse_bind_stream() {
    int device = current_device();
    std::lock_guard<std::mutex> lock(handle_mutex);
    auto handle = cusparse_handle_for_device_locked(device);
    cusparse_handle = handle;
    checkCudaErrors(cusparseSetStream(handle, cuda_compute_stream(device)));
    if ((int)cusparse_stream_binds.size() <= device)
        cusparse_stream_binds.resize(device + 1);
    cusparse_stream_binds[device]++;
    return handle;
}

uint64 cusparse_stream_bind_count(int device) {
    std::lock_guard<std::mutex> lock(handle_mutex);
    return device >= 0 && device < (int)cusparse_stream_binds.size()
        ? cusparse_stream_binds[device] : 0;
}

// See cublas_shutdown: report, never raise, and idempotent.
void cusparse_shutdown() {
    std::lock_guard<std::mutex> lock(handle_mutex);
    if (cusparse_handles.empty()) return;
    for (auto h : cusparse_handles) {
        if (!h) continue;
        LOGv << "cusparseDestroy:" <<  (void*)h;
        peekCudaErrorsAlways(cusparseDestroy(h));
    }
    cusparse_handles.clear();
    cusparse_stream_binds.clear();
    cusparse_handle = nullptr;
    LOGv << "cusparseDestroy finished";
}

struct cusparse_initer {

    inline cusparse_initer() {
        if (!get_device_count()) return;
        add_device_switch_hook(cusparse_switch_device);
    }

    inline ~cusparse_initer() {
        cusparse_shutdown();
    }

} init;

} // jittor
