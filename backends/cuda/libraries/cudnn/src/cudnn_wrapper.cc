// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <map>
#include <memory>
#include "stream_compat.h"
#include "cudnn_wrapper.h"
#include "runtime/device.h"
#include "cudnn_conv_plan.h"
#include "cache_device_scope.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, keep_graph);

cudnnHandle_t cudnn_handle = nullptr;
int max_cache_size = 100;
float max_workspace_ratio = 0.25;
int cudnn_benchmark = -1;

struct CudnnDeviceState {
    int device;
    cudnnHandle_t handle = nullptr;
    int64 total_ram = 0;
    uint64 binds = 0, plan_destroys = 0;
    ConvAlgoCache<cudnnConvolutionFwdAlgo_t> fwd;
    ConvAlgoCache<cudnnConvolutionBwdDataAlgo_t> bwdx;
    ConvAlgoCache<cudnnConvolutionBwdFilterAlgo_t> bwdw;
    ConvPlanCache plans;
    explicit CudnnDeviceState(int device) : device(device) {}
    ~CudnnDeviceState() {
        // Plans capture this device's handle; release their descriptors first.
        plans.clear();
        if (handle) {
            CacheDeviceScope scope(device, true);
            if (scope.active) peekCudaErrorsAlways(cudnnDestroy(handle));
        }
    }
};
static std::map<int, std::unique_ptr<CudnnDeviceState>> cudnn_devices;

static CudnnDeviceState& cudnn_state(int device) {
    auto found = cudnn_devices.find(device);
    if (found != cudnn_devices.end()) return *found->second;
    auto state = std::unique_ptr<CudnnDeviceState>(new CudnnDeviceState(device));
    auto* result = state.get();
    cudnn_devices.emplace(device, std::move(state));
    return *result;
}

static void cudnn_switch_device(int device) {
    auto& state = cudnn_state(device);
    if (!state.handle) {
        checkCudaErrors(cudnnCreate(&state.handle));
        // Every library handle must agree with jittor's own launches on the
        // stream; see `compute_stream` in backends/cuda/runtime/driver.cc.
        // `cudaStreamPerThread` does not synchronise with the legacy stream,
        // so a handle left on the default would race with no error.
        checkCudaErrors(cudnnSetStream(state.handle, cudaStreamPerThread));
        if (state.total_ram <= 0) {
            size_t free_bytes = 0, total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes > 0) {
                state.total_ram = static_cast<int64>(total_bytes);
            } else {
                cudaGetLastError();
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.totalGlobalMem > 0)
                    state.total_ram = static_cast<int64>(prop.totalGlobalMem);
                else
                    cudaGetLastError();
            }
        }
        LOGv << "cudnnCreate finished for device" << device;
    }
    cudnn_handle = state.handle;
}

cudnnHandle_t cudnn_bind_stream() {
    int device = current_device();
    cudnn_switch_device(device);
    auto& state = cudnn_state(device);
    checkCudaErrors(cudnnSetStream(state.handle, cuda_compute_stream(device)));
    state.binds++;
    return state.handle;
}

uint64 cudnn_stream_bind_count(int device) {
    ExecutorEntryScope entry;
    auto found = cudnn_devices.find(device);
    return found == cudnn_devices.end() ? 0 : found->second->binds;
}

ConvAlgoCache<cudnnConvolutionFwdAlgo_t>& cudnn_fwd_algo_cache() {
    return cudnn_state(current_device()).fwd;
}
ConvAlgoCache<cudnnConvolutionBwdDataAlgo_t>& cudnn_bwdx_algo_cache() {
    return cudnn_state(current_device()).bwdx;
}
ConvAlgoCache<cudnnConvolutionBwdFilterAlgo_t>& cudnn_bwdw_algo_cache() {
    return cudnn_state(current_device()).bwdw;
}
ConvPlanCache& conv_plan_cache() {
    return cudnn_state(current_device()).plans;
}

void initialize_conv_plan_owner(ConvPlanEntry& entry) {
    entry.device = current_device();
    entry.stream = cuda_compute_stream(entry.device);
    entry.destroy_counter = &cudnn_state(entry.device).plan_destroys;
}

int cudnn_algorithm_cache_size(int device) {
    ExecutorEntryScope entry;
    int size = 0;
    for (const auto& bank : cudnn_devices)
        if (device < 0 || bank.first == device)
            size += bank.second->fwd.size() + bank.second->bwdx.size() + bank.second->bwdw.size();
    return size;
}

void cudnn_clear_algorithm_cache(int device) {
    ExecutorEntryScope entry;
    for (auto& bank : cudnn_devices) {
        if (device >= 0 && bank.first != device) continue;
        bank.second->fwd.clear(); bank.second->bwdx.clear(); bank.second->bwdw.clear();
    }
}

int cudnn_plan_cache_size(int device) {
    ExecutorEntryScope entry;
    int size = 0;
    for (const auto& bank : cudnn_devices)
        if (device < 0 || bank.first == device)
            for (const auto& entry : bank.second->plans)
                if (entry.second.valid && entry.second.plan) size++;
    return size;
}

uint64 cudnn_plan_destroy_count(int device) {
    ExecutorEntryScope entry;
    uint64 count = 0;
    for (const auto& bank : cudnn_devices)
        if (device < 0 || bank.first == device) count += bank.second->plan_destroys;
    return count;
}

void cudnn_clear_plan_cache(int device) {
    ExecutorEntryScope entry;
    for (auto& bank : cudnn_devices)
        if (device < 0 || bank.first == device) bank.second->plans.clear();
}

void set_algorithm_cache_size(int size) {
    ExecutorEntryScope entry;
    USER_CHECK(size >= 0) << "cuDNN algorithm cache size must be nonnegative";
    max_cache_size = size;
    for (auto& bank : cudnn_devices) {
        if (bank.second->fwd.size() > (size_t)size) bank.second->fwd.clear();
        if (bank.second->bwdx.size() > (size_t)size) bank.second->bwdx.clear();
        if (bank.second->bwdw.size() > (size_t)size) bank.second->bwdw.clear();
    }
}

void set_max_workspace_ratio(float64 ratio) { max_workspace_ratio = ratio; }
void set_benchmark(int enabled) { cudnn_benchmark = enabled < 0 ? -1 : (enabled ? 1 : 0); }
int get_benchmark() { return cudnn_benchmark; }
bool cudnn_capture_benchmark_enabled() { return keep_graph == 2 && runtime_flag_no_grad(); }

int64 cudnn_workspace_limit() {
    if (max_workspace_ratio <= 0.0f) return 0;
    int device = current_device();
    auto& state = cudnn_state(device);
    if (state.total_ram <= 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.totalGlobalMem > 0) {
            state.total_ram = static_cast<int64>(prop.totalGlobalMem);
        } else {
            cudaGetLastError();
            if (mem_info.total_cuda_ram > 0) state.total_ram = mem_info.total_cuda_ram;
        }
    }
    if (state.total_ram <= 0) return 0;
    return static_cast<int64>(static_cast<double>(state.total_ram) * static_cast<double>(max_workspace_ratio));
}

void cudnn_shutdown() {
    cudnn_devices.clear();
    cudnn_handle = nullptr;
    LOGv << "cudnnDestroy finished";
}

struct cudnn_initer {
    ~cudnn_initer() { cudnn_shutdown(); }
} init;

} // namespace jittor
