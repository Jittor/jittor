// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include <map>
#include <mutex>
#include <set>
#include <vector>
#include "stream_compat.h"
#include "cudnn_wrapper.h"
#include "runtime/device.h"
#include "runtime/cuda_streams.h"
#include "cudnn_conv_plan.h"
#include "cache_device_scope.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, keep_graph);

thread_local cudnnHandle_t cudnn_handle = nullptr;
int max_cache_size = 100;
std::atomic<float> max_workspace_ratio{0.25f};
int cudnn_benchmark = -1;

struct CudnnDeviceState {
    cudnnHandle_t handle = nullptr;
    int64 total_ram = 0;
    uint64 binds = 0, plan_destroys = 0;
    ConvAlgoCache<cudnnConvolutionFwdAlgo_t> fwd;
    ConvAlgoCache<cudnnConvolutionBwdDataAlgo_t> bwdx;
    ConvAlgoCache<cudnnConvolutionBwdFilterAlgo_t> bwdw;
    // Backend descriptors capture a handle, unlike the legacy algorithm IDs.
    std::map<cudnnHandle_t, ConvPlanCache> plans;
};

static std::mutex cudnn_handles_mu;
static std::map<int, CudnnDeviceState> cudnn_devices;
static std::map<std::pair<int, uint64>, cudnnHandle_t> cudnn_user_handles;
static std::map<int, cudnnHandle_t> cudnn_ext_handles;

static void destroy_primary_handle(int device, cudnnHandle_t handle) {
    if (!handle) return;
    PrimaryCtxCleanupScope scope(device);
    if (scope.active) peekCudaErrorsAlways(cudnnDestroy(handle));
}

// The optional C++17 frontend DSOs register after their maps are constructed
// and detach before static destruction. A null handle means full teardown.
using FrontendCleanup = void (*)(cudnnHandle_t, void (*)(int, cudnnHandle_t));
static std::set<FrontendCleanup> frontend_caches;
extern "C" void jt_cudnn_register_cache(FrontendCleanup cleanup, bool attach) {
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    if (attach) frontend_caches.insert(cleanup);
    else if (frontend_caches.erase(cleanup)) cleanup(nullptr, destroy_primary_handle);
}

static void cudnn_on_user_stream_destroy(int device, uint64 key) {
    ExecutorEntryScope entry;
    ConvPlanCache plans;
    cudnnHandle_t handle;
    {
        std::lock_guard<std::mutex> lock(cudnn_handles_mu);
        auto it = cudnn_user_handles.find({device, key});
        if (it == cudnn_user_handles.end()) return;
        handle = it->second;
        cudnn_user_handles.erase(it);
        // A failed first bind can leave an empty slot. Null is reserved
        // for clearing every frontend cache, never a single stream.
        if (!handle) return;
        if (cudnn_handle == handle) cudnn_handle = nullptr;
        auto dev_it = cudnn_devices.find(device);
        if (dev_it != cudnn_devices.end()) {
            auto& banks = dev_it->second.plans;
            auto bank = banks.find(handle);
            if (bank != banks.end()) {
                plans.swap(bank->second);
                banks.erase(bank);
            }
        }
        for (auto cleanup : frontend_caches) cleanup(handle, destroy_primary_handle);
    }
    // Plan destruction can drop and reacquire the GIL during device waits.
    plans.clear();
    destroy_primary_handle(device, handle);
}

cudnnHandle_t cudnn_bind_stream() {
    cuda_assert_primary_context(-1);
    int device = current_device();
    cuda_assert_primary_context(device);
    auto stream = cuda_compute_stream(device);
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    auto& state = cudnn_devices[device];
    if (!state.total_ram) {
        cudaDeviceProp prop{};
        checkCudaErrors(cudaGetDeviceProperties(&prop, device));
        state.total_ram = static_cast<int64>(prop.totalGlobalMem);
    }
    auto* slot = &state.handle;
    bool external = false;
    if (PREDICT_BRANCH_NOT_TAKEN(stream != cudaStreamPerThread)) {
        const uint64 key = reinterpret_cast<uint64>(stream);
        if (cuda_user_stream_is_owned(device, key)) {
            static bool registered = false;
            if (!registered) {
                register_cuda_user_stream_destroy_callback(cudnn_on_user_stream_destroy);
                registered = true;
            }
            slot = &cudnn_user_handles[{device, key}];
        } else {
            // External streams have no destroy callback. Rebind one handle
            // per device for submissions serialized by the executor.
            slot = &cudnn_ext_handles[device];
            external = true;
        }
    }
    if (!*slot) {
        cudnnHandle_t created = nullptr;
        checkCudaErrors(cudnnCreate(&created));
        auto status = cudnnSetStream(created, stream);
        if (status != CUDNN_STATUS_SUCCESS) {
            peekCudaErrorsAlways(cudnnDestroy(created));
            checkCudaErrors(status);
        }
        *slot = created;
    } else if (external) {
        checkCudaErrors(cudnnSetStream(*slot, stream));
    }
    state.binds++;
    cudnn_handle = *slot;
    return cudnn_handle;
}

extern "C" uint64 jt_cudnn_owned_handle_count() {
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    return std::count_if(cudnn_user_handles.begin(), cudnn_user_handles.end(),
        [](const auto& item) { return item.second != nullptr; });
}

uint64 cudnn_stream_bind_count(int device) {
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    auto found = cudnn_devices.find(device);
    return found == cudnn_devices.end() ? 0 : found->second.binds;
}

// All six convolution kernels hold the executor lock across lookup, build
// and execution. Cache inspection, clearing and stream teardown take it too.
// The registry mutex alone cannot protect references returned to JIT code.
static CudnnDeviceState& bound_state() {
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    return cudnn_devices.at(current_device());
}

ConvAlgoCache<cudnnConvolutionFwdAlgo_t>& cudnn_fwd_algo_cache() {
    return bound_state().fwd;
}
ConvAlgoCache<cudnnConvolutionBwdDataAlgo_t>& cudnn_bwdx_algo_cache() {
    return bound_state().bwdx;
}
ConvAlgoCache<cudnnConvolutionBwdFilterAlgo_t>& cudnn_bwdw_algo_cache() {
    return bound_state().bwdw;
}
ConvPlanCache& conv_plan_cache() {
    return bound_state().plans[cudnn_handle];
}

void initialize_conv_plan_owner(ConvPlanEntry& entry) {
    entry.device = current_device();
    auto& state = bound_state();
    // Only external handles can run a plan on multiple user streams.
    entry.stream = cuda_compute_stream(entry.device);
    if (entry.stream != cudaStreamPerThread &&
            !cuda_user_stream_is_owned(entry.device, reinterpret_cast<uint64>(entry.stream)))
        entry.stream = nullptr;
    entry.destroy_counter = &state.plan_destroys;
}

int cudnn_algorithm_cache_size(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    int size = 0;
    for (const auto& bank : cudnn_devices)
        if (device < 0 || bank.first == device)
            size += bank.second.fwd.size() + bank.second.bwdx.size() + bank.second.bwdw.size();
    return size;
}

void cudnn_clear_algorithm_cache(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    for (auto& bank : cudnn_devices) {
        if (device >= 0 && bank.first != device) continue;
        bank.second.fwd.clear(); bank.second.bwdx.clear(); bank.second.bwdw.clear();
    }
}

int cudnn_plan_cache_size(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    int size = 0;
    for (const auto& bank : cudnn_devices)
        if (device < 0 || bank.first == device)
            for (const auto& plans : bank.second.plans)
                for (const auto& item : plans.second)
                    if (item.second.valid && item.second.plan) size++;
    return size;
}

uint64 cudnn_plan_destroy_count(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    uint64 count = 0;
    for (const auto& bank : cudnn_devices)
        if (device < 0 || bank.first == device) count += bank.second.plan_destroys;
    return count;
}

void cudnn_clear_plan_cache(int device) {
    ExecutorEntryScope entry;
    std::vector<ConvPlanCache> retired;
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    for (auto& bank : cudnn_devices) {
        if (device >= 0 && bank.first != device) continue;
        for (auto& plans : bank.second.plans)
            retired.emplace_back(std::move(plans.second));
        bank.second.plans.clear();
    }
}

void set_algorithm_cache_size(int size) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cudnn_handles_mu);
    USER_CHECK(size >= 0) << "cuDNN algorithm cache size must be nonnegative";
    max_cache_size = size;
    for (auto& bank : cudnn_devices) {
        if (bank.second.fwd.size() > (size_t)size) bank.second.fwd.clear();
        if (bank.second.bwdx.size() > (size_t)size) bank.second.bwdx.clear();
        if (bank.second.bwdw.size() > (size_t)size) bank.second.bwdw.clear();
    }
}

void set_max_workspace_ratio(float64 ratio) {
    ExecutorEntryScope entry;
    USER_CHECK(std::isfinite(ratio) && ratio >= 0 && ratio <= 1)
        << "cuDNN workspace ratio must be finite and in [0, 1]";
    max_workspace_ratio.store(static_cast<float>(ratio), std::memory_order_relaxed);
}
void set_benchmark(int enabled) { cudnn_benchmark = enabled < 0 ? -1 : (enabled ? 1 : 0); }
int get_benchmark() { return cudnn_benchmark; }
bool cudnn_capture_benchmark_enabled() { return keep_graph == 2 && runtime_flag_no_grad(); }

int64 cudnn_workspace_limit(float ratio) {
    // cudnn_bind_stream has initialized the current device before selection.
    return static_cast<int64>(bound_state().total_ram * static_cast<double>(ratio));
}

static void retire_handles() {
    // Descriptor waits can release the GIL. Keep the counter addresses
    // stable and release the registry lock before destroying plans.
    decltype(cudnn_devices) devices;
    decltype(cudnn_user_handles) owned;
    decltype(cudnn_ext_handles) external;
    std::unique_lock<std::mutex> lock(cudnn_handles_mu);
    for (auto cleanup : frontend_caches) cleanup(nullptr, destroy_primary_handle);
    devices.swap(cudnn_devices);
    owned.swap(cudnn_user_handles);
    external.swap(cudnn_ext_handles);
    cudnn_handle = nullptr;
    lock.unlock();
    for (auto& bank : devices) {
        PrimaryCtxCleanupScope scope(bank.first);
        bank.second.plans.clear();
        if (scope.active && bank.second.handle)
            peekCudaErrorsAlways(cudnnDestroy(bank.second.handle));
    }
    for (auto& item : owned) destroy_primary_handle(item.first.first, item.second);
    for (auto& item : external) destroy_primary_handle(item.first, item.second);
    LOGv << "cudnnDestroy finished";
}

void cudnn_shutdown() {
    ExecutorEntryScope entry;
    retire_handles();
}

struct cudnn_initer {
    // Static destruction cannot depend on executor availability.
    ~cudnn_initer() { retire_handles(); }
} init;

} // namespace jittor
