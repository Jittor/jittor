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
#ifndef IS_ROCM
#include <climits>
#include <cstdint>
#include "runtime/async_exec.h"
#include "runtime/backend_streams.h"
#include "runtime/device.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/launch_diagnostics.h"
#include "runtime/tensor_placement.h"
#include "core/exec_runner.h"
#include "core/var_holder.h"
#include "mem/allocator.h"
#include "mem/swap.h"
#include "runtime/profiler/profiler.h"
#include "runtime/profiler/step_trace.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#endif


namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, keep_graph);
DECLARE_FLAG(int, amp_reg);
bool state_capture_active();

thread_local cudnnHandle_t cudnn_handle = nullptr;
std::atomic<uint64> cudnn_plan_cache_epoch{1};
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
    cudnn_plan_cache_epoch.fetch_add(1, std::memory_order_acq_rel);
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
    cudnn_plan_cache_epoch.fetch_add(1, std::memory_order_acq_rel);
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
    cudnn_plan_cache_epoch.fetch_add(1, std::memory_order_acq_rel);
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


namespace {

inline PyObject* cudnn_none() {
    Py_INCREF(Py_None);
    return Py_None;
}

#ifndef IS_ROCM
inline bool cudnn_has_blocking_dict_attr(PyObject* obj) {
    PyObject** dict_ptr = _PyObject_GetDictPtr(obj);
    if (!dict_ptr || !*dict_ptr || !PyDict_CheckExact(*dict_ptr) || PyDict_GET_SIZE(*dict_ptr) == 0)
        return false;
    static PyObject* k_wrapper_meta = PyUnicode_InternFromString("_torch_wrapper_meta");
    static PyObject* k_is_meta = PyUnicode_InternFromString("_is_meta");
    static PyObject* k_torch_meta = PyUnicode_InternFromString("_jittor_torch_meta");
    static PyObject* k_torch_meta_data = PyUnicode_InternFromString("_jittor_torch_meta_data");
    static PyObject* k_op_dispatch = PyUnicode_InternFromString("_jt_op_dispatch");
    PyObject* d = *dict_ptr;
    auto truthy = [&](PyObject* k) -> bool {
        if (!k) return false;
        PyObject* v = PyDict_GetItem(d, k);
        return v != nullptr && v != Py_None && v != Py_False;
    };
    return truthy(k_wrapper_meta) || truthy(k_is_meta) || truthy(k_torch_meta)
        || truthy(k_torch_meta_data) || truthy(k_op_dispatch);
}

inline bool cudnn_can_eager_var(PyObject* obj, Var*& out_var, int& dev_id) {
    if (!obj || !PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) return false;
    if (!GET_INITED_FLAG(VarHolder, 1, obj)) return false;
    if (!is_canonical_frontend_type(Py_TYPE(obj)))
        return false;
    if (cudnn_has_blocking_dict_attr(obj)) return false;
    auto* vh = GET_RAW_PTR(VarHolder, obj);
    Var* v = vh->var;
    if (!v || v->is_meta || v->flag(VarFlags::_execution_failed) || v->flag(VarFlags::_kept)) return false;
    if (vh->view) {
        if (v->storage_offset_bytes != 0) return false;
        v->refresh_alias_requires_grad();
        if (!runtime_flag_no_grad() && v->autograd_alias && !v->autograd_alias->created_without_grad
                && v->autograd_alias->source
                && v->autograd_alias->creation_version != *v->autograd_alias->version)
            return false;
    }
    if (!runtime_flag_no_grad() && vh->get_requires_grad()) return false;
    if (!v->mem_ptr || !v->is_finished() || !v->allocator || !v->allocator->is_cuda()) return false;
    if (v->placement.explicit_backend ? (v->placement.device.backend != BackendId::Cuda) : !runtime_use_cuda())
        return false;
    if (!v->is_contiguous() || v->device_id < 0 || v->device_id >= 64 || v->num <= 0) return false;
    out_var = v;
    dev_id = v->device_id;
    return true;
}

inline VarPtr cudnn_alloc_cuda_var(const NanoVector& shape, NanoString dtype, int dev_id) {
    VarPtr vp(shape, dtype);
    Device dev{BackendId::Cuda, dev_id};
    Allocator* alloc = get_allocator(dev, false);
    Allocation buf(alloc, vp->size);
    adopt_var_allocation(vp.ptr, buf);
    vp->placement = TensorPlacement(dev);
    vp->device_id = dev_id;
    vp->set_flag(VarFlags::_stop_fuse, 1);
    vp->set_stop_grad();
    vp->finish_pending_liveness();
    return vp;
}

inline PyObject* cudnn_wrap(PyObject* like, VarPtr&& vp) {
    PyObjHolder type_ref(fast_wrap_plain_frontend_type(like));
    auto* vh_type = reinterpret_cast<PyTypeObject*>(type_ref.obj);
    PyObjHolder obj(vh_type->tp_alloc(vh_type, 0));
    if (!obj.obj) return nullptr;
    auto* ptr = GET_RAW_PTR(VarHolder, obj.obj);
    new (ptr) VarHolder(std::move(vp));
    GET_INITED_FLAG(VarHolder, 1, obj.obj) = 1;
    bind_python_tensor_owner(obj.obj);
    return obj.release();
}

struct CudnnEagerScope {
    PrimaryCtxVerifiedScope primary_ctx_scope;
    TryExecutorEntryScope try_entry;
    std::unique_ptr<ExecutorEntryScope> slow_entry;
    ScopedDeviceSwitchGuard device_guard;
    DirectLaunchScope launch_guard;
    LaunchErrorScope error_scope;
    bool acquired_ = false;

    explicit CudnnEagerScope(int d)
        : primary_ctx_scope(d),
          error_scope({BackendId::Cuda, d}) {
        if (!PREDICT_BRANCH_NOT_TAKEN(!(try_entry.owns && d == current_device()
                && backend_compute_stream_owned_here()))) {
            launch_guard.begin_compute({BackendId::Cuda, d}, false);
            acquired_ = true;
            return;
        }
        if (!try_entry.owns) {
            // Non-blocking entry never releases the GIL or suspends the graph lock;
            // decline on cross-thread contention so raw Var* metadata cannot go stale.
            slow_entry.reset(new ExecutorEntryScope(ExecutorEntryScope::NonBlocking{}));
            if (!slow_entry->entered) {
                slow_entry.reset();
                return;
            }
        }
        device_guard.switch_to(d, current_device());
        launch_guard.begin_compute({BackendId::Cuda, d}, true);
        acquired_ = true;
    }

    bool acquired() const { return acquired_; }
};
#endif

} // namespace

PyObject* cudnn_eager_conv_transpose2d(
    PyObject* x, PyObject* weight, PyObject* bias,
    int stride_h, int stride_w, int pad_h, int pad_w,
    int out_pad_h, int out_pad_w, int dilation_h, int dilation_w, int groups
) {
#ifndef IS_ROCM
    if (keep_graph || save_mem || profiler_enable || amp_reg
            || graph_capture_active() || state_capture_active() || step_trace_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda)
        return cudnn_none();
    if (bias != Py_None) return cudnn_none();
    if (groups != 1 || stride_h <= 0 || stride_w <= 0
            || pad_h < 0 || pad_w < 0 || out_pad_h < 0 || out_pad_w < 0
            || dilation_h <= 0 || dilation_w <= 0)
        return cudnn_none();
    if (out_pad_h >= stride_h || out_pad_w >= stride_w)
        return cudnn_none();

    Var* xv = nullptr;
    Var* wv = nullptr;
    int dev_x = -1, dev_w = -1;
    if (!cudnn_can_eager_var(x, xv, dev_x) || !cudnn_can_eager_var(weight, wv, dev_w))
        return cudnn_none();
    if (dev_x != dev_w) return cudnn_none();
    if (xv->shape.size() != 4 || wv->shape.size() != 4) return cudnn_none();
    const NanoString dt = xv->dtype();
    if (wv->dtype() != dt) return cudnn_none();
    if (dt != ns_float16 && dt != ns_bfloat16 && dt != ns_float32) return cudnn_none();
    if (((reinterpret_cast<uintptr_t>(xv->mem_ptr) | reinterpret_cast<uintptr_t>(wv->mem_ptr)) & 15u) != 0)
        return cudnn_none();

    const int64 N = xv->shape[0];
    const int64 Cin = xv->shape[1];
    const int64 H = xv->shape[2];
    const int64 W = xv->shape[3];
    const int64 Wcin = wv->shape[0];
    const int64 Cout = wv->shape[1];
    const int64 Kh = wv->shape[2];
    const int64 Kw = wv->shape[3];
    if (Cin != Wcin || N <= 0 || Cin <= 0 || H <= 0 || W <= 0 || Cout <= 0 || Kh <= 0 || Kw <= 0)
        return cudnn_none();
    if (N > INT_MAX || Cin > INT_MAX || H > INT_MAX || W > INT_MAX
            || Cout > INT_MAX || Kh > INT_MAX || Kw > INT_MAX)
        return cudnn_none();

    const __int128 oH128 = (__int128)(H - 1) * stride_h - 2 * (__int128)pad_h
        + (__int128)dilation_h * (Kh - 1) + out_pad_h + 1;
    const __int128 oW128 = (__int128)(W - 1) * stride_w - 2 * (__int128)pad_w
        + (__int128)dilation_w * (Kw - 1) + out_pad_w + 1;
    if (oH128 <= 0 || oW128 <= 0 || oH128 > INT_MAX || oW128 > INT_MAX)
        return cudnn_none();
    const int64 oH = static_cast<int64>(oH128);
    const int64 oW = static_cast<int64>(oW128);

    // Ensure NCHW strides fit in int32 for conv_plan_request and total bytes fit in int64.
    const __int128 y_hw = (__int128)H * W;
    const __int128 y_chw = y_hw * Cin;
    const __int128 x_hw = (__int128)oH * oW;
    const __int128 x_chw = x_hw * Cout;
    const __int128 x_total = x_chw * N;
    const int64 dsize = (dt == ns_float32) ? 4 : 2;
    if (y_chw > INT_MAX || x_chw > INT_MAX || x_total > (INT64_MAX / dsize))
        return cudnn_none();

    VarPtr x_pin(xv);
    VarPtr w_pin(wv);
    const NanoVector x_shape = xv->shape;
    const NanoVector w_shape = wv->shape;
    void* const x_ptr = xv->mem_ptr;
    void* const w_ptr = wv->mem_ptr;

    CudnnEagerScope scope(dev_x);
    if (!scope.acquired()) return cudnn_none();
    cudnn_bind_stream();

    int dimX[4] = {(int)N, (int)Cout, (int)oH, (int)oW};
    int strideX[4] = {(int)x_chw, (int)x_hw, (int)oW, 1};
    int dimW[4] = {(int)Cin, (int)Cout, (int)Kh, (int)Kw};
    int dimY[4] = {(int)N, (int)Cin, (int)H, (int)W};
    int strideY[4] = {(int)y_chw, (int)y_hw, (int)W, 1};
    int padA[2] = {pad_h, pad_w};
    int convstrideA[2] = {stride_h, stride_w};
    int dilationA[2] = {dilation_h, dilation_w};

    const bool has_half = (dt == ns_float16 || dt == ns_bfloat16);
    const bool fp32_conv = (dt == ns_float32);
    const cudnnDataType_t cudnn_dt = cudnn_dtype(dt);
    const cudnnMathType_t conv_math_type = cudnn_conv_math_type(has_half, fp32_conv);
    const float workspace_ratio = max_workspace_ratio.load(std::memory_order_relaxed);

    const ConvPlanRequest req = conv_plan_request(
        CONV_PLAN_BWD_DATA,
        cudnn_dt, cudnn_dt, cudnn_dt,
        dimX, strideX, dimW, false,
        dimY, strideY, padA, convstrideA, dilationA,
        conv_math_type, workspace_ratio);

    NanoVector out_shape(N, Cout, oH, oW);
    VarPtr out = cudnn_alloc_cuda_var(out_shape, dt, dev_x);
    if ((reinterpret_cast<uintptr_t>(out->mem_ptr) & 15u) != 0)
        return cudnn_none();

    ConvPlanEntry* entry = cudnn_conv_backend_entry(req, out->mem_ptr, w_ptr, x_ptr);
    if (!entry) return cudnn_none();

    // Plan cache eviction may release the GIL under DeviceWaitScope; confirm
    // holders were not concurrently rebound or invalidated before launching.
    Var* xv_now = nullptr;
    Var* wv_now = nullptr;
    int dev_x_now = -1, dev_w_now = -1;
    if (!cudnn_can_eager_var(x, xv_now, dev_x_now) || !cudnn_can_eager_var(weight, wv_now, dev_w_now)
            || xv_now != x_pin.ptr || wv_now != w_pin.ptr
            || dev_x_now != dev_x || dev_w_now != dev_w
            || xv_now->dtype() != dt || wv_now->dtype() != dt
            || xv_now->shape != x_shape || wv_now->shape != w_shape
            || xv_now->mem_ptr != x_ptr || wv_now->mem_ptr != w_ptr)
        return cudnn_none();

    CudnnWorkspace ws_alloc(
        entry->workspace > 0 ? static_cast<size_t>(entry->workspace) : 0u,
        entry->workspace > 0 ? get_allocator(Device{BackendId::Cuda, dev_x}, true) : nullptr);
    if (!conv_plan_detail::execute(entry->plan, out->mem_ptr, w_ptr, x_ptr, ws_alloc.ptr))
        return cudnn_none();
    scope.launch_guard.complete();
    return cudnn_wrap(x, std::move(out));
#else
    (void)x; (void)weight; (void)bias;
    (void)stride_h; (void)stride_w; (void)pad_h; (void)pad_w;
    (void)out_pad_h; (void)out_pad_w; (void)dilation_h; (void)dilation_w; (void)groups;
    return cudnn_none();
#endif
}

struct cudnn_initer {
    // Static destruction cannot depend on executor availability.
    ~cudnn_initer() { retire_handles(); }
} init;

} // namespace jittor
