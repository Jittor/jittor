// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>. 
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <vector>
#include "stream_compat.h"
#include "cufft_wrapper.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include "runtime/async_exec.h"
#include "runtime/backend_streams.h"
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
#include "device_plan_cache.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, keep_graph);

int cufft_max_cache_size = 32;
static constexpr uint64 kCufftExternalStreamTag = ~uint64(0);

struct DestroyCufftPlan {
    static bool destroy(cufftHandle plan) {
        auto status = cufftDestroy(plan);
        peekCudaErrorsAlways(status);
        return status == CUFFT_SUCCESS;
    }
};
using CufftDeviceCache = DevicePlanCache<CufftPlanKey, cufftHandle,
    CufftPlanKeyHash, CufftPlanKeyEq, DestroyCufftPlan>;
static std::mutex cufft_cache_mu;
static std::map<int, std::unique_ptr<CufftDeviceCache>> cufft_devices;
// Kept across `cufft_shutdown()` so `cufft_on_user_stream_destroy` still
// retires owned stream tags and waits for any in-flight/detached plans to
// finish synchronizing before `cudaStreamDestroy` runs.
static std::map<int, std::shared_ptr<CufftDeviceCache::BankState>> cufft_bank_states;
static bool cufft_destroy_cb_registered = false;
static std::atomic<bool> cufft_shutting_down{false};
static std::atomic<bool> cufft_retirement_degraded{false};

static std::shared_ptr<CufftDeviceCache::BankState> cufft_state_locked(int device) {
    auto found = cufft_bank_states.find(device);
    if (found != cufft_bank_states.end()) return found->second;
    auto st = std::make_shared<CufftDeviceCache::BankState>(device);
    cufft_bank_states.emplace(device, st);
    return st;
}

static void cufft_on_user_stream_destroy(int device, uint64 stream_handle) {
    if (!stream_handle) return;
    cudaStream_t target_stream = reinterpret_cast<cudaStream_t>(stream_handle);
    // Query the stream's globally unique monotonic tag while the runtime still
    // holds it in `owned_user_streams`.
    const uint64 owned_tag = cuda_user_stream_owned_tag(device, stream_handle);
    std::shared_ptr<CufftDeviceCache::BankState> state;
    {
        std::lock_guard<std::mutex> lock(cufft_cache_mu);
        if (owned_tag) {
            try {
                state = cufft_state_locked(device);
                state->retire_owned_stream_tag(owned_tag);
            } catch (const std::exception& error) {
                // Fail closed at the library level if even initial BankState
                // materialization throws (e.g. OOM).
                cufft_retirement_degraded.store(true, std::memory_order_release);
                LOGe << "cuFFT stream retirement bookkeeping failed; failing closed:" << error.what();
                auto st_it = cufft_bank_states.find(device);
                if (st_it != cufft_bank_states.end()) {
                    state = st_it->second;
                    state->retirement_degraded.store(true, std::memory_order_release);
                }
            } catch (...) {
                cufft_retirement_degraded.store(true, std::memory_order_release);
                auto st_it = cufft_bank_states.find(device);
                if (st_it != cufft_bank_states.end()) {
                    state = st_it->second;
                    state->retirement_degraded.store(true, std::memory_order_release);
                }
            }
        } else {
            auto st_it = cufft_bank_states.find(device);
            if (st_it != cufft_bank_states.end()) state = st_it->second;
        }
    }
    // Detach and destroy matching cached plans one by one without allocating
    // temporary vectors, so cached references are always released outside
    // `cufft_cache_mu` before waiting for any active execution leases.
    for (;;) {
        std::shared_ptr<CufftDeviceCache::Plan> detached;
        uint64 matched_tag = 0;
        {
            std::lock_guard<std::mutex> lock(cufft_cache_mu);
            auto dev_it = cufft_devices.find(device);
            if (dev_it != cufft_devices.end()) {
                if (!state) state = dev_it->second->state;
                detached = dev_it->second->pop_one_by_stream(
                    target_stream, owned_tag, &matched_tag);
            }
            if (state && matched_tag && matched_tag != owned_tag) {
                state->retire_owned_stream_tag(matched_tag);
            }
        }
        if (!detached) break;
        detached.reset();
        if (state && matched_tag && matched_tag != owned_tag) {
            // Detach all remaining cached plans for this mismatched generation
            // before waiting so none stay pinned in the cache.
            for (;;) {
                std::shared_ptr<CufftDeviceCache::Plan> extra;
                {
                    std::lock_guard<std::mutex> lock(cufft_cache_mu);
                    auto dev_it = cufft_devices.find(device);
                    if (dev_it != cufft_devices.end()) {
                        extra = dev_it->second->pop_one_by_stream(nullptr, matched_tag, nullptr);
                    }
                }
                if (!extra) break;
                extra.reset();
            }
            state->wait_owned_stream_drained(matched_tag);
        }
    }
    if (state && owned_tag) {
        state->wait_owned_stream_drained(owned_tag);
    }
}

static void cufft_ensure_destroy_cb_registered() {
    bool need_register = false;
    {
        std::lock_guard<std::mutex> lock(cufft_cache_mu);
        if (!cufft_destroy_cb_registered) {
            cufft_destroy_cb_registered = true;
            need_register = true;
        }
    }
    if (need_register) {
        register_cuda_user_stream_destroy_callback(&cufft_on_user_stream_destroy);
    }
}

static CufftDeviceCache& cufft_cache_locked(int device) {
    auto found = cufft_devices.find(device);
    if (found != cufft_devices.end()) return *found->second;
    auto st = cufft_state_locked(device);
    auto cache = std::unique_ptr<CufftDeviceCache>(new CufftDeviceCache(device, st));
    auto* result = cache.get();
    cufft_devices.emplace(device, std::move(cache));
    return *result;
}

int cufft_plan_cache_size(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cufft_cache_mu);
    int total = 0;
    for (const auto& bank : cufft_devices)
        if (device < 0 || bank.first == device) total += (int)bank.second->plans.size();
    return total;
}

void cufft_set_plan_cache_size(int size) {
    ExecutorEntryScope entry;
    std::vector<std::shared_ptr<CufftDeviceCache::Plan>> evicted;
    {
        std::lock_guard<std::mutex> lock(cufft_cache_mu);
        cufft_max_cache_size = size < 1 ? 1 : size;
        for (auto& bank : cufft_devices)
            bank.second->trim_into(cufft_max_cache_size, evicted);
    }
    evicted.clear();
}

static std::shared_ptr<CufftDeviceCache::Plan> cufft_acquire_plan(
        CufftPlanKey key, cudaStream_t cur_stream, uint64 stream_tag) {
    CHECK(!cufft_shutting_down.load(std::memory_order_acquire))
        << "cuFFT plan cache cannot be used during shutdown";
    cufft_ensure_destroy_cb_registered();
    const bool is_external = (stream_tag == kCufftExternalStreamTag);
    const bool is_owned_user_stream =
        !is_external && cur_stream != nullptr && cur_stream != cudaStreamPerThread;
    key.stream_tag = stream_tag;

    CufftDeviceCache* cache_ptr = nullptr;
    std::shared_ptr<CufftDeviceCache::BankState> state;
    std::shared_ptr<CufftDeviceCache::Plan> found;
    std::shared_ptr<CufftDeviceCache::Plan> plan;
    std::vector<std::shared_ptr<CufftDeviceCache::Plan>> evicted;
    {
        std::lock_guard<std::mutex> lock(cufft_cache_mu);
        CHECK(!cufft_shutting_down.load(std::memory_order_acquire))
            << "cuFFT plan cache cannot be used during shutdown";
        cache_ptr = &cufft_cache_locked(key.device);
        state = cache_ptr->state;
        if (is_owned_user_stream) {
            // Reject BOTH streams currently in callback-to-cudaStreamDestroy
            // retirement AND streams destroyed before first cache use (whose
            // generation is no longer live in the runtime registry).
            const uint64 live_tag = cuda_user_stream_owned_tag(
                (int)key.device, reinterpret_cast<uint64>(cur_stream));
            USER_CHECK(!cufft_retirement_degraded.load(std::memory_order_acquire)
                       && live_tag == stream_tag && !state->is_owned_tag_retired(stream_tag))
                << "Cannot use cuFFT on a CUDA stream that is being destroyed or already retired";
        }
        found = cache_ptr->find(key);
        if (!found) {
            // Allocate unarmed `Plan` BEFORE registering the owned-stream count
            // so `std::bad_alloc` can never leak an unregistered count.
            cudaStream_t owner_stream = is_external ? nullptr : cur_stream;
            plan = std::make_shared<CufftDeviceCache::Plan>(
                state, owner_stream, stream_tag, cur_stream, false);
            if (is_owned_user_stream) {
                USER_CHECK(state->try_register_owned_stream_plan(stream_tag))
                    << "Cannot build cuFFT plan on a CUDA stream that is being destroyed";
                plan->tracks_owned_stream = true;
            }
            cache_ptr->reserve_one_into(cufft_max_cache_size, evicted);
        }
    }
    if (found) {
        if (is_external) {
            if (found->unfenced_external_use) {
                sync_device_for_plan_reuse();
                found->unfenced_external_use = false;
                found->has_pending_event = false;
            } else if (found->has_pending_event && found->done_event) {
                checkCudaErrors(cudaStreamWaitEvent(cur_stream, found->done_event, 0));
            }
            // Fail closed before execution: mark unfenced until the caller
            // successfully records `done_event` after `cufftExec*`.
            found->has_pending_event = false;
            found->unfenced_external_use = true;
            CUFFT_CALL(cufftSetStream(found->value, cur_stream));
            found->last_raw_stream = cur_stream;
            state->binds.fetch_add(1, std::memory_order_relaxed);
        } else if (found->last_raw_stream != cur_stream) {
            CUFFT_CALL(cufftSetStream(found->value, cur_stream));
            found->last_raw_stream = cur_stream;
            state->binds.fetch_add(1, std::memory_order_relaxed);
        }
        return found;
    }

    // Destroy any LRU-evicted plans outside `cufft_cache_mu` before building.
    evicted.clear();

    if (is_external) {
        checkCudaErrors(cudaEventCreateWithFlags(&plan->done_event, cudaEventDisableTiming));
        // Fail closed until execution records `done_event`.
        plan->unfenced_external_use = true;
        plan->has_pending_event = false;
    }
    // MakePlanMany initializes this existing handle (unlike PlanMany, which
    // creates another one). The owner is armed before workspace setup so a
    // failed build or stream bind also releases the handle.
    CUFFT_CALL(cufftCreate(&plan->value));
    plan->ready = true;
    size_t workspace = 0;
    if (key.n0 == 1) {
        int n1[1] = {(int)key.n1};
        int idist = n1[0];
        int odist = n1[0];
        if (key.type == CUFFT_R2C || key.type == CUFFT_D2Z) {
            odist = n1[0] / 2 + 1;
        } else if (key.type == CUFFT_C2R || key.type == CUFFT_Z2D) {
            idist = n1[0] / 2 + 1;
        }
        CUFFT_CALL(cufftMakePlanMany(plan->value, 1, n1,
            nullptr, 1, idist, nullptr, 1, odist,
            (cufftType)key.type, (int)key.batch, &workspace));
    } else {
        int n[2] = {(int)key.n0, (int)key.n1};
        CUFFT_CALL(cufftMakePlanMany(plan->value, 2, n,
            nullptr, 1, n[0] * n[1], nullptr, 1, n[0] * n[1],
            (cufftType)key.type, (int)key.batch, &workspace));
    }
    CUFFT_CALL(cufftSetStream(plan->value, cur_stream));
    state->binds.fetch_add(1, std::memory_order_relaxed);

    // Keep `plan` alive outside `cufft_cache_mu` so even if `publish` throws,
    // `~Plan()` runs after the mutex is released.
    std::shared_ptr<CufftDeviceCache::Plan> result;
    {
        std::lock_guard<std::mutex> lock(cufft_cache_mu);
        if (cufft_shutting_down.load(std::memory_order_acquire)
                || (is_owned_user_stream && (cufft_retirement_degraded.load(std::memory_order_acquire) || state->is_owned_tag_retired(stream_tag)))) {
            result = plan;
        } else if (auto existing = cache_ptr->find(key)) {
            result = std::move(existing);
        } else {
            result = cache_ptr->publish(key, plan);
        }
    }
    plan.reset();
    return result;
}

inline void cufft_note_exec_done(CufftDeviceCache::Plan* plan_entry, cudaStream_t stream) {
    if (plan_entry->done_event) {
        checkCudaErrors(cudaEventRecord(plan_entry->done_event, stream));
        plan_entry->has_pending_event = true;
        plan_entry->unfenced_external_use = false;
    }
}

void cufft_execute_c2c(const CufftPlanKey& key, void* idata, void* odata,
                       bool is_double, bool inverse) {
    ExecutorEntryScope entry;
    int device = -1;
    checkCudaErrors(cudaGetDevice(&device));
    // Same as the cuTT cache: cufft_fft_op fills key.device from
    // cudaGetDevice() immediately before calling in, so this is an internal
    // invariant and not a caller-supplied value.
    ASSERT(device == key.device) << "cuFFT plan key must name the current device";
    cudaStream_t cur_stream = cuda_compute_stream(key.device);
    uint64 stream_tag = cuda_active_compute_stream_tag(key.device);
    auto plan = cufft_acquire_plan(key, cur_stream, stream_tag);
    if (is_double) {
        CUFFT_CALL(cufftExecZ2Z(plan->value, (cufftDoubleComplex*)idata,
                                (cufftDoubleComplex*)odata,
                                inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
    } else {
        CUFFT_CALL(cufftExecC2C(plan->value, (cufftComplex*)idata,
                                (cufftComplex*)odata,
                                inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
    }
    cufft_note_exec_done(plan.get(), cur_stream);
}

uint64 cufft_stream_bind_count(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cufft_cache_mu);
    auto found = cufft_bank_states.find(device);
    return found == cufft_bank_states.end() ? 0 : found->second->binds.load(std::memory_order_relaxed);
}

uint64 cufft_plan_build_count(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cufft_cache_mu);
    uint64 total = 0;
    for (const auto& bank : cufft_bank_states)
        if (device < 0 || bank.first == device) total += bank.second->builds.load(std::memory_order_relaxed);
    return total;
}

uint64 cufft_plan_destroy_count(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cufft_cache_mu);
    uint64 total = 0;
    for (const auto& bank : cufft_bank_states)
        if (device < 0 || bank.first == device) total += bank.second->destroys.load(std::memory_order_relaxed);
    return total;
}

uint64 cufft_plan_destroy_failures(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cufft_cache_mu);
    uint64 total = 0;
    for (const auto& bank : cufft_bank_states)
        if (device < 0 || bank.first == device) total += bank.second->destroy_failures.load(std::memory_order_relaxed);
    return total;
}

void cufft_clear_plan_cache(int device) {
    ExecutorEntryScope entry;
    std::vector<std::shared_ptr<CufftDeviceCache::Plan>> evicted;
    {
        std::lock_guard<std::mutex> lock(cufft_cache_mu);
        for (auto& bank : cufft_devices)
            if (device < 0 || bank.first == device) bank.second->clear_into(evicted);
    }
    evicted.clear();
}

void cufft_shutdown() {
    // No Runtime access or executor entry during static destruction. Each plan
    // remembers its device/stream and restores the caller's raw CUDA device.
    // `cufft_bank_states` is intentionally retained so any concurrent stream
    // destruction still drains detached plans before `cudaStreamDestroy`.
    cufft_shutting_down.store(true, std::memory_order_release);
    std::map<int, std::unique_ptr<CufftDeviceCache>> banks;
    {
        std::lock_guard<std::mutex> lock(cufft_cache_mu);
        banks.swap(cufft_devices);
    }
    for (auto& bank : banks) bank.second->clear();
    banks.clear();
    LOGv << "cufftDestroy finished";
}

struct cufft_initer {
    cufft_initer() { cufft_ensure_destroy_cb_registered(); }
    ~cufft_initer() { cufft_shutdown(); }
} init;

namespace {

inline PyObject* cufft_none() {
    Py_INCREF(Py_None);
    return Py_None;
}

inline bool cufft_can_eager(PyObject* obj, Var*& out_var, int& dev_id) {
    if (keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active() || step_trace_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda)
        return false;
    if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) return false;
    if (!is_canonical_frontend_type(Py_TYPE(obj)))
        return false;
    auto* vh = GET_RAW_PTR(VarHolder, obj);
    Var* v = vh->var;
    if (!v || v->is_meta || v->flag(VarFlags::_execution_failed)) return false;
    if (vh->view) {
        if (v->storage_offset_bytes != 0) return false;
        v->refresh_alias_requires_grad();
        if (!runtime_flag_no_grad() && v->autograd_alias && !v->autograd_alias->created_without_grad
                && v->autograd_alias->source
                && v->autograd_alias->creation_version != *v->autograd_alias->version)
            return false;
    }
    if (!runtime_flag_no_grad() && !v->is_stop_grad()
            && !v->flag(VarFlags::_requires_grad_disabled)) return false;
    if (!v->mem_ptr || !v->is_finished() || !v->allocator || !v->allocator->is_cuda()) return false;
    if (!v->is_contiguous() || v->device_id < 0 || v->num <= 0 || v->shape.size() == 0) return false;
    out_var = v;
    dev_id = v->device_id;
    return true;
}

inline std::shared_ptr<CufftDeviceCache::Plan> cufft_get_plan_eager(
        const CufftPlanKey& key, cudaStream_t stream, uint64 stream_tag) {
    // Caller already holds CufftEagerStreamScope (ExecutorEntryScope + current device set).
    // Hold a shared lease on the plan across execution and skip redundant
    // cufftSetStream on same-stream hits for PTDS and owned user streams.
    return cufft_acquire_plan(key, stream, stream_tag);
}

inline VarPtr cufft_alloc_var(const NanoVector& shape, NanoString dtype, int dev_id) {
    Var* v = new Var(shape, dtype);
    v->liveness.forward.own();
    v->liveness.backward.own();
    v->liveness.pending.own();
    VarPtr vp;
    vp.ptr = v;
    Device dev{BackendId::Cuda, dev_id};
    Allocator* alloc = get_allocator(dev, false);
    Allocation buf(alloc, vp->size);
    adopt_var_allocation(vp.ptr, buf);
    vp->placement = TensorPlacement(dev);
    vp->device_id = dev_id;
    vp->set_flag(VarFlags::_stop_fuse, 1);
    vp->set_flag(VarFlags::_placement_published);
    vp->set_stop_grad();
    vp->flags.set(NodeFlags::_finished);
    return vp;
}

struct CufftOwnedStreamLease {
    std::shared_ptr<CufftDeviceCache::BankState> state;
    uint64 tag = 0;

    void acquire(int device, cudaStream_t cur_stream, uint64 stream_tag) {
        cufft_ensure_destroy_cb_registered();
        std::lock_guard<std::mutex> lock(cufft_cache_mu);
        CHECK(!cufft_shutting_down.load(std::memory_order_acquire))
            << "cuFFT plan cache cannot be used during shutdown";
        auto st = cufft_state_locked(device);
        const uint64 live_tag = cuda_user_stream_owned_tag(
            device, reinterpret_cast<uint64>(cur_stream));
        USER_CHECK(!cufft_retirement_degraded.load(std::memory_order_acquire)
                   && live_tag == stream_tag
                   && !st->is_owned_tag_retired(stream_tag)
                   && st->try_register_owned_stream_plan(stream_tag))
            << "Cannot use cuFFT on a CUDA stream that is being destroyed or already retired";
        state = std::move(st);
        tag = stream_tag;
    }

    ~CufftOwnedStreamLease() noexcept {
        if (state && tag) state->unregister_owned_stream_plan(tag);
    }
};

struct CufftEagerStreamScope {
    PrimaryCtxVerifiedScope primary_ctx_scope;
    TryExecutorEntryScope try_entry;
    std::unique_ptr<ExecutorEntryScope> slow_entry;
    // Member destruction order guarantees `launch_guard` completes stream
    // handoff BEFORE `owned_lease` unregisters the owned stream tag and BEFORE
    // `device_guard` restores any prior device.
    ScopedDeviceSwitchGuard device_guard;
    CufftOwnedStreamLease owned_lease;
    DirectLaunchScope launch_guard;
    LaunchErrorScope error_scope;
    bool acquired_ = false;

    explicit CufftEagerStreamScope(int d)
        : primary_ctx_scope(d),
          error_scope({BackendId::Cuda, d}) {
        const bool fast_owned = try_entry.owns && d == current_device()
            && backend_compute_stream_owned_here();
        if (!fast_owned) {
            if (!try_entry.owns) {
                // Non-blocking entry never drops the GIL or graph lock; decline
                // on contention so raw Var* metadata cannot go stale.
                slow_entry.reset(new ExecutorEntryScope(ExecutorEntryScope::NonBlocking{}));
                if (!slow_entry->entered) {
                    slow_entry.reset();
                    return;
                }
            }
            device_guard.switch_to(d, current_device());
        }
        cudaStream_t cur_stream = cuda_compute_stream(d);
        uint64 stream_tag = cuda_active_compute_stream_tag(d);
        if (stream_tag != kCufftExternalStreamTag
                && cur_stream != nullptr && cur_stream != cudaStreamPerThread) {
            owned_lease.acquire(d, cur_stream, stream_tag);
        }
        launch_guard.begin_compute({BackendId::Cuda, d}, !fast_owned);
        acquired_ = true;
    }

    bool acquired() const { return acquired_; }
};

inline PyObject* cufft_wrap(PyObject* like, VarPtr&& vp) {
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

} // namespace

PyObject* cufft_eager_rfft_1d(PyObject* x, double scale) {
    Var* xv = nullptr;
    int dev_id = -1;
    if (!cufft_can_eager(x, xv, dev_id)) return cufft_none();
    NanoString dt = xv->dtype();
    if (dt != ns_float32 && dt != ns_float64) return cufft_none();
    int nd = (int)xv->shape.size();
    int64 L = xv->shape[nd - 1];
    if (L <= 0) return cufft_none();
    int64 keep = L / 2 + 1;
    int64 batch = xv->num / L;
    VarPtr x_pin(xv);
    const NanoVector x_shape = xv->shape;
    const int64 x_num = xv->num;
    const int64 x_size = xv->size;
    void* const x_ptr = xv->mem_ptr;
    CufftEagerStreamScope stream_scope(dev_id);
    if (!stream_scope.acquired()) return cufft_none();

    auto stream = cuda_compute_stream(dev_id);
    uint64 stream_tag = cuda_active_compute_stream_tag(dev_id);
    CufftPlanKey key;
    std::memset(&key, 0, sizeof(key));
    key.batch = batch;
    key.n0 = 1;
    key.n1 = L;
    key.type = (int64)(dt == ns_float64 ? CUFFT_D2Z : CUFFT_R2C);
    key.device = dev_id;
    auto plan_entry = cufft_get_plan_eager(key, stream, stream_tag);
    cufftHandle plan = plan_entry->value;

    // Plan cache LRU eviction calls DeviceWaitScope which releases the GIL;
    // revalidate holder identity and eligibility before launching.
    Var* xv_now = nullptr;
    int dev_now = -1;
    if (!cufft_can_eager(x, xv_now, dev_now) || xv_now != x_pin.ptr || dev_now != dev_id
            || xv_now->dtype() != dt || xv_now->shape != x_shape
            || xv_now->num != x_num || xv_now->size != x_size || xv_now->mem_ptr != x_ptr)
        return cufft_none();

    NanoVector out_shape;
    for (int i = 0; i < nd - 1; ++i) out_shape.push_back(x_shape[i]);
    out_shape.push_back(keep);
    NanoString out_dt = (dt == ns_float64) ? ns_complex128 : ns_complex64;
    VarPtr out = cufft_alloc_var(out_shape, out_dt, dev_id);

    if (dt == ns_float32) {
        CUFFT_CALL(cufftExecR2C(plan, (cufftReal*)x_ptr, (cufftComplex*)out->mem_ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0) {
            cufft_scale_inplace_f32((float*)out->mem_ptr, out->num * 2, (float)scale, stream);
        }
    } else {
        CUFFT_CALL(cufftExecD2Z(plan, (cufftDoubleReal*)x_ptr, (cufftDoubleComplex*)out->mem_ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0) {
            cufft_scale_inplace_f64((double*)out->mem_ptr, out->num * 2, scale, stream);
        }
    }
    stream_scope.launch_guard.complete();
    return cufft_wrap(x, std::move(out));
}

PyObject* cufft_eager_irfft_1d(PyObject* x, int64 length, double scale) {
    Var* xv = nullptr;
    int dev_id = -1;
    if (!cufft_can_eager(x, xv, dev_id)) return cufft_none();
    NanoString dt = xv->dtype();
    if (dt != ns_complex64 && dt != ns_complex128) return cufft_none();
    int nd = (int)xv->shape.size();
    int64 keep = length / 2 + 1;
    if (length <= 0 || xv->shape[nd - 1] != keep) return cufft_none();
    int64 batch = xv->num / keep;
    VarPtr x_pin(xv);
    const NanoVector x_shape = xv->shape;
    const int64 x_num = xv->num;
    const int64 x_size = xv->size;
    void* const x_ptr = xv->mem_ptr;
    CufftEagerStreamScope stream_scope(dev_id);
    if (!stream_scope.acquired()) return cufft_none();

    auto stream = cuda_compute_stream(dev_id);
    uint64 stream_tag = cuda_active_compute_stream_tag(dev_id);
    CufftPlanKey key;
    std::memset(&key, 0, sizeof(key));
    key.batch = batch;
    key.n0 = 1;
    key.n1 = length;
    key.type = (int64)(dt == ns_complex128 ? CUFFT_Z2D : CUFFT_C2R);
    key.device = dev_id;
    auto plan_entry = cufft_get_plan_eager(key, stream, stream_tag);
    cufftHandle plan = plan_entry->value;

    Var* xv_now = nullptr;
    int dev_now = -1;
    if (!cufft_can_eager(x, xv_now, dev_now) || xv_now != x_pin.ptr || dev_now != dev_id
            || xv_now->dtype() != dt || xv_now->shape != x_shape
            || xv_now->num != x_num || xv_now->size != x_size || xv_now->mem_ptr != x_ptr)
        return cufft_none();

    Allocator* talloc = get_allocator(Device{BackendId::Cuda, dev_id}, true);
    Allocation scratch(talloc, x_size);
    // Out-of-place C2R/Z2D always overwrites its input buffer, so we must copy
    // into `scratch`. By linearity of DFT, fold well-conditioned scaling into
    // that copy pass and eliminate the post-FFT scaling pass (saving 33% HBM
    // traffic and one kernel launch).
    const bool fuse_prescale = (scale != 1.0) && std::isfinite(scale)
        && (dt == ns_complex128 || (std::fabs(scale) >= 1e-6 && std::fabs(scale) <= 1e6));
    if (fuse_prescale) {
        if (dt == ns_complex64) {
            cufft_copy_scale_f32((const float*)x_ptr, (float*)scratch.ptr,
                                 x_num * 2, (float)scale, stream);
        } else {
            cufft_copy_scale_f64((const double*)x_ptr, (double*)scratch.ptr,
                                 x_num * 2, scale, stream);
        }
    } else {
        checkCudaErrors(cudaMemcpyAsync(scratch.ptr, x_ptr, x_size, cudaMemcpyDeviceToDevice, stream));
    }

    NanoVector out_shape;
    for (int i = 0; i < nd - 1; ++i) out_shape.push_back(x_shape[i]);
    out_shape.push_back(length);
    NanoString out_dt = (dt == ns_complex128) ? ns_float64 : ns_float32;
    VarPtr out = cufft_alloc_var(out_shape, out_dt, dev_id);

    if (dt == ns_complex64) {
        CUFFT_CALL(cufftExecC2R(plan, (cufftComplex*)scratch.ptr, (cufftReal*)out->mem_ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0 && !fuse_prescale) {
            cufft_scale_inplace_f32((float*)out->mem_ptr, out->num, (float)scale, stream);
        }
    } else {
        CUFFT_CALL(cufftExecZ2D(plan, (cufftDoubleComplex*)scratch.ptr, (cufftDoubleReal*)out->mem_ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0 && !fuse_prescale) {
            cufft_scale_inplace_f64((double*)out->mem_ptr, out->num, scale, stream);
        }
    }
    stream_scope.launch_guard.complete();
    return cufft_wrap(x, std::move(out));
}

PyObject* cufft_eager_c2c_1d(PyObject* x, bool inverse, double scale) {
    Var* xv = nullptr;
    int dev_id = -1;
    if (!cufft_can_eager(x, xv, dev_id)) return cufft_none();
    NanoString dt = xv->dtype();
    if (dt != ns_complex64 && dt != ns_complex128) return cufft_none();
    int nd = (int)xv->shape.size();
    int64 L = xv->shape[nd - 1];
    if (L <= 0) return cufft_none();
    int64 batch = xv->num / L;
    VarPtr x_pin(xv);
    const NanoVector x_shape = xv->shape;
    const int64 x_num = xv->num;
    const int64 x_size = xv->size;
    void* const x_ptr = xv->mem_ptr;
    CufftEagerStreamScope stream_scope(dev_id);
    if (!stream_scope.acquired()) return cufft_none();

    auto stream = cuda_compute_stream(dev_id);
    uint64 stream_tag = cuda_active_compute_stream_tag(dev_id);
    CufftPlanKey key;
    std::memset(&key, 0, sizeof(key));
    key.batch = batch;
    key.n0 = 1;
    key.n1 = L;
    key.type = (int64)(dt == ns_complex128 ? CUFFT_Z2Z : CUFFT_C2C);
    key.device = dev_id;
    auto plan_entry = cufft_get_plan_eager(key, stream, stream_tag);
    cufftHandle plan = plan_entry->value;

    Var* xv_now = nullptr;
    int dev_now = -1;
    if (!cufft_can_eager(x, xv_now, dev_now) || xv_now != x_pin.ptr || dev_now != dev_id
            || xv_now->dtype() != dt || xv_now->shape != x_shape
            || xv_now->num != x_num || xv_now->size != x_size || xv_now->mem_ptr != x_ptr)
        return cufft_none();

    VarPtr out = cufft_alloc_var(x_shape, dt, dev_id);
    if (dt == ns_complex64) {
        CUFFT_CALL(cufftExecC2C(plan, (cufftComplex*)x_ptr, (cufftComplex*)out->mem_ptr,
                                inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0) {
            cufft_scale_inplace_f32((float*)out->mem_ptr, out->num * 2, (float)scale, stream);
        }
    } else {
        CUFFT_CALL(cufftExecZ2Z(plan, (cufftDoubleComplex*)x_ptr, (cufftDoubleComplex*)out->mem_ptr,
                                inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0) {
            cufft_scale_inplace_f64((double*)out->mem_ptr, out->num * 2, scale, stream);
        }
    }
    stream_scope.launch_guard.complete();
    return cufft_wrap(x, std::move(out));
}

PyObject* cufft_eager_fft_real_1d(PyObject* x, bool inverse, double scale) {
    Var* xv = nullptr;
    int dev_id = -1;
    if (!cufft_can_eager(x, xv, dev_id)) return cufft_none();
    NanoString dt = xv->dtype();
    if (dt != ns_float32 && dt != ns_float64) return cufft_none();
    int nd = (int)xv->shape.size();
    int64 L = xv->shape[nd - 1];
    if (L <= 0) return cufft_none();
    int64 keep = L / 2 + 1;
    int64 batch = xv->num / L;
    VarPtr x_pin(xv);
    const NanoVector x_shape = xv->shape;
    const int64 x_num = xv->num;
    const int64 x_size = xv->size;
    void* const x_ptr = xv->mem_ptr;
    CufftEagerStreamScope stream_scope(dev_id);
    if (!stream_scope.acquired()) return cufft_none();

    auto stream = cuda_compute_stream(dev_id);
    uint64 stream_tag = cuda_active_compute_stream_tag(dev_id);
    CufftPlanKey key;
    std::memset(&key, 0, sizeof(key));
    key.batch = batch;
    key.n0 = 1;
    key.n1 = L;
    key.type = (int64)(dt == ns_float64 ? CUFFT_D2Z : CUFFT_R2C);
    key.device = dev_id;
    auto plan_entry = cufft_get_plan_eager(key, stream, stream_tag);
    cufftHandle plan = plan_entry->value;

    Var* xv_now = nullptr;
    int dev_now = -1;
    if (!cufft_can_eager(x, xv_now, dev_now) || xv_now != x_pin.ptr || dev_now != dev_id
            || xv_now->dtype() != dt || xv_now->shape != x_shape
            || xv_now->num != x_num || xv_now->size != x_size || xv_now->mem_ptr != x_ptr)
        return cufft_none();

    Allocator* talloc = get_allocator(Device{BackendId::Cuda, dev_id}, true);
    size_t half_bytes = (size_t)batch * (size_t)keep * (dt == ns_float64 ? 16u : 8u);
    Allocation half_buf(talloc, half_bytes);

    NanoString out_dt = (dt == ns_float64) ? ns_complex128 : ns_complex64;
    VarPtr out = cufft_alloc_var(x_shape, out_dt, dev_id);
    if (dt == ns_float32) {
        CUFFT_CALL(cufftExecR2C(plan, (cufftReal*)x_ptr, (cufftComplex*)half_buf.ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        cufft_expand_hermitian_f32((const float*)half_buf.ptr, (float*)out->mem_ptr,
                                   batch, keep, L, (float)scale, inverse ? 1 : 0, stream);
    } else {
        CUFFT_CALL(cufftExecD2Z(plan, (cufftDoubleReal*)x_ptr, (cufftDoubleComplex*)half_buf.ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        cufft_expand_hermitian_f64((const double*)half_buf.ptr, (double*)out->mem_ptr,
                                   batch, keep, L, scale, inverse ? 1 : 0, stream);
    }
    stream_scope.launch_guard.complete();
    return cufft_wrap(x, std::move(out));
}

#if PY_VERSION_HEX >= 0x03090000
namespace {

inline bool cufft_exact_int64(PyObject* obj, int64& out) {
    if (!obj || PyBool_Check(obj) || !PyLong_CheckExact(obj)) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = static_cast<int64>(v);
    return true;
}

inline bool cufft_has_blocking_dict_attr(PyObject* obj) {
    PyObject** dict_ptr = _PyObject_GetDictPtr(obj);
    if (!dict_ptr || !*dict_ptr || !PyDict_CheckExact(*dict_ptr) || PyDict_GET_SIZE(*dict_ptr) == 0)
        return false;
    static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
    PyObject* d = *dict_ptr;
    if (PyDict_GET_SIZE(d) == 1 && PyDict_GetItem(d, k_ext_mutable) != nullptr)
        return false;
    static PyObject* k_wrapper_meta = PyUnicode_InternFromString("_torch_wrapper_meta");
    static PyObject* k_is_meta = PyUnicode_InternFromString("_is_meta");
    static PyObject* k_torch_meta = PyUnicode_InternFromString("_jittor_torch_meta");
    static PyObject* k_torch_meta_data = PyUnicode_InternFromString("_jittor_torch_meta_data");
    static PyObject* k_op_dispatch = PyUnicode_InternFromString("_jt_op_dispatch");
    static PyObject* k_force_cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    auto truthy = [&](PyObject* k) -> bool {
        if (!k) return false;
        PyObject* v = PyDict_GetItem(d, k);
        return v != nullptr && v != Py_None && v != Py_False;
    };
    return truthy(k_wrapper_meta) || truthy(k_is_meta) || truthy(k_torch_meta)
        || truthy(k_torch_meta_data) || truthy(k_op_dispatch) || truthy(k_force_cpu);
}

inline bool cufft_type_hooks_clean(PyObject* type_obj, PyObject* orig_tf) {
    if (!type_obj || type_obj == Py_None || !PyType_Check(type_obj)) return false;
    auto* tp = reinterpret_cast<PyTypeObject*>(type_obj);
    PyObject* td = tp->tp_dict;
    if (!td || !PyDict_CheckExact(td)) return false;
    static PyObject* k_tf = PyUnicode_InternFromString("__torch_function__");
    static PyObject* k_td = PyUnicode_InternFromString("__torch_dispatch__");
    PyObject* cur_tf = PyDict_GetItem(td, k_tf);
    if (orig_tf == Py_None) {
        if (cur_tf != nullptr && cur_tf != Py_None) return false;
    } else if (cur_tf != orig_tf) {
        return false;
    }
    PyObject* cur_td = PyDict_GetItem(td, k_td);
    if (cur_td != nullptr && cur_td != Py_None) return false;
    return true;
}

inline bool cufft_dispatch_hooks_clean(PyObject* md, PyObject* fft_md) {
    static PyObject* k_try = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_try_owner = PyUnicode_InternFromString("_NATIVE_TRY_DISPATCH_OWNER");
    static PyObject* k_sel = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_sel_owner = PyUnicode_InternFromString("_NATIVE_SELECT_OWNER");
    static PyObject* k_dc = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_dc_owner = PyUnicode_InternFromString("_NATIVE_DISPATCH_CONTEXT");
    static PyObject* k_bof = PyUnicode_InternFromString("_backend_of");
    static PyObject* k_ns = PyUnicode_InternFromString("_NATIVE_SELECT");
    static PyObject* k_nsfn = PyUnicode_InternFromString("_NATIVE_SELECT_FN");
    PyObject* try_fn = PyDict_GetItem(md, k_try);
    PyObject* try_owner = PyDict_GetItem(md, k_try_owner);
    if (!try_fn || try_fn != try_owner) return false;
    PyObject* sel_fn = PyDict_GetItem(md, k_sel);
    PyObject* sel_owner = PyDict_GetItem(md, k_sel_owner);
    if (!sel_fn || sel_fn != sel_owner) return false;
    PyObject* dc_fn = PyDict_GetItem(md, k_dc);
    PyObject* dc_owner = PyDict_GetItem(md, k_dc_owner);
    if (!dc_fn || dc_fn != dc_owner) return false;
    PyObject* canon_bof = PyDict_GetItem(md, k_bof);
    PyObject** dc_dp = _PyObject_GetDictPtr(dc_owner);
    if (!canon_bof || !dc_dp || !*dc_dp || PyDict_GetItem(*dc_dp, k_bof) != canon_bof)
        return false;
    PyObject* ns = PyDict_GetItem(md, k_ns);
    PyObject* nsfn = PyDict_GetItem(md, k_nsfn);
    if (ns == Py_False || (ns && ns != Py_None && ns != nsfn)) return false;
    if (!fft_md) return false;
    if (PyDict_GetItem(fft_md, k_try) != try_owner) return false;
    if (PyDict_GetItem(fft_md, k_dc) != dc_owner) return false;
    return true;
}

inline bool cufft_dispatch_clear(PyObject* dispatch_mod, PyObject* fft_mod,
                                 PyObject* op_name, PyObject* cache_list, bool& reentered) {
    reentered = false;
    static PyObject* k_gen = PyUnicode_InternFromString("generation");
    static PyObject* k_cands = PyUnicode_InternFromString("_candidates");
    static PyObject* k_cuda = PyUnicode_InternFromString("cuda");
    PyObject* md = PyModule_GetDict(dispatch_mod);
    PyObject* fft_md = PyModule_GetDict(fft_mod);
    if (!md || !fft_md || !cufft_dispatch_hooks_clean(md, fft_md)) return false;
    PyObject* gen_obj = PyDict_GetItem(md, k_gen);
    if (!gen_obj || !PyLong_CheckExact(gen_obj)) return false;
    int overflow = 0;
    long long gen = PyLong_AsLongLongAndOverflow(gen_obj, &overflow);
    if (overflow != 0 || (gen == -1 && PyErr_Occurred())) { PyErr_Clear(); return false; }
    PyObject* cached_gen = PyList_GET_ITEM(cache_list, 0);
    if (cached_gen && PyLong_CheckExact(cached_gen)) {
        int cov = 0;
        long long cg = PyLong_AsLongLongAndOverflow(cached_gen, &cov);
        if (cov == 0 && !(cg == -1 && PyErr_Occurred()) && cg == gen) {
            return PyList_GET_ITEM(cache_list, 1) == Py_True;
        }
        PyErr_Clear();
    }
    Py_INCREF(gen_obj);
    PyObjHolder gen_hold(gen_obj);
    PyObject* cands_fn = PyDict_GetItem(md, k_cands);
    if (!cands_fn) return false;
    reentered = true;
    PyObject* call_args[2] = {op_name, k_cuda};
    PyObject* cands_raw = PyObject_Vectorcall(cands_fn, call_args, 2, nullptr);
    if (!cands_raw) {
        PyErr_Clear();
        return false;
    }
    PyObjHolder cands(cands_raw);
    Py_ssize_t len = PySequence_Size(cands.obj);
    if (len < 0) {
        PyErr_Clear();
        return false;
    }
    // Revalidate all dispatch hooks and live generation after reentrant Python call.
    if (!cufft_dispatch_hooks_clean(md, fft_md)) return false;
    PyObject* gen_after_obj = PyDict_GetItem(md, k_gen);
    if (!gen_after_obj || !PyLong_CheckExact(gen_after_obj)) return false;
    int ov2 = 0;
    long long gen_after = PyLong_AsLongLongAndOverflow(gen_after_obj, &ov2);
    if (ov2 != 0 || (gen_after == -1 && PyErr_Occurred()) || gen_after != gen) {
        PyErr_Clear();
        return false;
    }
    PyObject* ok_obj = (len == 0) ? Py_True : Py_False;
    Py_INCREF(gen_hold.obj);
    Py_INCREF(ok_obj);
    PyList_SetItem(cache_list, 0, gen_hold.obj);
    PyList_SetItem(cache_list, 1, ok_obj);
    return len == 0;
}

PyObject* fast_fft_1d_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    Py_INCREF(state);
    PyObjHolder state_hold(state);
    PyObject* fallback = PyTuple_GET_ITEM(state, 0);
    const bool is_irfft = (PyTuple_GET_ITEM(state, 1) == Py_True);
    if (n >= 1 && n <= 4 && !keep_graph && !save_mem && !profiler_enable
            && !graph_capture_active() && !state_capture_active() && !step_trace_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0
            && accelerator_backend_id() == BackendId::Cuda) {
        static PyObject* kw_n = PyUnicode_InternFromString("n");
        static PyObject* kw_dim = PyUnicode_InternFromString("dim");
        static PyObject* kw_norm = PyUnicode_InternFromString("norm");
        static PyObject* k_nat_ops = PyUnicode_InternFromString("native_torch_operations");

        PyObject* x = args[0];
        PyObject* n_obj = (n >= 2) ? args[1] : Py_None;
        PyObject* dim_obj = (n >= 3) ? args[2] : nullptr;
        PyObject* norm_obj = (n >= 4) ? args[3] : Py_None;
        bool has_n = (n >= 2), has_dim = (n >= 3), has_norm = (n >= 4);
        bool args_ok = true;
        if (keywords && PyTuple_CheckExact(keywords)) {
            const Py_ssize_t nkw = PyTuple_GET_SIZE(keywords);
            for (Py_ssize_t i = 0; i < nkw; ++i) {
                PyObject* k = PyTuple_GET_ITEM(keywords, i);
                PyObject* v = args[n + i];
                if (k == kw_n || (PyUnicode_CheckExact(k) && PyUnicode_CompareWithASCIIString(k, "n") == 0)) {
                    if (has_n) { args_ok = false; break; }
                    n_obj = v; has_n = true;
                } else if (k == kw_dim || (PyUnicode_CheckExact(k) && PyUnicode_CompareWithASCIIString(k, "dim") == 0)) {
                    if (has_dim) { args_ok = false; break; }
                    dim_obj = v; has_dim = true;
                } else if (k == kw_norm || (PyUnicode_CheckExact(k) && PyUnicode_CompareWithASCIIString(k, "norm") == 0)) {
                    if (has_norm) { args_ok = false; break; }
                    norm_obj = v; has_norm = true;
                } else {
                    args_ok = false;
                    break;
                }
            }
        }
        if (args_ok) {
            PyObject* tensor_type = PyTuple_GET_ITEM(state, 2);
            PyObject* param_type = PyTuple_GET_ITEM(state, 3);
            PyObject* ctx_state = PyTuple_GET_ITEM(state, 4);
            PyObject* orig_impl = PyTuple_GET_ITEM(state, 5);
            PyObject* dispatch_mod = PyTuple_GET_ITEM(state, 6);
            PyObject* fft_mod = PyTuple_GET_ITEM(state, 7);
            PyObject* orig_tensor_tf = PyTuple_GET_ITEM(state, 8);
            PyObject* orig_param_tf = PyTuple_GET_ITEM(state, 9);
            PyObject* op_name = PyTuple_GET_ITEM(state, 10);
            PyObject* cache_list = PyTuple_GET_ITEM(state, 11);

            PyObject* xt = reinterpret_cast<PyObject*>(Py_TYPE(x));
            const bool type_ok = (xt == tensor_type) || (param_type != Py_None && xt == param_type);
            if (type_ok && GET_INITED_FLAG(VarHolder, 1, x)
                    && cufft_type_hooks_clean(tensor_type, orig_tensor_tf)
                    && (param_type == Py_None || cufft_type_hooks_clean(param_type, orig_param_tf))
                    && !cufft_has_blocking_dict_attr(x)) {
                PyObject* nat_ops = PyDict_CheckExact(ctx_state)
                    ? PyDict_GetItem(ctx_state, k_nat_ops) : nullptr;
                PyObject* cur_impl = nullptr;
                PyObjHolder cur_impl_owned;
                if (nat_ops) {
                    if (PyDict_CheckExact(nat_ops)) {
                        cur_impl = PyDict_GetItem(nat_ops, op_name);
                    } else {
                        cur_impl_owned.obj = PyObject_GetItem(nat_ops, op_name);
                        if (!cur_impl_owned.obj) PyErr_Clear();
                        cur_impl = cur_impl_owned.obj;
                    }
                }
                bool reentered = false;
                if (cur_impl == orig_impl && cufft_dispatch_clear(dispatch_mod, fft_mod, op_name, cache_list, reentered)) {
                    bool still_ok = true;
                    if (reentered) {
                        PyObject* nat_ops2 = PyDict_CheckExact(ctx_state)
                            ? PyDict_GetItem(ctx_state, k_nat_ops) : nullptr;
                        PyObject* cur_impl2 = nullptr;
                        PyObjHolder cur_impl2_owned;
                        if (nat_ops2) {
                            if (PyDict_CheckExact(nat_ops2)) {
                                cur_impl2 = PyDict_GetItem(nat_ops2, op_name);
                            } else {
                                cur_impl2_owned.obj = PyObject_GetItem(nat_ops2, op_name);
                                if (!cur_impl2_owned.obj) PyErr_Clear();
                                cur_impl2 = cur_impl2_owned.obj;
                            }
                        }
                        still_ok = (cur_impl2 == orig_impl)
                            && cufft_type_hooks_clean(tensor_type, orig_tensor_tf)
                            && (param_type == Py_None || cufft_type_hooks_clean(param_type, orig_param_tf))
                            && !cufft_has_blocking_dict_attr(x);
                    }
                    auto* vh = still_ok ? GET_RAW_PTR(VarHolder, x) : nullptr;
                    if (vh) {
                    Var* xv = vh->var;
                    if (xv && !xv->is_meta && xv->shape.size() > 0 && xv->num > 0) {
                        const int nd = static_cast<int>(xv->shape.size());
                        int64 dim_val = -1;
                        bool dim_ok = true;
                        if (dim_obj != nullptr) {
                            dim_ok = cufft_exact_int64(dim_obj, dim_val)
                                && (dim_val == -1 || dim_val == nd - 1);
                        }
                        int64 req_n = -1;
                        bool n_ok = true;
                        if (n_obj != Py_None) {
                            n_ok = cufft_exact_int64(n_obj, req_n) && req_n >= 1;
                        }
                        int norm_mode = 0; // 0=backward, 1=forward, 2=ortho
                        bool norm_ok = true;
                        if (norm_obj != Py_None) {
                            if (!PyUnicode_CheckExact(norm_obj)) {
                                norm_ok = false;
                            } else if (PyUnicode_CompareWithASCIIString(norm_obj, "backward") == 0) {
                                norm_mode = 0;
                            } else if (PyUnicode_CompareWithASCIIString(norm_obj, "forward") == 0) {
                                norm_mode = 1;
                            } else if (PyUnicode_CompareWithASCIIString(norm_obj, "ortho") == 0) {
                                norm_mode = 2;
                            } else {
                                norm_ok = false;
                            }
                        }
                        if (dim_ok && n_ok && norm_ok) {
                            const int64 last = xv->shape[nd - 1];
                            int64 length = 0;
                            bool len_ok = false;
                            if (!is_irfft) {
                                length = (req_n < 0) ? last : req_n;
                                len_ok = (length == last && length > 0);
                            } else {
                                length = (req_n < 0) ? (2 * (last - 1)) : req_n;
                                len_ok = (length >= 1 && last == (length / 2 + 1));
                            }
                            if (len_ok) {
                                double scale = 1.0;
                                if (norm_mode == 2) {
                                    scale = 1.0 / std::sqrt(static_cast<double>(length));
                                } else if (norm_mode == 1) {
                                    scale = is_irfft ? 1.0 : (1.0 / static_cast<double>(length));
                                } else {
                                    scale = is_irfft ? (1.0 / static_cast<double>(length)) : 1.0;
                                }
                                PyObject* res = is_irfft
                                    ? cufft_eager_irfft_1d(x, length, scale)
                                    : cufft_eager_rfft_1d(x, scale);
                                if (!res) return nullptr;
                                if (res != Py_None) return res;
                                Py_DECREF(res);
                            }
                        }
                    }
                    }
                }
            }
        }
    }
    if (fallback == Py_None) return cufft_none();
    return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), keywords);
}

PyObject* make_fast_fft_1d(bool is_irfft, PyObject* fallback, PyObject* tensor_type,
                           PyObject* param_type, PyObject* ctx_state, PyObject* orig_impl,
                           PyObject* dispatch_mod, PyObject* fft_mod,
                           PyObject* orig_tensor_tf, PyObject* orig_param_tf) {
    static PyMethodDef rfft_def = {
        "rfft", reinterpret_cast<PyCFunction>(fast_fft_1d_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    static PyMethodDef irfft_def = {
        "irfft", reinterpret_cast<PyCFunction>(fast_fft_1d_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObjHolder op_name(PyUnicode_InternFromString(is_irfft ? "fft.irfft" : "fft.rfft"));
    PyObjHolder cache_list(PyList_New(2));
    if (!op_name.obj || !cache_list.obj) return nullptr;
    PyObject* neg1 = PyLong_FromLong(-1);
    if (!neg1) return nullptr;
    Py_INCREF(Py_False);
    PyList_SET_ITEM(cache_list.obj, 0, neg1);
    PyList_SET_ITEM(cache_list.obj, 1, Py_False);
    PyObject* flag_obj = is_irfft ? Py_True : Py_False;
    PyObjHolder state(PyTuple_Pack(
        12, fallback, flag_obj, tensor_type, param_type, ctx_state, orig_impl,
        dispatch_mod, fft_mod, orig_tensor_tf, orig_param_tf, op_name.obj, cache_list.obj));
    if (!state.obj) return nullptr;
    return PyCFunction_NewEx(is_irfft ? &irfft_def : &rfft_def, state.obj, nullptr);
}

} // namespace
#endif

PyObject* make_fast_rfft(PyObject* fallback, PyObject* tensor_type, PyObject* param_type,
                         PyObject* ctx_state, PyObject* orig_impl, PyObject* dispatch_mod,
                         PyObject* fft_mod, PyObject* orig_tensor_tf, PyObject* orig_param_tf) {
#if PY_VERSION_HEX >= 0x03090000
    return make_fast_fft_1d(false, fallback, tensor_type, param_type, ctx_state,
                            orig_impl, dispatch_mod, fft_mod, orig_tensor_tf, orig_param_tf);
#else
    (void)tensor_type; (void)param_type; (void)ctx_state; (void)orig_impl;
    (void)dispatch_mod; (void)fft_mod; (void)orig_tensor_tf; (void)orig_param_tf;
    Py_INCREF(fallback);
    return fallback;
#endif
}

PyObject* make_fast_irfft(PyObject* fallback, PyObject* tensor_type, PyObject* param_type,
                          PyObject* ctx_state, PyObject* orig_impl, PyObject* dispatch_mod,
                          PyObject* fft_mod, PyObject* orig_tensor_tf, PyObject* orig_param_tf) {
#if PY_VERSION_HEX >= 0x03090000
    return make_fast_fft_1d(true, fallback, tensor_type, param_type, ctx_state,
                            orig_impl, dispatch_mod, fft_mod, orig_tensor_tf, orig_param_tf);
#else
    (void)tensor_type; (void)param_type; (void)ctx_state; (void)orig_impl;
    (void)dispatch_mod; (void)fft_mod; (void)orig_tensor_tf; (void)orig_param_tf;
    Py_INCREF(fallback);
    return fallback;
#endif
}

} // jittor
