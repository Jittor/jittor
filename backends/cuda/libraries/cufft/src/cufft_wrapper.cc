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
#include <map>
#include <mutex>
#include <vector>
#include "stream_compat.h"
#include "cufft_wrapper.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include "runtime/async_exec.h"
#include "runtime/backend_streams.h"
#include "runtime/graph_capture.h"
#include "runtime/tensor_placement.h"
#include "core/var_holder.h"
#include "mem/allocator.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "device_plan_cache.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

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
    if (graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda)
        return false;
    if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) return false;
    PyTypeObject* t = Py_TYPE(obj);
    static PyObject* k_frontend_backend = PyUnicode_InternFromString("_frontend_backend");
    if (t != &PyjtVarHolder.ht_type
            && (!t->tp_dict || !k_frontend_backend || PyDict_GetItem(t->tp_dict, k_frontend_backend) == nullptr))
        return false;
    auto* vh = GET_RAW_PTR(VarHolder, obj);
    Var* v = vh->var;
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
    ExecutorEntryScope entry;
    // Member destruction order guarantees `~CufftEagerStreamScope()` finishes
    // `backend_compute_stream_release()` BEFORE `owned_lease` unregisters the
    // owned stream tag (and releases cleanly if `backend_compute_stream_acquire`
    // throws). This closes both entry and exit stream-handoff windows.
    CufftOwnedStreamLease owned_lease;
    int dev_id;
    explicit CufftEagerStreamScope(int d) : dev_id(d) {
        if (d != current_device()) set_current_device(d);
        cudaStream_t cur_stream = cuda_compute_stream(d);
        uint64 stream_tag = cuda_active_compute_stream_tag(d);
        if (stream_tag != kCufftExternalStreamTag
                && cur_stream != nullptr && cur_stream != cudaStreamPerThread) {
            owned_lease.acquire(d, cur_stream, stream_tag);
        }
        backend_compute_stream_acquire();
    }
    ~CufftEagerStreamScope() {
        if (dev_id >= 0 && dev_id < 64) {
            try {
                backend_compute_stream_release(1ull << dev_id);
            } catch (const std::exception& error) {
                LOGe << "cuFFT eager stream handoff release failed:" << error.what();
            } catch (...) {
                LOGe << "cuFFT eager stream handoff release failed with an unknown exception";
            }
        }
    }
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
    CufftEagerStreamScope stream_scope(dev_id);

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

    NanoVector out_shape;
    for (int i = 0; i < nd - 1; ++i) out_shape.push_back(xv->shape[i]);
    out_shape.push_back(keep);
    NanoString out_dt = (dt == ns_float64) ? ns_complex128 : ns_complex64;
    VarPtr out = cufft_alloc_var(out_shape, out_dt, dev_id);

    if (dt == ns_float32) {
        CUFFT_CALL(cufftExecR2C(plan, (cufftReal*)xv->mem_ptr, (cufftComplex*)out->mem_ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0) {
            cufft_scale_inplace_f32((float*)out->mem_ptr, out->num * 2, (float)scale, stream);
        }
    } else {
        CUFFT_CALL(cufftExecD2Z(plan, (cufftDoubleReal*)xv->mem_ptr, (cufftDoubleComplex*)out->mem_ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0) {
            cufft_scale_inplace_f64((double*)out->mem_ptr, out->num * 2, scale, stream);
        }
    }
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
    CufftEagerStreamScope stream_scope(dev_id);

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

    Allocator* talloc = get_allocator(Device{BackendId::Cuda, dev_id}, true);
    Allocation scratch(talloc, xv->size);
    checkCudaErrors(cudaMemcpyAsync(scratch.ptr, xv->mem_ptr, xv->size, cudaMemcpyDeviceToDevice, stream));

    NanoVector out_shape;
    for (int i = 0; i < nd - 1; ++i) out_shape.push_back(xv->shape[i]);
    out_shape.push_back(length);
    NanoString out_dt = (dt == ns_complex128) ? ns_float64 : ns_float32;
    VarPtr out = cufft_alloc_var(out_shape, out_dt, dev_id);

    if (dt == ns_complex64) {
        CUFFT_CALL(cufftExecC2R(plan, (cufftComplex*)scratch.ptr, (cufftReal*)out->mem_ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0) {
            cufft_scale_inplace_f32((float*)out->mem_ptr, out->num, (float)scale, stream);
        }
    } else {
        CUFFT_CALL(cufftExecZ2D(plan, (cufftDoubleComplex*)scratch.ptr, (cufftDoubleReal*)out->mem_ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0) {
            cufft_scale_inplace_f64((double*)out->mem_ptr, out->num, scale, stream);
        }
    }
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
    CufftEagerStreamScope stream_scope(dev_id);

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

    VarPtr out = cufft_alloc_var(xv->shape, dt, dev_id);
    if (dt == ns_complex64) {
        CUFFT_CALL(cufftExecC2C(plan, (cufftComplex*)xv->mem_ptr, (cufftComplex*)out->mem_ptr,
                                inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0) {
            cufft_scale_inplace_f32((float*)out->mem_ptr, out->num * 2, (float)scale, stream);
        }
    } else {
        CUFFT_CALL(cufftExecZ2Z(plan, (cufftDoubleComplex*)xv->mem_ptr, (cufftDoubleComplex*)out->mem_ptr,
                                inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
        cufft_note_exec_done(plan_entry.get(), stream);
        if (scale != 1.0) {
            cufft_scale_inplace_f64((double*)out->mem_ptr, out->num * 2, scale, stream);
        }
    }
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
    CufftEagerStreamScope stream_scope(dev_id);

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

    Allocator* talloc = get_allocator(Device{BackendId::Cuda, dev_id}, true);
    size_t half_bytes = (size_t)batch * (size_t)keep * (dt == ns_float64 ? 16u : 8u);
    Allocation half_buf(talloc, half_bytes);

    NanoString out_dt = (dt == ns_float64) ? ns_complex128 : ns_complex64;
    VarPtr out = cufft_alloc_var(xv->shape, out_dt, dev_id);
    if (dt == ns_float32) {
        CUFFT_CALL(cufftExecR2C(plan, (cufftReal*)xv->mem_ptr, (cufftComplex*)half_buf.ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        cufft_expand_hermitian_f32((const float*)half_buf.ptr, (float*)out->mem_ptr,
                                   batch, keep, L, (float)scale, inverse ? 1 : 0, stream);
    } else {
        CUFFT_CALL(cufftExecD2Z(plan, (cufftDoubleReal*)xv->mem_ptr, (cufftDoubleComplex*)half_buf.ptr));
        cufft_note_exec_done(plan_entry.get(), stream);
        cufft_expand_hermitian_f64((const double*)half_buf.ptr, (double*)out->mem_ptr,
                                   batch, keep, L, scale, inverse ? 1 : 0, stream);
    }
    return cufft_wrap(x, std::move(out));
}

} // jittor
