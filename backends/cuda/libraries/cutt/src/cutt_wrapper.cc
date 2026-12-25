// ***************************************************************
// Copyright (c) 2019 
//     Dun Liang <randonlang@gmail.com>
//     Guowei Yang <471184555@qq.com>
// All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "stream_compat.h"
#include "cutt_wrapper.h"
#include "device_plan_cache.h"

namespace jittor {

struct CuttAllocation { Allocator* allocator; int device; };
static std::mutex cutt_alloc_mu;
static std::unordered_map<void*, CuttAllocation> cutt_allocators;
static std::atomic<uint64> cutt_callback_failures{0};

void jt_alloc(void** p, size_t len, size_t& allocation) {
    auto* allocator = runtime_executor().allocator;
    int device = -1;
    checkCudaErrors(cudaGetDevice(&device));
    *p = allocator->alloc(len, allocation);
    if (*p) {
        std::lock_guard<std::mutex> lock(cutt_alloc_mu);
        cutt_allocators.emplace(*p, CuttAllocation{allocator, device});
    }
}

void jt_free(void* p, size_t len, size_t& allocation) {
    if (!p) return;
    CuttAllocation owner{};
    bool restore_needed = false;
    auto restore_owner = [&]() {
        if (!restore_needed) return;
        restore_needed = false;
        try {
            std::lock_guard<std::mutex> lock(cutt_alloc_mu);
            cutt_allocators.emplace(p, owner);
        } catch (...) {
            // Never allow an exception to escape a noexcept vendor destructor.
        }
    };
    // cuTT calls this from its own destructors: an outer plan guard cannot
    // catch an exception that already crossed one of their noexcept frames.
    try {
        {
            std::lock_guard<std::mutex> lock(cutt_alloc_mu);
            auto found = cutt_allocators.find(p);
            if (found == cutt_allocators.end()) {
                cutt_callback_failures.fetch_add(1, std::memory_order_relaxed);
                LOGe << "cuTT attempted to free an allocation without its original owner";
                return;
            }
            owner = found->second;
            cutt_allocators.erase(found);
            restore_needed = true;
        }
        CacheDeviceScope device(owner.device, true);
        if (!device.active) {
            restore_owner();
            cutt_callback_failures.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        owner.allocator->free(p, len, allocation);
        restore_needed = false;
    } catch (const std::exception& error) {
        restore_owner();
        cutt_callback_failures.fetch_add(1, std::memory_order_relaxed);
        LOGe << "cuTT allocation cleanup failed:" << error.what();
    } catch (...) {
        restore_owner();
        cutt_callback_failures.fetch_add(1, std::memory_order_relaxed);
        LOGe << "cuTT allocation cleanup failed with an unknown exception";
    }
}

// A quantum-circuit step meets well over a hundred distinct (shape, perm)
// keys; a plan is a few small device arrays, so a large bank is cheap while a
// miss costs a host-built plan (~200 us) and cannot happen inside a recording.
int cutt_max_cache_size = 4096;
static constexpr uint64 kCuttExternalStreamTag = ~uint64(0);
static bool cutt_grown_this_recording = false;
struct DestroyCuttPlan {
    static bool destroy(cuttHandle plan) {
        uint64 before = cutt_callback_failures.load(std::memory_order_relaxed);
        auto status = cuttDestroy(plan);
        if (status != CUTT_SUCCESS) LOGe << "cuttDestroy failed with" << (int)status;
        return status == CUTT_SUCCESS
            && cutt_callback_failures.load(std::memory_order_relaxed) == before;
    }
};
using CuttDeviceCache = DevicePlanCache<CuttPlanKey, cuttHandle,
    CuttPlanKeyHash, CuttPlanKeyEq, DestroyCuttPlan>;
static std::mutex cutt_cache_mu;
static std::map<int, std::unique_ptr<CuttDeviceCache>> cutt_devices;
// Retained across `cutt_initer` teardown so concurrent stream destruction
// still retires tags and drains detached plans before `cudaStreamDestroy`.
static std::map<int, std::shared_ptr<CuttDeviceCache::BankState>> cutt_bank_states;
static bool cutt_destroy_cb_registered = false;
static std::atomic<bool> cutt_shutting_down{false};
static std::atomic<bool> cutt_retirement_degraded{false};

static std::shared_ptr<CuttDeviceCache::BankState> cutt_state_locked(int device) {
    auto found = cutt_bank_states.find(device);
    if (found != cutt_bank_states.end()) return found->second;
    auto st = std::make_shared<CuttDeviceCache::BankState>(device);
    cutt_bank_states.emplace(device, st);
    return st;
}

static void cutt_on_user_stream_destroy(int device, uint64 stream_handle) {
    if (!stream_handle) return;
    cudaStream_t target_stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const uint64 owned_tag = cuda_user_stream_owned_tag(device, stream_handle);
    std::shared_ptr<CuttDeviceCache::BankState> state;
    {
        std::lock_guard<std::mutex> lock(cutt_cache_mu);
        if (owned_tag) {
            try {
                state = cutt_state_locked(device);
                state->retire_owned_stream_tag(owned_tag);
            } catch (const std::exception& error) {
                cutt_retirement_degraded.store(true, std::memory_order_release);
                LOGe << "cuTT stream retirement bookkeeping failed; failing closed:" << error.what();
                auto st_it = cutt_bank_states.find(device);
                if (st_it != cutt_bank_states.end()) {
                    state = st_it->second;
                    state->retirement_degraded.store(true, std::memory_order_release);
                }
            } catch (...) {
                cutt_retirement_degraded.store(true, std::memory_order_release);
                auto st_it = cutt_bank_states.find(device);
                if (st_it != cutt_bank_states.end()) {
                    state = st_it->second;
                    state->retirement_degraded.store(true, std::memory_order_release);
                }
            }
        } else {
            auto st_it = cutt_bank_states.find(device);
            if (st_it != cutt_bank_states.end()) state = st_it->second;
        }
    }
    // Detach and destroy matching cached plans one by one without allocating
    // temporary vectors, so cached references are always released outside
    // `cutt_cache_mu` before waiting for any active execution leases.
    for (;;) {
        std::shared_ptr<CuttDeviceCache::Plan> detached;
        uint64 matched_tag = 0;
        {
            std::lock_guard<std::mutex> lock(cutt_cache_mu);
            auto dev_it = cutt_devices.find(device);
            if (dev_it != cutt_devices.end()) {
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
            for (;;) {
                std::shared_ptr<CuttDeviceCache::Plan> extra;
                {
                    std::lock_guard<std::mutex> lock(cutt_cache_mu);
                    auto dev_it = cutt_devices.find(device);
                    if (dev_it != cutt_devices.end()) {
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

static void cutt_ensure_destroy_cb_registered() {
    bool need_register = false;
    {
        std::lock_guard<std::mutex> lock(cutt_cache_mu);
        if (!cutt_destroy_cb_registered) {
            cutt_destroy_cb_registered = true;
            need_register = true;
        }
    }
    if (need_register) {
        register_cuda_user_stream_destroy_callback(&cutt_on_user_stream_destroy);
    }
}

static CuttDeviceCache& cutt_cache_locked(int device) {
    auto found = cutt_devices.find(device);
    if (found != cutt_devices.end()) return *found->second;
    auto st = cutt_state_locked(device);
    auto cache = std::unique_ptr<CuttDeviceCache>(new CuttDeviceCache(device, st));
    auto* result = cache.get();
    cutt_devices.emplace(device, std::move(cache));
    return *result;
}

int cutt_plan_cache_size(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cutt_cache_mu);
    int total = 0;
    for (const auto& bank : cutt_devices)
        if (device < 0 || bank.first == device) total += (int)bank.second->plans.size();
    return total;
}

uint64 cutt_plan_build_count(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cutt_cache_mu);
    uint64 total = 0;
    for (const auto& bank : cutt_bank_states)
        if (device < 0 || bank.first == device) total += bank.second->builds.load(std::memory_order_relaxed);
    return total;
}

uint64 cutt_plan_destroy_count(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cutt_cache_mu);
    uint64 total = 0;
    for (const auto& bank : cutt_bank_states)
        if (device < 0 || bank.first == device) total += bank.second->destroys.load(std::memory_order_relaxed);
    return total;
}

uint64 cutt_plan_destroy_failures(int device) {
    ExecutorEntryScope entry;
    std::lock_guard<std::mutex> lock(cutt_cache_mu);
    uint64 total = 0;
    for (const auto& bank : cutt_bank_states)
        if (device < 0 || bank.first == device) total += bank.second->destroy_failures.load(std::memory_order_relaxed);
    return total;
}

void cutt_set_plan_cache_size(int size) {
    ExecutorEntryScope entry;
    std::vector<std::shared_ptr<CuttDeviceCache::Plan>> evicted;
    {
        std::lock_guard<std::mutex> lock(cutt_cache_mu);
        cutt_max_cache_size = size < 1 ? 1 : size;
        for (auto& bank : cutt_devices)
            bank.second->trim_into(cutt_max_cache_size, evicted);
    }
    evicted.clear();
}

static bool cutt_acquire_plan(const CuttPlanKey& key,
                              std::shared_ptr<CuttDeviceCache::Plan>& out_plan) {
    CHECK(!cutt_shutting_down.load(std::memory_order_acquire))
        << "cuTT plan cache cannot be used during shutdown";
    int device = -1;
    checkCudaErrors(cudaGetDevice(&device));
    // The key is filled in by cutt_transpose_op from cudaGetDevice() on the
    // line before this call, so a mismatch is the framework contradicting
    // itself rather than anything the caller passed in.
    ASSERT(device == key.device) << "cuTT plan key must name the current device";
    cutt_ensure_destroy_cb_registered();

    cudaStream_t cur_stream = cuda_compute_stream(device);
    uint64 stream_tag = cuda_active_compute_stream_tag(device);
    const bool is_external = (stream_tag == kCuttExternalStreamTag);
    const bool is_owned_user_stream =
        !is_external && cur_stream != nullptr && cur_stream != cudaStreamPerThread;

    CuttPlanKey lookup_key = key;
    lookup_key.stream_tag = stream_tag;

    CuttDeviceCache* cache_ptr = nullptr;
    std::shared_ptr<CuttDeviceCache::BankState> state;
    std::shared_ptr<CuttDeviceCache::Plan> plan;
    std::vector<std::shared_ptr<CuttDeviceCache::Plan>> evicted;
    size_t current_cache_size = 0;
    {
        std::lock_guard<std::mutex> lock(cutt_cache_mu);
        CHECK(!cutt_shutting_down.load(std::memory_order_acquire))
            << "cuTT plan cache cannot be used during shutdown";
        cache_ptr = &cutt_cache_locked(device);
        state = cache_ptr->state;
        if (is_owned_user_stream) {
            const uint64 live_tag = cuda_user_stream_owned_tag(
                device, reinterpret_cast<uint64>(cur_stream));
            USER_CHECK(!cutt_retirement_degraded.load(std::memory_order_acquire)
                       && live_tag == stream_tag && !state->is_owned_tag_retired(stream_tag))
                << "Cannot use cuTT on a CUDA stream that is being destroyed or already retired";
        }
        if (auto found = cache_ptr->find(lookup_key)) {
            if (!is_external || found->last_raw_stream == cur_stream) {
                out_plan = std::move(found);
                return true;
            }
            // cuTT bakes the CUDA stream into the plan at creation time and has
            // no cuttSetStream API, so a different external stream must replace
            // the stale entry.
            cache_ptr->erase_key_into(lookup_key, evicted);
        }
        current_cache_size = cache_ptr->plans.size();
        if (!graph_capture_recording) {
            // Allocate unarmed `Plan` before registering so `bad_alloc` cannot
            // leak an owned-stream registration count.
            cudaStream_t owner_stream = is_external ? nullptr : cur_stream;
            plan = std::make_shared<CuttDeviceCache::Plan>(
                state, owner_stream, stream_tag, cur_stream, false);
            if (is_owned_user_stream) {
                USER_CHECK(state->try_register_owned_stream_plan(stream_tag))
                    << "Cannot build cuTT plan on a CUDA stream that is being destroyed";
                plan->tracks_owned_stream = true;
            }
            cache_ptr->reserve_one_into(cutt_max_cache_size, evicted);
        }
    }
    evicted.clear();

    if (graph_capture_recording) {
        // cuttPlan copies the plan from pageable host memory on the stream
        // being recorded. Refuse this recording instead; the replay that
        // follows builds the plan, and the next recording finds it -- once
        // the bank holds the step's whole working set, so a miss here also
        // doubles the limit (once per recording).
        if (!cutt_grown_this_recording) {
            cutt_grown_this_recording = true;
            cutt_max_cache_size = std::max(cutt_max_cache_size,
                (int)std::min<size_t>(2 * current_cache_size + 2, 1 << 16));
        }
        graph_capture_refuse("a cuTT transpose plan was not cached yet", true);
        return false;
    }
    cutt_grown_this_recording = false;

    int rank = (int)lookup_key.rank;
    int shape[CUTT_PLAN_MAX_RANK], permutation[CUTT_PLAN_MAX_RANK];
    for (int i = 0; i < rank; i++) {
        shape[i] = (int)lookup_key.shape[i];
        permutation[i] = (int)lookup_key.permutation[i];
    }
    auto status = cuttPlan(&plan->value, rank, shape, permutation,
                           (size_t)lookup_key.dsize, cur_stream);
    CHECK(status == CUTT_SUCCESS) << "cuttPlan failed with" << (int)status
        << "rank" << rank << "dsize" << lookup_key.dsize;
    plan->ready = true;

    // Keep `plan` alive outside `cutt_cache_mu` so an exception in `publish`
    // never runs `~Plan()` (and CUDA sync) while holding `cutt_cache_mu`.
    {
        std::lock_guard<std::mutex> lock(cutt_cache_mu);
        if (cutt_shutting_down.load(std::memory_order_acquire)
                || (is_owned_user_stream && (cutt_retirement_degraded.load(std::memory_order_acquire) || state->is_owned_tag_retired(stream_tag)))) {
            out_plan = plan;
        } else if (auto existing = cache_ptr->find(lookup_key)) {
            out_plan = std::move(existing);
        } else {
            out_plan = cache_ptr->publish(lookup_key, plan);
        }
    }
    plan.reset();
    return true;
}

bool cutt_execute(const CuttPlanKey& key, void* idata, void* odata) {
    ExecutorEntryScope entry;
    std::shared_ptr<CuttDeviceCache::Plan> plan;
    if (!cutt_acquire_plan(key, plan)) return false;
    auto exec_status = cuttExecute(plan->value, idata, odata);
    CHECK(exec_status == CUTT_SUCCESS) << "cuttExecute failed with" << (int)exec_status;
    return true;
}

void cutt_clear_plan_cache(int device) {
    ExecutorEntryScope entry;
    std::vector<std::shared_ptr<CuttDeviceCache::Plan>> evicted;
    {
        std::lock_guard<std::mutex> lock(cutt_cache_mu);
        for (auto& bank : cutt_devices)
            if (device < 0 || bank.first == device) bank.second->clear_into(evicted);
    }
    evicted.clear();
}

struct cutt_initer {
    cutt_initer() {
        custom_cuda_malloc = jt_alloc;
        custom_cuda_free = jt_free;
        cutt_ensure_destroy_cb_registered();
        LOGv << "cuttCreate finished";
    }
    ~cutt_initer() {
        cutt_shutting_down.store(true, std::memory_order_release);
        std::map<int, std::unique_ptr<CuttDeviceCache>> banks;
        {
            std::lock_guard<std::mutex> lock(cutt_cache_mu);
            banks.swap(cutt_devices);
        }
        for (auto& bank : banks) bank.second->clear();
        banks.clear();
        LOGv << "cuttDestroy finished";
    }
} cutt_init;

} // namespace jittor
