#pragma once
#include <atomic>
#include <condition_variable>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "bindings/pyjt/gil.h"
#include "cache_device_scope.h"
#include "runtime/backend_streams.h"
#include "runtime/graph_capture.h"

namespace jittor {

// Checked execution-time device synchronization for cross-stream plan/workspace
// reuse. Unlike `wait_for_cached_plan` (which is reporting-only for destructors),
// this propagates synchronization failures so execution never fails open.
inline void sync_device_for_plan_reuse() {
    cudaError_t status = cudaSuccess;
    {
        DeviceWaitScope wait;
        status = cudaDeviceSynchronize();
    }
    checkCudaErrors(status);
}

// One bank owns plans for one device across compute streams (PTDS, owned user
// streams, and external non-owning streams). Eviction is least recently used:
// `find` moves a hit to the back.
//
// Lifetime state (`BankState`) is refcounted via `std::shared_ptr` so plans
// detached by eviction, clear, stream-destroy callbacks, or process shutdown
// can safely complete teardown without touching a destroyed bank.
//
// Owned user streams are tracked by their globally unique, monotonic
// `stream_tag` (never by recycled raw `cudaStream_t` pointers):
//   - Every live owned-stream `Plan` increments `live_owned_stream_plans[tag]`
//     only after the `Plan` object is constructed, and decrements it at the
//     very end of `~Plan()` (after stream sync, event destroy, and handle
//     destroy finish).
//   - `on_user_stream_destroy` records `tag` in `retired_owned_stream_tags`
//     before erasing cached plans and waiting for `live_owned_stream_plans[tag] == 0`.
//   - Acquisitions validate BOTH `!is_owned_tag_retired(tag)` AND
//     `cuda_user_stream_owned_tag(device, cur_stream) == tag` (blocking streams
//     destroyed before first use or after callback return).
//   - Once the runtime removes `gen = tag >> 1` from its live registry
//     (`cuda_owned_stream_status(gen) != OwnedStreamState::Live`), the runtime
//     check rejects `tag` forever, so `retire_owned_stream_tag` prunes non-Live
//     entries once size reaches the pruning threshold (64), bounding memory to
//     O(threshold + concurrently retiring live streams).
template<class Key, class Handle, class Hash, class Equal, class Destroy>
struct DevicePlanCache {
    struct BankState {
        int device;
        std::atomic<uint64> builds{0}, destroys{0}, destroy_failures{0}, binds{0};
        std::mutex live_mu;
        std::condition_variable live_cv;
        std::unordered_map<uint64, size_t> live_owned_stream_plans;
        std::unordered_set<uint64> retired_owned_stream_tags;
        // Allocation-free fail-closed latch set if inserting into
        // `retired_owned_stream_tags` throws (e.g. OOM), blocking all new
        // owned-stream plan acquisitions/publications for this bank.
        std::atomic<bool> retirement_degraded{false};

        explicit BankState(int device) : device(device) {}

        bool is_owned_tag_retired(uint64 tag) {
            if (!tag) return false;
            if (retirement_degraded.load(std::memory_order_acquire)) return true;
            std::lock_guard<std::mutex> lock(live_mu);
            return retirement_degraded.load(std::memory_order_acquire)
                || retired_owned_stream_tags.find(tag) != retired_owned_stream_tags.end();
        }

        bool try_register_owned_stream_plan(uint64 tag) {
            if (!tag) return false;
            if (retirement_degraded.load(std::memory_order_acquire)) return false;
            std::lock_guard<std::mutex> lock(live_mu);
            if (retirement_degraded.load(std::memory_order_acquire)
                    || retired_owned_stream_tags.find(tag) != retired_owned_stream_tags.end())
                return false;
            live_owned_stream_plans[tag]++;
            return true;
        }

        void unregister_owned_stream_plan(uint64 tag) noexcept {
            if (!tag) return;
            std::lock_guard<std::mutex> lock(live_mu);
            auto it = live_owned_stream_plans.find(tag);
            if (it != live_owned_stream_plans.end()) {
                if (--it->second == 0) {
                    live_owned_stream_plans.erase(it);
                    live_cv.notify_all();
                }
            }
        }

        void retire_owned_stream_tag(uint64 tag) noexcept {
            if (!tag) return;
            std::lock_guard<std::mutex> lock(live_mu);
            if (retired_owned_stream_tags.size() >= 64) {
                for (auto it = retired_owned_stream_tags.begin();
                     it != retired_owned_stream_tags.end(); ) {
                    // Once the runtime has finished removing this stream
                    // generation from its live registry, runtime live-tag
                    // validation rejects it forever, so we can safely prune.
                    if (cuda_owned_stream_status((*it) >> 1) != OwnedStreamState::Live) {
                        it = retired_owned_stream_tags.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            try {
                retired_owned_stream_tags.insert(tag);
            } catch (const std::exception& error) {
                retirement_degraded.store(true, std::memory_order_release);
                try {
                    LOGe << "stream retirement bookkeeping failed; failing closed on owned streams:"
                         << error.what();
                } catch (...) {}
            } catch (...) {
                retirement_degraded.store(true, std::memory_order_release);
            }
        }

        void wait_owned_stream_drained(uint64 tag) {
            if (!tag) return;
            auto is_drained = [&] {
                auto it = live_owned_stream_plans.find(tag);
                return it == live_owned_stream_plans.end() || it->second == 0;
            };
            {
                std::lock_guard<std::mutex> lock(live_mu);
                if (is_drained()) return;
            }
            // Drop the Python GIL while waiting so a thread inside
            // `~Plan()`'s `DeviceWaitScope` can re-acquire the GIL and finish
            // releasing its owned-stream reference without deadlocking.
            GILReleaseScope gil_release;
            std::unique_lock<std::mutex> lock(live_mu);
            live_cv.wait(lock, is_drained);
        }
    };

    int device;
    std::shared_ptr<BankState> state;

    struct Plan {
        std::shared_ptr<BankState> state;
        Handle value{};
        // Stream synchronized before destroying `value`:
        //   - cudaStreamPerThread for PTDS plans (synced directly only on the
        //     matching host thread identified by `stream_tag`; cross-thread
        //     teardown synchronizes the whole device instead).
        //   - Live owned user stream handle (tracked by monotonic `stream_tag`
        //     in `BankState` and evicted/drained before `cudaStreamDestroy`).
        //   - nullptr for external non-owning streams (always device-synced).
        cudaStream_t stream = nullptr;
        uint64 stream_tag = 0;
        // Raw stream last bound to this plan (for external-stream tracking;
        // never passed to cudaStreamSynchronize during teardown).
        cudaStream_t last_raw_stream = nullptr;
        // Optional completion event used to serialize external-stream workspace
        // reuse without host stalls on leased execution paths.
        cudaEvent_t done_event = nullptr;
        bool has_pending_event = false;
        // True whenever an external-stream execution is in flight or failed to
        // record `done_event`, forcing a checked device sync before next reuse.
        bool unfenced_external_use = false;
        bool tracks_owned_stream = false;
        bool ready = false;
        typename std::list<Key>::iterator pos;

        Plan(std::shared_ptr<BankState> state, cudaStream_t stream = nullptr,
             uint64 stream_tag = 0, cudaStream_t raw_stream = nullptr,
             bool tracks_owned_stream = false)
            : state(std::move(state)), stream(stream), stream_tag(stream_tag),
              last_raw_stream(raw_stream),
              tracks_owned_stream(tracks_owned_stream) {}

        ~Plan() {
            struct OwnedStreamReleaseGuard {
                BankState* st;
                uint64 tag;
                ~OwnedStreamReleaseGuard() noexcept {
                    if (st && tag) st->unregister_owned_stream_plan(tag);
                }
            } owned_guard{tracks_owned_stream ? state.get() : nullptr, stream_tag};

            if (!ready && !done_event) return;
            try {
                CacheDeviceScope scope(state->device, true);
                if (!scope.active) {
                    if (ready) state->destroy_failures.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                bool ok = true;
                if (ready) {
                    cudaStream_t sync_stream = stream;
                    if (sync_stream == cudaStreamPerThread
                            && (stream_tag == 0 || stream_tag != current_thread_ptds_tag())) {
                        sync_stream = nullptr;
                    }
                    cudaError_t sync_status = cudaSuccess;
                    {
                        DeviceWaitScope wait;
                        sync_status = sync_stream
                            ? cudaStreamSynchronize(sync_stream)
                            : cudaDeviceSynchronize();
                    }
                    if (sync_status != cudaSuccess) {
                        peekCudaErrorsAlways(sync_status);
                        ok = false;
                    }
                }
                if (done_event) {
                    cudaError_t ev_status = cudaEventDestroy(done_event);
                    done_event = nullptr;
                    if (ev_status != cudaSuccess) {
                        peekCudaErrorsAlways(ev_status);
                        ok = false;
                    }
                }
                if (ready) {
                    if (!Destroy::destroy(value)) ok = false;
                    if (ok)
                        state->destroys.fetch_add(1, std::memory_order_relaxed);
                    else
                        state->destroy_failures.fetch_add(1, std::memory_order_relaxed);
                }
            } catch (const std::exception& error) {
                if (ready) state->destroy_failures.fetch_add(1, std::memory_order_relaxed);
                LOGe << "plan cleanup failed:" << error.what();
            } catch (...) {
                if (ready) state->destroy_failures.fetch_add(1, std::memory_order_relaxed);
                LOGe << "plan cleanup failed with an unknown exception";
            }
        }
    };

    std::unordered_map<Key, std::shared_ptr<Plan>, Hash, Equal> plans;
    std::list<Key> order;

    explicit DevicePlanCache(int device, std::shared_ptr<BankState> existing_state = nullptr)
        : device(device),
          state(existing_state ? std::move(existing_state) : std::make_shared<BankState>(device)) {}
    DevicePlanCache(const DevicePlanCache&) = delete;
    DevicePlanCache& operator=(const DevicePlanCache&) = delete;

    /// The cached plan for `key`, marked most recently used, or nullptr.
    std::shared_ptr<Plan> find(const Key& key) {
        auto found = plans.find(key);
        if (found == plans.end()) return nullptr;
        order.splice(order.end(), order, found->second->pos);
        return found->second;
    }
    void evict_into(std::vector<std::shared_ptr<Plan>>& evicted) {
        if (order.empty()) return;
        auto it = plans.find(order.front());
        if (it != plans.end()) {
            // Reserve before mutating `plans`/`order` so `push_back` is
            // noexcept and an OOM cannot leave null entries or stale iterators.
            evicted.reserve(evicted.size() + 1);
            evicted.push_back(std::move(it->second));
            plans.erase(it);
        }
        order.pop_front();
    }
    void evict() {
        std::vector<std::shared_ptr<Plan>> evicted;
        evict_into(evicted);
    }
    /// Evict down to `limit` plans, unless a recording is open.
    void trim_into(size_t limit, std::vector<std::shared_ptr<Plan>>& evicted) {
        if (graph_capture_recording) return;
        if (plans.size() > limit) {
            evicted.reserve(evicted.size() + (plans.size() - limit));
        }
        while (plans.size() > limit) evict_into(evicted);
    }
    void trim(size_t limit) {
        std::vector<std::shared_ptr<Plan>> evicted;
        trim_into(limit, evicted);
    }
    /// Make room for one more plan under `limit`.
    void reserve_one_into(size_t limit, std::vector<std::shared_ptr<Plan>>& evicted) {
        trim_into(limit ? limit - 1 : 0, evicted);
    }
    void reserve_one(size_t limit) {
        std::vector<std::shared_ptr<Plan>> evicted;
        reserve_one_into(limit, evicted);
    }
    void clear_into(std::vector<std::shared_ptr<Plan>>& evicted) {
        if (plans.empty()) {
            order.clear();
            return;
        }
        evicted.reserve(evicted.size() + plans.size());
        for (const auto& key : order) {
            auto it = plans.find(key);
            if (it != plans.end()) evicted.push_back(std::move(it->second));
        }
        plans.clear();
        order.clear();
    }
    void clear() {
        std::vector<std::shared_ptr<Plan>> evicted;
        clear_into(evicted);
    }
    void erase_key_into(const Key& key, std::vector<std::shared_ptr<Plan>>& evicted) {
        auto it = plans.find(key);
        if (it == plans.end()) return;
        // Reserve before modifying `order` or `plans` so `push_back` cannot throw.
        evicted.reserve(evicted.size() + 1);
        auto pos = it->second->pos;
        evicted.push_back(std::move(it->second));
        order.erase(pos);
        plans.erase(it);
    }
    void erase_by_stream_into(cudaStream_t target_stream,
                              uint64 target_tag,
                              std::vector<std::shared_ptr<Plan>>& evicted,
                              std::vector<uint64>* matched_tags = nullptr) {
        if (!target_stream && !target_tag) return;
        // Pre-reserve exact matching count so subsequent mutations cannot throw.
        size_t match_count = 0;
        for (const auto& kv : plans) {
            if ((target_stream && kv.second->stream == target_stream)
                    || (target_tag && kv.second->stream_tag == target_tag)) {
                ++match_count;
            }
        }
        if (!match_count) return;
        evicted.reserve(evicted.size() + match_count);
        if (matched_tags) matched_tags->reserve(matched_tags->size() + match_count);
        for (auto it = order.begin(); it != order.end(); ) {
            auto found = plans.find(*it);
            if (found != plans.end()
                    && ((target_stream && found->second->stream == target_stream)
                        || (target_tag && found->second->stream_tag == target_tag))) {
                if (matched_tags && found->second->tracks_owned_stream && found->second->stream_tag) {
                    matched_tags->push_back(found->second->stream_tag);
                }
                evicted.push_back(std::move(found->second));
                plans.erase(found);
                it = order.erase(it);
            } else {
                ++it;
            }
        }
    }
    // Allocation-free single-entry removal by stream or tag so destroy
    // callbacks can detach and destroy matching plans outside `cache_mu`
    // without risking `std::bad_alloc` before waiting for active leases.
    std::shared_ptr<Plan> pop_one_by_stream(cudaStream_t target_stream,
                                            uint64 target_tag,
                                            uint64* out_tag = nullptr) noexcept {
        if (out_tag) *out_tag = 0;
        if (!target_stream && !target_tag) return nullptr;
        for (auto it = order.begin(); it != order.end(); ++it) {
            auto found = plans.find(*it);
            if (found != plans.end()
                    && ((target_stream && found->second->stream == target_stream)
                        || (target_tag && found->second->stream_tag == target_tag))) {
                if (out_tag && found->second->tracks_owned_stream) {
                    *out_tag = found->second->stream_tag;
                }
                std::shared_ptr<Plan> detached = std::move(found->second);
                plans.erase(found);
                order.erase(it);
                return detached;
            }
        }
        return nullptr;
    }
    // Accept `const std::shared_ptr<Plan>&` so callers keep a reference alive
    // outside `cache_mu`; an allocation failure inside `order`/`plans` never
    // destroys `Plan` (and never runs CUDA sync) while holding `cache_mu`.
    std::shared_ptr<Plan> publish(const Key& key, const std::shared_ptr<Plan>& plan) {
        order.push_back(key);
        plan->pos = std::prev(order.end());
        try {
            plans.emplace(key, plan);
        } catch (...) {
            order.pop_back();
            throw;
        }
        state->builds.fetch_add(1, std::memory_order_relaxed);
        return plan;
    }
};

} // namespace jittor
