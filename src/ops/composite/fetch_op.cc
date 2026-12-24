// ***************************************************************
// Copyright (c) 2023 Jittor. 
// All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#ifdef HAS_ACCELERATOR
#include <exception>
#include <mutex>
#include "runtime/device.h"
#include "runtime/backend_streams.h"
#include "mem/allocator/sfrl_allocator.h"
#include "mem/allocator/cuda_dual_allocator.h"
#include "core/event_queue.h"
#endif
#include "ops/composite/fetch_op.h"
#include "mem/allocator.h"
#include "core/executor.h"
#include "runtime/backend.h"

namespace jittor {

#ifdef HAS_ACCELERATOR

#pragma GCC visibility push(hidden)
namespace fetcher_local {

constexpr int fetch_copy_device = 0;

volatile int64 n_to_fetch;
std::mutex m;
list<FetchResult> fetch_tasks;
// Staging tasks whose async copy could not be confirmed complete after a
// failure: keep their staging allocations and source pins quarantined until
// process teardown rather than releasing memory while DMA may still be active.
list<FetchResult> aborted_fetch_tasks;

static void fetch_caller() {
    list<FetchResult> task;
    {
        std::lock_guard<std::mutex> guard(m);
        if (fetch_tasks.empty()) return;
        task.splice(task.end(), fetch_tasks, fetch_tasks.begin());
    }
    task.front().call();
}

static void to_fetch(void* user_data) {
    event_queue.push(fetch_caller);
}

struct Init {
Init() {
    if (!get_device_count()) return;
    backend_stream({accelerator_backend_id(), fetch_copy_device}, BackendStreamKind::Copy);
}
~Init() {
    if (!get_device_count()) return;
    // Do not invoke deleters on exit, and destroy std::function targets outside `m`.
    vector<std::function<void()>> dropped_deleters;
    {
        std::lock_guard<std::mutex> guard(m);
        dropped_deleters.reserve(fetch_tasks.size() + aborted_fetch_tasks.size());
        auto detach_deleters = [&](list<FetchResult>& tasks) {
            for (auto& f : tasks) {
                if (f.func.deleter) {
                    std::function<void()> tmp;
                    tmp.swap(f.func.deleter);
                    dropped_deleters.emplace_back(std::move(tmp));
                }
            }
        };
        detach_deleters(fetch_tasks);
        detach_deleters(aborted_fetch_tasks);
    }
    dropped_deleters.clear();
    try {
        backend_synchronize({accelerator_backend_id(), fetch_copy_device});
    } catch (const std::exception& error) {
        LOGe << "Fetch shutdown synchronization failed:" << error.what();
    }
}
} ;

}
using namespace fetcher_local;

#endif

uint64 pending_fetch_device_mask() {
    #ifdef HAS_ACCELERATOR
    // A fetch may read another device, but its staging copies and callback
    // run on this copy stream. A wait on the source device alone is not enough.
    std::lock_guard<std::mutex> guard(fetcher_local::m);
    return fetcher_local::fetch_tasks.empty() ? 0
        : 1ull << fetcher_local::fetch_copy_device;
    #else
    return 0;
    #endif
}

list<VarPtr> fetcher;
// this list will be free at each execution
list<VarPtr> fetcher_to_free;

FetchOp::FetchOp(vector<Var*>&& inputs, FetchFunc&& func) 
: fetch_vars(inputs), func(move(func)) {
    for (auto* value : fetch_vars) value->require_storage("fetch callback");
    #ifdef HAS_ACCELERATOR
    // Side streams are lazy so CUDA is initialized before they are created.
    static Init init_fetch;
    #endif
    VarPtr vp(0, ns_int32);
    outputs_holder.emplace_back(vp);
    fetcher.emplace_front(move(vp));
    fetcher_iter = fetcher.begin();
    for (auto v : fetch_vars)
        if (!v->is_finished()) {
            v->set_flag(VarFlags::_stop_fuse);
            v->flags.set(NodeFlags::_fetch);
        }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_device);
    flags.set(NodeFlags::_fetch);
    flags.set(NodeFlags::_stop_grad);
    fetcher_iter->ptr->flags.set(NodeFlags::_fetch);
}

// Called only after the Python fetch constructor has returned and the graph
// edges are installed. Callback execution never observes a half-built Op.
void submit_pending_fetches() {
    if (!fetcher.empty()) {
        auto target = fetcher.front();
        auto* op = target->input();
        bool ready = op != nullptr;
        if (op)
            for (auto* v : op->inputs()) ready &= v->is_finished();
        if (ready) runtime_executor().run_sync({target.ptr}, false, false);
    }
    while (fetcher.size() > 20) {
        LOGvvvv << "too many fetchers(">>fetcher.size() >> 
            ") are bufferd, force flush";
        runtime_executor().run_sync({fetcher.back().ptr}, false, false);
    }
}

void FetchOp::run() {
    // A nested sync (e.g., poll_fetches() or sync_all() invoked inside an
    // earlier fetch callback of the same outer batch) may already have
    // executed and retired this FetchOp -- either succeeding (`is_finished()`)
    // or raising an exception that the callback caught and handled
    // (`fetcher_iter == fetcher.end()`). In either case this FetchOp has
    // already committed retirement and must not be re-executed when the outer
    // batch reaches it. (If an earlier entry flush threw before retirement
    // committed, `~FetcherDetachGuard` restored `fetcher_iter != fetcher.end()`
    // so this FetchOp remains retryable.)
    if (is_finished() || fetcher_iter == fetcher.end())
        return;
    vector<Allocation> allocations(fetch_vars.size());
    vector<ArrayArgs> arrays(fetch_vars.size());
    #ifdef HAS_ACCELERATOR
    bool has_device_copy = false;
    // Pin the source vars' VarStorage so backing blocks cannot be handed out
    // again while the staging copies are still queued; they ride along in the
    // fetch task and are released with it, after the callback has run.
    vector<VarStoragePtr> pinned_storages;
    pinned_storages.reserve(fetch_vars.size());
    // Set when some source could not be pinned, and the default stream has to
    // be held back instead.
    bool need_copy_fence = false;
    // Devices this fetch read from, and the device to come back to.
    uint64 src_devices = 0;
    int entry_device = current_device();
    const int copy_device = fetch_copy_device;
    // A CUDA build can run with no visible device (CUDA_VISIBLE_DEVICES=""):
    // every source is then host memory and no copy stream may be created,
    // as Init above already knows. Asking for one aborted every CPU fetch.
    BackendStream copy_stream;
    if (get_device_count())
        copy_stream = backend_stream(
            {accelerator_backend_id(), copy_device}, BackendStreamKind::Copy);
    // Preallocate the destination list node BEFORE submitting any async copy
    // so transferring ownership into `fetch_tasks` via `splice()` is noexcept.
    list<FetchResult> pending_task;
    pending_task.emplace_back();
    bool task_committed = false;
    // Declared AFTER `allocations`, `pinned_storages`, and `pending_task` so
    // any exception before handoff synchronizes `copy_stream` and restores
    // `entry_device` BEFORE releasing any staging allocation or source pin.
    struct FetchCopyAbortFence {
        BackendStream& stream;
        int copy_device;
        int entry_device;
        bool& has_device_copy;
        bool& committed;
        list<FetchResult>& pending_task;
        vector<Allocation>& allocations;
        vector<VarStoragePtr>& pinned_storages;
        ~FetchCopyAbortFence() noexcept {
            if (has_device_copy && !committed) {
                bool copy_synced = false;
                try {
                    if (current_device() != copy_device)
                        set_current_device(copy_device);
                    backend_ops(stream.device.backend).stream_synchronize(stream);
                    copy_synced = true;
                } catch (const std::exception& sync_err) {
                    LOGe << "Fetch copy stream synchronization failed during abort unwind:"
                         << sync_err.what();
                } catch (...) {
                    LOGe << "Fetch copy stream synchronization failed during abort unwind";
                }
                if (!copy_synced && !pending_task.empty()) {
                    // Completion was not established: move staging allocations
                    // and source pins into the preallocated node and quarantine
                    // them noexcept so in-flight DMA cannot touch freed memory.
                    auto& slot = pending_task.front();
                    slot.allocations = std::move(allocations);
                    slot.pinned_storages = std::move(pinned_storages);
                    std::lock_guard<std::mutex> guard(m);
                    aborted_fetch_tasks.splice(aborted_fetch_tasks.end(), pending_task);
                }
            }
            if (!committed && entry_device >= 0) {
                try {
                    if (entry_device != current_device())
                        set_current_device(entry_device);
                } catch (...) {}
            }
        }
    } copy_abort_fence{copy_stream, copy_device, entry_device, has_device_copy,
                       task_committed, pending_task, allocations, pinned_storages};
    #endif
    // Two-phase detach from `fetcher`:
    //  1) Detach BEFORE the entry `event_queue.flush()` so an earlier completed
    //     callback re-entering sync_all()/poll_fetches() cannot discover and
    //     recursively consume this FetchOp while this frame is paused in flush().
    //     If that earlier callback throws, `retire_on_exit` is still false so
    //     this innocent FetchOp is spliced back into `fetcher` for the next sync.
    //  2) Once the entry flush succeeds and this FetchOp starts its own work,
    //     `retire_on_exit` flips to true so `~FetcherDetachGuard` splices it
    //     noexcept into `fetcher_to_free` on both normal and unwind exits,
    //     preventing a moved-out FetchOp from staying in `fetcher` while
    //     keeping its output Var alive across re-entrant `fetcher_to_free.clear()`.
    list<VarPtr> detached_fetcher;
    if (fetcher_iter != fetcher.end()) {
        detached_fetcher.splice(detached_fetcher.end(), fetcher, fetcher_iter);
        fetcher_iter = fetcher.end();
    }
    bool retire_on_exit = false;
    struct FetcherDetachGuard {
        FetchOp* self;
        list<VarPtr>& detached;
        bool& retire;
        ~FetcherDetachGuard() noexcept {
            if (detached.empty()) return;
            if (retire) {
                fetcher_to_free.splice(fetcher_to_free.begin(), detached);
            } else {
                auto it = detached.begin();
                fetcher.splice(fetcher.end(), detached, it);
                self->fetcher_iter = it;
            }
        }
    } detach_guard{this, detached_fetcher, retire_on_exit};
    #ifdef HAS_ACCELERATOR
    event_queue.flush();
    #endif
    retire_on_exit = true;
    CHECK(func.callback) << "FetchOp callback was already consumed";
    LOGvvvv << "fetch" << fetch_vars.size() << "vars" << fetch_vars;
    int i = 0;
    for (auto v : fetch_vars) {    
        auto& allocation = allocations[i];

        #ifdef HAS_ACCELERATOR
        if (v->allocator->is_cuda()) {
            // The event that orders this fetch after the kernels that
            // produced v has to be recorded on v's *own* device: stream 0 is
            // whichever device is current, and an event of another device
            // cannot be recorded on it at all.
            auto source = allocation_device(v->allocator);
            int src = source.index;
            uint64 src_bit = src >= 0 && src < 64 ? 1ull << src : 0;
            if (src >= 0) {
                if (src != current_device()) set_current_device(src);
            }
            // All source tensors were produced before this fetch runs. Once
            // the copy stream waits for a device, the same wait orders that
            // device's remaining copies in this fetch.
            if (!src_bit || !(src_devices & src_bit))
                backend_side_stream_wait_default(BackendStreamKind::Copy, copy_device, src);
            src_devices |= src_bit;
            new (&allocation) Allocation(&cuda_dual_allocator, v->size);
            // Pin source storage BEFORE enqueueing the async copy so neither
            // pin_var_storage() nor vector growth can throw with an unpinned
            // copy already in flight.
            if (VarStoragePtr pin = pin_var_storage(v)) {
                pinned_storages.emplace_back(std::move(pin));
            } else {
                need_copy_fence = true;
            }
            // mostly device to device
            // This staging copy is the only read of the source var's own
            // memory; the device-to-host leg reads the staging block instead,
            // which is why the two legs are separate loops now.
            Device target{accelerator_backend_id(), cuda_dual_device_allocator.device()};
            has_device_copy = true;
            backend_copy_async(allocation.ptr, target, v->mem_ptr, source, v->size,
                copy_stream);
        } else
        #endif
        {
            new (&allocation) Allocation(cpu_allocator, v->size);
            backend_copy(allocation.ptr, {}, v->mem_ptr, {}, v->size);
        }
        arrays[i].ptr = allocation.ptr;
        arrays[i].shape = v->shape;
        arrays[i].dtype = v->dtype();
        i++;
    }
    #ifdef HAS_ACCELERATOR
    if (has_device_copy) {
        if (PREDICT_BRANCH_NOT_TAKEN(need_copy_fence)) {
            // Some source could not be pinned (an allocator with no notion of
            // sharing), so the only way left to keep its block from being
            // handed out mid-copy is to hold the default stream back until the
            // staging copies have run. Recorded before the device-to-host leg
            // so at least the PCIe transfers stay off the critical path.
            // Hold back the default stream of every device the sources came
            // from, not only whichever one happens to be current.
            for (int d = 0; d < 64; d++) {
                if (!((src_devices >> d) & 1)) continue;
                backend_default_stream_wait_side(
                    BackendStreamKind::Copy, copy_device, d);
            }
        }
        for (uint j=0; j<allocations.size(); j++) {
            auto& allocation = allocations[j];
            if (allocation.allocator != (Allocator*)&cuda_dual_allocator)
                continue;
            auto host_ptr = cuda_dual_allocator.get_dual_allocation(
                allocation.allocation).host_ptr;
            // device to host
            Device source{accelerator_backend_id(), cuda_dual_device_allocator.device()};
            backend_copy_async(host_ptr, {}, allocation.ptr, source, allocation.size,
                copy_stream);
            allocation.ptr = host_ptr;
            arrays[j].ptr = host_ptr;
        }
        auto& slot = pending_task.front();
        slot.func.callback = std::move(func.callback);
        slot.func.deleter = std::move(func.deleter);
        func.callback = nullptr;
        func.deleter = nullptr;
        slot.allocations = std::move(allocations);
        slot.arrays = std::move(arrays);
        slot.pinned_storages = std::move(pinned_storages);
        auto task_it = pending_task.begin();
        {
            std::lock_guard<std::mutex> guard(m);
            fetch_tasks.splice(fetch_tasks.end(), pending_task);
        }
        try {
            if (current_device() != copy_device) set_current_device(copy_device);
            backend_ops(copy_stream.device.backend).host_callback(copy_stream, &to_fetch, nullptr);
        } catch (...) {
            bool copy_synced = false;
            try {
                if (current_device() != copy_device) set_current_device(copy_device);
                backend_ops(copy_stream.device.backend).stream_synchronize(copy_stream);
                copy_synced = true;
            } catch (const std::exception& sync_err) {
                LOGe << "Fetch copy stream synchronization failed during host_callback unwind:"
                     << sync_err.what();
            } catch (...) {
                LOGe << "Fetch copy stream synchronization failed during host_callback unwind";
            }
            list<FetchResult> aborted_task;
            {
                std::lock_guard<std::mutex> guard(m);
                aborted_task.splice(aborted_task.end(), fetch_tasks, task_it);
            }
            if (copy_synced) {
                // Safe to destroy aborted_task (deleter, pins, staging buffers)
                // outside `m` because copy_stream has completed all copies.
                aborted_task.clear();
            } else {
                // Stream completion was not established; quarantine staging
                // allocations and source pins rather than releasing in-flight DMA.
                std::lock_guard<std::mutex> guard(m);
                aborted_fetch_tasks.splice(aborted_fetch_tasks.end(), aborted_task);
            }
            has_device_copy = false;
            throw;
        }
        task_committed = true;
        if (entry_device >= 0 && entry_device != current_device())
            set_current_device(entry_device);
    } else
    #endif
    {
        FetchResult fr{move(func), move(allocations), move(arrays), {}};
        fr.call();
    }
}

} // jittor
