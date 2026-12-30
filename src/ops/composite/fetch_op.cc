// ***************************************************************
// Copyright (c) 2023 Jittor. 
// All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <exception>
#include <mutex>
#include <unordered_map>
#ifdef HAS_ACCELERATOR
#include "runtime/device.h"
#include "runtime/backend_streams.h"
#include "mem/allocator/sfrl_allocator.h"
#include "mem/allocator/cuda_dual_allocator.h"
#include "core/event_queue.h"
#endif
#include <unordered_set>
#include "ops/composite/fetch_op.h"
#include "mem/allocator.h"
#include "core/executor.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/executor_entry.h"

namespace jittor {

namespace {
std::mutex failed_fetch_errors_mutex;
std::unordered_map<uint64, std::string> failed_fetch_errors;
constexpr size_t kMaxFailedFetchErrors = 4096;

void record_fetch_error(uint64 id, const std::string& msg) {
    if (!id) return;
    std::lock_guard<std::mutex> guard(failed_fetch_errors_mutex);
    if (failed_fetch_errors.size() >= kMaxFailedFetchErrors) {
        failed_fetch_errors.erase(failed_fetch_errors.begin());
    }
    failed_fetch_errors[id] = msg;
}

bool consume_fetch_error(uint64 id, std::string& out_msg) {
    if (!id) return false;
    std::lock_guard<std::mutex> guard(failed_fetch_errors_mutex);
    auto it = failed_fetch_errors.find(id);
    if (it == failed_fetch_errors.end()) return false;
    out_msg = std::move(it->second);
    failed_fetch_errors.erase(it);
    return true;
}
} // namespace

#ifdef HAS_ACCELERATOR

#pragma GCC visibility push(hidden)
namespace fetcher_local {

constexpr int fetch_copy_device = 0;

volatile int64 n_to_fetch;
std::mutex m;
list<FetchResult> fetch_tasks;
// Completed fetch tasks whose Python callback already returned while another
// thread briefly held executor/graph locks during non-blocking teardown;
// drained on the next executor-protected fetch entry.
list<FetchResult> retired_fetch_tasks;
// Staging tasks whose async copy could not be confirmed complete after a
// failure: keep their staging allocations and source pins quarantined until
// process teardown rather than releasing memory while DMA may still be active.
list<FetchResult> aborted_fetch_tasks;

static void drain_retired_fetch_tasks() {
    list<FetchResult> garbage;
    {
        std::lock_guard<std::mutex> guard(m);
        if (retired_fetch_tasks.empty()) return;
        garbage.splice(garbage.end(), retired_fetch_tasks);
    }
    garbage.clear();
}

static void fetch_caller() {
    drain_retired_fetch_tasks();
    list<FetchResult> task;
    {
        std::lock_guard<std::mutex> guard(m);
        for (auto it = fetch_tasks.begin(); it != fetch_tasks.end(); ++it) {
            if (it->dma_done.load(std::memory_order_acquire)) {
                task.splice(task.end(), fetch_tasks, it);
                break;
            }
        }
    }
    if (!task.empty()) {
        uint64 fid = task.front().fetch_id;
        try {
            task.front().call();
        } catch (const std::exception& err) {
            record_fetch_error(fid, err.what());
            throw;
        } catch (...) {
            record_fetch_error(fid, "unknown error during async fetch completion");
            throw;
        }
    }
}

static void to_fetch(void* user_data) {
    auto* done = static_cast<std::atomic<bool>*>(user_data);
    if (done) done->store(true, std::memory_order_release);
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
    list<FetchResult> dropped_retired;
    {
        std::lock_guard<std::mutex> guard(m);
        dropped_deleters.reserve(fetch_tasks.size() + retired_fetch_tasks.size() + aborted_fetch_tasks.size());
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
        detach_deleters(retired_fetch_tasks);
        detach_deleters(aborted_fetch_tasks);
        dropped_retired.splice(dropped_retired.end(), retired_fetch_tasks);
    }
    dropped_deleters.clear();
    dropped_retired.clear();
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

static std::atomic<uint64> next_fetch_id{1};
static thread_local uint64 last_created_fetch_id = 0;

uint64 latest_fetch_id() {
    return last_created_fetch_id;
}

bool submit_fetch_by_id(uint64 id) {
    if (!id) return false;
    vector<VarPtr> ready;
    bool found = false;
    bool all_ready = true;
    for (const auto& v : fetcher) {
        auto* op = v.ptr->input();
        if (!op || !op->flags.get(NodeFlags::_fetch)) continue;
        auto* fop = static_cast<FetchOp*>(op);
        if (fop->fetch_id != id) continue;
        found = true;
        for (auto* in : op->inputs()) {
            if (!in->is_finished()) {
                all_ready = false;
                break;
            }
        }
        if (all_ready) ready.emplace_back(v.ptr);
        break;
    }
    if (!found) return true;
    if (!all_ready) return false;
    runtime_executor().run_sync({ready.front().ptr}, false, false);
    return true;
}

bool fetch_depends_on_failed(Var* fetch_root) {
    if (!fetch_root) return false;
    if (fetch_root->flag(VarFlags::_execution_failed)) return true;
    vector<Node*> stack;
    unordered_set<Node*> seen;
    stack.push_back(fetch_root);
    seen.insert(fetch_root);
    while (!stack.empty()) {
        Node* cur = stack.back();
        stack.pop_back();
        if (cur->is_var()) {
            Var* v = static_cast<Var*>(cur);
            if (v->flag(VarFlags::_execution_failed)) return true;
            if (!v->is_finished()) {
                if (Op* prod = v->input()) {
                    if (seen.insert(prod).second) stack.push_back(prod);
                }
            }
        } else {
            Op* op = static_cast<Op*>(cur);
            for (Var* out : op->outputs()) {
                if (out->flag(VarFlags::_execution_failed)) return true;
            }
            for (const auto& edge : op->_inputs) {
                if (edge.node && seen.insert(edge.node).second)
                    stack.push_back(edge.node);
            }
        }
    }
    return false;
}

bool retire_fetch_by_id(uint64 id) {
    if (!id) return false;
    FetchFunc dropped_func;
    bool retired = false;
    for (auto it = fetcher.begin(); it != fetcher.end(); ++it) {
        auto* op = it->ptr ? it->ptr->input() : nullptr;
        if (!op || !op->flags.get(NodeFlags::_fetch)) continue;
        auto* fop = static_cast<FetchOp*>(op);
        if (fop->fetch_id != id) continue;
        dropped_func = std::move(fop->func);
        fop->fetcher_iter = fetcher.end();
        fetcher_to_free.splice(fetcher_to_free.begin(), fetcher, it);
        retired = true;
        break;
    }
    return retired;
}

list<FetchResult> claim_completed_fetch_by_id(uint64 id) {
    list<FetchResult> task;
    if (!id) return task;
    std::string recorded_err;
    if (consume_fetch_error(id, recorded_err)) {
        throw std::runtime_error(recorded_err);
    }
#ifdef HAS_ACCELERATOR
    fetcher_local::drain_retired_fetch_tasks();
    bool pending_found = false;
    {
        std::lock_guard<std::mutex> guard(fetcher_local::m);
        for (auto it = fetcher_local::fetch_tasks.begin();
             it != fetcher_local::fetch_tasks.end(); ++it) {
            if (it->fetch_id == id) {
                if (!it->dma_done.load(std::memory_order_acquire)) {
                    pending_found = true;
                    break;
                }
                task.splice(task.end(), fetcher_local::fetch_tasks, it);
                break;
            }
        }
    }
    if (pending_found && get_device_count()) {
        // Surface sticky asynchronous backend errors (CUDA stream_query or ACL
        // check_error) instead of spinning forever on a host callback that can
        // never fire after a stream/reporter failure.
        auto& ops = backend_ops(accelerator_backend_id());
        if (ops.stream_query || ops.check_error) {
            try {
                if (ops.stream_query) {
                    BackendStream copy_stream = backend_stream(
                        {accelerator_backend_id(), fetch_copy_device}, BackendStreamKind::Copy);
                    (void)ops.stream_query(copy_stream);
                } else if (ops.check_error) {
                    ops.check_error();
                }
            } catch (const std::exception& err) {
                record_fetch_error(id, err.what());
                std::lock_guard<std::mutex> guard(fetcher_local::m);
                for (auto it = fetcher_local::fetch_tasks.begin();
                     it != fetcher_local::fetch_tasks.end(); ++it) {
                    if (it->fetch_id == id) {
                        fetcher_local::aborted_fetch_tasks.splice(
                            fetcher_local::aborted_fetch_tasks.end(),
                            fetcher_local::fetch_tasks, it);
                        break;
                    }
                }
                throw;
            } catch (...) {
                record_fetch_error(id, "asynchronous backend error during fetch");
                std::lock_guard<std::mutex> guard(fetcher_local::m);
                for (auto it = fetcher_local::fetch_tasks.begin();
                     it != fetcher_local::fetch_tasks.end(); ++it) {
                    if (it->fetch_id == id) {
                        fetcher_local::aborted_fetch_tasks.splice(
                            fetcher_local::aborted_fetch_tasks.end(),
                            fetcher_local::fetch_tasks, it);
                        break;
                    }
                }
                throw;
            }
        }
    }
#else
    (void)id;
#endif
    return task;
}

void release_completed_fetch(list<FetchResult>&& task) {
    if (task.empty()) return;
    // Drop Python callback reference outside any C++ executor/graph locks.
    {
        FetchFunc dropped = std::move(task.front().func);
    }
    task.front().fetch_id = 0;
#ifdef HAS_ACCELERATOR
    {
        ExecutorEntryScope entry(ExecutorEntryScope::NonBlocking{});
        if (entry.entered) {
            GraphEntryScope graph_entry(GraphEntryScope::NonBlocking{});
            if (graph_entry.entered) {
                task.clear();
                return;
            }
        }
    }
    std::lock_guard<std::mutex> guard(fetcher_local::m);
    fetcher_local::retired_fetch_tasks.splice(
        fetcher_local::retired_fetch_tasks.end(), task);
#else
    task.clear();
#endif
}

bool complete_fetch_by_id(uint64 id) {
    list<FetchResult> task = claim_completed_fetch_by_id(id);
    if (task.empty()) return false;
    struct TaskReleaseGuard {
        list<FetchResult>& task;
        ~TaskReleaseGuard() { release_completed_fetch(std::move(task)); }
    } release_guard{task};
    task.front().call();
    return true;
}

FetchOp::FetchOp(vector<Var*>&& inputs, FetchFunc&& func) 
: fetch_vars(inputs), func(move(func)) {
    for (auto* value : fetch_vars) value->require_storage("fetch callback");
    fetch_id = next_fetch_id.fetch_add(1, std::memory_order_relaxed);
    last_created_fetch_id = fetch_id;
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

void flush_overflow_fetches() {
    if (fetcher.size() <= 20) return;
    ExecutorEntryScope entry;
    // Preserve the enclosing fetch's ID across any re-entrant callbacks
    // triggered while flushing overflowed queue entries.
    const uint64 saved_created_id = last_created_fetch_id;
    struct RestoreCreatedId {
        uint64 saved;
        ~RestoreCreatedId() { last_created_fetch_id = saved; }
    } restore{saved_created_id};
    while (fetcher.size() > 20) {
        Var* oldest = nullptr;
        for (auto it = fetcher.rbegin(); it != fetcher.rend(); ++it) {
            if (it->ptr && !fetch_depends_on_failed(it->ptr)) {
                oldest = it->ptr;
                break;
            }
        }
        if (!oldest) break;
        VarPtr oldest_pin(oldest);
        LOGvvvv << "too many fetchers(">>fetcher.size() >>
            ") are bufferd, force flush";
        runtime_executor().run_sync({oldest_pin.ptr}, false, false);
    }
}

// Called only after the Python fetch constructor has returned and the graph
// edges are installed. Callback execution never observes a half-built Op.
void submit_pending_fetches() {
    // Preserve the enclosing fetch's ID across any re-entrant callbacks
    // triggered while flushing ready or overflowed queue entries.
    const uint64 saved_created_id = last_created_fetch_id;
    struct RestoreCreatedId {
        uint64 saved;
        ~RestoreCreatedId() { last_created_fetch_id = saved; }
    } restore{saved_created_id};
    if (!fetcher.empty()) {
        auto target = fetcher.front();
        auto* op = target->input();
        bool ready = op != nullptr;
        if (op)
            for (auto* v : op->inputs()) ready &= v->is_finished();
        if (ready) runtime_executor().run_sync({target.ptr}, false, false);
    }
    flush_overflow_fetches();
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
    drain_retired_fetch_tasks();
    event_queue.flush();
    #endif
    retire_on_exit = true;
    try {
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
            if (!src_bit || !(src_devices & src_bit)) {
                if (source.backend == BackendId::Acl && src != copy_device) {
                    // ACL rejects cross-device event waits; synchronize the source
                    // NPU before issuing the cross-device copy onto copy_stream.
                    backend_synchronize(source);
                } else {
                    backend_side_stream_wait_default(BackendStreamKind::Copy, copy_device, src);
                }
            }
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
                if (accelerator_backend_id() == BackendId::Acl && d != copy_device) {
                    if (current_device() != copy_device) set_current_device(copy_device);
                    backend_ops(copy_stream.device.backend).stream_synchronize(copy_stream);
                } else {
                    backend_default_stream_wait_side(
                        BackendStreamKind::Copy, copy_device, d);
                }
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
        slot.fetch_id = fetch_id;
        slot.dma_done.store(false, std::memory_order_relaxed);
        auto task_it = pending_task.begin();
        {
            std::lock_guard<std::mutex> guard(m);
            fetch_tasks.splice(fetch_tasks.end(), pending_task);
        }
        try {
            if (current_device() != copy_device) set_current_device(copy_device);
            backend_ops(copy_stream.device.backend).host_callback(
                copy_stream, &to_fetch, &slot.dma_done);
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
        FetchResult fr;
        fr.func = move(func);
        fr.allocations = move(allocations);
        fr.arrays = move(arrays);
        fr.fetch_id = fetch_id;
        fr.dma_done.store(true, std::memory_order_relaxed);
        fr.call();
    }
    } catch (const std::exception& err) {
        record_fetch_error(fetch_id, err.what());
        throw;
    } catch (...) {
        record_fetch_error(fetch_id, "error during fetch execution");
        throw;
    }
}

} // jittor
