// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <atomic>
#include <functional>
#include "core/common.h"

namespace jittor {

// Executing a batch on a worker thread while Python keeps building the graph.
//
// A lazy graph is built and executed on the same thread, so an eager
// inference step costs its construction *plus* its execution on the host, and
// the device waits for the first flush. Here a batch the auto-flush cuts off
// is planned and compiled on the calling thread, as always, and its execution
// -- allocation, launches, the liveness it releases -- runs on one worker
// thread while the caller returns to Python and builds the next part.
//
// The graph is shared, so the two take turns on `graph_mutation_mutex()`:
//
//   * the worker holds it to set the batch up and to wind it down; in
//     between it loads each segment from the batch's own snapshot, allocates
//     and launches without it, and queues the liveness the segments release
//     and finish, applying the queue whenever the lock is free
//     (`DeferredGraphWork` in exec_runner.cc);
//   * while a batch is in flight, every Python binding (`GraphEntryScope`,
//     entered by the generated pyjt wrappers) holds it for the duration of the
//     call, so jittor's own code on the Python thread never interleaves with
//     the worker's bookkeeping;
//   * a binding that calls back into Python for long -- a module's forward --
//     lets go of it meanwhile (`GraphLockSuspend`), and so does any wait for
//     the worker.
//
// One batch is in flight at a time; every executor entry waits for it first
// (`async_exec_wait`), and with it every read of a Var's data, since those all
// sync. The worker never touches a Python object and never waits for the
// Python thread.
//
// Taken only for what is safe to hand over -- see `may_run_async` in
// executor.cc -- and off with `async_execution=0`. A training forward is
// handed over too where the backend's policy admits it
// (`async_admits_grad`); its backward's construction window never is.
//
// The worker starts with no accelerator device of its own. It needs no
// binding of its own either: a backend's `current_device` is asked by
// everything that runs work and binds a thread that has none yet (see
// `BackendOps::set_device`).

// Whether a batch is running on the worker.
EXTERN_LIB std::atomic<int> async_exec_inflight;

// Entered by every generated Python binding. While a batch is in flight the
// calling thread holds the graph lock until the binding returns; a batch
// handed to the worker from inside nested bindings is covered the same way
// (`async_exec_hold_active_bindings`).
//
// A binding that finds the lock taken waits for it without the GIL, so that a
// second Python thread holding the lock can finish; a deallocator, which must
// not let other Python code run in the middle of it, waits with the GIL.
struct GraphEntryScope {
    GraphEntryScope* outer;
    bool locked;
    bool counted_thread;
    bool entered;
    // Cached by capture_launch_origin on first use. Popping this scope
    // restores the outer cache along with the rest of the binding state.
    uint64 launch_origin = 0;
    struct NonBlocking {};
    explicit GraphEntryScope(bool may_release_gil=true);
    explicit GraphEntryScope(NonBlocking);
    ~GraphEntryScope();
};

// Lets go of the graph lock this thread holds, however deep, until the scope
// ends, and takes it back afterwards for the bindings it resumes.
struct GraphLockSuspend {
    int depth;
    GraphEntryScope* boundary;
    bool active;
    explicit GraphLockSuspend(bool active=true);
    ~GraphLockSuspend();
    GraphLockSuspend(const GraphLockSuspend&) = delete;
    GraphLockSuspend& operator=(const GraphLockSuspend&) = delete;
};

// Low-level suspend/resume used by DeviceWaitScope (whose header avoids
// pulling in async_exec.h). Must be paired around a GIL release while holding
// the GIL so `graph_mutation_mutex()` is never held across GIL release/reacquire.
void async_exec_suspend_graph(int& depth, void*& boundary);
void async_exec_resume_graph(int depth, void* boundary);

// Whether the calling thread is the worker.
bool on_async_worker();
// Whether only one Python thread has used jittor's bindings: the worker is for
// one (see async_exec.cc).
bool async_exec_single_thread();
// Whether a batch may go to the worker from where the calling thread runs
// now: the worker is (re)placed in the calling thread's last-level cache
// domain, and there has to be another core there this process may use.
// Starts the worker on first use.
bool async_exec_placed();
// Run `job` on the worker. The caller has waited for the previous one and
// holds the graph lock for every binding it is inside of.
void async_exec_submit(std::function<void()>&& job);
bool async_exec_try_submit(std::function<void()>&& job);
// Wait for the batch in flight, if any, letting go of the graph lock
// meanwhile; rethrows what the batch threw. A no-op on the worker itself.
void async_exec_wait();
// How many batches the worker has run, for tests and diagnostics.
// @pyjt(async_exec_batches)
int64 async_exec_batches();

// Whether handing the next batch over looks worth its cost: how long the
// calling thread has recently kept building between submitting a batch and
// needing it, against `async_min_caller_us`. Consulted only where the
// backend's policy says the handover has to pay for itself
// (`async_handover_must_pay`). Not a pure query -- it counts the batches it
// declines, so that one in 64 goes through and is measured again.
bool async_exec_handover_pays();
// The recent average of that, in nanoseconds; -1 before the first handover.
// @pyjt(async_exec_caller_work_ns)
int64 async_exec_caller_work_ns();
// Lock the graph for every binding of the calling thread active since its
// last suspension: called just before a batch is handed over from inside
// them, so their remaining C++ runs under the lock.
void async_exec_hold_active_bindings();

// Drop a reference to a Python object the worker is the last owner of.
//
// A training forward hands the worker batches holding `Tapes` ops, and a
// tape made from a `jt.Function` owns the Python callable its backward
// calls. The worker has no GIL, so the `Py_DECREF` that ends the batch is a
// segfault, not a refcount -- which is what confined the worker to
// inference graphs before this existed. Returns true when it took the
// release to run on the Python thread instead, false on that thread
// already, where the caller should just do it.
bool async_exec_defer_python_release(std::function<void()>&& release);
// Run what the worker handed over. Called on the Python thread, with the
// GIL, at every executor entry.
void async_exec_run_python_releases();

} // jittor
