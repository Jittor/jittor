// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/gil.h"
#include <mutex>
#include "runtime/executor_entry.h"
#include "runtime/async_exec.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/backend.h"

namespace jittor {

// One batch at a time, process-wide. std::mutex is trivially destructible
// under libstdc++, so this cannot become a use-after-destruction for a thread
// that is still shutting down (the event queue worker has that history, see
// event_queue.cc).
static std::mutex entry_mutex;

// Nesting depth on *this* thread. depth > 0 is equivalent to "this thread
// holds entry_mutex", which is why it is only raised once the lock is really
// held and lowered before it is released.
static thread_local int entry_depth = 0;

bool inside_executor() { return entry_depth > 0; }

TryExecutorEntryScope::TryExecutorEntryScope()
    : owns(!entry_depth && entry_mutex.try_lock()) {
    if (owns) ++entry_depth;
}

TryExecutorEntryScope::~TryExecutorEntryScope() {
    if (!owns) return;
    --entry_depth;
    entry_mutex.unlock();
}

ExecutorEntryScope::ExecutorEntryScope() : owns(entry_depth == 0), entered(true) {
    if (owns) {
        if (!entry_mutex.try_lock()) {
            // Let go of the graph lock as well while blocking: the thread inside
            // the executor takes it (runtime/async_exec.h), and the order is the
            // entry lock first, then the graph's.
            GraphLockSuspend graph;
            // Drop the GIL before blocking, take it back with the lock held; see
            // the inversion in the header.
            GILReleaseScope gil_release;
            entry_mutex.lock();
        }
        if (accelerator_backend_id() != BackendId::Cpu) {
            const auto& ops = backend_ops(accelerator_backend_id());
            if (ops.caller_device && ops.restore_caller_device)
                caller_device = ops.caller_device();
        }
    }
    entry_depth++;
}

ExecutorEntryScope::ExecutorEntryScope(NonBlocking) : owns(false), entered(false) {
    if (entry_depth > 0) {
        entered = true;
        entry_depth++;
        return;
    }
    if (!entry_mutex.try_lock())
        return;
    owns = true;
    entered = true;
    if (accelerator_backend_id() != BackendId::Cpu) {
        const auto& ops = backend_ops(accelerator_backend_id());
        if (ops.caller_device && ops.restore_caller_device)
            caller_device = ops.caller_device();
    }
    entry_depth++;
}

ExecutorEntryScope::~ExecutorEntryScope() {
    if (!entered) return;
    entry_depth--;
    if (owns && caller_device >= 0) {
        const auto& ops = backend_ops(accelerator_backend_id());
        if (ops.caller_device() != caller_device) ops.restore_caller_device(caller_device);
    }
    if (owns) entry_mutex.unlock();
}

DeviceWaitScope::DeviceWaitScope()
    : saved(nullptr), graph_depth(0), graph_boundary(nullptr) {
    step_trace_wait_begin();
    if (!inside_executor()) return;
    if (Py_IsInitialized() && PyGILState_Check()) {
        // Suspend `graph_mutation_mutex()` before dropping the GIL so another
        // Python thread taking the GIL cannot spin on `graph_mutation_mutex()`
        // while this thread blocks in `PyEval_RestoreThread()`.
        async_exec_suspend_graph(graph_depth, graph_boundary);
        saved = (void*)PyEval_SaveThread();
    }
}

DeviceWaitScope::~DeviceWaitScope() {
    if (saved) {
        PyEval_RestoreThread((PyThreadState*)saved);
        async_exec_resume_graph(graph_depth, graph_boundary);
    }
    step_trace_wait_end();
}

} // jittor
