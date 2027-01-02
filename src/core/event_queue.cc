// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <type_traits>
#include "core/event_queue.h"

namespace jittor {

#ifdef HAS_ACCELERATOR
EventQueue event_queue;

// Trivially-destructible, constant-initialized atomic in static storage:
// no dynamic initialization and no teardown destructor, so late device-driver
// host callbacks calling `EventQueue::request_drain()` cannot race with
// `event_queue` destruction during static teardown.
static std::atomic<EventQueue::Func> g_event_queue_drain_hook{nullptr};
static_assert(
    std::is_trivially_destructible<std::atomic<EventQueue::Func>>::value,
    "EventQueue drain hook must have trivial static teardown");

std::atomic<EventQueue::Func>& EventQueue::drain_hook() noexcept {
    return g_event_queue_drain_hook;
}

void EventQueue::Worker::loop() {
    while (true) {
        Func func = nullptr;
        {
            std::unique_lock<std::mutex> l(mtx);
            cv.wait(l, [this] { return !todos.empty() || stop_requested; });
            if (!todos.empty()) {
                func = todos.front();
                todos.pop_front();
            } else {
                break;
            }
        }
        if (!func) break;
        func();
    }
}

void EventQueue::Worker::start() {
    event_queue.worker.loop();
}

void EventQueue::Worker::shutdown() {
    run(nullptr);
    if (thread.joinable())
        thread.join();
}


// The worker can be stopped from two places, in either order, and each of
// them can be reached twice:
//
//  - `cleanup_callback`, drained by core.cleanup() (python's atexit) and by
//    log_exiting() (a C-level std::atexit registered in log.cc);
//  - ~Worker, during static destruction of the global `event_queue`.
//
// Neither knows about the other. `stop()` is a static function that reaches
// the global, so running it after ~Worker is a use-after-destruction, and
// join() on the already-joined thread throws std::system_error(EINVAL) out of
// an atexit handler -- std::terminate, from a process that was exiting
// cleanly. `std::call_once` makes every order and concurrent call safe and
// every call after the first a no-op.
static std::once_flag worker_stop_once;

void EventQueue::Worker::stop() {
    std::call_once(worker_stop_once, [] {
        event_queue.worker.shutdown();
    });
}

EXTERN_LIB void register_cleanup_callback(void (*cb)());

EventQueue::Worker::Worker() {
    // Registered through the locked accessor: this runs during static
    // initialisation, where a namespace-scope callback vector may not be
    // constructed yet. Only the process-global worker registers process exit
    // cleanup; local test instances shut down in their own destructor.
    // The worker thread itself starts lazily on the first non-null run() so
    // CPU-only processes on accelerator builds remain single-threaded.
    if (this == &event_queue.worker)
        register_cleanup_callback(&EventQueue::Worker::stop);
}

EventQueue::Worker::~Worker() {
    // Runs during static destruction of the global `event_queue`. Normally the
    // worker is already stopped through cleanup_callback -- but that list is
    // drained by core.cleanup(), whose atexit registration sits at the end of
    // the python module that `import jittor` was still executing when it
    // raised. A failed import therefore reached ~std::thread with a joinable
    // thread and called std::terminate: "terminate called without an active
    // exception", SIGABRT, and (through the SIGCHLD handler in log.cc) a
    // parent process that saw nothing at all.
    if (this == &event_queue.worker)
        stop();
    else
        shutdown();
}

#endif


} // jittor
