// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#include <Python.h>
#include "core/node.h"
#include "runtime/async_exec.h"
#include "runtime/graph_entry_state.h"

namespace jittor {

DEFINE_FLAG(int, async_min_caller_us, 150, "How long the calling thread must typically keep building, between handing a batch to the async-execution worker and needing its result, for the handover to be worth its cost (a condition variable's wake and two transfers of the graph lock). Averaged over recent batches, not judged per batch, with one in 64 declined batches let through so a step that grows heavier is picked up again. Only consulted on a backend whose policy sets `async_handover_must_pay`; 0 hands over regardless.");

EXTERN_LIB void register_cleanup_callback(void (*cb)());

std::atomic<int> async_exec_inflight{0};

namespace {

// Leaked on purpose, as `graph_mutation_mutex()` is: the worker may still be
// asked to stop from an exit-time callback.
struct Worker {
    std::mutex mutex;
    std::condition_variable wake, done;
    std::function<void()> pending;
    uint8 pending_node_order = 0;
    bool ready = false, stopping = false;
    bool worker_sleeping = false;
    int waiters = 0;
    std::exception_ptr error;
    std::thread* thread = nullptr;
};
Worker* worker = new Worker();
std::atomic<bool> error_pending{false};
std::atomic<int64> batches_run{0};

#ifdef __linux__
// Where the worker may run. The two threads share the graph's nodes, the
// liveness queue and the lock line by line, so they have to share a last-level
// cache: measured on a two-socket EPYC 9554 (16 L3 domains of 8 cores), a
// BERT-base inference step took 2.82 ms with both in one domain and 5.70 ms
// with them in two -- either two dies of one socket or two sockets -- against
// 3.43 ms without the worker at all. So the worker follows the calling
// thread's domain, and there is no worker where that domain has no other core
// this process may use.
struct Placement {
    std::vector<int> domain_of;           // cpu -> first cpu of its L3 domain, -1 unknown
    std::vector<std::vector<int>> cpus;   // first cpu -> the domain's cpus
    int pinned = -2;                      // domain the worker is pinned to
    cpu_set_t chosen;
    bool affinity_valid = false;
};
Placement* placement = new Placement();

const std::vector<int>* l3_domain(int cpu) {
    auto& p = *placement;
    if (cpu < 0) return nullptr;
    if ((int)p.domain_of.size() <= cpu) p.domain_of.resize(cpu + 1, -2);
    if (p.domain_of[cpu] == -2) {
        p.domain_of[cpu] = -1;
        std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu)
                           + "/cache/index3/shared_cpu_list");
        string list;
        if (file && std::getline(file, list)) {
            std::vector<int> members;
            std::stringstream items(list);
            string item;
            while (std::getline(items, item, ',')) {
                auto dash = item.find('-');
                int lo = std::atoi(item.c_str());
                int hi = dash == string::npos ? lo : std::atoi(item.c_str() + dash + 1);
                for (int c = lo; c <= hi; c++) members.push_back(c);
            }
            if (members.size()) {
                if ((int)p.cpus.size() <= members[0]) p.cpus.resize(members[0] + 1);
                p.cpus[members[0]] = members;
                p.domain_of[cpu] = members[0];
            }
        }
    }
    int first = p.domain_of[cpu];
    return first < 0 ? nullptr : &p.cpus[first];
}
#endif

// The thread that uses jittor's bindings, and whether a second one has.
// The worker is for one Python thread: a second one's bindings may have
// started before a batch went out and run C++ unlocked after, so once a second
// thread is seen no further batch is handed over.
inline const void* binding_thread_token() {
#if defined(__linux__) && defined(__x86_64__)
    const void* self;
    asm("mov %%fs:0, %0" : "=r"(self));
    return self;
#else
    thread_local char token;
    return &token;
#endif
}
std::atomic<const void*> binding_thread{nullptr};
std::atomic<int> active_binding_threads{0};

// Take the graph lock while preserving the global GIL -> GraphMutationMutex
// lock order. Core graph mutation sites (`Node::own_both_liveness`,
// `SetupFreeBuffer`, etc.) acquire `graph_mutation_mutex()` directly while
// holding the GIL, so a thread must never hold `graph_mutation_mutex()` across
// `PyEval_RestoreThread()`. When contested and allowed to release the GIL,
// wait without taking ownership until the mutex becomes free, reacquire the
// GIL, and retry `try_lock()`.
void lock_graph(int depth=1, bool may_release_gil=true) {
    auto& graph = graph_mutation_mutex();
    if (!graph.try_lock()) {
        if (may_release_gil && Py_IsInitialized() && PyGILState_Check()) {
            for (;;) {
                PyThreadState* state = PyEval_SaveThread();
                graph.wait_until_free();
                PyEval_RestoreThread(state);
                if (graph.try_lock()) break;
            }
        } else {
            graph.lock();
        }
    }
    graph.deepen(depth);
}

void lock_resumed_bindings() {
    auto& tls = graph_entry_state();
    for (auto* scope = tls.top_scope; scope && scope != tls.suspended_at; scope = scope->outer) {
        if (scope->locked) continue;
        lock_graph();
        scope->locked = true;
    }
}

// A flag assignment waits for the batch in flight, which may read it --
// except the ones only graph construction reads, which models flip inside a
// forward (`torch.no_grad()`, autocast).
void wait_before_flag_set(const char* name) {
    if (!async_exec_inflight.load(std::memory_order_acquire) || graph_entry_state().is_worker) return;
    if (!strcmp(name, "no_grad") || !strcmp(name, "amp_reg")
            || !strcmp(name, "auto_mixed_precision_level")
            || !strcmp(name, "node_order")
            || !strcmp(name, "auto_convert_64_to_32")
            || !strcmp(name, "transpose_storage_view")
            || !strcmp(name, "eager_storage_views")
            || !strcmp(name, "auto_graph_replay"))
        return;
    async_exec_wait();
}

std::atomic<bool> job_posted{false};

// Does handing a batch over pay for itself here?
//
// The worker is worth its handover -- a condition variable's wake, two
// transfers of the graph lock -- only while the calling thread has something
// to do meanwhile. A Qwen3 decode step builds seconds of graph after each
// flush and gains a third of its time; a batch-1 ResNet50 step is finished
// building almost at once and then waits, so the same handover is pure cost.
// Nothing static separates them: both carry a few hundred KB, both cross the
// same operator counts. What separates them is measurable and already
// happening -- how long the caller runs between submitting a batch and
// needing it -- so that is what decides, over the recent average rather than
// one batch, and with an occasional batch let through so a step that grows
// heavier is noticed.
std::chrono::steady_clock::time_point submitted_at;
std::atomic<bool> unmeasured_submission{false};
int64 caller_work_ns = -1;
int declines_since_probe = 0;

// Python objects the worker was the last owner of, waiting for the Python
// thread to drop them (`async_exec_defer_python_release`).
struct PythonReleases {
    std::mutex mutex;
    std::vector<std::function<void()>> queue;
    std::atomic<bool> pending{false};
};
PythonReleases& python_releases_state() {
    static PythonReleases state;
    return state;
}

void note_caller_work() {
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - submitted_at).count();
    const int64 threshold = static_cast<int64>(async_min_caller_us) * 1000;
    if (caller_work_ns < 0) {
        caller_work_ns = ns;
    } else if (threshold > 0 && ns >= threshold) {
        // Fast-attack: one genuinely heavy batch immediately recovers from
        // short tail/sampling syncs without waiting for 64 declined batches.
        caller_work_ns = std::max((caller_work_ns + ns) / 2, threshold);
    } else {
        // Slow-decay: require several consecutive short batches before
        // declining handover so an end-of-forward sync never starves the next
        // multi-layer forward pass.
        caller_work_ns = (caller_work_ns * 7 + ns) / 8;
    }
}

// Adaptive spin-wait: check immediately without reading the clock, do a short
// unclocked poll for ultra-fast handovers, then spin up to an adaptive budget
// that backs off smoothly (down to kMinUs so it can still catch and recover on
// fast handovers) when waits sleep and ramps back up on hits.
struct SpinBudget {
    static constexpr int kMinUs = 4;
    static constexpr int kMaxUs = 50;
    int current_us = 25;

    template <class Ready>
    bool spin_until(Ready ready) {
        if (ready()) return true;
        for (int i = 0; i < 64; i++) {
            if (ready()) {
                current_us = std::min(kMaxUs, std::max(current_us * 2, 16));
                return true;
            }
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(current_us);
        for (int i = 0; ; i++) {
            if (ready()) {
                current_us = std::min(kMaxUs, std::max(current_us * 2, 16));
                return true;
            }
            if ((i & 63) == 63 && std::chrono::steady_clock::now() > until) {
                current_us = std::max(kMinUs, current_us / 2);
                return false;
            }
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
    }
};

void worker_main() {
    graph_entry_state().is_worker = true;
    SpinBudget worker_spin;
    for (;;) {
        std::function<void()> job;
        uint8 submitted_order;
        {
            // A step hands over a batch every few hundred microseconds; waking
            // from a condition variable costs tens of them on a loaded host,
            // so the worker spins adaptively before it sleeps.
            worker_spin.spin_until([] { return job_posted.load(std::memory_order_acquire); });
            std::unique_lock<std::mutex> lock(worker->mutex);
            if (!worker->ready && !worker->stopping) {
                worker->worker_sleeping = true;
                worker->wake.wait(lock, [] { return worker->ready || worker->stopping; });
                worker->worker_sleeping = false;
            }
            if (!worker->ready) return;
            job_posted.store(false, std::memory_order_relaxed);
            job = std::move(worker->pending);
            submitted_order = worker->pending_node_order;
            worker->ready = false;
        }
        std::exception_ptr error;
        {
            // The batch's setup and wind-down, its state's release included,
            // under the graph lock; the runner lets go of it in between.
            std::lock_guard<GraphMutationMutex> graph(graph_mutation_mutex());
            // Keep the context through the job's teardown, including its
            // exception path. No graph, operators or parameter values persist.
            struct ConstructionOrderScope {
                ConstructionOrderContext previous = worker_node_order;
                explicit ConstructionOrderScope(uint8 order) { worker_node_order = {true, order}; }
                ~ConstructionOrderScope() { worker_node_order = previous; }
            } order_scope(submitted_order);
            try {
                job();
            } catch (...) {
                error = std::current_exception();
            }
            try {
                job = nullptr;
            } catch (...) {
                if (!error) error = std::current_exception();
            }
        }
        bool need_notify;
        {
            std::lock_guard<std::mutex> lock(worker->mutex);
            if (error) {
                worker->error = error;
                error_pending.store(true, std::memory_order_release);
            }
            batches_run.fetch_add(1, std::memory_order_relaxed);
            async_exec_inflight.store(0, std::memory_order_release);
            need_notify = worker->waiters > 0;
        }
        if (need_notify) worker->done.notify_all();
    }
}

void wait_for_worker() {
    thread_local SpinBudget waiter_spin;
    if (waiter_spin.spin_until([] { return !async_exec_inflight.load(std::memory_order_acquire); }))
        return;
    std::unique_lock<std::mutex> lock(worker->mutex);
    if (!async_exec_inflight.load(std::memory_order_acquire)) return;
    worker->waiters++;
    worker->done.wait(lock, [] { return !async_exec_inflight.load(std::memory_order_acquire); });
    worker->waiters--;
}

// Waiting for the batch while holding either the graph lock or the GIL
// deadlocks: the worker takes the graph lock between its segments, and
// compiling an operator calls back into Python. Let go of both, as
// `async_exec_wait` does, and say nothing about an error -- a caller that
// cannot throw (a fork handler) still has to wait.
void wait_for_worker_unlocked() {
    GraphLockSuspend suspend;
    PyThreadState* state = Py_IsInitialized() && PyGILState_Check()
        ? PyEval_SaveThread() : nullptr;
    wait_for_worker();
    if (state) PyEval_RestoreThread(state);
}

void stop_worker() {
    if (!worker->thread) return;
    wait_for_worker_unlocked();
    bool need_wake;
    {
        std::lock_guard<std::mutex> lock(worker->mutex);
        worker->stopping = true;
        job_posted.store(true, std::memory_order_release);
        need_wake = worker->worker_sleeping;
    }
    if (need_wake) worker->wake.notify_all();
    if (worker->thread->joinable()) worker->thread->join();
    delete worker->thread;
    worker->thread = nullptr;
    worker->stopping = false;
    worker->worker_sleeping = false;
    job_posted.store(false, std::memory_order_relaxed);
}

#ifdef __linux__
// A batch is not carried across a fork: the parent finishes it first, and
// the child starts without a worker (threads do not survive a fork).
// `subprocess.Popen` forks with the GIL held, and from a thread that may hold
// the graph lock, so this waits with neither.
void before_fork() {
    if (!worker->thread || graph_entry_state().is_worker) return;
    wait_for_worker_unlocked();
}
void in_child() {
    graph_entry_state().is_worker = false;
    worker = new Worker();
    placement->pinned = -2;
    placement->affinity_valid = false;
    async_exec_inflight.store(0);
    unmeasured_submission = false;
    job_posted.store(false, std::memory_order_relaxed);
    error_pending.store(false);
}
#endif


} // namespace

bool async_exec_placed() {
#ifdef __linux__
    int cpu = sched_getcpu();
    const auto* domain = l3_domain(cpu);
    if (!domain) return false;
    int first = (*domain)[0];
    cpu_set_t allowed, chosen;
    if (sched_getaffinity(0, sizeof(allowed), &allowed)) return false;
    CPU_ZERO(&chosen);
    int count = 0;
    for (int c : *domain)
        if (c != cpu && c < CPU_SETSIZE && CPU_ISSET(c, &allowed)) { CPU_SET(c, &chosen); count++; }
    if (!count) return false;
    // The caller can migrate or narrow its affinity within the same L3
    // domain. Reusing just the domain kept the worker on the caller's new
    // sole CPU, even though no other permitted core remained.
    if (placement->pinned == first && placement->affinity_valid
            && CPU_EQUAL(&placement->chosen, &chosen)) return true;
    {
        std::lock_guard<std::mutex> lock(worker->mutex);
        if (!worker->thread) {
            static bool registered = false;
            if (!registered) {
                registered = true;
                register_cleanup_callback(&stop_worker);
                pthread_atfork(&before_fork, nullptr, &in_child);
            }
            worker->thread = new std::thread(worker_main);
            before_flag_set = &wait_before_flag_set;
        }
        if (pthread_setaffinity_np(worker->thread->native_handle(), sizeof(chosen), &chosen))
            return false;
    }
    placement->pinned = first;
    placement->chosen = chosen;
    placement->affinity_valid = true;
    return true;
#else
    return false;
#endif
}

GraphEntryScope::GraphEntryScope(bool may_release_gil)
    : outer(nullptr), locked(false), counted_thread(false), entered(true) {
    auto& tls = graph_entry_state();
    outer = tls.top_scope;
    tls.top_scope = this;
    // Track currently-active binding threads via Dekker seq_cst fence against
    // async_exec_try_submit instead of a permanent one-way latch, so transient
    // weight-loader threads (e.g. transformers from_pretrained ThreadPoolExecutor)
    // do not permanently disable async execution once they finish.
    if (!outer && !tls.is_worker) {
        active_binding_threads.fetch_add(1, std::memory_order_seq_cst);
        counted_thread = true;
        if (async_exec_inflight.load(std::memory_order_seq_cst)) {
            lock_graph(1, may_release_gil);
            locked = true;
        }
    } else if ((outer == tls.suspended_at || !outer->locked)
            && async_exec_inflight.load(std::memory_order_acquire)) {
        // Taken -- by the worker, or by another Python thread that may need
        // the GIL to let go of it.
        lock_graph(1, may_release_gil);
        locked = true;
    }
}

GraphEntryScope::GraphEntryScope(NonBlocking)
    : outer(nullptr), locked(false), counted_thread(false), entered(false) {
    auto& tls = graph_entry_state();
    outer = tls.top_scope;
    tls.top_scope = this;
    if (!outer && !tls.is_worker) {
        active_binding_threads.fetch_add(1, std::memory_order_seq_cst);
        counted_thread = true;
        if (async_exec_inflight.load(std::memory_order_seq_cst)) {
            if (!graph_mutation_mutex().try_lock()) {
                tls.top_scope = outer;
                active_binding_threads.fetch_sub(1, std::memory_order_release);
                counted_thread = false;
                return;
            }
            locked = true;
        }
    } else if ((outer == tls.suspended_at || !outer->locked)
            && async_exec_inflight.load(std::memory_order_acquire)) {
        if (!graph_mutation_mutex().try_lock()) {
            tls.top_scope = outer;
            return;
        }
        locked = true;
    }
    entered = true;
}

GraphEntryScope::~GraphEntryScope() {
    if (!entered) return;
    if (locked) graph_mutation_mutex().unlock();
    graph_entry_state().top_scope = outer;
    if (counted_thread)
        active_binding_threads.fetch_sub(1, std::memory_order_release);
}

void async_exec_suspend_graph(int& depth, void*& boundary) {
    depth = graph_mutation_mutex().release_all();
    auto& tls = graph_entry_state();
    boundary = tls.suspended_at;
    tls.suspended_at = tls.top_scope;
}

void async_exec_resume_graph(int depth, void* boundary) {
    graph_entry_state().suspended_at = static_cast<GraphEntryScope*>(boundary);
    if (depth) lock_graph(depth);
    // A batch handed over while this was suspended: what resumes now runs
    // under the lock as well.
    if (async_exec_inflight.load(std::memory_order_acquire)) lock_resumed_bindings();
}

GraphLockSuspend::GraphLockSuspend(bool active)
    : depth(0), boundary(nullptr), active(active) {
    if (!active) return;
    void* saved_boundary = nullptr;
    async_exec_suspend_graph(depth, saved_boundary);
    boundary = static_cast<GraphEntryScope*>(saved_boundary);
}

GraphLockSuspend::~GraphLockSuspend() {
    if (!active) return;
    async_exec_resume_graph(depth, boundary);
}

bool on_async_worker() { return graph_entry_state().is_worker; }

bool async_exec_single_thread() {
    return active_binding_threads.load(std::memory_order_acquire) <= 1;
}

int64 async_exec_batches() { return batches_run.load(std::memory_order_relaxed); }

int64 async_exec_caller_work_ns() { return caller_work_ns; }

bool async_exec_handover_pays() {
    if (caller_work_ns < 0) return true;  // nothing handed over yet
    if (caller_work_ns >= (int64)async_min_caller_us * 1000) {
        declines_since_probe = 0;
        return true;
    }
    if (++declines_since_probe >= 8) {
        declines_since_probe = 0;
        return true;
    }
    return false;
}

void async_exec_hold_active_bindings() { lock_resumed_bindings(); }

bool async_exec_defer_python_release(std::function<void()>&& release) {
    if (!graph_entry_state().is_worker) return false;
    auto& state = python_releases_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.queue.push_back(std::move(release));
    state.pending.store(true, std::memory_order_release);
    return true;
}

namespace {

struct PyErrSnapshot {
    PyObject* type = nullptr;
    PyObject* value = nullptr;
    PyObject* tb = nullptr;

    PyErrSnapshot() = default;
    PyErrSnapshot(const PyErrSnapshot&) = delete;
    PyErrSnapshot& operator=(const PyErrSnapshot&) = delete;

    bool active() const { return type || value || tb; }

    void clear() {
        Py_XDECREF(type);
        Py_XDECREF(value);
        Py_XDECREF(tb);
        type = value = tb = nullptr;
    }

    void fetch() {
        clear();
        PyErr_Fetch(&type, &value, &tb);
    }

    void adopt(PyErrSnapshot& other) {
        clear();
        type = other.type;
        value = other.value;
        tb = other.tb;
        other.type = other.value = other.tb = nullptr;
    }

    void restore() {
        PyObject* t = type;
        PyObject* v = value;
        PyObject* b = tb;
        type = value = tb = nullptr;
        if (t || v || b) PyErr_Restore(t, v, b);
    }

    ~PyErrSnapshot() { clear(); }
};

inline bool has_runnable_python_releases() {
    auto& state = python_releases_state();
    return !graph_entry_state().is_worker
        && state.pending.load(std::memory_order_acquire)
        && Py_IsInitialized()
        && PyGILState_Check();
}

// Runs one drained batch of deferred Python releases without throwing directly.
// Preserves any active caller Python exception across all releases, captures at
// most one first callback failure across both C++ and Python error channels
// (unless `suppress_new_errors` is true), and clears Python's error indicator
// between callbacks so later releases never trip CPython's SystemError check.
bool drain_python_releases_step(
        bool suppress_new_errors,
        std::exception_ptr& first_cpp_error,
        PyErrSnapshot& first_py_error,
        bool& first_has_py_only) {
    if (!has_runnable_python_releases()) return false;
    auto& state = python_releases_state();
    std::vector<std::function<void()>> taken;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        taken.swap(state.queue);
        state.pending.store(false, std::memory_order_release);
    }
    if (taken.empty()) return false;

    PyErrSnapshot caller_err;
    caller_err.fetch();
    const bool caller_had_err = caller_err.active();
    bool has_first = (bool)first_cpp_error || first_has_py_only;

    for (auto& release : taken) {
        try {
            release();
        } catch (...) {
            PyErrSnapshot thrown_py;
            thrown_py.fetch();
            if (!suppress_new_errors && !has_first) {
                has_first = true;
                first_cpp_error = std::current_exception();
                if (!caller_had_err) {
                    first_py_error.adopt(thrown_py);
                }
            }
            continue;
        }
        if (PyErr_Occurred()) {
            PyErrSnapshot returned_py;
            returned_py.fetch();
            if (!suppress_new_errors && !caller_had_err && !has_first) {
                has_first = true;
                first_has_py_only = true;
                first_py_error.adopt(returned_py);
            }
        }
    }

    caller_err.restore();
    return true;
}

[[noreturn]] void raise_captured_release_error(
        std::exception_ptr& first_cpp_error,
        PyErrSnapshot& first_py_error) {
    if (Py_IsInitialized() && PyGILState_Check()) {
        if (!PyErr_Occurred()) {
            first_py_error.restore();
        } else {
            first_py_error.clear();
        }
    } else {
        first_py_error.type = first_py_error.value = first_py_error.tb = nullptr;
    }
    if (first_cpp_error) {
        std::rethrow_exception(first_cpp_error);
    }
    throw std::runtime_error("Python exception raised in deferred async release");
}

} // namespace

void async_exec_run_python_releases() {
    std::exception_ptr release_error;
    PyErrSnapshot release_py_error;
    bool release_has_py_only = false;
    drain_python_releases_step(
        false, release_error, release_py_error, release_has_py_only);
    if (release_error || release_has_py_only) {
        raise_captured_release_error(release_error, release_py_error);
    }
}

bool async_exec_try_submit(std::function<void()>&& job) {
    bool need_wake = false;
    {
        std::lock_guard<std::mutex> lock(worker->mutex);
        // Dekker seq_cst publish of inflight before checking active binding
        // threads guarantees no second thread can enter a binding unlocked
        // concurrently with this handover.
        async_exec_inflight.store(1, std::memory_order_seq_cst);
        if (active_binding_threads.load(std::memory_order_seq_cst) > 1) {
            async_exec_inflight.store(0, std::memory_order_release);
            return false;
        }
        submitted_at = std::chrono::steady_clock::now();
        unmeasured_submission.store(true, std::memory_order_release);
        worker->pending = std::move(job);
        worker->pending_node_order = construction_node_order();
        worker->ready = true;
        job_posted.store(true, std::memory_order_release);
        need_wake = worker->worker_sleeping;
    }
    if (need_wake) worker->wake.notify_one();
    return true;
}

void async_exec_submit(std::function<void()>&& job) {
    if (!async_exec_try_submit(std::move(job))) {
        job();
    }
}

void async_exec_wait() {
    if (graph_entry_state().is_worker) return;
    std::exception_ptr worker_error;
    std::exception_ptr release_error;
    PyErrSnapshot release_py_error;
    bool release_has_py_only = false;

    // Converge until no worker batch is in flight, no worker error remains
    // unconsumed, and no runnable deferred Python releases remain. Waiting and
    // extracting `worker->error` before draining releases guarantees a failing
    // cleanup callback can never leave a worker batch in flight or a stale
    // worker error behind, and rechecking after each drain handles callbacks
    // that re-enter Jittor and submit another async batch.
    for (;;) {
        if (unmeasured_submission.exchange(false, std::memory_order_acq_rel)) {
            note_caller_work();
        }
        if (async_exec_inflight.load(std::memory_order_acquire)) {
            wait_for_worker_unlocked();
        }
        if (error_pending.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(worker->mutex);
            if (!worker_error) {
                worker_error = worker->error;
            }
            worker->error = nullptr;
            error_pending.store(false, std::memory_order_release);
        }
        // If a primary worker error has been captured, discard any superseded
        // cleanup exception state INSIDE the convergence loop (outside
        // worker->mutex) before checking termination: `Py_XDECREF` on a
        // discarded Python exception can run `__del__` finalizers that submit
        // another async batch.
        if (worker_error && (release_py_error.active() || release_error || release_has_py_only)) {
            if (Py_IsInitialized() && PyGILState_Check()) {
                PyErrSnapshot caller_err;
                caller_err.fetch();
                release_py_error.clear();
                PyErr_Clear();
                caller_err.restore();
            } else {
                release_py_error.type = release_py_error.value = release_py_error.tb = nullptr;
            }
            release_error = nullptr;
            release_has_py_only = false;
            continue;
        }
        const bool suppress = (bool)worker_error;
        (void)drain_python_releases_step(
            suppress, release_error, release_py_error, release_has_py_only);
        if (!async_exec_inflight.load(std::memory_order_acquire)
                && !error_pending.load(std::memory_order_acquire)
                && !has_runnable_python_releases()) {
            break;
        }
    }

    if (worker_error) {
        std::rethrow_exception(worker_error);
    }
    if (release_error || release_has_py_only) {
        raise_captured_release_error(release_error, release_py_error);
    }
}

} // jittor
