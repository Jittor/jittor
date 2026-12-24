// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <vector>
#include "core/event_queue.h"

namespace jittor {

namespace {

#ifdef HAS_ACCELERATOR
EventQueue* g_eq_test_queue = nullptr;
std::vector<int>* g_eq_test_order = nullptr;
std::atomic<int> g_eq_worker_seq{0};
std::mutex g_eq_gate_mtx;
std::condition_variable g_eq_gate_cv;
bool g_eq_gate_entered = false;
bool g_eq_gate_release = false;

void eq_task_push_fourth_and_throw() {
    g_eq_test_order->push_back(1);
    // Simulate a task arriving BEFORE the throwing callback unwinds.
    g_eq_test_queue->push([]() { g_eq_test_order->push_back(4); });
    throw std::runtime_error("event_queue_test_boom");
}

void eq_task_second() {
    g_eq_test_order->push_back(2);
}

void eq_task_third() {
    g_eq_test_order->push_back(3);
}

void eq_task_reentrant_flush_and_throw() {
    g_eq_test_order->push_back(1);
    // Push C then re-entrantly flush while B is still queued ahead of C.
    g_eq_test_queue->push([]() { g_eq_test_order->push_back(3); });
    g_eq_test_queue->flush();
    throw std::runtime_error("event_queue_reentrant_boom");
}

void eq_worker_gate() {
    std::unique_lock<std::mutex> l(g_eq_gate_mtx);
    g_eq_gate_entered = true;
    g_eq_gate_cv.notify_all();
    g_eq_gate_cv.wait(l, [] { return g_eq_gate_release; });
}

void eq_worker_push_1() {
    g_eq_worker_seq.store(g_eq_worker_seq.load(std::memory_order_relaxed) * 10 + 1,
                          std::memory_order_release);
}

void eq_worker_push_2() {
    g_eq_worker_seq.store(g_eq_worker_seq.load(std::memory_order_relaxed) * 10 + 2,
                          std::memory_order_release);
}
#endif

} // namespace

JIT_TEST(event_queue_flush_preserves_remaining_tasks_on_throw) {
#ifdef HAS_ACCELERATOR
    std::vector<int> order;
    EventQueue queue;
    g_eq_test_queue = &queue;
    g_eq_test_order = &order;
    struct ClearGuard {
        ~ClearGuard() {
            g_eq_test_queue = nullptr;
            g_eq_test_order = nullptr;
        }
    } clear_guard;

    // 1) Unwind preservation with mid-callback arrival: [1(pushes 4 & throws), 2, 3].
    queue.push(&eq_task_push_fourth_and_throw);
    queue.push(&eq_task_second);
    queue.push(&eq_task_third);
    ASSERTop(queue.pending_count.load(std::memory_order_acquire), ==, (size_t)3);

    bool threw = false;
    try {
        queue.flush();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    ASSERT(threw);
    ASSERTop(order.size(), ==, (size_t)1);
    ASSERTop(order[0], ==, 1);
    // Tasks 2, 3 (pre-existing) + 4 (arrived during task 1) must all remain.
    ASSERTop(queue.pending_count.load(std::memory_order_acquire), ==, (size_t)3);

    queue.flush();
    ASSERTop(queue.pending_count.load(std::memory_order_acquire), ==, (size_t)0);
    ASSERTop(order.size(), ==, (size_t)4);
    ASSERTop(order[0], ==, 1);
    ASSERTop(order[1], ==, 2);
    ASSERTop(order[2], ==, 3);
    ASSERTop(order[3], ==, 4);

    // 2) Re-entrant flush() inside a callback must keep strict FIFO:
    // queue [1(pushes 3, calls flush(), throws), 2] -> order must be 1, 2, 3.
    order.clear();
    queue.push(&eq_task_reentrant_flush_and_throw);
    queue.push(&eq_task_second);
    threw = false;
    try {
        queue.flush();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    ASSERT(threw);
    queue.flush();
    ASSERTop(queue.pending_count.load(std::memory_order_acquire), ==, (size_t)0);
    ASSERTop(order.size(), ==, (size_t)3);
    ASSERTop(order[0], ==, 1);
    ASSERTop(order[1], ==, 2);
    ASSERTop(order[2], ==, 3);
#endif
}

JIT_TEST(event_queue_worker_immediate_stop_and_task_execution) {
#ifdef HAS_ACCELERATOR
    // 1) Rapidly construct and immediately destroy workers to exercise the
    // shutdown-before-wait race (lost wakeup on an unguarded cv.wait).
    for (int i = 0; i < 100; ++i) {
        EventQueue::Worker w;
    }

    // 2) Multiple submissions while worker is busy must all execute in FIFO
    // order (no single-slot overwrite), and post-shutdown run() must be ignored.
    g_eq_worker_seq.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> l(g_eq_gate_mtx);
        g_eq_gate_entered = false;
        g_eq_gate_release = false;
    }
    {
        EventQueue::Worker w;
        w.run(&eq_worker_gate);
        {
            std::unique_lock<std::mutex> l(g_eq_gate_mtx);
            g_eq_gate_cv.wait(l, [] { return g_eq_gate_entered; });
        }
        w.run(&eq_worker_push_1);
        w.run(&eq_worker_push_2);
        {
            std::lock_guard<std::mutex> l(g_eq_gate_mtx);
            g_eq_gate_release = true;
        }
        g_eq_gate_cv.notify_all();
        w.shutdown();
        // Submission after shutdown must not leave pending work behind.
        w.run(&eq_worker_push_1);
        {
            std::lock_guard<std::mutex> l(w.mtx);
            ASSERT(w.todos.empty());
        }
    }
    // Order-sensitive check: 1 then 2 produces 12 (reversed produces 21).
    ASSERTop(g_eq_worker_seq.load(std::memory_order_acquire), ==, 12);
#endif
}

} // namespace jittor
