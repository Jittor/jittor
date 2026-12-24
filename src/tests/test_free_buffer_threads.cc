// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <atomic>
#include <functional>
#include <thread>
#include <vector>
#include "core/exec_plan.h"
#include "core/node.h"
#include "core/var.h"
#include "runtime/async_exec.h"

namespace jittor {

namespace {

struct ThreadTrackedNode final : Node {
    std::atomic<bool>* destroyed_flag;
    std::thread::id* destroyed_tid;
    std::function<void()> on_destroy;

    ThreadTrackedNode(
        std::atomic<bool>* flag,
        std::thread::id* tid,
        std::function<void()> cb = nullptr)
        : destroyed_flag(flag), destroyed_tid(tid), on_destroy(std::move(cb)) {}

    ~ThreadTrackedNode() override {
        if (destroyed_tid)
            *destroyed_tid = std::this_thread::get_id();
        if (on_destroy)
            on_destroy();
        if (destroyed_flag)
            destroyed_flag->store(true, std::memory_order_release);
    }
};

struct PostTlsFallbackState {
    std::atomic<bool> a_queued{false};
    std::atomic<bool> b_finished{false};
    std::atomic<bool> a_node_destroyed{false};
    std::atomic<bool> b_node_destroyed{false};
    std::atomic<bool> a_saw_intact_before_exit{false};
    std::atomic<bool> b_saw_own_destroyed{false};
    std::atomic<bool> a_saw_own_destroyed{false};
    std::thread::id a_tid{};
    std::thread::id b_tid{};
    std::thread::id a_destroyed_tid{};
    std::thread::id b_destroyed_tid{};
};

// Registered BEFORE the first `free_buffer()` call on a thread, so C++ reverse
// TLS destruction order destroys `ThreadFreeBufferCleanup` first and runs this
// destructor AFTER TLS cleanup (mirroring post-TLS static destructors at exit).
struct PostTlsHook {
    PostTlsFallbackState* state = nullptr;
    bool is_thread_a = false;

    ~PostTlsHook() noexcept {
        if (!state) return;
        if (is_thread_a) {
            state->a_tid = std::this_thread::get_id();
            {
                SetupFreeBuffer post_tls_scope;
                {
                    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
                    auto* n = new ThreadTrackedNode(
                        &state->a_node_destroyed, &state->a_destroyed_tid);
                    n->free();
                }
                state->a_queued.store(true, std::memory_order_release);
                while (!state->b_finished.load(std::memory_order_acquire))
                    std::this_thread::yield();
                // Thread B's post-TLS empty/own scope must NOT have drained A's node.
                state->a_saw_intact_before_exit.store(
                    !state->a_node_destroyed.load(std::memory_order_acquire),
                    std::memory_order_release);
            }
            state->a_saw_own_destroyed.store(
                state->a_node_destroyed.load(std::memory_order_acquire),
                std::memory_order_release);
        } else {
            state->b_tid = std::this_thread::get_id();
            while (!state->a_queued.load(std::memory_order_acquire))
                std::this_thread::yield();
            // Empty post-TLS SetupFreeBuffer on Thread B must not touch A's buffer.
            {
                SetupFreeBuffer empty_scope;
            }
            // Thread B freeing its own post-TLS node must drain only B's node.
            {
                SetupFreeBuffer own_scope;
                std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
                auto* n = new ThreadTrackedNode(
                    &state->b_node_destroyed, &state->b_destroyed_tid);
                n->free();
            }
            state->b_saw_own_destroyed.store(
                state->b_node_destroyed.load(std::memory_order_acquire),
                std::memory_order_release);
            state->b_finished.store(true, std::memory_order_release);
        }
    }
};

} // namespace

JIT_TEST(free_buffer_is_thread_local_across_concurrent_setup) {
    // Drain any in-flight async batch and suspend the calling thread's
    // GraphEntryScope lock so spawned worker threads can acquire
    // `graph_mutation_mutex()` without deadlocking against the caller.
    async_exec_wait();
    GraphLockSuspend suspend_graph_lock;

    // 1) Worker holds SetupFreeBuffer across an unlocked region (mirroring
    // exec_runner.cc:1500 + GraphLockSuspend) while the main thread frees its
    // own node. Main must destroy its node immediately on the main thread, and
    // worker must destroy only its own node when the worker scope exits.
    std::atomic<bool> worker_entered{false};
    std::atomic<bool> main_checked{false};
    std::atomic<bool> main_node_destroyed{false};
    std::atomic<bool> worker_node_destroyed{false};
    std::atomic<bool> worker_node_deferred_until_exit{false};
    std::thread::id worker_tid{};
    std::thread::id main_destroyed_tid{};
    std::thread::id worker_destroyed_tid{};
    const auto main_tid = std::this_thread::get_id();

    std::thread worker([&]() {
        worker_tid = std::this_thread::get_id();
        SetupFreeBuffer worker_setup;
        {
            std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
            auto* wn = new ThreadTrackedNode(&worker_node_destroyed, &worker_destroyed_tid);
            wn->free();
        }
        worker_entered.store(true, std::memory_order_release);
        while (!main_checked.load(std::memory_order_acquire))
            std::this_thread::yield();
        worker_node_deferred_until_exit.store(
            !worker_node_destroyed.load(std::memory_order_acquire),
            std::memory_order_release);
    });

    // Guarantee worker is released and joined even if an assertion fails.
    struct WorkerJoinGuard {
        std::atomic<bool>& release_flag;
        std::thread& th;
        ~WorkerJoinGuard() {
            release_flag.store(true, std::memory_order_release);
            if (th.joinable()) th.join();
        }
    } join_guard{main_checked, worker};

    while (!worker_entered.load(std::memory_order_acquire))
        std::this_thread::yield();

    bool main_deferred_inside_scope = false;
    {
        SetupFreeBuffer main_setup;
        std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
        auto* mn = new ThreadTrackedNode(&main_node_destroyed, &main_destroyed_tid);
        mn->free();
        main_deferred_inside_scope = !main_node_destroyed.load(std::memory_order_acquire);
    }
    const bool main_destroyed_on_exit = main_node_destroyed.load(std::memory_order_acquire);
    const bool worker_still_deferred_after_main = !worker_node_destroyed.load(std::memory_order_acquire);

    main_checked.store(true, std::memory_order_release);
    worker.join();

    ASSERT(main_deferred_inside_scope);
    ASSERT(main_destroyed_on_exit);
    ASSERT(main_destroyed_tid == main_tid);
    ASSERT(worker_still_deferred_after_main);
    ASSERT(worker_node_deferred_until_exit.load(std::memory_order_acquire));
    ASSERT(worker_node_destroyed.load(std::memory_order_acquire));
    ASSERT(worker_destroyed_tid == worker_tid);
    ASSERTop(free_buffer_depth(), ==, 0);
    ASSERT(free_buffer_empty());

    // 2) Re-entrant nested SetupFreeBuffer / Node::free triggered inside a
    // node destructor must drain on the same thread without losing child nodes.
    std::atomic<bool> parent_destroyed{false};
    std::atomic<bool> child_destroyed{false};
    std::atomic<bool> child_deferred_inside_inner{false};
    std::thread::id parent_tid{};
    std::thread::id child_tid{};
    {
        SetupFreeBuffer outer;
        std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
        auto* parent = new ThreadTrackedNode(&parent_destroyed, &parent_tid, [&]() {
            SetupFreeBuffer inner;
            auto* child = new ThreadTrackedNode(&child_destroyed, &child_tid);
            child->free();
            child_deferred_inside_inner.store(
                !child_destroyed.load(std::memory_order_acquire),
                std::memory_order_release);
        });
        parent->free();
    }
    ASSERT(child_deferred_inside_inner.load(std::memory_order_acquire));
    ASSERT(parent_destroyed.load(std::memory_order_acquire));
    ASSERT(child_destroyed.load(std::memory_order_acquire));
    ASSERT(parent_tid == main_tid);
    ASSERT(child_tid == main_tid);
    ASSERTop(free_buffer_depth(), ==, 0);
    ASSERT(free_buffer_empty());

    // 3) Multi-thread concurrent SetupFreeBuffer stress test: every freed node
    // must be destroyed on the exact thread that freed it, and thread-local
    // buffers must tear down cleanly on thread exit.
    constexpr int kThreads = 8;
    constexpr int kIters = 100;
    std::atomic<int> wrong_thread{0};
    std::atomic<int> bad_post_state{0};
    std::atomic<int> total_destroyed{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&]() {
            const auto my_tid = std::this_thread::get_id();
            for (int i = 0; i < kIters; ++i) {
                std::atomic<bool> destroyed{false};
                std::thread::id d_tid{};
                {
                    SetupFreeBuffer s1;
                    SetupFreeBuffer s2;
                    std::lock_guard<GraphMutationMutex> guard(graph_mutation_mutex());
                    auto* n = new ThreadTrackedNode(&destroyed, &d_tid);
                    n->free();
                }
                if (!destroyed.load(std::memory_order_acquire) || d_tid != my_tid)
                    wrong_thread.fetch_add(1, std::memory_order_relaxed);
                else
                    total_destroyed.fetch_add(1, std::memory_order_relaxed);
            }
            if (free_buffer_depth() != 0 || !free_buffer_empty())
                bad_post_state.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& th : threads)
        th.join();
    ASSERTop(wrong_thread.load(std::memory_order_acquire), ==, 0);
    ASSERTop(bad_post_state.load(std::memory_order_acquire), ==, 0);
    ASSERTop(total_destroyed.load(std::memory_order_acquire), ==, kThreads * kIters);

    // 4) Post-TLS fallback isolation across two threads: register a thread_local
    // hook BEFORE initializing `free_buffer()` so `~PostTlsHook()` runs AFTER
    // `~ThreadFreeBufferCleanup()`. Verify both threads get independent
    // thread-private fallback buffers and never drain each other's nodes.
    PostTlsFallbackState post_tls;
    auto run_post_tls_thread = [&](bool is_a) {
        thread_local PostTlsHook hook;
        hook.state = &post_tls;
        hook.is_thread_a = is_a;
        // Initialize this thread's normal `free_buffer()` AFTER `hook` so
        // `ThreadFreeBufferCleanup` is destroyed BEFORE `hook`.
        (void)free_buffer();
    };
    std::thread ta(run_post_tls_thread, true);
    std::thread tb(run_post_tls_thread, false);
    ta.join();
    tb.join();

    ASSERT(post_tls.a_saw_intact_before_exit.load(std::memory_order_acquire));
    ASSERT(post_tls.a_saw_own_destroyed.load(std::memory_order_acquire));
    ASSERT(post_tls.b_saw_own_destroyed.load(std::memory_order_acquire));
    ASSERT(post_tls.a_destroyed_tid == post_tls.a_tid);
    ASSERT(post_tls.b_destroyed_tid == post_tls.b_tid);
    ASSERT(post_tls.a_tid != post_tls.b_tid);
}

JIT_TEST(mark_failed_batch_skips_released_batch_hold_slots) {
    // 1) Deterministic check: slot 0 is unfinished and externally retained,
    // then released from `batch_hold`. `mark_failed_batch(plan)` must skip
    // released slot 0 (never marking it failed) while marking still-held
    // slot 1, and must ignore extra `batch_hold` entries beyond `all_vars`.
    {
        VarPtr retained0({4}, ns_float32);
        VarPtr held1({4}, ns_float32);
        VarPtr extra2({4}, ns_float32);

        ExecPlan plan;
        plan.all_vars = {retained0.ptr, held1.ptr};
        VarPtrBatch hold;
        hold.own_all(plan.all_vars);
        hold.push(extra2.ptr);
        plan.batch_hold = &hold;

        hold.release_index(0);
        ASSERTop(hold[0], ==, (Var*)nullptr);

        mark_failed_batch(plan);
        ASSERT(!retained0.ptr->flag(VarFlags::_execution_failed));
        ASSERT(held1.ptr->flag(VarFlags::_execution_failed));
        ASSERT(!extra2.ptr->flag(VarFlags::_execution_failed));

        hold.clear();
        extra2.free_liveness();
        held1.free_liveness();
        retained0.free_liveness();
    }

    // 2) Destroyed-slot lifetime check (sanitizer coverage): slot 0 is
    // released from `batch_hold` and destroyed immediately before
    // `mark_failed_batch(plan)` runs.
    {
        VarPtr holder0({4}, ns_float32);
        VarPtr holder1({4}, ns_float32);
        holder0.ptr->flags.set(NodeFlags::_finished);

        ExecPlan plan;
        plan.all_vars = {holder0.ptr, holder1.ptr};
        VarPtrBatch hold;
        hold.own_all(plan.all_vars);
        plan.batch_hold = &hold;

        hold.release_index(0);
        ASSERTop(hold[0], ==, (Var*)nullptr);
        holder0.free_liveness();

        mark_failed_batch(plan);
        ASSERT(holder1.ptr->flag(VarFlags::_execution_failed));

        hold.clear();
        holder1.free_liveness();
    }
}

} // namespace jittor
