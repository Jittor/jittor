"""Regression tests for IndexedStorageWriteOp async worker alias-version synchronization (GA-10)."""

import pytest

from _helpers.capability import check_accelerator
from _helpers.child_process import run_child_script


PROGRAM = r"""
import numpy as np
import jittor as jt
import jittor_utils

probe = jittor_utils.compile_module(r'''
#include <chrono>
#include <memory>
#include <thread>
#include <vector>
#include "bindings/pyjt/py_converter.h"
#include "core/executor.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "ops/op_register.h"
#include "runtime/async_exec.h"

namespace jittor {

// Helper: build a short chain of elementwise CUDA ops feeding `val` so the
// async worker enters `loop_unlocked` (releasing setup graph_mutation_mutex())
// and runs for a few hundred microseconds before reaching
// IndexedStorageWriteOp::jit_run().
static VarPtr make_delayed_value(Var* val, int hops) {
    static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    static auto make_number = op_constructor<VarPtr, float, Var*>("number");
    VarPtr cur(val);
    VarPtr zero = make_number(0.0f, val);
    for (int i = 0; i < hops; ++i) {
        cur = make_binary(cur.ptr, zero.ptr, ns_add);
        cur->set_flag(VarFlags::_stop_fuse, 1);
    }
    return cur;
}

// 1. Deterministic rendezvous proof that IndexedStorageWriteOp::jit_run() on the
//    async worker genuinely acquires graph_mutation_mutex() before touching
//    autograd_alias / *version:
//    - Submits [delayed_val -> IndexedStorageWriteOp] to the async worker.
//    - Uses GraphLockSuspend so the worker is NOT serialized by the binding's
//      outer GraphEntryScope and actually enters loop_unlocked + jit_run().
//    - Repeatedly acquires graph_mutation_mutex() for short windows until
//      storage_version_token increments (which happens right before
//      graph_lock.lock() inside IndexedStorageWriteOp::jit_run()) WHILE the
//      main thread holds graph_mutation_mutex().
//    - Holds graph_mutation_mutex() for 5 ms and asserts the worker did NOT
//      mutate autograd_alias->version yet (negative control: fails if jit_run()
//      does not lock graph_mutation_mutex()).
//    - If `lazy_publish` is true, publishes orig_x->autograd_alias (previously
//      nullptr) on the main thread while holding graph_mutation_mutex(), then
//      releases the lock so the worker observes the newly published alias and
//      bumps version from 0 -> 1.
// @pyjt(probe_worker_graph_lock_rendezvous)
std::vector<int64> probe_worker_graph_lock_rendezvous(
    VarHolder* base, VarHolder* val, VarHolder* idx, bool lazy_publish
) {
    if (!async_exec_placed()) return {-1};
    int64 total_batches = 0;
    int64 rendezvous_hits = 0;
    int64 locked_version_held = 0;
    int64 post_wait_version_ok = 0;

    for (int attempt = 0; attempt < 24 && rendezvous_hits == 0; ++attempt) {
        VarPtr orig_x(base->var);
        CHECK(orig_x->is_finished() && orig_x->mem_ptr);
        if (lazy_publish) {
            CHECK(!orig_x->autograd_alias) << "orig_x must start with null autograd_alias";
        } else {
            base->ensure_autograd_alias();
        }
        auto sv_token = orig_x->storage_version_token();
        const uint64 sv0 = sv_token->value.load(std::memory_order_relaxed);
        const uint64 av0 = orig_x->autograd_alias ? orig_x->autograd_alias->load_version() : 0;
        const int64 b0 = async_exec_batches();

        VarPtr delayed = make_delayed_value(val->var, 48 + attempt * 8);
        VarHolder delayed_h(std::move(delayed));
        bool accepted = base->try_indexed_storage_write(&delayed_h, {idx}, {0});
        CHECK(accepted) << "try_indexed_storage_write must admit unaliased CUDA root";
        Var* out = base->var;
        CHECK(out != orig_x.ptr && !out->is_finished());

        runtime_executor().run_sync({out}, false, false, true);
        {
            // Release the generated binding's GraphEntryScope lock so the worker
            // runs freely through batch setup and enters loop_unlocked + jit_run().
            GraphLockSuspend suspend;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            bool missed_window = false;
            while (async_exec_inflight.load(std::memory_order_acquire) != 0
                    && std::chrono::steady_clock::now() < deadline) {
                {
                    std::lock_guard<GraphMutationMutex> lock(graph_mutation_mutex());
                    // Require observing the transition sv0 -> sv0 + 1 within ONE
                    // uninterrupted lock acquisition so an already-completed
                    // worker update can never be mistaken for a rendezvous hit.
                    if (sv_token->value.load(std::memory_order_acquire) != sv0) {
                        missed_window = true;
                        break;
                    }
                    const auto hold_until = std::chrono::steady_clock::now() + std::chrono::microseconds(600);
                    while (std::chrono::steady_clock::now() < hold_until) {
                        if (sv_token->value.load(std::memory_order_acquire) > sv0) {
                            // Transition happened strictly while we held `lock`:
                            // worker is inside IndexedStorageWriteOp::jit_run()
                            // right after sv_token++ and MUST block on
                            // graph_mutation_mutex() until `lock` is released.
                            rendezvous_hits = 1;
                            if (lazy_publish) {
                                CHECK(!orig_x->autograd_alias);
                                orig_x->autograd_alias = std::make_shared<AutogradAliasState>();
                            }
                            const uint64 av_at_hit = orig_x->autograd_alias->load_version();
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                            const uint64 av_after_hold = orig_x->autograd_alias->load_version();
                            if (av_at_hit == av0 && av_after_hold == av0)
                                locked_version_held = 1;
                            break;
                        }
                    }
                }
                if (rendezvous_hits || missed_window) break;
                // Yield unlocked briefly so worker can finish setup or make progress.
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        async_exec_wait();
        total_batches += (async_exec_batches() - b0);
        if (rendezvous_hits) {
            const uint64 av_done = orig_x->autograd_alias->load_version();
            if (av_done == av0 + 1) post_wait_version_ok = 1;
        }
        // For lazy_publish retries (if worker finished before rendezvous), ensure
        // next iteration starts with a fresh unaliased materialized tensor.
        if (!rendezvous_hits && lazy_publish) {
            base->var->autograd_alias.reset();
        }
    }
    return {total_batches, rendezvous_hits, locked_version_held, post_wait_version_ok};
}

// 2. Repeated pre-aliased async writes with GraphLockSuspend + concurrent
//    graph_mutation_mutex()-protected version reads from the main thread.
// @pyjt(probe_prealiased_async_concurrent_reads)
std::vector<int64> probe_prealiased_async_concurrent_reads(
    VarHolder* base, VarHolder* val, VarHolder* idx, int iters
) {
    if (!async_exec_placed()) return {-1};
    auto alias_state = base->ensure_autograd_alias();
    auto sv_token = base->var->storage_version_token();
    const uint64 sv0 = sv_token->value.load(std::memory_order_relaxed);
    const uint64 av0 = alias_state->load_version();
    const int64 b0 = async_exec_batches();

    for (int i = 0; i < iters; ++i) {
        VarPtr delayed = make_delayed_value(val->var, 8);
        VarHolder delayed_h(std::move(delayed));
        bool accepted = base->try_indexed_storage_write(&delayed_h, {idx}, {0});
        CHECK(accepted) << "try_indexed_storage_write rejected at iter " << i;
        Var* out = base->var;
        runtime_executor().run_sync({out}, false, false, true);
        {
            GraphLockSuspend suspend;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (async_exec_inflight.load(std::memory_order_acquire) != 0
                    && std::chrono::steady_clock::now() < deadline) {
                {
                    std::lock_guard<GraphMutationMutex> lock(graph_mutation_mutex());
                    const uint64 v = alias_state->load_version();
                    CHECK(v == av0 + (uint64)i || v == av0 + (uint64)i + 1);
                }
                std::this_thread::yield();
            }
        }
        async_exec_wait();
    }

    const int64 b_delta = async_exec_batches() - b0;
    const int64 sv_delta = (int64)(sv_token->value.load(std::memory_order_relaxed) - sv0);
    const int64 av_delta = (int64)(alias_state->load_version() - av0);
    return {b_delta, sv_delta, av_delta};
}

// 3. Distinct storage_root != x on the async worker (GA-10-04):
//    verify shared storage_mutation_version and shared autograd_alias->version
//    each increment by EXACTLY +1 (not +2), and distinct autograd_alias->version
//    pointers each increment by +1.
// @pyjt(probe_distinct_root_and_view_dedup)
std::vector<int64> probe_distinct_root_and_view_dedup(
    VarHolder* root_h, VarHolder* val_h, VarHolder* idx_h, bool distinct_alias_ver
) {
    if (!async_exec_placed()) return {-1};
    Var* root = root_h->var;
    CHECK(root->is_finished() && root->mem_ptr);
    auto root_sv = root->storage_version_token();
    auto root_alias = root_h->ensure_autograd_alias();

    VarPtr view_v(root->shape, root->dtype());
    view_v->device_id = root->device_id;
    view_v->placement = root->placement;
    view_v->set_stop_grad();
    view_v->share_with(root);
    CHECK(view_v->alloc(root->allocator) && view_v->mem_ptr == root->mem_ptr);
    view_v->finish_pending_liveness();
    CHECK(view_v->peek_storage_version() == root_sv);

    view_v->autograd_alias = std::make_shared<AutogradAliasState>();
    if (!distinct_alias_ver) {
        view_v->autograd_alias->version = root_alias->version;
    }

    const uint64 sv0 = root_sv->value.load(std::memory_order_relaxed);
    const uint64 root_av0 = root_alias->load_version();
    const uint64 view_av0 = view_v->autograd_alias->load_version();
    const int64 b0 = async_exec_batches();

    static auto make_store = op_constructor<VarPtr, Var*, Var*, Var*, std::vector<Var*>&&, NanoVector, bool>(
        "indexed_storage_write");
    std::vector<Var*> idxs = {idx_h->var};
    VarPtr out = make_store(root, view_v.ptr, val_h->var, std::move(idxs), NanoVector(0), false);
    runtime_executor().run_sync({out.ptr}, false, false, true);
    async_exec_wait();

    const int64 b_delta = async_exec_batches() - b0;
    const int64 sv_delta = (int64)(root_sv->value.load(std::memory_order_relaxed) - sv0);
    const int64 root_av_delta = (int64)(root_alias->load_version() - root_av0);
    const int64 view_av_delta = (int64)(view_v->autograd_alias->load_version() - view_av0);
    return {b_delta, sv_delta, root_av_delta, view_av_delta};
}

} // namespace jittor
''', jt.compiler.cc_flags + " " + jt.compiler.opt_flags)

with jt.flag_scope(
    use_cuda=1,
    backend_fallback="error",
    async_execution=1,
    async_min_caller_us=0,
    auto_flush_ops=0,
    async_flush_ops=0,
), jt.no_grad():
    # Case 1a: Pre-aliased rendezvous proving worker blocks on graph_mutation_mutex()
    base1a = jt.zeros((8, 16), dtype="float32")
    val1a = jt.full((1, 16), 3.5, dtype="float32")
    idx1a = jt.array(np.array([1], dtype=np.int64))
    jt.sync_all(True)

    res1a = probe.probe_worker_graph_lock_rendezvous(base1a, val1a, idx1a, False)
    if res1a[0] == -1:
        print("GA10_NO_WORKER")
        raise SystemExit(0)
    assert res1a[0] >= 1 and res1a[1:] == [1, 1, 1], f"Case 1a rendezvous failed: {res1a}"
    assert jt.core.backend_fallback_count() == 0
    exp1a = np.zeros((8, 16), dtype=np.float32)
    exp1a[1, :] = 3.5
    np.testing.assert_array_equal(base1a.numpy(), exp1a)

    # Case 1b: Lazy autograd_alias publication on exact orig_x while worker is paused at jit_run() lock
    base1b = jt.zeros((8, 16), dtype="float32")
    val1b = jt.full((1, 16), 7.5, dtype="float32")
    idx1b = jt.array(np.array([3], dtype=np.int64))
    jt.sync_all(True)

    res1b = probe.probe_worker_graph_lock_rendezvous(base1b, val1b, idx1b, True)
    assert res1b[0] >= 1 and res1b[1:] == [1, 1, 1], f"Case 1b lazy-publish failed: {res1b}"
    exp1b = np.zeros((8, 16), dtype=np.float32)
    exp1b[3, :] = 7.5
    np.testing.assert_array_equal(base1b.numpy(), exp1b)

    # Case 2: 24 isolated pre-aliased async writes with truly concurrent GraphLockSuspend reads
    base2 = jt.zeros((8, 16), dtype="float32")
    val2 = jt.full((1, 16), 11.25, dtype="float32")
    idx2 = jt.array(np.array([5], dtype=np.int64))
    jt.sync_all(True)
    iters = 24
    res2 = probe.probe_prealiased_async_concurrent_reads(base2, val2, idx2, iters)
    assert res2 == [iters, iters, iters], f"Case 2 mismatch: {res2}"
    exp2 = np.zeros((8, 16), dtype=np.float32)
    exp2[5, :] = 11.25
    np.testing.assert_array_equal(base2.numpy(), exp2)

    # Case 3a: distinct storage_root != x with shared storage & alias tokens (+1, not +2)
    base3 = jt.zeros((8, 16), dtype="float32")
    val3 = jt.full((1, 16), 4.0, dtype="float32")
    idx3 = jt.array(np.array([2], dtype=np.int64))
    jt.sync_all(True)
    res3a = probe.probe_distinct_root_and_view_dedup(base3, val3, idx3, False)
    assert res3a == [1, 1, 1, 1], f"Case 3a shared dedup mismatch: {res3a}"
    exp3 = np.zeros((8, 16), dtype=np.float32)
    exp3[2, :] = 4.0
    np.testing.assert_array_equal(base3.numpy(), exp3)

    # Case 3b: distinct storage_root != x with distinct alias version counters (+1 each, shared sv +1)
    base4 = jt.zeros((8, 16), dtype="float32")
    val4 = jt.full((1, 16), 9.0, dtype="float32")
    idx4 = jt.array(np.array([6], dtype=np.int64))
    jt.sync_all(True)
    res3b = probe.probe_distinct_root_and_view_dedup(base4, val4, idx4, True)
    assert res3b == [1, 1, 1, 1], f"Case 3b distinct alias mismatch: {res3b}"
    exp4 = np.zeros((8, 16), dtype=np.float32)
    exp4[6, :] = 9.0
    np.testing.assert_array_equal(base4.numpy(), exp4)

print("GA10_ASYNC_RACE_OK")
"""


def test_indexed_storage_write_async_worker_synchronization():
    if not check_accelerator("cuda").enabled:
        pytest.skip("requires CUDA")
    result = run_child_script(PROGRAM, crash_isolated=True, without_torch_mode=True)
    assert result.returncode == 0, result.stdout + result.stderr
    if b"GA10_NO_WORKER" in result.stdout:
        pytest.skip("requires two permitted CPUs in one cache domain")
    assert b"GA10_ASYNC_RACE_OK" in result.stdout
