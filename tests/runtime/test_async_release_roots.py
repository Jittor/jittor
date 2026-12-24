"""An executor wait may drop the Python holders from which its roots came."""
import pytest

from _helpers.capability import check_accelerator
from _helpers.child_process import run_child_script


PROGRAM = r'''
import numpy as np
import jittor as jt
import jittor_utils

probe = jittor_utils.compile_module(r"""
#include "bindings/pyjt/py_converter.h"
#include "runtime/async_exec.h"
#include <condition_variable>
#include <mutex>
namespace jittor {
// @pyjt(queue_python_release)
bool queue_python_release(PyObject* callback) {
    async_exec_wait();
    if (!async_exec_placed()) return false;
    std::mutex mutex;
    std::condition_variable ready;
    bool queued = false;
    Py_INCREF(callback);
    async_exec_submit([&] {
        async_exec_defer_python_release([callback] {
            PyObjHolder result(PyObject_CallObject(callback, nullptr));
            Py_DECREF(callback);
            if (!result.obj) throw std::runtime_error("deferred root release failed");
        });
        std::lock_guard<std::mutex> lock(mutex);
        queued = true;
        ready.notify_one();
    });
    std::unique_lock<std::mutex> lock(mutex);
    // The callback must already be queued when sync_all collects its roots;
    // waiting for the executor here would drain it and hide the stale roots.
    ready.wait(lock, [&] { return queued; });
    return true;
}
}
""", jt.compiler.cc_flags + " " + jt.compiler.opt_flags)

with jt.flag_scope(auto_flush_ops=0, async_flush_ops=0, backend_fallback="error"):
    before = jt.core.async_exec_batches()
    for step in range(8):
        # These pending sinks are owned only by the list the callback clears,
        # just as a Function context owns its saved tensors. sync_all collects
        # them before its executor entry drains that callback.
        victims = [(jt.ones((7, 13)) + float(step)).sin() for _ in range(8)]
        values = np.arange(32, dtype="float32") + step
        source = jt.array(values).start_grad()
        survivor = source * 2.0
        if not probe.queue_python_release(victims.clear):
            print("ASYNC_ROOTS_NO_WORKER")
            raise SystemExit(0)
        jt.sync_all(True)
        assert not victims
        expected_location = "device" if jt.flags.use_cuda else "cpu"
        assert survivor.location() == expected_location
        np.testing.assert_array_equal(survivor.numpy(), values * 2.0)
        gradient = jt.grad(survivor.sum(), source)
        gradient.sync()
        assert gradient.location() == expected_location
        np.testing.assert_array_equal(gradient.numpy(), np.full_like(values, 2.0))
    assert jt.core.async_exec_batches() - before == 8
    assert jt.core.backend_fallback_count() == 0
print("ASYNC_ROOTS_OK")
'''


def test_sync_all_owns_roots_before_running_deferred_python_releases():
    result = run_child_script(PROGRAM, crash_isolated=True,
                              without_torch_mode=True)
    assert result.returncode == 0, result.stdout + result.stderr
    if b"ASYNC_ROOTS_NO_WORKER" in result.stdout:
        pytest.skip("requires two permitted CPUs in one cache domain")
    assert b"ASYNC_ROOTS_OK" in result.stdout


READY_ROOT_PROGRAM = r'''
import numpy as np
import jittor as jt
import jittor_utils

probe = jittor_utils.compile_module(r"""
#include "bindings/pyjt/py_converter.h"
#include "core/executor.h"
#include "core/var_holder.h"
#include "runtime/async_exec.h"
namespace jittor {
// @pyjt(retained_ready_root)
int retained_ready_root(VarHolder* finished, VarHolder* pending, PyObject* drop_cb) {
    if (!async_exec_placed()) return -1;
    std::lock_guard<GraphMutationMutex> lock(graph_mutation_mutex());
    Var* ready = finished->var;
    CHECK(ready->is_finished() && ready->mem_ptr);
    CHECK(!pending->var->is_finished());
    const int before = ready->liveness.backward.count();
    runtime_executor().run_sync({ready, pending->var}, false, false, true);
    // The lock keeps the worker from finishing graph bookkeeping until after
    // we observe liveness and drop the caller's Python holder via drop_cb.
    const int held = ready->liveness.backward.count() - before;
    PyObjHolder res(PyObject_CallObject(drop_cb, nullptr));
    if (!res.obj) throw std::runtime_error("drop_cb failed");
    return held;
}
}
""", jt.compiler.cc_flags + " " + jt.compiler.opt_flags)

with jt.flag_scope(use_cuda=1, backend_fallback="error", async_execution=1,
                   async_min_caller_us=0, auto_flush_ops=0, async_flush_ops=0), jt.no_grad():
    values = np.arange(32, dtype=np.float32)
    ready_box = [jt.array(values)]
    source = jt.array(values + 1)
    jt.sync_all(True)
    assert ready_box[0].location() == source.location() == "device"
    before = jt.core.async_exec_batches()
    pending = source * 2.0
    held = probe.retained_ready_root(ready_box[0], pending, ready_box.clear)
    if held == -1:
        print("ASYNC_READY_ROOT_NO_WORKER")
        raise SystemExit(0)
    assert not ready_box
    jt.sync_all(True)
    assert jt.core.async_exec_batches() - before == 1
    assert jt.core.backend_fallback_count() == 0
    np.testing.assert_array_equal(pending.numpy(), (values + 1) * 2)
    # A healthy already-finished root passed to a deferrable batch is filtered
    # before planning, so it is neither sent to the worker nor pinned in VRAM.
    assert held == 0, f"healthy already-finished root unexpectedly retained {held} times"
print("ASYNC_READY_ROOT_OK")
'''


DYNAMIC_ROOT_PROGRAM = r'''
import gc
import numpy as np
import jittor as jt
import jittor_utils

probe = jittor_utils.compile_module(r"""
#include "bindings/pyjt/py_converter.h"
#include "core/executor.h"
#include "core/var_holder.h"
#include "runtime/async_exec.h"
namespace jittor {
// @pyjt(retained_dynamic_root)
int retained_dynamic_root(VarHolder* dyn_sibling, VarHolder* consumer,
                          bool weak_sync, PyObject* drop_cb) {
    if (!async_exec_placed()) return -1;
    std::lock_guard<GraphMutationMutex> lock(graph_mutation_mutex());
    Var* sibling = dyn_sibling->var;
    Var* target = consumer->var;
    CHECK(!sibling->is_finished());
    CHECK(!target->is_finished());
    const int before = sibling->liveness.backward.count();
    vector<Var*> roots = weak_sync ? vector<Var*>{target}
                                   : vector<Var*>{sibling, target};
    runtime_executor().run_sync(std::move(roots), false, weak_sync, true);
    // The dynamic prerequisite finished `sibling` inside resolve_dynamic_inputs
    // AFTER the may_defer pre-filter, so `sibling` remains in the worker's
    // `vars` list while absent from `plan.all_vars`. The lock keeps the worker
    // from finishing graph bookkeeping while we observe liveness and drop the
    // caller's external holder deterministically before phase 7.
    CHECK(sibling->is_finished());
    const int held = sibling->liveness.backward.count() - before;
    PyObjHolder res(PyObject_CallObject(drop_cb, nullptr));
    if (!res.obj) throw std::runtime_error("drop_cb failed");
    return held;
}
}
""", jt.compiler.cc_flags + " " + jt.compiler.opt_flags)

with jt.flag_scope(use_cuda=1, backend_fallback="error", async_execution=1,
                   async_min_caller_us=0, auto_flush_ops=0, async_flush_ops=0), jt.no_grad():
    mask_np = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.bool_)
    mask = jt.array(mask_np)
    jt.sync_all(True)
    assert mask.location() == "device"
    expected = np.where(mask_np)[0].astype(np.float32)

    for weak_sync in (False, True):
        before = jt.core.async_exec_batches()
        dyn0, dyn1 = jt.where(mask)
        dyn1_box = [dyn1]
        del dyn1
        consumer = dyn0.cast("float32")
        def _drop():
            dyn1_box.clear()
            gc.collect()
        held = probe.retained_dynamic_root(dyn1_box[0], consumer, weak_sync, _drop)
        if held == -1:
            print("ASYNC_DYNAMIC_ROOT_NO_WORKER")
            raise SystemExit(0)
        assert not dyn1_box
        jt.sync_all(True)
        assert jt.core.async_exec_batches() - before == 1, f"weak_sync={weak_sync}"
        assert jt.core.backend_fallback_count() == 0
        np.testing.assert_array_equal(consumer.numpy(), expected)
        assert held == 1, f"weak_sync={weak_sync}: post-filter finished root retained {held} times"
print("ASYNC_DYNAMIC_ROOT_OK")
'''


def test_async_batch_retains_already_finished_roots():
    if not check_accelerator("cuda").enabled:
        pytest.skip("requires CUDA")
    result = run_child_script(READY_ROOT_PROGRAM, crash_isolated=True,
                              without_torch_mode=True)
    assert result.returncode == 0, result.stdout + result.stderr
    if b"ASYNC_READY_ROOT_NO_WORKER" in result.stdout:
        pytest.skip("requires two permitted CPUs in one cache domain")
    assert b"ASYNC_READY_ROOT_OK" in result.stdout


def test_async_batch_retains_root_finished_during_dynamic_resolution():
    if not check_accelerator("cuda").enabled:
        pytest.skip("requires CUDA")
    result = run_child_script(DYNAMIC_ROOT_PROGRAM, crash_isolated=True,
                              without_torch_mode=True)
    assert result.returncode == 0, result.stdout + result.stderr
    if b"ASYNC_DYNAMIC_ROOT_NO_WORKER" in result.stdout:
        pytest.skip("requires two permitted CPUs in one cache domain")
    assert b"ASYNC_DYNAMIC_ROOT_OK" in result.stdout
