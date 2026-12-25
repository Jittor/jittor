"""Regression tests for post-wait deferred Python release draining in async_exec.

Covers:
1. Immediate post-wait drain on normal worker completion (no one-step lag).
2. Convergence when a deferred release callback re-enters and submits another
   async batch (P0-1: `async_exec_wait()` never returns with a batch in flight).
3. Primary worker-error attribution when cleanup also fails via C++ throw or
   Python-only `PyErr`, including when a release was already queued pre-wait
   (P1-1, P1-2).
4. Mixed C++ and Python-only callback failures preserve first-error ordering
   without leaking exception references, and Python-only callback failures
   propagate cleanly without CPython `SystemError` (P1-3, P1-4, P1-5).
5. End-to-end CUDA `jt.Function` tape reclamation on the tested `sync_all(True)`.
"""

import pytest

from _helpers.capability import check_accelerator
from _helpers.child_process import run_child_script


DETERMINISTIC_DRAIN_PROGRAM = r'''
import gc
import sys
import weakref
import jittor as jt


PROBE_HEADER = r"""
#include <Python.h>
#include <atomic>
#include <stdexcept>
#include "core/node.h"
#include "runtime/async_exec.h"

namespace jittor {

struct PyOwnedRef {
    PyObject* obj = nullptr;
    explicit PyOwnedRef(PyObject* p = nullptr) : obj(p) {}
    PyOwnedRef(const PyOwnedRef&) = delete;
    PyOwnedRef& operator=(const PyOwnedRef&) = delete;
    PyOwnedRef(PyOwnedRef&& other) noexcept : obj(other.obj) { other.obj = nullptr; }
    ~PyOwnedRef() { Py_XDECREF(obj); }
};

static void invoke_py_or_throw(PyObject* cb, bool set_pyerr_only, bool throw_cpp_only) {
    if (throw_cpp_only) {
        if (cb) {
            PyObject* res = PyObject_CallObject(cb, nullptr);
            Py_XDECREF(res);
            PyErr_Clear();
        }
        throw std::runtime_error("cpp_only_release_error");
    }
    if (set_pyerr_only) {
        if (cb) {
            PyObject* res = PyObject_CallObject(cb, nullptr);
            if (res) {
                Py_DECREF(res);
            }
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_ValueError, "py_only_release_error");
            }
        } else {
            PyErr_SetString(PyExc_ValueError, "py_only_release_error");
        }
        return;
    }
    PyObject* res = PyObject_CallObject(cb, nullptr);
    if (!res) {
        throw std::runtime_error("py_and_cpp_release_error");
    }
    Py_DECREF(res);
}

static bool probe_run_deferred_during_wait(PyObject* cb, bool worker_throws, bool cb_py_only) {
    if (!async_exec_placed()) return false;
    Py_INCREF(cb);
    std::atomic<bool> deferred_ok{false};
    bool submitted = async_exec_try_submit([cb, worker_throws, cb_py_only, &deferred_ok]() {
        bool ok = async_exec_defer_python_release([cb, cb_py_only]() {
            PyOwnedRef guard(cb);
            invoke_py_or_throw(guard.obj, cb_py_only, false);
        });
        deferred_ok.store(ok, std::memory_order_release);
        if (worker_throws) {
            throw std::runtime_error("injected_async_worker_error");
        }
    });
    if (!submitted) {
        Py_DECREF(cb);
        return false;
    }
    async_exec_wait();
    return deferred_ok.load(std::memory_order_acquire);
}

static bool probe_prequeued_failing_release_then_worker_error(PyObject* cb, bool cb_py_only) {
    if (!async_exec_placed()) return false;
    Py_INCREF(cb);
    bool s1 = async_exec_try_submit([cb, cb_py_only]() {
        (void)async_exec_defer_python_release([cb, cb_py_only]() {
            PyOwnedRef guard(cb);
            invoke_py_or_throw(guard.obj, cb_py_only, false);
        });
    });
    if (!s1) {
        Py_DECREF(cb);
        return false;
    }
    // Wait without GIL so the queued release remains pending pre-wait.
    Py_BEGIN_ALLOW_THREADS
    async_exec_wait();
    Py_END_ALLOW_THREADS

    bool s2 = async_exec_try_submit([]() {
        throw std::runtime_error("primary_worker_after_prequeued");
    });
    if (!s2) return false;
    async_exec_wait();
    return true;
}

static bool probe_two_deferred(PyObject* cb1, int mode1, PyObject* cb2, int mode2) {
    if (!async_exec_placed()) return false;
    Py_INCREF(cb1);
    Py_INCREF(cb2);
    bool submitted = async_exec_try_submit([cb1, mode1, cb2, mode2]() {
        (void)async_exec_defer_python_release([cb1, mode1]() {
            PyOwnedRef guard(cb1);
            invoke_py_or_throw(guard.obj, mode1 == 1, mode1 == 2);
        });
        (void)async_exec_defer_python_release([cb2, mode2]() {
            PyOwnedRef guard(cb2);
            invoke_py_or_throw(guard.obj, mode2 == 1, mode2 == 2);
        });
    });
    if (!submitted) {
        Py_DECREF(cb1);
        Py_DECREF(cb2);
        return false;
    }
    async_exec_wait();
    return true;
}

static int probe_reentrant_submit_from_release(PyObject* cb1, PyObject* cb2) {
    if (!async_exec_placed()) return -1;
    Py_INCREF(cb1);
    Py_INCREF(cb2);
    static std::atomic<int> executed{0};
    executed.store(0, std::memory_order_release);
    bool s1 = async_exec_try_submit([cb1, cb2]() {
        executed.fetch_add(1, std::memory_order_acq_rel);
        (void)async_exec_defer_python_release([cb1, cb2]() {
            PyOwnedRef guard1(cb1);
            PyObject* r1 = PyObject_CallObject(guard1.obj, nullptr);
            Py_XDECREF(r1);
            bool s2 = async_exec_try_submit([cb2]() {
                executed.fetch_add(1, std::memory_order_acq_rel);
                (void)async_exec_defer_python_release([cb2]() {
                    PyOwnedRef guard2(cb2);
                    PyObject* r2 = PyObject_CallObject(guard2.obj, nullptr);
                    Py_XDECREF(r2);
                });
            });
            if (!s2) {
                Py_DECREF(cb2);
                executed.fetch_add(100, std::memory_order_acq_rel);
            }
        });
    });
    if (!s1) {
        Py_DECREF(cb1);
        Py_DECREF(cb2);
        return -1;
    }
    async_exec_wait();
    if (async_exec_inflight.load(std::memory_order_acquire) != 0) {
        return -2;
    }
    return executed.load(std::memory_order_acquire);
}

// @pyjt(run_deferred_during_wait)
bool run_deferred_during_wait(PyObject* cb, bool worker_throws, bool cb_py_only);
// @pyjt(prequeued_failing_release_then_worker_error)
bool prequeued_failing_release_then_worker_error(PyObject* cb, bool cb_py_only);
// @pyjt(run_two_deferred)
bool run_two_deferred(PyObject* cb1, int mode1, PyObject* cb2, int mode2);
static bool probe_run_deferred_strictly_during_wait(PyObject* cb) {
    if (!async_exec_placed()) return false;
    Py_INCREF(cb);
    std::atomic<bool> deferred_ok{false};
    // Hold `graph_mutation_mutex()` across submit so the worker blocks until
    // `async_exec_wait()` releases the lock — proving the deferred release is
    // queued STRICTLY during `async_exec_wait()` (not pre-wait).
    auto& gmu = graph_mutation_mutex();
    gmu.lock();
    bool submitted = async_exec_try_submit([cb, &deferred_ok]() {
        std::lock_guard<GraphMutationMutex> worker_lk(graph_mutation_mutex());
        bool ok = async_exec_defer_python_release([cb]() {
            PyOwnedRef guard(cb);
            invoke_py_or_throw(guard.obj, false, false);
        });
        deferred_ok.store(ok, std::memory_order_release);
    });
    if (!submitted) {
        gmu.unlock();
        Py_DECREF(cb);
        return false;
    }
    try {
        async_exec_wait();
    } catch (...) {
        gmu.unlock();
        throw;
    }
    gmu.unlock();
    return deferred_ok.load(std::memory_order_acquire);
}

static int probe_finalizer_submits_after_worker_error(
        PyObject* cb_exc, PyObject* cb_submit_fail, PyObject* cb_finalizer_done) {
    if (!async_exec_placed()) return -1;
    Py_INCREF(cb_exc);
    Py_INCREF(cb_submit_fail);
    Py_INCREF(cb_finalizer_done);
    bool s1 = async_exec_try_submit([cb_exc, cb_submit_fail, cb_finalizer_done]() {
        // Release 1: raises a Python exception whose `__del__` will submit a
        // third async batch when discarded.
        (void)async_exec_defer_python_release([cb_exc]() {
            PyOwnedRef g(cb_exc);
            invoke_py_or_throw(g.obj, true, false);
        });
        // Release 2: submits a second async batch that fails with primary worker error.
        (void)async_exec_defer_python_release([cb_submit_fail, cb_finalizer_done]() {
            PyOwnedRef g2(cb_submit_fail);
            PyObject* r = PyObject_CallObject(g2.obj, nullptr);
            Py_XDECREF(r);
            bool s2 = async_exec_try_submit([cb_finalizer_done]() {
                (void)async_exec_defer_python_release([cb_finalizer_done]() {
                    PyOwnedRef g3(cb_finalizer_done);
                    PyObject* r3 = PyObject_CallObject(g3.obj, nullptr);
                    Py_XDECREF(r3);
                });
                throw std::runtime_error("second_worker_primary_error");
            });
            if (!s2) Py_DECREF(cb_finalizer_done);
        });
    });
    if (!s1) {
        Py_DECREF(cb_exc);
        Py_DECREF(cb_submit_fail);
        Py_DECREF(cb_finalizer_done);
        return -1;
    }
    async_exec_wait();
    return 0;
}

static bool probe_submit_failing_worker_for_finalizer(PyObject* marker_cb) {
    if (!async_exec_placed()) return false;
    Py_INCREF(marker_cb);
    bool ok = async_exec_try_submit([marker_cb]() {
        (void)async_exec_defer_python_release([marker_cb]() {
            PyOwnedRef g(marker_cb);
            PyObject* r = PyObject_CallObject(g.obj, nullptr);
            Py_XDECREF(r);
        });
        throw std::runtime_error("finalizer_worker_error");
    });
    if (!ok) Py_DECREF(marker_cb);
    return ok;
}

// @pyjt(reentrant_submit_from_release)
int reentrant_submit_from_release(PyObject* cb1, PyObject* cb2);
// @pyjt(run_deferred_strictly_during_wait)
bool run_deferred_strictly_during_wait(PyObject* cb);
// @pyjt(finalizer_submits_after_worker_error)
int finalizer_submits_after_worker_error(PyObject* cb_exc, PyObject* cb_submit_fail, PyObject* cb_finalizer_done);
// @pyjt(submit_failing_worker_for_finalizer)
bool submit_failing_worker_for_finalizer(PyObject* marker_cb);

} // namespace jittor
"""

PROBE_SRC = r"""
#include <Python.h>
#include "async_drain_probe.h"

namespace jittor {
bool run_deferred_during_wait(PyObject* cb, bool worker_throws, bool cb_py_only) {
    return probe_run_deferred_during_wait(cb, worker_throws, cb_py_only);
}
bool prequeued_failing_release_then_worker_error(PyObject* cb, bool cb_py_only) {
    return probe_prequeued_failing_release_then_worker_error(cb, cb_py_only);
}
bool run_two_deferred(PyObject* cb1, int mode1, PyObject* cb2, int mode2) {
    return probe_two_deferred(cb1, mode1, cb2, mode2);
}
int reentrant_submit_from_release(PyObject* cb1, PyObject* cb2) {
    return probe_reentrant_submit_from_release(cb1, cb2);
}
bool run_deferred_strictly_during_wait(PyObject* cb) {
    return probe_run_deferred_strictly_during_wait(cb);
}
int finalizer_submits_after_worker_error(PyObject* cb_exc, PyObject* cb_submit_fail, PyObject* cb_finalizer_done) {
    return probe_finalizer_submits_after_worker_error(cb_exc, cb_submit_fail, cb_finalizer_done);
}
bool submit_failing_worker_for_finalizer(PyObject* marker_cb) {
    return probe_submit_failing_worker_for_finalizer(marker_cb);
}
} // namespace jittor
"""

import os
import tempfile

_probe_tmp = tempfile.TemporaryDirectory(prefix="jt_async_drain_probe_")
_hdr_path = os.path.join(_probe_tmp.name, "async_drain_probe.h")
_src_path = os.path.join(_probe_tmp.name, "async_drain_probe.cc")
with open(_hdr_path, "w", encoding="utf-8") as _f:
    _f.write(PROBE_HEADER)
with open(_src_path, "w", encoding="utf-8") as _f:
    _f.write(PROBE_SRC)

with jt.flag_scope(async_execution=1, async_min_caller_us=0):
    probe = jt.compile_custom_ops(
        [_hdr_path, _src_path],
        extra_flags=f"-I{_probe_tmp.name}",
        return_module=True,
    )
    events = []
    if not probe.run_deferred_during_wait(lambda: events.append("ok"), False, False):
        print("ASYNC_DRAIN_NO_WORKER")
        sys.exit(0)
    assert events == ["ok"], f"deferred release was not drained immediately: {events}"

    # 1. Callback object lifetime: no reference leak on success or failure.
    class _TrackedCb:
        def __init__(self, fail=False):
            self.fail = fail
            self.calls = 0
        def __call__(self):
            self.calls += 1
            if self.fail:
                raise ValueError("tracked_cb_boom")

    cb_ok = _TrackedCb(fail=False)
    ref_ok = weakref.ref(cb_ok)
    assert probe.run_deferred_during_wait(cb_ok, False, False)
    assert cb_ok.calls == 1
    del cb_ok
    gc.collect()
    assert ref_ok() is None, "successful callback leaked a Python reference"

    cb_fail = _TrackedCb(fail=True)
    ref_fail = weakref.ref(cb_fail)
    try:
        probe.run_deferred_during_wait(cb_fail, False, False)
        raise AssertionError("expected ValueError from failing callback")
    except ValueError as exc:
        assert "tracked_cb_boom" in str(exc)
    assert cb_fail.calls == 1
    del cb_fail
    gc.collect()
    assert ref_fail() is None, "failing callback leaked a Python reference"

    # 2. Worker failure + successful cleanup: cleanup runs and worker error surfaces.
    err_events = []
    try:
        probe.run_deferred_during_wait(lambda: err_events.append("ran_on_err"), True, False)
        raise AssertionError("expected injected worker error")
    except RuntimeError as exc:
        assert "injected_async_worker_error" in str(exc), str(exc)
    assert err_events == ["ran_on_err"]
    jt.sync_all(False)

    # 3. P1-1: Worker failure + failing Python cleanup (both C++ throw and py-only):
    #    primary worker RuntimeError MUST surface (never masked by cleanup ValueError).
    for cb_py_only in (False, True):
        saw_cleanup = []
        def _failing_cleanup():
            saw_cleanup.append(1)
            raise ValueError("secondary_cleanup_boom")
        try:
            probe.run_deferred_during_wait(_failing_cleanup, True, cb_py_only)
            raise AssertionError("expected primary worker RuntimeError")
        except RuntimeError as exc:
            assert "injected_async_worker_error" in str(exc), f"wrong error (py_only={cb_py_only}): {exc!r}"
        assert saw_cleanup == [1]
        jt.sync_all(False)

    # 4. P1-2: Pre-wait queued failing release + worker error:
    #    worker error MUST be consumed and surfaced, leaving no stale error behind.
    for cb_py_only in (False, True):
        ran_pre = []
        def _pre_fail():
            ran_pre.append(1)
            raise ValueError("prequeued_cleanup_boom")
        try:
            probe.prequeued_failing_release_then_worker_error(_pre_fail, cb_py_only)
            raise AssertionError("expected primary_worker_after_prequeued")
        except RuntimeError as exc:
            assert "primary_worker_after_prequeued" in str(exc), str(exc)
        assert ran_pre == [1]
        jt.sync_all(False)

    # 5. P1-4: Python-only callback failure (sets PyErr without throwing C++)
    #    must raise exact ValueError (NEVER CPython SystemError).
    try:
        probe.run_deferred_during_wait(lambda: (_ for _ in ()).throw(ValueError("py_only_exact")), False, True)
        raise AssertionError("expected ValueError from py-only callback")
    except ValueError as exc:
        assert "py_only_exact" in str(exc), str(exc)

    # 6. P1-3: Mixed failures preserve first-error ordering, run second callback,
    #    and do not leak exception object references.
    second_ran = []
    class _TrackedValueError(ValueError):
        pass
    exc_sentinel = _TrackedValueError("first_py_only_exc")
    exc_ref = weakref.ref(exc_sentinel)
    def _raise_sentinel():
        raise exc_sentinel
    try:
        probe.run_two_deferred(_raise_sentinel, 1, lambda: second_ran.append("cb2_after_py"), 2)
        raise AssertionError("expected first_py_only_exc")
    except ValueError as exc:
        assert exc is exc_sentinel
    assert second_ran == ["cb2_after_py"]
    del exc_sentinel, _raise_sentinel
    gc.collect()
    assert exc_ref() is None, "first_py_only_exc leaked a reference"

    # Reverse order: C++-only failure first, then Python-only failure -> first C++ error wins!
    second_ran.clear()
    try:
        probe.run_two_deferred(
            lambda: second_ran.append("cb1_cpp"), 2,
            lambda: (second_ran.append("cb2_py"), (_ for _ in ()).throw(ValueError("later_py_err"))), 1,
        )
        raise AssertionError("expected cpp_only_release_error")
    except RuntimeError as exc:
        assert "cpp_only_release_error" in str(exc), str(exc)
    assert second_ran == ["cb1_cpp", "cb2_py"]

    # 7. P0-1: Reentrant async submission from inside a deferred release callback
    #    must converge before outer async_exec_wait() returns (inflight == 0, both batches ran).
    re_order = []
    count = probe.reentrant_submit_from_release(
        lambda: re_order.append("cb1"),
        lambda: re_order.append("cb2"),
    )
    assert count == 2, f"expected 2 executed batches with inflight==0, got {count}"
    assert re_order == ["cb1", "cb2"], f"unexpected reentrant callback order: {re_order}"

    # 8. Reentrant sync_all(False) inside callback does not deadlock or double-run.
    reentrant = []
    def _reentrant_sync():
        reentrant.append(1)
        jt.sync_all(False)
    assert probe.run_deferred_during_wait(_reentrant_sync, False, False)
    assert reentrant == [1]

    # 9. P2: Graph-mutex barrier proves release queued strictly DURING wait drains immediately.
    barrier_events = []
    assert probe.run_deferred_strictly_during_wait(lambda: barrier_events.append("strict"))
    assert barrier_events == ["strict"], barrier_events

    # 10. P1-6: Discarding a superseded cleanup exception whose `__del__` submits
    #     another failing async batch MUST still converge before wait returns
    #     (primary worker error surfaces, finalizer batch ran & drained, next wait clean).
    fin_events = []
    class _FinalizerSubmittingError(ValueError):
        def __del__(self):
            fin_events.append("exc_del")
            probe.submit_failing_worker_for_finalizer(lambda: fin_events.append("fin_cb"))
    def _raise_fin_err():
        raise _FinalizerSubmittingError("superseded_py_err")
    try:
        probe.finalizer_submits_after_worker_error(
            _raise_fin_err,
            lambda: fin_events.append("submit_w2"),
            lambda: fin_events.append("w2_cb"),
        )
        raise AssertionError("expected second_worker_primary_error")
    except RuntimeError as exc:
        assert "second_worker_primary_error" in str(exc), str(exc)
    assert "exc_del" in fin_events and "w2_cb" in fin_events and "fin_cb" in fin_events, fin_events
    # Next wait must NOT see any stale `finalizer_worker_error`!
    jt.sync_all(False)

    gc.collect()
print("ASYNC_DRAIN_DETERMINISTIC_OK")
'''


END_TO_END_FUNCTION_PROGRAM = r'''
import gc
import sys
import weakref
import numpy as np
import jittor as jt


class _TrackedScaleFn(jt.Function):
    def execute(self, x):
        self.saved_payload = x.detach()
        return x * 2.0

    def grad(self, grad_out):
        return grad_out * 2.0


with jt.flag_scope(
    use_cuda=1,
    async_execution=1,
    async_min_caller_us=0,
    auto_flush_ops=4,
    async_flush_ops=4,
    backend_fallback="error",
):
    w = jt.ones((64,), dtype="float32").start_grad()
    (w * 2.0).sum().sync(True, False)
    del w
    jt.sync_all(True)

    before = jt.core.async_exec_batches()
    fn_refs = []
    x = jt.ones((1024,), dtype="float32").start_grad()
    x.sync(True, False)

    y = x
    for _ in range(12):
        fn = _TrackedScaleFn()
        fn_refs.append(weakref.ref(fn))
        y = fn(y) + 0.5
        y = y.stop_grad().start_grad()

    del x, y, fn
    jt.sync_all(True)
    batches = jt.core.async_exec_batches() - before
    if batches == 0:
        print("ASYNC_DRAIN_E2E_NO_WORKER")
        sys.exit(0)
    gc.collect()
    alive = sum(1 for r in fn_refs if r() is not None)
    assert alive == 0, f"{alive}/{len(fn_refs)} Function instances remained alive after sync_all(True)"
    assert jt.core.backend_fallback_count() == 0
print(f"ASYNC_DRAIN_E2E_OK batches={batches}")
'''


def test_async_exec_wait_drains_worker_python_releases_after_completion():
    result = run_child_script(
        DETERMINISTIC_DRAIN_PROGRAM,
        crash_isolated=True,
        without_torch_mode=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if b"ASYNC_DRAIN_NO_WORKER" in result.stdout:
        pytest.skip("requires two permitted CPUs in one cache domain")
    assert b"ASYNC_DRAIN_DETERMINISTIC_OK" in result.stdout


def test_async_exec_function_tape_releases_drained_immediately_on_sync():
    if not check_accelerator("cuda").enabled:
        pytest.skip("requires CUDA")
    result = run_child_script(
        END_TO_END_FUNCTION_PROGRAM,
        crash_isolated=True,
        without_torch_mode=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if b"ASYNC_DRAIN_E2E_NO_WORKER" in result.stdout:
        pytest.skip("requires two permitted CPUs in one cache domain")
    assert b"ASYNC_DRAIN_E2E_OK" in result.stdout
