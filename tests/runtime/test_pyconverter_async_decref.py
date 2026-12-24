"""FetchFunc, SimpleFunc, and NumpyFunc deleters must defer Py_DECREF off-GIL."""

import pytest

from _helpers.capability import check_accelerator
from _helpers.child_process import run_child_script


WORKER_DROP_PROGRAM = r'''
import gc
import threading
import jittor as jt
import jittor_utils

kind = __KIND__
probe = jittor_utils.compile_module(r"""
#include "bindings/pyjt/py_converter.h"
#include "core/numpy_func.h"
#include "ops/composite/fetch_op.h"
#include "runtime/async_exec.h"
#include <memory>

namespace jittor {
// Construct the callable via `factory`, wrap it in the target converter, drop
// the local Python reference so the C++ wrapper is the SOLE owner (refcnt==1),
// and destroy it on the async worker via `async_exec_try_submit` (never
// silently falling back to synchronous execution on the Python thread).
// @pyjt(drop_factory_on_worker)
int drop_factory_on_worker(const string& kind, PyObject* factory) {
    async_exec_wait();
    if (!async_exec_placed()) return -1;

    if (kind == "fetch") {
        std::shared_ptr<FetchFunc> h;
        {
            PyObjHolder created(PyObject_CallNoArgs(factory));
            if (!created.obj) throw std::runtime_error("factory failed");
            h = std::make_shared<FetchFunc>(from_py_object<FetchFunc>(created.obj));
        }
        return async_exec_try_submit([h = std::move(h)]() mutable { h.reset(); }) ? 1 : 0;
    }
    if (kind == "simple") {
        std::shared_ptr<SimpleFunc> h;
        {
            PyObjHolder created(PyObject_CallNoArgs(factory));
            if (!created.obj) throw std::runtime_error("factory failed");
            h = std::make_shared<SimpleFunc>(from_py_object<SimpleFunc>(created.obj));
        }
        return async_exec_try_submit([h = std::move(h)]() mutable { h.reset(); }) ? 1 : 0;
    }
    if (kind == "numpy") {
        std::shared_ptr<NumpyFunc> h;
        {
            PyObjHolder created(PyObject_CallNoArgs(factory));
            if (!created.obj) throw std::runtime_error("factory failed");
            h = std::make_shared<NumpyFunc>(from_py_object<NumpyFunc>(created.obj));
        }
        return async_exec_try_submit([h = std::move(h)]() mutable { h.reset(); }) ? 1 : 0;
    }
    throw std::runtime_error("unknown kind: " + kind);
}

// @pyjt(drop_on_python_thread)
void drop_on_python_thread(const string& kind, PyObject* obj) {
    if (kind == "fetch") {
        FetchFunc f = from_py_object<FetchFunc>(obj);
        (void)f;
    } else if (kind == "simple") {
        SimpleFunc f = from_py_object<SimpleFunc>(obj);
        (void)f;
    } else if (kind == "numpy") {
        NumpyFunc f = from_py_object<NumpyFunc>(obj);
        (void)f;
    }
}
}
""", jt.compiler.cc_flags + " " + jt.compiler.opt_flags)

main_tid = threading.get_ident()
events = []

class TrackedCallable:
    def __call__(self, *args, **kwargs):
        return None
    def __del__(self):
        events.append(threading.get_ident())

# 1. Direct Python-thread drop executes synchronously on the Python thread.
cb_sync = TrackedCallable()
probe.drop_on_python_thread(kind, cb_sync)
del cb_sync
gc.collect()
assert events == [main_tid], f"expected immediate main-thread drop, got {events}"
events.clear()

# 2. Sole-owner destruction on the async worker must defer Py_DECREF to the
#    Python thread without crashing or running __del__ off-GIL.
before = jt.core.async_exec_batches()
status = probe.drop_factory_on_worker(kind, TrackedCallable)
if status == -1:
    print("ASYNC_DECREF_NO_WORKER")
    raise SystemExit(0)
assert status == 1, "async_exec_try_submit unexpectedly rejected single-thread submission"
# First sync waits for the worker to finish and queue its deferred release;
# second sync drains any release queued during that wait (before runtime
# post-wait drain lands).
jt.sync_all(True)
jt.sync_all(True)
assert jt.core.async_exec_batches() - before == 1
assert events == [main_tid], f"callable destroyed off main thread ({main_tid}): {events}"
print(f"ASYNC_DECREF_OK:{kind}")
'''


@pytest.mark.parametrize("kind", ["fetch", "simple", "numpy"])
def test_callable_deleter_defers_py_decref_from_async_worker(kind):
    result = run_child_script(
        WORKER_DROP_PROGRAM.replace("__KIND__", repr(kind)),
        crash_isolated=True,
        without_torch_mode=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if b"ASYNC_DECREF_NO_WORKER" in result.stdout:
        pytest.skip("requires two permitted CPUs in one cache domain")
    assert f"ASYNC_DECREF_OK:{kind}".encode() in result.stdout


NUMPY_CODE_ASYNC_BATCH_PROGRAM = r'''
import gc
import threading
import jittor as jt
import jittor_utils

worker_probe = jittor_utils.compile_module(r"""
#include "runtime/async_exec.h"
namespace jittor {
// @pyjt(has_async_worker)
bool has_async_worker() { return async_exec_placed(); }
}
""", jt.compiler.cc_flags + " " + jt.compiler.opt_flags)

if not worker_probe.has_async_worker():
    print("NUMPY_ASYNC_NO_WORKER")
    raise SystemExit(0)

main_tid = threading.get_ident()
deleted_on = []

class ForwardCallback:
    def __call__(self, np_mod, data):
        x = data["inputs"][0]
        data["outputs"][0][:] = x * 2.0

    def __del__(self):
        deleted_on.append(threading.get_ident())

class BackwardCallback:
    def __call__(self, np_mod, data):
        data["outputs"][0][:] = data["dout"] * 2.0

    def __del__(self):
        deleted_on.append(threading.get_ident())

with jt.flag_scope(
    use_cuda=1,
    async_execution=1,
    async_min_caller_us=0,
    auto_flush_ops=16,
    auto_graph_replay=0,
    backend_fallback="error",
):
    w = jt.ones((64, 64), dtype="float32") / 8.0
    jt.sync_all(True)
    before = jt.core.async_exec_batches()

    for _ in range(4):
        src = jt.ones((64, 64), dtype="float32").cpu().start_grad()
        y = jt.numpy_code(
            (64, 64), "float32", [src], ForwardCallback(), [BackwardCallback()]
        )
        # Materialize numpy_code and transfer its output to CUDA first so
        # subsequent pure-CUDA training forward ops are admitted by the async
        # worker while still retaining the backward edge to NumpyCodeOp.
        cur = y.cuda()
        cur.sync()
        kept = []
        for _ in range(24):
            h = jt.tanh(cur * 0.5 + 0.25) + cur * 0.125
            kept.append(jt.matmul(h, w))
            cur = jt.matmul(h, w)
        del src, y, cur, kept
        gc.collect()
        jt.sync_all(True)
        jt.sync_all(True)

    ran = jt.core.async_exec_batches() - before
    assert ran > 0, f"expected asynchronous CUDA execution, got {ran} batches"
    assert len(deleted_on) == 8, f"expected 8 finalizers, got {len(deleted_on)}"
    assert all(tid == main_tid for tid in deleted_on), (main_tid, deleted_on)
    print("NUMPY_ASYNC_BATCH_OK", ran)
'''


def test_numpy_code_output_dropped_during_async_cuda_batch():
    if not check_accelerator("cuda").enabled:
        pytest.skip("requires CUDA")
    result = run_child_script(
        NUMPY_CODE_ASYNC_BATCH_PROGRAM,
        crash_isolated=True,
        without_torch_mode=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if b"NUMPY_ASYNC_NO_WORKER" in result.stdout:
        pytest.skip("requires two permitted CPUs in one cache domain")
    assert b"NUMPY_ASYNC_BATCH_OK" in result.stdout
