"""Unit tests for Stage-0 unified direct CUDA execution foundation
(backends/cuda/ops/fast_direct_exec.h) and 8-domain *_dispatch.cc split."""

import gc
import time
from pathlib import Path
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.dispatch import backend_op
from _helpers.child_process import run_child_script


pytestmark = pytest.mark.skipif(not jt.has_cuda, reason="requires CUDA")


@pytest.fixture(autouse=True)
def _cleanup_cuda_state():
    yield
    gc.collect()
    jt.sync_all(True)
    gc.collect()


_DIRECT_EXEC_PROBE = r"""
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include "ops/fast_direct_exec.h"
#include "runtime/cuda_fast_ops.h"
#include "core/rematerialization.h"
#include "runtime/profiler/memory_history.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "runtime/tensor_placement.h"
#include "runtime/backend_streams.h"
#include "core/grad.h"

namespace jittor {

static inline DirectExecOptions make_opts(
    bool require_contiguous, bool require_zero_offset,
    bool allow_empty, bool check_autograd
) {
    DirectExecOptions opts;
    opts.require_contiguous = require_contiguous;
    opts.require_zero_offset = require_zero_offset;
    opts.allow_empty = allow_empty;
    opts.check_autograd = check_autograd;
    return opts;
}

// @pyjt(probe_can_direct_global)
bool probe_can_direct_global() {
    return can_direct_exec_cuda_global();
}

// @pyjt(probe_can_direct_1)
bool probe_can_direct_1(
    PyObject* obj,
    bool require_contiguous = true,
    bool require_zero_offset = true,
    bool allow_empty = false,
    bool check_autograd = true
) {
    Var* v = nullptr;
    DirectExecTarget target;
    return can_direct_exec_cuda(
        obj, v, target,
        make_opts(require_contiguous, require_zero_offset, allow_empty, check_autograd));
}

// @pyjt(probe_can_direct_2)
bool probe_can_direct_2(
    PyObject* a, PyObject* b,
    bool require_contiguous = true,
    bool require_zero_offset = true,
    bool allow_empty = false,
    bool check_autograd = true
) {
    Var* va = nullptr;
    Var* vb = nullptr;
    DirectExecTarget target;
    return can_direct_exec_cuda(
        a, b, va, vb, target,
        make_opts(require_contiguous, require_zero_offset, allow_empty, check_autograd));
}

// @pyjt(probe_can_direct_3_py_and_vh)
vector<bool> probe_can_direct_3_py_and_vh(PyObject* a, PyObject* b, PyObject* c) {
    Var* va = nullptr;
    Var* vb = nullptr;
    Var* vc = nullptr;
    DirectExecTarget t_py;
    bool ok_py = can_direct_exec_cuda(a, b, c, va, vb, vc, t_py);

    PyObject* arr[3] = {a, b, c};
    Var* vs[3] = {};
    DirectExecTarget t_n;
    bool ok_n = can_direct_exec_cuda(arr, 3, vs, t_n);

    bool ok_vh = false;
    bool ok_vh_n = false;
    if (PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
            && PyObject_TypeCheck(b, &PyjtVarHolder.ht_type)
            && PyObject_TypeCheck(c, &PyjtVarHolder.ht_type)) {
        VarHolder* vha = GET_RAW_PTR(VarHolder, a);
        VarHolder* vhb = GET_RAW_PTR(VarHolder, b);
        VarHolder* vhc = GET_RAW_PTR(VarHolder, c);
        DirectExecTarget t_vh;
        ok_vh = can_direct_exec_cuda(vha, vhb, vhc, va, vb, vc, t_vh);
        VarHolder* vhs[3] = {vha, vhb, vhc};
        DirectExecTarget t_vh_n;
        ok_vh_n = can_direct_exec_cuda(vhs, 3, vs, t_vh_n);
    }
    return {ok_py, ok_n, ok_vh, ok_vh_n};
}

// @pyjt(probe_can_direct_in_host_scope)
bool probe_can_direct_in_host_scope(PyObject* obj) {
    HostExecutionScope host_scope;
    Var* v = nullptr;
    DirectExecTarget target;
    return can_direct_exec_cuda(obj, v, target);
}

// @pyjt(probe_can_direct_in_remat_scope)
bool probe_can_direct_in_remat_scope(PyObject* obj) {
    RematerializationLease lease(false);
    Var* v = nullptr;
    DirectExecTarget target;
    return can_direct_exec_cuda(obj, v, target);
}

// @pyjt(probe_can_direct_in_op_stack_capture)
bool probe_can_direct_in_op_stack_capture(PyObject* obj) {
    capture_op_stacks.fetch_or(1 << 10, std::memory_order_release);
    bool ok = false;
    try {
        Var* v = nullptr;
        DirectExecTarget target;
        ok = can_direct_exec_cuda(obj, v, target);
    } catch (...) {
        capture_op_stacks.fetch_and(~(1 << 10), std::memory_order_release);
        throw;
    }
    capture_op_stacks.fetch_and(~(1 << 10), std::memory_order_release);
    return ok;
}

// @pyjt(probe_can_direct_in_cpu_placement_scope)
bool probe_can_direct_in_cpu_placement_scope(PyObject* obj) {
    TensorPlacementScope scope(TensorPlacement(Device{BackendId::Cpu, -1}));
    Var* v = nullptr;
    DirectExecTarget target;
    return can_direct_exec_cuda(obj, v, target);
}

// @pyjt(probe_can_direct_sequence)
bool probe_can_direct_sequence(PyObject* seq) {
    vector<Var*> vars;
    DirectExecTarget target;
    return can_direct_exec_cuda_sequence(seq, vars, target) && !vars.empty();
}

// @pyjt(probe_can_direct_with_fetch_flag)
bool probe_can_direct_with_fetch_flag(VarHolder* vh) {
    VarPtr pin(vh->var);
    struct Guard {
        Var* v; bool prev;
        ~Guard() { v->flags.set(NodeFlags::_fetch, prev ? 1 : 0); }
    } guard{pin.ptr, pin->flags.get(NodeFlags::_fetch) != 0};
    pin->flags.set(NodeFlags::_fetch, 1);
    Var* out_v = nullptr;
    DirectExecTarget target;
    return can_direct_exec_cuda(vh, out_v, target);
}

// @pyjt(probe_can_direct_with_borrowed_storage)
bool probe_can_direct_with_borrowed_storage(VarHolder* vh) {
    VarPtr pin(vh->var);
    struct Guard {
        Var* v; bool prev;
        ~Guard() { v->borrowed_storage = prev; }
    } guard{pin.ptr, pin->borrowed_storage};
    pin->borrowed_storage = true;
    Var* out_v = nullptr;
    DirectExecTarget target;
    return can_direct_exec_cuda(vh, out_v, target);
}

// @pyjt(probe_can_direct_with_capture_owner)
bool probe_can_direct_with_capture_owner(VarHolder* vh) {
    VarPtr pin(vh->var);
    struct Guard {
        Var* v; uint16_t prev;
        ~Guard() { v->capture_owners = prev; }
    } guard{pin.ptr, pin->capture_owners};
    pin->capture_owners = static_cast<uint16_t>(guard.prev + 1);
    Var* out_v = nullptr;
    DirectExecTarget target;
    return can_direct_exec_cuda(vh, out_v, target);
}

// @pyjt(probe_can_direct_with_first_order_only)
bool probe_can_direct_with_first_order_only(VarHolder* vh) {
    VarPtr pin(vh->var);
    struct Guard {
        Var* v; bool prev;
        ~Guard() { v->set_flag(VarFlags::_first_order_only, prev ? 1 : 0); }
    } guard{pin.ptr, pin->flag(VarFlags::_first_order_only) != 0};
    pin->set_flag(VarFlags::_first_order_only, 1);
    Var* out_v = nullptr;
    DirectExecTarget target;
    return can_direct_exec_cuda(vh, out_v, target);
}

// @pyjt(probe_can_direct_with_stale_alias)
bool probe_can_direct_with_stale_alias(VarHolder* vh) {
    VarPtr pin(vh->var);
    struct Guard {
        Var* v; std::shared_ptr<AutogradAliasState> prev;
        ~Guard() { v->autograd_alias = prev; }
    } guard{pin.ptr, pin->autograd_alias};
    auto src = std::make_shared<AutogradAliasState>();
    src->own_requires_grad = true;
    auto alias = std::make_shared<AutogradAliasState>();
    alias->source = src;
    alias->created_without_grad = true;
    alias->creation_version = 0;
    alias->bump_version();
    pin->autograd_alias = alias;
    Var* out_v = nullptr;
    DirectExecTarget target;
    return can_direct_exec_cuda(vh, out_v, target);
}

// @pyjt(probe_scope_declines_same_thread_and_other_thread)
vector<bool> probe_scope_declines_same_thread_and_other_thread(PyObject* obj, int dev_id) {
    DirectExecTarget target;
    target.dev_id = dev_id;
    target.placement = TensorPlacement(Device{BackendId::Cuda, dev_id});

    bool same_thread_declined = false;
    {
        TryExecutorEntryScope outer;
        if (outer.owns) {
            DirectExecCudaScope inner(target);
            same_thread_declined = !inner.ready();
        }
    }

    // Real cross-thread executor contention + stream-handoff update:
    // native thread holds TryExecutorEntryScope and exercises full eligibility
    // + run_direct_cuda_single on caller thread without unlocked handoff reads.
    std::atomic<bool> holder_acquired{false};
    std::atomic<bool> release_holder{false};
    std::thread holder([&]() {
        TryExecutorEntryScope lock;
        holder_acquired.store(lock.owns, std::memory_order_release);
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!release_holder.load(std::memory_order_acquire)
                && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!holder_acquired.load(std::memory_order_acquire)
            && std::chrono::steady_clock::now() < wait_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    bool cross_thread_declined = false;
    if (holder_acquired.load(std::memory_order_acquire)) {
        Var* xv = nullptr;
        DirectExecTarget t_chk;
        bool elig = can_direct_exec_cuda(obj, xv, t_chk);
        if (elig) {
            PyObject* res = run_direct_cuda_single(
                t_chk, xv->shape, xv->dtype(),
                [](Var*, DirectExecCudaScope&) -> bool { return true; });
            cross_thread_declined = (res == nullptr);
            Py_XDECREF(res);
        } else {
            cross_thread_declined = true;
        }
    }
    release_holder.store(true, std::memory_order_release);
    holder.join();
    return {same_thread_declined, cross_thread_declined};
}

// Deterministic real-worker deferred Python release queueing (mirrors
// tests/runtime/test_async_release_roots.py) WITHOUT draining the callback.
// @pyjt(probe_queue_worker_deferred_release)
bool probe_queue_worker_deferred_release(PyObject* callback) {
    async_exec_wait();
    if (!async_exec_placed()) return false;
    std::mutex mu;
    std::condition_variable cv;
    bool queued = false;
    Py_INCREF(callback);
    async_exec_submit([&]() {
        async_exec_defer_python_release([callback]() {
            PyObjHolder result(PyObject_CallObject(callback, nullptr));
            Py_DECREF(callback);
            if (!result.obj) throw std::runtime_error("deferred direct-exec test callback failed");
        });
        std::lock_guard<std::mutex> lk(mu);
        queued = true;
        cv.notify_one();
    });
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&]() { return queued; });
    return true;
}

// @pyjt(probe_async_inflight)
int probe_async_inflight() {
    return async_exec_inflight.load(std::memory_order_acquire);
}

// Predicate-only synthetic flag check (real worker handover tested separately below).
// @pyjt(probe_can_direct_with_async_inflight_predicate)
bool probe_can_direct_with_async_inflight_predicate(PyObject* obj) {
    int prev = async_exec_inflight.exchange(1, std::memory_order_acq_rel);
    bool ok = false;
    try {
        Var* v = nullptr;
        DirectExecTarget target;
        ok = can_direct_exec_cuda(obj, v, target);
    } catch (...) {
        async_exec_inflight.store(prev, std::memory_order_release);
        throw;
    }
    async_exec_inflight.store(prev, std::memory_order_release);
    return ok;
}

// @pyjt(probe_primary_ctx_fail_closed)
bool probe_primary_ctx_fail_closed(int dev_id) {
    DirectExecTarget target;
    target.dev_id = dev_id;
    target.placement = TensorPlacement(Device{BackendId::Cuda, dev_id});
    bool threw = false;
    cuda_test_set_primary_ctx_fail_mode(1);
    try {
        DirectExecCudaScope scope(target);
        (void)scope.ready();
    } catch (const std::exception&) {
        threw = true;
    }
    cuda_test_set_primary_ctx_fail_mode(0);
    return threw;
}

// @pyjt(probe_alloc_overflow_throws)
bool probe_alloc_overflow_throws(int dev_id, vector<int64> dims) {
    DirectExecTarget target;
    target.dev_id = dev_id;
    target.placement = TensorPlacement(Device{BackendId::Cuda, dev_id});
    NanoVector shape(dims);
    DirectExecCudaScope scope(target);
    if (!scope.ready()) return false;
    try {
        VarPtr vp = scope.alloc_var(shape, ns_float32);
        (void)vp;
        return false;
    } catch (const std::exception&) {
        return !scope.launched();
    }
}

// @pyjt(probe_direct_unary)
PyObject* probe_direct_unary(
    PyObject* obj, int op_code,
    bool allow_empty = false, bool is_scalar = false, bool preserve_frontend = false
) {
    PyObject* args_arr[1] = {obj};
    PyTensorFrontendScope frontend_scope(
        nullptr, args_arr, 1, preserve_frontend);
    DirectExecOptions opts;
    opts.allow_empty = allow_empty;
    Var* x = nullptr;
    DirectExecTarget target;
    if (!can_direct_exec_cuda(obj, x, target, opts)) {
        Py_RETURN_NONE;
    }
    PyObject* res = run_direct_cuda_single(
        target, x->shape, x->dtype(),
        [x, op_code](Var* out, DirectExecCudaScope& scope) -> bool {
#if defined(IS_CUDA) && !defined(IS_COREX)
            if (x->num == 0) return true; // empty no-op: do NOT arm_launch()
            if (x->dtype() == ns_float32) {
                scope.arm_launch();
                cuda_fast_unary_f32(
                    static_cast<FastUnaryOp>(op_code),
                    static_cast<const float*>(x->mem_ptr),
                    static_cast<float*>(out->mem_ptr),
                    x->num, 0.0f, 0.0f, 0);
                return true;
            }
            if (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16) {
                scope.arm_launch();
                cuda_fast_unary_16f(
                    static_cast<FastUnaryOp>(op_code),
                    x->mem_ptr, out->mem_ptr,
                    x->num, 0.0f, 0.0f, 0,
                    x->dtype() == ns_bfloat16 ? 1 : 0);
                return true;
            }
#endif
            return false;
        },
        is_scalar);
    if (res) return res;
    Py_RETURN_NONE;
}

// @pyjt(probe_empty_or_decline_not_armed)
vector<bool> probe_empty_or_decline_not_armed(PyObject* empty_obj, PyObject* normal_obj) {
    bool empty_not_armed = false;
    {
        DirectExecOptions opts;
        opts.allow_empty = true;
        Var* x = nullptr;
        DirectExecTarget target;
        if (can_direct_exec_cuda(empty_obj, x, target, opts)) {
            DirectExecCudaScope scope(target);
            if (scope.ready()) {
                VarPtr out = scope.alloc_var(x->shape, x->dtype());
                empty_not_armed = !scope.launched();
                scope.complete();
            }
        }
    }
    bool decline_not_armed = false;
    {
        Var* x = nullptr;
        DirectExecTarget target;
        if (can_direct_exec_cuda(normal_obj, x, target)) {
            DirectExecCudaScope scope(target);
            if (scope.ready()) {
                VarPtr out = scope.alloc_var(x->shape, x->dtype());
                // Decline before kernel enqueue -> launched() remains false.
                decline_not_armed = !scope.launched();
            }
        }
    }
    return {empty_not_armed, decline_not_armed};
}

// @pyjt(probe_direct_binary_add)
PyObject* probe_direct_binary_add(PyObject* a_obj, PyObject* b_obj) {
    Var* a = nullptr;
    Var* b = nullptr;
    DirectExecTarget target;
    if (!can_direct_exec_cuda(a_obj, b_obj, a, b, target)) {
        Py_RETURN_NONE;
    }
    if (a->shape != b->shape || a->dtype() != b->dtype()) {
        Py_RETURN_NONE;
    }
    PyObject* res = run_direct_cuda_single(
        target, a->shape, a->dtype(),
        [a, b](Var* out, DirectExecCudaScope& scope) -> bool {
#if defined(IS_CUDA) && !defined(IS_COREX)
            if (a->dtype() == ns_float32) {
                scope.arm_launch();
                cuda_fast_binary_f32(
                    FastBinaryOp::Add,
                    static_cast<const float*>(a->mem_ptr),
                    static_cast<const float*>(b->mem_ptr),
                    static_cast<float*>(out->mem_ptr),
                    a->num);
                return true;
            }
            if (a->dtype() == ns_float16 || a->dtype() == ns_bfloat16) {
                scope.arm_launch();
                cuda_fast_binary_16f(
                    FastBinaryOp::Add,
                    a->mem_ptr, b->mem_ptr, out->mem_ptr,
                    a->num, a->dtype() == ns_bfloat16 ? 1 : 0);
                return true;
            }
#endif
            return false;
        });
    if (res) return res;
    Py_RETURN_NONE;
}

// @pyjt(probe_direct_multi_unary)
PyObject* probe_direct_multi_unary(
    PyObject* obj, int mode, bool preserve_frontend = false
) {
    // mode: 0 = succeed, 1 = decline before launch, 2 = throw AFTER first kernel launch
    PyObject* args_arr[1] = {obj};
    PyTensorFrontendScope frontend_scope(
        nullptr, args_arr, 1, preserve_frontend);
    Var* x = nullptr;
    DirectExecTarget target;
    if (!can_direct_exec_cuda(obj, x, target)) {
        Py_RETURN_NONE;
    }
    if (x->dtype() != ns_float32) {
        Py_RETURN_NONE;
    }
    NanoVector shapes[2] = {x->shape, x->shape};
    NanoString dtypes[2] = {ns_float32, ns_float32};
    PyObject* res = run_direct_cuda_multi(
        target, 2, shapes, dtypes,
        [x, mode](vector<VarPtr>& outs, DirectExecCudaScope& scope) -> bool {
            if (mode == 1) return false;
#if defined(IS_CUDA) && !defined(IS_COREX)
            scope.arm_launch();
            cuda_fast_unary_f32(
                FastUnaryOp::Relu,
                static_cast<const float*>(x->mem_ptr),
                static_cast<float*>(outs[0]->mem_ptr),
                x->num, 0.0f, 0.0f, 0);
            if (mode == 2) {
                throw std::runtime_error("simulated partial multi-launch failure");
            }
            cuda_fast_unary_f32(
                FastUnaryOp::Neg,
                static_cast<const float*>(x->mem_ptr),
                static_cast<float*>(outs[1]->mem_ptr),
                x->num, 0.0f, 0.0f, 0);
            return true;
#else
            return false;
#endif
        });
    if (res) return res;
    Py_RETURN_NONE;
}

// @pyjt(probe_direct_decline_or_throw)
PyObject* probe_direct_decline_or_throw(PyObject* obj, bool do_throw) {
    Var* x = nullptr;
    DirectExecTarget target;
    if (!can_direct_exec_cuda(obj, x, target)) {
        Py_RETURN_NONE;
    }
    PyObject* res = run_direct_cuda_single(
        target, x->shape, x->dtype(),
        [do_throw](Var*, DirectExecCudaScope&) -> bool {
            if (do_throw) {
                throw std::runtime_error("simulated direct launcher failure");
            }
            return false;
        });
    if (res) return res;
    Py_RETURN_NONE;
}

// @pyjt(probe_is_contiguous)
bool probe_is_contiguous(VarHolder* vh) {
    return vh && vh->var && vh->var->is_contiguous();
}

// @pyjt(probe_storage_offset_bytes)
int64 probe_storage_offset_bytes(VarHolder* vh) {
    return (vh && vh->var) ? static_cast<int64>(vh->var->storage_offset_bytes) : -1;
}

// @pyjt(probe_var_placement_explicit)
bool probe_var_placement_explicit(VarHolder* vh) {
    return vh && vh->var && vh->var->placement.explicit_backend;
}

// @pyjt(probe_counters)
vector<int64> probe_counters() {
    return {
        Var::number_of_lived_vars.load(std::memory_order_relaxed),
        Op::number_of_lived_ops.load(std::memory_order_relaxed),
        Op::number_of_created_ops.load(std::memory_order_relaxed),
    };
}

} // namespace jittor
"""


_CACHED_PROBE = None


def _probe():
    global _CACHED_PROBE
    if _CACHED_PROBE is None:
        import jittor_utils
        _CACHED_PROBE = jittor_utils.compile_module(_DIRECT_EXEC_PROBE, jt.compiler.cc_flags)
    return _CACHED_PROBE


def _cuda_var(arr, grad=False):
    v = jt.array(arr)
    if arr.dtype.kind == "f":
        v = v + 0.0
    else:
        v = v + 0
    v = v.start_grad() if grad else v.stop_grad()
    v.sync(device_sync=True)
    return v


def test_direct_exec_happy_path_dtypes_multi_empty_scalar_and_zero_created_ops():
    probe = _probe()
    rng = np.random.RandomState(123)
    x_np = rng.randn(16, 64).astype(np.float32)
    y_np = rng.randn(16, 64).astype(np.float32)

    with jt.flag_scope(use_cuda=1):
        # 1. FP32, FP16, BF16 single-output unary + 0 CREATED ops (catches transient ops!)
        for dt_name, atol in [("float32", 1e-6), ("float16", 1e-2), ("bfloat16", 2e-2)]:
            x = _cuda_var(x_np, grad=False).cast(dt_name).stop_grad()
            x.sync(device_sync=True)
            gc.collect()
            jt.sync_all(True)
            expected_dev = x.device_id
            assert probe.probe_can_direct_1(x)
            _, live_ops_before, created_ops_before = probe.probe_counters()
            out = probe.probe_direct_unary(x, 16)  # Relu
            _, live_ops_after, created_ops_after = probe.probe_counters()
            assert out is not None
            assert live_ops_after == live_ops_before
            assert created_ops_after == created_ops_before, (
                f"direct exec must create 0 Op nodes, created {created_ops_after - created_ops_before}"
            )
            assert out.is_finished
            assert out.location() == "device"
            assert out.device_id == expected_dev
            assert out.dtype == dt_name
            # Stream ordering with subsequent normal Jittor CUDA op
            chained = out + 1.0
            got = chained.float32().numpy()
            ref = np.maximum(x.float32().numpy(), 0.0) + 1.0
            np.testing.assert_allclose(got, ref, rtol=atol, atol=atol)
            del chained, out, x

        # 2. Two-input, three-input (PyObject* & VarHolder*), and N-input validation
        a = _cuda_var(x_np, grad=False)
        b = _cuda_var(y_np, grad=False)
        c = _cuda_var(x_np * 0.5, grad=False)
        assert probe.probe_can_direct_2(a, b)
        assert probe.probe_can_direct_3_py_and_vh(a, b, c) == [True, True, True, True]
        assert probe.probe_can_direct_sequence([a, b, c])
        assert probe.probe_can_direct_sequence((a, b))
        assert not probe.probe_can_direct_sequence([])
        z = probe.probe_direct_binary_add(a, b)
        assert z is not None and z.is_finished and z.location() == "device"
        assert z.device_id == a.device_id
        np.testing.assert_allclose(z.numpy(), x_np + y_np, rtol=1e-6, atol=1e-6)

        # 3. Multi-output direct exec (Relu + Neg)
        outs = probe.probe_direct_multi_unary(a, 0)
        assert isinstance(outs, tuple) and len(outs) == 2
        np.testing.assert_allclose(outs[0].numpy(), np.maximum(x_np, 0.0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(outs[1].numpy(), -x_np, rtol=1e-6, atol=1e-6)

        # 4. Empty tensor (allow_empty=False rejects; allow_empty=True succeeds without arming launch)
        empty = jt.zeros((0, 8), dtype="float32").stop_grad()
        empty.sync(device_sync=True)
        assert not probe.probe_can_direct_1(empty, True, True, False, True)
        assert probe.probe_can_direct_1(empty, True, True, True, True)
        assert probe.probe_empty_or_decline_not_armed(empty, a) == [True, True]
        empty_out = probe.probe_direct_unary(empty, 16, True, False, False)
        assert empty_out is not None
        assert tuple(empty_out.shape) == (0, 8)
        assert empty_out.is_finished
        assert empty_out.numpy().shape == (0, 8)

        # 5. Scalar 0-D tensor
        sc = (jt.array(np.array(-3.5, dtype=np.float32)) + 0.0).stop_grad()
        sc.sync(device_sync=True)
        sc_out = probe.probe_direct_unary(sc, 10, False, True, False)  # Neg
        assert sc_out is not None and sc_out.is_finished
        np.testing.assert_allclose(sc_out.numpy(), np.array(3.5, dtype=np.float32), atol=1e-6)

        # 6. Steady-state real CUDA VRAM & reserved-byte stability (+0 B across 200 calls)
        dev = a.device_id
        warm = probe.probe_direct_unary(a, 16)
        del warm
        gc.collect()
        jt.sync_all(True)
        used_before = int(jt.core.device_memory_used(dev))
        reserved_before = int(jt.core.device_memory_reserved(dev))
        vars_before, live_ops_before, created_ops_before = probe.probe_counters()
        for _ in range(200):
            tmp = probe.probe_direct_unary(a, 16)
            assert tmp is not None
            del tmp
        gc.collect()
        jt.sync_all(True)
        used_after = int(jt.core.device_memory_used(dev))
        reserved_after = int(jt.core.device_memory_reserved(dev))
        vars_after, live_ops_after, created_ops_after = probe.probe_counters()
        assert used_after == used_before, f"VRAM used leaked: {used_before} -> {used_after}"
        assert reserved_after == reserved_before, (
            f"VRAM reserved grew in steady state: {reserved_before} -> {reserved_after}"
        )
        assert vars_after == vars_before
        assert live_ops_after == live_ops_before
        assert created_ops_after == created_ops_before


def test_direct_exec_placement_and_autograd_policy_parity():
    probe = _probe()
    x_np = np.arange(32, dtype=np.float32).reshape(4, 8)

    with jt.flag_scope(use_cuda=1):
        # 1. Native FollowRuntime placement is preserved (not stamped explicit CUDA!)
        x_implicit = _cuda_var(x_np, grad=False)
        assert not probe.probe_var_placement_explicit(x_implicit)
        out_implicit = probe.probe_direct_unary(x_implicit, 16)
        assert out_implicit is not None
        assert not probe.probe_var_placement_explicit(out_implicit), (
            "native FollowRuntime direct output must not acquire explicit CUDA placement"
        )

        # Explicit .to("cuda:0") input preserves explicit CUDA placement
        x_explicit = jt.array(x_np).to("cuda:0").stop_grad()
        x_explicit.sync(device_sync=True)
        assert probe.probe_var_placement_explicit(x_explicit)
        out_explicit = probe.probe_direct_unary(x_explicit, 16)
        assert out_explicit is not None
        assert probe.probe_var_placement_explicit(out_explicit)

        # Conflicting TensorPlacementScope(Cpu) rejects direct exec
        assert not probe.probe_can_direct_in_cpu_placement_scope(x_implicit)

        # Active meta construction rejects direct exec
        prev_meta = jt.core._set_meta_construction(True)
        try:
            assert not probe.probe_can_direct_global()
            assert not probe.probe_can_direct_1(x_implicit)
        finally:
            jt.core._set_meta_construction(prev_meta)
        assert probe.probe_can_direct_1(x_implicit)

        # 2. Native vs Torch autograd policy parity:
        # Permanent stop_grad under native policy: accepted, float output matches graph is_stop_grad()==False
        out_native = probe.probe_direct_unary(x_implicit, 16)
        assert out_native is not None
        assert not out_native.is_stop_grad()

        # Under no_grad: output is always stop_grad
        with jt.no_grad():
            out_ng = probe.probe_direct_unary(x_implicit, 16)
            assert out_ng is not None and out_ng.is_stop_grad()

        # Reversible requires_grad_(False) under native policy: MUST decline so graph retains flag
        x_rev = _cuda_var(x_np, grad=True)
        x_rev.requires_grad = False
        assert not probe.probe_can_direct_1(x_rev)

        # Under Torch autograd policy (stop_outputs_when_inputs_stopped=True):
        # both permanent stop_grad and reversible requires_grad_(False) are accepted and produce stop_grad outputs!
        jt.core._set_autograd_policy(True, False)
        try:
            assert probe.probe_can_direct_1(x_rev)
            out_torch_rev = probe.probe_direct_unary(x_rev, 16)
            assert out_torch_rev is not None and out_torch_rev.is_stop_grad()
            out_torch_stop = probe.probe_direct_unary(x_implicit, 16)
            assert out_torch_stop is not None and out_torch_stop.is_stop_grad()
        finally:
            jt.core._set_autograd_policy(False, False)

        # First-order-only and stale autograd alias inputs are always rejected
        assert not probe.probe_can_direct_with_first_order_only(x_implicit)
        assert not probe.probe_can_direct_with_stale_alias(x_implicit)

    # After switching use_cuda=0 (with no_grad isolating placement from native autograd),
    # native FollowRuntime direct output is NOT stuck on explicit CUDA while explicit output stays CUDA.
    with jt.flag_scope(use_cuda=0), jt.no_grad():
        assert not probe.probe_can_direct_1(out_implicit)
        assert probe.probe_can_direct_1(out_explicit)
        out_exp2 = probe.probe_direct_unary(out_explicit, 16)
        assert out_exp2 is not None and out_exp2.location() == "device"
        jt.sync_all(True)
        np.testing.assert_allclose(out_exp2.numpy(), np.maximum(x_np, 0.0), atol=1e-6)


def test_direct_exec_safety_rejections_and_concurrency():
    probe = _probe()
    x_np = np.arange(64, dtype=np.float32).reshape(8, 8)

    with jt.flag_scope(use_cuda=1):
        x_nograd = _cuda_var(x_np, grad=False)
        x_grad = _cuda_var(x_np, grad=True)
        dev = x_nograd.device_id

        # Autograd enabled vs no_grad
        assert probe.probe_can_direct_1(x_nograd)
        assert not probe.probe_can_direct_1(x_grad)
        with jt.no_grad():
            assert probe.probe_can_direct_1(x_grad)

        # Lazy / unmaterialized input
        lazy = (x_nograd + 1.0).stop_grad()
        assert not lazy.is_finished
        assert not probe.probe_can_direct_1(lazy)

        # Non-contiguous view vs require_contiguous=False (under no_grad to isolate layout from native autograd)
        transposed = x_nograd.transpose(1, 0)
        transposed.sync(device_sync=True)
        assert not probe.probe_is_contiguous(transposed)
        with jt.no_grad():
            assert not probe.probe_can_direct_1(transposed, True, True, False, True)
            assert probe.probe_can_direct_1(transposed, False, True, False, True)

        # Non-zero storage offset slice vs require_zero_offset=False
        sliced = x_nograd[1:]
        sliced.sync(device_sync=True)
        assert probe.probe_is_contiguous(sliced)
        assert probe.probe_storage_offset_bytes(sliced) > 0
        with jt.no_grad():
            assert not probe.probe_can_direct_1(sliced, True, True, False, True)
            assert probe.probe_can_direct_1(sliced, True, False, False, True)

        # Explicit CPU placement under use_cuda=1
        cpu_var = jt.array(x_np).to("cpu").stop_grad()
        cpu_var.sync(device_sync=True)
        assert not probe.probe_can_direct_1(cpu_var)

        # Global runtime flags
        for flag_kw in (
            {"keep_graph": 1},
            {"keep_graph": 2},
            {"profiler_enable": 1},
            {"profile_memory_enable": 1},
            {"trace_py_var": 1},
            {"check_graph": 1},
            {"log_v": 1},
        ):
            with jt.flag_scope(**flag_kw):
                assert not probe.probe_can_direct_global()
                assert not probe.probe_can_direct_1(x_nograd)

        # C++ scopes / per-var provenance / cross-thread mutex contention / async inflight / primary-ctx failure
        assert not probe.probe_can_direct_in_host_scope(x_nograd)
        assert not probe.probe_can_direct_in_remat_scope(x_nograd)
        assert not probe.probe_can_direct_in_op_stack_capture(x_nograd)
        assert not probe.probe_can_direct_with_fetch_flag(x_nograd)
        assert not probe.probe_can_direct_with_borrowed_storage(x_nograd)
        assert not probe.probe_can_direct_with_capture_owner(x_nograd)
        assert not probe.probe_can_direct_with_async_inflight_predicate(x_nograd)
        assert probe.probe_scope_declines_same_thread_and_other_thread(x_nograd, dev) == [True, True]
        assert probe.probe_primary_ctx_fail_closed(dev)

        # Overflow shape throws cleanly before allocator entry with 0 leak
        used_before = int(jt.core.device_memory_used(dev))
        vars_before = probe.probe_counters()[0]
        assert probe.probe_alloc_overflow_throws(dev, [2147483648, 2147483648])
        assert probe.probe_alloc_overflow_throws(dev, [1 << 31, 1 << 31, 4])
        assert int(jt.core.device_memory_used(dev)) == used_before
        assert probe.probe_counters()[0] == vars_before

        # State capture (step capture)
        jt.core._state_capture_begin()
        try:
            assert not probe.probe_can_direct_global()
            assert not probe.probe_can_direct_1(x_nograd)
        finally:
            jt.core._state_capture_end()
        assert probe.probe_can_direct_1(x_nograd)

        # CUDA graph capture
        if jt.graph_capture_supported():
            began = jt.graph_capture_begin()
            if began:
                try:
                    assert not probe.probe_can_direct_global()
                    assert not probe.probe_can_direct_1(x_nograd)
                finally:
                    handle = jt.graph_capture_end()
                    if handle:
                        jt.graph_release(handle)
                assert probe.probe_can_direct_1(x_nograd)

        # Tensor grad_hook rejection (even under no_grad!)
        x_hook = _cuda_var(x_np, grad=True)
        x_hook._set_grad_hook(lambda g: g)
        try:
            with jt.no_grad():
                assert not probe.probe_can_direct_1(x_hook)
        finally:
            x_hook._clear_grad_hook()
        with jt.no_grad():
            assert probe.probe_can_direct_1(x_hook)


def test_direct_exec_wrapper_security_reentrancy_and_torch_frontend():
    probe = _probe()
    x_np = np.arange(16, dtype=np.float32).reshape(4, 4)

    class _CustomSub(jt.Var):
        pass

    class _TorchDispatchSub(jt.Var):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            return None

    class _JtOpDispatchSub(jt.Var):
        def _jt_op_dispatch(self, op_name, *args, **kwargs):
            return None

    with jt.flag_scope(use_cuda=1):
        # 1. Exact native jt.Var instance-dict markers MUST be checked (P1-5)
        native = _cuda_var(x_np, grad=False)
        assert probe.probe_can_direct_1(native)
        for attr, val in (
            ("_torch_wrapper_meta", {"tag": 1}),
            ("_jittor_torch_force_cpu", True),
            ("_torch_data_owner", object()),
            ("_torch_0d", True),
            ("__torch_function__", lambda *a, **k: None),
        ):
            setattr(native, attr, val)
            assert not probe.probe_can_direct_1(native), f"native Var with {attr} must decline"
            delattr(native, attr)
            assert probe.probe_can_direct_1(native)

        # 2. Adversarial P0-1 two-input reentrancy test:
        #    Operand 2 carries a malicious _torch_object_state whose property would
        #    rebind operand 1 via assign() if PyObject_GetAttr were ever called.
        a = _cuda_var(x_np, grad=False)
        b = _cuda_var(x_np + 1.0, grad=False)
        callback_calls = [0]

        class _MaliciousState:
            @property
            def data_owner(self):
                callback_calls[0] += 1
                a.assign(_cuda_var(np.zeros_like(x_np), grad=False))
                return None

            @property
            def force_cpu(self):
                callback_calls[0] += 1
                return False

            @property
            def scalar_marker(self):
                callback_calls[0] += 1
                return False

        b._torch_object_state = _MaliciousState()
        try:
            assert not probe.probe_can_direct_2(a, b)
            assert callback_calls[0] == 0, (
                f"wrapper inspection must never invoke user Python, called {callback_calls[0]}x"
            )
        finally:
            del b._torch_object_state
        assert probe.probe_can_direct_2(a, b)

        # 2b. Adversarial P1-3 non-Unicode dict key with hash collision on _torch_data_owner:
        #     PyDict_Next inspection must reject non-exact-Unicode keys with ZERO __eq__ calls!
        eq_calls = [0]

        class _HashCollidingKey:
            def __hash__(self):
                return hash("_torch_data_owner")

            def __eq__(self, other):
                eq_calls[0] += 1
                a.assign(_cuda_var(np.zeros_like(x_np), grad=False))
                return False

        bad_key = _HashCollidingKey()
        b.__dict__[bad_key] = 1
        try:
            assert not probe.probe_can_direct_2(a, b)
            assert eq_calls[0] == 0, f"non-Unicode dict key __eq__ must never execute, called {eq_calls[0]}x"
        finally:
            b.__dict__.pop(bad_key, None)
        assert probe.probe_can_direct_2(a, b)

        # 3. Non-canonical user subclasses rejected
        for cls in (_CustomSub, _TorchDispatchSub, _JtOpDispatchSub):
            sub = cls(native)
            sub.sync(device_sync=True)
            assert not probe.probe_can_direct_1(sub)

    # 4. Real Torch frontend single-output & multi-output type preservation
    #    (run via _helpers.child_process.run_child_script with JITTOR_TORCH_SHIM=1)
    test_dir = str(Path(__file__).resolve().parent)
    code = f"""
import sys, numpy as np, torch, jittor as jt
sys.path.insert(0, {test_dir!r})
from test_fast_direct_exec_cuda import _probe
probe = _probe()
x = torch.tensor(np.arange(-8, 8, dtype=np.float32).reshape(4, 4), device="cuda")
x.sync(device_sync=True)
with torch.no_grad():
    assert probe.probe_can_direct_1(x)
    y = probe.probe_direct_unary(x, 16, False, False, True)
    assert type(y) is torch.Tensor, f"expected torch.Tensor, got {{type(y)}}"
    np.testing.assert_allclose(y.cpu().numpy(), np.maximum(x.cpu().numpy(), 0.0), atol=1e-6)
    outs = probe.probe_direct_multi_unary(x, 0, True)
    assert isinstance(outs, tuple) and len(outs) == 2
    assert type(outs[0]) is torch.Tensor and type(outs[1]) is torch.Tensor
    np.testing.assert_allclose(outs[0].cpu().numpy(), np.maximum(x.cpu().numpy(), 0.0), atol=1e-6)
    np.testing.assert_allclose(outs[1].cpu().numpy(), -x.cpu().numpy(), atol=1e-6)
print("TORCH_FRONTEND_DIRECT_OK")
"""
    proc = run_child_script(
        code,
        env={"JITTOR_TORCH_SHIM": "1"},
        text=True,
        timeout=120,
        name="direct_exec_torch_frontend",
    )
    assert proc.returncode == 0, f"Torch frontend subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "TORCH_FRONTEND_DIRECT_OK" in proc.stdout


def test_direct_exec_decline_and_partial_launch_error_cleanup_zero_leak():
    probe = _probe()
    x_np = np.random.RandomState(7).randn(64, 64).astype(np.float32)

    with jt.flag_scope(use_cuda=1):
        x = _cuda_var(x_np, grad=False)
        dev = x.device_id
        # Warm SFRL pool so pool bytes stabilize
        warm = probe.probe_direct_unary(x, 16)
        del warm
        gc.collect()
        jt.sync_all(True)

        used_before = int(jt.core.device_memory_used(dev))
        vars_before, live_ops_before, _ = probe.probe_counters()

        # 1. Single-output decline (0 Var / 0 byte leak)
        for _ in range(20):
            assert probe.probe_direct_decline_or_throw(x, False) is None
        gc.collect()
        jt.sync_all(True)
        assert probe.probe_counters()[:2] == [vars_before, live_ops_before]
        assert int(jt.core.device_memory_used(dev)) == used_before

        # 2. Multi-output pre-launch decline (both allocated outputs freed inside scope)
        for _ in range(20):
            assert probe.probe_direct_multi_unary(x, 1) is None
        gc.collect()
        jt.sync_all(True)
        assert probe.probe_counters()[:2] == [vars_before, live_ops_before]
        assert int(jt.core.device_memory_used(dev)) == used_before

        # 3. Pre-launch exception unwind
        for _ in range(10):
            with pytest.raises(RuntimeError, match="simulated direct launcher failure"):
                probe.probe_direct_decline_or_throw(x, True)
        gc.collect()
        jt.sync_all(True)
        assert probe.probe_counters()[:2] == [vars_before, live_ops_before]
        assert int(jt.core.device_memory_used(dev)) == used_before

        # 4. Partial multi-output launch exception unwind (kernel 1 launched, then throws!)
        for _ in range(10):
            with pytest.raises(RuntimeError, match="simulated partial multi-launch failure"):
                probe.probe_direct_multi_unary(x, 2)
        gc.collect()
        jt.sync_all(True)
        assert probe.probe_counters()[:2] == [vars_before, live_ops_before]
        assert int(jt.core.device_memory_used(dev)) == used_before

        # 5. Subsequent direct-exec and normal graph ops remain 100% healthy
        ok_out = probe.probe_direct_unary(x, 16)
        assert ok_out is not None
        np.testing.assert_allclose(ok_out.numpy(), np.maximum(x_np, 0.0), atol=1e-6)
        np.testing.assert_allclose((ok_out + 2.0).numpy(), np.maximum(x_np, 0.0) + 2.0, atol=1e-6)


def test_split_domain_dispatch_registration_and_reserved_slots():
    dispatched = set(jt.core.backend_dispatched_ops("cuda"))
    expected_41 = {
        # elementwise (5)
        "unary_ext", "binary_ext", "silu", "glu", "prelu",
        # nn (7)
        "softmax", "loss", "nll_loss", "cross_entropy", "cosine_sim", "layer_norm", "rms_norm",
        # optim (2)
        "multi_tensor_l2_norm", "multi_tensor_clip_scale",
        # reduce_scan (5)
        "reduce_ext", "arg_reduce", "scan", "cumminmax", "count_nonzero",
        # sorting (5)
        "order", "unique", "nonzero", "masked_select", "searchsorted",
        # indexing (9)
        "embedding", "gather", "scatter", "masked_fill", "shape", "repeat", "cat2", "cat_n", "slice_fill",
        # vision (6)
        "avg_pool", "max_pool", "resize", "grid_sample", "affine_grid", "pad4d",
        # linalg (2)
        "dot", "linalg_pair",
    }
    assert expected_41 <= dispatched, f"missing registered CUDA slots: {expected_41 - dispatched}"

    assert "sdpa" in dispatched
    assert "group_norm" in dispatched
    # Reserved Stage-0 slots resolve cleanly via backend_op(...) and decline (return None) on unsupported args or while unregistered.
    with jt.flag_scope(use_cuda=1):
        x = _cuda_var(np.ones((4, 4), dtype=np.float32), grad=False)
        for reserved in ("sdpa", "diag", "group_norm", "cross"):
            if reserved not in ("sdpa", "group_norm"):
                assert reserved not in dispatched
            fn = backend_op(reserved)
            assert fn(x) is None

        # Smoke-test one representative slot from each of the 8 split domain *_dispatch.cc TUs
        y_ew = backend_op("silu")(x)
        assert y_ew is not None and y_ew.shape == [4, 4]
        y_nn = backend_op("softmax")(x, -1, False)
        assert y_nn is not None and y_nn.shape == [4, 4]
        y_opt = backend_op("multi_tensor_l2_norm")([x], False, True, 2.0)
        assert y_opt is not None
        y_rs = backend_op("scan")(x, -1, False)
        assert y_rs is not None and y_rs.shape == [4, 4]
        y_so = backend_op("order")(x, 2, True, 0, False)
        assert y_so is not None and len(y_so) == 2
        y_ix = backend_op("cat2")(x, x, 0, False)
        assert y_ix is not None and y_ix.shape == [8, 4]
        x4d = _cuda_var(np.ones((1, 2, 4, 4), dtype=np.float32), grad=False)
        y_vi = backend_op("pad4d")(x4d, 1, 1, 1, 1, 0, 0.0)
        assert y_vi is not None and y_vi.shape == [1, 2, 6, 6]
        v1 = _cuda_var(np.ones((8,), dtype=np.float32), grad=False)
        y_la = backend_op("dot")(v1, v1)
        assert y_la is not None
        np.testing.assert_allclose(y_la.numpy(), np.array(8.0, dtype=np.float32), atol=1e-5)


def test_direct_exec_real_async_worker_and_deferred_release_drain():
    """Deterministic real-worker deferred Python release drain before sequence extraction."""
    probe = _probe()
    x_np = np.random.RandomState(99).randn(32, 32).astype(np.float32)

    with jt.flag_scope(use_cuda=1):
        a = _cuda_var(x_np, grad=False)
        b = _cuda_var(x_np + 1.0, grad=False)
        c = _cuda_var(x_np + 2.0, grad=False)

        # Case 1: deferred release clears mutable sequence -> sequence validation observes empty list
        # without dangling borrowed pointers, and callback runs strictly once before sync_all().
        seq_clear = [a, b]
        calls_clear = [0]

        def _cb_clear():
            calls_clear[0] += 1
            seq_clear.clear()

        batches_before = jt.core.async_exec_batches()
        if not probe.probe_queue_worker_deferred_release(_cb_clear):
            pytest.skip("requires two permitted CPUs in one cache domain for async worker")
        # Wait for worker batch completion via async_exec_batches() without draining Python releases!
        deadline = time.monotonic() + 5.0
        while (jt.core.async_exec_batches() == batches_before or probe.probe_async_inflight() != 0) and time.monotonic() < deadline:
            time.sleep(0.001)
        assert jt.core.async_exec_batches() > batches_before and probe.probe_async_inflight() == 0
        assert calls_clear[0] == 0, "callback must still be pending before prepare_direct_exec_cuda()"

        ok_after_clear = probe.probe_can_direct_sequence(seq_clear)
        assert calls_clear[0] == 1, f"expected callback to run once during prepare, got {calls_clear[0]}"
        assert not seq_clear
        assert not ok_after_clear

        # Case 2: deferred release replaces sequence contents with [c] -> validation observes [c] cleanly!
        seq_replace = [a, b]
        calls_replace = [0]

        def _cb_replace():
            calls_replace[0] += 1
            seq_replace[:] = [c]

        batches_before2 = jt.core.async_exec_batches()
        assert probe.probe_queue_worker_deferred_release(_cb_replace)
        deadline = time.monotonic() + 5.0
        while (jt.core.async_exec_batches() == batches_before2 or probe.probe_async_inflight() != 0) and time.monotonic() < deadline:
            time.sleep(0.001)
        assert jt.core.async_exec_batches() > batches_before2 and probe.probe_async_inflight() == 0
        assert calls_replace[0] == 0

        ok_after_replace = probe.probe_can_direct_sequence(seq_replace)
        assert calls_replace[0] == 1, f"expected callback to run once during prepare, got {calls_replace[0]}"
        assert seq_replace == [c]
        assert ok_after_replace

        # Subsequent direct execution succeeds cleanly on this thread.
        out = probe.probe_direct_unary(c, 16)
        assert out is not None
        np.testing.assert_allclose(out.numpy(), np.maximum(x_np + 2.0, 0.0), atol=1e-6)
