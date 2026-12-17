"""Regression, parity, thread-safety, and leak tests for Wave 5 PR-3:
Parameter subclass fast F.linear dispatch & Capabilities.accelerator() caching.
"""

import builtins
import gc
import glob
import os
import sys
import threading
from unittest import mock

import pytest
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F

from jittor._runtime import capability as cap_mod
from jittor._runtime.capability import Capabilities, CapabilityState
from jittor.compat.torch.installers.cuda import api as cuda_api


def _has_cuda():
    return bool(jt.has_cuda) and bool(jt.flags.use_cuda)


def _devices():
    devs = [torch.device("cpu")]
    if _has_cuda():
        devs.append(torch.device("cuda"))
    return devs


def _device_dtype_tols():
    cases = [(torch.device("cpu"), torch.float32, 1e-4)]
    if _has_cuda():
        cuda = torch.device("cuda")
        cases.extend([
            (cuda, torch.float32, 1e-4),
            (cuda, torch.float16, 3e-2),
            (cuda, torch.bfloat16, 3e-2),
        ])
    return cases


def _sync_device(dev):
    jt.sync_all(dev.type == "cuda")


def _max_diff(a, b):
    return float((a.float() - b.float()).abs().max().item())


# ---------------------------------------------------------------------------
# 1. C++ depth synchronization binding
# ---------------------------------------------------------------------------

def test_set_torch_function_disabled_depth_binding_wired():
    """jt.core._set_torch_function_disabled_depth is exposed and wired to cuda.api."""
    fn = getattr(jt.core, "_set_torch_function_disabled_depth", None)
    assert callable(fn)
    assert cuda_api._SET_TF_DISABLED_DEPTH is fn

    # Negative depth input clamps to 0 without corrupting subsequent dispatch.
    fn(-5)
    try:
        calls = []

        class _HookParam(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                calls.append(func)
                return super().__torch_function__(func, types, args, kwargs or {})

        x = torch.randn((4, 8), dtype=torch.float32)
        w = _HookParam(torch.randn((6, 8), dtype=torch.float32), requires_grad=False)
        with torch.no_grad():
            _ = F.linear(x, w)
        assert calls == [F.linear]
    finally:
        fn(0)


def test_cpp_trampoline_and_cuda_fast_path_bypass_python_dispatch():
    """Verify C++ trampoline & fast GEMM genuinely bypass Python dispatch_subclass_op."""
    from jittor.compat.torch import wrapper_subclass as ws_mod

    class _PlainSub(nn.Parameter):
        pass

    tf_calls = []

    class _VLLMSub(nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            tf_calls.append(func)
            return super().__torch_function__(func, types, args, kwargs or {})

    decl_calls = [0]

    class _DecliningSub(nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            decl_calls[0] += 1
            return NotImplemented

    dev = torch.device("cuda") if _has_cuda() else torch.device("cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    x = torch.randn((4, 32), device=dev, dtype=dt)
    w_raw = torch.randn((16, 32), device=dev, dtype=dt)
    b_raw = torch.randn((16,), device=dev, dtype=dt)
    ref_nb = F.linear(x, w_raw)
    ref_b = F.linear(x, w_raw, b_raw)
    tol = 1e-4 if dt == torch.float32 else 3e-2

    w_plain = _PlainSub(w_raw.clone(), requires_grad=False)
    b_plain = _PlainSub(b_raw.clone(), requires_grad=False)
    w_vllm = _VLLMSub(w_raw.clone(), requires_grad=False)
    b_vllm = _VLLMSub(b_raw.clone(), requires_grad=False)
    w_decl = _DecliningSub(w_raw.clone(), requires_grad=False)

    def _forbid_py_dispatch(*args, **kwargs):
        raise AssertionError("Unexpected fallback into Python dispatch_subclass_op")

    # On CUDA, BOTH outer trampoline AND inner GEMM bypass Python dispatch_subclass_op.
    # On CPU, the outer trampoline still bypasses Python dispatch_torch_function (and
    # inner call executes with _TORCH_FUNCTION_STATE.depth > 0 so dispatch_torch_function
    # does not fire any override).
    if dev.type == "cuda":
        with mock.patch.object(ws_mod, "dispatch_subclass_op", side_effect=_forbid_py_dispatch):
            with torch.no_grad():
                assert _max_diff(F.linear(x, w_plain), ref_nb) <= tol
                assert _max_diff(F.linear(x, w_plain, b_plain), ref_b) <= tol
                assert _max_diff(F.linear(x, w_vllm), ref_nb) <= tol
                assert _max_diff(F.linear(x, w_vllm, b_vllm), ref_b) <= tol
            with pytest.raises(TypeError, match="no implementation found"):
                F.linear(x, w_decl)
        assert tf_calls == [F.linear, F.linear]
        assert decl_calls[0] == 1
    else:
        with mock.patch.object(ws_mod, "dispatch_torch_function", side_effect=_forbid_py_dispatch):
            with pytest.raises(TypeError, match="no implementation found"):
                F.linear(x, w_decl)
        assert decl_calls[0] == 1
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_vllm, b_vllm), ref_b) <= tol
        assert tf_calls == [F.linear]
    _sync_device(dev)


# ---------------------------------------------------------------------------
# 2. Parameter subclass F.linear parity (plain & vLLM-style passthrough)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ndim", [2, 3])
def test_param_subclass_linear_parity_and_calling_conventions(ndim):
    """Plain & BasevLLMParameter-like subclasses match plain nn.Parameter across CPU/CUDA."""
    for dev, dt, tol in _device_dtype_tols():
        torch.manual_seed(17)

        class _PlainSubParam(nn.Parameter):
            def __new__(cls, data, requires_grad=False):
                obj = super().__new__(cls, data, requires_grad=requires_grad)
                obj.weight_loader = object()
                obj.output_dim = 0
                return obj

        calls = []

        class _BasevLLMParam(nn.Parameter):
            def __new__(cls, data, requires_grad=False):
                obj = super().__new__(cls, data, requires_grad=requires_grad)
                obj.weight_loader = object()
                obj.input_dim = 1
                return obj

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                calls.append((func, types, len(args), dict(kwargs or {})))
                if kwargs is None:
                    kwargs = {}
                return super().__torch_function__(func, types, args, kwargs)

        shape = (8, 32) if ndim == 2 else (2, 4, 32)
        x = torch.randn(*shape, device=dev, dtype=dt)
        w_raw = torch.randn((24, 32), device=dev, dtype=dt)
        b_raw = torch.randn((24,), device=dev, dtype=dt)

        w_plain = nn.Parameter(w_raw.clone(), requires_grad=False)
        b_plain = nn.Parameter(b_raw.clone(), requires_grad=False)
        w_sub = _PlainSubParam(w_raw.clone(), requires_grad=False)
        b_sub = _PlainSubParam(b_raw.clone(), requires_grad=False)
        w_vllm = _BasevLLMParam(w_raw.clone(), requires_grad=False)
        b_vllm = _BasevLLMParam(b_raw.clone(), requires_grad=False)
        b_tensor = b_raw.clone()

        with torch.no_grad():
            ref_nb = F.linear(x, w_plain)
            ref_b = F.linear(x, w_plain, b_plain)

            # Plain subclass (no custom __torch_function__)
            assert _max_diff(F.linear(x, w_sub), ref_nb) <= tol
            assert _max_diff(F.linear(x, w_sub, None), ref_nb) <= tol
            assert _max_diff(F.linear(x, w_sub, b_sub), ref_b) <= tol
            assert _max_diff(F.linear(x, w_sub, b_plain), ref_b) <= tol
            assert _max_diff(F.linear(x, w_sub, b_tensor), ref_b) <= tol
            assert _max_diff(F.linear(x, w_sub, bias=b_sub), ref_b) <= tol
            assert _max_diff(F.linear(input=x, weight=w_sub, bias=b_sub), ref_b) <= tol

            # BasevLLMParameter-like passthrough subclass
            calls.clear()
            y0 = F.linear(x, w_vllm)
            y1 = F.linear(x, w_vllm, None)
            y2 = F.linear(x, w_vllm, b_vllm)
            y3 = F.linear(x, w_vllm, b_plain)
            y4 = F.linear(x, w_vllm, b_tensor)
            y5 = F.linear(x, w_vllm, b_sub)
            y6 = F.linear(x, w_vllm, bias=b_vllm)
            y7 = F.linear(x, w_vllm, bias=None)
            y8 = F.linear(input=x, weight=w_vllm, bias=b_vllm)

            for y in (y0, y1, y7):
                assert _max_diff(y, ref_nb) <= tol
            for y in (y2, y3, y4, y5, y6, y8):
                assert _max_diff(y, ref_b) <= tol

            assert len(calls) == 9
            assert all(c[0] is F.linear for c in calls)
            assert calls[0][2] == 2
            # Explicit positional None preserves 3-arg arity matching PyTorch 2.11
            assert calls[1][2] == 3
            assert calls[2][2] == 3
            assert calls[3][1] == (_BasevLLMParam, nn.Parameter, torch.Tensor)
            assert calls[4][1] == (_BasevLLMParam, torch.Tensor)
            assert calls[6][2] == 3  # _linear normalizes bias kwarg

        # Autograd forward + backward parity (float32 on CPU & CUDA, plus bf16/fp16 on CUDA)
        for use_bias in (False, True):
            xr = x.detach().clone().requires_grad_(True)
            wr = nn.Parameter(w_raw.clone(), requires_grad=True)
            br = nn.Parameter(b_raw.clone(), requires_grad=True) if use_bias else None
            yr = F.linear(xr, wr, br)
            yr.float().sum().backward()

            for cls in (_PlainSubParam, _BasevLLMParam):
                xs = x.detach().clone().requires_grad_(True)
                ws = cls(w_raw.clone(), requires_grad=True)
                bs = cls(b_raw.clone(), requires_grad=True) if use_bias else None
                ys = F.linear(xs, ws, bs)
                assert _max_diff(ys, yr) <= tol
                ys.float().sum().backward()
                assert _max_diff(xs.grad, xr.grad) <= tol * 2
                assert _max_diff(ws.grad, wr.grad) <= tol * 2
                if use_bias:
                    assert _max_diff(bs.grad, br.grad) <= tol * 2
        _sync_device(dev)


# ---------------------------------------------------------------------------
# 3. Custom __torch_function__, NotImplemented -> TypeError (once!), __torch_dispatch__
# ---------------------------------------------------------------------------

def test_param_subclass_custom_override_and_not_implemented_once():
    """Custom returns, exceptions, and declined NotImplemented match PyTorch 2.11."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)
        b_raw = torch.randn((8,), device=dev, dtype=torch.float32)

        sentinel = {"marker": 42}
        seen = []

        class _CustomReturnParam(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append((func, len(args)))
                return sentinel

        wc = _CustomReturnParam(w_raw.clone(), requires_grad=False)
        bc = _CustomReturnParam(b_raw.clone(), requires_grad=False)
        xc = _CustomReturnParam(x.clone(), requires_grad=False)
        wp = nn.Parameter(w_raw.clone(), requires_grad=False)

        # Subclass as weight, bias, or input
        assert F.linear(x, wc) is sentinel
        assert F.linear(x, wc, bc) is sentinel
        assert F.linear(x, wp, bc) is sentinel
        assert F.linear(xc, wp) is sentinel
        assert len(seen) == 4
        assert all(f is F.linear for f, _ in seen)

        # Returning NotImplemented must invoke hook EXACTLY ONCE and raise TypeError
        ni_count = [0]

        class _DecliningParam(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                ni_count[0] += 1
                return NotImplemented

        wd = _DecliningParam(w_raw.clone(), requires_grad=False)
        bp = nn.Parameter(b_raw.clone(), requires_grad=False)
        bd = _DecliningParam(b_raw.clone(), requires_grad=False)
        for bias_arg in (None, b_raw, bp, bd):
            ni_count[0] = 0
            with pytest.raises(TypeError, match="no implementation found"):
                if bias_arg is None:
                    F.linear(x, wd)
                else:
                    F.linear(x, wd, bias_arg)
            assert ni_count[0] == 1, f"expected single __torch_function__ call, got {ni_count[0]}"

        # Explicit positional None bias also calls declining hook exactly once
        ni_count[0] = 0
        with pytest.raises(TypeError, match="no implementation found"):
            F.linear(x, wd, None)
        assert ni_count[0] == 1

        # Raising inside __torch_function__ propagates cleanly without corrupting state
        class _RaisingParam(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                raise ValueError("custom-tf-boom")

        wr = _RaisingParam(w_raw.clone(), requires_grad=False)
        with pytest.raises(ValueError, match="custom-tf-boom"):
            F.linear(x, wr)
        # Normal calls still work after exception
        assert F.linear(x, wc) is sentinel


def test_param_subclass_torch_dispatch_never_bypassed():
    """Parameter subclass defining __torch_dispatch__ is honored even when TF is disabled."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)

        td_calls = []

        class _DispatchParam(nn.Parameter):
            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                td_calls.append(func)
                return torch.full((4, 8), 7.0, device=dev, dtype=torch.float32)

        w_td = _DispatchParam(w_raw.clone(), requires_grad=False)
        out = F.linear(x, w_td)
        assert len(td_calls) == 1
        assert float(out.float().min().item()) == 7.0
        assert float(out.float().max().item()) == 7.0

        # Even inside DisableTorchFunctionSubclass, __torch_dispatch__ MUST still fire
        with torch._C.DisableTorchFunctionSubclass():
            out2 = F.linear(x, w_td)
        assert len(td_calls) == 2
        assert float(out2.float().min().item()) == 7.0

        # Subclass with BOTH passthrough __torch_function__ and __torch_dispatch__
        tf_calls = []
        td_calls2 = []

        class _BothParam(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                tf_calls.append(func)
                return super().__torch_function__(func, types, args, kwargs or {})

            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                td_calls2.append(func)
                return torch.full((4, 8), 9.0, device=dev, dtype=torch.float32)

        w_both = _BothParam(w_raw.clone(), requires_grad=False)
        out3 = F.linear(x, w_both)
        assert tf_calls == [F.linear]
        assert len(td_calls2) == 1
        assert float(out3.float().min().item()) == 9.0
        _sync_device(dev)


# ---------------------------------------------------------------------------
# 4. Dynamic mutation after warmup invalidates tp_version_tag cache immediately
# ---------------------------------------------------------------------------

def test_dynamic_subclass_and_parent_mutation_invalidates_cache():
    """Mutating __torch_function__ or __torch_dispatch__ after warmup takes effect immediately."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)
        ref = F.linear(x, nn.Parameter(w_raw.clone(), requires_grad=False))

        # Direct subclass mutation
        class _DynamicSub(nn.Parameter):
            pass

        w = _DynamicSub(w_raw.clone(), requires_grad=False)
        with torch.no_grad():
            for _ in range(10):
                y = F.linear(x, w)
            assert _max_diff(y, ref) <= 1e-4

        tf_hits = []

        @classmethod
        def _added_tf(cls, func, types, args=(), kwargs=None):
            tf_hits.append(func)
            return "dynamic-tf-hit"

        _DynamicSub.__torch_function__ = _added_tf
        assert F.linear(x, w) == "dynamic-tf-hit"
        assert tf_hits == [F.linear]

        # Swap back to disabled impl -> fast path immediately resumes without calling _added_tf
        _DynamicSub.__torch_function__ = staticmethod(torch._C._disabled_torch_function_impl)
        with torch.no_grad():
            y2 = F.linear(x, w)
        assert len(tf_hits) == 1
        assert _max_diff(y2, ref) <= 1e-4

        # Dynamically add __torch_dispatch__ after warmup
        td_hits = []

        @classmethod
        def _added_td(cls, func, types, args=(), kwargs=None):
            td_hits.append(func)
            return "dynamic-td-hit"

        _DynamicSub.__torch_dispatch__ = _added_td
        assert F.linear(x, w) == "dynamic-td-hit"
        assert len(td_hits) == 1

        # Remove __torch_dispatch__ -> fast path immediately resumes
        _DynamicSub.__torch_dispatch__ = None
        with torch.no_grad():
            y3 = F.linear(x, w)
        assert len(td_hits) == 1
        assert _max_diff(y3, ref) <= 1e-4

        # Parent-class mutation must invalidate cached child subclass via Py_TPFLAGS_VALID_VERSION_TAG
        class _BaseParam(nn.Parameter):
            pass

        class _ChildParam(_BaseParam):
            pass

        wc = _ChildParam(w_raw.clone(), requires_grad=False)
        with torch.no_grad():
            for _ in range(10):
                yc = F.linear(x, wc)
            assert _max_diff(yc, ref) <= 1e-4

        parent_hits = []

        @classmethod
        def _parent_tf(cls, func, types, args=(), kwargs=None):
            parent_hits.append((cls, func))
            return "parent-tf-hit"

        _BaseParam.__torch_function__ = _parent_tf
        assert F.linear(x, wc) == "parent-tf-hit"
        assert parent_hits == [(_ChildParam, F.linear)]
        _sync_device(dev)


# ---------------------------------------------------------------------------
# 5. Buffer subclass, mixed subclasses, and FX symbolic tracing
# ---------------------------------------------------------------------------

def test_buffer_subclass_mixed_subclasses_and_fx_proxy():
    """Buffer subclasses, distinct weight/bias subclasses, and FX tracing stay exact."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)
        b_raw = torch.randn((8,), device=dev, dtype=torch.float32)
        ref = F.linear(x, w_raw, b_raw)

        # Plain nn.Buffer and custom Buffer subclass
        w_buf = nn.Buffer(w_raw.clone())
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_buf, b_raw), ref) <= 1e-4

        buf_calls = []

        class _CustomBuffer(nn.Buffer):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                buf_calls.append(func)
                return super().__torch_function__(func, types, args, kwargs or {})

        w_cbuf = _CustomBuffer(w_raw.clone())
        assert type(w_cbuf) is _CustomBuffer
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_cbuf, b_raw), ref) <= 1e-4
        assert buf_calls == [F.linear]

        # Distinct weight and bias Parameter subclasses: more-specific subclass runs first
        order = []

        class _ParentParam(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                order.append("parent")
                return super().__torch_function__(func, types, args, kwargs or {})

        class _ChildBiasParam(_ParentParam):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                order.append("child")
                return super().__torch_function__(func, types, args, kwargs or {})

        w_par = _ParentParam(w_raw.clone(), requires_grad=False)
        b_chi = _ChildBiasParam(b_raw.clone(), requires_grad=False)
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_par, b_chi), ref) <= 1e-4
        assert order == ["child", "parent"]

        # Child subclass handling directly without calling super skips parent
        order.clear()

        class _DirectChildParam(_ParentParam):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                order.append("direct_child")
                return torch._C._disabled_torch_function_impl(func, types, args, kwargs)

        b_direct = _DirectChildParam(b_raw.clone(), requires_grad=False)
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_par, b_direct), ref) <= 1e-4
        assert order == ["direct_child"]
        _sync_device(dev)

    # FX symbolic tracing must still capture F.linear when module holds Parameter subclass
    class _VLLMParam(nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return super().__torch_function__(func, types, args, kwargs or {})

    w_fx = torch.randn(8, 16)

    class _LinModPlain(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(w_fx.clone(), requires_grad=False)

        def forward(self, inp):
            return F.linear(inp, self.weight)

    class _LinModSub(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = _VLLMParam(w_fx.clone(), requires_grad=False)

        def forward(self, inp):
            return F.linear(inp, self.weight)

    mod_plain = _LinModPlain()
    mod_sub = _LinModSub()
    traced_plain = torch.fx.symbolic_trace(mod_plain)
    traced_sub = torch.fx.symbolic_trace(mod_sub)
    assert [(n.op, n.name) for n in traced_sub.graph.nodes] == [
        (n.op, n.name) for n in traced_plain.graph.nodes
    ]
    call_nodes = [n for n in traced_sub.graph.nodes if n.op == "call_function"]
    assert len(call_nodes) == 1
    x_fx = torch.randn(4, 16)
    with torch.no_grad():
        assert _max_diff(traced_sub(x_fx), mod_plain(x_fx)) <= 1e-4


# ---------------------------------------------------------------------------
# 6. DisableTorchFunctionSubclass & _EnableTorchFunction: nesting, exceptions, threads
# ---------------------------------------------------------------------------

def test_disable_enable_nesting_exceptions_and_multithreaded_isolation():
    """g_tf_disabled_depth stays synchronized across nesting, exceptions, and threads."""
    calls = []

    class _TrackedParam(nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((threading.get_ident(), func))
            return super().__torch_function__(func, types, args, kwargs or {})

    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w = _TrackedParam(torch.randn((8, 16), device=dev, dtype=torch.float32), requires_grad=False)
        calls.clear()

        with torch.no_grad():
            # Active -> fires
            F.linear(x, w)
            assert len(calls) == 1

            # Nested Disable -> suppressed at depth 1 and 2
            with torch._C.DisableTorchFunctionSubclass():
                F.linear(x, w)
                assert len(calls) == 1
                with torch._C.DisableTorchFunctionSubclass():
                    F.linear(x, w)
                    assert len(calls) == 1
                    # Re-enable inside nested disable -> fires!
                    enabler = torch._C._EnableTorchFunction()
                    with enabler:
                        F.linear(x, w)
                        assert len(calls) == 2
                        # Re-entrant reuse of same enabler instance
                        with torch._C.DisableTorchFunctionSubclass():
                            F.linear(x, w)
                            assert len(calls) == 2
                            with enabler:
                                F.linear(x, w)
                                assert len(calls) == 3
                            F.linear(x, w)
                            assert len(calls) == 3
                    # Restored to depth 2 -> suppressed again
                    F.linear(x, w)
                    assert len(calls) == 3
                # Still depth 1 -> suppressed
                F.linear(x, w)
                assert len(calls) == 3

            # Back to depth 0 -> fires
            F.linear(x, w)
            assert len(calls) == 4

            # Exception unwinding inside Disable + Enable restores exact depth
            with pytest.raises(RuntimeError, match="inner-boom"):
                with torch._C.DisableTorchFunctionSubclass():
                    with torch._C._EnableTorchFunction():
                        raise RuntimeError("inner-boom")
            F.linear(x, w)
            assert len(calls) == 5

            with pytest.raises(RuntimeError, match="outer-boom"):
                with torch._C.DisableTorchFunctionSubclass():
                    with torch._C.DisableTorchFunctionSubclass():
                        raise RuntimeError("outer-boom")
            F.linear(x, w)
            assert len(calls) == 6
        _sync_device(dev)

    # Multi-threaded isolation: main thread disabled while workers active, and vice versa
    x_cpu = torch.randn((4, 16), dtype=torch.float32)
    w_cpu = _TrackedParam(torch.randn((8, 16), dtype=torch.float32), requires_grad=False)
    calls.clear()
    errors = []
    b_start = threading.Barrier(3)
    b_end = threading.Barrier(3)

    def _active_worker():
        try:
            b_start.wait(timeout=10)
            for _ in range(25):
                with torch.no_grad():
                    F.linear(x_cpu, w_cpu)
            b_end.wait(timeout=10)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_active_worker)
    t2 = threading.Thread(target=_active_worker)
    t1.start()
    t2.start()
    with torch._C.DisableTorchFunctionSubclass():
        b_start.wait(timeout=10)
        for _ in range(25):
            with torch.no_grad():
                F.linear(x_cpu, w_cpu)
        b_end.wait(timeout=10)
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert not errors, f"worker errors: {errors}"
    main_tid = threading.get_ident()
    main_hits = [c for c in calls if c[0] == main_tid]
    worker_hits = [c for c in calls if c[0] != main_tid]
    assert len(main_hits) == 0, "main thread dispatch should have been suppressed"
    assert len(worker_hits) == 50, f"expected 50 worker hits, got {len(worker_hits)}"

    # Reverse: workers disabled while main thread stays active
    calls.clear()
    b_start2 = threading.Barrier(3)
    b_end2 = threading.Barrier(3)

    def _disabled_worker():
        try:
            with torch._C.DisableTorchFunctionSubclass():
                b_start2.wait(timeout=10)
                for _ in range(25):
                    with torch.no_grad():
                        F.linear(x_cpu, w_cpu)
                b_end2.wait(timeout=10)
        except Exception as exc:
            errors.append(exc)

    t3 = threading.Thread(target=_disabled_worker)
    t4 = threading.Thread(target=_disabled_worker)
    t3.start()
    t4.start()
    b_start2.wait(timeout=10)
    for _ in range(25):
        with torch.no_grad():
            F.linear(x_cpu, w_cpu)
    b_end2.wait(timeout=10)
    t3.join(timeout=10)
    t4.join(timeout=10)
    assert not errors, f"worker errors: {errors}"
    assert len([c for c in calls if c[0] == main_tid]) == 25
    assert len([c for c in calls if c[0] != main_tid]) == 0


# ---------------------------------------------------------------------------
# 7. 10,000 normal + 2,000 error iteration refcount & VRAM leak stability
# ---------------------------------------------------------------------------

def test_param_subclass_refcount_and_vram_leak_stability():
    """Zero refcount drift and zero VRAM growth over 10k normal + 2k error iterations."""
    dev = torch.device("cuda") if _has_cuda() else torch.device("cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32

    class _PlainSub(nn.Parameter):
        pass

    class _VLLMSub(nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return super().__torch_function__(func, types, args, kwargs or {})

    class _DecliningSub(nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return NotImplemented

    class _RaisingSub(nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            raise ValueError("leak-check")

    x = torch.randn((4, 32), device=dev, dtype=dt)
    w_plain = _PlainSub(torch.randn((16, 32), device=dev, dtype=dt), requires_grad=False)
    b_plain = _PlainSub(torch.randn((16,), device=dev, dtype=dt), requires_grad=False)
    w_vllm = _VLLMSub(torch.randn((16, 32), device=dev, dtype=dt), requires_grad=False)
    b_vllm = _VLLMSub(torch.randn((16,), device=dev, dtype=dt), requires_grad=False)
    w_decl = _DecliningSub(torch.randn((16, 32), device=dev, dtype=dt), requires_grad=False)
    w_raise = _RaisingSub(torch.randn((16, 32), device=dev, dtype=dt), requires_grad=False)

    # Warmup
    with torch.no_grad():
        for _ in range(100):
            _ = F.linear(x, w_plain)
            _ = F.linear(x, w_plain, b_plain)
            _ = F.linear(x, w_vllm)
            _ = F.linear(x, w_vllm, b_vllm)
    for _ in range(20):
        try:
            F.linear(x, w_decl)
        except TypeError:
            pass
        try:
            F.linear(x, w_raise)
        except ValueError:
            pass
    _sync_device(dev)
    gc.collect()

    tracked = [x, w_plain, b_plain, w_vllm, b_vllm, w_decl, w_raise, F.linear,
               _PlainSub, _VLLMSub, _DecliningSub, _RaisingSub]
    rc_before = [sys.getrefcount(o) for o in tracked]
    vram_before = torch.cuda.memory_allocated() if dev.type == "cuda" else 0

    # 10,000 normal iterations
    with torch.no_grad():
        for i in range(10000):
            _ = F.linear(x, w_plain, b_plain)
            _ = F.linear(x, w_vllm, b_vllm)
            if (i + 1) % 500 == 0:
                _sync_device(dev)
    _ = None
    _sync_device(dev)
    gc.collect()

    rc_after = [sys.getrefcount(o) for o in tracked]
    vram_after = torch.cuda.memory_allocated() if dev.type == "cuda" else 0
    assert rc_after == rc_before, f"Normal-path refcount leak! before={rc_before} after={rc_after}"
    assert vram_after == vram_before, f"VRAM leak! delta={vram_after - vram_before} B"

    # 2,000 error iterations
    rc_err_before = [sys.getrefcount(o) for o in tracked]
    for _ in range(2000):
        try:
            F.linear(x, w_decl)
        except TypeError:
            pass
        try:
            F.linear(x, w_raise)
        except ValueError:
            pass
    _sync_device(dev)
    gc.collect()

    rc_err_after = [sys.getrefcount(o) for o in tracked]
    vram_err_after = torch.cuda.memory_allocated() if dev.type == "cuda" else 0
    assert rc_err_after == rc_err_before, (
        f"Error-path refcount leak! before={rc_err_before} after={rc_err_after}"
    )
    assert vram_err_after == vram_before, (
        f"Error-path VRAM leak! delta={vram_err_after - vram_before} B"
    )


# ---------------------------------------------------------------------------
# 8. Capabilities.accelerator() caching, env invalidation, and monkeypatch safety
# ---------------------------------------------------------------------------

class _FakeBuildConfig:
    def __init__(self, **values):
        defaults = dict(
            backend="cuda", has_cuda=True, is_cuda=True,
            has_acl=False, has_rocm=False, has_corex=False,
            nvcc_path="/usr/local/cuda/bin/nvcc", tikcc_path="", hipcc_path="",
        )
        defaults.update(values)
        for k, v in defaults.items():
            setattr(self, k, v)


class _MutableFakeCore:
    def __init__(self, count=1):
        self.count = count

    def get_device_count(self):
        return self.count


class _FakeExtern:
    pass


class _FakeLibraries:
    LIBRARY_NAMES = ()

    def probe_library(self, name, load=False):
        return ("absent", "none", {})


def test_capability_accelerator_cache_stable_and_env_aware():
    """jt.capability.accelerator() caches repeat queries and invalidates on all visibility env vars."""
    c1 = jt.capability.accelerator("cuda")
    c2 = jt.capability.accelerator("cuda")
    assert c1 is c2

    # Invalidation on CUDA_VISIBLE_DEVICES
    old_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "999_sentinel"
        c3 = jt.capability.accelerator("cuda")
        assert c3 is not c1
        assert c3.evidence["CUDA_VISIBLE_DEVICES"] == "999_sentinel"
        c4 = jt.capability.accelerator("cuda")
        assert c4 is c3
    finally:
        if old_cuda is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda

    # Invalidation on ROCm / Ascend visibility env vars as well
    for env_key, accel in (
        ("HIP_VISIBLE_DEVICES", "rocm"),
        ("ROCR_VISIBLE_DEVICES", "rocm"),
        ("ASCEND_RT_VISIBLE_DEVICES", "acl"),
    ):
        a1 = jt.capability.accelerator(accel)
        a2 = jt.capability.accelerator(accel)
        assert a1 is a2
        old_val = os.environ.get(env_key)
        try:
            os.environ[env_key] = "777_sentinel"
            a3 = jt.capability.accelerator(accel)
            assert a3 is not a1
        finally:
            if old_val is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = old_val


def test_capability_accelerator_cache_respects_monkeypatches_visible_count_and_failed():
    """Monkeypatched helpers, visible device count changes, FAILED state, and cache bound."""
    core = _MutableFakeCore(count=1)
    caps = Capabilities(_FakeBuildConfig(), None, core, _FakeExtern(), _FakeLibraries())

    # Visible device count change invalidates immediately
    first = caps.accelerator("cuda")
    second = caps.accelerator("cuda")
    assert first is second

    core.count = 0
    zero_cap = caps.accelerator("cuda")
    assert zero_cap is not first
    if first.present:
        assert zero_cap.state is CapabilityState.DISABLED
    assert zero_cap.evidence["visible_devices"] == 0

    core.count = 1
    restored = caps.accelerator("cuda")
    assert restored is first

    # Monkeypatching _read_first_line bypasses cache even across consecutive calls
    read_calls = [0]

    def fake_read(path):
        read_calls[0] += 1
        return f"driver-v{read_calls[0]}"

    with mock.patch.object(cap_mod, "_read_first_line", side_effect=fake_read):
        m1 = caps.accelerator("cuda")
        m2 = caps.accelerator("cuda")
        assert m1.evidence["driver"] == "driver-v1"
        assert m2.evidence["driver"] == "driver-v2"
        assert m1 is not m2
        assert read_calls[0] == 2

    # Monkeypatching _device_nodes bypasses cache
    with mock.patch.object(cap_mod, "_device_nodes", return_value=()):
        with mock.patch.object(cap_mod, "_read_first_line", return_value=""):
            absent_cap = caps.accelerator("cuda")
            assert absent_cap.state is CapabilityState.ABSENT

    # Monkeypatching glob.glob bypasses cache
    glob_calls = [0]

    def fake_glob(pattern):
        glob_calls[0] += 1
        return ["/dev/nvidia0"] * glob_calls[0]

    with mock.patch.object(glob, "glob", side_effect=fake_glob):
        g1 = caps.accelerator("cuda")
        g2 = caps.accelerator("cuda")
        assert g1.evidence["device_nodes"] == 1
        assert g2.evidence["device_nodes"] == 2

    # Monkeypatching builtins.open bypasses cache
    open_calls = [0]
    real_open = builtins.open

    def counting_open(*args, **kwargs):
        open_calls[0] += 1
        return real_open(*args, **kwargs)

    with mock.patch.object(builtins, "open", side_effect=counting_open):
        _ = caps.accelerator("cuda")
        _ = caps.accelerator("cuda")
        assert open_calls[0] >= 2

    # FAILED state is never cached
    failed_caps = Capabilities(
        _FakeBuildConfig(backend="cuda", has_cuda=False, nvcc_path="/usr/local/cuda/bin/nvcc"),
        None,
        _MutableFakeCore(count=0),
        _FakeExtern(),
        _FakeLibraries(),
    )
    f1 = failed_caps.accelerator("cuda")
    f2 = failed_caps.accelerator("cuda")
    assert f1.state is CapabilityState.FAILED
    assert f2.state is CapabilityState.FAILED
    assert f1 is not f2

    # Cache stays bounded under many distinct env values
    old_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        for i in range(cap_mod._ACCEL_CACHE_LIMIT + 20):
            os.environ["CUDA_VISIBLE_DEVICES"] = f"bound_test_{i}"
            _ = caps.accelerator("cuda")
        assert len(caps._accel_cache) <= cap_mod._ACCEL_CACHE_LIMIT
    finally:
        if old_cuda is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda
