"""Regression, parity, thread-safety, and leak tests for Wave 5 PR-3:
Parameter subclass fast F.linear dispatch & Capabilities.accelerator() caching.
"""

import builtins
import gc
import glob
import os
import sys
import tempfile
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
    if (dev.type == "cuda"
            and not getattr(jt.compiler, "has_rocm", False)
            and not getattr(jt.compiler, "has_acl", False)):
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


@pytest.mark.cuda
def test_bf16_linear_subclass_keeps_live_bias_provider():
    """A small product must reach the provider once after subclass dispatch."""
    from jittor._runtime import dispatch

    if not _has_cuda() or not getattr(jt.compiler, "is_cuda", False):
        pytest.skip("requires CUDA")

    calls = []

    class Weight(nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append(func)
            return super().__torch_function__(func, types, args, kwargs or {})

    with torch.no_grad():
        x = torch.ones((4, 32), device="cuda", dtype=torch.bfloat16)
        w = Weight(torch.ones((16, 32), device="cuda", dtype=x.dtype), requires_grad=False)
        b = torch.ones((16,), device="cuda", dtype=x.dtype)
        result = torch.zeros((4, 16), device="cuda", dtype=x.dtype)

        def provider(value, weight, bias):
            calls.append(provider)
            assert value is x and weight is w and bias is b
            return result

        with dispatch.override_kernel("linear_bias_accumulator", "cuda", provider, priority=100):
            assert F.linear(x, w, bias=b) is result
        assert calls == [F.linear, provider]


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
            assert all(c[1] == (_BasevLLMParam,) for c in calls), (
                f"types mismatch across calling conventions: {[c[1] for c in calls]!r}"
            )
            # Exact PyTorch 2.11 positional arity & kwargs preservation
            assert calls[0][2] == 2 and calls[0][3] == {}
            assert calls[1][2] == 3 and calls[1][3] == {}
            assert calls[2][2] == 3 and calls[2][3] == {}
            assert calls[6][2] == 2 and list(calls[6][3].keys()) == ["bias"]
            assert calls[7][2] == 2 and calls[7][3] == {"bias": None}
            assert calls[8][2] == 0 and set(calls[8][3].keys()) == {"input", "weight", "bias"}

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


def test_strict_param_subclass_receives_pytorch_exact_types_tuple():
    """P1-1: All F.linear calling conventions pass exact PyTorch 2.11 (types, args, kwargs)."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)
        b_raw = torch.randn((8,), device=dev, dtype=torch.float32)

        class _PlainSub(nn.Parameter):
            pass

        seen = []

        class _StrictParam(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append((func, types, args, dict(kwargs or {})))
                if types == (cls,):
                    return "strict-handled"
                return NotImplemented

        w_strict = _StrictParam(w_raw.clone(), requires_grad=False)
        b_strict = _StrictParam(b_raw.clone(), requires_grad=False)
        x_strict = _StrictParam(x.clone(), requires_grad=False)
        b_param = nn.Parameter(b_raw.clone(), requires_grad=False)
        b_plainsub = _PlainSub(b_raw.clone(), requires_grad=False)

        cases = [
            (lambda: F.linear(x, w_strict), (x, w_strict), {}),
            (lambda: F.linear(x, w_strict, None), (x, w_strict, None), {}),
            (lambda: F.linear(x, w_strict, b_strict), (x, w_strict, b_strict), {}),
            (lambda: F.linear(x, w_strict, b_param), (x, w_strict, b_param), {}),
            (lambda: F.linear(x, w_strict, b_raw), (x, w_strict, b_raw), {}),
            (lambda: F.linear(x, w_strict, b_plainsub), (x, w_strict, b_plainsub), {}),
            (lambda: F.linear(x, w_strict, bias=b_strict), (x, w_strict), {"bias": b_strict}),
            (lambda: F.linear(x, w_strict, bias=None), (x, w_strict), {"bias": None}),
            (
                lambda: F.linear(input=x, weight=w_strict, bias=b_strict),
                (),
                {"input": x, "weight": w_strict, "bias": b_strict},
            ),
            (lambda: F.linear(x, w_raw, b_strict), (x, w_raw, b_strict), {}),
            (lambda: F.linear(x_strict, w_raw, None), (x_strict, w_raw, None), {}),
        ]
        for idx, (call_fn, exp_args, exp_kwargs) in enumerate(cases):
            seen.clear()
            assert call_fn() == "strict-handled", f"case {idx} failed on {dev}"
            assert len(seen) == 1
            got_fn, got_types, got_args, got_kwargs = seen[0]
            assert got_fn is F.linear
            assert got_types == (_StrictParam,), f"case {idx} types={got_types!r}"
            assert len(got_args) == len(exp_args)
            assert all(a is b for a, b in zip(got_args, exp_args)), f"case {idx} args mismatch"
            assert set(got_kwargs.keys()) == set(exp_kwargs.keys()), f"case {idx} kwargs keys mismatch"
            assert all(got_kwargs[k] is exp_kwargs[k] for k in exp_kwargs), f"case {idx} kwargs mismatch"

        # Distinct participating subclasses receive only (SubA, SubB) -- never Tensor or disabled Parameter
        seen_pair = []

        class _SubA(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen_pair.append(("A", types))
                return "pair-A"

        class _SubB(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen_pair.append(("B", types))
                return "pair-B"

        w_a = _SubA(w_raw.clone(), requires_grad=False)
        b_b = _SubB(b_raw.clone(), requires_grad=False)
        assert F.linear(x, w_a, b_b) == "pair-A"
        assert seen_pair == [("A", (_SubA, _SubB))]
        _sync_device(dev)


def test_linear_reversed_kwargs_formal_order_and_invalid_signature_rejection():
    """Pass-3 P1-1 & P1-2: Formal-parameter type order, original kwargs order, and invalid call rejection."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)
        b_raw = torch.randn((8,), device=dev, dtype=torch.float32)

        # P1-1: Reversed kwargs discover participants in formal (input, weight, bias) order
        # while preserving caller kwargs insertion order verbatim.
        seen = []

        class _WSub(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append(("W", func, types, len(args), tuple((kwargs or {}).keys())))
                return "W-won"

        class _BSub(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append(("B", func, types, len(args), tuple((kwargs or {}).keys())))
                return "B-won"

        w_sub = _WSub(w_raw.clone(), requires_grad=False)
        b_sub = _BSub(b_raw.clone(), requires_grad=False)

        seen.clear()
        assert F.linear(bias=b_sub, weight=w_sub, input=x) == "W-won"
        assert seen == [("W", F.linear, (_WSub, _BSub), 0, ("bias", "weight", "input"))]

        seen.clear()
        assert F.linear(x, bias=b_sub, weight=w_sub) == "W-won"
        assert seen == [("W", F.linear, (_WSub, _BSub), 1, ("bias", "weight"))]

        # P1-2: Invalid signatures & invalid operand types raise TypeError with 0 hook calls
        hook_calls = [0]

        class _CountedW(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                hook_calls[0] += 1
                return "should-not-run"

        cw = _CountedW(w_raw.clone(), requires_grad=False)
        invalid_calls = [
            lambda: F.linear(cw),
            lambda: F.linear(x, cw, weight=w_raw),
            lambda: F.linear(x, cw, None, None),
            lambda: F.linear(x, cw, unknown=True),
            lambda: F.linear(x, cw, 42),
            lambda: F.linear(x, cw, bias=42),
            lambda: F.linear(None, cw),
            lambda: F.linear(42, cw),
            lambda: F.linear(cw, None),
            lambda: F.linear(cw, 42),
        ]
        for idx, bad_call in enumerate(invalid_calls):
            hook_calls[0] = 0
            with pytest.raises(TypeError):
                bad_call()
            assert hook_calls[0] == 0, f"invalid call {idx} invoked hook {hook_calls[0]} times on {dev}"

        # Non-Tensor CustomObj with __torch_function__ succeeds for valid operands and
        # still rejects invalid sibling operands with 0 hook calls (matching PyTorch 2.11).
        co_calls = [0]

        class _CustomObj:
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                co_calls[0] += 1
                return ("custom", types, len(args), tuple((kwargs or {}).keys()))

        co = _CustomObj()
        co_calls[0] = 0
        assert F.linear(co, cw) == ("custom", (_CustomObj, _CountedW), 2, ())
        assert co_calls[0] == 1

        co_calls[0] = 0
        assert F.linear(x, co) == ("custom", (_CustomObj,), 2, ())
        assert co_calls[0] == 1

        for bad_co in (
            lambda: F.linear(co, 42),
            lambda: F.linear(co, None),
            lambda: F.linear(x, co, 42),
            lambda: F.linear(co, cw, 42),
        ):
            co_calls[0] = 0
            hook_calls[0] = 0
            with pytest.raises(TypeError):
                bad_co()
            assert co_calls[0] == 0 and hook_calls[0] == 0
        _sync_device(dev)


def test_torch_dispatch_descriptor_evaluated_once_for_multiple_instances_of_same_type():
    """Pass-3 P2-1: Multiple instances of one subclass evaluate __torch_dispatch__ once per call."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)
        b_raw = torch.randn((8,), device=dev, dtype=torch.float32)
        ref = F.linear(x, w_raw, b_raw)

        td_get_calls = [0]
        td_enabled = [False]

        class _CountingTDDesc:
            def __get__(self, inst, owner=None):
                td_get_calls[0] += 1
                if not td_enabled[0]:
                    return None
                return lambda func, types, args=(), kwargs=None: "td-2inst-handled"

        class _TwoInstTDParam(nn.Parameter):
            __torch_dispatch__ = _CountingTDDesc()

        w_td = _TwoInstTDParam(w_raw.clone(), requires_grad=False)
        b_td = _TwoInstTDParam(b_raw.clone(), requires_grad=False)

        # Returning None: must still be evaluated strictly once for (w_td, b_td)
        td_get_calls[0] = 0
        with torch.no_grad():
            y = F.linear(x, w_td, b_td)
        assert td_get_calls[0] == 1, f"expected 1 __torch_dispatch__ lookup on {dev}, got {td_get_calls[0]}"
        assert _max_diff(y, ref) <= 1e-4

        # Returning handler: also strictly once for (w_td, b_td)
        td_enabled[0] = True
        td_get_calls[0] = 0
        assert F.linear(x, w_td, b_td) == "td-2inst-handled"
        assert td_get_calls[0] == 1, f"expected 1 active __torch_dispatch__ lookup on {dev}, got {td_get_calls[0]}"
        _sync_device(dev)


def test_mutating_base_parameter_torch_function_fires_on_cpu_and_cuda():
    """P1-2: Exact nn.Parameter stays excluded while inheriting subclasses fire, matching PyTorch 2.11."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)
        b_raw = torch.randn((8,), device=dev, dtype=torch.float32)

        class _PlainChildParam(nn.Parameter):
            pass

        w_base = nn.Parameter(w_raw.clone(), requires_grad=False)
        w_sub = _PlainChildParam(w_raw.clone(), requires_grad=False)
        b_base = nn.Parameter(b_raw.clone(), requires_grad=False)

        with torch.no_grad():
            ref_nb = F.linear(x, w_raw)
            ref_b = F.linear(x, w_raw, b_raw)
            # Warm cache for both exact nn.Parameter and plain subclass
            for _ in range(10):
                assert _max_diff(F.linear(x, w_base), ref_nb) <= 1e-4
                assert _max_diff(F.linear(x, w_sub), ref_nb) <= 1e-4

        orig_tf = nn.Parameter.__dict__["__torch_function__"]
        hook_calls = []

        def _custom_base_hook(func, types, args=(), kwargs=None):
            hook_calls.append((func, types, len(args), dict(kwargs or {})))
            return "base"

        try:
            nn.Parameter.__torch_function__ = staticmethod(_custom_base_hook)
            # Match PyTorch 2.11: has_torch_function is False for exact nn.Parameter, True for Child
            assert torch.overrides.has_torch_function((w_base,)) is False
            assert torch.overrides.has_torch_function((w_sub,)) is True

            with torch.no_grad():
                # Exact nn.Parameter does NOT fire mutated base hook (positional & keyword)
                y_base = F.linear(x, w_base)
                y_base_kw = F.linear(x, w_base, bias=None)
                y_base_b = F.linear(x, w_base, b_base)
                assert isinstance(y_base, torch.Tensor) and _max_diff(y_base, ref_nb) <= 1e-4
                assert isinstance(y_base_kw, torch.Tensor) and _max_diff(y_base_kw, ref_nb) <= 1e-4
                assert isinstance(y_base_b, torch.Tensor) and _max_diff(y_base_b, ref_b) <= 1e-4
                assert hook_calls == []

                # Inheriting subclass DOES fire mutated base hook (positional & keyword)
                assert F.linear(x, w_sub) == "base"
                assert F.linear(x, w_sub, bias=None) == "base"
                assert F.linear(input=x, weight=w_sub) == "base"
            assert len(hook_calls) == 3
            assert hook_calls[0] == (F.linear, (_PlainChildParam,), 2, {})
            assert hook_calls[1] == (F.linear, (_PlainChildParam,), 2, {"bias": None})
            assert hook_calls[2][0] is F.linear and hook_calls[2][1] == (_PlainChildParam,)
            assert hook_calls[2][2] == 0 and set(hook_calls[2][3].keys()) == {"input", "weight"}
        finally:
            nn.Parameter.__torch_function__ = orig_tf

        # After restoring canonical disabled impl, subclass resumes normal fast linear
        hook_calls.clear()
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_base), ref_nb) <= 1e-4
            assert _max_diff(F.linear(x, w_sub), ref_nb) <= 1e-4
        assert hook_calls == []
        _sync_device(dev)


def test_dynamic_switch_descriptor_slot_init_and_custom_metaclass():
    """P1-3 & P2-1: Dynamic descriptors, staticmethod.__init__ mutation, and custom metaclasses."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)
        ref = F.linear(x, w_raw)

        # 1. P1-3: Mutable staticmethod wrapper mutated in-place via slot.__init__(...)
        tf_slot = staticmethod(torch._C._disabled_torch_function_impl)

        class _SMParam(nn.Parameter):
            __torch_function__ = tf_slot

        w_sm = _SMParam(w_raw.clone(), requires_grad=False)
        with torch.no_grad():
            for _ in range(10):
                assert _max_diff(F.linear(x, w_sm), ref) <= 1e-4

        tf_slot.__init__(lambda *a, **kw: "sm-mutated")
        assert F.linear(x, w_sm) == "sm-mutated"
        assert F.linear(x, w_sm, bias=None) == "sm-mutated"

        tf_slot.__init__(torch._C._disabled_torch_function_impl)
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_sm), ref) <= 1e-4

        # Mutable staticmethod wrapper on __torch_dispatch__ mutated via slot.__init__(...)
        td_slot = staticmethod(None)

        class _SMTDParam(nn.Parameter):
            __torch_dispatch__ = td_slot

        w_smtd = _SMTDParam(w_raw.clone(), requires_grad=False)
        with torch.no_grad():
            for _ in range(10):
                assert _max_diff(F.linear(x, w_smtd), ref) <= 1e-4

        td_slot.__init__(lambda *a, **kw: "td-slot-mutated")
        assert F.linear(x, w_smtd) == "td-slot-mutated"

        td_slot.__init__(None)
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_smtd), ref) <= 1e-4

        # 2. Dynamic Switch descriptor on __torch_function__ (single evaluation per call)
        tf_hits = []
        get_count = [0]

        class _TFSwitch:
            def __init__(self):
                self.enabled = False

            def __get__(self, inst, owner=None):
                get_count[0] += 1
                if not self.enabled:
                    return torch._C._disabled_torch_function_impl

                def _hook(func, types, args=(), kwargs=None):
                    tf_hits.append((func, types))
                    return "switch-tf-active"

                return _hook

        tf_switch = _TFSwitch()

        class _SwitchTFParam(nn.Parameter):
            __torch_function__ = tf_switch

        w_stf = _SwitchTFParam(w_raw.clone(), requires_grad=False)
        with torch.no_grad():
            for _ in range(10):
                assert _max_diff(F.linear(x, w_stf), ref) <= 1e-4
        assert tf_hits == []

        tf_switch.enabled = True
        get_before = get_count[0]
        assert F.linear(x, w_stf) == "switch-tf-active"
        assert tf_hits == [(F.linear, (_SwitchTFParam,))]
        assert get_count[0] - get_before == 1, "Switch.__get__ should be evaluated once per call"

        tf_switch.enabled = False
        get_before = get_count[0]
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_stf), ref) <= 1e-4
        assert get_count[0] - get_before == 1, "Disabled Switch.__get__ should be evaluated once per call"
        assert len(tf_hits) == 1

        # 3. Dynamic Switch descriptor on __torch_dispatch__
        td_hits = []

        class _TDSwitch:
            def __init__(self):
                self.enabled = False

            def __get__(self, inst, owner=None):
                if not self.enabled:
                    return None

                def _dispatch(func, types, args=(), kwargs=None):
                    td_hits.append(func)
                    return "switch-td-active"

                return _dispatch

        td_switch = _TDSwitch()

        class _SwitchTDParam(nn.Parameter):
            __torch_dispatch__ = td_switch

        w_std = _SwitchTDParam(w_raw.clone(), requires_grad=False)
        with torch.no_grad():
            for _ in range(10):
                assert _max_diff(F.linear(x, w_std), ref) <= 1e-4
        assert td_hits == []

        td_switch.enabled = True
        assert F.linear(x, w_std) == "switch-td-active"
        assert len(td_hits) == 1

        td_switch.enabled = False
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_std), ref) <= 1e-4
        assert len(td_hits) == 1

        # 4. Custom metaclass overriding __getattribute__ must not be stale-cached
        meta_enabled = [False]
        meta_hits = []

        def _meta_hook(func, types, args=(), kwargs=None):
            meta_hits.append(func)
            return "meta-hook-active"

        class _DynamicMeta(type(nn.Parameter)):
            def __getattribute__(cls, name):
                if name == "__torch_function__" and meta_enabled[0]:
                    return _meta_hook
                return super().__getattribute__(name)

        class _MetaParam(nn.Parameter, metaclass=_DynamicMeta):
            pass

        w_meta = _MetaParam(w_raw.clone(), requires_grad=False)
        with torch.no_grad():
            for _ in range(10):
                assert _max_diff(F.linear(x, w_meta), ref) <= 1e-4
        meta_enabled[0] = True
        assert F.linear(x, w_meta) == "meta-hook-active"
        assert meta_hits == [F.linear]
        meta_enabled[0] = False
        with torch.no_grad():
            assert _max_diff(F.linear(x, w_meta), ref) <= 1e-4
        _sync_device(dev)


def test_dynamic_descriptor_single_evaluation_and_exception_propagation():
    """P2-1: Dynamic descriptors evaluate strictly once and propagate ValueError once."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)
        ref = F.linear(x, w_raw)

        # Case A: 1st lookup returns disabled, 2nd lookup returns hook -> 1st call returns Tensor with calls == 1
        oneshot_calls = [0]

        class _OneShotSwitch:
            def __get__(self, inst, owner=None):
                oneshot_calls[0] += 1
                if oneshot_calls[0] == 1:
                    return torch._C._disabled_torch_function_impl
                return lambda *a, **kw: "second-hook"

        class _OneShotParam(nn.Parameter):
            __torch_function__ = _OneShotSwitch()

        w_one = _OneShotParam(w_raw.clone(), requires_grad=False)
        with torch.no_grad():
            y1 = F.linear(x, w_one)
        assert oneshot_calls[0] == 1, f"expected 1 descriptor eval on {dev}, got {oneshot_calls[0]}"
        assert isinstance(y1, torch.Tensor) and _max_diff(y1, ref) <= 1e-4

        y2 = F.linear(x, w_one)
        assert y2 == "second-hook"
        assert oneshot_calls[0] == 2

        # Case B: Descriptor raising ValueError on __torch_function__ evaluates strictly once
        err_calls = [0]

        class _RaisingTFDesc:
            def __get__(self, inst, owner=None):
                err_calls[0] += 1
                raise ValueError("tf-desc-boom")

        class _RaisingTFParam(nn.Parameter):
            __torch_function__ = _RaisingTFDesc()

        w_err = _RaisingTFParam(w_raw.clone(), requires_grad=False)
        for call in (lambda: F.linear(x, w_err), lambda: F.linear(x, w_err, bias=None)):
            err_calls[0] = 0
            with pytest.raises(ValueError, match="tf-desc-boom"):
                call()
            assert err_calls[0] == 1, f"expected 1 raising eval on {dev}, got {err_calls[0]}"

        # Case C: Descriptor raising ValueError on __torch_dispatch__ evaluates strictly once
        td_err_calls = [0]

        class _RaisingTDDesc:
            def __get__(self, inst, owner=None):
                td_err_calls[0] += 1
                raise ValueError("td-desc-boom")

        class _RaisingTDParam(nn.Parameter):
            __torch_dispatch__ = _RaisingTDDesc()

        w_td_err = _RaisingTDParam(w_raw.clone(), requires_grad=False)
        td_err_calls[0] = 0
        with pytest.raises(ValueError, match="td-desc-boom"):
            F.linear(x, w_td_err)
        assert td_err_calls[0] == 1, f"expected 1 raising __torch_dispatch__ eval on {dev}, got {td_err_calls[0]}"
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


def test_shared_enable_torch_function_instance_cross_thread_isolation():
    """P1-4: Sharing one _EnableTorchFunction instance across threads preserves each thread's depth."""
    for dev in _devices():
        x = torch.randn((4, 16), device=dev, dtype=torch.float32)
        w_raw = torch.randn((8, 16), device=dev, dtype=torch.float32)
        calls_by_tid = {}
        lock = threading.Lock()

        class _PerThreadParam(nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                tid = threading.get_ident()
                with lock:
                    calls_by_tid[tid] = calls_by_tid.get(tid, 0) + 1
                return super().__torch_function__(func, types, args, kwargs or {})

        w = _PerThreadParam(w_raw.clone(), requires_grad=False)
        shared_enabler = torch._C._EnableTorchFunction()

        a_entered = threading.Event()
        b_entered = threading.Event()
        a_exited = threading.Event()
        b_exited = threading.Event()
        results = {}
        errors = []

        def _thread_a():
            tid = threading.get_ident()
            try:
                with torch._C.DisableTorchFunctionSubclass():
                    with shared_enabler:
                        with torch.no_grad():
                            F.linear(x, w)
                        a_entered.set()
                        assert b_entered.wait(timeout=10)
                    # A exited shared_enabler FIRST while B is still inside ->
                    # A MUST restore depth=1 (suppressed)!
                    count_before = calls_by_tid.get(tid, 0)
                    with torch.no_grad():
                        F.linear(x, w)
                    results["a_inside_enabler"] = count_before
                    results["a_after_exit"] = calls_by_tid.get(tid, 0)
                    a_exited.set()
                    assert b_exited.wait(timeout=10)
            except Exception as exc:
                a_entered.set()
                a_exited.set()
                errors.append(("A", exc))

        def _thread_b():
            tid = threading.get_ident()
            try:
                assert a_entered.wait(timeout=10)
                with shared_enabler:
                    b_entered.set()
                    assert a_exited.wait(timeout=10)
                # B exited shared_enabler SECOND -> B MUST restore depth=0 (active)!
                count_before = calls_by_tid.get(tid, 0)
                with torch.no_grad():
                    F.linear(x, w)
                results["b_before"] = count_before
                results["b_after_exit"] = calls_by_tid.get(tid, 0)
                b_exited.set()
            except Exception as exc:
                b_entered.set()
                b_exited.set()
                errors.append(("B", exc))

        ta = threading.Thread(target=_thread_a)
        tb = threading.Thread(target=_thread_b)
        ta.start()
        tb.start()
        ta.join(timeout=15)
        tb.join(timeout=15)
        assert not errors, f"cross-thread errors on {dev}: {errors}"
        assert results["a_inside_enabler"] == 1
        assert results["a_after_exit"] == 1, "Thread A failed to restore depth=1 after shared exit"
        assert results["b_before"] == 0
        assert results["b_after_exit"] == 1, "Thread B failed to restore depth=0 after shared exit"
        _sync_device(dev)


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
    """Capabilities.accelerator() caches AVAILABLE queries and invalidates on all visibility env vars."""
    # Live jt.capability check: AVAILABLE is cached, negative states are never cached
    c1 = jt.capability.accelerator("cuda")
    c2 = jt.capability.accelerator("cuda")
    if c1.state is CapabilityState.AVAILABLE:
        assert c1 is c2
    else:
        assert c1 is not c2

    # Deterministic AVAILABLE caching across all visibility env vars on both CPU & CUDA runs
    with tempfile.TemporaryDirectory() as td:
        drv_file = os.path.join(td, "driver.version")
        with open(drv_file, "w", encoding="utf-8") as fh:
            fh.write("driver 1.0\n")
        probe = cap_mod._AcceleratorProbe(
            "cuda", drv_file, os.path.join(td, "dev*"),
            "has_cuda", "nvcc_path", "rebuild cuda",
        )
        caps = Capabilities(
            _FakeBuildConfig(backend="cuda", has_cuda=True, nvcc_path="/usr/bin/nvcc"),
            None, _MutableFakeCore(count=1), _FakeExtern(), _FakeLibraries(),
        )
        with mock.patch.dict(cap_mod.ACCELERATOR_PROBES, {"cuda": probe}):
            a1 = caps.accelerator("cuda")
            a2 = caps.accelerator("cuda")
            assert a1.state is CapabilityState.AVAILABLE
            assert a1 is a2

            for env_key in (
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "ASCEND_RT_VISIBLE_DEVICES",
            ):
                old_val = os.environ.get(env_key)
                try:
                    os.environ[env_key] = f"999_sentinel_{env_key}"
                    a3 = caps.accelerator("cuda")
                    assert a3 is not a1
                    assert a3.state is CapabilityState.AVAILABLE
                    a4 = caps.accelerator("cuda")
                    assert a4 is a3
                    if env_key == "CUDA_VISIBLE_DEVICES":
                        assert a3.evidence["CUDA_VISIBLE_DEVICES"] == f"999_sentinel_{env_key}"
                finally:
                    if old_val is None:
                        os.environ.pop(env_key, None)
                    else:
                        os.environ[env_key] = old_val


def test_capability_accelerator_cache_respects_monkeypatches_negative_states_and_probe_fields():
    """P2-2: Only AVAILABLE is cached; negative states, dynamic nodes, probe fields, and mocks stay fresh."""
    with tempfile.TemporaryDirectory() as td:
        drv_file = os.path.join(td, "driver.version")
        node_glob = os.path.join(td, "fake_dev[0-9]*")
        node_file = os.path.join(td, "fake_dev0")

        probe = cap_mod._AcceleratorProbe(
            "cuda", drv_file, node_glob,
            "has_cuda", "nvcc_path", "rebuild cuda",
        )
        core = _MutableFakeCore(count=1)
        caps = Capabilities(
            _FakeBuildConfig(backend="cuda", has_cuda=True, nvcc_path="/usr/bin/nvcc"),
            None, core, _FakeExtern(), _FakeLibraries(),
        )

        with mock.patch.dict(cap_mod.ACCELERATOR_PROBES, {"cuda": probe}):
            # 1. Negative state (ABSENT) is NOT cached: creating device node transitions immediately
            abs1 = caps.accelerator("cuda")
            abs2 = caps.accelerator("cuda")
            assert abs1.state is CapabilityState.ABSENT
            assert abs2.state is CapabilityState.ABSENT
            assert abs1 is not abs2

            # Dynamically create device node on disk without clearing cache or monkeypatching
            with open(node_file, "w", encoding="utf-8") as fh:
                fh.write("")
            avail1 = caps.accelerator("cuda")
            avail2 = caps.accelerator("cuda")
            assert avail1.state is CapabilityState.AVAILABLE
            assert avail1 is avail2
            assert avail1.evidence["device_nodes"] == 1

            # 2. Visible device count 0 -> DISABLED (also never cached)
            core.count = 0
            dis1 = caps.accelerator("cuda")
            dis2 = caps.accelerator("cuda")
            assert dis1.state is CapabilityState.DISABLED
            assert dis2.state is CapabilityState.DISABLED
            assert dis1 is not dis2

            core.count = 1
            assert caps.accelerator("cuda") is avail1

            # 3. Changing probe.compiler_path_flag / probe.rebuild_hint / probe.build_flag invalidates cache
            probe_diff_compiler = cap_mod._AcceleratorProbe(
                "cuda", drv_file, node_glob,
                "has_cuda", "hipcc_path", "rebuild cuda",
            )
            with mock.patch.dict(cap_mod.ACCELERATOR_PROBES, {"cuda": probe_diff_compiler}):
                c_comp = caps.accelerator("cuda")
                assert c_comp is not avail1
                assert "hipcc_path" in c_comp.evidence

            probe_diff_hint = cap_mod._AcceleratorProbe(
                "cuda", drv_file, node_glob,
                "has_cuda", "nvcc_path", "different rebuild hint",
            )
            with mock.patch.dict(cap_mod.ACCELERATOR_PROBES, {"cuda": probe_diff_hint}):
                c_hint = caps.accelerator("cuda")
                assert c_hint is not avail1

            # 4. Monkeypatching _read_first_line / _device_nodes / glob.glob / builtins.open bypasses cache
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

            with mock.patch.object(cap_mod, "_device_nodes", return_value=()):
                with mock.patch.object(cap_mod, "_read_first_line", return_value=""):
                    assert caps.accelerator("cuda").state is CapabilityState.ABSENT

            glob_calls = [0]

            def fake_glob(pattern):
                glob_calls[0] += 1
                return [node_file] * glob_calls[0]

            with mock.patch.object(glob, "glob", side_effect=fake_glob):
                g1 = caps.accelerator("cuda")
                g2 = caps.accelerator("cuda")
                assert g1.evidence["device_nodes"] == 1
                assert g2.evidence["device_nodes"] == 2

            with open(drv_file, "w", encoding="utf-8") as fh:
                fh.write("driver 2.0\n")
            open_calls = [0]
            real_open = builtins.open

            def counting_open(*args, **kwargs):
                open_calls[0] += 1
                return real_open(*args, **kwargs)

            with mock.patch.object(builtins, "open", side_effect=counting_open):
                _ = caps.accelerator("cuda")
                _ = caps.accelerator("cuda")
                assert open_calls[0] >= 2

            # 5. Cache stays bounded under many distinct env values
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

    # 6. FAILED state is never cached
    failed_caps = Capabilities(
        _FakeBuildConfig(backend="cuda", has_cuda=False, nvcc_path="/usr/local/cuda/bin/nvcc"),
        None, _MutableFakeCore(count=0), _FakeExtern(), _FakeLibraries(),
    )
    f1 = failed_caps.accelerator("cuda")
    f2 = failed_caps.accelerator("cuda")
    assert f1.state is CapabilityState.FAILED
    assert f2.state is CapabilityState.FAILED
    assert f1 is not f2
