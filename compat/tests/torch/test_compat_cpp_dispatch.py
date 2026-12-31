"""Comprehensive regression, parity, fallback, and leak tests for C++ compat dispatch fast paths.

Covers CPU and CUDA (fp32/fp16/bf16, no_grad and autograd backward), all fallback
triggers (__torch_function__, Module hooks, autocast, kwargs, mixed dtypes,
override_kernel, FX tracing, invalid args), and 10,000-iteration refcount & VRAM
leak stability on both normal and error paths.
"""

import functools
import gc
import inspect
import sys
import threading
from _helpers.child_process import run_python_child
import pytest
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F
from jittor._runtime.dispatch import override_kernel


def _has_cuda():
    return bool(jt.has_cuda) and bool(jt.flags.use_cuda)


def _devices():
    devs = [torch.device("cpu")]
    if _has_cuda():
        devs.append(torch.device("cuda"))
    return devs


def _dtypes_for(dev):
    if dev.type == "cuda":
        return (torch.float32, torch.float16, torch.bfloat16)
    return (torch.float32,)


def _sync(dev):
    if dev.type == "cuda":
        jt.sync_all(True)
    else:
        jt.sync_all()


def _max_diff(a, b):
    return float((a.float() - b.float()).abs().max().item())


# ---------------------------------------------------------------------------
# 1. Core functional / tensor / module fast paths: forward + backward parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("ndim", [2, 3])
def test_linear_and_module_parity(use_bias, ndim):
    for dev in _devices():
        for dt in _dtypes_for(dev):
            tol = 1e-4 if dt == torch.float32 else 3e-2
            torch.manual_seed(11)
            shape = (8, 64) if ndim == 2 else (2, 8, 64)
            mod = nn.Linear(64, 48, bias=use_bias).to(device=dev, dtype=dt)
            x0 = torch.randn(*shape, device=dev, dtype=dt)

            # no_grad parity: nn.Linear vs F.linear vs manual matmul+bias
            with torch.no_grad():
                y_mod = mod(x0)
                y_fn = F.linear(x0, mod.weight, mod.bias)
                ref = (x0.float() @ mod.weight.float().transpose(0, 1))
                if use_bias:
                    ref = ref + mod.bias.float()
                ref = ref.to(dt)
                assert _max_diff(y_mod, y_fn) <= tol
                assert _max_diff(y_fn, ref) <= tol

            # grad backward parity
            x1 = x0.detach().clone().requires_grad_(True)
            w1 = mod.weight.detach().clone().requires_grad_(True)
            b1 = mod.bias.detach().clone().requires_grad_(True) if use_bias else None
            g_out = torch.randn_like(y_fn)

            y_fn_g = F.linear(x1, w1, b1)
            (y_fn_g * g_out).sum().backward()

            x2 = x0.detach().clone().requires_grad_(True)
            mod.zero_grad()
            y_mod_g = mod(x2)
            (y_mod_g * g_out).sum().backward()

            assert _max_diff(y_fn_g, y_mod_g) <= tol
            assert _max_diff(x1.grad, x2.grad) <= tol
            assert _max_diff(w1.grad, mod.weight.grad) <= tol
            if use_bias:
                assert _max_diff(b1.grad, mod.bias.grad) <= tol
            _sync(dev)


def test_matmul_bmm_at_parity():
    for dev in _devices():
        for dt in _dtypes_for(dev):
            tol = 1e-4 if dt == torch.float32 else 3e-2
            torch.manual_seed(12)
            # 2D
            a2 = torch.randn(16, 32, device=dev, dtype=dt, requires_grad=True)
            b2 = torch.randn(32, 24, device=dev, dtype=dt, requires_grad=True)
            with torch.no_grad():
                r_mm = torch.matmul(a2.detach(), b2.detach())
                r_at = a2.detach() @ b2.detach()
                ref2 = (a2.detach().float() @ b2.detach().float()).to(dt)
                assert _max_diff(r_mm, r_at) == 0.0
                assert _max_diff(r_mm, ref2) <= tol
            (torch.matmul(a2, b2) + (a2 @ b2)).sum().backward()
            assert a2.grad is not None and b2.grad is not None

            # 3D bmm
            a3 = torch.randn(4, 16, 32, device=dev, dtype=dt, requires_grad=True)
            b3 = torch.randn(4, 32, 24, device=dev, dtype=dt, requires_grad=True)
            with torch.no_grad():
                r_bmm = torch.bmm(a3.detach(), b3.detach())
                r_mm3 = torch.matmul(a3.detach(), b3.detach())
                assert _max_diff(r_bmm, r_mm3) <= tol
            torch.bmm(a3, b3).sum().backward()
            assert a3.grad is not None and b3.grad is not None

            # 4D matmul
            a4 = torch.randn(2, 4, 8, 16, device=dev, dtype=dt, requires_grad=True)
            b4 = torch.randn(2, 4, 16, 12, device=dev, dtype=dt, requires_grad=True)
            y4 = torch.matmul(a4, b4)
            y4.sum().backward()
            assert a4.grad is not None and b4.grad is not None
            _sync(dev)


def test_activations_norms_softmax_dropout_parity():
    for dev in _devices():
        for dt in _dtypes_for(dev):
            tol = 1e-4 if dt == torch.float32 else 3e-2
            torch.manual_seed(13)
            x0 = torch.randn(2, 8, 64, device=dev, dtype=dt)
            w = torch.randn(64, device=dev, dtype=dt)
            b = torch.randn(64, device=dev, dtype=dt)

            with torch.no_grad():
                # Test both finished (x0) and pending (x0 + 0.25) tensors
                for x in (x0, x0 + 0.25):
                    xf = x.float()
                    assert _max_diff(F.relu(x), torch.clamp(xf, min=0.0).to(dt)) <= tol
                    assert _max_diff(F.silu(x), (xf * torch.sigmoid(xf)).to(dt)) <= tol
                    # Softmax & log_softmax
                    sm = F.softmax(x, dim=-1)
                    lsm = F.log_softmax(x, dim=-1)
                    assert _max_diff(sm.float().sum(dim=-1), torch.ones(2, 8, device=dev)) <= 1e-2
                    assert _max_diff(torch.exp(lsm.float()), sm.float()) <= 2e-2
                    # GELU none & tanh
                    g_none = F.gelu(x, approximate="none")
                    g_tanh = F.gelu(x, approximate="tanh")
                    assert g_none.shape == x.shape and g_tanh.shape == x.shape
                    assert _max_diff(g_none, g_tanh) < 5e-2
                    # RMSNorm (single-round reference)
                    rms_out = F.rms_norm(x, (64,), w, 1e-6)
                    rms_ref = (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(dt)
                    assert _max_diff(rms_out, rms_ref) <= tol
                    # LayerNorm
                    ln_out = F.layer_norm(x, (64,), w, b, 1e-5)
                    mean = xf.mean(dim=-1, keepdim=True)
                    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
                    ln_ref = ((xf - mean) * torch.rsqrt(var + 1e-5) * w.float() + b.float()).to(dt)
                    assert _max_diff(ln_out, ln_ref) <= tol
                    # Dropout eval / p=0 identity
                    d0 = F.dropout(x, p=0.5, training=False)
                    d1 = F.dropout(x, p=0.0, training=True)
                    assert _max_diff(d0, x) == 0.0
                    assert _max_diff(d1, x) == 0.0

            # Autograd backward for all
            xg = x0.detach().clone().requires_grad_(True)
            wg = w.detach().clone().requires_grad_(True)
            bg = b.detach().clone().requires_grad_(True)
            loss = (
                F.relu(xg).sum()
                + F.silu(xg).sum()
                + F.gelu(xg, approximate="none").sum()
                + F.gelu(xg, approximate="tanh").sum()
                + F.softmax(xg, dim=-1).sum()
                + F.log_softmax(xg, dim=-1).sum()
                + F.rms_norm(xg, (64,), wg, 1e-6).sum()
                + F.layer_norm(xg, (64,), wg, bg, 1e-5).sum()
                + F.dropout(xg, p=0.5, training=False).sum()
            )
            loss.backward()
            assert xg.grad is not None and wg.grad is not None and bg.grad is not None
            assert torch.isfinite(xg.grad.float()).all().item()
            _sync(dev)


def test_conv1d_and_conv2d_parity():
    for dev in _devices():
        for dt in _dtypes_for(dev):
            tol = 1e-3 if dt == torch.float32 else 5e-2
            torch.manual_seed(14)

            # Conv2d
            c2 = nn.Conv2d(16, 24, 3, stride=1, padding=1, bias=True).to(device=dev, dtype=dt)
            x2 = torch.randn(2, 16, 10, 10, device=dev, dtype=dt)
            with torch.no_grad():
                y_m = c2(x2)
                y_f = F.conv2d(x2, c2.weight, c2.bias, stride=1, padding=1)
                assert _max_diff(y_m, y_f) <= tol
            x2g1 = x2.detach().clone().requires_grad_(True)
            c2.zero_grad()
            g2 = torch.randn_like(y_m)
            (c2(x2g1) * g2).sum().backward()
            x2g2 = x2.detach().clone().requires_grad_(True)
            w2g = c2.weight.detach().clone().requires_grad_(True)
            b2g = c2.bias.detach().clone().requires_grad_(True)
            (F.conv2d(x2g2, w2g, b2g, stride=1, padding=1) * g2).sum().backward()
            assert _max_diff(x2g1.grad, x2g2.grad) <= tol
            assert _max_diff(c2.weight.grad, w2g.grad) <= tol
            assert _max_diff(c2.bias.grad, b2g.grad) <= tol

            # Conv1d
            c1 = nn.Conv1d(16, 24, 3, stride=1, padding=1, bias=True).to(device=dev, dtype=dt)
            x1 = torch.randn(2, 16, 24, device=dev, dtype=dt)
            with torch.no_grad():
                y1_m = c1(x1)
                y1_f = F.conv1d(x1, c1.weight, c1.bias, stride=1, padding=1)
                assert _max_diff(y1_m, y1_f) <= tol
            x1g1 = x1.detach().clone().requires_grad_(True)
            c1.zero_grad()
            g1 = torch.randn_like(y1_m)
            (c1(x1g1) * g1).sum().backward()
            x1g2 = x1.detach().clone().requires_grad_(True)
            w1g = c1.weight.detach().clone().requires_grad_(True)
            b1g = c1.bias.detach().clone().requires_grad_(True)
            (F.conv1d(x1g2, w1g, b1g, stride=1, padding=1) * g1).sum().backward()
            assert _max_diff(x1g1.grad, x1g2.grad) <= tol
            assert _max_diff(c1.weight.grad, w1g.grad) <= tol
            assert _max_diff(c1.bias.grad, b1g.grad) <= tol
            _sync(dev)


def test_views_indexing_cat_stack_chunk_split_elementwise():
    for dev in _devices():
        for dt in _dtypes_for(dev):
            tol = 1e-5 if dt == torch.float32 else 2e-2
            torch.manual_seed(15)
            x = torch.randn(4, 8, 12, device=dev, dtype=dt)
            y = torch.randn(4, 8, 12, device=dev, dtype=dt)
            cond = (x > 0)

            for no_grad_mode in (True, False):
                ctx = torch.no_grad() if no_grad_mode else torch.enable_grad()
                with ctx:
                    xi = x.detach().clone().requires_grad_(not no_grad_mode)
                    yi = y.detach().clone().requires_grad_(not no_grad_mode)

                    # Views
                    v = xi.view(4, 96).reshape(4, 8, 12)
                    t = xi.transpose(1, 2).permute(0, 2, 1).contiguous()
                    u = xi.unsqueeze(1).squeeze(1)
                    assert _max_diff(v, xi) == 0.0
                    assert _max_diff(t, xi) == 0.0
                    assert _max_diff(u, xi) == 0.0

                    # Indexing (int, slice, tuple, ellipsis, None)
                    s1 = xi[1]
                    s2 = xi[:, 2:6, ::2]
                    s3 = xi[..., :6]
                    s4 = xi[:, None, 0, :]
                    assert s1.shape == (8, 12)
                    assert s2.shape == (4, 4, 6)
                    assert s3.shape == (4, 8, 6)
                    assert s4.shape == (4, 1, 12)

                    # Chunk & Split & Cat & Stack
                    c_parts = torch.chunk(xi, 3, dim=-1)
                    assert len(c_parts) == 3 and all(p.shape == (4, 8, 4) for p in c_parts)
                    assert _max_diff(torch.cat(c_parts, dim=-1), xi) == 0.0

                    sp_int = torch.split(xi, 5, dim=-1)
                    assert [p.shape[-1] for p in sp_int] == [5, 5, 2]
                    assert _max_diff(torch.cat(sp_int, dim=-1), xi) == 0.0

                    sp_list = torch.split(xi, [3, 4, 5], dim=-1)
                    assert [p.shape[-1] for p in sp_list] == [3, 4, 5]
                    assert _max_diff(torch.cat(sp_list, dim=-1), xi) == 0.0

                    st = torch.stack((xi, yi), dim=1)
                    assert st.shape == (4, 2, 8, 12)
                    assert _max_diff(st[:, 0], xi) == 0.0
                    assert _max_diff(st[:, 1], yi) == 0.0

                    # Elementwise
                    a_op = xi + yi
                    a_fn = torch.add(xi, yi)
                    m_op = xi * yi
                    m_fn = torch.mul(xi, yi)
                    sub_fn = torch.sub(xi, yi)
                    wh = torch.where(cond, xi, yi)
                    cl = torch.clamp(xi, -0.5, 0.5)
                    assert _max_diff(a_op, a_fn) <= tol
                    assert _max_diff(m_op, m_fn) <= tol
                    assert _max_diff(sub_fn, xi - yi) <= tol
                    assert float(cl.float().max().item()) <= 0.5 + 1e-3
                    assert float(cl.float().min().item()) >= -0.5 - 1e-3

                    if not no_grad_mode:
                        loss = (v.sum() + t.sum() + u.sum() + s1.sum() + s2.sum()
                                + s3.sum() + s4.sum() + st.sum() + a_fn.sum()
                                + m_fn.sum() + sub_fn.sum() + wh.sum() + cl.sum()
                                + sum(p.sum() for p in c_parts)
                                + sum(p.sum() for p in sp_int))
                        loss.backward()
                        assert xi.grad is not None and yi.grad is not None
            _sync(dev)


# ---------------------------------------------------------------------------
# 2. Grad-mode context manager & decorator semantics (nesting, recursion, errors)
# ---------------------------------------------------------------------------

def test_grad_mode_reentrant_nesting_and_exceptions():
    assert torch.is_grad_enabled() is True

    # Deep nesting > 8 levels (tests C++ bitstack)
    def recurse(depth):
        if depth == 0:
            assert torch.is_grad_enabled() is False
            with torch.enable_grad():
                assert torch.is_grad_enabled() is True
            assert torch.is_grad_enabled() is False
            return 42
        with torch.no_grad():
            assert torch.is_grad_enabled() is False
            return recurse(depth - 1)

    assert recurse(16) == 42
    assert torch.is_grad_enabled() is True

    # Decorator form + recursion
    @torch.no_grad()
    def fact(n):
        assert torch.is_grad_enabled() is False
        return 1 if n <= 1 else n * fact(n - 1)

    assert fact(6) == 720
    assert torch.is_grad_enabled() is True

    # Exception unwinding restores previous state
    with pytest.raises(RuntimeError, match="boom"):
        with torch.no_grad():
            assert torch.is_grad_enabled() is False
            with torch.enable_grad():
                assert torch.is_grad_enabled() is True
                raise RuntimeError("boom")
    assert torch.is_grad_enabled() is True

    # inference_mode
    with torch.inference_mode():
        assert torch.is_grad_enabled() is False
    assert torch.is_grad_enabled() is True


# ---------------------------------------------------------------------------
# 3. Fallback triggers: __torch_function__, hooks, autocast, kwargs, overrides
# ---------------------------------------------------------------------------

class _TrackingTensor(torch.Tensor):
    calls = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls.append(getattr(func, "__name__", str(func)))
        kwargs = {} if kwargs is None else kwargs
        unwrapped_args = [
            a.as_subclass(torch.Tensor) if isinstance(a, _TrackingTensor) else (
                tuple(e.as_subclass(torch.Tensor) if isinstance(e, _TrackingTensor) else e for e in a)
                if isinstance(a, (tuple, list)) else a
            )
            for a in args
        ]
        unwrapped_kw = {
            k: v.as_subclass(torch.Tensor) if isinstance(v, _TrackingTensor) else v
            for k, v in kwargs.items()
        }
        return func(*unwrapped_args, **unwrapped_kw)


class _SentinelTensor(torch.Tensor):
    calls = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", str(func))
        cls.calls.append(name)
        return f"intercept:{name}"


def test_torch_function_subclass_fallback():
    base = torch.randn(2, 4, 8)
    sub = base.as_subclass(_TrackingTensor)
    w = torch.randn(8, 8)
    b = torch.randn(8)

    # Sentinel interception check: every accelerated op must invoke __torch_function__
    # and return its sentinel value with exact call count == 1.
    xs = torch.randn(4, 4).as_subclass(_SentinelTensor)
    w4 = torch.randn(4, 4)
    x4s = torch.randn(1, 4, 6, 6).as_subclass(_SentinelTensor)
    x3s = torch.randn(1, 4, 8).as_subclass(_SentinelTensor)
    w2c = torch.randn(4, 4, 3, 3)
    w1c = torch.randn(4, 4, 3)
    cond = (torch.randn(4, 4) > 0)

    sentinel_cases = [
        ("add", lambda: torch.add(xs, w4)),
        ("mul", lambda: torch.mul(xs, w4)),
        ("clamp", lambda: torch.clamp(xs, -1.0, 1.0)),
        ("where", lambda: torch.where(cond, xs, w4)),
        ("stack", lambda: torch.stack((xs, w4), dim=0)),
        ("chunk", lambda: torch.chunk(xs, 2, dim=0)),
        ("split", lambda: torch.split(xs, 2, dim=0)),
        ("matmul", lambda: torch.matmul(xs, w4)),
        ("bmm", lambda: torch.bmm(x3s, torch.randn(1, 8, 4))),
        ("__matmul__", lambda: xs @ w4),
        ("linear", lambda: F.linear(xs, w4)),
        ("relu", lambda: F.relu(xs)),
        ("silu", lambda: F.silu(xs)),
        ("gelu", lambda: F.gelu(xs)),
        ("softmax", lambda: F.softmax(xs, dim=-1)),
        ("log_softmax", lambda: F.log_softmax(xs, dim=-1)),
        ("rms_norm", lambda: F.rms_norm(xs, (4,))),
        ("layer_norm", lambda: F.layer_norm(xs, (4,))),
        ("dropout", lambda: F.dropout(xs, 0.5, False)),
        ("conv2d", lambda: F.conv2d(x4s, w2c)),
        ("conv1d", lambda: F.conv1d(x3s, w1c)),
        ("view", lambda: xs.view(16)),
        ("reshape", lambda: xs.reshape(16)),
        ("transpose", lambda: xs.transpose(0, 1)),
        ("permute", lambda: xs.permute(1, 0)),
        ("unsqueeze", lambda: xs.unsqueeze(0)),
        ("squeeze", lambda: xs.squeeze()),
        ("contiguous", lambda: xs.contiguous()),
    ]
    for expected_name, op in sentinel_cases:
        _SentinelTensor.calls.clear()
        out = op()
        assert out == f"intercept:{expected_name}", f"{expected_name}: got {out!r}"
        assert _SentinelTensor.calls == [expected_name], f"{expected_name}: calls={_SentinelTensor.calls!r}"

    # Verify pass-through subclass unwrapping still computes valid shapes end-to-end
    assert F.linear(sub, w, b).shape == (2, 4, 8)
    assert F.relu(sub).shape == base.shape
    assert F.silu(sub).shape == base.shape
    assert F.gelu(sub).shape == base.shape
    assert F.softmax(sub, dim=-1).shape == base.shape
    assert F.rms_norm(sub, (8,), torch.ones(8), 1e-6).shape == base.shape
    assert F.layer_norm(sub, (8,), torch.ones(8), torch.zeros(8), 1e-5).shape == base.shape
    assert F.dropout(sub, p=0.5, training=False).shape == base.shape


def test_module_hooks_and_global_hooks_fallback():
    events = []
    mod = nn.Linear(8, 8)
    x = torch.randn(2, 8)

    h1 = mod.register_forward_pre_hook(lambda m, inp: events.append("pre"))
    h2 = mod.register_forward_hook(lambda m, inp, out: events.append("post"))
    _ = mod(x)
    assert events == ["pre", "post"]
    h1.remove()
    h2.remove()

    # Global hooks must toggle C++ bypass and restore cleanly on removal
    events.clear()
    gh = nn.modules.module.register_module_forward_hook(lambda m, inp, out: events.append("global"))
    try:
        _ = mod(x)
        assert events == ["global"]
    finally:
        gh.remove()

    events.clear()
    _ = mod(x)
    assert events == []


def test_exotic_kwargs_mixed_dtypes_and_errors():
    for dev in _devices():
        a = torch.randn(4, 8, device=dev)
        b = torch.randn(4, 8, device=dev)
        # alpha != 1
        assert _max_diff(torch.add(a, b, alpha=2.5), a + 2.5 * b) < 1e-5
        # out= kwarg
        out = torch.empty_like(a)
        torch.add(a, b, out=out)
        assert _max_diff(out, a + b) < 1e-5
        # Tensor min/max in clamp
        lo = torch.full_like(a, -0.25)
        hi = torch.full_like(a, 0.25)
        assert _max_diff(torch.clamp(a, min=lo, max=hi), torch.clamp(a, -0.25, 0.25)) < 1e-5
        # Mixed dtype promotion (float32 + int64)
        idx = torch.ones(4, 8, device=dev, dtype=torch.int64)
        mixed = torch.add(a, idx)
        assert mixed.dtype == torch.float32
        assert _max_diff(mixed, a + 1.0) < 1e-5
        # Grouped conv2d / conv1d + padding="same"
        x2 = torch.randn(2, 8, 8, 8, device=dev)
        w2 = torch.randn(8, 4, 3, 3, device=dev)
        y2 = F.conv2d(x2, w2, padding="same", groups=2)
        assert y2.shape == (2, 8, 8, 8)
        x1 = torch.randn(2, 8, 12, device=dev)
        w1 = torch.randn(8, 4, 3, device=dev)
        y1 = F.conv1d(x1, w1, padding="same", groups=2)
        assert y1.shape == (2, 8, 12)
        # Softmax with explicit dtype kwarg
        if dev.type == "cuda":
            xh = torch.randn(2, 8, device=dev, dtype=torch.bfloat16)
            sm32 = F.softmax(xh, dim=-1, dtype=torch.float32)
            assert sm32.dtype == torch.float32
        # Non-contiguous view + negative slice step fallback
        nc = a.transpose(0, 1)
        assert not nc.is_contiguous()
        assert nc.contiguous().is_contiguous()
        # Invalid args raise proper exceptions
        with pytest.raises((ValueError, RuntimeError)):
            F.gelu(a, approximate="not_a_mode")
        with pytest.raises((IndexError, RuntimeError)):
            _ = a.transpose(0, 99)
        _sync(dev)


def test_clamp_override_precedes_top_level_and_method_shortcuts():
    import os
    from jittor._runtime.dispatch import dispatch_context

    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    calls = []

    def sentinel(x, lo, hi):
        calls.append((lo, hi))
        return x

    with torch.no_grad():
        x = torch.tensor([-2., 0.5, 3.], device=device)
        x.sync()
        backend = dispatch_context(x).backend
        assert torch.clamp(x, 0., 1.).tolist() == [0., 0.5, 1.]
        with override_kernel("clamp", backend, sentinel):
            results = (torch.clamp(x, 0., 1.), torch.clip(x, 0., 1.), x.clamp(0., 1.))
            assert calls == [(0., 1.)] * 3
        assert torch.clamp(x, 0., 1.).tolist() == [0., 0.5, 1.]
        for result in results:
            assert result.tolist() == [-2., 0.5, 3.]


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required for autocast & CUDA override_kernel")
def test_cuda_autocast_and_override_kernel_respected():
    dev = torch.device("cuda")
    x = torch.randn(4, 16, 32, device=dev, dtype=torch.float32)
    w = torch.randn(32, 32, device=dev, dtype=torch.float32)
    b = torch.randn(32, device=dev, dtype=torch.float32)

    # Autocast must NOT be bypassed by C++ fast paths
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y_lin = F.linear(x, w, b)
        y_mm = torch.matmul(x, w.transpose(0, 1))
        assert y_lin.dtype == torch.bfloat16
        assert y_mm.dtype == torch.bfloat16

    # override_kernel must be honored (never skipped by C++ fast path)
    called = {"softmax": 0, "conv2d": 0, "gelu": 0}

    def custom_softmax(a, log=False, zero_all_neg_inf=False, dim=-1):
        called["softmax"] += 1
        return jt.exp(a - a.max(dim, keepdims=True)) / jt.exp(a - a.max(dim, keepdims=True)).sum(dim, keepdims=True)

    with override_kernel("nn.softmax", "cuda", custom_softmax):
        _ = F.softmax(x, dim=-1)
    assert called["softmax"] == 1

    def custom_gelu(a, approximate="none"):
        called["gelu"] += 1
        return a * 0.5

    xg = x.detach().clone().requires_grad_(True)
    with override_kernel("nn.gelu.training", "cuda", custom_gelu):
        out = F.gelu(xg)
        assert _max_diff(out, xg * 0.5) < 1e-5
    assert called["gelu"] == 1

    x2 = torch.randn(1, 8, 6, 6, device=dev)
    w2 = torch.randn(8, 8, 3, 3, device=dev)
    def custom_conv2d(inp, weight, bias, stride, padding, dilation, groups, **kwargs):
        called["conv2d"] += 1
        return jt.zeros((inp.shape[0], weight.shape[0], inp.shape[2], inp.shape[3]), dtype=inp.dtype)

    with override_kernel("conv2d", "cuda", custom_conv2d):
        out_c = F.conv2d(x2, w2, padding=1)
        assert float(out_c.abs().max().item()) == 0.0
    assert called["conv2d"] == 1

    # Also test override_kernel(..., None) disables fast path cleanly
    with override_kernel("conv2d", "cuda", None):
        out_generic = F.conv2d(x2, w2, padding=1)
        assert out_generic.shape == (1, 8, 6, 6)
    _sync(dev)


def test_fx_symbolic_trace_preserved():
    class TinyMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 8)
            self.lin2 = nn.Linear(8, 8)
        def forward(self, x):
            y = self.lin(x)
            return self.lin2(torch.mul(y, y)) + x

    m = TinyMod()
    gm = torch.fx.symbolic_trace(m)
    x = torch.randn(2, 8)
    assert _max_diff(gm(x), m(x)) < 1e-5


# ---------------------------------------------------------------------------
# 4. 10,000-iteration refcount stability & GPU VRAM leak test (normal + error)
# ---------------------------------------------------------------------------

def test_10k_iter_refcount_and_vram_leak_free():
    dev = torch.device("cuda") if _has_cuda() else torch.device("cpu")
    torch.manual_seed(20)

    x = torch.randn(2, 8, 32, device=dev)
    y = torch.randn(2, 8, 32, device=dev)
    cond = (x > 0)
    w = torch.randn(32, 32, device=dev)
    b = torch.randn(32, device=dev)
    lin = nn.Linear(32, 32, bias=True).to(dev)
    c2 = nn.Conv2d(8, 8, 3, padding=1).to(dev)
    c1 = nn.Conv1d(8, 8, 3, padding=1).to(dev)
    x2 = torch.randn(1, 8, 6, 6, device=dev)
    x1 = torch.randn(1, 8, 16, device=dev)
    nw = torch.ones(32, device=dev)
    nb = torch.zeros(32, device=dev)
    id_mod = nn.Identity()

    def step():
        with torch.no_grad():
            _ = F.linear(x, w, b)
            _ = lin(x)
            _ = torch.matmul(x, w)
            _ = x @ w
            _ = torch.bmm(x, x.transpose(1, 2))
            _ = F.silu(x)
            _ = F.gelu(x, approximate="none")
            _ = F.gelu(x, approximate="tanh")
            _ = F.relu(x)
            _ = F.softmax(x, dim=-1)
            _ = F.layer_norm(x, (32,), nw, nb, 1e-5)
            _ = F.rms_norm(x, (32,), nw, 1e-6)
            _ = F.dropout(x, p=0.5, training=False)
            _ = F.conv2d(x2, c2.weight, c2.bias, padding=1)
            _ = c2(x2)
            _ = F.conv1d(x1, c1.weight, c1.bias, padding=1)
            _ = c1(x1)
            _ = torch.stack((x, y), dim=0)
            _ = torch.chunk(x, 2, dim=-1)
            _ = torch.split(x, 16, dim=-1)
            _ = x.view(2, 256).reshape(2, 8, 32)
            _ = x.transpose(1, 2).permute(0, 2, 1).contiguous()
            _ = x.unsqueeze(1).squeeze(1)
            _ = x[:, 1:4, :8]
            _ = x + y
            _ = x * y
            _ = torch.add(x, y)
            _ = torch.mul(x, y)
            _ = torch.where(cond, x, y)
            _ = torch.clamp(x, -1.0, 1.0)
            _ = id_mod(x)

    # Warmup (stabilize lazy caches, JIT ops, freelist, pool)
    for _ in range(100):
        step()
    _sync(dev)
    gc.collect()

    tracked = [x, y, cond, w, b, lin, c2, c1, x2, x1, nw, nb, id_mod]
    rc_before = [sys.getrefcount(o) for o in tracked]
    vram_before = torch.cuda.memory_allocated() if dev.type == "cuda" else 0

    # 10,000 iterations of fast-path dispatch (flush periodically to bound queue)
    for i in range(10000):
        with torch.no_grad():
            _ = F.linear(x, w, b)
            _ = lin(x)
            _ = x @ w
            _ = F.silu(x)
            _ = F.gelu(x, approximate="tanh")
            _ = F.relu(x)
            _ = F.softmax(x, dim=-1)
            _ = F.rms_norm(x, (32,), nw, 1e-6)
            _ = F.layer_norm(x, (32,), nw, nb, 1e-5)
            _ = F.dropout(x, p=0.5, training=False)
            _ = F.conv2d(x2, c2.weight, c2.bias, padding=1)
            _ = c1(x1)
            _ = torch.chunk(x, 2, dim=-1)
            _ = torch.stack((x, y), dim=0)
            _ = x.transpose(1, 2)
            _ = x[:, :4, :8]
            _ = torch.add(x, y)
            _ = torch.where(cond, x, y)
            _ = torch.clamp(x, -1.0, 1.0)
            _ = id_mod(x)
        if (i + 1) % 500 == 0:
            _sync(dev)

    _ = None
    _sync(dev)
    gc.collect()

    rc_after = [sys.getrefcount(o) for o in tracked]
    vram_after = torch.cuda.memory_allocated() if dev.type == "cuda" else 0

    assert rc_after == rc_before, f"Refcount leak detected! before={rc_before} after={rc_after}"
    assert vram_after == vram_before, f"CUDA VRAM leak detected! delta={vram_after - vram_before} B"

    # Also verify error-path refcount stability (2,000 iterations)
    rc_err_before = [sys.getrefcount(o) for o in tracked]
    for _ in range(2000):
        try:
            _ = x.transpose(0, 99)
        except Exception:
            pass
        try:
            _ = F.gelu(x, approximate="bad")
        except Exception:
            pass
    gc.collect()
    rc_err_after = [sys.getrefcount(o) for o in tracked]
    assert rc_err_after == rc_err_before, f"Error-path refcount leak! before={rc_err_before} after={rc_err_after}"


# ---------------------------------------------------------------------------
# 5. Regression tests for Pass-1 review findings (P0-1 .. P2-3)
# ---------------------------------------------------------------------------

def test_module_call_cpp_exceptions_do_not_abort_subprocess():
    """P0-1: C++ exceptions in nn.Module.__call__ translate to Python errors (never SIGABRT)."""
    cases = [
        (
            "custom_module_value_error",
            "import torch, torch.nn as nn\n"
            "class Bad(nn.Module):\n"
            "    def forward(self, x):\n"
            "        raise ValueError('boom_from_forward')\n"
            "m = Bad()\n"
            "for _ in range(3):\n"
            "    try:\n"
            "        m(torch.randn(2, 2))\n"
            "        raise AssertionError('expected ValueError')\n"
            "    except ValueError as e:\n"
            "        assert str(e) == 'boom_from_forward'\n",
        ),
        (
            "linear_shape_mismatch_warmed",
            "import torch, torch.nn as nn\n"
            "m = nn.Linear(4, 3)\n"
            "_ = m(torch.randn(2, 4))\n"
            "try:\n"
            "    m(torch.randn(2, 5))\n"
            "    raise AssertionError('expected shape error')\n"
            "except (ValueError, RuntimeError):\n"
            "    pass\n",
        ),
    ]
    if _has_cuda():
        cases.append((
            "cuda_conv2d_mixed_device_warmed",
            "import torch, torch.nn as nn\n"
            "m = nn.Conv2d(3, 4, 3, padding=1).cuda()\n"
            "with torch.no_grad():\n"
            "    _ = m(torch.randn(1, 3, 8, 8, device='cuda'))\n"
            "    try:\n"
            "        y = m(torch.randn(1, 3, 8, 8))\n"
            "        y.sync()\n"
            "        raise AssertionError('expected device mismatch')\n"
            "    except RuntimeError:\n"
            "        pass\n",
        ))
    for label, code in cases:
        proc = run_python_child(["-c", code], env={"JITTOR_TORCH_SHIM": "1"})
        assert proc.returncode == 0, (
            f"Subprocess {label} aborted/failed (rc={proc.returncode})\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required to test CPU-under-CUDA and mixed-device Conv")
def test_conv2d_conv1d_cpu_under_cuda_and_mixed_device():
    """P0-2: FP32/FP16/BF16 Conv2d/Conv1d never route CPU or mixed-device operands to cuDNN."""
    for replay in (0, 1):
        with jt.flag_scope(auto_graph_replay=replay):
            c2_cpu = nn.Conv2d(3, 4, 3, padding=1)
            x2_cpu = torch.randn(2, 3, 8, 8)
            with torch.no_grad():
                for _ in range(3):
                    y2 = c2_cpu(x2_cpu)
                    assert y2.device.type == "cpu" and tuple(y2.shape) == (2, 4, 8, 8)
                    y2.sync()
            c1_cpu = nn.Conv1d(3, 4, 3, padding=1)
            x1_cpu = torch.randn(2, 3, 8)
            with torch.no_grad():
                for _ in range(3):
                    y1 = c1_cpu(x1_cpu)
                    assert y1.device.type == "cpu" and tuple(y1.shape) == (2, 4, 8)
                    y1.sync()

            c2_cuda = nn.Conv2d(3, 4, 3, padding=1).cuda()
            with torch.no_grad():
                _ = c2_cuda(torch.randn(1, 3, 8, 8, device="cuda"))
                with pytest.raises(RuntimeError):
                    bad = c2_cuda(torch.randn(1, 3, 8, 8))
                    bad.sync()


def test_materialized_zero_op_views_preserve_requires_grad_and_version():
    """P1-1: Materialized zero-op views preserve requires_grad and shared logical _version."""
    view_ops = [
        ("transpose", lambda t: t.transpose(0, 1)),
        ("permute", lambda t: t.permute(1, 0)),
        ("slice", lambda t: t[:, 1:3]),
        ("chunk", lambda t: torch.chunk(t, 2, dim=0)[0]),
        ("split", lambda t: torch.split(t, 2, dim=0)[0]),
        ("view", lambda t: t.view(2, 8)),
        ("reshape", lambda t: t.reshape(2, 8)),
        ("unsqueeze", lambda t: t.unsqueeze(0)),
    ]
    for dev in _devices():
        for op_name, fn in view_ops:
            x = torch.randn(4, 4, device=dev, requires_grad=True)
            x.sync()
            assert x._version == 0
            with torch.no_grad():
                v = fn(x)
                assert v.requires_grad is True, f"{dev} {op_name}: lost requires_grad"
                assert v._version == 0 and x._version == 0
                v.add_(1.0)
                assert x._version == 1 and v._version == 1, (
                    f"{dev} {op_name}: version mismatch x={x._version} v={v._version}"
                )
        _sync(dev)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required for CUDA inference override checks")
def test_cuda_inference_kernel_overrides_honored_before_and_after_warmup():
    """P1-2: override_kernel on inference providers wins on finished & pending inputs even after warmup."""
    dev = torch.device("cuda")
    x = torch.randn(4, 16, device=dev)
    w = torch.ones(16, device=dev)
    b = torch.zeros(16, device=dev)
    x.sync()
    w.sync()
    b.sync()

    with torch.no_grad():
        _ = F.gelu(x)
        _ = F.layer_norm(x, (16,), w, b)
        _ = F.silu(x)
        _ = F.rms_norm(x, (16,), w)

    hits = {"gelu": 0, "ln": 0, "silu": 0, "rms": 0}

    def custom_gelu(t, approximate="none"):
        hits["gelu"] += 1
        return t * 0.0 + 7.0

    def custom_ln(t, normalized_shape, weight=None, bias=None, eps=1e-5):
        hits["ln"] += 1
        return t * 0.0 + 11.0

    def custom_silu(t, inplace=False):
        hits["silu"] += 1
        return t * 0.0 + 13.0

    def custom_rms(t, weight, eps):
        hits["rms"] += 1
        return t * 0.0 + 17.0

    with torch.no_grad():
        with override_kernel("nn.gelu.inference", "cuda", custom_gelu):
            assert float(F.gelu(x).mean().item()) == 7.0
            assert float(F.gelu(x + 1.0).mean().item()) == 7.0
        assert hits["gelu"] == 2
        assert abs(float(F.gelu(x).mean().item()) - 7.0) > 1.0

        with override_kernel("nn.layer_norm.inference", "cuda", custom_ln):
            assert float(F.layer_norm(x, (16,), w, b).mean().item()) == 11.0
            assert float(F.layer_norm(x + 1.0, (16,), w, b).mean().item()) == 11.0
        assert hits["ln"] == 2
        assert abs(float(F.layer_norm(x, (16,), w, b).mean().item()) - 11.0) > 1.0

        with override_kernel("nn.silu", "cuda", custom_silu):
            assert float(F.silu(x).mean().item()) == 13.0
            assert float(F.silu(x + 1.0).mean().item()) == 13.0
        assert hits["silu"] == 2

        x_bf = x.to(torch.bfloat16)
        w_bf = w.to(torch.bfloat16)
        x_bf.sync()
        w_bf.sync()
        with override_kernel("nn.rms_norm.single_round.inference", "cuda", custom_rms):
            assert float(F.rms_norm(x_bf, (16,), w_bf).float().mean().item()) == 17.0
            assert float(F.rms_norm(x_bf + 1.0, (16,), w_bf).float().mean().item()) == 17.0
        assert hits["rms"] == 2
    _sync(dev)


def test_shared_grad_mode_ctx_cross_thread_isolation():
    """P1-3: Sharing a single grad-mode context manager across threads never corrupts TLS state."""
    for factory in (torch.no_grad, torch.enable_grad, torch.inference_mode):
        ctx = factory()
        entered_main = threading.Event()
        entered_worker = threading.Event()
        exited_main = threading.Event()
        worker_after = {}

        def worker():
            torch.set_grad_enabled(False)
            entered_main.wait()
            with ctx:
                entered_worker.set()
                exited_main.wait()
            worker_after["grad"] = torch.is_grad_enabled()

        t = threading.Thread(target=worker)
        t.start()
        assert torch.is_grad_enabled() is True
        with ctx:
            entered_main.set()
            entered_worker.wait()
        main_after = torch.is_grad_enabled()
        exited_main.set()
        t.join()
        assert main_after is True, f"{factory.__name__}: main_after={main_after}"
        assert worker_after["grad"] is False, f"{factory.__name__}: worker_after={worker_after}"


def test_duplicate_positional_and_keyword_arguments_raise_type_error():
    """P1-4: Duplicate positional + keyword arguments raise TypeError (never silently override)."""
    for dev in _devices():
        x2 = torch.randn(4, 4, device=dev)
        x4 = torch.randn(1, 4, 6, 6, device=dev)
        w2 = torch.randn(4, 4, 3, 3, device=dev)
        x3 = torch.randn(1, 4, 8, device=dev)
        w1 = torch.randn(4, 4, 3, device=dev)
        dup_calls = [
            lambda: F.relu(x2, True, inplace=False),
            lambda: F.silu(x2, True, inplace=False),
            lambda: F.dropout(x2, 0.3, p=0.0),
            lambda: F.gelu(x2, "none", approximate="tanh"),
            lambda: F.softmax(x2, 0, dim=1),
            lambda: F.log_softmax(x2, 0, dim=1),
            lambda: torch.clamp(x2, None, 2, min=1),
            lambda: torch.stack((x2, x2), 0, dim=0),
            lambda: torch.chunk(x2, 2, chunks=2),
            lambda: torch.split(x2, 2, split_size_or_sections=2),
            lambda: F.layer_norm(x2, (4,), None, weight=None),
            lambda: F.rms_norm(x2, (4,), None, weight=None),
            lambda: F.conv2d(x4, w2, None, bias=None),
            lambda: F.conv1d(x3, w1, None, bias=None),
        ]
        for fn in dup_calls:
            with pytest.raises(TypeError):
                fn()
        _sync(dev)


def test_cpp_descriptors_have_inspectable_signatures():
    """P2-2: inspect.signature() succeeds on all C++ METH_FASTCALL descriptors."""
    from jittor.compat.torch.native_api import NativeOperation

    descriptors = [
        nn.Module.__call__,
        NativeOperation.__call__,
        torch.Tensor.__matmul__,
        torch.Tensor.view,
        torch.Tensor.reshape,
        torch.Tensor.transpose,
        torch.Tensor.permute,
        torch.Tensor.unsqueeze,
        torch.Tensor.squeeze,
        torch.Tensor.contiguous,
        F.dropout,
        F.relu,
        F.silu,
        F.gelu,
        F.softmax,
        F.log_softmax,
        F.rms_norm,
        F.layer_norm,
        F.conv2d,
        F.conv1d,
        F.linear,
        torch.add,
        torch.clamp,
        torch.where,
        torch.stack,
        torch.chunk,
        torch.split,
        torch.no_grad,
        torch.enable_grad,
        torch.inference_mode,
    ]
    for obj in descriptors:
        sig = inspect.signature(obj)
        assert sig is not None


def test_basic_indexing_none_axis_strides_match_pytorch():
    """P2-3 / Pass-2 P2-1: Inserted None-axis strides match PyTorch across materialized, pending, and grad tensors."""
    def _check_all(t):
        assert t[None].stride() == (8, 4, 1), t[None].stride()
        assert t[:, None, :].stride() == (4, 4, 1), t[:, None, :].stride()
        assert t[:, :, None].stride() == (4, 1, 1), t[:, :, None].stride()
        assert t[None, None].stride() == (8, 8, 4, 1), t[None, None].stride()
        assert t[:, None, ::2].stride() == (4, 4, 2), t[:, None, ::2].stride()
        assert t[::2, None, :].stride() == (8, 4, 1), t[::2, None, :].stride()
        assert t[0, None, :].stride() == (4, 1), t[0, None, :].stride()
        assert t[None, 0, :].stride() == (8, 1), t[None, 0, :].stride()

    for dev in _devices():
        # 1. Materialized under no_grad (zero-op path)
        x_mat = torch.arange(8, device=dev).reshape(2, 4)
        x_mat.sync()
        with torch.no_grad():
            _check_all(x_mat)
        # 2. Pending under no_grad (GetitemOp graph path)
        with torch.no_grad():
            x_pend = (x_mat + 1).reshape(2, 4)
            _check_all(x_pend)
        # 3. Grad-enabled materialized & pending (GetitemOp graph path)
        xg_mat = torch.randn(2, 4, device=dev, requires_grad=True)
        xg_mat.sync()
        _check_all(xg_mat)
        xg_pend = xg_mat * 2.0
        _check_all(xg_pend)
        _sync(dev)


# ---------------------------------------------------------------------------
# 6. Regression tests for Pass-2 review findings (P1-1 .. P1-5)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_cuda(), reason="CUDA required for isolated RMSNorm override subprocess test")
def test_rms_norm_override_works_in_isolated_fresh_process():
    """Pass-2 P1-1: RMSNorm override detection uses canonical provider identity, independent of call order."""
    code = (
        "import torch, torch.nn.functional as F\n"
        "from jittor._runtime.dispatch import override_kernel\n"
        "x = torch.randn(4, 16, device='cuda', dtype=torch.bfloat16)\n"
        "w = torch.ones(16, device='cuda', dtype=torch.bfloat16)\n"
        "x.sync(); w.sync()\n"
        "hits = [0]\n"
        "def custom_rms(t, weight, eps):\n"
        "    hits[0] += 1\n"
        "    return t * 0.0 + 17.0\n"
        "with torch.no_grad():\n"
        "    _ = F.rms_norm(x, (16,), w)\n"
        "    with override_kernel('nn.rms_norm.single_round.inference', 'cuda', custom_rms):\n"
        "        y_fin = F.rms_norm(x, (16,), w)\n"
        "        y_pend = F.rms_norm(x + 1.0, (16,), w)\n"
        "        assert float(y_fin.float().mean().item()) == 17.0, y_fin.float().mean().item()\n"
        "        assert float(y_pend.float().mean().item()) == 17.0, y_pend.float().mean().item()\n"
        "    assert hits[0] == 2, hits\n"
        "    assert abs(float(F.rms_norm(x, (16,), w).float().mean().item()) - 17.0) > 1.0\n"
    )
    proc = run_python_child(["-c", code], env={"JITTOR_TORCH_SHIM": "1"})
    assert proc.returncode == 0, f"Isolated RMSNorm override failed:\n{proc.stdout}\n{proc.stderr}"


def test_dynamic_conv1d_conv2d_getattribute_not_bypassed():
    """Pass-2 P1-2: Warmed Conv1d/Conv2d shortcuts never bypass dynamic __getattribute__ or property weights."""
    class DynamicConv1d(nn.Conv1d):
        def __getattribute__(self, name):
            val = super().__getattribute__(name)
            if name == "weight":
                return torch.zeros_like(val)
            return val

    class DynamicConv2d(nn.Conv2d):
        def __getattribute__(self, name):
            val = super().__getattribute__(name)
            if name == "weight":
                return torch.zeros_like(val)
            return val

    for dev in _devices():
        c1 = DynamicConv1d(4, 4, 3, padding=1, bias=False).to(dev)
        c2 = DynamicConv2d(4, 4, 3, padding=1, bias=False).to(dev)
        with torch.no_grad():
            c1.weight.fill_(1.0)
            c2.weight.fill_(1.0)
        x1 = torch.ones(2, 4, 8, device=dev)
        x2 = torch.ones(2, 4, 6, 6, device=dev)
        for no_grad in (True, False):
            ctx = torch.no_grad() if no_grad else torch.enable_grad()
            with ctx:
                for _ in range(4):
                    y1 = c1(x1)
                    y2 = c2(x2)
                    assert float(y1.abs().max().item()) == 0.0, f"{dev} Conv1d no_grad={no_grad} bypassed __getattribute__"
                    assert float(y2.abs().max().item()) == 0.0, f"{dev} Conv2d no_grad={no_grad} bypassed __getattribute__"
        _sync(dev)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required for SiLU functools.wraps override test")
def test_silu_override_with_functools_wraps_honored():
    """Pass-2 P1-3: SiLU override detection uses provider identity, not __name__."""
    from jittor.backends.cuda.kernels.nn.silu_cuda import _silu_no_grad_cuda

    dev = torch.device("cuda")
    x = torch.randn(4, 16, device=dev, dtype=torch.bfloat16)
    x.sync()
    with torch.no_grad():
        _ = F.silu(x)

    hits = [0]

    @functools.wraps(_silu_no_grad_cuda)
    def wrapped_silu(t, inplace=False):
        hits[0] += 1
        return t * 0.0 + 19.0

    with torch.no_grad():
        with override_kernel("nn.silu", "cuda", wrapped_silu):
            assert float(F.silu(x).float().mean().item()) == 19.0
            assert float(F.silu(x + 1.0).float().mean().item()) == 19.0
        assert hits[0] == 2
        assert abs(float(F.silu(x).float().mean().item()) - 19.0) > 1.0
    _sync(dev)


class _DeclineTensor(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return NotImplemented


def test_torch_function_returning_not_implemented_raises_type_error():
    """Pass-2 P1-4: __torch_function__ returning NotImplemented raises TypeError instead of executing fallback."""
    xd = torch.randn(4, 4).as_subclass(_DeclineTensor)
    w = torch.randn(4, 4)
    x4d = torch.randn(1, 4, 6, 6).as_subclass(_DeclineTensor)
    x3d = torch.randn(1, 4, 8).as_subclass(_DeclineTensor)
    w2 = torch.randn(4, 4, 3, 3)
    w1 = torch.randn(4, 4, 3)
    cond = (torch.randn(4, 4) > 0)

    declined_ops = [
        lambda: torch.add(xd, w),
        lambda: torch.mul(xd, w),
        lambda: torch.clamp(xd, -1.0, 1.0),
        lambda: torch.where(cond, xd, w),
        lambda: torch.stack((xd, w), dim=0),
        lambda: torch.chunk(xd, 2, dim=0),
        lambda: torch.split(xd, 2, dim=0),
        lambda: torch.matmul(xd, w),
        lambda: xd @ w,
        lambda: F.linear(xd, w),
        lambda: F.relu(xd),
        lambda: F.silu(xd),
        lambda: F.gelu(xd),
        lambda: F.softmax(xd, dim=-1),
        lambda: F.log_softmax(xd, dim=-1),
        lambda: F.rms_norm(xd, (4,)),
        lambda: F.layer_norm(xd, (4,)),
        lambda: F.dropout(xd, p=0.5, training=False),
        lambda: F.conv2d(x4d, w2),
        lambda: F.conv1d(x3d, w1),
        lambda: xd.view(16),
        lambda: xd.reshape(16),
        lambda: xd.transpose(0, 1),
        lambda: xd.permute(1, 0),
        lambda: xd.unsqueeze(0),
        lambda: xd.squeeze(),
        lambda: xd.contiguous(),
    ]
    for fn in declined_ops:
        with pytest.raises(TypeError):
            fn()


def test_dropout_pytorch_signature_defaults_and_inplace():
    """Pass-2 P1-5: F.dropout follows PyTorch (input, p=0.5, training=True, inplace=False) contract."""
    sig = inspect.signature(F.dropout)
    assert list(sig.parameters.keys()) == ["input", "p", "training", "inplace"]
    assert sig.parameters["p"].default == 0.5
    assert sig.parameters["training"].default is True
    assert sig.parameters["inplace"].default is False

    for dev in _devices():
        x = torch.ones(8, device=dev)
        # Default training=True with p=1.0 must zero out
        assert float(F.dropout(x, p=1.0).sum().item()) == 0.0
        # Positional (input, p, training, inplace)
        assert float(F.dropout(x, 1.0, True, False).sum().item()) == 0.0
        # Duplicate positional + keyword 'training' must raise TypeError
        with pytest.raises(TypeError):
            F.dropout(x, 1.0, True, training=False)
        # inplace=False kwarg accepted cleanly
        assert float(F.dropout(x, p=0.0, training=False, inplace=False).sum().item()) == 8.0
        assert float(F.dropout(x, p=0.5, training=False, inplace=False).sum().item()) == 8.0
        # inplace=True zeroes in-place during training
        x_ip = torch.ones(8, device=dev)
        out_ip = F.dropout(x_ip, p=1.0, training=True, inplace=True)
        assert out_ip is x_ip
        assert float(x_ip.sum().item()) == 0.0

        # Pass-3 P1-1: training must be strictly bool (positional & keyword, even when p=0.0)
        for bad_train in (None, 0, 1, "false"):
            with pytest.raises(TypeError):
                F.dropout(x, p=0.5, training=bad_train)
            with pytest.raises(TypeError):
                F.dropout(x, p=0.0, training=bad_train)
            with pytest.raises(TypeError):
                F.dropout(x, p=1.0, training=bad_train)
            with pytest.raises(TypeError):
                F.dropout(x, 0.5, bad_train)
            with pytest.raises(TypeError):
                F.dropout(x, 0.0, bad_train)
        # p validation parity with PyTorch 2.11
        with pytest.raises(RuntimeError):
            F.dropout(x, p=float("nan"), training=False)
        with pytest.raises(RuntimeError):
            F.dropout(x, p=float("nan"), training=True)
        for bad_p in (-0.1, 1.1, float("inf")):
            with pytest.raises(ValueError):
                F.dropout(x, p=bad_p, training=False)
        for bad_p_type in (None, "0.5"):
            with pytest.raises(TypeError):
                F.dropout(x, p=bad_p_type, training=False)
        assert F.dropout(x, p=False, training=True) is x
        assert F.dropout(x, p=True, training=False) is x
        # inplace follows truthiness as in PyTorch 2.11
        assert F.dropout(x, p=0.5, training=False, inplace=0) is x
        assert F.dropout(x, p=0.5, training=False, inplace=None) is x

        # Pass-3 P2-1: Non-floating dtypes match PyTorch 2.11 matrix on CPU & CUDA
        for dt in (torch.int64, torch.int32, torch.uint8, torch.bool):
            for tr in (False, True):
                for prob in (0.0, 0.5, 1.0):
                    for ip in (False, True):
                        t = torch.ones(16, dtype=dt, device=dev)
                        if not tr or prob == 0.0:
                            out = F.dropout(t, p=prob, training=tr, inplace=ip)
                            assert out is t and out.dtype == dt
                        elif prob == 1.0:
                            out = F.dropout(t, p=prob, training=tr, inplace=ip)
                            assert out.dtype == dt
                            assert (out is t) == ip
                            assert int(out.to(torch.int64).sum().item()) == 0
                        else:
                            expected_exc = NotImplementedError if (dev.type == "cuda" and not ip) else RuntimeError
                            with pytest.raises(expected_exc):
                                F.dropout(t, p=prob, training=tr, inplace=ip)

        # Pass-4 P1-1: inplace __bool__ evaluated strictly once and never swallows exceptions
        class _FlipBool:
            def __init__(self, first=False):
                self.calls = 0
                self.val = first

            def __bool__(self):
                self.calls += 1
                v = self.val
                self.val = not self.val
                return v

        class _BoomBool:
            def __init__(self):
                self.calls = 0

            def __bool__(self):
                self.calls += 1
                raise RuntimeError("boom-inplace")

        # Stateful __bool__: must run once and must NOT flip False->True to mutate x
        for call_kwargs in (
            dict(p=1.0, training=True),
            dict(p=0.0, training=True),
            dict(p=0.5, training=False),
        ):
            fb = _FlipBool(False)
            x_fb = torch.ones(8, device=dev)
            out_fb = F.dropout(x_fb, inplace=fb, **call_kwargs)
            assert fb.calls == 1
            assert float(x_fb.sum().item()) == 8.0
            if call_kwargs["p"] == 1.0:
                assert out_fb is not x_fb
                assert float(out_fb.sum().item()) == 0.0
            else:
                assert out_fb is x_fb

        fb_pos = _FlipBool(False)
        x_fb_pos = torch.ones(8, device=dev)
        out_fb_pos = F.dropout(x_fb_pos, 1.0, True, fb_pos)
        assert fb_pos.calls == 1
        assert out_fb_pos is not x_fb_pos
        assert float(x_fb_pos.sum().item()) == 8.0

        fb_true = _FlipBool(True)
        x_fb_true = torch.ones(8, device=dev)
        out_fb_true = F.dropout(x_fb_true, p=1.0, training=True, inplace=fb_true)
        assert fb_true.calls == 1
        assert out_fb_true is x_fb_true
        assert float(x_fb_true.sum().item()) == 0.0

        # F.relu / F.silu also must not double-evaluate custom __bool__ or swallow exceptions on inplace
        for act_fn in (F.relu, F.silu):
            fb_act = _FlipBool(True)
            x_act = torch.tensor([-1.0, 2.0], device=dev)
            out_act = act_fn(x_act, inplace=fb_act)
            assert fb_act.calls == 1
            assert out_act.shape == x_act.shape
            with pytest.raises(RuntimeError, match="boom-inplace"):
                act_fn(x_act, inplace=_BoomBool())

        # Raising __bool__ & ambiguous multi-element tensor inplace must propagate even on identity paths
        for bad_call in (
            lambda: F.dropout(x, p=0.5, training=False, inplace=_BoomBool()),
            lambda: F.dropout(x, p=0.0, training=True, inplace=_BoomBool()),
            lambda: F.dropout(x, 0.5, False, _BoomBool()),
            lambda: F.dropout(x, 0.0, True, _BoomBool()),
            lambda: F.dropout(x, p=0.5, training=None, inplace=_BoomBool()),
            lambda: F.dropout(x, p=float("nan"), training=None, inplace=_BoomBool()),
        ):
            with pytest.raises(RuntimeError, match="boom-inplace"):
                bad_call()
        # p out-of-range check still precedes inplace __bool__ (matching PyTorch 2.11)
        boom_after_p = _BoomBool()
        with pytest.raises(ValueError):
            F.dropout(x, p=-0.1, training=False, inplace=boom_after_p)
        assert boom_after_p.calls == 0

        ambig = torch.tensor([1, 0], device=dev)
        for bad_ambig in (
            lambda: F.dropout(x, p=0.5, training=False, inplace=ambig),
            lambda: F.dropout(x, p=0.0, training=True, inplace=ambig),
            lambda: F.dropout(x, 0.5, False, ambig),
            lambda: F.dropout(x, 0.0, True, ambig),
        ):
            with pytest.raises(RuntimeError):
                bad_ambig()
        assert F.dropout(x, p=0.5, training=False, inplace=torch.tensor([1], device=dev)) is x

        # Pass-4 P2-1: Empty tensors return input unchanged without version bump or dtype error
        empty_dtypes = (torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.uint8, torch.bool)
        for dt in empty_dtypes:
            for tr in (False, True):
                for prob in (0.0, 0.5, 1.0):
                    for ip in (False, True):
                        et = torch.empty((0, 4), dtype=dt, device=dev)
                        v0 = et._version
                        out_e = F.dropout(et, p=prob, training=tr, inplace=ip)
                        assert out_e is et
                        assert et._version == v0
                        assert out_e.dtype == dt

        # Empty float32 requires_grad leaf & non-leaf return input unchanged without leaf-inplace error
        for kind in ("leaf", "nonleaf"):
            for tr in (False, True):
                for prob in (0.0, 0.5, 1.0):
                    for ip in (False, True):
                        base = torch.empty((0, 4), dtype=torch.float32, device=dev, requires_grad=True)
                        et = base if kind == "leaf" else (base * 2.0)
                        v0 = et._version
                        out_e = F.dropout(et, p=prob, training=tr, inplace=ip)
                        assert out_e is et
                        assert et._version == v0
                        assert out_e.requires_grad is True

        # Argument validation still runs before the empty-tensor early return
        e0 = torch.empty((0, 4), dtype=torch.float32, device=dev)
        with pytest.raises(ValueError):
            F.dropout(e0, p=-0.1)
        with pytest.raises(TypeError):
            F.dropout(e0, p=0.5, training=None)
        with pytest.raises(RuntimeError):
            F.dropout(e0, p=float("nan"), training=True)
        with pytest.raises(RuntimeError, match="boom-inplace"):
            F.dropout(e0, p=0.5, training=True, inplace=_BoomBool())
        _sync(dev)


def test_canonical_rms_norm_impls_import_error_fallback():
    """Pass-3 P2-2: Missing CUDA RMSNorm provider swallows ImportError cleanly without ModuleNotFoundError."""
    import builtins
    from unittest import mock
    from jittor.compat.torch.installers.nn import functional as fn_mod

    orig_import = builtins.__import__
    triggered = [False]

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "jittor.backends.cuda.kernels.nn" and fromlist and "rms_norm_cuda" in fromlist:
            triggered[0] = True
            raise ImportError("simulated unavailable CUDA rms_norm provider")
        return orig_import(name, globals, locals, fromlist, level)

    saved_cache = fn_mod._CANONICAL_RMS_NORM_IMPLS
    try:
        fn_mod._CANONICAL_RMS_NORM_IMPLS = None
        with mock.patch.object(builtins, "__import__", side_effect=fake_import):
            res = fn_mod._get_canonical_rms_norm_impls()
        assert triggered[0] is True
        assert res == (None, None, None)
    finally:
        fn_mod._CANONICAL_RMS_NORM_IMPLS = saved_cache
