"""Comprehensive regression, parity, fallback, and leak tests for C++ compat dispatch fast paths.

Covers CPU and CUDA (fp32/fp16/bf16, no_grad and autograd backward), all fallback
triggers (__torch_function__, Module hooks, autocast, kwargs, mixed dtypes,
override_kernel, FX tracing, invalid args), and 10,000-iteration refcount & VRAM
leak stability on both normal and error paths.
"""

import gc
import sys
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


def test_torch_function_subclass_fallback():
    base = torch.randn(2, 4, 8)
    sub = base.as_subclass(_TrackingTensor)
    w = torch.randn(8, 8)
    b = torch.randn(8)

    def check_tf(op):
        _TrackingTensor.calls.clear()
        _ = op()
        assert len(_TrackingTensor.calls) >= 1, f"__torch_function__ was bypassed for {op}"

    # NativeOperation & __torch_function__-aware ops must invoke subclass __torch_function__
    check_tf(lambda: torch.mul(sub, sub))
    check_tf(lambda: torch.chunk(sub, 2, dim=-1))
    check_tf(lambda: torch.split(sub, 4, dim=-1))
    check_tf(lambda: torch.matmul(sub, w))
    check_tf(lambda: torch.bmm(sub, sub.transpose(1, 2)))
    check_tf(lambda: torch.squeeze(sub))
    check_tf(lambda: torch.unsqueeze(sub, 0))
    # Verify remaining shape ops fall back cleanly on Tensor subclasses
    assert torch.transpose(sub, 1, 2).shape == (2, 8, 4)
    assert torch.permute(sub, (0, 2, 1)).shape == (2, 8, 4)
    assert torch.reshape(sub, (2, 32)).shape == (2, 32)

    # Functional/compat C++ wrappers must cleanly fall back to Python on Tensor subclasses
    assert torch.add(sub, sub).shape == base.shape
    assert torch.sub(sub, sub).shape == base.shape
    assert torch.clamp(sub, -1.0, 1.0).shape == base.shape
    assert torch.where(base > 0, sub, base).shape == base.shape
    check_tf(lambda: torch.stack((sub, base), dim=0))
    assert (sub @ w).shape == (2, 4, 8)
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
