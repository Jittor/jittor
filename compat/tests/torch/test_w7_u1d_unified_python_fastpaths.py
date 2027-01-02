"""Regression and single-path contract tests for Wave 7 Track U1D."""

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from jittor.compat.torch import foreach as compat_foreach
from jittor.compat.torch import frontend as compat_frontend
from jittor.compat.torch import functional as compat_functional
from jittor.compat.torch.installers import core as core_installer
from jittor.compat.torch.installers.nn import functional as nn_functional_installer
from jittor.compat.torch.installers.numerical import (
    complex as complex_installer,
    elementwise as elementwise_installer,
    linalg as linalg_installer,
)
from jittor.compat.torch.installers import tensor as tensor_installer
from jittor.compat.torch.installers.tensor import (
    arithmetic as arithmetic_installer,
    method_api as method_api_installer,
    shape_api as shape_api_installer,
)


def test_retired_python_dual_fastpath_symbols_absent():
    """Retired Python _CUDA_EAGER_* / _CE_* / _CUDA_FAST_NARROW dual branches stay absent."""
    retired = (
        (elementwise_installer, ("_CE_UNARY", "_CE_BINARY", "_CE_PROBED", "_probe_cuda_eager")),
        (complex_installer, ("_CE_UNARY_COMPLEX", "_CE_COMPLEX_PROBED")),
        (linalg_installer, ("_CE_UNARY_LINALG", "_CE_BITWISE_LINALG", "_CE_LINALG_PROBED", "_probe_linalg_eager")),
        (core_installer, ("_CUDA_EAGER_UNARY",)),
        (nn_functional_installer, ("_CUDA_EAGER_UNARY",)),
        (compat_functional, ("_CUDA_EAGER_WHERE",)),
        (compat_foreach, ("_try_staged_extrema",)),
        (arithmetic_installer, ("_CE_BINARY_LOGADDEXP", "_CE_BINARY_LOGADDEXP_PROBED")),
        (tensor_installer, ("_CUDA_EAGER_STACK",)),
        (method_api_installer, ("_CUDA_FAST_NARROW", "_CE_UNARY_METHOD", "_CE_COMPARE")),
        (shape_api_installer, ("_CUDA_EAGER_SUM_LASTDIM", "_CUDA_EAGER_SUM_PROBED")),
    )
    for mod, names in retired:
        for name in names:
            assert not hasattr(mod, name), f"{mod.__name__} still defines {name}"
    assert len(compat_frontend._get_clone_deps()) == 4


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unified_ops_parity_and_autograd(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    x = torch.tensor([-2.0, -0.5, 0.5, 2.0], device=device, dtype=torch.float32, requires_grad=True)
    y = torch.tensor([0.5, 1.5, 2.0, 0.25], device=device, dtype=torch.float32, requires_grad=True)

    out = (
        torch.exp(x)
        + torch.sqrt(x.abs() + 0.25)
        + torch.log1p(x.abs())
        + torch.reciprocal(x.abs() + 0.5)
        + torch.square(x)
        + torch.clamp(x, -1.0, 1.0)
        + torch.logaddexp(x, y)
        + torch.where(x > 0, x, y)
        + x.clone()
    )
    loss = out.sum(dim=-1)
    loss.backward()
    assert x.grad is not None and y.grad is not None
    assert torch.isfinite(x.grad).all().item()
    assert torch.isfinite(y.grad).all().item()

    with torch.no_grad():
        xb = torch.tensor([-1.5, 0.0, 1.5, 3.0], device=device, dtype=torch.bfloat16)
        assert torch.exp(xb).dtype is torch.bfloat16
        assert torch.sign(x).dtype is torch.float32
        assert torch.trunc(x).dtype is torch.float32
        assert torch.exp2(x).dtype is torch.float32
        assert torch.round(x).dtype is torch.float32
        assert torch.neg(x).dtype is torch.float32
        assert torch.div(x, y).dtype is torch.float32
        assert torch.div(x, y, rounding_mode="floor").dtype is torch.float32
        assert torch.remainder(x, y).dtype is torch.float32
        assert torch.pow(x.abs() + 0.5, y).dtype is torch.float32
        assert torch.eq(x, y).dtype is torch.bool
        assert torch.ne(x, y).dtype is torch.bool
        assert bool(torch.any(x > 0).item()) is True
        assert bool(torch.all(x > 0).item()) is False

        xi = torch.tensor([1, 2, 3, 4], device=device, dtype=torch.int64)
        np.testing.assert_array_equal(
            torch.bitwise_left_shift(xi, 2).cpu().numpy(), np.array([4, 8, 12, 16], dtype=np.int64)
        )
        np.testing.assert_array_equal(
            torch.bitwise_right_shift(xi, 1).cpu().numpy(), np.array([0, 1, 1, 2], dtype=np.int64)
        )

        st = torch.stack([x.detach(), y.detach()], dim=0)
        assert tuple(st.shape) == (2, 4)
        nw = st.narrow(1, 1, 2)
        assert tuple(nw.shape) == (2, 2)
        np.testing.assert_allclose(nw[0].cpu().numpy(), np.array([-0.5, 0.5], dtype=np.float32))

        a0 = x.detach().clone()
        a1 = y.detach().clone()
        torch._foreach_clamp_max_([a0, a1], 1.0)
        assert float(a0.max().item()) <= 1.0 and float(a1.max().item()) <= 1.0
        torch._foreach_maximum_([a0], [a1])
        np.testing.assert_allclose(a0.cpu().numpy(), np.maximum([-2.0, -0.5, 0.5, 1.0], [0.5, 1.0, 1.0, 0.25]))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unified_ops_respect_torch_function_and_dispatch_mode(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    seen_tf = []

    class TrackedTensor(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            seen_tf.append(func.__name__)
            return super().__torch_function__(func, types, args, kwargs or {})

    base = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    sub = base.as_subclass(TrackedTensor)
    _ = torch.exp(sub)
    _ = torch.logaddexp(sub, sub)
    _ = torch.clamp(sub, 0.0, 3.0)
    _ = torch.where(sub > 1.5, sub, sub)
    _ = torch.stack([sub, sub], dim=0)
    _ = sub.narrow(0, 1, 2)
    _ = sub.clone()
    assert {"exp", "logaddexp", "clamp", "where", "stack", "narrow", "clone"} <= set(seen_tf)

    seen_dm = []

    class RecordMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen_dm.append(str(func))
            return func(*args, **(kwargs or {}))

    with RecordMode():
        _ = base.clone()
        _ = torch.relu(base)
    assert len(seen_dm) >= 2


def test_unified_ops_meta_tensors():
    mx = torch.empty((3, 4), device="meta", dtype=torch.float32)
    my = torch.empty((3, 4), device="meta", dtype=torch.float32)
    mc = torch.empty((3, 4), device="meta", dtype=torch.bool)
    for out in (
        torch.exp(mx),
        torch.reciprocal(mx),
        torch.square(mx),
        torch.logaddexp(mx, my),
        torch.where(mc, mx, my),
        mx.clone(),
        mx.narrow(1, 1, 2),
    ):
        assert out.is_meta


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_exp_and_logaddexp_wrapper_subclass_and_single_tf_dispatch(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    def _unwrap(val):
        if isinstance(val, DispatchOnlyWrapper):
            return val.inner
        if isinstance(val, tuple):
            return tuple(_unwrap(v) for v in val)
        if isinstance(val, list):
            return [_unwrap(v) for v in val]
        return val

    dispatch_calls = []

    class DispatchOnlyWrapper(torch.Tensor):
        @staticmethod
        def __new__(cls, inner):
            return torch.Tensor._make_wrapper_subclass(
                cls,
                inner.shape,
                strides=inner.stride(),
                storage_offset=inner.storage_offset(),
                dtype=inner.dtype,
                device=inner.device,
                requires_grad=False,
            )

        def __init__(self, inner):
            self.inner = inner

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            dispatch_calls.append(str(func))
            out = func(*_unwrap(args), **{k: _unwrap(v) for k, v in (kwargs or {}).items()})
            return cls(out) if isinstance(out, torch.Tensor) else out

    a = torch.tensor([0.25, 0.75, 1.25, -0.5], device=device, dtype=torch.float32)
    b = torch.tensor([0.5, -0.25, 0.75, 1.5], device=device, dtype=torch.float32)
    wa = DispatchOnlyWrapper(a)
    wb = DispatchOnlyWrapper(b)

    out_exp = torch.exp(wa)
    out_lae = torch.logaddexp(wa, wb)
    assert isinstance(out_exp, DispatchOnlyWrapper)
    assert isinstance(out_lae, DispatchOnlyWrapper)
    np.testing.assert_allclose(out_exp.inner.cpu().numpy(), torch.exp(a).cpu().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_lae.inner.cpu().numpy(), torch.logaddexp(a, b).cpu().numpy(), rtol=1e-5, atol=1e-5)
    assert any("exp" in c for c in dispatch_calls)
    assert any("logaddexp" in c for c in dispatch_calls)

    # Verify plain-tensor TorchDispatchMode AND single __torch_function__ invocation under active mode
    tf_counts = {"exp": 0, "logaddexp": 0}
    dm_calls = []

    class CountingTFTensor(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func.__name__ in tf_counts:
                tf_counts[func.__name__] += 1
            return super().__torch_function__(func, types, args, kwargs or {})

    class CountingMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            dm_calls.append(str(func))
            return func(*args, **(kwargs or {}))

    with CountingMode():
        pe = torch.exp(a)
        pl = torch.logaddexp(a, b)
    np.testing.assert_allclose(pe.cpu().numpy(), torch.exp(a).cpu().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pl.cpu().numpy(), torch.logaddexp(a, b).cpu().numpy(), rtol=1e-5, atol=1e-5)
    assert any("exp" in c for c in dm_calls) and any("logaddexp" in c for c in dm_calls)

    dm_calls.clear()
    ta = a.as_subclass(CountingTFTensor)
    tb = b.as_subclass(CountingTFTensor)
    with CountingMode():
        te_out = torch.exp(ta)
        tl_out = torch.logaddexp(ta, tb)
    assert tf_counts["exp"] == 1, f"expected single __torch_function__ call for exp, got {tf_counts['exp']}"
    assert tf_counts["logaddexp"] == 1, f"expected single __torch_function__ call for logaddexp, got {tf_counts['logaddexp']}"
    assert any("exp" in c for c in dm_calls) and any("logaddexp" in c for c in dm_calls)
    np.testing.assert_allclose(te_out.cpu().numpy(), torch.exp(a).cpu().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tl_out.cpu().numpy(), torch.logaddexp(a, b).cpu().numpy(), rtol=1e-5, atol=1e-5)
