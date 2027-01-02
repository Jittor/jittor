"""Regression tests for torch.clamp / clip / clamp_min / clamp_max contracts."""

import math
from typing import ClassVar

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _gfn_name(tensor):
    gfn = tensor.grad_fn
    return type(gfn).__name__ if gfn is not None else None


@pytest.mark.parametrize("device", _DEVICES)
def test_clamp_bool_scalar_rejected_and_tensor_allowed(device):
    b = torch.tensor([False, True], dtype=torch.bool, device=device)
    lo_b = torch.tensor([True, False], dtype=torch.bool, device=device)

    for call in (
        lambda: torch.clamp(b, min=False),
        lambda: torch.clamp(b, max=True),
        lambda: torch.clamp(b, False, True),
        lambda: torch.clip(b, False, True),
        lambda: torch.clamp_min(b, False),
        lambda: torch.clamp_max(b, True),
        lambda: b.clamp(False, True),
        lambda: b.clamp_min(False),
        lambda: b.clamp_max(True),
        lambda: b.clone().clamp_(False, True),
        lambda: b.clone().clamp_min_(False),
        lambda: b.clone().clamp_max_(True),
    ):
        with pytest.raises(NotImplementedError):
            call()

    # Bool input with Tensor bounds is allowed and preserves bool dtype.
    res_clamp = torch.clamp(b, lo_b)
    assert res_clamp.dtype == torch.bool
    assert res_clamp.cpu().tolist() == [True, True]

    res_min = torch.clamp_min(b, lo_b)
    assert res_min.dtype == torch.bool
    assert res_min.cpu().tolist() == [True, True]

    res_max = torch.clamp_max(b, lo_b)
    assert res_max.dtype == torch.bool
    assert res_max.cpu().tolist() == [False, False]

    assert b.clamp_min(lo_b).cpu().tolist() == [True, True]
    assert b.clamp_max(lo_b).cpu().tolist() == [False, False]

    b_ip = b.clone()
    assert b_ip.clamp_(lo_b) is b_ip
    assert b_ip.dtype == torch.bool
    assert b_ip.cpu().tolist() == [True, True]

    # Float and integer inputs accept bool scalar bounds.
    xf = torch.tensor([-1.0, 2.0], dtype=torch.float32, device=device)
    rf = torch.clamp(xf, min=True)
    assert rf.dtype == torch.float32
    assert rf.cpu().tolist() == [1.0, 2.0]

    xi = torch.tensor([-2, 0, 2], dtype=torch.int32, device=device)
    ri = torch.clamp(xi, False, True)
    assert ri.dtype == torch.int32
    assert ri.cpu().tolist() == [0, 0, 1]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_clamp_complex_rejected_without_silent_cast(device, dtype):
    zc = torch.tensor([1 + 2j, -3 + 4j], dtype=dtype, device=device)
    empty_c = torch.empty(0, dtype=dtype, device=device)
    bound_f = torch.tensor([0.0, 0.0], dtype=torch.float32, device=device)

    for call in (
        lambda: torch.clamp(zc, -1.0, 1.0),
        lambda: torch.clip(zc, -1.0, 1.0),
        lambda: torch.clamp_min(zc, 0.0),
        lambda: torch.clamp_max(zc, 0.0),
        lambda: zc.clamp(-1.0, 1.0),
        lambda: zc.clamp_min(0.0),
        lambda: zc.clamp_max(0.0),
        lambda: zc.clone().clamp_(-1.0, 1.0),
        lambda: zc.clone().clamp_min_(0.0),
        lambda: zc.clone().clamp_max_(0.0),
        lambda: torch.clamp(zc, bound_f),
        lambda: torch.clamp(empty_c, -1.0, 1.0),
    ):
        with pytest.raises(NotImplementedError, match="complex"):
            call()

    xf = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device)
    with pytest.raises(NotImplementedError):
        torch.clamp(xf, zc)
    with pytest.raises(RuntimeError):
        torch.clamp(xf, 1 + 2j)


@pytest.mark.parametrize("device", _DEVICES)
def test_clamp_no_bounds_and_mixed_bounds_errors(device):
    x = torch.tensor([1.0, 2.0], device=device)
    lo = torch.tensor([-1.0, -1.0], device=device)
    hi = torch.tensor([2.5, 2.5], device=device)
    out = torch.empty_like(x)

    for call in (
        lambda: torch.clamp(x),
        lambda: torch.clip(x),
        lambda: x.clamp(),
        lambda: x.clip(),
        lambda: x.clone().clamp_(),
        lambda: x.clone().clip_(),
        lambda: torch.clamp(x, min=None, max=None),
        lambda: x.clamp(min=None),
        lambda: x.clamp(max=None),
        lambda: torch.clamp(x, out=out),
    ):
        with pytest.raises(RuntimeError, match="At least one of 'min' or 'max' must not be None"):
            call()

    for call in (
        lambda: torch.clamp(1.0, 0.0, 2.0),
        lambda: torch.clamp_min(1.0, 0.0),
        lambda: torch.clamp_max(1.0, 2.0),
        lambda: torch.clamp_min(x, None),
        lambda: torch.clamp_max(x, None),
        lambda: x.clamp_min(None),
        lambda: x.clamp_max(None),
        lambda: x.clone().clamp_min_(None),
        lambda: x.clone().clamp_max_(None),
        lambda: torch.clamp(x, lo, 2.5),
        lambda: torch.clamp(x, -1.0, hi),
        lambda: torch.clip(x, lo, 2.5),
        lambda: x.clamp(lo, 2.5),
        lambda: x.clamp(-1.0, hi),
        lambda: x.clone().clamp_(lo, 2.5),
        lambda: torch.clamp(x, min=lo, max=2.5),
    ):
        with pytest.raises(TypeError):
            call()


@pytest.mark.parametrize("device", _DEVICES)
def test_clamp_out_overload_and_method_keywords(device):
    x = torch.tensor([-2.0, 0.5, 3.0], dtype=torch.float32, device=device)
    lo = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32, device=device)
    hi = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device=device)

    out = torch.empty(3, dtype=torch.float32, device=device)
    assert torch.clamp(x, -1.0, 1.0, out=out) is out
    assert out.cpu().tolist() == [-1.0, 0.5, 1.0]

    out_t = torch.empty(3, dtype=torch.float32, device=device)
    assert torch.clamp(x, lo, hi, out=out_t) is out_t
    assert out_t.cpu().tolist() == [-1.0, 0.5, 1.0]

    out_clip = torch.empty(3, dtype=torch.float32, device=device)
    assert torch.clip(x, -1.0, 1.0, out=out_clip) is out_clip
    assert out_clip.cpu().tolist() == [-1.0, 0.5, 1.0]

    out_min = torch.empty(3, dtype=torch.float32, device=device)
    assert torch.clamp_min(x, min=0.0, out=out_min) is out_min
    assert out_min.cpu().tolist() == [0.0, 0.5, 3.0]

    out_min_t = torch.empty(3, dtype=torch.float32, device=device)
    assert torch.clamp_min(x, lo, out=out_min_t) is out_min_t
    assert out_min_t.cpu().tolist() == [-1.0, 0.5, 3.0]

    out_max = torch.empty(3, dtype=torch.float32, device=device)
    assert torch.clamp_max(x, max=1.0, out=out_max) is out_max
    assert out_max.cpu().tolist() == [-2.0, 0.5, 1.0]

    out_max_t = torch.empty(3, dtype=torch.float32, device=device)
    assert torch.clamp_max(x, hi, out=out_max_t) is out_max_t
    assert out_max_t.cpu().tolist() == [-2.0, 0.5, 1.0]

    # Empty out buffer is resized to match output shape.
    out_empty = torch.empty(0, dtype=torch.float32, device=device)
    assert torch.clamp(x, -1.0, 1.0, out=out_empty) is out_empty
    assert list(out_empty.shape) == [3]
    assert out_empty.cpu().tolist() == [-1.0, 0.5, 1.0]

    # Self-aliased out=x writes cleanly.
    x_self = x.clone()
    assert torch.clamp(x_self, -1.0, 1.0, out=x_self) is x_self
    assert x_self.cpu().tolist() == [-1.0, 0.5, 1.0]

    # Exact dtype enforcement on out=.
    for bad_dtype in (torch.float64, torch.int64):
        bad_out = torch.empty(3, dtype=bad_dtype, device=device)
        with pytest.raises(RuntimeError):
            torch.clamp(x, -1.0, 1.0, out=bad_out)

    # Autograd rejection for out= when grad is enabled; allowed under no_grad.
    x_rg = x.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="out="):
        torch.clamp(x_rg, -1.0, 1.0, out=out)
    out_rg = torch.empty(3, dtype=torch.float32, device=device, requires_grad=True)
    with pytest.raises(RuntimeError, match="out="):
        torch.clamp(x, -1.0, 1.0, out=out_rg)
    with torch.no_grad():
        assert torch.clamp(x_rg, -1.0, 1.0, out=out) is out
        assert out.cpu().tolist() == [-1.0, 0.5, 1.0]
        assert not out.requires_grad
        assert torch.clamp(x, -1.0, 1.0, out=out_rg) is out_rg
        assert out_rg.requires_grad

    # Tensor methods accept min=/max= keywords and reject out=.
    assert x.clamp_min(min=0.0).cpu().tolist() == [0.0, 0.5, 3.0]
    assert x.clamp_max(max=1.0).cpu().tolist() == [-2.0, 0.5, 1.0]
    with pytest.raises(TypeError):
        x.clamp(-1.0, 1.0, out=out)
    with pytest.raises(TypeError):
        x.clamp_min(0.0, out=out)
    with pytest.raises(TypeError):
        x.clamp_max(1.0, out=out)

    # In-place dtype promotion failure (int32 + float bounds, bool + int tensor)
    # and in-place shape expansion rejection.
    xi = torch.tensor([-2, 0, 2], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError):
        xi.clamp_(-0.5, 1.5)
    xb = torch.tensor([False, True], dtype=torch.bool, device=device)
    with pytest.raises(RuntimeError):
        xb.clamp_(torch.tensor([0, 1], dtype=torch.int64, device=device))
    x_small = torch.zeros(2, device=device)
    with pytest.raises(RuntimeError):
        x_small.clamp_(torch.zeros(3, 2, device=device))


@pytest.mark.parametrize("device", _DEVICES)
def test_clamp_family_grad_fn_names_and_values(device):
    cases = [
        ("clamp_scalar_both", lambda x, lo, hi: torch.clamp(x, -1.0, 1.0), "ClampBackward1", [0.0, 1.0, 1.0, 1.0, 0.0], None, None),
        ("clamp_scalar_min", lambda x, lo, hi: torch.clamp(x, min=-1.0), "ClampBackward1", [0.0, 1.0, 1.0, 1.0, 1.0], None, None),
        ("clamp_scalar_max", lambda x, lo, hi: torch.clamp(x, max=1.0), "ClampBackward1", [1.0, 1.0, 1.0, 1.0, 0.0], None, None),
        ("clip_scalar_both", lambda x, lo, hi: torch.clip(x, -1.0, 1.0), "ClampBackward1", [0.0, 1.0, 1.0, 1.0, 0.0], None, None),
        ("clamp_min_scalar", lambda x, lo, hi: torch.clamp_min(x, -1.0), "ClampMinBackward0", [0.0, 1.0, 1.0, 1.0, 1.0], None, None),
        ("clamp_max_scalar", lambda x, lo, hi: torch.clamp_max(x, 1.0), "ClampMaxBackward0", [1.0, 1.0, 1.0, 1.0, 0.0], None, None),
        ("method_clamp_scalar", lambda x, lo, hi: x.clamp(-1.0, 1.0), "ClampBackward1", [0.0, 1.0, 1.0, 1.0, 0.0], None, None),
        ("method_clamp_min_scalar", lambda x, lo, hi: x.clamp_min(-1.0), "ClampMinBackward0", [0.0, 1.0, 1.0, 1.0, 1.0], None, None),
        ("method_clamp_max_scalar", lambda x, lo, hi: x.clamp_max(1.0), "ClampMaxBackward0", [1.0, 1.0, 1.0, 1.0, 0.0], None, None),
        ("clamp_tensor_both", lambda x, lo, hi: torch.clamp(x, lo, hi), "ClampBackward0", [0.0, 1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0]),
        ("clamp_tensor_min", lambda x, lo, hi: torch.clamp(x, min=lo), "ClampBackward0", [0.0, 1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0, 0.0], None),
        ("clamp_tensor_max", lambda x, lo, hi: torch.clamp(x, max=hi), "ClampBackward0", [1.0, 1.0, 1.0, 1.0, 0.0], None, [0.0, 0.0, 0.0, 0.0, 1.0]),
        ("clamp_min_tensor", lambda x, lo, hi: torch.clamp_min(x, lo), "ClampMinBackward1", [0.0, 1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0, 0.0], None),
        ("clamp_max_tensor", lambda x, lo, hi: torch.clamp_max(x, hi), "ClampMaxBackward1", [1.0, 1.0, 1.0, 1.0, 0.0], None, [0.0, 0.0, 0.0, 0.0, 1.0]),
        ("method_clamp_min_tensor", lambda x, lo, hi: x.clamp_min(lo), "ClampMinBackward1", [0.0, 1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0, 0.0], None),
        ("method_clamp_max_tensor", lambda x, lo, hi: x.clamp_max(hi), "ClampMaxBackward1", [1.0, 1.0, 1.0, 1.0, 0.0], None, [0.0, 0.0, 0.0, 0.0, 1.0]),
    ]
    for label, fn, expected_gfn, exp_gx, exp_glo, exp_ghi in cases:
        x = torch.tensor([-2.0, -1.0, 0.5, 1.0, 2.0], device=device, requires_grad=True)
        lo = torch.tensor([-1.0] * 5, device=device, requires_grad=True)
        hi = torch.tensor([1.0] * 5, device=device, requires_grad=True)
        y = fn(x, lo, hi)
        assert _gfn_name(y) == expected_gfn, f"{label} pre-backward"
        y.sum().backward()
        assert _gfn_name(y) == expected_gfn, f"{label} post-backward"
        assert x.grad.detach().cpu().tolist() == exp_gx, label
        assert (lo.grad.detach().cpu().tolist() if lo.grad is not None else None) == exp_glo, label
        assert (hi.grad.detach().cpu().tolist() if hi.grad is not None else None) == exp_ghi, label

        # Also check uncached post-backward grad_fn lookup.
        x2 = torch.tensor([-2.0, -1.0, 0.5, 1.0, 2.0], device=device, requires_grad=True)
        lo2 = torch.tensor([-1.0] * 5, device=device, requires_grad=True)
        hi2 = torch.tensor([1.0] * 5, device=device, requires_grad=True)
        y2 = fn(x2, lo2, hi2)
        y2.sum().backward()
        assert _gfn_name(y2) == expected_gfn, f"{label} uncached post-backward"


@pytest.mark.parametrize("device", _DEVICES)
def test_clamp_inplace_grad_fn_and_detach_alias(device):
    ip_cases = [
        ("clamp__scalar", lambda y, lo, hi: y.clamp_(-1.0, 1.0), "ClampBackward1", [0.0, 0.0, 2.0, 0.0, 0.0], None, None),
        ("clamp__scalar_min", lambda y, lo, hi: y.clamp_(min=-1.0), "ClampBackward1", [0.0, 0.0, 2.0, 2.0, 2.0], None, None),
        ("clamp__scalar_max", lambda y, lo, hi: y.clamp_(max=1.0), "ClampBackward1", [2.0, 2.0, 2.0, 0.0, 0.0], None, None),
        ("clip__scalar", lambda y, lo, hi: y.clip_(-1.0, 1.0), "ClampBackward1", [0.0, 0.0, 2.0, 0.0, 0.0], None, None),
        ("clamp_min__scalar", lambda y, lo, hi: y.clamp_min_(-1.0), "ClampMinBackward0", [0.0, 0.0, 2.0, 2.0, 2.0], None, None),
        ("clamp_max__scalar", lambda y, lo, hi: y.clamp_max_(1.0), "ClampMaxBackward0", [2.0, 2.0, 2.0, 0.0, 0.0], None, None),
        ("clamp__tensor", lambda y, lo, hi: y.clamp_(lo, hi), "ClampBackward0", [0.0, 0.0, 2.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0]),
        ("clamp_min__tensor", lambda y, lo, hi: y.clamp_min_(lo), "ClampMinBackward1", [0.0, 0.0, 2.0, 2.0, 2.0], [1.0, 1.0, 0.0, 0.0, 0.0], None),
        ("clamp_max__tensor", lambda y, lo, hi: y.clamp_max_(hi), "ClampMaxBackward1", [2.0, 2.0, 2.0, 0.0, 0.0], None, [0.0, 0.0, 0.0, 1.0, 1.0]),
    ]
    for label, op, expected_gfn, exp_gx, exp_glo, exp_ghi in ip_cases:
        for with_alias in (False, True):
            x = torch.tensor([-2.0, -1.0, 0.5, 1.0, 2.0], device=device, requires_grad=True)
            lo = torch.tensor([-1.0] * 5, device=device, requires_grad=True)
            hi = torch.tensor([1.0] * 5, device=device, requires_grad=True)
            y = x * 2.0
            alias = y.detach() if with_alias else None
            ret = op(y, lo, hi)
            assert ret is y, label
            assert _gfn_name(y) == expected_gfn, f"{label} pre-backward alias={with_alias}"
            y.sum().backward()
            assert _gfn_name(y) == expected_gfn, f"{label} post-backward alias={with_alias}"
            assert x.grad.detach().cpu().tolist() == exp_gx, f"{label} alias={with_alias}"
            assert (lo.grad.detach().cpu().tolist() if lo.grad is not None else None) == exp_glo
            assert (hi.grad.detach().cpu().tolist() if hi.grad is not None else None) == exp_ghi
            if alias is not None:
                assert alias.cpu().tolist() == y.detach().cpu().tolist(), f"{label} alias values"

            # Also verify uncached post-backward grad_fn lookup for both alias paths.
            x_u = torch.tensor([-2.0, -1.0, 0.5, 1.0, 2.0], device=device, requires_grad=True)
            lo_u = torch.tensor([-1.0] * 5, device=device, requires_grad=True)
            hi_u = torch.tensor([1.0] * 5, device=device, requires_grad=True)
            y_u = x_u * 2.0
            _ = y_u.detach() if with_alias else None
            op(y_u, lo_u, hi_u)
            y_u.sum().backward()
            assert _gfn_name(y_u) == expected_gfn, f"{label} uncached post-backward alias={with_alias}"


@pytest.mark.parametrize("device", _DEVICES)
def test_clamp_inplace_aliased_tensor_bounds(device):
    # Transposed detach view aliasing self: pre-overwrite lo[1,0] == 2.0 > hi[1,0] == 1.0.
    x = torch.tensor([[0.0, 2.0], [0.0, 0.0]], device=device, requires_grad=True)
    y = x * 1.0
    lo = y.detach().t()
    hi = torch.ones((2, 2), device=device, requires_grad=True)
    assert y.clamp_(lo, hi) is y
    assert _gfn_name(y) == "ClampBackward0"
    y.sum().backward()
    assert hi.grad.detach().cpu().tolist() == [[0.0, 1.0], [1.0, 0.0]]
    assert x.grad.detach().cpu().tolist() == [[1.0, 0.0], [0.0, 1.0]]

    # Non-zero-offset slice detach view aliasing self.
    x2 = torch.tensor([[0.0, 0.0], [2.0, 0.0]], device=device, requires_grad=True)
    y2 = x2 * 1.0
    lo2 = y2.detach()[1:2]
    hi2 = torch.ones((2, 2), device=device, requires_grad=True)
    assert y2.clamp_(lo2, hi2) is y2
    assert _gfn_name(y2) == "ClampBackward0"
    y2.sum().backward()
    assert hi2.grad.detach().cpu().tolist() == [[1.0, 0.0], [1.0, 0.0]]
    assert x2.grad.detach().cpu().tolist() == [[0.0, 1.0], [0.0, 1.0]]

    # Self-bound y.clamp_(y, hi) both unmaterialized and with detach alias.
    for with_alias in (False, True):
        x3 = torch.tensor([-2.0, 0.5, 2.0], device=device, requires_grad=True)
        y3 = x3 * 2.0
        _ = y3.detach() if with_alias else None
        hi3 = torch.tensor([1.0, 1.0, 1.0], device=device, requires_grad=True)
        assert y3.clamp_(y3, hi3) is y3
        assert _gfn_name(y3) == "ClampBackward0"
        y3.sum().backward()
        assert y3.detach().cpu().tolist() == [-4.0, 1.0, 1.0]
        assert x3.grad.detach().cpu().tolist() == [2.0, 2.0, 0.0]
        assert hi3.grad.detach().cpu().tolist() == [0.0, 0.0, 1.0]


@pytest.mark.parametrize("device", _DEVICES)
def test_clamp_tensor_boundary_tie_reversed_nan_and_broadcast_grads(device):
    # Full 20-case edge table matching PyTorch 2.11 clamp.Tensor derivative rules.
    table = [
        (-2.0, -1.0,  1.0, -1.0, 0.0, 1.0, 0.0),
        (-1.0, -1.0,  1.0, -1.0, 1.0, 0.0, 0.0),
        ( 0.0, -1.0,  1.0,  0.0, 1.0, 0.0, 0.0),
        ( 1.0, -1.0,  1.0,  1.0, 1.0, 0.0, 0.0),
        ( 2.0, -1.0,  1.0,  1.0, 0.0, 0.0, 1.0),
        (-1.0,  0.0,  0.0,  0.0, 0.0, 0.0, 0.0),
        ( 0.0,  0.0,  0.0,  0.0, 1.0, 0.0, 0.0),
        ( 1.0,  0.0,  0.0,  0.0, 0.0, 0.0, 1.0),
        (-2.0,  1.0, -1.0, -1.0, 0.0, 0.0, 1.0),
        (-1.0,  1.0, -1.0, -1.0, 0.0, 0.0, 1.0),
        ( 0.0,  1.0, -1.0, -1.0, 0.0, 0.0, 1.0),
        ( 1.0,  1.0, -1.0, -1.0, 0.0, 0.0, 1.0),
        ( 2.0,  1.0, -1.0, -1.0, 0.0, 0.0, 1.0),
        (float("nan"), -1.0, 1.0, float("nan"), 0.0, 0.0, 0.0),
        (float("nan"),  1.0, -1.0, float("nan"), 0.0, 0.0, 1.0),
        ( 0.0, float("nan"), 1.0, float("nan"), 0.0, 0.0, 0.0),
        ( 2.0, float("nan"), 1.0, float("nan"), 0.0, 0.0, 1.0),
        (-2.0, -1.0, float("nan"), float("nan"), 0.0, 0.0, 0.0),
        ( 0.0, -1.0, float("nan"), float("nan"), 0.0, 0.0, 0.0),
        ( 0.0, float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0.0),
    ]
    x = torch.tensor([r[0] for r in table], device=device, requires_grad=True)
    lo = torch.tensor([r[1] for r in table], device=device, requires_grad=True)
    hi = torch.tensor([r[2] for r in table], device=device, requires_grad=True)
    y = torch.clamp(x, lo, hi)
    y.sum().backward()
    got_y = y.detach().cpu().tolist()
    for i, r in enumerate(table):
        if math.isnan(r[3]):
            assert math.isnan(got_y[i]), f"row {i} y={got_y[i]}"
        else:
            assert got_y[i] == r[3], f"row {i} y={got_y[i]}"
    assert x.grad.detach().cpu().tolist() == [r[4] for r in table]
    assert lo.grad.detach().cpu().tolist() == [r[5] for r in table]
    assert hi.grad.detach().cpu().tolist() == [r[6] for r in table]

    # Reversed scalar bounds and NaN scalar bounds keep ClampBackward1.
    xr = torch.tensor([-2.0, 0.0, 2.0], device=device, requires_grad=True)
    yr = torch.clamp(xr, 2.0, 0.0)
    assert _gfn_name(yr) == "ClampBackward1"
    yr.sum().backward()
    assert _gfn_name(yr) == "ClampBackward1"
    assert yr.detach().cpu().tolist() == [0.0, 0.0, 0.0]
    assert xr.grad.detach().cpu().tolist() == [0.0, 0.0, 0.0]

    xn = torch.tensor([-2.0, 0.0, 2.0], device=device, requires_grad=True)
    yn = torch.clamp(xn, float("nan"), 1.0)
    assert _gfn_name(yn) == "ClampBackward1"
    yn.sum().backward()
    assert _gfn_name(yn) == "ClampBackward1"
    assert all(math.isnan(v) for v in yn.detach().cpu().tolist())
    assert xn.grad.detach().cpu().tolist() == [0.0, 0.0, 0.0]

    # Non-finite upstream grad at clamped entries yields 0.0 (no 0*inf=nan).
    xi = torch.tensor([-2.0, 0.5, 2.0], device=device, requires_grad=True)
    yi = torch.clamp(xi, -1.0, 1.0)
    yi.backward(torch.tensor([float("inf"), 1.0, float("nan")], device=device))
    assert xi.grad.detach().cpu().tolist() == [0.0, 1.0, 0.0]

    # Broadcasted tensor bounds (including 0-D scalar tensor) unbroadcast accurately.
    xb = torch.tensor([[-2.0, 0.0, 2.0], [-0.5, 0.5, 3.0]], device=device, requires_grad=True)
    lob = torch.tensor([-1.0, -1.0, -1.0], device=device, requires_grad=True)
    hib = torch.tensor([[1.0], [1.0]], device=device, requires_grad=True)
    yb = torch.clamp(xb, lob, hib)
    yb.sum().backward()
    assert xb.grad.detach().cpu().tolist() == [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    assert lob.grad.detach().cpu().tolist() == [1.0, 0.0, 0.0]
    assert hib.grad.detach().cpu().tolist() == [[1.0], [1.0]]

    x0 = torch.tensor([-2.0, 0.5, 2.0], device=device, requires_grad=True)
    lo0 = torch.tensor(-1.0, device=device, requires_grad=True)
    hi0 = torch.tensor(1.0, device=device, requires_grad=True)
    y0 = torch.clamp(x0, lo0, hi0)
    assert _gfn_name(y0) == "ClampBackward0"
    y0.sum().backward()
    assert x0.grad.detach().cpu().tolist() == [0.0, 1.0, 0.0]
    assert lo0.grad.shape == () and lo0.grad.item() == 1.0
    assert hi0.grad.shape == () and hi0.grad.item() == 1.0

    # Empty differentiable clamp preserves grad_fn and zero-shaped gradients.
    xe = torch.empty(0, dtype=torch.float32, device=device, requires_grad=True)
    ye = torch.clamp(xe, -1.0, 1.0)
    assert _gfn_name(ye) == "ClampBackward1"
    ye.sum().backward()
    assert xe.grad is not None and list(xe.grad.shape) == [0]

    # Low-precision and double-precision dtypes preserve exact grad_fn names,
    # and float64 scalar bounds preserve full IEEE-754 precision (including >1e38).
    for dt in (torch.float16, torch.bfloat16, torch.float64):
        xd = torch.tensor([-2.0, 0.5, 2.0], dtype=dt, device=device, requires_grad=True)
        yd = torch.clamp(xd, -1.0, 1.0)
        assert yd.dtype == dt and _gfn_name(yd) == "ClampBackward1"
        yd.sum().backward()
        assert xd.grad.dtype == dt
        assert xd.grad.detach().cpu().float().tolist() == [0.0, 1.0, 0.0]

    for require_grad in (False, True):
        xp = torch.tensor(
            [1.00000001, 1.00000002, 1.00000003],
            dtype=torch.float64, device=device, requires_grad=require_grad,
        )
        yp = torch.clamp(xp, min=1.00000002)
        assert yp.detach().cpu().tolist() == [1.00000002, 1.00000002, 1.00000003]
        if require_grad:
            yp.sum().backward()
            assert xp.grad.detach().cpu().tolist() == [0.0, 1.0, 1.0]

        xl = torch.tensor(
            [1e39, 2e40, 1e41],
            dtype=torch.float64, device=device, requires_grad=require_grad,
        )
        yl = torch.clamp(xl, 1e40, 5e40)
        assert yl.detach().cpu().tolist() == [1e40, 2e40, 5e40]
        if require_grad:
            yl.sum().backward()
            assert xl.grad.detach().cpu().tolist() == [0.0, 1.0, 0.0]


@pytest.mark.parametrize("device", _DEVICES)
def test_clamp_create_graph_saved_hooks_and_dispatch_mode(device):
    # create_graph=True with constant seed yields non-differentiable grad,
    # while an explicit requires_grad=True grad_outputs stays differentiable.
    x = torch.tensor([-2.0, 0.0, 2.0], device=device, requires_grad=True)
    (g_const,) = torch.autograd.grad(torch.clamp(x, -1.0, 1.0).sum(), x, create_graph=True)
    assert not g_const.requires_grad

    x_go = torch.tensor([-2.0, 0.0, 2.0], device=device, requires_grad=True)
    g_in = torch.ones(3, device=device, requires_grad=True)
    (g_from_seed,) = torch.autograd.grad(
        torch.clamp(x_go, -1.0, 1.0), x_go, grad_outputs=g_in, create_graph=True
    )
    assert g_from_seed.requires_grad
    (dg_dgin,) = torch.autograd.grad(g_from_seed.sum(), g_in)
    assert dg_dgin.detach().cpu().tolist() == [0.0, 1.0, 0.0]

    # Materialized leaf grad_outputs must also keep requires_grad=True on CPU & CUDA.
    x_mat = torch.tensor([-2.0, 0.0, 2.0], device=device, requires_grad=True)
    g_mat = torch.tensor([1.0, 1.0, 1.0], device=device, requires_grad=True)
    if hasattr(g_mat, "sync"):
        g_mat.sync()
    (g_from_mat,) = torch.autograd.grad(
        torch.clamp(x_mat, -1.0, 1.0), x_mat, grad_outputs=g_mat, create_graph=True
    )
    assert g_from_mat.requires_grad
    (dg_dmat,) = torch.autograd.grad(g_from_mat.sum(), g_mat)
    assert dg_dmat.detach().cpu().tolist() == [0.0, 1.0, 0.0]

    # create_graph=True with differentiable upstream seed propagates second order.
    x2 = torch.tensor([-2.0, 0.0, 2.0], device=device, requires_grad=True)
    (g2,) = torch.autograd.grad((torch.clamp(x2, -1.0, 1.0) ** 2).sum(), x2, create_graph=True)
    assert g2.requires_grad
    (h2,) = torch.autograd.grad(g2.sum(), x2)
    assert h2.detach().cpu().tolist() == [0.0, 2.0, 0.0]

    x3 = torch.tensor([-2.0, 0.0, 2.0], device=device, requires_grad=True)
    lo3 = torch.tensor([-1.0, -1.0, -1.0], device=device, requires_grad=True)
    hi3 = torch.tensor([1.0, 1.0, 1.0], device=device, requires_grad=True)
    gx3, glo3, ghi3 = torch.autograd.grad((torch.clamp(x3, lo3, hi3) ** 2).sum(), (x3, lo3, hi3), create_graph=True)
    assert gx3.requires_grad and glo3.requires_grad and ghi3.requires_grad
    hx3, hlo3, hhi3 = torch.autograd.grad((gx3 + glo3 + ghi3).sum(), (x3, lo3, hi3))
    assert hx3.detach().cpu().tolist() == [0.0, 2.0, 0.0]
    assert hlo3.detach().cpu().tolist() == [2.0, 0.0, 0.0]
    assert hhi3.detach().cpu().tolist() == [0.0, 0.0, 2.0]

    # saved_tensors_hooks packs exact tensor counts (1 scalar, 2 single tensor, 3 both tensors).
    for expected_count, fn in (
        (1, lambda t: torch.clamp(t, -1.0, 1.0)),
        (1, lambda t: torch.clamp_min(t, -1.0)),
        (1, lambda t: torch.clamp_max(t, 1.0)),
        (2, lambda t: torch.clamp_min(t, torch.tensor([-1.0] * 3, device=device))),
        (3, lambda t: torch.clamp(t, torch.tensor([-1.0] * 3, device=device), torch.tensor([1.0] * 3, device=device))),
    ):
        packed = []
        xs = torch.tensor([-2.0, 0.5, 2.0], device=device, requires_grad=True)

        def _pack(t, log=packed):
            log.append(tuple(t.shape))
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            ys = fn(xs)
        assert len(packed) == expected_count
        ys.sum().backward()

    # TorchDispatchMode sees the exact public ATen overloads without leaking out-of-place ops.
    lo_d = torch.tensor([-1.0, -1.0], device=device)
    hi_d = torch.tensor([1.0, 1.0], device=device)

    class _RecordMode(TorchDispatchMode):
        def __init__(self, log):
            self._log = log

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self._log.append(str(func))
            return func(*args, **(kwargs or {}))

    for expected_tail, fn in (
        ("clamp.default", lambda t: torch.clamp(t, -1.0, 1.0)),
        ("clamp.Tensor", lambda t: torch.clamp(t, lo_d, hi_d)),
        ("clamp_min.default", lambda t: torch.clamp_min(t, -1.0)),
        ("clamp_min.Tensor", lambda t: torch.clamp_min(t, lo_d)),
        ("clamp_max.default", lambda t: torch.clamp_max(t, 1.0)),
        ("clamp_max.Tensor", lambda t: torch.clamp_max(t, hi_d)),
        ("clamp_.default", lambda t: t.clone().clamp_(-1.0, 1.0)),
        ("clamp_min_.default", lambda t: t.clone().clamp_min_(-1.0)),
        ("clamp_max_.default", lambda t: t.clone().clamp_max_(1.0)),
    ):
        seen = []
        xd = torch.tensor([-2.0, 2.0], device=device)
        with _RecordMode(seen):
            fn(xd)
        assert any(s.endswith(expected_tail) for s in seen), (expected_tail, seen)
        if expected_tail.startswith(("clamp_.", "clamp_min_.", "clamp_max_.")):
            assert not any(s.endswith(("clamp.default", "clamp.Tensor", "clamp_min.default", "clamp_max.default")) for s in seen), seen


@pytest.mark.parametrize("device", _DEVICES)
def test_clamp_torch_function_subclass(device):
    class _SubTensor(torch.Tensor):
        calls: ClassVar[list] = []

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            cls.calls.append(getattr(func, "__name__", str(func)))
            return super().__torch_function__(func, types, args, kwargs or {})

    s = torch.tensor([-2.0, 0.5, 2.0], device=device).as_subclass(_SubTensor)
    for expected_name, fn in (
        ("clamp", lambda: torch.clamp(s, -1.0, 1.0)),
        ("clamp_min", lambda: torch.clamp_min(s, -1.0)),
        ("clamp_max", lambda: torch.clamp_max(s, 1.0)),
        ("clamp", lambda: s.clamp(-1.0, 1.0)),
        ("clamp_min", lambda: s.clamp_min(-1.0)),
        ("clamp_max", lambda: s.clamp_max(1.0)),
        ("clamp_", lambda: s.clone().clamp_(-1.0, 1.0)),
        ("clamp_min_", lambda: s.clone().clamp_min_(-1.0)),
        ("clamp_max_", lambda: s.clone().clamp_max_(1.0)),
    ):
        _SubTensor.calls.clear()
        out = fn()
        assert isinstance(out, _SubTensor), expected_name
        assert expected_name in _SubTensor.calls, (expected_name, _SubTensor.calls)


@pytest.mark.parametrize("device", _DEVICES)
def test_clamp_wrapper_subclass_torch_dispatch_outside_mode(device):
    seen = []

    class _Wrap(torch.Tensor):
        @staticmethod
        def __new__(cls, inner):
            r = torch.Tensor._make_wrapper_subclass(
                cls, inner.shape, strides=inner.stride(), dtype=inner.dtype, device=inner.device
            )
            r._inner = inner
            return r

        def __init__(self, inner):
            pass

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            seen.append(str(func))

            def unwrap(a):
                return a._inner if isinstance(a, cls) else a

            inner_args = tuple(unwrap(a) for a in args)
            inner_kw = {k: unwrap(v) for k, v in (kwargs or {}).items()}
            out = func(*inner_args, **inner_kw)
            return cls(out) if isinstance(out, torch.Tensor) else out

    w = _Wrap(torch.tensor([-2.0, 0.5, 2.0], device=device))
    for expected_tail, fn in (
        ("clamp.default", lambda: torch.clamp(w, -1.0, 1.0)),
        ("clamp_min.default", lambda: torch.clamp_min(w, -1.0)),
        ("clamp_max.default", lambda: torch.clamp_max(w, 1.0)),
        ("clamp.default", lambda: w.clamp(-1.0, 1.0)),
        ("clamp_min.default", lambda: w.clamp_min(-1.0)),
        ("clamp_max.default", lambda: w.clamp_max(1.0)),
    ):
        seen.clear()
        out = fn()
        assert isinstance(out, _Wrap), expected_tail
        assert any(s.endswith(expected_tail) for s in seen), (expected_tail, seen)
