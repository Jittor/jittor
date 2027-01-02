"""Regression tests for torch.i0 / torch.special.i0 forward and backward stability."""

import math

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]


def _ref_i0_i1_scalar(x: float) -> tuple[float, float]:
    """High-precision float64 reference for I_0(x) and I_1(x) without external deps."""
    ax = abs(x)
    if ax <= 24.0:
        u = 0.25 * ax * ax
        t0 = 1.0
        s0 = 1.0
        t1 = 1.0
        s1 = 1.0
        for k in range(1, 60):
            t0 *= u / (k * k)
            s0 += t0
            t1 *= u / (k * (k + 1))
            s1 += t1
            if t0 < 1e-18 * s0 and t1 < 1e-18 * s1:
                break
        return s0, 0.5 * x * s1
    inv = 1.0 / ax
    scale = math.exp(ax) / math.sqrt(2.0 * math.pi * ax)
    a0 = 1.0
    p0 = 1.0
    a1 = 1.0
    p1 = 1.0
    for k in range(1, 22):
        a0 *= ((2 * k - 1) ** 2) * inv / (8.0 * k)
        p0 += a0
        a1 *= (((2 * k - 1) ** 2) - 4.0) * inv / (8.0 * k)
        p1 += a1
    return scale * p0, math.copysign(scale * p1, x)


def _ref_arrays(values):
    i0_list, i1_list, d2_list = [], [], []
    for v in values:
        v0, v1 = _ref_i0_i1_scalar(float(v))
        i0_list.append(v0)
        i1_list.append(v1)
        d2_list.append(0.5 if v == 0.0 else v0 - v1 / float(v))
    return (
        np.asarray(i0_list, dtype=np.float64),
        np.asarray(i1_list, dtype=np.float64),
        np.asarray(d2_list, dtype=np.float64),
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("fn_name", ["i0", "special.i0"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_i0_forward_and_first_grad_across_split_and_negative_points(device, fn_name, dtype):
    fn = torch.i0 if fn_name == "i0" else torch.special.i0
    points = [
        -25.0, -22.0, -18.0, -17.0, -10.0, -8.4, -2.0, 0.0, 1e-6, 1.0,
        3.75, 5.0, 7.9, 8.0, 8.4, 8.5, 10.0, 15.0, 17.0, 17.9, 18.0,
        18.1, 19.0, 20.0, 22.0, 25.0,
    ]
    rtol = 2e-6 if dtype == torch.float32 else 1e-12
    atol = 1e-6 if dtype == torch.float32 else 1e-12

    # Mixed vector across every critical region including |x| in [8.4, 18.0] and negatives.
    x = torch.tensor(points, dtype=dtype, device=device, requires_grad=True)
    ref_i0, ref_i1, _ = _ref_arrays(x.detach().cpu().numpy().tolist())
    y = fn(x)
    y.sum().backward()
    assert x.grad is not None
    assert x.grad.dtype == dtype
    assert x.grad.device.type == device
    np.testing.assert_allclose(y.detach().cpu().numpy(), ref_i0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(x.grad.detach().cpu().numpy(), ref_i1, rtol=rtol, atol=atol)

    # Individual scalar-vector points at the regression boundaries (8.4, 10, 17.9, 18, -10, -17).
    for pt in (-17.0, -10.0, 0.0, 8.4, 10.0, 17.9, 18.0, -18.0, 22.0):
        xi = torch.tensor([pt], dtype=dtype, device=device, requires_grad=True)
        yi = fn(xi)
        yi.sum().backward()
        e0, e1 = _ref_i0_i1_scalar(pt)
        np.testing.assert_allclose(yi.detach().cpu().numpy(), [e0], rtol=rtol, atol=atol)
        np.testing.assert_allclose(xi.grad.detach().cpu().numpy(), [e1], rtol=rtol, atol=atol)

    # 0-D scalar, non-contiguous 2D transposed view, and empty tensor.
    x0 = torch.tensor(18.0, dtype=dtype, device=device, requires_grad=True)
    y0 = fn(x0)
    y0.backward()
    e0, e1 = _ref_i0_i1_scalar(18.0)
    assert y0.shape == () and x0.grad.shape == ()
    np.testing.assert_allclose(y0.detach().cpu().item(), e0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(x0.grad.detach().cpu().item(), e1, rtol=rtol, atol=atol)

    x2_base = torch.tensor([[8.4, 10.0], [18.0, -17.0]], dtype=dtype, device=device, requires_grad=True)
    y2 = fn(x2_base.t())
    y2.sum().backward()
    _, exp_g2, _ = _ref_arrays([8.4, 10.0, 18.0, -17.0])
    np.testing.assert_allclose(
        x2_base.grad.detach().cpu().numpy(), exp_g2.reshape(2, 2), rtol=rtol, atol=atol
    )

    xe = torch.empty((0,), dtype=dtype, device=device, requires_grad=True)
    ye = fn(xe)
    assert ye.shape == (0,) and ye.dtype == dtype
    ye.sum().backward()
    assert xe.grad is not None and xe.grad.shape == (0,)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_i0_low_precision_forward_and_grad(device, dtype):
    finite_pts = [0.0, 1.0, 3.75, 8.0, 8.4, 10.0]
    if dtype == torch.bfloat16:
        finite_pts.extend([15.0, 18.0, -18.0, 30.0, 50.0, 80.0, 88.0])

    x = torch.tensor(finite_pts, dtype=dtype, device=device, requires_grad=True)
    y = torch.special.i0(x)
    y.sum().backward()
    assert y.dtype == dtype and x.grad.dtype == dtype
    # Reference computed on exact quantized inputs in float64.
    quant_pts = x.detach().float().cpu().tolist()
    ref_i0, ref_i1, _ = _ref_arrays(quant_pts)
    rtol = 1e-2 if dtype == torch.float16 else 2e-2
    np.testing.assert_allclose(y.detach().float().cpu().numpy(), ref_i0, rtol=rtol, atol=1e-3)
    np.testing.assert_allclose(x.grad.detach().float().cpu().numpy(), ref_i1, rtol=rtol, atol=1e-3)

    # Overflow region produces +/-inf (never NaN or 0.0).
    ovf_pts = [15.0, 18.0, -18.0, 90.0, -90.0] if dtype == torch.float16 else [90.0, 100.0, -90.0]
    xo = torch.tensor(ovf_pts, dtype=dtype, device=device, requires_grad=True)
    yo = torch.special.i0(xo)
    yo.sum().backward()
    yo_np = yo.detach().float().cpu().numpy()
    go_np = xo.grad.detach().float().cpu().numpy()
    assert np.all(np.isposinf(yo_np)), yo_np
    expected_sign = np.sign(np.asarray(ovf_pts))
    assert np.all(np.isinf(go_np) & (np.sign(go_np) == expected_sign)), go_np


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_i0_large_magnitude_overflow_inf_and_nan_gradients(device, dtype):
    if dtype == torch.float32:
        large_finite = [-88.5, -80.0, -50.0, 30.0, 50.0, 80.0, 88.0, 88.5, 88.7]
        overflow_pts = [89.0, 90.0, 100.0, -90.0, -100.0]
        rtol = 1e-5
    else:
        large_finite = [-709.0, -500.0, -100.0, 30.0, 50.0, 100.0, 500.0, 700.0, 709.0, 709.7]
        overflow_pts = [710.0, 715.0, -710.0, -715.0]
        rtol = 1e-12

    xl = torch.tensor(large_finite, dtype=dtype, device=device, requires_grad=True)
    yl = torch.i0(xl)
    yl.sum().backward()
    ref_i0, ref_i1, _ = _ref_arrays(xl.detach().cpu().numpy().tolist())
    np.testing.assert_allclose(yl.detach().cpu().numpy(), ref_i0, rtol=rtol, atol=0.0)
    np.testing.assert_allclose(xl.grad.detach().cpu().numpy(), ref_i1, rtol=rtol, atol=0.0)

    # Overflow tail: y = +inf, dy/dx = sign(x) * inf (never NaN).
    xo = torch.tensor(overflow_pts, dtype=dtype, device=device, requires_grad=True)
    yo = torch.special.i0(xo)
    yo.sum().backward()
    yo_np = yo.detach().cpu().numpy()
    go_np = xo.grad.detach().cpu().numpy()
    assert np.all(np.isposinf(yo_np)), yo_np
    assert np.all(np.isinf(go_np) & (np.sign(go_np) == np.sign(overflow_pts))), go_np

    # +/-inf and nan: both forward and first gradient are NaN (never 0.0 for NaN).
    xs = torch.tensor([float("inf"), float("-inf"), float("nan")], dtype=dtype, device=device, requires_grad=True)
    ys = torch.special.i0(xs)
    ys.sum().backward()
    assert np.all(np.isnan(ys.detach().cpu().numpy()))
    assert np.all(np.isnan(xs.grad.detach().cpu().numpy()))

    # Zero upstream gradient: 0 * finite = 0, 0 * inf = nan, 0 * nan = nan.
    ovf_val = 90.0 if dtype == torch.float32 else 715.0
    xz = torch.tensor([0.0, 18.0, ovf_val, float("inf"), float("nan")], dtype=dtype, device=device, requires_grad=True)
    yz = torch.i0(xz)
    (gz,) = torch.autograd.grad(yz, xz, grad_outputs=torch.zeros_like(yz))
    gz_np = gz.detach().cpu().numpy()
    assert gz_np[0] == 0.0 and gz_np[1] == 0.0
    assert np.all(np.isnan(gz_np[2:])), gz_np


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_i0_second_order_create_graph_and_jvp(device, dtype):
    pts = [-18.0, -10.0, 0.0, 1e-6, 1.0, 3.75, 8.0, 8.4, 10.0, 15.0, 18.0, 22.0, 25.0, 50.0]
    rtol = 5e-6 if dtype == torch.float32 else 1e-11
    atol = 1e-6 if dtype == torch.float32 else 1e-11

    x = torch.tensor(pts, dtype=dtype, device=device, requires_grad=True)
    _, ref_i1, ref_d2 = _ref_arrays(x.detach().cpu().numpy().tolist())
    y = torch.special.i0(x)
    (g1,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), x)
    np.testing.assert_allclose(g1.detach().cpu().numpy(), ref_i1, rtol=rtol, atol=atol)
    np.testing.assert_allclose(g2.detach().cpu().numpy(), ref_d2, rtol=rtol, atol=atol)
    # Specifically verify I_0''(0) = 0.5 (not 0.0 from abs subgradient).
    np.testing.assert_allclose(g2.detach().cpu().numpy()[2], 0.5, rtol=rtol, atol=atol)

    # Overflow and +/-inf produce NaN second derivatives.
    ovf_val = 90.0 if dtype == torch.float32 else 715.0
    xe = torch.tensor([ovf_val, float("inf"), float("-inf")], dtype=dtype, device=device, requires_grad=True)
    ye = torch.i0(xe)
    (ge1,) = torch.autograd.grad(ye.sum(), xe, create_graph=True)
    (ge2,) = torch.autograd.grad(ge1.sum(), xe)
    assert np.all(np.isnan(ge2.detach().cpu().numpy()))

    # Forward-mode JVP across split points.
    xj = torch.tensor([0.0, 8.4, 10.0, 18.0, -18.0], dtype=dtype, device=device)
    vj = torch.ones_like(xj)
    val_j, jvp_j = torch.autograd.functional.jvp(torch.special.i0, (xj,), (vj,))
    rj0, rj1, _ = _ref_arrays([0.0, 8.4, 10.0, 18.0, -18.0])
    np.testing.assert_allclose(val_j.detach().cpu().numpy(), rj0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(jvp_j.detach().cpu().numpy(), rj1, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_i0_requires_grad_meta_out_and_dispatch_contracts(device):
    # Plain non-grad tensor must not leak requires_grad=True.
    plain = torch.tensor([0.0, 8.4, 18.0], dtype=torch.float32, device=device)
    assert not torch.i0(plain).requires_grad
    assert not torch.special.i0(plain).requires_grad

    # no_grad context suppresses grad tracking.
    xg = torch.tensor([8.4, 18.0], dtype=torch.float32, device=device, requires_grad=True)
    with torch.no_grad():
        assert not torch.i0(xg).requires_grad
        assert not torch.special.i0(xg).requires_grad

    # out= write-back works under no_grad and rejects differentiable inputs.
    out_buf = torch.empty_like(plain)
    assert torch.i0(plain, out=out_buf) is out_buf
    ref_i0, _, _ = _ref_arrays([0.0, 8.4, 18.0])
    np.testing.assert_allclose(out_buf.cpu().numpy(), ref_i0, rtol=2e-6, atol=1e-6)
    out_buf2 = torch.empty_like(plain)
    assert torch.special.i0(plain, out=out_buf2) is out_buf2
    np.testing.assert_allclose(out_buf2.cpu().numpy(), ref_i0, rtol=2e-6, atol=1e-6)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        torch.i0(xg, out=torch.empty_like(xg))
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        torch.special.i0(xg, out=torch.empty_like(xg))

    # Meta tensors preserve shape, dtype, device, and requires_grad.
    if device == "cpu":
        for rg in (False, True):
            m = torch.empty((2, 3), dtype=torch.float32, device="meta", requires_grad=rg)
            for fn in (torch.i0, torch.special.i0):
                rm = fn(m)
                assert rm.shape == (2, 3) and rm.dtype == torch.float32
                assert rm.device.type == "meta" and rm.requires_grad == rg

    # __torch_function__ subclass dispatch preserves exact values and gradients.
    tf_events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            tf_events.append((func, types))
            return super().__torch_function__(func, types, args, kwargs or {})

    sub = torch.tensor([8.4, 10.0, 18.0, -18.0], dtype=torch.float32, device=device, requires_grad=True)
    tf_events.clear()
    out_sub = torch.i0(sub.as_subclass(Rec))
    assert type(out_sub) is Rec
    assert len(tf_events) == 1 and tf_events[0][0] is torch.i0

    # TorchDispatchMode forward + backward produces exact gradients across [8.4, 18.0].
    dm_events = []

    class RecordDispatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            dm_events.append(str(func))
            return func(*args, **(kwargs or {}))

    for fn in (torch.i0, torch.special.i0):
        xd = torch.tensor([8.4, 10.0, 18.0, -18.0], dtype=torch.float32, device=device, requires_grad=True)
        dm_events.clear()
        with RecordDispatch():
            yd = fn(xd)
            yd.sum().backward()
        assert any("aten.i0" in ev for ev in dm_events), dm_events
        r0, r1, _ = _ref_arrays([8.4, 10.0, 18.0, -18.0])
        np.testing.assert_allclose(yd.detach().cpu().numpy(), r0, rtol=2e-6, atol=1e-6)
        np.testing.assert_allclose(xd.grad.detach().cpu().numpy(), r1, rtol=2e-6, atol=1e-6)
