"""Contract tests for minimum/maximum tie gradients and special-function boundary gradients."""

import math

import pytest
import torch


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("op_name", ["minimum", "maximum"])
@pytest.mark.parametrize("use_method", [False, True])
def test_minmax_tie_distinct_special_values_and_const_grads(device, op_name, use_method):
    def call(a, b):
        return getattr(a, op_name)(b) if use_method else getattr(torch, op_name)(a, b)

    # Distinct, finite tie, +inf tie, -inf tie, -0/+0 tie, and NaN combinations
    xs = [0.5, -1.0, 2.0, float("inf"), float("-inf"), -0.0, float("nan"), 1.0, float("nan")]
    ys = [0.5, 2.0, -2.0, float("inf"), float("-inf"), 0.0, 1.0, float("nan"), float("nan")]
    x = torch.tensor(xs, dtype=torch.float32, device=device, requires_grad=True)
    y = torch.tensor(ys, dtype=torch.float32, device=device, requires_grad=True)
    z = call(x, y)
    z.sum().backward()

    if op_name == "minimum":
        expected_gx = [0.5, 1.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
        expected_gy = [0.5, 0.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
    else:
        expected_gx = [0.5, 0.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
        expected_gy = [0.5, 1.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0]

    assert x.grad.detach().cpu().tolist() == expected_gx
    assert y.grad.detach().cpu().tolist() == expected_gy

    # Variable vs constant tensor in both argument positions
    t1 = torch.tensor([0.5], dtype=torch.float32, device=device, requires_grad=True)
    c1 = torch.tensor([0.5], dtype=torch.float32, device=device)
    z1 = call(t1, c1)
    z1.sum().backward()
    assert z1.detach().cpu().tolist() == [0.5]
    assert t1.grad.detach().cpu().tolist() == [0.5]

    c2 = torch.tensor([0.5], dtype=torch.float32, device=device)
    t2 = torch.tensor([0.5], dtype=torch.float32, device=device, requires_grad=True)
    z2 = call(c2, t2)
    z2.sum().backward()
    assert z2.detach().cpu().tolist() == [0.5]
    assert t2.grad.detach().cpu().tolist() == [0.5]


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("op_name", ["minimum", "maximum"])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_minmax_tie_grad_dtypes_and_nonunit_dout(device, op_name, dtype):
    x = torch.tensor([0.5, 1.0, 2.0], dtype=dtype, device=device, requires_grad=True)
    y = torch.tensor([0.5, 2.0, 1.0], dtype=dtype, device=device, requires_grad=True)
    dout = torch.tensor([3.0, 4.0, 5.0], dtype=dtype, device=device)
    z = getattr(torch, op_name)(x, y)
    z.backward(dout)

    if op_name == "minimum":
        expected_gx = [1.5, 4.0, 0.0]
        expected_gy = [1.5, 0.0, 5.0]
    else:
        expected_gx = [1.5, 0.0, 5.0]
        expected_gy = [1.5, 4.0, 0.0]

    assert x.grad.dtype == dtype
    assert y.grad.dtype == dtype
    assert x.grad.detach().float().cpu().tolist() == expected_gx
    assert y.grad.detach().float().cpu().tolist() == expected_gy


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("op_name", ["minimum", "maximum"])
def test_minmax_broadcast_and_second_order_grad(device, op_name):
    x = torch.tensor([[1.0, 2.0], [3.0, 1.0]], device=device, requires_grad=True)
    y = torch.tensor([1.0, 1.0], device=device, requires_grad=True)
    z = getattr(torch, op_name)(x, y)
    z.sum().backward()

    if op_name == "minimum":
        assert x.grad.detach().cpu().tolist() == [[0.5, 0.0], [0.0, 0.5]]
        assert y.grad.detach().cpu().tolist() == [1.5, 1.5]
    else:
        assert x.grad.detach().cpu().tolist() == [[0.5, 1.0], [1.0, 0.5]]
        assert y.grad.detach().cpu().tolist() == [0.5, 0.5]


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("op_name", ["minimum", "maximum"])
def test_minmax_saved_version_guards_inputs_not_output(device, op_name):
    fn = getattr(torch, op_name)

    # Output z is not read in backward; mutating it must not invalidate backward.
    x = torch.tensor([1.0, 2.0, 3.0], device=device, requires_grad=True)
    y = torch.tensor([2.0, 2.0, 1.0], device=device, requires_grad=True)
    z = fn(x, y)
    z.detach().add_(10.0)
    z.sum().backward()
    if op_name == "minimum":
        assert x.grad.detach().cpu().tolist() == [1.0, 0.5, 0.0]
        assert y.grad.detach().cpu().tolist() == [0.0, 0.5, 1.0]
    else:
        assert x.grad.detach().cpu().tolist() == [0.0, 0.5, 1.0]
        assert y.grad.detach().cpu().tolist() == [1.0, 0.5, 0.0]

    # Mutating either saved input x or y must invalidate backward.
    for mutate_first in (True, False):
        a = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
        b = torch.tensor([2.0, 1.0], device=device, requires_grad=True)
        out = fn(a, b)
        (a if mutate_first else b).detach().add_(1.0)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            out.sum().backward()

    # Higher-order gradient through differentiable grad_outputs
    a = torch.tensor([0.5, 1.0], device=device, requires_grad=True)
    b = torch.tensor([0.5, 2.0], device=device, requires_grad=True)
    w = torch.tensor([3.0, 5.0], device=device, requires_grad=True)
    out = getattr(torch, op_name)(a, b)
    ga, gb = torch.autograd.grad(out, (a, b), grad_outputs=w, create_graph=True)
    (dw,) = torch.autograd.grad(ga.sum(), w)

    if op_name == "minimum":
        assert ga.detach().cpu().tolist() == [1.5, 5.0]
        assert gb.detach().cpu().tolist() == [1.5, 0.0]
        assert dw.detach().cpu().tolist() == [0.5, 1.0]
    else:
        assert ga.detach().cpu().tolist() == [1.5, 0.0]
        assert gb.detach().cpu().tolist() == [1.5, 5.0]
        assert dw.detach().cpu().tolist() == [0.5, 0.0]


@pytest.mark.parametrize("device", _devices())
def test_fmin_fmax_and_clamp_controls(device):
    # fmin/fmax break ties in favor of the first operand and ignore single NaN
    xs = [0.5, -1.0, 2.0, float("nan"), 1.0, float("nan")]
    ys = [0.5, 2.0, -2.0, 1.0, float("nan"), float("nan")]
    for name, exp_gx, exp_gy in (
        ("fmin", [1.0, 1.0, 0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
        ("fmax", [1.0, 0.0, 1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]),
    ):
        x = torch.tensor(xs, device=device, requires_grad=True)
        y = torch.tensor(ys, device=device, requires_grad=True)
        getattr(torch, name)(x, y).sum().backward()
        assert x.grad.detach().cpu().tolist() == exp_gx
        assert y.grad.detach().cpu().tolist() == exp_gy

    # clamp keeps inclusive full gradient (1.0) at both endpoints
    xc = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], device=device, requires_grad=True)
    zc = torch.clamp(xc, -1.0, 1.0)
    zc.sum().backward()
    assert zc.detach().cpu().tolist() == [-1.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.0]
    assert xc.grad.detach().cpu().tolist() == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_erfc_boundary_and_interior_gradients(device, dtype):
    pts = [-2.0, -0.5, -0.0, 0.0, 0.5, 2.0, 4.0]
    x = torch.tensor(pts, dtype=dtype, device=device, requires_grad=True)
    y = torch.erfc(x)
    (g1,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), x)

    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    ref_y = [math.erfc(v) for v in pts]
    ref_g1 = [-2.0 * inv_sqrt_pi * math.exp(-(v * v)) for v in pts]
    ref_g2 = [4.0 * v * inv_sqrt_pi * math.exp(-(v * v)) for v in pts]

    tol = 1e-5 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(y.detach().cpu(), torch.tensor(ref_y, dtype=dtype), rtol=tol, atol=tol)
    torch.testing.assert_close(g1.detach().cpu(), torch.tensor(ref_g1, dtype=dtype), rtol=tol, atol=tol)
    torch.testing.assert_close(g2.detach().cpu(), torch.tensor(ref_g2, dtype=dtype), rtol=tol, atol=tol)

    # NaN propagates to both value and gradient
    xn = torch.tensor([float("nan")], dtype=dtype, device=device, requires_grad=True)
    yn = torch.erfc(xn)
    yn.sum().backward()
    assert math.isnan(float(yn.item()))
    assert math.isnan(float(xn.grad.item()))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_erfcx_boundary_and_interior_gradients(device, dtype):
    pts = [-4.0, -0.46875, -0.0, 0.0, 0.46875, 2.0, 4.0, 10.0]
    x = torch.tensor(pts, dtype=dtype, device=device, requires_grad=True)
    y = torch.special.erfcx(x)
    (g1,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), x)

    # Reference values via float64 analytic identities:
    # erfcx'(x) = 2*x*erfcx(x) - 2/sqrt(pi), erfcx''(x) = 2*erfcx(x) + 2*x*erfcx'(x)
    two_inv_sqrt_pi = 2.0 / math.sqrt(math.pi)
    ref_y = []
    ref_g1 = []
    ref_g2 = []
    for v in pts:
        if v <= 10.0:
            ev = math.exp(v * v) * math.erfc(v)
        else:
            ev = 1.0 / (v * math.sqrt(math.pi))
        d1 = 2.0 * v * ev - two_inv_sqrt_pi
        d2 = 2.0 * ev + 2.0 * v * d1
        ref_y.append(ev)
        ref_g1.append(d1)
        ref_g2.append(d2)

    rtol = 1e-4 if dtype == torch.float32 else 1e-9
    atol = 1e-5 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(y.detach().cpu(), torch.tensor(ref_y, dtype=dtype), rtol=rtol, atol=atol)
    torch.testing.assert_close(g1.detach().cpu(), torch.tensor(ref_g1, dtype=dtype), rtol=rtol, atol=atol)
    torch.testing.assert_close(g2.detach().cpu(), torch.tensor(ref_g2, dtype=dtype), rtol=rtol, atol=atol)

    # Large-x asymptotic stability (no catastrophic cancellation) and NaN propagation
    x_big = torch.tensor([100.0], dtype=torch.float64, device=device, requires_grad=True)
    y_big = torch.special.erfcx(x_big)
    y_big.sum().backward()
    torch.testing.assert_close(
        x_big.grad.detach().cpu(),
        torch.tensor([-5.641049762594719e-05], dtype=torch.float64),
        rtol=1e-6,
        atol=1e-11,
    )

    xn = torch.tensor([float("nan")], dtype=dtype, device=device, requires_grad=True)
    yn = torch.special.erfcx(xn)
    yn.sum().backward()
    assert math.isnan(float(yn.item()))
    assert math.isnan(float(xn.grad.item()))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log_ndtr_boundary_and_interior_gradients(device, dtype):
    s2 = math.sqrt(2.0)
    pts = [-4.0 * s2, -0.46875 * s2, -0.0, 0.0, 0.5, 0.5 * s2, 2.0, 4.0 * s2]
    x = torch.tensor(pts, dtype=dtype, device=device, requires_grad=True)
    y = torch.special.log_ndtr(x)
    (g1,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), x)

    # Reference via Phi(x) = 0.5 * erfc(-x / sqrt(2)), phi(x) = exp(-x^2/2)/sqrt(2*pi)
    # log_ndtr'(x) = phi(x)/Phi(x), log_ndtr''(x) = -x*g1 - g1^2
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    ref_y = []
    ref_g1 = []
    ref_g2 = []
    for v in pts:
        phi = math.exp(-0.5 * v * v) * inv_sqrt_2pi
        cdf = 0.5 * math.erfc(-v / s2)
        d1 = phi / cdf
        d2 = -v * d1 - d1 * d1
        ref_y.append(math.log(cdf))
        ref_g1.append(d1)
        ref_g2.append(d2)

    rtol = 1e-4 if dtype == torch.float32 else 1e-9
    atol = 1e-5 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(y.detach().cpu(), torch.tensor(ref_y, dtype=dtype), rtol=rtol, atol=atol)
    torch.testing.assert_close(g1.detach().cpu(), torch.tensor(ref_g1, dtype=dtype), rtol=rtol, atol=atol)
    torch.testing.assert_close(g2.detach().cpu(), torch.tensor(ref_g2, dtype=dtype), rtol=rtol, atol=atol)

    # Deep negative tail stability and NaN propagation
    x_tail = torch.tensor([-20.0], dtype=torch.float64, device=device, requires_grad=True)
    y_tail = torch.special.log_ndtr(x_tail)
    y_tail.sum().backward()
    assert math.isfinite(float(y_tail.item())) and float(y_tail.item()) < -200.0
    assert math.isfinite(float(x_tail.grad.item())) and float(x_tail.grad.item()) > 20.0

    xn = torch.tensor([float("nan")], dtype=dtype, device=device, requires_grad=True)
    yn = torch.special.log_ndtr(xn)
    yn.sum().backward()
    assert math.isnan(float(yn.item()))
    assert math.isnan(float(xn.grad.item()))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_relu6_and_softshrink_boundary_gradients(device, dtype):
    # ReLU6 saturates with zero gradient at both endpoints (0 and 6) and keeps NaN grad = 1
    x = torch.tensor(
        [-1.0, 0.0, 3.0, 6.0, 7.0, float("nan")],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    y = torch.nn.functional.relu6(x)
    y.sum().backward()
    assert y.dtype == dtype
    assert x.grad.dtype == dtype
    yv = y.detach().float().cpu().tolist()
    assert yv[:5] == [0.0, 0.0, 3.0, 6.0, 6.0]
    assert math.isnan(yv[5])
    assert x.grad.detach().float().cpu().tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]

    # Softshrink has zero gradient at x == +/-lambd (and at 0 when lambd == 0) and keeps NaN grad = 1
    for lambd, exp_y, exp_g in (
        (0.5, [-0.5, 0.0, 0.0, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
        (0.0, [-1.0, -0.5, 0.0, 0.5, 1.0], [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
    ):
        xs = torch.tensor(
            [-1.0, -0.5, 0.0, 0.5, 1.0, float("nan")],
            dtype=dtype,
            device=device,
            requires_grad=True,
        )
        ys = torch.nn.Softshrink(lambd=lambd)(xs)
        ys.sum().backward()
        assert ys.dtype == dtype
        assert xs.grad.dtype == dtype
        ysv = ys.detach().float().cpu().tolist()
        assert ysv[:5] == exp_y
        assert math.isnan(ysv[5])
        assert xs.grad.detach().float().cpu().tolist() == exp_g
