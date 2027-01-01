"""Torch functional contracts and numerical regressions for #19478–#19481."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from _device_assertions import require_residency
from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    import jittor as jt

    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


def check(value, expected, device, *, rtol=1e-5, atol=1e-7):
    require_residency(value, device)
    actual = value.detach().cpu().numpy()
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("lower,upper,message", [
    (.3, .1, "Lower bound should be less than or equal"),
    (math.nan, .3, "lower bound must be finite"),
    (-math.inf, .3, "lower bound must be finite"),
    (.1, math.nan, "upper bound must be finite"),
    (.1, math.inf, "upper bound must be finite"),
])
def test_rrelu_checks_bounds_on_forward(device, lower, upper, message):
    module = torch.nn.RReLU(lower, upper)
    np.testing.assert_equal([module.lower, module.upper], [lower, upper])
    for training in (False, True):
        module.train(training)
        for values in ([-2., -1., -.5, 0., .5, 1., 2.], [1., 2.]):
            x = torch.tensor(values, device=device)
            with pytest.raises(RuntimeError, match=message):
                F.rrelu(x, lower, upper, training=training)
            with pytest.raises(RuntimeError, match=message):
                module(x)


@pytest.mark.parametrize("lower,upper,slope", [(.1, .3, .2), (.2, .2, .2), (-.7, -.2, -.45)])
def test_rrelu_valid_bounds(device, lower, upper, slope):
    x = torch.tensor([-2., -1., -.5, 0., .5, 1., 2.], device=device, requires_grad=True)
    expected = [-2 * slope, -slope, -.5 * slope, 0., .5, 1., 2.]
    y = F.rrelu(input=x, lower=lower, upper=upper, training=False)
    check(y, expected, device)
    check(torch.nn.RReLU(lower, upper).eval()(x), expected, device)
    check(torch.autograd.grad(y.sum(), x)[0], [slope] * 4 + [1.] * 3, device)
    if lower == upper:
        check(F.rrelu(x, lower, upper, training=True), expected, device)


def test_rrelu_inplace(device):
    x = torch.tensor([-1., 1.], device=device)
    assert F.rrelu(x, .1, .3, inplace=True) is x
    check(x, [-.2, 1.], device)


def test_cosine_arguments_and_distance_dtypes(device):
    x = torch.ones(2, 2, 3, device=device)
    for dim in ((1, 2), [1, 2]):
        with pytest.raises(TypeError, match="dim"):
            F.cosine_similarity(x, x, dim=dim)
    with pytest.raises(RuntimeError, match="eps"):
        F.cosine_similarity(x, x, eps=-1.)
    a = torch.tensor([[1, 2]], device=device)
    b = torch.tensor([[2, 1]], device=device)
    with pytest.raises(RuntimeError, match="common dtype"):
        F.cosine_similarity(a, b)
    flags = torch.tensor([[True, False]], device=device)
    with pytest.raises(RuntimeError, match="common dtype"):
        F.cosine_similarity(flags, b.bool())
    with pytest.raises(RuntimeError, match="bool"):
        F.pairwise_distance(flags, b.bool())
    distance = F.pairwise_distance(a, b)
    assert distance.dtype == torch.float32
    check(distance, [math.sqrt(2)], device)
    check(F.cosine_similarity(a, b.float()), [.8], device)


@pytest.mark.parametrize("p,value,grad", [
    (1., 5., [1., 1.]), (math.inf, 4., [0., 1.]),
    (0., 2., [0., 0.]), (.5, 9., [3., 1.5]),
])
def test_pairwise_distance_orders(device, p, value, grad):
    x = torch.tensor([[2., 5.]], device=device, requires_grad=True)
    y = torch.ones_like(x)
    distance = F.pairwise_distance(x, y, p=p, eps=0., keepdim=True)
    check(distance, [[value]], device)
    if p:
        check(torch.autograd.grad(distance.sum(), x)[0], [grad], device)


def test_cosine_normal_and_zero_rows(device):
    a = torch.tensor([[1., 2., 3.], [0., 0., 0.]], device=device)
    b = torch.tensor([[1., 2., 3.], [1., -1., 0.]], device=device)
    check(F.cosine_similarity(a, b), [1., 0.], device)
    check(F.cosine_similarity(a.t(), b.t(), dim=0), [1., 0.], device)


@pytest.mark.parametrize("dtype,scale,rows,expected", [
    (torch.float32, 1e19, 1, 2 ** -.5),
    (torch.float32, 1.5e19, 1, 0.),
    (torch.float32, 2e19, 1, 0.),
    (torch.float32, 1e20, 2, 0.),
    (torch.float32, 1e30, 1, 0.),
    (torch.float64, 1e160, 1, 0.),
    (torch.float16, 1000., 1, 2 ** -.5),
])
def test_cosine_large_values_and_gradients(device, dtype, scale, rows, expected):
    a = torch.tensor([[scale, scale]] * rows, device=device, dtype=dtype, requires_grad=True)
    b = torch.tensor([[scale, 0.]], device=device, dtype=dtype, requires_grad=True)
    y = F.cosine_similarity(a, b, dim=-1)
    assert y.dtype == dtype
    da, db = torch.autograd.grad(y.sum(), (a, b))
    tol = .003 if dtype == torch.float16 else 1e-5
    check(y, [expected] * rows, device, rtol=tol, atol=0)
    half = expected / (2 * scale)
    check(da, [[half, -half]] * rows, device, rtol=tol, atol=0)
    atol = 1e-6 if dtype == torch.float16 else 1e-25
    check(db, [[0., rows * expected / scale]], device, rtol=tol, atol=atol if expected else 0)


def test_cosine_overflow_strided_axis(device):
    a = torch.tensor([[2e19, 2e19], [2e19, 2e19]], device=device, requires_grad=True)
    b = torch.tensor([[2e19, 2e19], [0., -2e19]], device=device, requires_grad=True)
    y = F.cosine_similarity(a, b, dim=0)
    da, db = torch.autograd.grad(y.sum(), (a, b))
    check(y, [0., 0.], device)
    check(da, np.zeros((2, 2)), device)
    check(db, np.zeros((2, 2)), device)


def test_cosine_rejects_complex_unit_vector(device):
    x = torch.tensor([[1.+2.j, 3.-4.j]], device=device, dtype=torch.complex64)
    with pytest.raises(RuntimeError, match="common dtype is ComplexFloat"):
        F.cosine_similarity(x, x)


_NORMAL = [[3., 4.], [0., 0.], [1., -2.]]
_UNIT = [[.6, .8], [0., 0.], [1 / math.sqrt(5), -2 / math.sqrt(5)]]


@pytest.mark.parametrize("p,eps,squared", [
    (2., 1e-12, False), (2., 1e-12, True), (2., 1e-6, False), (1., 1e-12, False),
])
def test_normalize_zero_row_backward(device, p, eps, squared):
    x = torch.tensor(_NORMAL, device=device, requires_grad=True)
    y = F.normalize(x, p=p, dim=1, eps=eps)
    if p == 2:
        check(y, _UNIT, device)
    (dx,) = torch.autograd.grad((y * y).sum() if squared else y.sum(), x)
    if squared:
        check(dx, np.zeros((3, 2)), device)
    elif p == 2:
        check(dx, [[.032, -.024], [1 / eps] * 2, [.5366563, .26832816]], device)
    else:
        check(dx[1], [1 / eps] * 2, device)


def test_normalize_out_overwrite_resize_and_alias(device):
    x = torch.tensor(_NORMAL, device=device)
    out = torch.full_like(x, 9.)
    assert F.normalize(x, dim=1, out=out) is out
    check(out, _UNIT, device)
    out = torch.empty(0, dtype=torch.float64, device=device)
    assert F.normalize(x, 2., 1, 1e-12, out) is out
    assert out.dtype == torch.float64
    check(out, _UNIT, device)
    for shape in ((2, 3), (1, 1, 2)):
        out = torch.zeros(shape, device=device)
        with pytest.warns(UserWarning, match="resized"):
            assert F.normalize(x[:1], out=out) is out
        check(out, _UNIT[:1], device)
    base = torch.full((5, 2), 9., device=device)
    view = base[1:4]
    assert F.normalize(x, out=view) is view
    check(base, [[9., 9.], *_UNIT, [9., 9.]], device)
    assert F.normalize(x, out=x) is x
    check(x, _UNIT, device)


def test_normalize_out_failures_do_not_mutate(device):
    x = torch.tensor(_NORMAL, device=device)
    with pytest.raises(TypeError, match="out"):
        F.normalize(x, out=object())
    integers = torch.zeros(1, dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError, match="cast"):
        F.normalize(x, out=integers)
    check(integers, [0], device)
    with pytest.raises(RuntimeError, match="single memory location"):
        F.normalize(x, out=x[:1].expand_as(x))
    base = torch.zeros(4, 2, device=device)
    with pytest.raises(RuntimeError, match="single memory location"):
        F.normalize(base[:3], out=base[1:])
    out = torch.full_like(x, 9., requires_grad=True)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        F.normalize(x, out=out)
    out = out.detach()
    x.requires_grad_()
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        F.normalize(x, out=out)
    check(out, np.full((3, 2), 9.), device)
    with torch.no_grad():
        assert F.normalize(x, out=out) is out
    check(out, _UNIT, device)


def test_bilinear_signature_values_and_gradients(device):
    a = torch.tensor([[1., 0.], [0., 1.]], device=device, requires_grad=True)
    b = torch.tensor([[1., 2., 1.], [1., 1., 2.]], device=device, requires_grad=True)
    w = torch.tensor([[[1., 1., 1.5], [1., -.25, .25]],
                      [[2., 4., 1.25], [1., .75, 5.]]], device=device, requires_grad=True)
    bias = torch.tensor([.5, -.5], device=device, requires_grad=True)
    expected = [[4.5, 11.25], [1.25, 11.75]]
    check(F.bilinear(a, b, w), expected, device)
    check(F.bilinear(a, b, w, bias=None), expected, device)
    check(F.bilinear(input1=a, input2=b, weight=w), expected, device)
    with pytest.raises(TypeError):
        F.bilinear(in1=a, in2=b, weight=w, bias=None)
    y = F.bilinear(input1=a, input2=b, weight=w, bias=bias)
    check(y, [[5., 10.75], [1.75, 11.25]], device)
    check(F.bilinear(a, b, w, bias), [[5., 10.75], [1.75, 11.25]], device)
    da, db, dw, dbias = torch.autograd.grad(y.sum(), (a, b, w, bias))
    check(da, [[15.75, 8.25], [13.5, 13.]], device)
    check(db, [[3., 5., 2.75], [2., .5, 5.25]], device)
    check(dw, [[[1., 2., 1.], [1., 1., 2.]]] * 2, device)
    check(dbias, [2., 2.], device)


def test_bilinear_bias_contract(device):
    a = torch.ones(2, 2, device=device)
    b = torch.ones(2, 3, device=device)
    w = torch.ones(2, 2, 3, device=device)
    for bad in ([[.1, .2]], [.1, .2, .3]):
        with pytest.raises(RuntimeError, match="bias"):
            F.bilinear(a, b, w, torch.tensor(bad, device=device))
    with pytest.raises(IndexError):
        F.bilinear(a, b, w, torch.tensor(.5, device=device))
    module = torch.nn.Bilinear(2, 3, 4, bias=False).to(device)
    assert module.bias is None
    assert tuple(module(a, b).shape) == (2, 4)


def test_bilinear_rejects_matrix_even_with_matching_first_axis(device):
    x = torch.ones(2, 2, device=device)
    weight = torch.ones(2, 2, 2, device=device)
    with pytest.raises(RuntimeError, match="bias"):
        F.bilinear(x, x, weight, torch.ones(2, 1, device=device))
