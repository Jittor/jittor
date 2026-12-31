"""Torch 2.11 linalg regressions for issues #19455 through #19458."""
from collections import namedtuple

import numpy as np
import pytest
import torch

import jittor as jt
from _helpers.capability import require_accelerator
from _helpers.cupy_bridge import requires_cuda_numpy_code


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda")):
        yield request.param


def _require_eig(device):
    if device == "cuda":
        requires_cuda_numpy_code()
        import cupy
        from cupyx.cusolver import check_availability
        if not hasattr(cupy.linalg, "eig") or not check_availability("geev"):
            pytest.skip("CUDA eig needs CuPy with cuSOLVER geev")


def _check(value, expected, device, **kwargs):
    assert value.device.type == device
    np.testing.assert_allclose(value.detach().cpu().numpy(), expected, **kwargs)


@pytest.mark.parametrize("dtype,values", [
    (torch.float32, [np.inf, -np.inf, np.nan, 1e38, -1e38, 1e37, -1e37]),
    (torch.float64, [np.inf, -np.inf, np.nan, 1e308, -1e308, 1e100, -1e200]),
])
def test_matrix_exp_extremes(device, dtype, values):
    for value in values:
        x = torch.tensor([[value, 0.], [0., 1.]], dtype=dtype, device=device)
        result = torch.linalg.matrix_exp(x)
        assert result.dtype == dtype
        expected = [[0., 0.], [0., 1.]] if np.isfinite(value) and value < 0 else np.full((2, 2), np.nan)
        _check(result, expected, device, equal_nan=True)


def test_matrix_exp_mixed_batch_and_grad(device):
    scalar = torch.tensor([[np.inf]], device=device)
    _check(torch.linalg.matrix_exp(scalar), [[np.inf]], device)
    x = torch.tensor([[[0., 1.], [-1., 0.]], [[np.inf, 0.], [0., 1.]]], device=device)
    result = torch.linalg.matrix_exp(x)
    c, s = np.cos(1.), np.sin(1.)
    _check(result[0], [[c, s], [-s, c]], device, atol=1e-6)
    _check(result[1], np.full((2, 2), np.nan), device)
    a = x[0].clone().requires_grad_(True)
    g, = torch.autograd.grad(torch.linalg.matrix_exp(a).trace(), a)
    _check(g, [[c, -s], [s, c]], device, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_eigvals_second_derivative(device, dtype):
    _require_eig(device)
    for values in ([[1., 2.], [3., 4.]], [[1., 2., 3.], [4., 5., 6.], [7., 8., 10.]]):
        for fn, linear in ((torch.linalg.eigvals, False), (torch.linalg.eigvals, True),
                           (lambda x: torch.linalg.eig(x)[0], False)):
            x = torch.tensor(values, device=device, dtype=dtype, requires_grad=True)
            w = fn(x).real
            loss = w.sum() if linear else (w ** 2).sum()
            g, = torch.autograd.grad(loss, x, create_graph=True)
            h, = torch.autograd.grad((g * g).sum(), x)
            a = np.array(values)
            tol = 2e-4 if dtype == torch.float32 else 1e-9
            _check(g, np.eye(len(a)) if linear else 2 * a.T, device, atol=tol, rtol=tol)
            _check(h, np.zeros_like(a) if linear else 8 * a, device, atol=tol, rtol=tol)


@pytest.mark.parametrize("hermitian", [False, True])
def test_pinv_tolerances(device, hermitian):
    def pinv(x, **kwargs):
        return torch.linalg.pinv(x, hermitian=hermitian, **kwargs)

    d = torch.tensor([[1., 0.], [0., .12]], device=device)
    tiny = torch.tensor([[1., 0.], [0., 1e-8]], device=device)
    singular = torch.tensor([[1., 0.], [0., 0.]], device=device)
    cutoff = [[1., 0.], [0., 0.]]
    kept = [[1., 0.], [0., 1e8]]
    for kw in (dict(atol=.05, rtol=.1), dict(atol=.05)):
        _check(pinv(d, **kw), np.diag([1., 1 / .12]), device, rtol=1e-5)
    for kw in (dict(atol=-1.), dict(atol=0.), dict(atol=1e-6, rtol=-1.)):
        _check(pinv(tiny, **kw), cutoff, device)
    _check(pinv(tiny, rcond=-1.), kept, device)
    atol = torch.tensor([0., 1e-10], device=device)
    _check(pinv(tiny, atol=atol), [cutoff, kept], device)
    _check(pinv(torch.stack([tiny, singular]), rcond=-1.), [kept, cutoff], device)
    for kw in (dict(rcond=-1.), dict(rcond=-.5), dict(rcond=0.), dict(rtol=-1.), dict(atol=-1.)):
        _check(pinv(singular, **kw), cutoff, device)
    for dtype in (torch.float64, torch.complex64):
        _check(pinv(singular.to(dtype), rcond=-1.), cutoff, device)
    for kw in (dict(atol=1e-9), dict(rtol=1e-9)):
        with pytest.raises(TypeError):
            pinv(singular, rcond=-1., **kw)
    # Both negative is different: PyTorch's max is then negative as well.
    if not hermitian:
        _check(pinv(singular, atol=-1., rtol=-1.), [[np.nan, np.nan], [np.nan, np.inf]], device)


_SINGLE = ("det", "inv", "inverse", "eigvals", "eigvalsh", "matrix_rank",
           "matrix_power", "cond", "norm", "vector_norm", "matrix_norm", "svdvals")
_FIELDS = {
    "slogdet": "sign logabsdet",
    "svd": "U S Vh",
    "qr": "Q R",
    "eig": "eigenvalues eigenvectors",
    "lstsq": "solution residuals rank singular_values",
}


@pytest.mark.parametrize("name", [*_SINGLE, *_FIELDS])
def test_linalg_out(device, name):
    if name in ("eig", "eigvals"):
        _require_eig(device)
    if device == "cuda" and name in ("qr", "lstsq", "slogdet", "det"):
        requires_cuda_numpy_code()
    a = torch.tensor([[4., 1.], [1., 3.]], device=device)
    g = torch.tensor([[1., 2.], [3., 4.]], device=device)
    fn = torch.inverse if name == "inverse" else getattr(torch.linalg, name)
    args = (a,) if name in ("det", "inv", "inverse", "eigvalsh", "slogdet") else (g,)
    if name == "matrix_power":
        args = (g, 2)
    if name == "lstsq":
        args = (g, torch.tensor([[1.], [1.]], device=device))
    expected = fn(*args)
    multi = name in _FIELDS
    values = expected if multi else (expected,)
    for resize in (False, True):
        buffers = tuple(torch.full((0,) if resize else t.shape, 42, dtype=t.dtype, device=device)
                        for t in values)
        if multi:
            out = namedtuple("Buffers", _FIELDS[name])(*buffers) if resize else buffers
        else:
            out = buffers[0]
        ret = fn(*args, out=out)
        if multi:
            assert isinstance(ret, getattr(torch.return_types, "linalg_" + name + "_out"))
            for i, field in enumerate(_FIELDS[name].split()):
                assert getattr(ret, field) is ret[i] is buffers[i]
        else:
            assert ret is out
        for buf, value in zip(buffers, values):
            assert buf.dtype == value.dtype and tuple(buf.shape) == tuple(value.shape)
            _check(buf, value.detach().cpu().numpy(), device, rtol=1e-5, atol=1e-6)
    if name == "lstsq":
        assert ret.residuals.numel() == ret.singular_values.numel() == 0
        assert ret.rank.numel() == (0 if device == "cuda" else 1)
        _check(ret.solution, [[-1.], [1.]], device, atol=1e-5)


def test_out_alias_and_validation(device):
    a = torch.tensor([[4., 1.], [1., 3.]], device=device)
    base = torch.full((2, 4), 42., device=device)
    view = base[:, ::2]
    assert torch.linalg.matrix_power(a, 2, out=view) is view
    _check(base, [[17, 42, 7, 42], [7, 42, 10, 42]], device)
    assert torch.inverse(a, out=a) is a
    _check(a, np.array([[3., -1.], [-1., 4.]]) / 11, device, atol=1e-6)
    with pytest.raises(RuntimeError):
        torch.linalg.inv(a, out=a.double())
    with pytest.raises(RuntimeError):
        torch.linalg.vector_norm(a, out=torch.empty((), dtype=torch.float64, device=device))
    with pytest.raises(RuntimeError):
        torch.linalg.inv(a.clone().requires_grad_(True), out=a)
    if device == "cuda":
        with pytest.raises(RuntimeError):
            torch.linalg.inv(a, out=torch.empty((2, 2), device="cpu"))
    with pytest.raises(TypeError):
        torch.linalg.svd(a, out=(a, a))
    first = torch.full_like(a, 42.)
    with pytest.raises(RuntimeError):
        torch.linalg.svd(a, out=(first, a.double(), a))
    _check(first, np.full((2, 2), 42.), device)
    wrong_shape = torch.empty(3, device=device)
    with pytest.warns(UserWarning, match="was resized"):
        assert torch.linalg.norm(a, out=wrong_shape) is wrong_shape
    assert tuple(wrong_shape.shape) == ()
    rank = torch.empty((), dtype=torch.int32, device=device)
    assert torch.linalg.matrix_rank(a, out=rank) is rank
    assert rank.item() == 2


def test_complex_out(device):
    _require_eig(device)
    a = torch.tensor([[1., 2.], [3., 4.]], device=device)
    with pytest.raises(RuntimeError):
        torch.linalg.eigvals(a, out=torch.empty(2, device=device))
    buf = torch.empty(2, dtype=torch.complex128, device=device)
    assert torch.linalg.eigvals(a, out=buf) is buf
    np.testing.assert_allclose(np.sort(buf.cpu().numpy()), [-.37228132, 5.37228132], atol=1e-5)
    s = torch.empty(0, device=device)
    torch.linalg.svdvals(a.to(torch.complex64), out=s)
    _check(s, [5.4649857, .3659662], device, atol=1e-5)


def test_complex_spectrum_out(device):
    a = torch.tensor([[4., 1.], [1., 3.]], device=device, dtype=torch.complex64)
    for fn, args, expected in (
        (torch.linalg.matrix_rank, (), 2),
        (torch.linalg.cond, (), 1.9387487),
        (torch.linalg.matrix_norm, (2,), 4.618034),
        (torch.linalg.matrix_norm, ("nuc",), 7.),
    ):
        dtype = torch.int64 if fn is torch.linalg.matrix_rank else torch.float32
        buf = torch.empty((), dtype=dtype, device=device)
        assert fn(a, *args, out=buf) is buf
        _check(buf, expected, device, rtol=1e-5)
