"""Regression tests for Torch ``out=`` autograd rejection and naming contracts."""

import re
import warnings

import numpy as np
import pytest
import torch

from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    return request.param


def _mk(shape, device, requires_grad=False, dtype=torch.float32):
    numel = 1
    for dim in shape:
        numel *= dim
    if dtype.is_complex:
        t = (torch.arange(1, numel + 1, dtype=torch.float32, device=device).reshape(shape) / 4.0).to(dtype)
    elif dtype.is_floating_point:
        t = torch.arange(1, numel + 1, dtype=dtype, device=device).reshape(shape) / 4.0
    else:
        t = torch.arange(1, numel + 1, dtype=dtype, device=device).reshape(shape)
    if requires_grad:
        t = t.requires_grad_(True)
    return t


def _sentinel(shape, device, requires_grad=False, dtype=torch.float32):
    out = torch.zeros(shape, dtype=dtype, device=device) - 7.0
    if requires_grad:
        out = out.requires_grad_(True)
    return out


def _expected_msg(op_name):
    return (
        rf"^{re.escape(op_name)}\(\): functions with out=\.\.\. arguments don't support "
        r"automatic differentiation, but one of the arguments requires grad\.$"
    )


def _assert_sentinel_untouched(out, expected_rg):
    assert bool(out.requires_grad) is expected_rg
    vals = out.detach().cpu().numpy()
    np.testing.assert_array_equal(vals, np.full(vals.shape, -7.0, dtype=vals.dtype))


_GROUP_A_CASES = (
    ("add", "add", (2, 3)),
    ("sub", "sub", (2, 3)),
    ("subtract", "sub", (2, 3)),
    ("mul", "mul", (2, 3)),
    ("multiply", "mul", (2, 3)),
    ("maximum", "maximum", (2, 3)),
    ("minimum", "minimum", (2, 3)),
    ("matmul", "matmul", (2, 2)),
    ("bmm", "bmm", (2, 3, 2)),
    ("baddbmm", "baddbmm", (2, 3, 2)),
    ("sigmoid", "sigmoid", (2, 3)),
    ("neg", "neg", (2, 3)),
    ("sqrt", "sqrt", (2, 3)),
    ("rsqrt", "rsqrt", (2, 3)),
    ("reciprocal", "reciprocal", (2, 3)),
    ("sum_dim", "sum", (2,)),
    ("mean_dim", "mean", (2,)),
    ("mean_all", "mean", ()),
    ("amax", "amax", (2,)),
    ("amin", "amin", (2,)),
    ("prod_dim", "prod", (2,)),
    ("cumsum", "cumsum", (2, 3)),
    ("cumprod", "cumprod", (2, 3)),
    ("frac", "frac", (2, 3)),
)


def _invoke_group_a(case_name, d, rg, o):
    if case_name == "add":
        return torch.add(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "sub":
        return torch.sub(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "subtract":
        return torch.subtract(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "mul":
        return torch.mul(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "multiply":
        return torch.multiply(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "maximum":
        return torch.maximum(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "minimum":
        return torch.minimum(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "matmul":
        return torch.matmul(_mk((2, 3), d, rg), _mk((3, 2), d), out=o)
    if case_name == "bmm":
        return torch.bmm(_mk((2, 3, 4), d, rg), _mk((2, 4, 2), d), out=o)
    if case_name == "baddbmm":
        return torch.baddbmm(_mk((2, 3, 2), d), _mk((2, 3, 4), d, rg), _mk((2, 4, 2), d), out=o)
    if case_name == "sigmoid":
        return torch.sigmoid(_mk((2, 3), d, rg), out=o)
    if case_name == "neg":
        return torch.neg(_mk((2, 3), d, rg), out=o)
    if case_name == "sqrt":
        return torch.sqrt(_mk((2, 3), d, rg), out=o)
    if case_name == "rsqrt":
        return torch.rsqrt(_mk((2, 3), d, rg), out=o)
    if case_name == "reciprocal":
        return torch.reciprocal(_mk((2, 3), d, rg), out=o)
    if case_name == "sum_dim":
        return torch.sum(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "mean_dim":
        return torch.mean(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "mean_all":
        return torch.mean(_mk((2, 3), d, rg), out=o)
    if case_name == "amax":
        return torch.amax(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "amin":
        return torch.amin(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "prod_dim":
        return torch.prod(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "cumsum":
        return torch.cumsum(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "cumprod":
        return torch.cumprod(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "frac":
        return torch.frac(_mk((2, 3), d, rg), out=o)
    raise AssertionError(f"Unknown case: {case_name}")


@pytest.mark.parametrize("case_name, op_name, out_shape", _GROUP_A_CASES, ids=[c[0] for c in _GROUP_A_CASES])
def test_single_output_ops_reject_autograd_in_and_out(device, case_name, op_name, out_shape):
    pattern = _expected_msg(op_name)

    out_plain = _sentinel(out_shape, device, requires_grad=False)
    with pytest.raises(RuntimeError, match=pattern) as exc_in:
        _invoke_group_a(case_name, device, True, out_plain)
    assert type(exc_in.value) is RuntimeError
    _assert_sentinel_untouched(out_plain, False)

    out_leaf_rg = _sentinel(out_shape, device, requires_grad=True)
    with pytest.raises(RuntimeError, match=pattern) as exc_out:
        _invoke_group_a(case_name, device, False, out_leaf_rg)
    assert type(exc_out.value) is RuntimeError
    _assert_sentinel_untouched(out_leaf_rg, True)

    base = _sentinel(out_shape, device, requires_grad=True)
    out_nonleaf_rg = base * 1.0
    with pytest.raises(RuntimeError, match=pattern) as exc_nl:
        _invoke_group_a(case_name, device, False, out_nonleaf_rg)
    assert type(exc_nl.value) is RuntimeError
    _assert_sentinel_untouched(out_nonleaf_rg, True)


def test_frac_and_add_nonleaf_alias_rejection_preserves_values(device):
    base = _mk((2, 3), device, requires_grad=True)
    x = base * 2.0
    expected = x.detach().cpu().numpy().copy()
    with pytest.raises(RuntimeError, match=_expected_msg("frac")):
        torch.frac(x, out=x)
    np.testing.assert_array_equal(x.detach().cpu().numpy(), expected)

    y = _mk((2, 3), device)
    with pytest.raises(RuntimeError, match=_expected_msg("add")):
        torch.add(x, y, out=x)
    np.testing.assert_array_equal(x.detach().cpu().numpy(), expected)


def test_no_grad_allows_out_writes_and_preserves_requires_grad(device):
    x_rg = _mk((2, 3), device, requires_grad=True)
    x_pl = _mk((2, 3), device)
    y = _mk((2, 3), device)

    # input requires_grad, plain out under no_grad -> out stays requires_grad=False
    out_in = _sentinel((2, 3), device, requires_grad=False)
    with torch.no_grad():
        ret = torch.add(x_rg, y, out=out_in)
    assert ret is out_in
    assert out_in.requires_grad is False
    np.testing.assert_allclose(out_in.cpu().numpy(), [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]])

    # plain inputs, leaf out requires_grad under no_grad -> out stays requires_grad=True
    out_rg = _sentinel((2, 3), device, requires_grad=True)
    with torch.no_grad():
        ret2 = torch.add(x_pl, y, out=out_rg)
    assert ret2 is out_rg
    assert out_rg.requires_grad is True
    np.testing.assert_allclose(out_rg.detach().cpu().numpy(), [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]])

    # non-leaf out with requires_grad=True under no_grad
    base = _sentinel((2, 3), device, requires_grad=True)
    out_nl = base * 1.0
    with torch.no_grad():
        ret3 = torch.mul(x_pl, y, out=out_nl)
    assert ret3 is out_nl
    assert out_nl.requires_grad is True

    # additional ops under no_grad
    for fn, shape in (
        (lambda o: torch.sigmoid(x_rg, out=o), (2, 3)),
        (lambda o: torch.neg(x_rg, out=o), (2, 3)),
        (lambda o: torch.sqrt(x_rg, out=o), (2, 3)),
        (lambda o: torch.rsqrt(x_rg, out=o), (2, 3)),
        (lambda o: torch.reciprocal(x_rg, out=o), (2, 3)),
        (lambda o: torch.frac(x_rg, out=o), (2, 3)),
        (lambda o: torch.sum(x_rg, dim=1, out=o), (2,)),
        (lambda o: torch.mean(x_rg, dim=1, out=o), (2,)),
        (lambda o: torch.amax(x_rg, dim=1, out=o), (2,)),
        (lambda o: torch.prod(x_rg, dim=1, out=o), (2,)),
        (lambda o: torch.cumsum(x_rg, dim=1, out=o), (2, 3)),
    ):
        buf = _sentinel(shape, device, requires_grad=True)
        with torch.no_grad():
            res = fn(buf)
        assert res is buf
        assert buf.requires_grad is True


def test_out_autograd_precedence_and_strided_view_protection(device):
    x_rg = _mk((2, 3), device, requires_grad=True)
    y = _mk((2, 3), device)

    # Non-Tensor out raises TypeError first
    with pytest.raises(TypeError, match="out"):
        torch.add(x_rg, y, out="not_a_tensor")

    # Autograd rejection precedes wrong dtype, wrong shape (no resize/warning), and wrong device
    out_i32 = torch.zeros((2, 3), dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match=_expected_msg("add")):
        torch.add(x_rg, y, out=out_i32)

    out_small = _sentinel((1, 1), device)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(RuntimeError, match=_expected_msg("add")):
            torch.add(x_rg, y, out=out_small)
    assert tuple(out_small.shape) == (1, 1)
    _assert_sentinel_untouched(out_small, False)

    out_mm_f64 = torch.zeros((2, 2), dtype=torch.float64, device=device)
    with pytest.raises(RuntimeError, match=_expected_msg("mm")):
        torch.mm(_mk((2, 3), device, True), _mk((3, 2), device), out=out_mm_f64)

    if device == "cuda":
        with pytest.raises(RuntimeError, match=_expected_msg("add")):
            torch.add(x_rg, y, out=torch.zeros((2, 3), device="cpu"))

    # Strided non-contiguous view out is never mutated on rejection
    big = torch.full((4, 6), -7.0, device=device)
    view_out = big[::2, ::2]
    with pytest.raises(RuntimeError, match=_expected_msg("add")):
        torch.add(x_rg, y, out=view_out)
    assert bool((big == -7.0).all().item())

    # Strided view writes properly under no_grad
    with torch.no_grad():
        ret = torch.add(x_rg, y, out=view_out)
    assert ret is view_out
    np.testing.assert_allclose(big[::2, ::2].cpu().numpy(), [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]])
    assert float(big[0, 1].cpu().item()) == -7.0


@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
def test_softmax_and_log_softmax_out_contracts(device, name):
    fn = getattr(torch, name)
    x_plain = _mk((2, 3), device)
    ref = fn(x_plain, 1).detach().cpu().numpy()

    # Plain -> writes out, returns out, requires_grad=False
    out_plain = _sentinel((2, 3), device)
    ret = fn(x_plain, 1, out=out_plain)
    assert ret is out_plain
    assert ret.requires_grad is False and out_plain.requires_grad is False
    np.testing.assert_allclose(out_plain.cpu().numpy(), ref, atol=1e-6)

    # Trainable input + plain out -> writes out, ret is out, rg=True, backward raises derivative error
    x_rg = _mk((2, 3), device, requires_grad=True)
    out_in = _sentinel((2, 3), device)
    ret_in = fn(x_rg, 1, out=out_in)
    assert ret_in is out_in
    assert ret_in.requires_grad is True and out_in.requires_grad is True
    np.testing.assert_allclose(out_in.detach().cpu().numpy(), ref, atol=1e-6)
    with pytest.raises(RuntimeError, match=rf"derivative for aten::{name} is not implemented"):
        ret_in.sum().backward()

    # Leaf trainable out -> rejects with aten::softmax() / aten::log_softmax() and leaves out untouched
    out_rg = _sentinel((2, 3), device, requires_grad=True)
    with pytest.raises(RuntimeError, match=_expected_msg(f"aten::{name}")):
        fn(x_plain, 1, out=out_rg)
    _assert_sentinel_untouched(out_rg, True)

    # Leaf alias (out is x_rg) -> rejects with aten::(log_)softmax() and leaves x_rg untouched
    x_alias = _mk((2, 3), device, requires_grad=True)
    x_orig = x_alias.detach().cpu().numpy().copy()
    with pytest.raises(RuntimeError, match=_expected_msg(f"aten::{name}")):
        fn(x_alias, 1, out=x_alias)
    np.testing.assert_array_equal(x_alias.detach().cpu().numpy(), x_orig)

    # Non-leaf trainable out -> writes out, backward raises derivative error
    base = _sentinel((2, 3), device, requires_grad=True)
    out_nl = base * 1.0
    ret_nl = fn(x_plain, 1, out=out_nl)
    assert ret_nl is out_nl
    assert out_nl.requires_grad is True
    np.testing.assert_allclose(out_nl.detach().cpu().numpy(), ref, atol=1e-6)
    with pytest.raises(RuntimeError, match=rf"derivative for aten::{name} is not implemented"):
        ret_nl.sum().backward()

    # Under no_grad with trainable out -> writes out and preserves requires_grad=True
    out_ng = _sentinel((2, 3), device, requires_grad=True)
    with torch.no_grad():
        ret_ng = fn(x_rg, 1, out=out_ng)
    assert ret_ng is out_ng
    assert out_ng.requires_grad is True
    np.testing.assert_allclose(out_ng.detach().cpu().numpy(), ref, atol=1e-6)

    # dtype= matches out.dtype; wrong out dtype raises RuntimeError; resize empty & non-empty
    out_f64 = _sentinel((2, 3), device, dtype=torch.float64)
    assert fn(x_plain, 1, dtype=torch.float64, out=out_f64) is out_f64
    assert out_f64.dtype == torch.float64
    with pytest.raises(RuntimeError, match="dtype"):
        fn(x_plain, 1, out=torch.zeros((2, 3), dtype=torch.float64, device=device))

    out_empty = torch.empty(0, device=device)
    assert fn(x_plain, 1, out=out_empty) is out_empty
    assert tuple(out_empty.shape) == (2, 3)

    out_wrong_shape = _sentinel((3, 2), device)
    with pytest.warns(UserWarning, match="resized"):
        assert fn(x_plain, 1, out=out_wrong_shape) is out_wrong_shape
    assert tuple(out_wrong_shape.shape) == (2, 3)

    with pytest.raises(TypeError, match="out"):
        fn(x_plain, 1, out=123)
    with pytest.raises(TypeError, match="bogus"):
        fn(x_plain, 1, bogus=1)
    if device == "cuda":
        with pytest.raises(RuntimeError, match="device"):
            fn(x_plain, 1, out=torch.zeros((2, 3), device="cpu"))


def test_torch_relu_rejects_out_and_unexpected_kwargs(device):
    x_rg = _mk((2, 3), device, requires_grad=True)
    x_plain = _mk((2, 3), device)
    out_plain = _sentinel((2, 3), device)
    out_rg = _sentinel((2, 3), device, requires_grad=True)

    pattern = r"relu\(\) got an unexpected keyword argument 'out'"
    with pytest.raises(TypeError, match=pattern):
        torch.relu(x_rg, out=out_plain)
    _assert_sentinel_untouched(out_plain, False)

    with pytest.raises(TypeError, match=pattern):
        torch.relu(x_plain, out=out_rg)
    _assert_sentinel_untouched(out_rg, True)

    with pytest.raises(TypeError, match=r"relu\(\) got an unexpected keyword argument 'foo'"):
        torch.relu(x_plain, foo=1)

    # Keyword input= still works
    res = torch.relu(input=x_plain)
    np.testing.assert_allclose(res.cpu().numpy(), x_plain.cpu().numpy())


@pytest.mark.parametrize(
    "special_name, expected_op",
    [
        ("erf", "erf"),
        ("erfc", "erfc"),
        ("erfinv", "erfinv"),
        ("expm1", "expm1"),
        ("log1p", "log1p"),
        ("sinc", "sinc"),
        ("expit", "sigmoid"),
        ("logit", "logit"),
        ("i0", "i0"),
        ("logsumexp", "logsumexp"),
        ("entr", "special_entr"),
        ("ndtri", "special_ndtri"),
        ("log_ndtr", "special_log_ndtr"),
        ("erfcx", "special_erfcx"),
    ],
)
def test_special_out_autograd_op_names(device, special_name, expected_op):
    fn = getattr(torch.special, special_name)
    pattern = _expected_msg(expected_op)
    out_shape = (2,) if special_name == "logsumexp" else (2, 3)

    def _invoke(in_rg, out_buf):
        x = _mk((2, 3), device, in_rg)
        if special_name in ("erfinv", "logit", "ndtri"):
            x = (x * 0.25 + 0.1).detach().requires_grad_(in_rg)
        if special_name == "logsumexp":
            return fn(x, dim=1, out=out_buf)
        return fn(x, out=out_buf)

    out_in = _sentinel(out_shape, device, False)
    with pytest.raises(RuntimeError, match=pattern):
        _invoke(True, out_in)
    _assert_sentinel_untouched(out_in, False)

    out_rg = _sentinel(out_shape, device, True)
    with pytest.raises(RuntimeError, match=pattern):
        _invoke(False, out_rg)
    _assert_sentinel_untouched(out_rg, True)


def test_square_and_mm_out_autograd_exact_names_and_messages(device):
    # square reports pow()
    out_sq = _sentinel((2, 3), device)
    with pytest.raises(RuntimeError, match=_expected_msg("pow")):
        torch.square(_mk((2, 3), device, True), out=out_sq)
    _assert_sentinel_untouched(out_sq, False)

    out_sq_rg = _sentinel((2, 3), device, True)
    with pytest.raises(RuntimeError, match=_expected_msg("pow")):
        torch.square(_mk((2, 3), device), out=out_sq_rg)
    _assert_sentinel_untouched(out_sq_rg, True)

    # mm reports full message including ", but one of the arguments requires grad."
    out_mm = _sentinel((2, 2), device)
    with pytest.raises(RuntimeError, match=_expected_msg("mm")):
        torch.mm(_mk((2, 3), device, True), _mk((3, 2), device), out=out_mm)
    _assert_sentinel_untouched(out_mm, False)

    out_mm_rg = _sentinel((2, 2), device, True)
    with pytest.raises(RuntimeError, match=_expected_msg("mm")):
        torch.mm(_mk((2, 3), device), _mk((3, 2), device), out=out_mm_rg)
    _assert_sentinel_untouched(out_mm_rg, True)


@pytest.mark.parametrize(
    "fft_name, in_dtype, shape, expected_op",
    [
        ("fft", torch.float32, (4,), "_fft_r2c"),
        ("fft", torch.complex64, (4,), "_fft_c2c"),
        ("ifft", torch.complex64, (4,), "_fft_c2c"),
        ("fft2", torch.float32, (4, 4), "_fft_c2c"),
        ("fft2", torch.complex64, (4, 4), "_fft_c2c"),
        ("fftn", torch.float32, (4, 4), "_fft_c2c"),
        ("ifft2", torch.float32, (4, 4), "_fft_c2c"),
        ("ifftn", torch.complex64, (4, 4), "_fft_c2c"),
        ("rfft", torch.float32, (4,), "_fft_r2c"),
        ("rfft2", torch.float32, (4, 4), "_fft_r2c"),
        ("rfftn", torch.float32, (4, 4), "_fft_r2c"),
        ("irfft", torch.complex64, (4,), "_fft_c2r"),
        ("irfft2", torch.complex64, (4, 4), "_fft_c2r"),
        ("irfftn", torch.complex64, (4, 4), "_fft_c2r"),
        ("hfft", torch.complex64, (4,), "_fft_c2r"),
        ("hfft2", torch.complex64, (4, 4), "_fft_c2r"),
        ("ihfft2", torch.float32, (4, 4), "_fft_c2c"),
    ],
)
def test_fft_out_autograd_op_names(device, fft_name, in_dtype, shape, expected_op):
    fn = getattr(torch.fft, fft_name)
    probe_out = fn(_mk(shape, device, False, in_dtype))
    out_shape = tuple(probe_out.shape)
    out_dtype = probe_out.dtype
    pattern = _expected_msg(expected_op)

    out_in = _sentinel(out_shape, device, False, out_dtype)
    with pytest.raises(RuntimeError, match=pattern):
        fn(_mk(shape, device, True, in_dtype), out=out_in)
    _assert_sentinel_untouched(out_in, False)

    out_rg = _sentinel(out_shape, device, True, out_dtype)
    with pytest.raises(RuntimeError, match=pattern):
        fn(_mk(shape, device, False, in_dtype), out=out_rg)
    _assert_sentinel_untouched(out_rg, True)


def test_fft_frequency_out_autograd_op_names(device):
    for name, length in (("fftfreq", 4), ("rfftfreq", 3)):
        out_rg = _sentinel((length,), device, True)
        with pytest.raises(RuntimeError, match=_expected_msg(f"aten::fft_{name}")):
            getattr(torch.fft, name)(4, out=out_rg)
        _assert_sentinel_untouched(out_rg, True)


_SIBLING_SINGLE_CASES = (
    ("i0", "i0", (2, 3)),
    ("logit", "logit", (2, 3)),
    ("erfc", "erfc", (2, 3)),
    ("round", "round", (2, 3)),
    ("fmax", "fmax", (2, 3)),
    ("fmin", "fmin", (2, 3)),
    ("lgamma", "lgamma", (2, 3)),
    ("arctan2", "atan2", (2, 3)),
    ("stack", "stack", (2, 2, 3)),
    ("index_select", "index_select", (2, 2)),
    ("gather", "gather", (2, 2)),
    ("min_scalar", "min", ()),
    ("max_scalar", "max", ()),
    ("outer", "mul", (3, 2)),
    ("vecdot", "sum", (2,)),
    ("spmm", "mm", (2, 2)),
    ("solve", "_linalg_solve_ex", (2, 2)),
    ("solve_triangular", "linalg_solve_triangular", (2, 2)),
    ("cholesky", "linalg_cholesky_ex", (2, 2)),
    ("cholesky_solve", "cholesky_solve", (2, 2)),
    ("cholesky_inverse", "cholesky_inverse", (2, 2)),
    ("pinv", "linalg_pinv", (2, 2)),
)


def _invoke_sibling_single(case_name, d, rg, o):
    if case_name == "i0":
        return torch.i0(_mk((2, 3), d, rg), out=o)
    if case_name == "logit":
        return torch.logit((_mk((2, 3), d) * 0.25 + 0.1).detach().requires_grad_(rg), out=o)
    if case_name == "erfc":
        return torch.erfc(_mk((2, 3), d, rg), out=o)
    if case_name == "round":
        return torch.round(_mk((2, 3), d, rg), out=o)
    if case_name == "fmax":
        return torch.fmax(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "fmin":
        return torch.fmin(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "lgamma":
        return torch.lgamma(_mk((2, 3), d, rg), out=o)
    if case_name == "arctan2":
        return torch.arctan2(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "stack":
        return torch.stack([_mk((2, 3), d, rg), _mk((2, 3), d)], dim=0, out=o)
    if case_name == "index_select":
        return torch.index_select(_mk((2, 3), d, rg), 1, torch.tensor([0, 2], device=d), out=o)
    if case_name == "gather":
        return torch.gather(_mk((2, 3), d, rg), 1, torch.zeros((2, 2), dtype=torch.int64, device=d), out=o)
    if case_name == "min_scalar":
        return torch.min(_mk((2, 3), d, rg), out=o)
    if case_name == "max_scalar":
        return torch.max(_mk((2, 3), d, rg), out=o)
    if case_name == "outer":
        return torch.outer(_mk((3,), d, rg), _mk((2,), d), out=o)
    if case_name == "vecdot":
        return torch.linalg.vecdot(_mk((2, 3), d, rg), _mk((2, 3), d), out=o)
    if case_name == "spmm":
        return torch.spmm(torch.eye(2, device=d, requires_grad=rg), torch.eye(2, device=d), out=o)
    if case_name == "solve":
        return torch.linalg.solve(torch.eye(2, device=d, requires_grad=rg), torch.eye(2, device=d), out=o)
    if case_name == "solve_triangular":
        return torch.linalg.solve_triangular(torch.eye(2, device=d, requires_grad=rg), torch.eye(2, device=d), upper=True, out=o)
    if case_name == "cholesky":
        return torch.linalg.cholesky(torch.eye(2, device=d, requires_grad=rg), out=o)
    if case_name == "cholesky_solve":
        return torch.cholesky_solve(torch.eye(2, device=d, requires_grad=rg), torch.eye(2, device=d), out=o)
    if case_name == "cholesky_inverse":
        return torch.cholesky_inverse(torch.eye(2, device=d, requires_grad=rg), out=o)
    if case_name == "pinv":
        return torch.linalg.pinv(torch.eye(2, device=d, requires_grad=rg), out=o)
    raise AssertionError(f"Unknown case: {case_name}")


@pytest.mark.parametrize("case_name, op_name, out_shape", _SIBLING_SINGLE_CASES, ids=[c[0] for c in _SIBLING_SINGLE_CASES])
def test_sibling_single_output_ops_reject_autograd(device, case_name, op_name, out_shape):
    pattern = _expected_msg(op_name)
    out_in = _sentinel(out_shape, device, False)
    with pytest.raises(RuntimeError, match=pattern):
        _invoke_sibling_single(case_name, device, True, out_in)
    _assert_sentinel_untouched(out_in, False)

    out_rg = _sentinel(out_shape, device, True)
    with pytest.raises(RuntimeError, match=pattern):
        _invoke_sibling_single(case_name, device, False, out_rg)
    _assert_sentinel_untouched(out_rg, True)


_SIBLING_TUPLE_CASES = (
    ("sort", "sort", (2, 3)),
    ("topk", "topk", (2, 2)),
    ("min_dim", "min", (2,)),
    ("max_dim", "max", (2,)),
    ("median_dim", "median", (2,)),
    ("nanmedian_dim", "nanmedian", (2,)),
    ("mode", "mode", (2,)),
    ("kthvalue", "kthvalue", (2,)),
    ("cummax", "cummax", (2, 3)),
    ("cummin", "cummin", (2, 3)),
)


def _invoke_sibling_tuple(case_name, d, rg, o):
    if case_name == "sort":
        return torch.sort(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "topk":
        return torch.topk(_mk((2, 3), d, rg), 2, dim=1, out=o)
    if case_name == "min_dim":
        return torch.min(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "max_dim":
        return torch.max(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "median_dim":
        return torch.median(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "nanmedian_dim":
        return torch.nanmedian(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "mode":
        return torch.mode(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "kthvalue":
        return torch.kthvalue(_mk((2, 3), d, rg), 1, dim=1, out=o)
    if case_name == "cummax":
        return torch.cummax(_mk((2, 3), d, rg), dim=1, out=o)
    if case_name == "cummin":
        return torch.cummin(_mk((2, 3), d, rg), dim=1, out=o)
    raise AssertionError(f"Unknown case: {case_name}")


@pytest.mark.parametrize("case_name, op_name, out_shape", _SIBLING_TUPLE_CASES, ids=[c[0] for c in _SIBLING_TUPLE_CASES])
def test_tuple_out_ops_reject_autograd(device, case_name, op_name, out_shape):
    pattern = _expected_msg(op_name)
    out_v = _sentinel(out_shape, device, False)
    out_i = torch.full(out_shape, -7, dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError, match=pattern):
        _invoke_sibling_tuple(case_name, device, True, (out_v, out_i))
    _assert_sentinel_untouched(out_v, False)
    assert bool((out_i == -7).all().item())

    out_v_rg = _sentinel(out_shape, device, True)
    out_i2 = torch.full(out_shape, -7, dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError, match=pattern):
        _invoke_sibling_tuple(case_name, device, False, (out_v_rg, out_i2))
    _assert_sentinel_untouched(out_v_rg, True)
    assert bool((out_i2 == -7).all().item())


def test_deferred_grad_and_nondiff_controls(device):
    # conj_physical: trainable input writes & fails backward; leaf trainable out rejects
    x_rg = _mk((2, 3), device, True)
    out_cp = _sentinel((2, 3), device)
    ret_cp = torch.conj_physical(x_rg, out=out_cp)
    assert ret_cp is out_cp and out_cp.requires_grad is True
    with pytest.raises(RuntimeError, match=r"derivative for aten::conj_physical is not implemented"):
        ret_cp.sum().backward()

    out_cp_rg = _sentinel((2, 3), device, True)
    with pytest.raises(RuntimeError, match=_expected_msg("aten::conj_physical")):
        torch.conj_physical(_mk((2, 3), device), out=out_cp_rg)
    _assert_sentinel_untouched(out_cp_rg, True)

    # aminmax: leaf trainable out rejects with aten::aminmax()
    out_lo_rg = _sentinel((2,), device, True)
    out_hi = _sentinel((2,), device)
    with pytest.raises(RuntimeError, match=_expected_msg("aten::aminmax")):
        torch.aminmax(_mk((2, 3), device), dim=1, out=(out_lo_rg, out_hi))
    _assert_sentinel_untouched(out_lo_rg, True)
    _assert_sentinel_untouched(out_hi, False)

    # aminmax: view of trainable leaf rejects with aten::aminmax() without mutating either buffer
    leaf_am = _sentinel((4,), device, True)
    out_hi2 = _sentinel((2,), device)
    with pytest.raises(RuntimeError, match=_expected_msg("aten::aminmax")):
        torch.aminmax(_mk((2, 3), device), dim=1, out=(leaf_am[:2], out_hi2))
    _assert_sentinel_untouched(leaf_am, True)
    _assert_sentinel_untouched(out_hi2, False)

    # aminmax: trainable input + plain outs -> both require grad and fail backward with aten::aminmax
    am_lo = _sentinel((2,), device)
    am_hi = _sentinel((2,), device)
    res_am_in = torch.aminmax(x_rg, dim=1, out=(am_lo, am_hi))
    assert res_am_in.min is am_lo and res_am_in.max is am_hi
    assert am_lo.requires_grad is True and am_hi.requires_grad is True
    with pytest.raises(RuntimeError, match=r"derivative for aten::aminmax is not implemented"):
        res_am_in.min.sum().backward()
    with pytest.raises(RuntimeError, match=r"derivative for aten::aminmax is not implemented"):
        res_am_in.max.sum().backward()

    # aminmax: plain input + one non-leaf trainable out -> both require grad and fail backward
    am_base = _sentinel((2,), device, True)
    am_nl = am_base * 1.0
    am_hi_plain = _sentinel((2,), device)
    res_am_nl = torch.aminmax(_mk((2, 3), device), dim=1, out=(am_nl, am_hi_plain))
    assert res_am_nl.min is am_nl and res_am_nl.max is am_hi_plain
    assert am_nl.requires_grad is True and am_hi_plain.requires_grad is True
    with pytest.raises(RuntimeError, match=r"derivative for aten::aminmax is not implemented"):
        res_am_nl.min.sum().backward()
    with pytest.raises(RuntimeError, match=r"derivative for aten::aminmax is not implemented"):
        res_am_nl.max.sum().backward()

    # Non-differentiable comparisons & boolean reductions remain allowed with trainable inputs
    y = _mk((2, 3), device)
    out_bool = torch.zeros((2, 3), dtype=torch.bool, device=device)
    assert torch.eq(x_rg, y, out=out_bool) is out_bool
    assert out_bool.requires_grad is False
    out_red = torch.zeros((2,), dtype=torch.bool, device=device)
    assert torch.all(x_rg, dim=1, out=out_red) is out_red
    assert torch.any(x_rg, dim=1, out=out_red) is out_red


def test_deferred_grad_view_of_trainable_leaf_rejection(device):
    leaf2d = _sentinel((4, 3), device, True)
    view2d = leaf2d[:2]
    x2d = _mk((2, 3), device)
    for op_name, call in (
        ("aten::softmax", lambda: torch.softmax(x2d, 1, out=view2d)),
        ("aten::log_softmax", lambda: torch.log_softmax(x2d, 1, out=view2d)),
        ("aten::conj_physical", lambda: torch.conj_physical(x2d, out=view2d)),
    ):
        with pytest.raises(RuntimeError, match=_expected_msg(op_name)):
            call()
        _assert_sentinel_untouched(leaf2d, True)

    leaf1d = _sentinel((8,), device, True, dtype=torch.complex64)
    x1d = _mk((4,), device)
    with pytest.raises(RuntimeError, match=_expected_msg("aten::conj_physical")):
        torch.fft.ifft(x1d, out=leaf1d[:4])
    _assert_sentinel_untouched(leaf1d, True)
    with pytest.raises(RuntimeError, match=_expected_msg("aten::conj_physical")):
        torch.fft.ihfft(x1d, out=leaf1d[:3])
    _assert_sentinel_untouched(leaf1d, True)


def test_lu_factor_ex_and_tuple_out_type_precedence(device):
    # lu_factor_ex checks autograd before singular factorization error
    sing = torch.zeros((2, 2), device=device, requires_grad=True)
    o_lu = _sentinel((2, 2), device)
    o_piv = torch.full((2,), -7, dtype=torch.int32, device=device)
    o_info = torch.full((), -7, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match=_expected_msg("linalg_lu_factor_ex")):
        torch.linalg.lu_factor_ex(sing, check_errors=True, out=(o_lu, o_piv, o_info))
    _assert_sentinel_untouched(o_lu, False)
    assert bool((o_piv == -7).all().item())
    assert int(o_info.cpu().item()) == -7

    # Non-tuple, wrong-length, and non-Tensor element tuple outs raise TypeError before autograd
    x_rg = _mk((2, 3), device, True)
    with pytest.raises(TypeError):
        torch.sort(x_rg, dim=1, out=(_sentinel((2, 3), device), "bad"))
    with pytest.raises(TypeError):
        torch.sort(x_rg, dim=1, out=_sentinel((2, 3), device))
    with pytest.raises(TypeError):
        torch.sort(x_rg, dim=1, out=(_sentinel((2, 3), device),))
    with pytest.raises(TypeError):
        torch.linalg.lu_factor(sing, out=o_lu)
    with pytest.raises(TypeError):
        torch.linalg.lu_factor_ex(sing, out=(o_lu, o_piv))
    with pytest.raises(TypeError):
        torch.aminmax(x_rg, dim=1, out=_sentinel((2,), device))
    with pytest.raises(TypeError):
        torch.aminmax(x_rg, dim=1, out=(_sentinel((2,), device), "bad"))


def test_deferred_grad_meta_resize_preserves_requires_grad():
    xm = torch.empty((2, 3), device="meta", requires_grad=True)
    for fn in (
        lambda out: torch.softmax(xm, 1, out=out),
        lambda out: torch.log_softmax(xm, 1, out=out),
        lambda out: torch.conj_physical(xm, out=out),
    ):
        om = torch.empty((1, 1), device="meta")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = fn(om)
        assert res is om
        assert tuple(om.shape) == (2, 3)
        assert om.requires_grad is True
        assert om.device.type == "meta"
