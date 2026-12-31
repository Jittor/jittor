"""PyTorch 2.11 contracts for #19286–#19288 and #19416."""

import gc

import numpy as np
import pytest
import torch


# CPU oracle values for [.25, .5, 1], rounded to six decimal places.
_SPECIAL = {
    "erf": [0.276326, 0.520500, 0.842701],
    "erfc": [0.723674, 0.479500, 0.157299],
    "erfinv": [0.225312, 0.476936, np.inf],
    "expm1": [0.284025, 0.648721, 1.718282],
    "log1p": [0.223144, 0.405465, 0.693147],
    "sinc": [0.900316, 0.636620, 0],
    "expit": [0.562177, 0.622459, 0.731059],
    "logit": [-1.098612, 0, np.inf],
    "entr": [0.346574, 0.346574, 0],
    "ndtri": [-0.674490, 0, np.inf],
    "log_ndtr": [-0.512984, -0.368946, -0.172754],
    "i0": [1.015686, 1.063483, 1.266066],
    "erfcx": [0.770346, 0.615690, 0.427584],
}


@pytest.mark.parametrize("name", _SPECIAL)
def test_special_out_and_scalar_input(name):
    fn = getattr(torch.special, name)
    x = torch.tensor([0.25, 0.5, 1.0])
    for out in (torch.empty_like(x), torch.empty(0, dtype=torch.float64)):
        assert fn(input=x, out=out) is out
        np.testing.assert_allclose(out.tolist(), _SPECIAL[name], atol=1e-6)
    with pytest.raises(TypeError, match="Tensor"):
        fn(0.5)


def test_special_namespace_and_out_validation():
    assert not hasattr(torch.special, "exp")
    x = torch.ones(2)
    out = torch.empty(3)
    with pytest.warns(UserWarning, match="resized"):
        assert torch.special.erf(x, out=out) is out
    assert tuple(out.shape) == (2,)
    with pytest.raises(RuntimeError):
        torch.special.erf(x, out=torch.zeros(2, dtype=torch.int64))
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        torch.special.expit(x.requires_grad_(), out=torch.empty_like(x))


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint8, torch.bool])
def test_special_integral_promotion(dtype):
    x = torch.tensor([0, 1, 2, 5], dtype=dtype)
    previous = torch.get_default_dtype()
    try:
        for default in (torch.float32, torch.float64):
            torch.set_default_dtype(default)
            for name in _SPECIAL:
                assert getattr(torch.special, name)(x).dtype == default, name
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_special_low_precision(dtype):
    x = torch.tensor([0.25, 0.5, 1.0], dtype=dtype)
    for name, expected in _SPECIAL.items():
        fn = getattr(torch.special, name)
        if name in ("erfcx", "log_ndtr", "ndtri"):
            with pytest.raises(NotImplementedError):
                fn(x)
        else:
            value = fn(x)
            assert value.dtype == dtype
            np.testing.assert_allclose(value.float().tolist(), expected, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_special_complex_values_and_rejections(dtype):
    x = torch.tensor([0.5 + 0j, 1 + 0.5j], dtype=dtype)
    z = np.asarray(x.tolist())
    expected = {"expit": 1 / (1 + np.exp(-z)), "expm1": np.expm1(z),
                "log1p": np.log1p(z), "sinc": np.sinc(z)}
    for name in _SPECIAL:
        fn = getattr(torch.special, name)
        if name in expected:
            actual = fn(x)
            assert actual.dtype == dtype
            np.testing.assert_allclose(actual.tolist(), expected[name], atol=2e-6)
        else:
            with pytest.raises(NotImplementedError, match="not implemented"):
                fn(x)


@pytest.mark.parametrize("factory", [torch.hann_window, torch.kaiser_window])
def test_window_constructor_contract(factory):
    for length in (True, False, 2.5, "4"):
        with pytest.raises(TypeError):
            factory(length)
    with pytest.raises(RuntimeError):
        factory(-1)
    for kwargs in (dict(foo=1), dict(periodic=1), dict(periodic="yes"),
                   dict(requires_grad=1), dict(layout="strided"), dict(dtype="float32")):
        with pytest.raises(TypeError):
            factory(4, **kwargs)
    with pytest.raises(RuntimeError, match="sparse"):
        factory(4, layout=torch.sparse_coo)
    with pytest.raises(RuntimeError, match="floating point"):
        factory(4, dtype=torch.int32)
    for dtype in (torch.complex64, torch.complex128):
        with pytest.raises(NotImplementedError, match="arange"):
            factory(4, dtype=dtype)
        assert factory(0, dtype=dtype).numel() == 0
        assert factory(1, dtype=dtype).tolist() == [1 + 0j]
    assert factory(4, False, layout=torch.strided, requires_grad=True).requires_grad


def test_kaiser_beta_overloads():
    for kwargs in (dict(beta="x"), dict(beta=3.0), dict(periodic=True, beta="3")):
        with pytest.raises(TypeError):
            torch.kaiser_window(4, **kwargs)
    np.testing.assert_allclose(torch.kaiser_window(5, False, 3).tolist(), np.kaiser(5, 3),
                               atol=2e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stft_double_window_promotes_and_preserves_values(dtype):
    x = torch.tensor([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8], dtype=dtype)
    window = torch.hann_window(4, dtype=torch.float64)
    kwargs = dict(n_fft=4, hop_length=2, window=window)
    spec = torch.stft(x, return_complex=True, **kwargs)
    assert spec.dtype == torch.complex128 and tuple(spec.shape) == (3, 5)
    pair = torch.stft(x, return_complex=False, **kwargs)
    assert pair.dtype == torch.float64 and tuple(pair.shape) == (3, 5, 2)
    np.testing.assert_allclose(pair.numpy(), torch.view_as_real(spec).numpy(), atol=1e-12)
    restored = torch.istft(spec, length=8, **kwargs)
    assert restored.dtype == torch.float64
    np.testing.assert_allclose(restored.tolist(), x.tolist(), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_stft_complex_full_spectrum_and_inverse(dtype):
    x = torch.tensor([1 + 0.5j, -2j, 0.3, 0.4j, -0.5, 0.6, -0.7, 0.8j], dtype=dtype)
    tol = 2e-6 if dtype == torch.complex64 else 1e-12
    for window in (None, torch.ones(4, dtype=dtype)):
        spec = torch.stft(x, 4, hop_length=2, window=window)
        assert spec.dtype == dtype and tuple(spec.shape) == (4, 5)
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(x.numpy(), 2, "reflect"), 4)[::2]
        np.testing.assert_allclose(spec.numpy(), np.fft.fft(frames).T, rtol=tol, atol=tol)
        y = torch.istft(spec, 4, hop_length=2, window=window, length=8, return_complex=True)
        assert y.dtype == dtype
        np.testing.assert_allclose(y.numpy(), x.numpy(), rtol=tol, atol=tol)
    with pytest.raises(RuntimeError, match="onesided"):
        torch.stft(x, 4, hop_length=2, onesided=True, return_complex=True)


def test_stft_cpu_low_precision_and_istft_invalid_inputs():
    window = torch.hann_window(4)
    x = torch.arange(8, dtype=torch.float32)
    for dtype in (torch.float16, torch.bfloat16):
        with pytest.raises(RuntimeError):
            torch.stft(x.to(dtype), 4, hop_length=2, window=window.to(dtype), return_complex=True)
    with pytest.raises(RuntimeError, match="complex-valued"):
        torch.istft(torch.zeros(4, 8, 2), 4, hop_length=2, window=window)
    spec = torch.stft(x, 4, hop_length=2, window=window, center=False, return_complex=True)
    with pytest.raises(RuntimeError, match="window overlap add"):
        torch.istft(spec, 4, hop_length=2, window=window, center=False)


@pytest.fixture
def direction():
    return torch.tensor([1.5, -2.0], requires_grad=True), torch.tensor([0.5, 3.0])


def test_jvp_graph_survives_primal_backward(direction):
    x, v = direction
    y, dy = torch.func.jvp(lambda t: (t ** 2).sum(), (x,), (v,))
    assert y.item() == 6.25 and dy.item() == -10.5
    assert y.requires_grad and dy.requires_grad
    gc.collect()  # Temporary primal clones must survive until tangent backward.
    y.backward()
    assert x.grad.tolist() == [3.0, -4.0]
    assert torch.autograd.grad(dy.sum(), x)[0].tolist() == [1.0, 6.0]


def test_jvp_fixed_and_trainable_leaves(direction):
    x, v = direction
    fixed = x.detach()
    y, dy = torch.func.jvp(lambda a, b: (a * a, a * b), (fixed, x), (v, v))
    assert not y[0].requires_grad and not dy[0].requires_grad
    assert y[1].requires_grad and dy[1].requires_grad
    y, dy = torch.func.jvp(lambda a: a * x, (fixed,), (v,))
    assert y.requires_grad and dy.requires_grad
    assert torch.autograd.grad(dy.sum(), x)[0].tolist() == v.tolist()


def test_jvp_linear_tangent_graph(direction):
    x, v = direction
    y, dy = torch.func.jvp(lambda t: t + 2, (x,), (v,))
    assert y.requires_grad and not dy.requires_grad
    for fn in (lambda t: t * 2, lambda t: t / 2):
        _, dy = torch.func.jvp(fn, (x,), (v,))
        assert torch.equal(torch.autograd.grad(dy.sum(), x)[0], torch.zeros_like(x))
    v.requires_grad_()
    y, dy = torch.func.jvp(lambda t: t * 2, (x.detach(),), (v,))
    assert not y.requires_grad and dy.requires_grad
    assert torch.autograd.grad(dy.sum(), v)[0].tolist() == [2, 2]


def test_jvp_nested_arguments_and_repeated_inputs(direction):
    x, v = direction
    for pack in (lambda t: {"a": t, "b": t * 2}, lambda t: (t, t * 2)):
        def product(pair):
            a, b = pair.values() if isinstance(pair, dict) else pair
            return (a * b).sum()

        y, dy = torch.func.jvp(product, (pack(x),), (pack(v),))
        assert y.item() == 12.5 and dy.item() == -21
    _, dy = torch.func.jvp(lambda a, b: a - b, (x, x), (v, -v))
    assert dy.tolist() == [1.0, 6.0]


def test_jvp_nested_output_and_aux(direction):
    x, v = direction

    def f(t):
        return {"a": t[0] * t[0], "b": [t[1] * t[1], (t,)]}, {"sum": t.sum()}

    y, dy, aux = torch.func.jvp(f, (x,), (v,), has_aux=True)
    assert isinstance(y, dict) and isinstance(dy, dict)
    assert isinstance(dy["b"], list) and isinstance(dy["b"][1], tuple)
    assert (y["a"].item(), y["b"][0].item()) == (2.25, 4.0)
    assert (dy["a"].item(), dy["b"][0].item()) == (1.5, -12)
    assert dy["b"][1][0].tolist() == v.tolist()
    assert aux["sum"].item() == -0.5
    with pytest.raises(RuntimeError, match="aux"):
        torch.func.jvp(lambda t: t, (x,), (v,), has_aux=True)
    with pytest.raises(RuntimeError, match="unsupported type"):
        torch.func.jvp(lambda t: (t, "aux"), (x,), (v,), has_aux=True)


def test_jvp_independent_vs_zero_derivative(direction):
    x, v = direction
    other = torch.ones(2, requires_grad=True)

    def f(t):
        return [t * 0, other * 3]

    _, dy = torch.func.jvp(f, (x,), (v,))
    assert [leaf.tolist() for leaf in dy] == [[0, 0], [0, 0]]
    with pytest.raises(RuntimeError, match="independent of the inputs"):
        torch.func.jvp(f, (x,), (v,), strict=True)
    with pytest.raises(RuntimeError, match="independent of the inputs"):
        torch.func.jvp(lambda t: torch.ones(2) * 3, (x,), (v,), strict=True)
    _, zero = torch.func.jvp(lambda t: t * 0, (x,), (v,), strict=True)
    assert zero.tolist() == [0, 0]


@pytest.mark.parametrize("no_grad", [True, False])
def test_jvp_without_reverse_mode(direction, no_grad):
    x, v = direction
    if not no_grad:
        x = x.detach()
    with torch.set_grad_enabled(not no_grad):
        y, dy = torch.func.jvp(lambda t: t ** 2, (x,), (v,))
        assert torch.is_grad_enabled() == (not no_grad)
    assert not y.requires_grad and not dy.requires_grad
    assert y.tolist() == [2.25, 4] and dy.tolist() == [1.5, -12]


def test_jvp_integer_and_complex(direction):
    x, v = direction
    y, dy = torch.func.jvp(lambda t: (t * 2).long(), (x,), (v,))
    assert y.dtype == dy.dtype == torch.int64
    assert y.tolist() == [3, -4] and dy.tolist() == [0, 0]
    with pytest.raises(RuntimeError, match="independent"):
        torch.func.jvp(lambda t: t.long(), (x,), (v,), strict=True)
    for dtype in (torch.complex64, torch.complex128):
        z = torch.tensor([1.5 + 2j], dtype=dtype, requires_grad=True)
        dz = torch.tensor([1 - 1j], dtype=dtype)
        y, dy = torch.func.jvp(lambda t: t ** 2, (z,), (dz,))
        assert y.dtype == dy.dtype == dtype
        np.testing.assert_allclose(y.tolist(), [-1.75 + 6j], atol=1e-6)
        np.testing.assert_allclose(dy.tolist(), [7 + 1j], atol=1e-6)
        _, d_conj = torch.func.jvp(lambda t: t.conj(), (z,), (dz,))
        assert d_conj.tolist() == [1 + 1j]


def test_jvp_argument_validation(direction):
    x, v = direction
    for args, directions, message in (
        ([x], [v], "tuple"), ((x,), [v], "structure"), ((), (), "at least one"),
        (({"a": x},), ({"b": v},), "structure"), ((x,), (torch.tensor(1.0),), "different size"),
        ((x,), (2.0,), "Tensors"), ((1.0,), (v,), "Tensors"),
    ):
        with pytest.raises(RuntimeError, match=message):
            torch.func.jvp(lambda t: t ** 2, args, directions)
    for a, b in ((x.long(), v), (x, v.long())):
        with pytest.raises(ValueError, match="floating point or complex"):
            torch.func.jvp(lambda t: t, (a,), (b,))
    for invalid in ((), {"a": 3}):
        with pytest.raises(RuntimeError):
            torch.func.jvp(lambda t: invalid, (x,), (v,))
