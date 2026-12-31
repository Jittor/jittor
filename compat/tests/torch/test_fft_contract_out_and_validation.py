"""Torch 2.11 FFT argument and output contracts (#19451–#19454)."""
import warnings

import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def device(request):
    return request.param


_FAMILIES = ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft")
_ND = [family + suffix for family in _FAMILIES for suffix in ("2", "n")]


def _reference(family, x, norm=None):
    if family == "hfft":
        return np.fft.irfftn(x.conj(), norm="forward" if norm is None else norm)
    if family == "ihfft":
        return np.fft.rfftn(x, norm="forward" if norm is None else norm).conj()
    return getattr(np.fft, family + "n")(x, norm=norm)


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("suffix", ["", "2", "n"])
def test_transform_out(device, family, suffix):
    fn = getattr(torch.fft, family + suffix)
    shape = (4,) if not suffix else (2, 3)
    if suffix == "n" and family in ("fft", "ifft"):
        shape = (2, 3, 4)
    values = np.zeros(shape, dtype=np.complex64 if family in ("ifft", "irfft", "hfft") else np.float32)
    values[..., 0] = 1
    x = torch.tensor(values, device=device)
    expected = _reference(family, values)
    real = family in ("irfft", "hfft")
    dtype = torch.float32 if real else torch.complex64
    out = torch.empty(expected.shape, device=device, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert fn(x, out=out) is out
    assert out.device.type == device and out.dtype == dtype
    np.testing.assert_allclose(out.cpu().numpy(), expected, atol=1e-5)

    small = torch.empty(2, device=device, dtype=dtype)
    with pytest.warns(UserWarning, match="resized"):
        assert fn(x, out=small) is small
    assert tuple(small.shape) == expected.shape
    np.testing.assert_allclose(small.cpu().numpy(), expected, atol=1e-5)

    bad = torch.complex64 if real else torch.float32
    kind = "floating point" if real else "complex"
    with pytest.raises(RuntimeError, match=f"expects a {kind} output tensor"):
        fn(x, out=torch.empty(expected.shape, device=device, dtype=bad))


@pytest.mark.parametrize("family", ["hfft", "ihfft"])
@pytest.mark.parametrize("suffix", ["", "2", "n"])
def test_hermitian_values_and_empty_out(device, family, suffix):
    values = np.arange(1, 7, dtype=np.float32).reshape((2, 3) if suffix else (6,))
    if family == "hfft":
        values = values + 1j * (values - 2)
    x = torch.tensor(values, device=device)
    fn = getattr(torch.fft, family + suffix)
    dtype = torch.float32 if family == "hfft" else torch.complex64
    out = torch.empty(0, device=device, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert fn(x, norm="ortho", out=out) is out
    np.testing.assert_allclose(out.cpu().numpy(), _reference(family, values, "ortho"), atol=1e-5)


def test_out_autograd_and_shift(device):
    x = torch.ones(4, requires_grad=True, device=device)
    out = torch.empty(4, dtype=torch.complex64, device=device)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        torch.fft.fft(x, out=out)
    with torch.no_grad():
        assert torch.fft.fft(input=x, out=out) is out
    for shift in (torch.fft.fftshift, torch.fft.ifftshift):
        with pytest.raises(TypeError, match="out"):
            shift(x, out=out)


@pytest.mark.parametrize("name", [*_FAMILIES, *_ND])
def test_bool_dim(device, name):
    shape = (2, 3, 4) if name == "fftn" else (2, 3)
    dtype = torch.complex64 if name.startswith(("ifft", "irfft", "hfft")) else torch.float32
    x = torch.ones(shape, dtype=dtype, device=device)
    dims = [True, False]
    if name in _ND:
        dims.extend([(True,), (True, True), (True, 0), (False, 2)])
    for dim in dims:
        with pytest.raises(TypeError, match="argument 'dim'"):
            getattr(torch.fft, name)(x, dim=dim)


def test_scalar_sizes(device):
    x2 = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
    c2 = np.array([[1-2j, 2+1j, 3, 4-1j], [5+2j, 6-1j, 7+3j, 8]], dtype=np.complex64)
    x3 = np.arange(1, 31, dtype=np.float32).reshape(2, 3, 5)
    c3 = np.array([complex(i % 7 - 3, i % 5 - 2) for i in range(1, 31)],
                  dtype=np.complex64).reshape(2, 3, 5)
    for name, values, size, kwargs in [
        ("fftn", x3, 4, {}), ("ifftn", c3, 4, {}),
        ("rfftn", x2, 3, {}), ("irfftn", c2[:, :3], 6, {}),
        ("fftn", x3, 4, {"dim": (2,)}), ("fft2", x2, 3, {"dim": (1,)}),
        ("rfft2", x2, 3, {"dim": (1,)}),
    ]:
        x = torch.tensor(values, device=device)
        ref = getattr(np.fft, name[:-1])(values, n=size)
        for s in (size, (size,), [size]):
            result = getattr(torch.fft, name)(x, s=s, **kwargs)
            assert result.device.type == device
            np.testing.assert_allclose(result.cpu().numpy(), ref, atol=1e-5)


@pytest.mark.parametrize("name", _ND)
def test_invalid_sizes(device, name):
    x = torch.ones(2, 3, 5, device=device)
    fn = getattr(torch.fft, name)
    for s in (True, (None, 3, 4), (True, 3, 4), (True, 4), (2, None), [2, 4.0]):
        with pytest.raises(TypeError, match="argument 's'"):
            fn(x, s=s)
    with pytest.raises(RuntimeError, match="same length"):
        fn(x, s=4, dim=(1, 2))
    with pytest.raises(RuntimeError, match="Invalid number of data points"):
        fn(x, s=(3, 0))


@pytest.mark.parametrize("name", ["fftfreq", "rfftfreq"])
def test_frequency_boundaries(device, name):
    fn = getattr(torch.fft, name)
    zero = fn(0, device=device)
    assert zero.dtype == torch.float32 and zero.device.type == device
    if name == "fftfreq":
        assert tuple(zero.shape) == (0,)
        with pytest.raises(RuntimeError, match="negative dimension -1"):
            fn(-1, device=device)
    else:
        assert tuple(zero.shape) == (1,) and np.isnan(zero.item())
        negative = fn(-1, device=device)
        assert tuple(negative.shape) == (1,) and negative.item() == 0
        assert np.signbit(negative.item())
        assert tuple(fn(-2, device=device).shape) == (0,)
        with pytest.raises(RuntimeError, match="negative dimension -1"):
            fn(-4, device=device)


@pytest.mark.parametrize("name", ["fftfreq", "rfftfreq"])
def test_frequency_arguments(device, name):
    fn = getattr(torch.fft, name)
    n = torch.tensor(4, dtype=torch.int64, device=device)
    expected = getattr(np.fft, name)(4)
    result = fn(n, device=device)
    assert result.device.type == device and result.dtype == torch.float32
    np.testing.assert_array_equal(result.cpu().numpy(), expected)
    grad = fn(n, dtype=torch.float64, requires_grad=True, device=device)
    assert grad.dtype == torch.float64 and grad.requires_grad
    for bad in (True, 4.0, torch.tensor(4., device=device), torch.tensor([4], device=device)):
        with pytest.raises(TypeError, match="argument 'n'"):
            fn(bad, device=device)
    for flag in (1, 0):
        with pytest.raises(TypeError, match="argument 'requires_grad'"):
            fn(4, requires_grad=flag, device=device)
    for dtype in (torch.int64, torch.bool):
        with pytest.raises(RuntimeError, match=f"{name} requires a floating point or complex dtype"):
            fn(4, dtype=dtype, device=device)
    for dtype in ("float32", "float64"):
        with pytest.raises(TypeError, match="argument 'dtype'"):
            fn(4, dtype=dtype, device=device)


def test_out_cast_and_view(device):
    x = torch.tensor([1., 2., 3., 4.], device=device)
    storage = torch.zeros(4, 2, dtype=torch.complex128, device=device)
    out = storage[:, 0]
    assert torch.fft.fft(x, out=out) is out
    assert out.dtype == torch.complex128
    np.testing.assert_allclose(storage[:, 0].cpu().numpy(), np.fft.fft([1, 2, 3, 4]), atol=1e-5)
    np.testing.assert_array_equal(storage[:, 1].cpu().numpy(), np.zeros(4))


@pytest.mark.parametrize("name", ["fftfreq", "rfftfreq"])
def test_frequency_spacing_and_out(device, name):
    fn = getattr(torch.fft, name)
    out = torch.empty(0, dtype=torch.float64, device=device)
    assert fn(5, 0.25, out=out) is out
    assert out.device.type == device and out.dtype == torch.float64
    np.testing.assert_allclose(out.cpu().numpy(), getattr(np.fft, name)(5, 0.25), rtol=1e-14)
    expected = [np.nan, np.inf, -np.inf, -np.inf] if name == "fftfreq" else [np.nan, np.inf, np.inf]
    np.testing.assert_array_equal(fn(4, 0., device=device).cpu().numpy(), expected)
    with pytest.raises(NotImplementedError, match="arange"):
        fn(4, dtype=torch.complex64, device=device)
    assert fn(torch.tensor(4, device=device)).device.type == "cpu"


def test_padded_rfft_out(device):
    # A padding buffer must not turn a constant input into a differentiable FFT.
    x = torch.tensor([1., -1.], dtype=torch.float64, device=device)
    out = torch.empty(65537, dtype=torch.complex128, device=device)
    assert torch.fft.rfft(x, n=131072, out=out) is out
    assert not out.requires_grad
    result = torch.fft.irfft(torch.fft.rfft(x, n=131072))
    expected = np.pad([1., -1.], (0, 131070))
    np.testing.assert_allclose(result.cpu().numpy(), expected, atol=1e-12)
    np.testing.assert_allclose(out.cpu().numpy(), np.fft.rfft(expected), atol=1e-12)
