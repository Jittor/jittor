"""FFT workspace, precision and adjoints on the native public API."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability


@pytest.fixture(params=["cpu", "cuda"] if jt.has_cuda else ["cpu"])
def device(request):
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


@pytest.fixture
def forbid_dense_dft(device, monkeypatch):
    if device == "cuda" and not capability.library_enabled("cufft", backend=jt):
        pytest.skip("Accelerated linear-space FFT requires cuFFT")

    def reject_matrix(*args):
        pytest.fail("FFT must not construct a dense DFT matrix")

    monkeypatch.setattr(jt.fft, "_dft_mats", reject_matrix)


def test_long_impulse_round_trip(device, forbid_dense_dft):
    n = 131072
    signal = np.zeros(n)
    signal[0] = 1
    with jt.no_grad():
        x = jt.array(signal, dtype="float64")
        for forward, inverse, bins in (
            (jt.fft.rfft, jt.fft.irfft, n // 2 + 1),
            (jt.fft.fft, jt.fft.ifft, n),
        ):
            y = forward(x)
            assert tuple(y.shape) == (bins,)
            assert y.numpy().dtype == np.complex128
            np.testing.assert_allclose(y.numpy(), 1, atol=1e-12, rtol=0)
            np.testing.assert_allclose(inverse(y).numpy(), signal, atol=1e-12, rtol=0)


def test_long_real_round_trip_gradient(device, forbid_dense_dft):
    x = jt.ones((131072,), dtype="float64").start_grad()
    y = jt.fft.irfft(jt.fft.rfft(x))
    np.testing.assert_allclose(jt.grad(y.sum(), x).numpy(), 1, atol=1e-12, rtol=0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_irfft_low_precision_real_gradient(device, forbid_dense_dft, dtype):
    values = np.array([1, -0.75, 0.5, 0.25, -1.25], dtype=np.float32)
    spectrum = jt.array(values).cast(dtype).start_grad()
    signal = jt.fft.irfft(spectrum, n=8)
    grad = jt.grad((signal * signal).sum(), spectrum)
    expected = np.fft.irfft(values, n=8)
    basis = np.fft.irfft(np.eye(values.size), n=8)
    assert signal.dtype == "float32"
    assert grad.dtype == dtype
    np.testing.assert_allclose(signal.numpy(), expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(grad.float32().numpy(), basis @ (2 * expected), atol=1e-6, rtol=0)


@pytest.mark.parametrize("kind", ["fft", "ifft", "rfft"])
def test_cpu_implicit_zero_length(kind):
    with jt.flag_scope(use_cuda=0):
        signal = jt.empty((0, 2), dtype="float32")
        with pytest.raises(RuntimeError, match=r"Invalid number of data points \(0\) specified"):
            getattr(jt.fft, kind)(signal, dim=0)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("norm", [None, "backward", "forward", "ortho"])
def test_multidimensional_transforms(device, dtype, norm):
    values = np.random.default_rng(42).standard_normal((3, 4, 5)).astype(dtype)
    tol = 2e-5 if dtype == "float32" else 2e-12
    with jt.no_grad():
        x = jt.array(values, dtype=dtype)
        for suffix, dims, sizes in (("2", (2, 0), (4, 7)), ("n", (0, 2, 1), (3, 5, 6))):
            for prefix in ("", "r"):
                name = prefix + "fft" + suffix
                y = getattr(jt.fft, name)(x, s=sizes, dim=dims, norm=norm)
                expected = getattr(np.fft, name)(values, s=sizes, axes=dims, norm=norm)
                assert y.numpy().dtype == (np.complex64 if dtype == "float32" else np.complex128)
                np.testing.assert_allclose(y.numpy(), expected, atol=tol, rtol=tol)
                z = getattr(jt.fft, "i" + name)(y, s=sizes, dim=dims, norm=norm)
                ref = getattr(np.fft, "i" + name)(expected, s=sizes, axes=dims, norm=norm)
                assert z.numpy().real.dtype == values.dtype
                np.testing.assert_allclose(z.numpy(), ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("kind,n,norm,is_real", [
    ("fft", 7, "forward", False),
    ("ifft", 4, "ortho", False),
    ("rfft", 7, None, True),
    ("fft", 7, None, True),
    ("ifft", 7, None, True),
    ("irfft", 6, "backward", False),
    ("irfft", 11, "forward", False),
])
def test_transform_first_and_second_derivatives(device, kind, n, norm, is_real):
    # Materialize the small real-linear map on basis vectors independently of
    # autograd. For ||Ax||² the gradient is 2 AᵀAx and the Hessian is 2 AᵀA.
    shape = (5,) if is_real else (5, 2)
    data = np.linspace(-0.75, 1, np.prod(shape)).reshape(shape)
    basis = np.eye(data.size).reshape((-1,) + shape)
    if not is_real:
        basis = basis[..., 0] + 1j * basis[..., 1]
    transformed = getattr(np.fft, kind)(basis, n=n, norm=norm)
    hessian = 2 * (transformed.conj() @ transformed.T).real
    x = jt.array(data, dtype="float64").start_grad()
    signal = x if is_real else jt.nn.view_as_complex(x)
    y = getattr(jt.fft, kind)(signal, n=n, norm=norm)
    parts = y if kind == "irfft" else jt.nn.view_as_real(y)
    grad = jt.grad((parts * parts).sum(), x, retain_graph=True)
    second = jt.grad(grad.sum(), x)
    np.testing.assert_allclose(grad.numpy().ravel(), hessian @ data.ravel(), atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(second.numpy().ravel(), hessian.sum(axis=1), atol=1e-11, rtol=1e-11)
