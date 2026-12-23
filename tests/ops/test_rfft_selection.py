"""Select nonnegative bins before complex packing on the DFT path."""
from collections import OrderedDict

import numpy as np
import pytest
import jittor as jt

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("n,axis,norm", [
    (None, -1, None), (7, -1, "ortho"), (6, 0, "forward"), (3, 1, "backward"),
])
def test_rfft_real_bins_match_numpy(n, axis, norm):
    data = np.random.RandomState(91).normal(size=(4, 5, 8)).astype(np.float32)
    expected = np.fft.rfft(data, n=n, axis=axis, norm=norm)
    with forbid_backend_fallbacks():
        value = jt.fft.rfft(jt.array(data), n=n, dim=axis, norm=norm)
        value.sync()
        if jt.flags.use_cuda:
            assert value.location() == "device"
        result = value.numpy()
    assert result.dtype == np.complex64
    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=1e-5)


@pytest.mark.parametrize("n,bins,dim,norm", [
    (7, 4, -1, "ortho"), (8, 5, 0, None), (9, 3, -1, "forward"), (6, 6, 0, "backward"),
])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_irfft_adjoint_matches_the_real_linear_transform(n, bins, dim, norm, device, monkeypatch):
    if device == "cuda":
        capability.require_accelerator("cuda")
    # Keep the temporary basis tensors local to this test.
    monkeypatch.setattr(jt.fft, "_interleaved_dft_cache", OrderedDict())
    monkeypatch.setattr(jt.fft, "_interleaved_dft_cache_bytes", 0)
    rng = np.random.RandomState(147)
    shape = (bins, 3) if dim == 0 else (3, bins)
    data = rng.randn(*shape, 2).astype(np.float32)
    expected = np.fft.irfft(data[..., 0] + 1j * data[..., 1], n=n, axis=dim, norm=norm)
    upstream = rng.randn(*expected.shape).astype(np.float32)
    # Each column of the adjoint is determined by a real or imaginary
    # basis vector. This also checks DC, Nyquist and any truncated bins.
    basis = np.eye(2 * bins).reshape(2 * bins, bins, 2)
    matrix = np.fft.irfft(basis[..., 0] + 1j * basis[..., 1], n=n, norm=norm)
    adjoint = np.moveaxis(upstream, dim, -1) @ matrix.T
    adjoint = np.moveaxis(adjoint.reshape(3, bins, 2), 1, dim % 2)
    with jt.flag_scope(use_cuda=int(device == "cuda"), amp_reg=0), forbid_backend_fallbacks():
        pair = jt.array(data).start_grad()
        y = jt.fft.irfft(jt.nn.view_as_complex(pair), n=n, dim=dim, norm=norm)
        grad = jt.grad((y * jt.array(upstream)).sum(), pair)
        jt.sync([y, grad], True)
        assert y.location() == grad.location() == ("device" if device == "cuda" else "cpu")
        np.testing.assert_allclose(y.numpy(), expected, rtol=3e-6, atol=1e-5)
        np.testing.assert_allclose(grad.numpy(), adjoint, rtol=3e-6, atol=1e-5)
