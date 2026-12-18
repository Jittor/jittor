"""Jittor-backed natten compatibility stub (1D/2D/3D, dilation, causal, autograd, CUDA parity)."""

import numpy as np
import pytest
import torch
import jittor as jt

from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


def test_natten_na2d_parity_dilation_and_different_dv(device):
    import natten
    from natten.functional import _na_reference

    assert natten.__version__ == "0.21.0"
    torch.manual_seed(0)
    q = torch.randn(1, 12, 12, 2, 16, device=device)
    k = torch.randn(1, 12, 12, 2, 16, device=device)
    v = torch.randn(1, 12, 12, 2, 32, device=device)
    with torch.no_grad():
        actual, lse = natten.na2d(
            q, k, v,
            kernel_size=(5, 5),
            dilation=(2, 2),
            stride=1,
            return_lse=True,
            backend="cutlass-fna",
        )
        expected, ref_lse = _na_reference(
            q, k, v, 2, (5, 5), (1, 1), (2, 2), (False, False), 16 ** -0.5, return_lse=True
        )
    assert actual.shape == (1, 12, 12, 2, 32)
    assert lse.shape == (1, 12, 12, 2)
    np.testing.assert_allclose(actual.cpu().numpy(), expected.cpu().numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(lse.cpu().numpy(), ref_lse.cpu().numpy(), rtol=1e-4, atol=1e-4)


def test_natten_na1d_na3d_causal_and_modules(device):
    import natten
    from natten.functional import _na_reference

    torch.manual_seed(1)
    q1 = torch.randn(1, 10, 2, 8, device=device)
    k1 = torch.randn(1, 10, 2, 8, device=device)
    v1 = torch.randn(1, 10, 2, 12, device=device)
    with torch.no_grad():
        o1 = natten.na1d(q1, k1, v1, kernel_size=3, is_causal=True)
        r1 = _na_reference(q1, k1, v1, 1, (3,), (1,), (1,), (True,), 8 ** -0.5)
    np.testing.assert_allclose(o1.cpu().numpy(), r1.cpu().numpy(), rtol=1e-4, atol=1e-4)

    q3 = torch.randn(1, 4, 4, 4, 2, 8, device=device)
    k3 = torch.randn(1, 4, 4, 4, 2, 8, device=device)
    v3 = torch.randn(1, 4, 4, 4, 2, 8, device=device)
    with torch.no_grad():
        o3 = natten.na3d(q3, k3, v3, kernel_size=3)
        r3 = _na_reference(q3, k3, v3, 3, (3, 3, 3), (1, 1, 1), (1, 1, 1), (False, False, False), 8 ** -0.5)
    np.testing.assert_allclose(o3.cpu().numpy(), r3.cpu().numpy(), rtol=1e-4, atol=1e-4)

    mod = natten.NeighborhoodAttention2D(embed_dim=16, num_heads=2, kernel_size=3).to(device)
    x = torch.randn(1, 6, 6, 16, device=device)
    y = mod(x)
    assert y.shape == x.shape


def test_natten_na2d_autograd(device):
    import natten

    torch.manual_seed(2)
    q = torch.randn(1, 6, 6, 2, 8, device=device, requires_grad=True)
    k = torch.randn(1, 6, 6, 2, 8, device=device, requires_grad=True)
    v = torch.randn(1, 6, 6, 2, 12, device=device, requires_grad=True)
    out = natten.na2d(q, k, v, kernel_size=3, dilation=2)
    out.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert np.isfinite(q.grad.cpu().numpy()).all()
    assert np.isfinite(k.grad.cpu().numpy()).all()
    assert np.isfinite(v.grad.cpu().numpy()).all()
