"""Softmin uses the requested compute dtype and Torch's rank-dependent axis."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from _device_assertions import require_residency


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _reference(values, axis):
    weights = np.exp(-values.astype(np.float64))
    return weights / weights.sum(axis=axis, keepdims=True)


def test_softmin_promotes_before_normalization_and_preserves_gradient_dtype(device):
    # The last probability would underflow if the cast happened after softmin.
    values = np.array([[0., 1., 20.]], dtype=np.float16)
    x = torch.tensor(values, device=device, requires_grad=True)
    result = F.softmin(x, dim=-1, dtype=torch.float32)
    assert result.dtype == torch.float32
    upstream = np.array([[2., -1., 0.]], dtype=np.float32)
    (result * torch.tensor(upstream, device=device)).sum().backward()
    assert x.grad.dtype == x.dtype
    for value in (x, result, x.grad):
        require_residency(value, device)
    expected = _reference(values, -1)
    grad = expected * ((expected * upstream).sum() - upstream)
    np.testing.assert_allclose(result.detach().cpu().numpy(), expected, rtol=2e-6, atol=0.)
    np.testing.assert_allclose(x.grad.cpu().numpy(), grad, rtol=1e-3, atol=1e-7)


def test_softmin_integer_logits_need_a_floating_compute_dtype(device):
    values = np.array([[1, 2, 3]], dtype=np.int32)
    x = torch.tensor(values, device=device)
    result = F.softmin(x, 1, 3, torch.float32)
    assert result.dtype == torch.float32
    require_residency(result, device)
    np.testing.assert_allclose(result.cpu().numpy(), _reference(values, 1), rtol=2e-6)
    with pytest.raises(NotImplementedError):
        F.softmin(x, dim=1)
    with pytest.raises(NotImplementedError):
        F.softmin(result, dim=1, dtype=torch.int32)


@pytest.mark.parametrize("shape,axis", [((2, 2, 3), 0), ((2, 2, 2, 3), 1)])
def test_softmin_implicit_axis_matches_explicit_none(device, shape, axis):
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    x = torch.tensor(values, device=device)
    expected = _reference(values, axis)
    for kwargs in ({}, {"dim": None}):
        with pytest.warns(UserWarning, match="Implicit dimension choice for softmin"):
            result = F.softmin(x, **kwargs)
        assert result.dtype == x.dtype
        require_residency(result, device)
        np.testing.assert_allclose(result.cpu().numpy(), expected, rtol=2e-6)
