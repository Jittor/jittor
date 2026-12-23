"""Logarithmic grids for diffusion schedules."""
import jittor as jt
import numpy as np
import pytest
import torch
from _device_assertions import require_residency
from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


@pytest.mark.parametrize("steps", [0, 1, 2, 7, 33])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("base", [2., 10.])
def test_logspace_values(steps, dtype, base, device):
    value = torch.logspace(-2., 1., steps, base=base, dtype=dtype, device=device)
    require_residency(value, device)
    assert tuple(value.shape) == (steps,) and value.dtype == dtype
    expected = np.logspace(-2., 1., steps, base=base)
    np.testing.assert_allclose(value.cpu().numpy(), expected,
                               rtol=2e-6 if dtype == torch.float32 else 2e-14, atol=0)
    assert value.is_leaf and not value.requires_grad


def test_logspace_default_dtype_and_grad(device):
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        value = torch.logspace(start=-2., end=0., steps=3, device=device, requires_grad=True)
        assert value.dtype == torch.float64 and value.is_leaf and value.requires_grad
        value.sum().backward()
        np.testing.assert_array_equal(value.grad.cpu().numpy(), np.ones(3))
    finally:
        torch.set_default_dtype(original)
    with pytest.raises(RuntimeError):
        torch.logspace(0., 1., -1, device=device)


def test_logspace_out_and_fractional_bounds(device):
    out = torch.empty((2, 2), dtype=torch.float32, device=device)
    assert torch.logspace(-2, 0.01, 4, out=out) is out
    require_residency(out, device)
    np.testing.assert_allclose(out.cpu().numpy(), np.logspace(-2, 0.01, 4).reshape(2, 2), rtol=2e-6)


def test_logspace_meta():
    grid = torch.logspace(1, 3, 5, base=2., dtype=torch.float64, device="meta")
    assert grid.device.type == "meta" and grid.dtype == torch.float64 and tuple(grid.shape) == (5,)
