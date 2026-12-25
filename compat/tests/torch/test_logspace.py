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


@pytest.mark.parametrize(
    "start, end, steps, base, dtype, expected",
    [
        (0.5, 1.5, 3, 10.0, torch.int64, [1, 3, 10]),
        (-1.5, 1.5, 4, 10.0, torch.int64, [0, 0, 2, 10]),
        (0.5, 1.5, 3, 2.0, torch.int64, [1, 1, 2]),
        (0.5, 2.5, 3, 2.5, torch.int64, [1, 2, 6]),
        (0.9, 2.9, 5, 10.0, torch.int32, [1, 3, 10, 31, 100]),
        (-2.9, 2.9, 5, 10.0, torch.int32, [0, 0, 1, 10, 100]),
        (0.5, 1.5, 1, 10.0, torch.int64, [3]),
        (-1.5, 1.5, 1, 10.0, torch.int64, [0]),
        (0.5, 1.5, 0, 10.0, torch.int64, []),
        (1.5, 0.5, 3, 10.0, torch.int64, [10, 3, 1]),
        (0.5, 1.5, 3, 10.0, torch.uint8, [1, 3, 10]),
        (-0.5, 1.5, 1, 10.0, torch.uint8, [0]),
    ],
)
def test_logspace_integer_dtype_parity(start, end, steps, base, dtype, expected, device):
    value = torch.logspace(start, end, steps, base=base, dtype=dtype, device=device)
    require_residency(value, device)
    assert value.dtype == dtype and tuple(value.shape) == (steps,)
    assert value.cpu().tolist() == expected


def test_logspace_integer_overflow_and_out(device):
    out = torch.empty(3, dtype=torch.int64, device=device)
    assert torch.logspace(0.5, 1.5, 3, out=out) is out
    require_residency(out, device)
    assert out.cpu().tolist() == [1, 3, 10]

    for start, end, steps, base, dtype in [
        (-1.5, 1.5, 4, 10.0, torch.uint8),
        (-0.5, 1.5, 2, 10.0, torch.uint8),
        (0.0, 256.0, 2, 1.0, torch.uint8),
        (-128.5, 1.0, 2, 1.0, torch.int8),
        (3.0, 3.0, 1, 10.0, torch.uint8),
    ]:
        with pytest.raises(RuntimeError, match="without overflow"):
            torch.logspace(start, end, steps, base=base, dtype=dtype, device=device)


def test_logspace_bounds_must_be_0d(device):
    scalar_start = torch.tensor(0.5, device=device)
    scalar_end = torch.tensor(1.5, device=device)
    value = torch.logspace(scalar_start, scalar_end, 3, dtype=torch.int64, device=device)
    assert value.cpu().tolist() == [1, 3, 10]

    vec_start = torch.tensor([0.5], device=device)
    vec_end = torch.tensor([1.5], device=device)
    mat_start = torch.tensor([[0.5]], device=device)
    for args in (
        (vec_start, 1.5, 3),
        (0.5, vec_end, 3),
        (mat_start, 1.5, 3),
        (vec_start, 1.5, 0),
    ):
        with pytest.raises(RuntimeError, match="0-dimensional"):
            torch.logspace(*args, device=device)
    with pytest.raises(RuntimeError, match="0-dimensional"):
        torch.logspace(vec_start, 1.5, 3, out=torch.empty(3, device=device))
    with pytest.raises(RuntimeError, match="0-dimensional"):
        torch.logspace(torch.tensor([0.5]), 1.5, 3, device="meta")
    for args in (
        (np.array([1.0]), 2.0, 3),
        (1.0, np.ones((1, 1)), 0),
        (np.array([0.5]), 1.5, 0),
        (0.5, np.array([1.5]), 3),
    ):
        with pytest.raises(RuntimeError, match="0-dimensional"):
            torch.logspace(*args, device="meta")
    assert tuple(torch.logspace(np.array(1.0), np.array(3.0), 5, device="meta").shape) == (5,)
