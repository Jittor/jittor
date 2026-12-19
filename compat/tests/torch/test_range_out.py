"""Range factories use the output's storage, dtype and placement."""

import jittor as jt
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


@pytest.mark.parametrize("name,args,dtype,expected", [
    ("arange", (5,), torch.float32, [0., 1., 2., 3., 4.]),
    ("arange", (5, -2, -2), torch.int32, [5, 3, 1, -1]),
    ("arange", (2**35, 2**35 + 3), torch.int64, [2**35, 2**35 + 1, 2**35 + 2]),
    ("arange", (1., 1. + 3 * 2**-40, 2**-40), torch.float64,
     [1., 1. + 2**-40, 1. + 2**-39]),
    ("arange", (0., 5., 1.5), torch.int32, [0, 1, 2, 3]),
    ("arange", (3, 3), torch.int64, []),
    ("linspace", (-4., 3., 6), torch.int32, [-4, -2, -1, 0, 1, 3]),
    ("linspace", (1.9, 8.8, 4), torch.int64, [1, 3, 5, 8]),
    ("linspace", (1., 0., 4), torch.float16, [1., 0.6669921875, 0.333251953125, 0.]),
    ("linspace", (1., 0., 4), torch.bfloat16, [1., 0.6640625, 0.333984375, 0.]),
    ("linspace", (1., 1. + 2**-39, 3), torch.float64, [1., 1. + 2**-40, 1. + 2**-39]),
    ("linspace", (5., 1., 1), torch.float32, [5.]),
    ("linspace", (0., 1., 0), torch.float64, []),
])
def test_range_out_uses_destination_dtype_and_resizes(device, name, args, dtype, expected):
    out = torch.empty(0, device=device, dtype=dtype)
    result = getattr(torch, name)(*args, out=out)
    assert result is out and out.dtype == dtype
    assert tuple(out.shape) == (len(expected),)
    if expected:
        require_residency(out, device)
    assert out.cpu().tolist() == expected


def test_linspace_out_preserves_wide_integer_steps(device):
    # Mathematical check. PyTorch 2.11 CPU returns the three exact integers,
    # while its CUDA kernel rounds all three to the first value.
    start = 2**35
    out = torch.full((3,), 99, device=device, dtype=torch.int64)
    assert torch.linspace(start, start + 4, 3, out=out) is out
    require_residency(out, device)
    assert out.cpu().tolist() == [start, start + 2, start + 4]


@pytest.mark.parametrize("name,bounds", [
    ("arange", dict(start=1, end=9, step=2)),
    ("linspace", dict(start=1, end=7, steps=4)),
])
def test_range_out_preserves_shape_and_writes_through_views(device, name, bounds):
    base = torch.full((2, 4), 99., device=device)
    out = base[:, ::2]
    result = getattr(torch, name)(**bounds, out=out, dtype=out.dtype, device=device)
    assert result is out and tuple(out.shape) == (2, 2)
    require_residency(out, device)
    assert base.cpu().tolist() == [[1., 99., 3., 99.], [5., 99., 7., 99.]]


@pytest.mark.parametrize("name,args", [("arange", (3,)), ("linspace", (0, 2, 3))])
def test_range_out_options_and_autograd(device, name, args):
    factory = getattr(torch, name)
    out = torch.full((3,), 99., device=device)
    with pytest.raises(RuntimeError, match="dtype"):
        factory(*args, out=out, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="device"):
        factory(*args, out=out, device="cpu" if device == "cuda" else "cuda")
    with pytest.raises(TypeError, match="out"):
        factory(*args, out=1)
    with pytest.raises(RuntimeError, match="gradient"):
        factory(*args, out=torch.empty(0, device=device, dtype=torch.int32), requires_grad=True)
    assert out.cpu().tolist() == [99.] * 3
    assert factory(*args, out=out, requires_grad=True) is out
    assert out.is_leaf and out.requires_grad
    assert out.detach().cpu().tolist() == [0., 1., 2.]
    (out * 2).sum().backward()
    assert out.grad.cpu().tolist() == [2.] * 3
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        factory(*args, out=out)


def test_range_out_keyword_bounds_and_tensor_scalars(device):
    out = torch.full((2,), 99., device=device)
    with pytest.warns(UserWarning, match="resized"):
        assert torch.arange(end=3, out=out, dtype=None, layout=torch.strided) is out
    assert out.cpu().tolist() == [0., 1., 2.]
    steps = torch.tensor(4, dtype=torch.int64, device=device)
    assert torch.linspace(torch.tensor(1.5), 3., steps=steps, out=out) is out
    require_residency(out, device)
    assert out.cpu().tolist() == [1.5, 2., 2.5, 3.]


def test_invalid_ranges_do_not_write_out(device):
    out = torch.full((2,), 99., device=device)
    with pytest.raises(RuntimeError, match="step"):
        torch.arange(0, 2, 0, out=out)
    with pytest.raises(RuntimeError, match="step"):
        torch.arange(3, 1, 1, out=out)
    with pytest.raises(RuntimeError, match="steps"):
        torch.linspace(0, 1, -1, out=out)
    with pytest.raises(TypeError):
        torch.linspace(0, 1, 2.5, out=out)
    assert out.cpu().tolist() == [99., 99.]
