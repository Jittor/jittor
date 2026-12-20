"""Output buffers for true and rounded Torch division."""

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


@pytest.mark.parametrize("name", ["div", "divide"])
@pytest.mark.parametrize("mode, expected", [
    (None, [[-3.625, 3.625], [3.625, -3.625]]),
    ("trunc", [[-3., 3.], [3., -3.]]),
    ("floor", [[-4., 3.], [3., -4.]]),
])
def test_div_out_broadcast_and_resize(device, name, mode, expected):
    x = torch.tensor([[-7.25], [7.25]], device=device)
    y = torch.tensor([2., -2.], device=device)
    out = torch.empty(0, dtype=torch.float64, device=device)
    result = getattr(torch, name)(input=x, other=y, rounding_mode=mode, out=out)
    assert result is out
    assert out.dtype == torch.float64
    require_residency(out, device)
    assert out.cpu().tolist() == expected


@pytest.mark.parametrize("mode", ["floor", "trunc"])
def test_integer_div_out_aliases_divisor_without_losing_precision(device, mode):
    # The odd numerator cannot be represented exactly even in float64.
    value = 2**55 + 1
    x = torch.tensor([value, -value], dtype=torch.int64, device=device)
    y = torch.tensor([2, 2], dtype=torch.int64, device=device)
    assert torch.divide(x, y, rounding_mode=mode, out=y) is y
    require_residency(y, device)
    assert y.cpu().tolist() == [2**54, -(2**54) - int(mode == "floor")]


def test_div_out_writes_into_a_view_and_an_input(device):
    x = torch.tensor([7., -7.], device=device)
    base = torch.full((4,), 99., device=device)
    out = base[1:3]
    assert torch.div(x, 2, out=out) is out
    require_residency(out, device)
    assert base.cpu().tolist() == [99., 3.5, -3.5, 99.]
    assert torch.div(x, 2, rounding_mode="trunc", out=x) is x
    assert x.cpu().tolist() == [3., -3.]


def test_div_out_checks_before_writing(device):
    x = torch.tensor([7., -7.], device=device)
    out = torch.full_like(x, 99.)
    integers = torch.zeros(1, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="cast"):
        torch.divide(x, 2, rounding_mode="floor", out=integers)
    assert integers.cpu().tolist() == [0]
    with pytest.raises(TypeError, match="out"):
        torch.div(x, 2, out=1)
    with pytest.raises(RuntimeError, match="rounding_mode"):
        torch.div(x, 2, rounding_mode="ceil", out=out)
    if device == "cuda":
        with pytest.raises(RuntimeError, match="device"):
            torch.div(x, 2, out=torch.empty(2, device="cpu"))
    x.requires_grad_()
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        torch.div(x, 2, rounding_mode="trunc", out=out)
    assert out.cpu().tolist() == [99., 99.]
    with torch.no_grad():
        assert torch.div(x, 2, out=out) is out
    assert out.cpu().tolist() == [3.5, -3.5]


def test_true_divide_out_uses_the_same_precision_and_cast_rules(device):
    x = torch.tensor([1. + 2**-40], dtype=torch.float64, device=device)
    out = torch.full_like(x, 99.)
    assert torch.true_divide(x, 2, out=out) is out
    require_residency(out, device)
    assert out.cpu().item() == 0.5 + 2**-41
    integers = torch.tensor([7, -7], dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError, match="cast"):
        torch.true_divide(integers, 2, out=integers)
    assert integers.cpu().tolist() == [7, -7]
