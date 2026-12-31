"""CUDA keeps host coefficients wide. Ascend keeps device coefficients wide."""

import os

import pytest
import torch


@pytest.fixture(params=os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(","))
def device(request):
    if request.param not in ("cuda", "npu"):
        pytest.skip("accelerator scalar rules")
    return request.param


@pytest.mark.parametrize("dtype,coefficient,expected,dx,dc", [
    (torch.float16, 1.0006, .78955078125, .1876220703125, -.028076171875),
    (torch.bfloat16, 1.004, .79296875, .1884765625, -.0283203125),
])
@pytest.mark.parametrize("scale_first", [False, True])
def test_scalar_opmath_and_gradient(device, dtype, coefficient, expected, dx, dc, scale_first):
    x = torch.tensor([.25, -.125, .789, .28], device=device, dtype=dtype, requires_grad=True)
    source = "cpu" if device == "cuda" else device
    scale = torch.tensor(coefficient, device=source, dtype=torch.float32, requires_grad=True)
    y = scale * x if scale_first else x * scale
    assert y.dtype == dtype and y.device == x.device
    assert y.tolist()[2] == expected
    y.backward(torch.tensor([.125, .5, -.0625, .1875], device=device, dtype=dtype))
    assert x.grad.dtype == dtype and x.grad.tolist()[3] == dx
    assert scale.grad.device == scale.device
    assert scale.grad.dtype == torch.float32 and scale.grad.item() == dc


def test_half_range_distinguishes_device_host_and_python_coefficients(device):
    x = torch.tensor([.25, -.125], device=device, dtype=torch.float16, requires_grad=True)
    scale = torch.tensor(65536., device=device, dtype=torch.float32)
    host = torch.tensor(65536., device="cpu", dtype=torch.float32)
    finite = [16384., -8192.]
    overflow = [float("inf"), -float("inf")]
    for y in (x * scale, scale * x, torch.mul(x, scale), x.mul(scale)):
        assert y.device == x.device and y.dtype == x.dtype
        assert y.tolist() == (finite if device == "npu" else overflow)
    for y in (x * 65536, 65536. * x, x.mul(65536.), torch.mul(x, 65536.), host * x, x * host,
              torch.mul(host, x), x.mul(host)):
        assert y.device == x.device and y.dtype == x.dtype
        assert y.tolist() == (overflow if device == "npu" else finite)
    assert (scale.reshape(1) * x).dtype == torch.float32
    coefficient = scale if device == "npu" else host
    (x * coefficient).backward(torch.tensor([.125, .5], device=device, dtype=x.dtype))
    assert x.grad.tolist() == [8192., 32768.]


def test_python_float_rounding(device):
    half = torch.tensor([.789], dtype=torch.float16, device=device)
    bf16 = half.bfloat16()
    expected = .7900390625 if device == "npu" else .78955078125
    assert (half * 1.0006).tolist() == [expected]
    assert (bf16 * 1.004).tolist() == [.79296875]
