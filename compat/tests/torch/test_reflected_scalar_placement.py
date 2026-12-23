"""Reflected scalar placement and constant-gradient behavior."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("base", [10000, 1000000.0])
def test_reflected_power_frequencies_on_cpu(base):
    check_frequencies(base, "cpu")


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(),
                    reason="requires an active Ascend device")
def test_reflected_power_frequencies_on_npu():
    check_frequencies(1000000.0, "npu:0")


def check_frequencies(base, device):
    dim = 128
    arange = torch.arange(0, dim, 2, dtype=torch.int64, device=device)
    exponent = arange.to(device=device, dtype=torch.float32) / dim
    result = 1.0 / (base ** exponent)
    assert result.dtype == torch.float32
    assert result.device == exponent.device
    assert not result.requires_grad
    target = 1.0 / np.power(float(base), np.arange(0, dim, 2, dtype=np.float64) / dim)
    np.testing.assert_allclose(result.detach().cpu().numpy(), target, rtol=3e-5, atol=1e-10)


def test_reflected_power_gradient_on_cpu():
    exponent = torch.tensor([0., .5, 1.], dtype=torch.float32, requires_grad=True)
    result = 4.0 ** exponent
    result.sum().backward()
    np.testing.assert_allclose(exponent.grad.detach().cpu().numpy(),
                               np.log(4.0) * np.array([1., 2., 4.]), rtol=2e-5)


@pytest.mark.parametrize("device", ["cpu", "npu:0"])
def test_host_scalar_and_device_vector_in_both_orders(device):
    if device.startswith("npu") and (not hasattr(torch, "npu") or not torch.npu.is_available()):
        pytest.skip("requires an active Ascend device")
    vector = torch.tensor([1., 2., 4.], device=device)
    scalar = torch.tensor(2., device="cpu")
    for actual, expected in [(scalar ** vector, [2., 4., 16.]),
                             (vector ** scalar, [1., 4., 16.])]:
        assert actual.device == vector.device
        assert not actual.requires_grad
        np.testing.assert_allclose(actual.detach().cpu().numpy(), expected, rtol=2e-5)
