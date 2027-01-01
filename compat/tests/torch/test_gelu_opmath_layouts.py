"""GELU opmath and storage layouts in the Torch frontend."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from jittor._runtime.fallback import forbid_backend_fallbacks


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_values_and_derivatives(device, dtype, approximate):
    data = np.array([-3.5, -1.28125, -0.5, -0., 0., 0.25, 1., 3.5,
                     np.nan, -np.inf, np.inf, 5., -5., 0.125, 1.25, -1.25], np.float32)
    with forbid_backend_fallbacks():
        base = torch.tensor(data, device=device, dtype=dtype)
        for view in (base, base[1:], base[::2], base[:0]):
            x = view.detach().requires_grad_()
            v = x.detach().float().cpu().numpy().astype(np.float64)
            dy = np.linspace(-1, 1, v.size, dtype=np.float32)
            upstream = torch.tensor(dy, device=device, dtype=dtype)
            y = F.gelu(x, approximate=approximate)
            y.backward(upstream)
            with torch.no_grad():
                z = F.gelu(x, approximate=approximate)
            with np.errstate(invalid="ignore"):
                if approximate == "none":
                    cdf = 0.5 * (1 + np.array([math.erf(t / math.sqrt(2)) for t in v]))
                    derivative = cdf + v * np.exp(-0.5 * v * v) / math.sqrt(2 * math.pi)
                else:
                    a = math.sqrt(2 / math.pi)
                    t = np.tanh(a * (v + 0.044715 * v**3))
                    cdf = 0.5 * (1 + t)
                    derivative = cdf + 0.5 * v * (1 - t*t) * a * (1 + 3 * 0.044715 * v*v)
                expected = v * cdf
                grad = upstream.float().cpu().numpy() * derivative
            rtol = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 5e-3}[dtype]
            for result, target in ((y, expected), (z, expected), (x.grad, grad)):
                assert result.device.type == device and result.dtype == dtype
                np.testing.assert_allclose(result.detach().float().cpu().numpy(), target,
                                           rtol=rtol, atol=2e-6, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bfloat16_tanh_gelu_rounding():
    # PyTorch CUDA FP32 opmath rounded to BF16. Hardware tanh.approx
    # crosses BF16 rounding boundaries for these negative arguments.
    inputs = [-1.28125, -1.2890625, -2.984375, -3.5]
    expected = [-0.12890625, -0.1279296875, -0.0038299560546875, -0.00061798095703125]
    with forbid_backend_fallbacks(), torch.no_grad():
        for count in (3, 8, 10, 1 << 20):
            values = np.resize(np.array(inputs, np.float32), count)
            x = torch.tensor(values, device="cuda", dtype=torch.bfloat16)
            x.sync()
            out = F.gelu(x, approximate="tanh")
            np.testing.assert_array_equal(out.float().cpu().numpy(), np.resize(expected, count))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rounding contract")
@pytest.mark.parametrize("dtype,algorithm,expected,gradient", [
    (torch.float16, "none",
     [-0.169921875, -0.169921875, 4.640625, -0.128173828125],
     [-0.0009784698486328125, -0.00482177734375, 1., 0.249755859375]),
    (torch.float16, "tanh",
     [-0.1700439453125, -0.1700439453125, 4.640625, -0.12841796875],
     [-0.0008335113525390625, -0.00510406494140625, 1., 0.24951171875]),
    (torch.bfloat16, "tanh",
     [-0.169921875, -0.169921875, 4.625, -0.12890625],
     [-0.0011444091796875, -0.00445556640625, 1., 0.25]),
    (torch.float32, "tanh",
     [-0.17003749310970306, -0.17001086473464966, 4.638835906982422, -0.12842103838920593],
     [-0.0008333846926689148, -0.005105704069137573, 1.000014066696167, 0.24952775239944458]),
])
def test_gelu_cuda_rounding_boundaries(dtype, algorithm, expected, gradient):
    # PyTorch 2.11 CUDA, including the two FP16 PDF rounding boundaries.
    data = [-0.75634765625, -0.74072265625, 4.638838291168213, -1.28125]
    with forbid_backend_fallbacks():
        x = torch.tensor(data, dtype=dtype, device="cuda", requires_grad=True)
        dy = torch.tensor([0.5, -1., 1., -2.], dtype=dtype, device="cuda")
        y = F.gelu(x, approximate=algorithm)
        y.backward(dy)
        with torch.no_grad():
            inference = F.gelu(x, approximate=algorithm)
        for out in (y, inference):
            np.testing.assert_array_equal(out.detach().float().cpu().numpy(), expected)
        np.testing.assert_array_equal(x.grad.float().cpu().numpy(), gradient)

        # Exercise the registered training kernel separately. F.gelu may
        # choose the precompiled unary operator instead of this implementation.
        from jittor._runtime.dispatch import select_kernel
        kernel = select_kernel("nn.gelu.training", x, approximate=algorithm)
        assert kernel is not None
        generated = kernel(x, approximate=algorithm)
        dx, = torch.autograd.grad(generated, x, grad_outputs=dy)
        np.testing.assert_array_equal(generated.detach().float().cpu().numpy(), expected)
        np.testing.assert_array_equal(dx.detach().float().cpu().numpy(), gradient)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("algorithm", ["none", "tanh"])
@pytest.mark.parametrize("dtype,unit", [
    (torch.float16, 2.**-24), (torch.bfloat16, 2.**-133), (torch.float32, 2.**-149),
])
def test_gelu_broadcast_subnormals_and_signed_zero(device, algorithm, dtype, unit):
    with forbid_backend_fallbacks():
        x = torch.tensor([-0., 0., -unit, unit, -2*unit, 2*unit],
                         dtype=dtype, device=device, requires_grad=True)
        expanded = x.expand(2, -1)
        assert expanded.stride()[0] == 0
        dy = torch.tensor([[1., -1., 2., 0., 1., -2.], [-0.5, 2., -1., 1., 0., 1.]],
                          device=device, dtype=dtype)
        y = F.gelu(expanded, approximate=algorithm)
        y.backward(dy)
        actual = y.detach().float().cpu().numpy()
        expected = np.array([[-0., 0., -0., 0., -unit, unit]] * 2, np.float32)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
        np.testing.assert_array_equal(x.grad.float().cpu().numpy(),
                                      [0.25, 0.5, 0.5, 0.5, 0.5, -0.5])
