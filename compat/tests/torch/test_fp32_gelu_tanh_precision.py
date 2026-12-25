"""Regression tests for float32 GELU (tanh approximation) numerical accuracy."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


_TEST_DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def _gelu_tanh_f64(z):
    z64 = z.astype(np.float64)
    inner = np.sqrt(2.0 / np.pi) * (z64 + 0.044715 * (z64 ** 3))
    return 0.5 * z64 * (1.0 + np.tanh(inner))


def _gelu_tanh_grad_f64(z):
    z64 = z.astype(np.float64)
    k = np.sqrt(2.0 / np.pi)
    inner = k * (z64 + 0.044715 * (z64 ** 3))
    t = np.tanh(inner)
    sech2 = 1.0 - t * t
    d_inner = k * (1.0 + 3.0 * 0.044715 * (z64 ** 2))
    return 0.5 * (1.0 + t) + 0.5 * z64 * sech2 * d_inner


@pytest.mark.parametrize("device", _TEST_DEVICES)
def test_fp32_linear_gelu_tanh_bias_matches_ieee_tanhf(device):
    z_np = np.linspace(-6.0, 6.0, 3072, dtype=np.float32)
    expected = _gelu_tanh_f64(z_np)

    with torch.no_grad(), forbid_backend_fallbacks():
        # Zero GEMM contribution isolates the GELU epilogue/activation accuracy.
        x = torch.zeros((256, 768), device=device, dtype=torch.float32)
        w = torch.zeros((3072, 768), device=device, dtype=torch.float32)
        b = torch.tensor(z_np, device=device, dtype=torch.float32)
        jt.sync([x, w, b], device == "cuda")

        out = F.gelu(F.linear(x, w, b), approximate="tanh")
        if device == "cuda":
            # Verify fused cuBLASLt linear+gelu_tanh code op path was dispatched
            # directly on the three linear operands (not a standalone 1-input GELU).
            assert out._producer_name() == "code"
            assert len(out._inputs()) == 3
        jt.sync([out], device == "cuda")
        actual = out.cpu().numpy().astype(np.float64)

    assert actual.shape == (256, 3072)
    max_abs = float(np.max(np.abs(actual - expected[None, :])))
    assert max_abs < 1e-6, f"FP32 linear+gelu(tanh) max_abs={max_abs:.6g} exceeds 1e-6"


@pytest.mark.parametrize("device", _TEST_DEVICES)
def test_fp32_gelu_tanh_training_forward_and_backward_precision(device):
    z_np = np.linspace(-6.0, 6.0, 4096, dtype=np.float32)
    expected_fwd = _gelu_tanh_f64(z_np)
    expected_bwd = _gelu_tanh_grad_f64(z_np)

    with forbid_backend_fallbacks():
        x = torch.tensor(z_np, device=device, dtype=torch.float32, requires_grad=True)
        y = F.gelu(x, approximate="tanh")
        y.sum().backward()
        jt.sync([y, x.grad], device == "cuda")

        actual_fwd = y.detach().cpu().numpy().astype(np.float64)
        actual_bwd = x.grad.detach().cpu().numpy().astype(np.float64)

    max_fwd = float(np.max(np.abs(actual_fwd - expected_fwd)))
    max_bwd = float(np.max(np.abs(actual_bwd - expected_bwd)))
    assert max_fwd < 1e-6, f"FP32 training gelu(tanh) fwd max_abs={max_fwd:.6g} exceeds 1e-6"
    assert max_bwd < 2e-6, f"FP32 training gelu(tanh) bwd max_abs={max_bwd:.6g} exceeds 2e-6"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width", [127, 128, 129])
def test_cuda_tanh_gelu_vector_tail_with_nonuniform_gradient(width):
    """Cover full vectors and both sides of the boundary on sequence inputs."""
    from _device_assertions import require_residency

    values = np.linspace(-4, 4, 23 * width, dtype=np.float32).reshape(1, 23, width)
    upstream = np.linspace(-1, 1, values.size, dtype=np.float32).reshape(values.shape)
    with forbid_backend_fallbacks():
        x = torch.tensor(values, device="cuda", requires_grad=True)
        y = F.gelu(x, approximate="tanh")
        y.backward(torch.tensor(upstream, device="cuda"))
        require_residency(y, "cuda")
        require_residency(x.grad, "cuda")
        np.testing.assert_allclose(y.detach().cpu().numpy(), _gelu_tanh_f64(values),
                                   atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(x.grad.cpu().numpy(), upstream * _gelu_tanh_grad_f64(values),
                                   atol=2e-6, rtol=1e-5)
