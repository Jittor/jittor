"""Wave 5 PR 3 GELU eager CUDA path and layout regression coverage."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from jittor._runtime.fallback import forbid_backend_fallbacks


_DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _tanh_gelu(values):
    values = values.astype(np.float64)
    inner = np.sqrt(2.0 / np.pi) * (values + 0.044715 * values ** 3)
    return 0.5 * values * (1.0 + np.tanh(inner))


def _tanh_gelu_grad(values):
    values = values.astype(np.float64)
    k = np.sqrt(2.0 / np.pi)
    inner = k * (values + 0.044715 * values ** 3)
    t = np.tanh(inner)
    return 0.5 * (1.0 + t) + 0.5 * values * (1.0 - t * t) * k * (
        1.0 + 3.0 * 0.044715 * values ** 2
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_tanh_gelu_fast_path_layouts_and_gradients(device, dtype):
    values = np.linspace(-4.0, 4.0, 2051, dtype=np.float32)
    upstream = np.linspace(-1.0, 1.0, values.size, dtype=np.float32)
    with forbid_backend_fallbacks():
        base = torch.tensor(values, device=device, dtype=dtype)
        for view in (base, base[1:-1], base[1::2], base[:0]):
            x = view.detach().requires_grad_()
            dy_np = upstream[: x.numel()]
            dy = torch.tensor(dy_np, device=device, dtype=dtype).reshape(x.shape)
            y = F.gelu(x, approximate="tanh")
            y.backward(dy)
            expected = _tanh_gelu(x.detach().float().cpu().numpy())
            expected_grad = dy_np * _tanh_gelu_grad(x.detach().float().cpu().numpy())
            tolerance = {torch.float16: 2e-3, torch.bfloat16: 1e-2,
                         torch.float32: 2e-5}[dtype]
            np.testing.assert_allclose(y.detach().float().cpu().numpy(), expected,
                                       rtol=tolerance, atol=tolerance, equal_nan=True)
            np.testing.assert_allclose(x.grad.float().cpu().numpy(), expected_grad,
                                       rtol=tolerance, atol=tolerance, equal_nan=True)


@pytest.mark.parametrize("device", _DEVICES)
def test_gelu_exact_and_tanh_handle_special_values(device):
    values = np.array([-100.0, -50.0, -0.0, 0.0, 50.0, 100.0,
                       np.nan, -np.inf, np.inf], dtype=np.float32)
    with forbid_backend_fallbacks(), torch.no_grad():
        x = torch.tensor(values, device=device, dtype=torch.bfloat16)
        exact = F.gelu(x, approximate="none")
        tanh = F.gelu(x, approximate="tanh")
        assert exact.shape == tanh.shape == x.shape
        assert torch.isnan(exact[-3]) and torch.isnan(tanh[-3])
        assert torch.isnan(exact[-2]) and torch.isnan(tanh[-2])
        assert torch.isinf(exact[-1]) and torch.isinf(tanh[-1])
        np.testing.assert_array_equal(torch.signbit(exact[:2]).cpu().numpy(),
                                      np.array([True, True]))
        np.testing.assert_array_equal(torch.signbit(tanh[:2]).cpu().numpy(),
                                      np.array([True, True]))
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32, torch.float64))
@pytest.mark.parametrize("approximate", ("none", "tanh"))
def test_nn_gelu_module_fast_path_and_fallback_dtypes(device, dtype, approximate):
    values = np.linspace(-4.0, 4.0, 2048, dtype=np.float32)
    mod = torch.nn.GELU(approximate=approximate)
    with forbid_backend_fallbacks(), torch.no_grad():
        x = torch.tensor(values, device=device, dtype=dtype)
        y = mod(x)
        ref = F.gelu(x, approximate=approximate)
        assert y.dtype == dtype and y.shape == x.shape
        tol = {torch.float16: 2e-3, torch.bfloat16: 1e-2,
               torch.float32: 2e-5, torch.float64: 1e-7}[dtype]
        np.testing.assert_allclose(y.float().cpu().numpy(), ref.float().cpu().numpy(),
                                   rtol=tol, atol=tol)
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("approximate", ("none", "tanh"))
def test_nn_gelu_no_grad_offset_strided_and_small_views(device, dtype, approximate):
    values = np.linspace(-4.0, 4.0, 2057, dtype=np.float32)
    mod = torch.nn.GELU(approximate=approximate)
    tol = {torch.float16: 2e-3, torch.bfloat16: 1e-2, torch.float32: 2e-5}[dtype]
    with forbid_backend_fallbacks(), torch.no_grad():
        base = torch.tensor(values, device=device, dtype=dtype)
        for view in (base[1:-1], base[2:-2], base[8:-8], base[17:], base[1::2], base[:16], base[:0]):
            y_mod = mod(view)
            y_fn = F.gelu(view, approximate=approximate)
            expected = (
                _tanh_gelu(view.float().cpu().numpy())
                if approximate == "tanh"
                else 0.5 * view.float().cpu().numpy().astype(np.float64) * (
                    1.0 + np.vectorize(math.erf)(
                        view.float().cpu().numpy().astype(np.float64) / np.sqrt(2.0)
                    )
                ) if view.numel() > 0 else np.empty((0,), dtype=np.float64)
            )
            assert y_mod.dtype == dtype and y_mod.shape == view.shape
            assert y_fn.dtype == dtype and y_fn.shape == view.shape
            np.testing.assert_allclose(y_mod.float().cpu().numpy(), expected, rtol=tol, atol=tol)
            np.testing.assert_allclose(y_fn.float().cpu().numpy(), expected, rtol=tol, atol=tol)
