"""Explicit vector-norm compute dtypes preserve values, gradients and device.

Set JITTOR_TEST_DEVICE=cpu or cuda to select one actual backend per process.
References use NumPy on the rounded input values; the dtype-before-square
examples overflow if the requested widening is delayed until after reduction.
"""
import os

import numpy as np
import pytest
import torch
import jittor as jt

from _device_assertions import require_residency


_DEVICE = os.environ.get("JITTOR_TEST_DEVICE", "cpu")


@pytest.fixture(autouse=True)
def device_runtime_without_fallback():
    assert _DEVICE in ("cpu", "cuda")
    with jt.flag_scope(use_cuda=int(_DEVICE == "cuda"), backend_fallback="error"):
        yield


def _check_device(value):
    require_residency(value, _DEVICE)


@pytest.mark.parametrize("input_dtype,compute_dtype,values", [
    ("float16", "float32", [300., 400.]),
    ("float32", "float64", [1e20, 3e19]),
])
def test_dtype_is_applied_before_reduction(input_dtype, compute_dtype, values):
    x = torch.tensor(values, dtype=getattr(torch, input_dtype), device=_DEVICE)
    source = x.detach().cpu().numpy().astype(np.float64)
    result = torch.linalg.vector_norm(x, dtype=getattr(torch, compute_dtype))
    _check_device(result)
    assert result.dtype == getattr(torch, compute_dtype)
    assert np.isfinite(result.detach().cpu().numpy()).all()
    np.testing.assert_allclose(result.detach().cpu().numpy(),
                               np.sqrt(np.sum(source ** 2)), rtol=2e-6)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 3.1, float("inf"), -float("inf")])
def test_widened_norm_orders_keep_real_output_dtype(order):
    source = np.asarray([[1., -2., 0., 4.], [2., 0., -3., 5.]], dtype=np.float32)
    x = torch.tensor(source, device=_DEVICE)
    result = torch.linalg.vector_norm(input=x, ord=order, dim=1,
                                     keepdim=True, dtype=torch.float64)
    _check_device(result)
    assert result.dtype == torch.float64
    assert tuple(result.shape) == (2, 1)
    expected = np.linalg.norm(source.astype(np.float64), ord=order,
                              axis=1, keepdims=True)
    np.testing.assert_allclose(result.detach().cpu().numpy(), expected,
                               rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("input_dtype", ["float32", "float64"])
def test_requested_dtype_preserves_input_gradient(input_dtype):
    source = np.asarray([[3., -4.], [5., 12.]], dtype=input_dtype)
    x = torch.tensor(source, device=_DEVICE, requires_grad=True)
    result = torch.linalg.vector_norm(x, dim=1, dtype=torch.float64)
    result.sum().backward()
    _check_device(result)
    _check_device(x.grad)
    assert result.dtype == torch.float64
    assert x.grad.dtype == getattr(torch, input_dtype)
    expected = source.astype(np.float64) / np.linalg.norm(
        source.astype(np.float64), axis=1, keepdims=True)
    np.testing.assert_allclose(x.grad.detach().cpu().numpy(), expected,
                               rtol=2e-6, atol=1e-8)


@pytest.mark.parametrize("order", [3.0, 3.1])
def test_full_reduction_keeps_scalar_shape_and_constant_gradient_state(order):
    source = np.asarray([[1., -2., 0., 4.], [2., 0., -3., 5.]], dtype=np.float64)
    x = torch.tensor(source, device=_DEVICE)
    result = torch.linalg.vector_norm(x, ord=order, dtype=torch.float64)
    _check_device(result)
    assert tuple(result.shape) == ()
    assert not result.requires_grad
    np.testing.assert_allclose(result.detach().cpu().numpy(),
                               np.linalg.norm(source.reshape(-1), ord=order),
                               rtol=1e-10, atol=1e-12)


def test_complex_widening_returns_real_values_and_complex_gradient():
    source = np.asarray([[3. + 4.j, 5. - 12.j], [-2. + 1.j, 1. + 2.j]],
                        dtype=np.complex64)
    x = torch.tensor(source, device=_DEVICE, requires_grad=True)
    result = torch.linalg.vector_norm(x, dim=-1, dtype=torch.complex128)
    result.sum().backward()
    _check_device(result)
    _check_device(x.grad)
    assert result.dtype == torch.float64
    assert x.grad.dtype == torch.complex64
    expected = np.linalg.norm(source.astype(np.complex128), axis=-1)
    np.testing.assert_allclose(result.detach().cpu().numpy(), expected,
                               rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(x.grad.detach().cpu().numpy(),
                               source / expected[:, None], rtol=2e-6, atol=1e-8)


@pytest.mark.parametrize("input_dtype,compute_dtype,message", [
    ("float32", "int64", "floating point or complex"),
    ("float32", "complex64", "real for real"),
    ("complex64", "float64", "complex for complex"),
    ("float64", "float32", "without narrowing"),
    ("complex128", "complex64", "without narrowing"),
    ("float16", "bfloat16", "without narrowing"),
    ("bfloat16", "float16", "without narrowing"),
    ("int32", "float32", "floating point or complex tensor"),
])
def test_incompatible_compute_dtype_is_rejected(input_dtype, compute_dtype, message):
    x = torch.tensor([1., 2.], dtype=getattr(torch, input_dtype), device=_DEVICE)
    with pytest.raises(RuntimeError, match=message):
        torch.linalg.vector_norm(x, dtype=getattr(torch, compute_dtype))


def test_bfloat16_input_with_float32_reduction():
    x = torch.tensor([[3., 4.], [5., 12.]], dtype=torch.bfloat16,
                     device=_DEVICE, requires_grad=True)
    n = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
    (n * torch.tensor([[1.], [-2.]], device=_DEVICE)).sum().backward()
    _check_device(n)
    _check_device(x.grad)
    assert n.dtype == torch.float32 and x.grad.dtype == torch.bfloat16
    np.testing.assert_allclose(n.detach().cpu().numpy(), [[5.], [13.]])
    np.testing.assert_allclose(x.grad.float().cpu().numpy(),
                               [[.6, .8], [-10/13, -24/13]], atol=0.004)


def test_native_owner_also_accepts_dtype():
    x = jt.array([[3., 4.]], dtype="float32")
    result = jt.linalg.vector_norm(x, dim=1, dtype="float64")
    result.sync()
    if _DEVICE == "cuda":
        assert result.location() == "device"
    assert str(result.dtype) == "float64"
    np.testing.assert_array_equal(result.numpy(), [5.])
