"""Division backward keeps its forward quotient alive for denominator grads."""

import numpy as np
import pytest

import jittor as jt


@pytest.mark.parametrize("retain_graph", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_real_division_denominator_grad_after_forward_sync(dtype, retain_graph):
    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0):
        x_np = np.asarray([2.0, -3.5, 7.25], dtype=dtype)
        y_np = np.asarray([0.5, 2.0, -1.25], dtype=dtype)
        x = jt.array(x_np, dtype=dtype)
        y = jt.array(y_np, dtype=dtype)
        quotient = x / y
        loss = quotient.sum()
        loss.sync()
        del quotient

        dy = jt.grad(loss, y, retain_graph=retain_graph)
        dy.sync()
        np.testing.assert_allclose(dy.numpy(), -x_np / (y_np * y_np),
                                   rtol=2e-6 if dtype == "float32" else 1e-12,
                                   atol=2e-7 if dtype == "float32" else 1e-12)


@pytest.mark.parametrize("retain_graph", [False, True])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_complex_division_denominator_grad_after_forward_sync(dtype, retain_graph):
    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0):
        x_np = np.asarray([1.5 + 0.75j, -2.0 + 0.5j], dtype=dtype)
        y_np = np.asarray([0.75 - 0.25j, 1.25 + 0.5j], dtype=dtype)
        x = jt.array(x_np, dtype=dtype)
        y = jt.array(y_np, dtype=dtype)
        quotient = x / y
        loss = (quotient * quotient.conj()).real.sum()
        loss.sync()
        del quotient

        dy = jt.grad(loss, y, retain_graph=retain_graph)
        dy.sync()
        expected = -2 * np.abs(x_np) ** 2 * y_np / (np.abs(y_np) ** 4)
        np.testing.assert_allclose(dy.numpy(), expected,
                                   rtol=3e-5 if dtype == "complex64" else 1e-11,
                                   atol=3e-6 if dtype == "complex64" else 1e-12)


@pytest.mark.parametrize("retain_graph", [False, True])
def test_float32_division_denominator_grad_avoids_squared_denominator_overflow(retain_graph):
    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0):
        x_np = np.asarray([1e38], dtype="float32")
        y_np = np.asarray([1e20], dtype="float32")
        x = jt.array(x_np, dtype="float32")
        y = jt.array(y_np, dtype="float32")
        quotient = x / y
        loss = quotient.sum()
        loss.sync()
        del quotient

        dy = jt.grad(loss, y, retain_graph=retain_graph)
        dy.sync()
        actual = dy.numpy()
        expected = np.asarray([-1e-2], dtype="float32")
        assert np.isfinite(actual).all(), actual
        assert np.abs(actual[0]) > 0, actual
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-7)
