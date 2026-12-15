"""Native ELU must retain near-zero values and gradients on CPU."""

import jittor as jt
import numpy as np
import pytest


@pytest.mark.parametrize("dtype,rtol", [("float32", 3e-6), ("float64", 3e-13)])
@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.3])
def test_elu_near_zero_values_and_gradients(dtype, rtol, alpha):
    tiny = np.nextafter(np.dtype(dtype).type(0), np.dtype(dtype).type(1))
    values = np.array([-2, -1.00001, -1, -0.99999, -1e-8, -tiny,
                       0, tiny, 1e-8, 2], dtype=dtype)
    with jt.flag_scope(use_cuda=0):
        x = jt.array(values, dtype=dtype).start_grad()
        result = jt.nn.elu(x, alpha=alpha)
        gradient = jt.grad(result.sum(), x)
        expected = np.where(values > 0, values, alpha * np.expm1(values))
        derivative = np.where(values > 0, 1.0, alpha * np.exp(values))
        assert str(result.dtype) == dtype
        result.sync()
        assert result.location() == "cpu"
        np.testing.assert_allclose(result.numpy(), expected, rtol=rtol, atol=0)
        np.testing.assert_allclose(gradient.numpy(), derivative, rtol=rtol, atol=0)
