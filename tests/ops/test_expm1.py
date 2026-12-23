"""Cancellation, tail derivatives and storage precision of the native expm1."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_expm1_small_inputs_and_signed_zero(device, dtype):
    if device == "cuda":
        capability.require_accelerator("cuda")
    info = np.finfo(dtype)
    tiny = np.nextafter(np.array(0, dtype), np.array(1, dtype))
    values = np.array([-np.inf, -40, -1, -1e-8, -tiny, -0., 0., tiny, 1e-8, 1, np.inf, np.nan], dtype)
    with jt.flag_scope(use_cuda=int(device == "cuda"), amp_reg=jt.amp_flags.disabled):
        x = jt.array(values, dtype=dtype)
        out = jt.expm1(x).numpy()
        expected = np.expm1(values)
        assert out.dtype == values.dtype
        np.testing.assert_allclose(out, expected, rtol=4 * info.eps, atol=0, equal_nan=True)
        np.testing.assert_array_equal(np.signbit(out[5:7]), [True, False])
        np.testing.assert_array_equal(out[4:8], expected[4:8])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_fused_expm1_keeps_small_tail_derivatives(dtype):
    data = np.array([-40., -1., -1e-8, -0., 0., 1e-8, 0.5], dtype=dtype)
    with jt.flag_scope(use_cuda=0, amp_reg=jt.amp_flags.disabled):
        x = jt.array(data, dtype=dtype).start_grad()
        y = jt.expm1(x) * 2
        first = jt.grad(y.sum(), x, retain_graph=True)
        second = jt.grad(first.sum(), x)
        tol = 4 * np.finfo(dtype).eps
        np.testing.assert_allclose(y.numpy(), 2 * np.expm1(data), rtol=tol, atol=0)
        for grad in (first, second):
            np.testing.assert_allclose(grad.numpy(), 2 * np.exp(data), rtol=tol, atol=0)
