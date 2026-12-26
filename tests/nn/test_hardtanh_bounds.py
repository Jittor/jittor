"""Validation contract for hardtanh's lower and upper bounds."""

import numpy as np
import pytest

import jittor as jt
import jittor.nn.functional as F


@pytest.mark.parametrize("op", [jt.nn.hardtanh, F.hardtanh])
def test_hardtanh_rejects_inverted_bounds(op):
    x = jt.array(np.array([-2.0, 0.0, 2.0], dtype=np.float32))
    with pytest.raises(ValueError, match="min_val cannot be greater than max_val"):
        op(x, min_val=1.0, max_val=-1.0)


@pytest.mark.parametrize("op", [jt.nn.hardtanh, F.hardtanh])
def test_hardtanh_keeps_valid_bounds(op):
    x = jt.array(np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float32))
    expected = np.array([-0.5, -0.5, 0.0, 0.5, 0.5], dtype=np.float32)

    out = op(x, min_val=-0.5, max_val=0.5)
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6, atol=1e-6)

    zero = op(x, min_val=0.0, max_val=0.0)
    np.testing.assert_allclose(
        zero.numpy(), np.zeros_like(expected), rtol=1e-6, atol=1e-6
    )
