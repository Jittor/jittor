"""Triangle selection is identical for the batched and recovery paths."""

import numpy as np
import pytest

import jittor as jt
from jittor.linalg.decompositions import cholesky_ex


def _input(upper, failing):
    lower = np.array([[2, 0], [1 + 2j, 3]], dtype=np.complex128)
    matrix = lower @ lower.conj().T
    inputs = np.broadcast_to(matrix, (2, 2, 2, 2)).copy()
    # Values in the unselected triangle must have no effect on the result.
    row, col = (1, 0) if upper else (0, 1)
    inputs[..., row, col] = -137 + 89j
    if failing:
        inputs[0, 1, 0, 0] = -1
        inputs[1, 0, 1, 1] = -1
    return inputs, lower.conj().T if upper else lower


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("failing", [False, True])
def test_cholesky_ex_keeps_the_requested_triangle_and_batch_order(upper, failing):
    inputs, expected = _input(upper, failing)
    x = jt.array(inputs)
    factor, info = cholesky_ex(x, upper=upper)
    status = np.array([[0, 1], [2, 0]], dtype=np.int32) if failing else np.zeros((2, 2), dtype=np.int32)
    np.testing.assert_array_equal(info.numpy(), status)
    assert tuple(factor.shape) == inputs.shape
    for index in zip(*np.where(status == 0)):
        np.testing.assert_allclose(factor.numpy()[index], expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(x.numpy(), inputs)


@pytest.mark.parametrize("upper", [False, True])
def test_unavailable_lapack_preserves_partial_factors(monkeypatch, upper):
    import sys

    from jittor.linalg.decompositions import _make_cholesky_ex_forward

    inputs, expected = _input(upper, failing=True)
    factor = np.empty_like(inputs)
    info = np.empty(4, dtype=np.int32)
    monkeypatch.setitem(sys.modules, "scipy.linalg", None)
    _make_cholesky_ex_forward(upper)(np, {"inputs": [inputs], "outputs": [factor, info]})
    np.testing.assert_array_equal(info, [0, 1, 2, 0])
    np.testing.assert_allclose(factor[0, 0], expected, atol=1e-12)
    np.testing.assert_allclose(factor[1, 1], expected, atol=1e-12)
    partial = expected.copy()
    partial[1, 1] = 0
    np.testing.assert_allclose(factor[1, 0], partial, atol=1e-12)
    np.testing.assert_array_equal(factor[0, 1], np.zeros((2, 2)))
