"""Validation contract for multinomial's sampling parameters."""

import numpy as np
import pytest

import jittor as jt


@pytest.mark.parametrize("num_samples", [0, -1, -2])
@pytest.mark.parametrize("replacement", [False, True])
def test_multinomial_rejects_non_positive_num_samples(num_samples, replacement):
    weights = jt.array(np.array([0.1, 0.2, 0.7], dtype=np.float32))
    with pytest.raises(ValueError, match="num_samples must be greater than 0"):
        jt.multinomial(weights, num_samples, replacement)


@pytest.mark.parametrize("shape", [(2, 2, 3), (1, 1, 1, 4)])
def test_multinomial_rejects_invalid_weight_ndim(shape):
    weights = jt.array(np.random.rand(*shape).astype(np.float32))
    with pytest.raises(ValueError, match="weights must be 1-D or 2-D"):
        jt.multinomial(weights, 1)


def test_multinomial_keeps_valid_sampling():
    weights = jt.array(np.array([0.0, 10.0, 3.0, 0.0], dtype=np.float32))
    out = jt.multinomial(weights, 2)
    assert list(out.shape) == [2]
    assert set(out.numpy().tolist()) <= {1, 2}

    out_repl = jt.multinomial(weights, 4, replacement=True)
    assert list(out_repl.shape) == [4]

    weights2d = jt.array(np.array([[0.0, 0.0, 2.0], [0.0, 1.0, 0.0]], dtype=np.float32))
    out2d = jt.multinomial(weights2d, 1)
    assert list(out2d.shape) == [2, 1]
    np.testing.assert_array_equal(out2d.numpy(), np.array([[2], [1]]))
