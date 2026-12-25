"""One-hot values, shape, dtype and reductions share the native tensor graph."""

import jittor as jt
import numpy as np
import pytest


@pytest.mark.parametrize("dtype", ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"])
def test_one_hot_preserves_dtype_without_wrapping_class_coordinates(dtype):
    values = np.array([[0, 1], [1, 0]], dtype=dtype)
    result = jt.nn.one_hot(jt.array(values, dtype=dtype), 260)
    expected = (values[..., None] == np.arange(260)).astype(dtype)
    assert str(result.dtype) == dtype
    np.testing.assert_array_equal(result.numpy(), expected)


@pytest.mark.parametrize("values,classes", [(2, 4), (0, 0), ([-1, 0, 3, 4], 4), ([], 3), ([[], []], 3), ([[0, 2], [1, 0]], -1)])
def test_one_hot_scalar_empty_invalid_and_inferred_classes(values, classes):
    values = np.asarray(values, dtype="int64")
    count = int(values.max()) + 1 if classes == -1 else classes
    result = jt.nn.one_hot(jt.array(values), classes)
    assert tuple(result.shape) == values.shape + (count,)
    np.testing.assert_array_equal(result.numpy(), (values[..., None] == np.arange(count)).astype("int64"))


def test_one_hot_router_reduction_and_probability_gradient():
    labels = np.arange(32, dtype="int64").reshape(4, 8) * 3 % 128
    weights = np.arange(512, dtype="float32").reshape(4, 128) / 512
    encoded = jt.nn.one_hot(jt.array(labels), 128).float32()
    counts = encoded.mean(0).sum(0)
    probabilities = jt.array(weights)
    loss = (counts * probabilities.mean(0)).sum() * 128e-3
    gradient = jt.grad(loss, probabilities)
    expected_counts = (labels[..., None] == np.arange(128)).mean(0).sum(0)
    np.testing.assert_allclose(loss.numpy(), (expected_counts * weights.mean(0)).sum() * 128e-3, rtol=1e-6)
    np.testing.assert_allclose(gradient.numpy(), np.broadcast_to(expected_counts * 128e-3 / 4, weights.shape), rtol=1e-6)
