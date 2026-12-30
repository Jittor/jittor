"""Storage gradients must stay on the backend that created the strided view."""
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


def _check(value, expected):
    value.sync(device_sync=True, weak_sync=False)
    assert value.location() == ("device" if jt.introspection.policy.runtime.use_cuda else "cpu")
    assert str(value.dtype) == str(expected.dtype)
    np.testing.assert_array_equal(value.numpy(), expected)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("strides,offset", [((2, 6), 1), ((1, 1), 3), ((0, 2), 1)])
def test_strided_gradient_accumulates_each_storage_offset(dtype, strides, offset):
    data = np.arange(24, dtype=dtype).reshape(4, 6)
    weights = np.arange(12, dtype=dtype).reshape(3, 4)
    positions = (offset + np.arange(3)[:, None] * strides[0] + np.arange(4) * strides[1])
    expected = np.zeros_like(data)
    np.add.at(expected.ravel(), positions, weights)
    with forbid_backend_fallbacks():
        x = jt.array(data, dtype=dtype)
        view = x._strided_view(weights.shape, strides, offset)
        grad = jt.grad((view * jt.array(weights, dtype=dtype)).sum(), x)
        _check(grad, expected)
        _check(view, data.ravel()[positions])


def test_input_alias_multiplicity_is_applied_once():
    with forbid_backend_fallbacks():
        base = jt.array([[1., 2., 3.]], dtype="float32")
        expanded = base.expand((4, 3))
        view = expanded._strided_view((3,), (1,), 0)
        weights = np.array([2., 5., 9.], dtype="float32")
        loss = (view * jt.array(weights, dtype="float32")).sum()
        partial, total = jt.grad(loss, [expanded, base])
        _check(partial, np.broadcast_to(weights / 4, (4, 3)))
        _check(total, weights.reshape(1, 3))
