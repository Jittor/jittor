"""Zero Jacobians preserve other dependencies without reading their input."""
import numpy as np
import pytest

import jittor as jt
from jittor._core.function import _with_zero_grad


def test_value_gradient_and_unread_broadcast_dependency():
    x = jt.array([[1., 3.], [5., 7.]]).start_grad()
    dep = jt.array([float("inf"), float("nan")]).start_grad()
    y = _with_zero_grad(x * 2, dep)
    dx, dz = jt.grad((y * x).sum(), [x, dep])
    np.testing.assert_array_equal(y.numpy(), 2 * x.numpy())
    np.testing.assert_array_equal(dx.numpy(), 4 * x.numpy())
    np.testing.assert_array_equal(dz.numpy(), [0., 0.])
    assert dz.dtype == dep.dtype


def test_zero_edge_does_not_wrap_values_when_gradients_are_disabled():
    value = jt.ones((2, 2))
    dep = jt.ones((2,)).stop_grad()
    assert _with_zero_grad(value, dep) is value
    dep.start_grad()
    with jt.no_grad():
        assert _with_zero_grad(value, dep) is value


@pytest.mark.parametrize("batch", [(), (2,), (2, 3)])
def test_zero_matrix_power_is_independent_of_nonfinite_entries(batch):
    x = jt.array(np.full(batch + (2, 2), np.nan, dtype="float32")).start_grad()
    y = jt.linalg.matrix_power(x, 0)
    assert not y.is_stop_grad()
    dx = jt.grad(y.sum(), x)
    np.testing.assert_array_equal(y.numpy(), np.broadcast_to(np.eye(2), batch + (2, 2)))
    np.testing.assert_array_equal(dx.numpy(), np.zeros(batch + (2, 2)))
