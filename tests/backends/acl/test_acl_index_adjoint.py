"""Check ACL indexed reads and writes with nonuniform incoming derivatives."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def _device():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires an ACL device")
    with jt.runtime.scope(use_acl=1, use_cuda=1), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)


def _check(tensors, expected):
    jt.sync(tensors, device_sync=True, weak_sync=False)
    assert all(t.location() == "device" for t in tensors if t.numel())
    assert len(tensors) == len(expected)
    for actual, want in zip(jt.fetch_sync(tensors), expected):
        np.testing.assert_array_equal(actual, want)


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_batched_scalar_slice_gradients_accumulate_repeated_indices(dtype):
    data = np.arange(12, dtype=dtype).reshape(3, 4)
    # Repeated, negative and out-of-order indices. The same scalar gets
    # three contributions, including one through a negative index.
    positions = [(2, 1), (0, 2), (-1, 1), (1, 0), (2, 1), (0, -1)]
    expected = np.zeros_like(data)
    for weight, pos in enumerate(positions, 1):
        expected[pos] += weight
    for threshold in (4, 0):
        x = jt.array(data).start_grad()
        with jt.flag_scope(batch_slice_grads=threshold):
            loss = sum(x[pos] * weight for weight, pos in enumerate(positions, 1))
            dx = jt.grad(loss, x)
        assert dx.dtype == x.dtype
        _check([dx, x], [expected, data])
        assert x[-1, 1].ndim == 0
        with pytest.raises(IndexError):
            x[3, 0]


@pytest.mark.parametrize("row", [-1, -4])
def test_ellipsis_resolves_axis_before_integer(row):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    weights = np.arange(6, dtype=np.float32).reshape(2, 3) + 1
    x = jt.array(data).start_grad()
    selected = x[..., row]
    dx = jt.grad((selected * jt.array(weights)).sum(), x)
    expected = np.zeros_like(data)
    expected[..., row] = weights
    _check([selected, dx], [data[..., row], expected])
    replacement = data.copy()
    replacement[..., row] = -3.
    updated = jt.setitem(x, (Ellipsis, row), -3.)
    _check([updated, x], [replacement, data])


@pytest.mark.parametrize("bad", [-5, 4])
def test_ellipsis_out_of_bounds_does_not_write(bad):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x = jt.array(data).start_grad()
    with pytest.raises(IndexError, match="out of bounds"):
        x[..., bad] = -9.
    _check([x], [data])


@pytest.mark.parametrize("mode", ["sparse", "full", "empty"])
def test_full_mask_uses_each_derivative(mode):
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    mask = {"full": data >= 0, "empty": data < 0, "sparse": data % 3 != 1}[mode]
    incoming = np.arange(1, 1 + mask.sum(), dtype=np.float32)
    x = jt.array(data).start_grad()
    selected = x[jt.array(mask)]
    expected = np.zeros_like(data)
    expected[mask] = incoming
    loss = (selected * jt.array(incoming)).sum() if incoming.size else selected.sum()
    dx = jt.grad(loss, x)
    _check([selected, dx], [data[mask], expected])


@pytest.mark.parametrize("axis", [0, 1])
def test_repeated_indices_accumulate_weights(axis):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    indices = np.array([1, 1, 0], np.int32)
    x = jt.array(data).start_grad()
    selected = x[jt.array(indices)] if axis == 0 else x[:, jt.array(indices), :]
    expected = np.take(data, indices, axis=axis)
    weights = np.arange(expected.size, dtype=np.float32).reshape(expected.shape)
    dx = jt.grad((selected * jt.array(weights)).sum(), x)
    grad = np.zeros_like(data)
    np.add.at(np.moveaxis(grad, axis, 0), indices, np.moveaxis(weights, axis, 0))
    _check([selected, dx], [expected, grad])


def test_tensor_index_pairs_never_write_the_cartesian_product():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    rows = np.array([0, 2], np.int32)
    cols = np.array([1, -1], np.int32)
    weights = data + 1.
    values = np.array([-2., -3.], np.float32)
    x, v = jt.array(data).start_grad(), jt.array(values).start_grad()
    index = jt.array(rows), jt.array(cols)
    updated = jt.setitem(x, index, v)
    dx, dv = jt.grad((updated * jt.array(weights)).sum(), [x, v])
    expected, grad = data.copy(), weights.copy()
    expected[rows, cols] = values
    grad[rows, cols] = 0
    _check([x, updated, dx, dv], [data, expected, grad, weights[rows, cols]])
