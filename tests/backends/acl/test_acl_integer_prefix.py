"""Static integer reads use slice adjoints and keep true scalar shapes."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.acl.kernels import tensor


@pytest.mark.parametrize("index", [0, -1, (1, -1), (-2, -3, 1)])
def test_integer_prefix_becomes_bounded_unit_slices(monkeypatch, index):
    data = np.arange(24, dtype="float32").reshape(2, 3, 4)
    x = jt.array(data).start_grad()

    def basic(src, axes):
        assert all(type(s) is slice and s.stop == s.start + 1 and s.start >= 0 for s in axes)
        return jt.core.ops.getitem(src, axes)

    monkeypatch.setattr(tensor, "basic_slice_acl", basic)
    actual = tensor._getitem_without_none(x, index)
    assert tuple(actual.shape) == data[index].shape
    np.testing.assert_array_equal(actual.numpy(), data[index])


@pytest.mark.parametrize("bad", [3, -4, (0, 4), (1, -5), (0, 0, 0)])
def test_out_of_bounds_integer_prefix_fails_before_launch(bad):
    with pytest.raises(IndexError):
        tensor._getitem_without_none(jt.ones((3, 4)), bad)


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("threshold", [4, 0])
def test_repeated_scalar_and_row_gradients_accumulate(dtype, threshold):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires ACL hardware")
    data = np.arange(12, dtype=dtype).reshape(3, 4)
    positions = [(2, 1), (0, 2), (-1, 1), (1, 0), (2, 1), (0, -1)]
    expected = np.zeros_like(data)
    for weight, pos in enumerate(positions, 1):
        expected[pos] += weight
    with jt.runtime.scope(use_cuda=1), jt.flag_scope(batch_slice_grads=threshold), forbid_backend_fallbacks():
        x = jt.array(data).start_grad()
        assert x[-1, 1].ndim == 0
        with pytest.raises(IndexError):
            x[3, 0]
        loss = sum(x[pos] * weight for weight, pos in enumerate(positions, 1))
        dx = jt.grad(loss, x)
        row = x[-1]
        dr = jt.grad(row.sum(), x)
        row_grad = np.zeros_like(data)
        row_grad[-1] = 1
        jt.sync([x, row, dx, dr], device_sync=True, weak_sync=False)
        for var, ref in zip((x, row, dx, dr), (data, data[-1], expected, row_grad)):
            assert var.dtype == x.dtype and var.location() == "device"
            np.testing.assert_array_equal(var.numpy(), ref)
