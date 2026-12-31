"""Host coordinates must reach the same checked assignment as Var indices."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("bad", [4, -5, 2**32, -(2**32)])
@pytest.mark.parametrize("paired", [False, True])
def test_host_coordinates_checked_before_index_put(monkeypatch, bad, paired):
    from jittor.backends.acl.kernels import tensor
    from jittor.backends.acl.kernels.ops import setitem_op

    def unexpected(*args, **kwargs):
        pytest.fail("an out-of-bounds coordinate reached the write primitive")

    monkeypatch.setattr(setitem_op, "setitem_cmd", unexpected)
    data = np.arange(12, dtype=np.float32).reshape(4, 3)
    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=1):
        x = jt.array(data.copy()).stop_grad()
        source = jt.ones((2,) if paired else (2, 3)).start_grad()
        rows = [0, bad]
        index = (rows, np.array([0, 2])) if paired else rows
        with pytest.raises(IndexError, match="Index out of range"):
            tensor.setitem_acl(x, index, source)
        np.testing.assert_array_equal(x.numpy(), data)
        assert x.is_stop_grad() and not source.is_stop_grad()
        assert rows == [0, bad]


@pytest.mark.parametrize("paired", [False, True])
def test_acl_host_coordinates_reuse_and_native_grad_policy(paired):
    capability.require_accelerator("acl")
    data = np.arange(12, dtype=np.float32).reshape(4, 3)
    values = np.arange(2 if paired else 6, dtype=np.float32).reshape(
        (2,) if paired else (2, 3)) + 40
    cols = np.array([-1, 1], dtype=np.int64)
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=1), forbid_backend_fallbacks():
        x = jt.array(data.copy()).stop_grad()
        source = jt.array(values.copy()).start_grad()
        rows = [0, 4]
        index = (rows, cols) if paired else rows
        for bad in (4, -5, 2**32, -(2**32)):
            rows[1] = bad
            with pytest.raises(IndexError, match="Index out of range"):
                x[index] = source
            assert x.is_stop_grad() and not source.is_stop_grad()
            np.testing.assert_array_equal(x.numpy(), data)
            np.testing.assert_array_equal(source.numpy(), values)
            np.testing.assert_array_equal(cols, [-1, 1])
            assert rows == [0, bad]
        rows[:] = [-4, 3]
        expected = data.copy()
        expected[index] = values
        # Functional setitem can record the RHS even on a stopped input.
        # Assignment preserves the destination holder's stop_grad flag.
        weights = data + 1
        result = x.setitem(index, source)
        grad = jt.grad((result * jt.array(weights)).sum(), source)
        jt.sync([result, grad])
        assert result.location() == grad.location() == "device"
        np.testing.assert_array_equal(result.numpy(), expected)
        np.testing.assert_array_equal(grad.numpy(), weights[index])
        np.testing.assert_array_equal(x.numpy(), data)

        x[index] = source
        frozen_grad = jt.grad((x * jt.array(weights)).sum(), source)
        jt.sync([x, frozen_grad])
        assert x.is_stop_grad() and not source.is_stop_grad()
        assert x.location() == frozen_grad.location() == "device"
        np.testing.assert_array_equal(x.numpy(), expected)
        np.testing.assert_array_equal(frozen_grad.numpy(), np.zeros_like(values))

        trainable = jt.array(data.copy()).start_grad()
        trainable[index] = source
        grad = jt.grad((trainable * jt.array(weights)).sum(), source)
        jt.sync([trainable, grad])
        assert trainable.location() == grad.location() == "device"
        np.testing.assert_array_equal(trainable.numpy(), expected)
        np.testing.assert_array_equal(grad.numpy(), weights[index])
        np.testing.assert_array_equal(source.numpy(), values)


def test_acl_host_empty_and_boolean_indices():
    capability.require_accelerator("acl")
    with jt.flag_scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        x = jt.array([2., 3., 4.])
        x[[]] = jt.empty((0,))
        np.testing.assert_array_equal(x.numpy(), [2., 3., 4.])
        x[[True, False, True]] = jt.array([9.])
        np.testing.assert_array_equal(x.numpy(), [9., 3., 9.])
        x[np.array([0, -1], dtype=np.int64)] = jt.array([1., -2.])
        np.testing.assert_array_equal(x.numpy(), [1., 3., -2.])
