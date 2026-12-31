"""Differentiate the adjoint of a repeated, non-leading selection."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_index_select_second_derivative(axis, dtype):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    data = np.arange(24, dtype=np.float32).reshape(4, 6) / 8
    ids = np.array([2, -1, 2, 0], dtype=dtype)
    refkey = (slice(None), ids) if axis else ids
    weights = np.arange(data[refkey].size, dtype=np.float32).reshape(data[refkey].shape) + 1
    dx, d2x = np.zeros_like(data), np.zeros_like(data)
    np.add.at(dx, refkey, 2 * weights * data[refkey])
    np.add.at(d2x, refkey, 2 * weights)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        base = jt.array(data.copy()).start_grad()
        idx = jt.array(ids.copy())
        y = base[:, idx] if axis else base[idx]
        first = jt.grad((y * y * jt.array(weights)).sum(), base, retain_graph=True)
        second = jt.grad(first.sum(), base)
        jt.sync([y, first, second])
        for value, expected in ((y, data[refkey]), (first, dx), (second, d2x)):
            assert value.location() == "device"
            np.testing.assert_array_equal(value.numpy(), expected)
        np.testing.assert_array_equal(idx.numpy(), ids)
