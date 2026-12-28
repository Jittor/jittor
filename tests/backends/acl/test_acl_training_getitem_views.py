"""Training slices must retain the input storage as well as their gradient."""

import jittor as jt
import numpy as np
import pytest

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("key", [
    (2, slice(None)),
    (slice(1, 3), Ellipsis),
    (Ellipsis, slice(2, 6)),
    (slice(None), slice(None), slice(4, 8)),
    (slice(None), slice(1, 3), slice(1, None, 2)),
])
def test_training_selection_shares_data_and_differentiates(key):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    source = np.arange(96, dtype=np.float32).reshape(4, 3, 8)
    expected = source[key]
    offset = expected.ctypes.data - source.ctypes.data
    with jt.flag_scope(use_acl=1, use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(source.copy()).start_grad()
        y = x[key]
        jt.sync([x, y])
        assert y.location() == "device"
        assert y._storage_address == x._storage_address + offset
        assert list(y._storage_strides()) == [s // source.itemsize for s in expected.strides]
        np.testing.assert_array_equal(y.numpy(), expected)
        where = (0,) * (expected.ndim - 1) + (1,)
        y.data[where] = -7
        expected[where] = -7
        np.testing.assert_array_equal(x.numpy(), source)

        # Use an independent graph so that a saved-tensor version check does
        # not affect the derivative of a selection made before the write.
        fresh = jt.array(source.copy()).start_grad()
        selected = fresh[key]
        gx = jt.grad((selected * selected).sum(), fresh)
        gx.sync()
        assert gx.location() == "device"
        ref = np.zeros_like(source)
        ref[key] = 2 * expected
        np.testing.assert_array_equal(gx.numpy(), ref)
