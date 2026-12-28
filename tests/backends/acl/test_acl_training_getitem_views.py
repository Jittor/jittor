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


def test_irregular_crop_backward_reuses_fills_only_on_the_same_card(monkeypatch):
    from collections import OrderedDict
    from _helpers.devices import explicit_tensor_placement
    from jittor.backends.acl.kernels.ops import getitem_op as index

    if (not capability.check_accelerator("acl", backend=jt).enabled
            or capability.device_count("acl", backend=jt) < 2):
        pytest.skip("two Ascend devices required")
    monkeypatch.setattr(index, "_slice_zero_cache", OrderedDict())
    source = np.arange(42, dtype=np.float32).reshape(2, 3, 7)
    ref = np.zeros_like(source)
    ref[..., 1:4] = 2 * source[..., 1:4]
    with jt.flag_scope(use_acl=1, use_cuda=1, device_id=0), forbid_backend_fallbacks():
        for device in (0, 1, 0):
            with explicit_tensor_placement(2, device):  # keep the ambient device at 0
                x = jt.array(source.copy()).start_grad()
                y = x[..., 1:4]
                dx = jt.grad((y * y).sum(), x)
                dx.sync()
                assert dx.location() == "device" and dx.device_id == device
                np.testing.assert_array_equal(dx.numpy(), ref)
            assert jt.current_device() == 0
