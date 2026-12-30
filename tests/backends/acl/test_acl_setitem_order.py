"""Ordering edges on a slice producer are not tensor indices."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("gopt_disable", [0, 1])
@pytest.mark.parametrize("lengths", [(17,), (17, 288)])
def test_acl_setitem_respects_control_inputs(lengths, gopt_disable):
    capability.require_accelerator("acl")
    with jt.flag_scope(use_cuda=1, gopt_disable=gopt_disable), forbid_backend_fallbacks():
        source = np.arange(10, dtype=np.float32)
        update = -np.arange(1, 9, dtype=np.float32)
        base, value = jt.array(source.copy()), jt.array(update.copy())
        result = jt.core.ops.setitem(base, slice(1, 9), value)
        # Add the same trailing edges as a nested slice write, independently
        # of whether the optimizer can reuse this particular allocation.
        pending = [jt.array(np.ones(n, dtype=np.float32)) + 1 for n in lengths]
        assert all(not item.is_finished for item in pending)
        result._add_dependency(pending)
        result.sync(device_sync=True, weak_sync=False)
        assert all(item.is_finished for item in pending)
        assert result.location() == "device"
        expected = source.copy()
        expected[1:9] = update
        np.testing.assert_array_equal(result.numpy(), expected)
        np.testing.assert_array_equal(base.numpy(), source)
        np.testing.assert_array_equal(value.numpy(), update)
        for item, n in zip(pending, lengths):
            np.testing.assert_array_equal(item.numpy(), np.full(n, 2, dtype=np.float32))


@pytest.mark.parametrize("gopt_disable", [0, 1])
def test_acl_getitem_respects_control_inputs(gopt_disable):
    capability.require_accelerator("acl")
    with jt.flag_scope(use_cuda=1, gopt_disable=gopt_disable), forbid_backend_fallbacks():
        source = np.arange(24, dtype=np.float32).reshape(4, 6)
        pending = jt.array(np.ones(17, dtype=np.float32)) + 1
        result = jt.core.ops.getitem(jt.array(source.copy()), (slice(None), slice(1, 5)))
        assert not pending.is_finished
        result._add_dependency([pending])
        result.sync(device_sync=True, weak_sync=False)
        assert pending.is_finished
        assert result.location() == "device"
        np.testing.assert_array_equal(result.numpy(), source[:, 1:5])
        np.testing.assert_array_equal(pending.numpy(), np.full(17, 2, dtype=np.float32))
