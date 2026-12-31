"""ACL Expand copies the two float32 lanes of complex64 without conversion."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


def _assert_broadcast(x, expected):
    result = jt.ops.broadcast(x, expected.shape)
    result.sync(device_sync=True, weak_sync=False)
    assert tuple(result.shape) == expected.shape
    assert str(result.dtype) == "complex64"
    assert jt.core.dispatch_context([result])[0] == "acl"
    if expected.size:
        assert result.location() == "device"
    np.testing.assert_array_equal(result.numpy().view(np.uint64), expected.copy().view(np.uint64))


@pytest.mark.parametrize("shape", [(3, 2), (0,), (0, 3), (1,) * 8 + (3,)])
def test_complex_scalar_expand_preserves_both_lanes(shape):
    capability.require_accelerator("acl")
    value = np.array(3.5 - 2.25j, dtype=np.complex64)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        _assert_broadcast(jt.array(value), np.broadcast_to(value, shape))


def test_complex_expand_respects_strides_and_storage_offset():
    capability.require_accelerator("acl")
    data = np.array([1 + 2j, -3 + 4j, 5 - 6j, 7 + 8j], dtype=np.complex64)
    # Both a negative zero and a NaN payload must survive the copy.
    data.view(np.uint32)[2:4] = [0x80000000, 0x7FC00055]
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        base = jt.array(data.copy())
        view = base._strided_view([2, 1], [2, 1], 1)
        _assert_broadcast(view, np.broadcast_to(data[1::2, None], (4, 2, 3)))
