"""Native integer shifts use the active backend, including broadcast counts."""
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("dtype", ["uint8", "int16", "int32", "int64"])
@pytest.mark.parametrize("op", ["left_shift", "right_shift"])
def test_integer_shifts_on_active_device(dtype, op):
    info = np.iinfo(dtype)
    values = np.array([info.min, info.max, 0, 1, 3], dtype=dtype)
    counts = np.array([[0], [1], [3], [info.bits // 2], [info.bits - 1]], dtype=dtype)
    # A CANN SDK without aclnn_right_shift.h has no registered RightShift.
    # A CPU fallback on that build must not count as a device result.
    with forbid_backend_fallbacks():
        x, y = jt.array(values, dtype=dtype), jt.array(counts, dtype=dtype)
        result = getattr(jt, op)(x, y)
        result.sync(device_sync=True, weak_sync=False)
    assert result.location() == ("device" if jt.introspection.policy.runtime.use_cuda else "cpu")
    assert str(result.dtype) == dtype
    np.testing.assert_array_equal(result.numpy(), getattr(np, op)(values, counts))
