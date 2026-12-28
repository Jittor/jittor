"""Materialized integer broadcasts retain shape, dtype, values and device."""
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("dtype", ["int16", "int32"])
@pytest.mark.parametrize("kind", ["scalar", "leading", "middle", "strided", "empty"])
def test_materialized_integer_broadcast(dtype, kind):
    data = np.array([-32768, -1023, -1, 0, 31745, 32767], dtype=dtype)
    with forbid_backend_fallbacks():
        if kind == "scalar":
            data = data[0].reshape(())
            x, shape = jt.array(data).reshape(()), (3, 2)
        elif kind == "strided":
            x, shape = jt.array(data)[1::2], (4, 3)
            data = data[1::2]
        elif kind == "middle":
            data = data.reshape(2, 1, 3)
            x, shape = jt.array(data), (2, 4, 3)
        else:
            x = jt.array(data)
            shape = (0, 6) if kind == "empty" else (2, 3, 6)

        value = jt.ops.broadcast(x, shape)
        value.sync(device_sync=True, weak_sync=False)
        assert tuple(value.shape) == shape
        assert str(value.dtype) == dtype
        if value.numel():
            assert value.location() == ("device" if jt.introspection.policy.runtime.use_cuda else "cpu")
        np.testing.assert_array_equal(value.numpy(), np.broadcast_to(data, shape))
