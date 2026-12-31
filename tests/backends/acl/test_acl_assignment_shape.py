"""Native assignment errors must precede writes to the destination."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("shape, message", [
    ((1, 2, 3), "Data dimension not match"),
    ((2, 4), r"cannot assign a value of shape \[2,4,\] to a slice of shape \[2,3,\]"),
])
@pytest.mark.parametrize("strided", [False, True])
def test_bad_rhs_leaves_slice_unchanged(shape, message, strided, monkeypatch):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    from jittor.backends.acl.kernels.ops import setitem_op

    original = setitem_op.kernel_available

    def available(name):
        if name == "StridedSliceAssignV2":
            return strided and original(name)
        return original(name)

    monkeypatch.setattr(setitem_op, "kernel_available", available)
    data = np.arange(24, dtype=np.float32).reshape(2, 2, 6)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(data.copy())
        x.sync()
        with pytest.raises(RuntimeError, match=message):
            x[:, 1, ::2] = jt.ones(shape)
        np.testing.assert_array_equal(x.numpy(), data)


def test_broadcast_precedes_reinstating_hidden_dimensions():
    from jittor.backends.acl.kernels.ops.setitem_op import _broadcast_slice_value

    with jt.flag_scope(use_cuda=0):
        v = jt.array([1., -3., 4.])
        out = _broadcast_slice_value(v, (2, 3), (2, 1, 3, 1))
        np.testing.assert_array_equal(out.numpy(), np.tile(v.numpy(), (2, 1)).reshape(2, 1, 3, 1))
        with pytest.raises(RuntimeError, match="Data dimension not match"):
            _broadcast_slice_value(jt.ones((1, 2, 3)), (2, 3), (2, 1, 3))
        with pytest.raises(RuntimeError, match=r"to a slice of shape \[2,3,\]"):
            _broadcast_slice_value(jt.ones((2, 4)), (2, 3), (2, 1, 3))
