"""Negative steps require a flip before a forward view on ACL."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("key", [
    slice(None, None, -1),
    (None, Ellipsis, slice(None, None, -1)),
    (slice(-1, -6, -2), slice(None), slice(3, -8, -1)),
    (1, None, slice(-2, None, -1), Ellipsis),
    (slice(None, None, -1), 1, slice(99, 0, -2)),
    (slice(1, 2, -1), Ellipsis),
])
def test_reverse_slice_forward_and_grad(key, monkeypatch):
    from jittor.backends.acl.kernels import tensor

    routed = []

    def observe(name):
        func = getattr(tensor, name)

        def record(*args, **kwargs):
            result = func(*args, **kwargs)
            if result is not None:
                routed.append(name)
            return result

        monkeypatch.setattr(tensor, name, record)

    observe("_reverse_basic_slice")
    observe("high_rank_slice_acl")
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    data = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    expected = data[key]
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(data.copy()).start_grad()
        y = x[key]
        reflected = isinstance(key, tuple) and any(i is None for i in key)
        assert routed == ["_reverse_basic_slice" if reflected else "high_rank_slice_acl"]
        assert tuple(y.shape) == expected.shape
        y.sync()
        if expected.size:
            assert y.location() == "device"
        np.testing.assert_array_equal(y.numpy(), expected)
        if expected.size:
            weights = np.arange(expected.size, dtype=np.float32).reshape(expected.shape)
            dx = jt.grad((y * jt.array(weights)).sum(), x)
            adjoint = np.zeros_like(data)
            adjoint[key] = weights
            dx.sync()
            assert dx.location() == "device"
            np.testing.assert_array_equal(dx.numpy(), adjoint)
        np.testing.assert_array_equal(x.numpy(), data)


def test_reverse_axis_mapping_matches_python(monkeypatch):
    from jittor.backends.acl.kernels import tensor

    monkeypatch.setattr(tensor, "flip_acl", lambda x, axes: jt.flip(x, axes))
    with jt.flag_scope(use_cuda=0):
        source = np.arange(30, dtype=np.int32).reshape(2, 3, 5)
        x = jt.array(source)
        for start in (None, -10, -2, 0, 3, 8):
            for stop in (None, -8, -1, 0, 1, 4, 9):
                key = (1, Ellipsis, None, slice(start, stop, -2))
                y = tensor._reverse_basic_slice(x, key)
                np.testing.assert_array_equal(y.numpy(), source[key])
        assert tensor._reverse_basic_slice(x, 1) is None
        assert tensor._reverse_basic_slice(x, (x, slice(None, None, -1))) is None
