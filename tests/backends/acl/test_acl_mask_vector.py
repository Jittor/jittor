"""Broadcast a singleton along one indexed axis while preserving its gradient."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("mask", [
    [True, False, True, False], [False] * 4, [True] * 4, [False, False, True, False],
])
def test_one_axis_singleton_vector_and_adjoint(mask):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    source = np.arange(4, dtype=np.float32)
    weights = np.array([3., -2., -4., 7.], dtype=np.float32)
    expected = source.copy()
    expected[mask] = [8.]
    base_grad = weights.copy()
    base_grad[mask] = 0
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        base = jt.array(source.copy()).start_grad()
        rhs = jt.array([8.]).start_grad()
        out = base.clone()
        out[jt.array(mask)] = rhs
        dx, dy = jt.grad((out * jt.array(weights)).sum(), [base, rhs])
        jt.sync([out, dx, dy, base])
        for v in (out, dx, dy):
            assert v.location() == "device"
        np.testing.assert_array_equal(out.numpy(), expected)
        np.testing.assert_array_equal(dx.numpy(), base_grad)
        assert tuple(dy.shape) == (1,)
        np.testing.assert_array_equal(dy.numpy(), [weights[mask].sum()])
        np.testing.assert_array_equal(base.numpy(), source)


def test_one_axis_rhs_shape_passed_to_masked_scatter(monkeypatch):
    from jittor.backends.acl.kernels import tensor

    def record(x, index, rhs):
        return tuple(rhs.shape)

    monkeypatch.setattr(tensor, "SetItemACL", lambda: record)
    with jt.flag_scope(use_cuda=0):
        x = jt.ones(4)
        rhs = jt.ones(1)
        mask = jt.array([False, True, False, True])
        assert tensor.setitem_acl(x, mask, rhs) == ()
        assert tensor.setitem_acl(x, mask, jt.ones(2)) == (2,)
        assert tensor.setitem_acl(x, jt.array([1, 2]), rhs) == (1,)
        assert tensor.setitem_acl(x.reshape(2, 2), mask.reshape(2, 2), rhs) == (1,)
        assert tuple(rhs.shape) == (1,)
