"""A scalar has no slice axis for an ACL strided assign operation."""
import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops import setitem_op


@pytest.fixture(params=["cpu", "acl"])
def use_acl_backend(request, monkeypatch):
    acl = request.param == "acl"
    if acl:
        require_accelerator("acl")
    else:
        # Exercise the actual planner on a host with no CANN runtime.
        monkeypatch.setattr(setitem_op, "kernel_available", lambda name: True)
    with jt.flag_scope(use_cuda=int(acl)), forbid_backend_fallbacks():
        yield acl


@pytest.mark.parametrize("key", [(), Ellipsis])
def test_scalar_assignment_does_not_require_a_final_axis(key, use_acl_backend):
    x = jt.array(np.array(-2., dtype=np.float32)).start_grad()
    literal = setitem_op.SetItemACL()(x, key, 1.)
    value = jt.array(np.array(5., dtype=np.float32)).start_grad()
    updated = setitem_op.SetItemACL()(x, key, value)
    dx, dv = jt.grad(updated * 3., [x, value])
    operands = [x, literal, value, updated, dx, dv]
    jt.sync(operands, device_sync=True, weak_sync=False)
    for actual, expected in zip(operands, [-2., 1., 5., 5., 0., 3.]):
        if use_acl_backend:
            assert actual.location() == "device"
        assert tuple(actual.shape) == () and actual.dtype == x.dtype
        assert actual.item() == expected


@pytest.mark.parametrize("shape", [(1,), (1, 1), (2,)])
def test_scalar_assignment_rejects_extra_axes(use_acl_backend, shape):
    x = jt.array(np.array(7., dtype=np.float32))
    with pytest.raises(RuntimeError, match="Data dimension not match.*shape"):
        setitem_op.SetItemACL()(x, (), jt.ones(shape))
    assert x.item() == 7.
