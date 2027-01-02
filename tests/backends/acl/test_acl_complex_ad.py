"""ACL selection, reversal, scan and indexed adjoints stay differentiable."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels import tensor
from jittor.backends.acl.kernels.ops.cumsum_op import CumsumACL
from jittor.backends.acl.kernels.ops.flip_op import FlipACL
from jittor.backends.acl.kernels.ops.gather_scatter_op import GatherACL, ScatterACL
from jittor.backends.acl.kernels.ops.where_op import WhereACL


@pytest.fixture
def acl_grad():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_cuda=1), jt.enable_grad(), forbid_backend_fallbacks():
        yield
    assert jt.core.backend_fallback_count() == before


def test_missing_cotangent():
    assert WhereACL().grad(None) == (None, None, None)
    assert FlipACL().grad(None) is None
    assert CumsumACL().grad(None) is None
    assert GatherACL().grad(None) is None
    assert ScatterACL().grad(None) == (None, None, None, None)


@pytest.mark.parametrize("x_grad,y_grad", [(True, False), (False, True), (True, True)])
def test_where_broadcast_double_backward(acl_grad, x_grad, y_grad):
    mask = np.array([[True, False, True], [False, True, False]])
    a = np.array([[1.5], [-0.5]], np.float32)
    b = np.array([[0.25, 2., -1.]], np.float32)
    weights = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    x = jt.array(a).start_grad() if x_grad else jt.array(a).stop_grad()
    y = jt.array(b).start_grad() if y_grad else jt.array(b).stop_grad()
    z = tensor.where_acl(jt.array(mask), x, y)
    loss = (z * z * z * jt.array(weights).stop_grad()).sum()
    variables = [v for v in (x, y) if not v.is_stop_grad()]
    first = jt.grad(loss, variables, retain_graph=True)
    second = jt.grad(sum(g.sum() for g in first), variables)
    refs = []
    if x_grad:
        refs.append((a, (mask * weights).sum(axis=1, keepdims=True)))
    if y_grad:
        refs.append((b, (~mask * weights).sum(axis=0, keepdims=True)))
    for g, h, (value, scale) in zip(first, second, refs):
        np.testing.assert_allclose(g.numpy(), 3 * value ** 2 * scale)
        np.testing.assert_allclose(h.numpy(), 6 * value * scale)


@pytest.mark.parametrize("op", ["flip", "cumsum", "scan"])
def test_flip_and_prefix_double_backward(acl_grad, op):
    values = np.array([[2., -3., 4.], [-2., 0.5, 1.]], np.float32)
    weights = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    direction = np.array([[1., 2., 3.], [2., -1., 1.]], np.float32)
    x = jt.array(values).start_grad()
    if op == "flip":
        out = tensor.flip_acl(x, -1)
        transform = adjoint = lambda v: v[:, ::-1]
    else:
        out = CumsumACL()(x, 1) if op == "cumsum" else tensor.cumsum_acl(x, -1)
        transform = lambda v: np.cumsum(v, axis=1)
        adjoint = lambda v: np.cumsum(v[:, ::-1], axis=1)[:, ::-1]
    first = jt.grad((out * out * jt.array(weights).stop_grad()).sum(), x, retain_graph=True)
    second = jt.grad((first * jt.array(direction).stop_grad()).sum(), x)
    np.testing.assert_allclose(first.numpy(), adjoint(2 * weights * transform(values)))
    np.testing.assert_allclose(second.numpy(), adjoint(2 * weights * transform(direction)))


def test_repeated_gather_double_backward(acl_grad):
    x = jt.array([[1., -2., 3.]]).start_grad()
    index = jt.array([[2, 0, 2]], dtype="int64")
    y = tensor.gather_acl(x, -1, index)
    first = jt.grad((y * y).sum(), x, retain_graph=True)
    second = jt.grad(first.sum(), x)
    np.testing.assert_allclose(first.numpy(), [[2., 0., 12.]])
    np.testing.assert_allclose(second.numpy(), [[2., 0., 4.]])


@pytest.mark.parametrize("reduce", ["void", "add"])
def test_scatter_duplicate_double_backward(acl_grad, reduce):
    x = jt.array([[1., -2., 3.]]).start_grad()
    source = jt.array([[4., 5., -1.]]).start_grad()
    index = jt.array([[2, 0, 2]], dtype="int32")
    y = tensor.scatter_acl(x, 1, index, source, reduce)
    gx, gs = jt.grad((y * y).sum(), [x, source], retain_graph=True)
    hx, hs = jt.grad(gx.sum() + gs.sum(), [x, source])
    if reduce == "void":
        expected = ([0., -4., 0.], [0., 10., -2.], [0., 2., 0.], [0., 2., 2.])
    else:
        expected = ([12., -4., 12.], [12., 12., 12.], [4., 2., 6.], [6., 4., 6.])
    for actual, row in zip((gx, gs, hx, hs), expected):
        np.testing.assert_allclose(actual.numpy(), [row])
