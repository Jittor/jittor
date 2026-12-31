"""ACL linear operators preserve complex pairs and real parameter gradients."""

import jittor as jt
import numpy as np
import pytest

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def _acl():
    require_accelerator("acl")
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1), forbid_backend_fallbacks():
        yield


@pytest.mark.parametrize("shape,axes", [
    ((0, 3), 0), ((13,), None), ((3, 4, 5), -2), ((3, 4, 5), (0, 2)),
    ((2,) * 8, (0, 2, 4, 6)), ((2,) * 8, (1, 3, 5, 7)),
    ((2,) * 8, (0, 1, 4, 5)), ((2,) * 8, None), ((3, 1, 4), 1),
])
@pytest.mark.parametrize("keep", [True, False])
def test_complex_sum(shape, axes, keep):
    a = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    a = (a + 1j * (3 - a)).astype(np.complex64)
    with jt.no_grad():
        x = jt.array(a).sync()
        y = x.sum(keepdims=keep) if axes is None else x.sum(axes, keepdims=keep)
        assert str(y.dtype) == "complex64"
        np.testing.assert_array_equal(y.numpy(), a.sum(axis=axes, keepdims=keep))


def test_strided_sum_vjp():
    a = (np.arange(35).reshape(5, 7) + 2j).astype(np.complex64)
    with jt.enable_grad():
        x = jt.array(a).start_grad()
        s = x.transpose(0, 1).sum(1)
        np.testing.assert_array_equal(s.numpy(), a.sum(0))
        np.testing.assert_array_equal(jt.grad(_scatter_lanes(s).sum(), x).numpy(),
                                      np.full_like(a, 1 + 1j))


@pytest.mark.parametrize("op", ["mul", "rmul", "div"])
@pytest.mark.parametrize("scalar", [True, False])
def test_real_scale_and_gradient(op, scalar):
    z = np.array([[1+2j, -3+4j, 5-6j], [-1-4j, 2+1j, -3+2j]], np.complex64)
    weights = np.array([[[1, 2], [2, 3], [3, 4]], [[4, -1], [-2, 1], [1, 1]]], np.float32)
    r = np.array(2 if scalar else [2, -4, 8], np.float32)
    with jt.enable_grad():
        x, scale = jt.array(z).start_grad(), jt.array(r).start_grad()
        y = x / scale if op == "div" else (scale * x if op == "rmul" else x * scale)
        dx, dr = jt.grad((_scatter_lanes(y) * jt.array(weights)).sum(), [x, scale])
        factor = 1 / r if op == "div" else r
        dot = (z.view(np.float32).reshape(weights.shape) * weights).sum(-1)
        derivative = -dot / (r * r) if op == "div" else dot
        assert str(y.dtype) == str(dx.dtype) == "complex64"
        assert str(dr.dtype) == "float32"
        np.testing.assert_array_equal(y.numpy(), z * factor)
        np.testing.assert_array_equal(dx.numpy(), weights.view(np.complex64)[..., 0] * factor)
        np.testing.assert_array_equal(dr.numpy(), derivative.sum(None if scalar else 0))


def test_scale_signed_zero_and_eager_order():
    a = np.array([[0., -0.], [-0., 0.]], np.float32).view(np.complex64).ravel()
    with jt.no_grad(), jt.flag_scope(lazy_execution=0):
        x, r = jt.array(a).sync(), jt.array(np.array([-2, 2], np.float32)).sync()
        binary = jt.core._cuda_eager_binary
        for y in (binary(x, r, 4), binary(r, x, 4), binary(x, r, 5)):
            assert str(y.dtype) == "complex64"
            np.testing.assert_array_equal(np.signbit(y.numpy().view(np.float32)),
                                          [True, False, True, False])
        assert binary(r, x, 5) is None
        for y in (-x, x * -2., -2. * x, x / -2.):
            np.testing.assert_array_equal(np.signbit(y.numpy().view(np.float32)),
                                          [True, False, False, True])


def _scatter_lanes(x):
    return jt.reinterpret_view(x.contiguous(), list(x.shape) + [2], "float32")


@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_complex_scatter_add_nonzero_base(index_dtype):
    from jittor.backends.acl.kernels import tensor

    a = np.array([[1+2j, 3-1j, 2j], [4j, 5, 6+1j]], np.complex64)
    b = np.array([[2j, 3-1j, 2+5j], [2j, -1, 3-4j]], np.complex64)
    with jt.no_grad():
        base, src = jt.array(a), jt.array(b)
        for ids in ([[2, 0, 2], [1, 1, 1]], [[2, 0, 2]]):
            idx = jt.array(ids, dtype=index_dtype).broadcast(b.shape)
            expected = a.copy()
            np.add.at(expected, (np.arange(2)[:, None], np.broadcast_to(ids, b.shape)), b)
            out = tensor.scatter_acl(base, -1, idx, src, "add")
            np.testing.assert_array_equal(out.numpy(), expected)
            np.testing.assert_array_equal(base.numpy(), a)
        added = tensor.index_add_acl(base, 1, jt.array(ids[0], dtype=index_dtype), src)
        np.testing.assert_array_equal(added.numpy(), expected)
        np.testing.assert_array_equal(base.numpy(), a)


def test_complex_repeated_gather_double_backward():
    from jittor.backends.acl.kernels import tensor

    a = np.array([[1+2j, -3j, 4-5j]], np.complex64)
    with jt.enable_grad():
        x = jt.array(a).start_grad()
        y = tensor.gather_acl(x, -1, jt.array([[2, 0, 2]], dtype="int64"))
        lanes = _scatter_lanes(y)
        first = jt.grad((lanes * lanes).sum(), x, retain_graph=True)
        second = jt.grad(_scatter_lanes(first).sum(), x)
        np.testing.assert_array_equal(first.numpy(), a * [[2, 0, 4]])
        np.testing.assert_array_equal(second.numpy(), [[2+2j, 0, 4+4j]])


@pytest.mark.parametrize("use_index_add", [False, True])
def test_complex_repeated_scatter_double_backward(use_index_add):
    from jittor.backends.acl.kernels import tensor

    a = np.array([[1+2j, -2+4j, 3-1j]], np.complex64)
    b = np.array([[4-2j, 5+3j, -1+7j]], np.complex64)
    ids = [2, 0, 2]
    expected = a.copy()
    np.add.at(expected[0], ids, b[0])
    with jt.enable_grad():
        x, src = jt.array(a).start_grad(), jt.array(b).start_grad()
        index = jt.array(ids, dtype="int32")
        if use_index_add:
            y = tensor.index_add_acl(x, 1, index, src)
        else:
            y = tensor.scatter_acl(x, 1, index.reshape(1, 3), src, "add")
        lanes = _scatter_lanes(y)
        gx, gs = jt.grad((lanes * lanes).sum(), [x, src], retain_graph=True)
        hx, hs = jt.grad(_scatter_lanes(gx).sum() + _scatter_lanes(gs).sum(), [x, src])
        h = np.array([[4+4j, 2+2j, 6+6j]], np.complex64)
        for actual, ref in ((gx, 2 * expected), (gs, 2 * expected[:, ids]),
                            (hx, h), (hs, h[:, ids])):
            np.testing.assert_array_equal(actual.numpy(), ref)
