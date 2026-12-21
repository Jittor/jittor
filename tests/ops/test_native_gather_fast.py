"""Public gather's native builder keeps the existing dispatcher and GetitemOp."""
import numpy as np
import pytest
import jittor as jt
from jittor._runtime.dispatch import override_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.ops import advanced_indexing, indexing


@pytest.mark.parametrize('use_cuda', [0, 1] if jt.compiler.has_rocm else [0])
@pytest.mark.parametrize('shape,axis', [((7,), 0), ((5, 7), -1), ((4, 5, 7), 1), ((3, 4, 5, 7), 2)])
@pytest.mark.parametrize('index_dtype', ['int32', 'int64'])
def test_regular_native_gather_values_gradients(use_cuda, shape, axis, index_dtype):
    rng = np.random.default_rng(189)
    dim = axis % len(shape)
    data = rng.integers(-5, 6, size=shape).astype(np.float32)
    ishape = list(shape); ishape[dim] = 3
    raw = rng.integers(-shape[dim], shape[dim], size=ishape).astype(index_dtype)
    weight = rng.integers(-2, 3, size=ishape).astype(np.float32)
    with jt.flag_scope(use_cuda=use_cuda), forbid_backend_fallbacks():
        x = jt.array(data)
        ids = jt.array(raw)
        direct = jt.core._jt_gather(x, axis, ids, None)
        assert direct is not NotImplemented
        expected = np.take_along_axis(data, raw, axis=dim)
        np.testing.assert_array_equal(direct.numpy(), expected)
        actual = jt.gather(x, axis, ids)
        actual.sync(True)
        if use_cuda: assert actual.location() == 'device'
        np.testing.assert_array_equal(actual.numpy(), expected)
        grad = jt.grad((actual * jt.array(weight)).sum(), x)
        ref = np.zeros_like(data)
        coords = list(np.indices(ishape)); coords[dim] = raw
        np.add.at(ref, tuple(coords), weight)
        np.testing.assert_array_equal(grad.numpy(), ref)


@pytest.mark.parametrize('use_cuda', [0, 1] if jt.compiler.has_rocm else [0])
def test_native_gather_strides_and_empty(use_cuda):
    raw = np.array([[2, 1, 0], [4, 0, 1], [3, 2, 0], [1, 4, 3]], dtype=np.int64)
    data = np.arange(5*4, dtype=np.float32).reshape(5, 4).T
    with jt.flag_scope(use_cuda=use_cuda), forbid_backend_fallbacks():
        x = jt.array(np.ascontiguousarray(data.T)).transpose(0, 1)
        index = jt.array(np.repeat(raw, 2, axis=1))[:, ::2]
        out = jt.core._jt_gather(x, 1, index, None)
        assert out is not NotImplemented
        np.testing.assert_array_equal(out.numpy(), np.take_along_axis(data, raw, axis=1))
        empty = jt.array(np.empty((4, 0), dtype=np.int64))
        out = jt.gather(x, 1, empty)
        assert tuple(out.shape) == (4, 0)


def test_custom_providers_and_getitem_owner_are_not_bypassed(monkeypatch):
    with jt.flag_scope(use_cuda=0):
        x = jt.array(np.arange(12, dtype=np.float32).reshape(3, 4))
        ids = jt.array(np.array([[2, 0], [1, 3], [0, 2]], dtype=np.int64))
        marker = x + 7
        seen = []
        def gather_provider(value, axis, index):
            seen.append((value is x, axis, index is ids))
            return marker
        with override_kernel('tensor.gather', 'cpu', gather_provider):
            assert jt.core._jt_gather(x, 1, ids, None) is NotImplemented
            assert jt.gather(x, -1, ids) is marker
            assert seen == [(True, 1, True)]
        seen.clear()
        def getitem_provider(value, key, return_x=None):
            seen.append((value is x, key[0], key[1] is ids, return_x))
            return marker
        with override_kernel('tensor.getitem', 'cpu', getitem_provider):
            assert jt.core._jt_gather(x, 1, ids, None) is NotImplemented
            assert jt.gather(x, 1, ids) is marker
            assert seen == [(True, 'i0', True, None)]
        seen.clear()
        old = jt.Var.getitem
        def owned_getitem(self, key, return_x=None):
            seen.append(key)
            return old(self, key, return_x)
        monkeypatch.setattr(jt.Var, 'getitem', owned_getitem)
        assert jt.core._jt_gather(x, 1, ids, None) is NotImplemented
        np.testing.assert_array_equal(jt.gather(x, 1, ids).numpy(), np.take_along_axis(x.numpy(), ids.numpy(), axis=1))
        assert len(seen) == 1


def test_rebound_python_selectors_remain_observable(monkeypatch):
    with jt.flag_scope(use_cuda=0):
        x, ids = jt.ones((3, 4)), jt.zeros((3, 2), dtype='int64')
        calls = []
        original = indexing.try_dispatch
        def observe(op, *args, **kwargs):
            calls.append(op)
            return original(op, *args, **kwargs)
        monkeypatch.setattr(indexing, 'try_dispatch', observe)
        assert jt.core._jt_gather(x, 1, ids, None) is NotImplemented
        np.testing.assert_array_equal(jt.gather(x, 1, ids).numpy(), np.ones((3, 2)))
        assert calls == ['tensor.getitem']
        calls.clear()
        monkeypatch.setattr(advanced_indexing, 'try_dispatch', observe)
        np.testing.assert_array_equal(jt.gather(x, 1, ids).numpy(), np.ones((3, 2)))
        assert calls == ['tensor.gather', 'tensor.getitem']
