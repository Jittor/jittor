"""Multidimensional advanced indices into contiguous source rows."""
import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16', 'int32', 'int64'])
@pytest.mark.parametrize('shape', [(37, 64), (37, 3, 32), (37, 65)])
def test_multidimensional_row_gather(dtype, shape):
    rng = np.random.default_rng(14)
    raw = rng.integers(-32, 33, size=shape).astype('int64')
    if dtype == 'int64':
        raw += 1 << 52
    ids = rng.integers(-37, 37, size=(19, 257), dtype=np.int64)
    x = jt.array(raw, dtype=dtype)
    result = x[jt.array(ids, dtype='int64')]
    assert result.sync(True).location() == 'device'
    np.testing.assert_array_equal(result.numpy(), raw[ids])


@pytest.mark.parametrize('layout', ['dense', 'offset', 'strided_index'])
def test_rank_three_row_index(layout):
    raw = np.arange(1 + 37 * 64, dtype=np.float32)
    ids = (np.arange(7 * 11 * 57, dtype=np.int32) % 37 - 18).reshape(7, 11, 57)
    if layout == 'offset':
        x = jt.array(raw)[1:].reshape(37, 64)
        data = raw[1:].reshape(37, 64)
    else:
        data = raw[:-1].reshape(37, 64)
        x = jt.array(data)
    if layout == 'strided_index':
        index = jt.array(np.repeat(ids, 2, axis=-1))[:, :, ::2]
    else:
        index = jt.array(ids)
    result = x[index]
    assert result.sync(True).location() == 'device'
    np.testing.assert_array_equal(result.numpy(), data[ids])


def test_multidimensional_row_gather_replay_and_gradient():
    raw = np.arange(37 * 64, dtype=np.float32).reshape(37, 64)
    ids = (np.arange(4097, dtype=np.int64) % 37 - 18).reshape(17, 241)
    x = jt.array(raw).sync()
    out = x[jt.array(ids, dtype='int64')]
    grad = jt.grad(out.sum(), x)
    expected = np.zeros_like(raw)
    np.add.at(expected, ids.reshape(-1), 1)
    assert grad.sync(True).location() == 'device'
    np.testing.assert_array_equal(grad.numpy(), expected)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        step = jt.capture_step(lambda a, i: a[i], record=True)
        try:
            for shift in range(5):
                live = ids + shift
                result = step(jt.array(raw + shift).sync(), jt.array(live, dtype='int64').sync())
                assert result.sync(True).location() == 'device'
                np.testing.assert_array_equal(result.numpy(), (raw + shift)[live])
            assert step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()
