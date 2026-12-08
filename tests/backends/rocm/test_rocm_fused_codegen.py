"""Generated flat loop launch and tail coverage on real ROCm devices."""

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


@pytest.mark.parametrize('block', [64, 128, 256, 512])
@pytest.mark.parametrize('length', [3, 1031, 65537])
@pytest.mark.parametrize('offset', [0, 1])
def test_vector_grid_and_tail(block, length, offset):
    raw = np.arange(length + offset, dtype=np.float32)
    with jt.no_grad(), jt.flag_scope(vectorize_flat_loops=1):
        x = jt.array(raw).sync()[offset:]
        y = x * 2 + 1
        y.compile_options = {'cuda_thread_num': block}
        y.sync()
        assert y.location() == 'device'
        np.testing.assert_array_equal(y.numpy(), raw[offset:] * 2 + 1)


@pytest.mark.parametrize('block', [64, 128, 256, 512])
def test_vector_grid_masked_broadcast_and_gradient(block):
    rng = np.random.default_rng(81)
    raw = rng.normal(size=(17, 62)).astype(np.float32)
    bias = rng.normal(size=(31,)).astype(np.float32)
    x = jt.array(raw).sync()
    b = jt.array(bias).sync()
    view = x[:, 1::2]
    y = jt.where(view > 0, view * 2 + b, view - b)
    y.compile_options = {'cuda_thread_num': block}
    dx, db = jt.grad(y.sum(), [x, b])
    v = raw[:, 1::2]
    expected = np.where(v > 0, v * 2 + bias, v - bias)
    expected_dx = np.zeros_like(raw)
    expected_dx[:, 1::2] = np.where(v > 0, 2, 1)
    for actual, ref in ((y, expected), (dx, expected_dx), (db, np.where(v > 0, 1, -1).sum(0))):
        actual.sync()
        assert actual.location() == 'device'
        np.testing.assert_allclose(actual.numpy(), ref, rtol=1e-6, atol=1e-6)


def test_vector_grid_hip_graph_replay():
    def workload(x):
        y = x * 2 + 1
        y.compile_options = {'cuda_thread_num': 128}
        return y

    with jt.no_grad():
        cap = jt.capture_step(workload, record=True)
        try:
            for i in range(6):
                raw = np.arange(1031, dtype=np.float32) + i
                y = cap(jt.array(raw).sync()).sync()
                assert y.location() == 'device'
                np.testing.assert_array_equal(y.numpy(), raw * 2 + 1)
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()
