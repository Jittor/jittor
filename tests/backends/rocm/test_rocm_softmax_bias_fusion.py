"""Pending ROCm row softmax: broadcast, decomposed axes and replay."""

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels.softmax import softmax
from jittor.backends.rocm.kernels.softmax_bias_fusion import try_softmax_bias

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


def _reference(x, zero=False):
    x = x.astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        maximum = x.max(-1, keepdims=True)
        if zero:
            maximum = np.where(maximum == -np.inf, 0, maximum)
        e = np.exp(x - maximum)
        total = e.sum(-1, keepdims=True)
        return np.where(total == 0, 0, e / total) if zero else e / total


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('m,n', [(8, 17), (32, 64), (64, 64)])
def test_decomposed_bias(dtype, m, n, native_rocm):
    rng = np.random.default_rng(47)
    shape = (2, 3, 96, m, n)
    with jt.no_grad():
        base = jt.array(rng.normal(size=shape).astype('float32')).cast(dtype).sync()
        # A transposed compact input, a second bias along a different axis,
        # and an explicit reshape across the two key axes.
        h = jt.array(rng.normal(size=(96, 2, 3, m)).astype('float32')).cast(dtype).sync()
        w = jt.array(rng.normal(size=(1, 3, 96, 1, n)).astype('float32')).cast(dtype).sync()
        def logits():
            bias = h.transpose(1, 2, 0, 3).unsqueeze(-1) + w
            return (base * 0.375 + bias).reshape(2, 3, 96, m*n)
        expected = _reference(logits().sync().float32().numpy())
        x = logits()
        fused = try_softmax_bias(x)
        assert fused is not None
        assert fused.sync().location() == 'device'
        tol = 3e-5 if dtype == 'float32' else 0.009
        np.testing.assert_allclose(fused.float32().numpy(), expected, rtol=tol, atol=2e-6)
        np.testing.assert_allclose(softmax(logits()).float32().numpy(), expected, rtol=tol, atol=2e-6)


@pytest.mark.parametrize('zero', [False, True])
@pytest.mark.parametrize('offset', [0, 1])
def test_sliced_pending_bias_and_nonfinite(zero, offset, native_rocm):
    rng = np.random.default_rng(72)
    raw = rng.normal(size=(2, 56, 1024)).astype('float32')
    raw[0, 0] = -np.inf
    raw[0, 1, 2] = np.nan
    raw[0, 2, 5] = np.inf
    with jt.no_grad():
        base = jt.array(np.concatenate((np.zeros(offset, 'float32'), raw.ravel()))).sync()[offset:].reshape(raw.shape)
        a = jt.array(rng.normal(size=(2, 112, 32, 1)).astype('float32')).sync()
        b = jt.array(rng.normal(size=(2, 112, 1, 32)).astype('float32')).sync()
        def logits():
            return base * 0.75 + (a+b).reshape(2, 112, 1024)[:, 56:, :]
        expected = _reference(logits().sync().numpy(), zero)
        x = logits()
        y = try_softmax_bias(x, zero)
        assert y is not None
        assert y.sync().location() == 'device'
        np.testing.assert_allclose(y.numpy(), expected, atol=2e-6, rtol=3e-5, equal_nan=True)
        np.testing.assert_array_equal(base.numpy(), raw)


@pytest.mark.parametrize('dtype,width', [
    ('float32', 128), ('float16', 256), ('bfloat16', 512),
    ('bfloat16', 1024), ('float32', 8192),
])
@pytest.mark.parametrize('offset', [0, 1])
def test_aligned_tiles_and_tail_rows(dtype, width, offset, native_rocm):
    rng = np.random.default_rng(73)
    shape = (max(9, 65536 // width + 1), width)
    raw = rng.normal(size=shape).astype('float32')
    raw[-1] = -np.inf
    with jt.no_grad():
        x = jt.array(np.concatenate((np.zeros(offset, 'float32'), raw.ravel()))).cast(dtype).sync()
        x = x[offset:].reshape(shape)
        b = jt.array(rng.normal(size=(1, width)).astype('float32')).cast(dtype).sync()
        expected = _reference((x + b).sync().float32().numpy(), zero=True)
        y = try_softmax_bias(x + b, True)
        assert y is not None and y.sync().location() == 'device'
        assert jt.core.dispatch_context([y])[0] == 'rocm'
        np.testing.assert_allclose(y.float32().numpy(), expected,
                                   rtol=3e-5 if dtype == 'float32' else .009, atol=2e-6)


def test_pending_scale_replay_and_training_fallback(native_rocm):
    rng = np.random.default_rng(17)
    shape = (257, 1024)
    with jt.no_grad():
        def run(x, bias, scale):
            return softmax(x * scale + bias)
        cap = jt.capture_step(run, record=True)
        try:
            for i in range(6):
                x = rng.normal(size=shape).astype('float32')
                b = rng.normal(size=(1, shape[-1])).astype('float32')
                scale = np.array([0.25 + i * 0.125], dtype='float32')
                out = cap(jt.array(x), jt.array(b), jt.array(scale))
                assert out.sync().location() == 'device'
                np.testing.assert_allclose(out.numpy(), _reference(x*scale+b), atol=2e-6, rtol=3e-5)
            assert cap.refused is None
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()
    x = jt.array(x).start_grad()
    b = jt.array(b).start_grad()
    logits = x * 0.5 + b
    assert try_softmax_bias(logits) is None
    y = softmax(logits)
    g = jt.array(rng.normal(size=shape).astype('float32')).stop_grad()
    dx, db = jt.grad((y*g).sum(), [x, b])
    p, seed = y.numpy(), g.numpy()
    grad = p * (seed - (p*seed).sum(-1, keepdims=True))
    np.testing.assert_allclose(dx.numpy(), grad*0.5, rtol=3e-5, atol=2e-6)
    np.testing.assert_allclose(db.numpy(), grad.sum(0, keepdims=True), rtol=3e-5, atol=2e-6)
