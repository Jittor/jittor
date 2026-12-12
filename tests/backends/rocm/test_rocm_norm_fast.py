"""ROCm fused row normalization and aligned/unaligned packed I/O."""

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import group_norm, rms_norm, rms_norm_training

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


def _device_array(value, dtype, offset=0):
    if offset:
        backing = np.concatenate([np.zeros(offset, dtype='float32'), value.flatten()])
        return jt.array(backing).cast(dtype)[offset:].reshape(value.shape)
    return jt.array(value).cast(dtype)


@pytest.mark.parametrize('dtype,spatial,offset', [
    ('float32', 256, 0), ('float32', 257, 1),
    ('float16', 512, 0), ('bfloat16', 128, 0),
    ('bfloat16', 129, 1),
])
def test_group_training_fused_rows(dtype, spatial, offset):
    rng = np.random.default_rng(1321)
    shape = (4, 128, spatial)
    groups = 32
    x = _device_array(rng.normal(size=shape).astype('float32') + 100, dtype, offset).start_grad()
    w, b = [_device_array(rng.normal(size=shape[1]).astype('float32'), dtype).start_grad()
            for _ in range(2)]
    dy = _device_array(rng.normal(size=shape).astype('float32'), dtype).stop_grad()
    assert group_norm.supports_training(x, groups, w, b, 1e-5)
    y = group_norm.training_group_norm(x, groups, w, b, 1e-5)
    grads = jt.grad((y * dy).sum(), [x, w, b])
    raw, scale, shift, seed = [v.float32().numpy().astype('float64') for v in (x, w, b, dy)]
    row = raw.reshape(shape[0], groups, -1)
    centered = row - row.mean(-1, keepdims=True)
    inv = 1 / np.sqrt((centered ** 2).mean(-1, keepdims=True) + 1e-5)
    h = centered * inv
    g = (seed * scale[None, :, None]).reshape(row.shape)
    dx = inv * (g - g.mean(-1, keepdims=True) - h * (g * h).mean(-1, keepdims=True))
    h = h.reshape(shape)
    refs = (h * scale[None, :, None] + shift[None, :, None], dx.reshape(shape),
            (seed * h).sum((0, 2)), seed.sum((0, 2)))
    tol = {'float32': 5e-5, 'float16': .004, 'bfloat16': .02}[dtype]
    for actual, ref in zip((y, *grads), refs):
        actual.sync()
        assert actual.location() == 'device' and actual.dtype == x.dtype
        np.testing.assert_allclose(actual.float32().numpy(), ref, rtol=tol, atol=tol)


@pytest.mark.parametrize('dtype,width,offset,single_round', [
    ('float32', 1024, 0, True), ('float32', 1025, 0, False),
    ('float32', 63, 1, False), ('bfloat16', 128, 0, False),
    ('float16', 256, 0, True), ('bfloat16', 512, 0, True),
    ('float16', 2048, 0, False), ('float16', 2048, 1, True),
    ('bfloat16', 4096, 0, False), ('bfloat16', 8192, 0, True),
    ('bfloat16', 516, 0, False), ('bfloat16', 4096, 1, False),
])
def test_rms_packed_and_scalar(dtype, width, offset, single_round):
    rng = np.random.default_rng(1322)
    with jt.no_grad():
        x = _device_array(rng.normal(size=(1, width)).astype('float32'), dtype, offset).sync()
        w = _device_array(rng.normal(size=width).astype('float32'), 'float32' if single_round else dtype).sync()
        if single_round:
            y = rms_norm.rms_norm_single_round(x, w, weight_offset=1.)
        else:
            y = rms_norm.rms_norm(x, w)
        assert y is not None
        y.sync()
        assert y.location() == 'device' and y.dtype == x.dtype
        wide = x.float32()
        h = wide * (wide.sqr().mean(-1, keepdims=True) + 1e-6).rsqrt()
        if single_round:
            reference = (h * (1 + w.float32())).cast(dtype)
        else:
            reference = (h.cast(dtype).float32() * w.float32()).cast(dtype)
        tol = {'float32': 2e-5, 'float16': .002, 'bfloat16': .015}[dtype]
        np.testing.assert_allclose(y.float32().numpy(), reference.float32().numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize('dtype,width,offset', [
    ('float32', 64, 0), ('float16', 129, 1), ('bfloat16', 128, 0),
    ('bfloat16', 256, 1), ('bfloat16', 512, 0),
])
@pytest.mark.parametrize('rows', [17, 2049])
def test_rms_short_rows(dtype, width, offset, rows):
    rng = np.random.default_rng(1325)
    with jt.no_grad():
        x = _device_array(rng.normal(size=(rows, width)).astype('float32'), dtype, offset).sync()
        w = _device_array(rng.uniform(.5, 1.5, size=width).astype('float32'), dtype).sync()
        y = rms_norm.rms_norm(x, w)
        assert y is not None and y.sync().location() == 'device'
        assert jt.core.dispatch_context([y])[0] == 'rocm'
        wide = x.float32()
        reference = (wide * (wide.sqr().mean(-1, keepdims=True) + 1e-6).rsqrt()).cast(dtype) * w
        tol = {'float32': 2e-5, 'float16': .002, 'bfloat16': .015}[dtype]
        np.testing.assert_allclose(y.float32().numpy(), reference.float32().numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize('offset', [0, 1])
def test_wide_fp32_training_layer_rows(offset):
    rng = np.random.default_rng(1324)
    # An odd row count exercises the inactive row in the final block.
    rows, width = 8193, 640
    shape = (rows, width)
    eps = 1e-5
    scale = rng.uniform(.5, 1.5, size=width).astype('float32')
    bias = rng.normal(size=width).astype('float32')
    residual = rng.normal(size=shape).astype('float32')
    d = rng.normal(size=shape).astype('float32')
    w, b = (jt.array(v).start_grad().sync() for v in (scale, bias))
    r = _device_array(residual, 'float32', offset).start_grad().sync()
    dy = _device_array(d, 'float32', offset).stop_grad().sync()

    def train(x):
        y, total = rms_norm_training._RowTraining(eps, centered=True)(x, w, b, r)
        return y, *jt.grad((y * dy).sum() + .25 * total.sum(), [x, r, w, b])

    # Exercise real graph replay with changing inputs, and check the scalar
    # fallback independently since capture may stage a view in aligned storage.
    arrays = [rng.normal(size=shape).astype('float32') for _ in range(2)]
    for v in arrays:
        v[0] += 1e6  # Keep the anchored FP32 statistics on offset rows.
    inputs = [_device_array(v, 'float32', offset).start_grad().sync() for v in arrays]

    def check(outputs, raw):
        value = (raw + residual).astype('float64')
        c = value - value.mean(-1, keepdims=True)
        inv = 1. / np.sqrt((c*c).mean(-1, keepdims=True) + eps)
        h = c * inv
        g = d.astype('float64') * scale
        dx = inv * (g - g.mean(-1, keepdims=True) - h * (g*h).mean(-1, keepdims=True)) + .25
        for actual, ref in zip(outputs, (h*scale + bias, dx, dx, (d*h).sum(0), d.sum(0, dtype='float64'))):
            assert actual.sync().location() == 'device' and str(actual.dtype) == 'float32'
            np.testing.assert_allclose(actual.numpy(), ref, rtol=5e-5, atol=2e-4)

    check(train(inputs[0]), arrays[0])
    if offset == 0:
        cap = jt.capture_step(train, record=True)
        try:
            for i in range(6):
                outputs = cap(inputs[i % 2])
                jt.sync(outputs, True)
            check(outputs, arrays[1])
            assert cap.refused is None and cap.stats['graph'] > 0, cap._graph_refused
        finally:
            cap.invalidate()


def test_fused_group_rows_graph_with_fresh_inputs():
    rng = np.random.default_rng(1323)
    shape = (4, 128, 64)
    w, b = [jt.array(rng.normal(size=128).astype('float32')).sync() for _ in range(2)]
    dy = jt.array(rng.normal(size=shape).astype('float32')).stop_grad().sync()

    def train(x):
        y = group_norm.training_group_norm(x, 32, w, b, 1e-5)
        return jt.grad((y * dy).sum(), [x, w, b])

    cap = jt.capture_step(train, record=True)
    try:
        for _ in range(6):
            raw = rng.normal(size=shape).astype('float32')
            replayed = cap(jt.array(raw))
            expected = train(jt.array(raw))
            for actual, ref in zip(replayed, expected):
                actual.sync()
                assert actual.location() == 'device'
                np.testing.assert_allclose(actual.numpy(), ref.numpy(), rtol=5e-5, atol=5e-5)
        assert cap.refused is None and cap.stats['graph'] > 0, cap._graph_refused
    finally:
        cap.invalidate()
