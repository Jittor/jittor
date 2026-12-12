"""Regression coverage for packed GroupNorm and resampling on real ROCm."""

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import batch_norm, group_norm, resize

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


@pytest.mark.parametrize('spatial,cpg,offset', [(2048, 8, 0), (3072, 8, 0),
                                                (4096, 8, 0), (2048, 8, 1)])
@pytest.mark.parametrize('silu', [False, True])
def test_dense_group_cached_rows(spatial, cpg, offset, silu):
    rng = np.random.default_rng(251)
    groups, batch = 17, 8
    shape = (batch, groups * cpg, 1, spatial)
    raw = rng.normal(size=shape).astype(np.float16)
    rows = raw.reshape(batch * groups, -1)
    rows[0] = 1000 + np.round(rows[0])
    rows[1] = 3
    rows[2, 0] = np.nan
    rows[3, 0] = np.inf
    rows[4, 0] = -65504
    w = rng.uniform(.4, 1.6, shape[1]).astype(np.float16)
    b = rng.uniform(-.5, .5, shape[1]).astype(np.float16)
    wide = rows.astype(np.float64)
    with np.errstate(invalid='ignore'):
        centered = wide - wide.mean(-1, keepdims=True)
        ref = centered / np.sqrt((centered**2).mean(-1, keepdims=True) + 1e-5)
    ref = (ref.reshape(shape) * w.reshape(1, -1, 1, 1)
           + b.reshape(1, -1, 1, 1)).astype(np.float16)
    if silu:
        with np.errstate(invalid='ignore', over='ignore'):
            wide_ref = ref.astype(np.float32)
            ref = (wide_ref / (1 + np.exp(-wide_ref))).astype(np.float16)
    with jt.no_grad():
        x = jt.array(np.pad(raw.ravel(), (offset, 0)).astype(np.float32)).float16().sync()
        x = (x[offset:] if offset else x).reshape(shape)
        weight, bias = (jt.array(v.astype(np.float32)).float16() for v in (w, b))
        assert group_norm.supports_dense(x, groups, weight, bias)
        y = jt.nn.group_norm(x, groups, weight, bias)
        if silu:
            y = jt.nn.silu(y)
        y.sync()
        assert y.location() == 'device' and y.dtype == x.dtype
        np.testing.assert_allclose(y.float32().numpy(), ref, atol=3e-4, rtol=2e-3, equal_nan=True)


@pytest.mark.parametrize('cpg,spatial,offset', [(4, 1024, 0), (8, 1024, 0),
                                                (4, 4096, 0), (16, 256, 0),
                                                (4, 1024, 1), (6, 768, 0),
                                                (4, 256, 0), (8, 256, 0),
                                                (16, 64, 0), (32, 256, 0),
                                                (32, 256, 1)])
def test_cached_training_group_gradients(cpg, spatial, offset):
    rng = np.random.default_rng(253)
    batch, groups = 8, 16
    shape = (batch, cpg * groups, 1, spatial)
    raw = rng.normal(size=shape).astype(np.float32)
    rows = raw.reshape(batch * groups, -1)
    rows[0] += 10000
    rows[1] = 3
    rows[2, 0] = 1000
    seed = rng.normal(size=shape).astype(np.float32)
    w, b = [rng.normal(size=shape[1]).astype(np.float32) for _ in range(2)]
    centered = rows.astype(np.float64) - rows.astype(np.float64).mean(-1, keepdims=True)
    inv = 1 / np.sqrt((centered**2).mean(-1, keepdims=True) + 1e-5)
    h = (centered * inv).reshape(shape)
    affine = (1, shape[1], 1, 1)
    g = (seed * w.reshape(affine)).reshape(rows.shape).astype(np.float64)
    hr = h.reshape(rows.shape)
    dx = inv * (g - g.mean(-1, keepdims=True) - hr * (g * hr).mean(-1, keepdims=True))
    expected = (h * w.reshape(affine) + b.reshape(affine), dx.reshape(shape),
                (seed * h).sum((0, 2, 3)), seed.sum((0, 2, 3), dtype=np.float64))
    x = jt.array(np.pad(raw.ravel(), (offset, 0)))[offset:].reshape(shape).start_grad()
    weight, bias = jt.array(w), jt.array(b)
    y = group_norm.training_group_norm(x, groups, weight, bias, 1e-5)
    grads = jt.grad((y * jt.array(seed).stop_grad()).sum(), [x, weight, bias])
    for value, ref in zip((y, *grads), expected):
        value.sync()
        assert value.location() == 'device'
        np.testing.assert_allclose(value.numpy(), ref, atol=4e-4, rtol=8e-5)


def test_tiled_batch_norm_training_statistics_and_gradients():
    rng = np.random.default_rng(254)
    shape = (32, 7, 1, 8200)
    raw = rng.normal(size=shape).astype(np.float32)
    raw[:, 0] += 1000
    raw[:, 1] = 3
    raw[0, 2, 0, 0] = 70
    seed = rng.normal(size=shape).astype(np.float32)
    w, b = [rng.normal(size=shape[1]).astype(np.float32) for _ in range(2)]
    axes = (0, 2, 3)
    affine = (1, shape[1], 1, 1)
    mean = raw.astype(np.float64).mean(axes, keepdims=True)
    centered = raw - mean
    variance = (centered**2).mean(axes, keepdims=True)
    inv = 1 / np.sqrt(variance + 1e-5)
    h = centered * inv
    g = seed.astype(np.float64)
    dx = w.reshape(affine) * inv * (g - g.mean(axes, keepdims=True) - h * (g*h).mean(axes, keepdims=True))
    x, weight, bias = jt.array(raw), jt.array(w), jt.array(b)
    assert batch_norm._use_tiled(x, 1e-5)
    running_mean, running_var = jt.zeros(shape[1]).stop_grad(), jt.ones(shape[1]).stop_grad()
    y = jt.nn.batch_norm(x, running_mean, running_var, weight, bias, training=True, momentum=1.)
    grads = jt.grad((y * jt.array(seed).stop_grad()).sum(), [x, weight, bias])
    expected = (h * w.reshape(affine) + b.reshape(affine), dx, (g*h).sum(axes), g.sum(axes))
    for value, ref in zip((y, *grads), expected):
        value.sync()
        assert value.location() == 'device'
        np.testing.assert_allclose(value.numpy(), ref, atol=3e-3, rtol=3e-4)
    np.testing.assert_allclose(running_mean.numpy(), mean.reshape(-1), atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(running_var.numpy(), raw.astype(np.float64).var(axes, ddof=1), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32'])
def test_resize_non_power_of_two_coordinates(dtype):
    rng = np.random.default_rng(252)
    with jt.no_grad():
        x = jt.array(rng.normal(size=(2, 5, 17, 23)).astype(np.float32)).cast(dtype)
        raw = x.float32().numpy()
        H, W = 31, 39
        y = resize.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
        yy = np.maximum((np.arange(H, dtype=np.float32) + .5) * (17 / H) - .5, 0)
        xx = np.maximum((np.arange(W, dtype=np.float32) + .5) * (23 / W) - .5, 0)
        i, j = yy.astype(int), xx.astype(int)
        ty, tx = (yy-i)[:, None], (xx-j)[None, :]
        a = raw[:, :, i[:, None], j[None, :]]
        b = raw[:, :, i[:, None], np.minimum(j+1, 22)[None, :]]
        c = raw[:, :, np.minimum(i+1, 16)[:, None], j[None, :]]
        d = raw[:, :, np.minimum(i+1, 16)[:, None], np.minimum(j+1, 22)[None, :]]
        ref = (a*(1-tx)+b*tx)*(1-ty)+(c*(1-tx)+d*tx)*ty
        y.sync()
        assert y.location() == 'device' and y.dtype == x.dtype
        tol = 4e-3 if dtype == 'bfloat16' else 5e-4 if dtype == 'float16' else 3e-6
        np.testing.assert_allclose(y.float32().numpy(), ref, atol=tol, rtol=tol)


@pytest.mark.parametrize('kind', ['dense', 'wide', 'generic'])
def test_group_norm_activation_offer_checks_operand_stamps_and_flags(kind):
    from jittor.backends.rocm.kernels import normalization

    rng = np.random.default_rng(255)
    if kind == 'dense':
        groups, shape, dtype = 32, (5, 32 * 4, 1, 4096), 'float16'
        provider = group_norm.dense_group_norm
    elif kind == 'wide':
        groups, shape, dtype = 4, (2, 4 * 4, 1, 4096), 'float16'
        provider = group_norm.wide_group_norm
    else:
        groups, shape, dtype = 4, (2, 8, 4, 8), 'float32'
        provider = normalization.group_norm

    raw = rng.normal(size=shape).astype(np.float32)
    with jt.no_grad():
        x = jt.array(raw).cast(dtype)
        w = jt.ones((shape[1],)).cast(dtype)
        b0 = jt.zeros((shape[1],)).cast(dtype)
        expected = jt.nn.silu(provider(x, groups, w, b0, 1e-5)).float32().numpy().copy()

        # Mutate bias via assign while y is still unexecuted: silu(y) must evaluate pre-mutation y.
        b_mut = b0.clone()
        y = provider(x, groups, w, b_mut, 1e-5)
        assert y is not None and not y.is_finished
        b_mut.assign(jt.full((shape[1],), 5.0).cast(dtype))
        assert not y.is_finished
        z = jt.nn.silu(y)
        z.sync()
        assert z.location() == 'device'
        np.testing.assert_allclose(z.float32().numpy(), expected, atol=3e-4, rtol=2e-3)

        # Enabling amp_reg or operand requires_grad before silu must decline the offer.
        y_amp = provider(x, groups, w, b0, 1e-5)
        with jt.flag_scope(amp_reg=2):
            assert y_amp.__dict__['_fuse_activation'][1]('silu') is None

        w_grad = w.clone()
        y_grad = provider(x, groups, w_grad, b0, 1e-5)
        w_grad.start_grad()
    with jt.enable_grad():
        assert y_grad.__dict__['_fuse_activation'][1]('silu') is None


def test_batch_norm_numel_bound_and_statistics_provider_decline_fallback():
    from jittor._runtime.dispatch import override_kernel

    with jt.no_grad():
        w = jt.ones((2,), dtype='float32')
        b = jt.zeros((2,), dtype='float32')
        huge = jt.zeros((65536, 2, 128, 128), dtype='float16')
        assert huge.numel() > 2147483647
        assert not batch_norm.supported(huge, w, b, 1e-5)

    x = jt.array(np.random.default_rng(256).normal(size=(4, 3, 8, 8)).astype(np.float32))
    w3 = jt.ones((3,), dtype='float32')
    b3 = jt.zeros((3,), dtype='float32')
    rm = jt.zeros((3,), dtype='float32').stop_grad()
    rv = jt.ones((3,), dtype='float32').stop_grad()
    calls = []

    def declining_provider(*args, **kwargs):
        calls.append(True)
        return None

    with override_kernel('nn.batch_norm.training.statistics', 'rocm', declining_provider,
                         supports=lambda *a, **k: True):
        out = jt.nn.batch_norm(x, rm, rv, w3, b3, training=True)
        out.sync()
    assert calls and out.location() == 'device' and tuple(out.shape) == (4, 3, 8, 8)
