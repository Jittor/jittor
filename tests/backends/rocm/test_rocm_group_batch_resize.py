"""Regression coverage for packed GroupNorm and resampling on real ROCm."""

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import group_norm, resize

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


@pytest.mark.parametrize('spatial,cpg,offset', [(2048, 8, 0), (3072, 8, 0),
                                                (4096, 8, 0), (2048, 8, 1)])
def test_dense_group_cached_rows(spatial, cpg, offset):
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
    with jt.no_grad():
        x = jt.array(np.pad(raw.ravel(), (offset, 0)).astype(np.float32)).float16().sync()
        x = (x[offset:] if offset else x).reshape(shape)
        weight, bias = (jt.array(v.astype(np.float32)).float16() for v in (w, b))
        assert group_norm.supports_dense(x, groups, weight, bias)
        y = jt.nn.group_norm(x, groups, weight, bias)
        y.sync()
        assert y.location() == 'device' and y.dtype == x.dtype
        np.testing.assert_allclose(y.float32().numpy(), ref, atol=3e-4, rtol=2e-3, equal_nan=True)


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
