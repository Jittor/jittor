"""Native-mode regressions for #18398 (prod/cumprod zero gradients and CUDA pending cumprod)."""

from contextlib import nullcontext
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


def _devices():
    devs = ["cpu"]
    if jt.has_cuda:
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("device", _devices())
def test_18398_native_prod_and_cumprod_zero_grad(device):
    ctx = jt.flag_scope(use_cuda=1 if device == "cuda" else 0)
    guard = forbid_backend_fallbacks() if device == "cuda" else nullcontext()
    with ctx, guard:
        xp = jt.array([2.0, 0.0, -3.0], dtype="float64")
        if device == "cuda":
            xp = xp.cuda()
        xp.start_grad()
        gp = jt.grad(jt.prod(xp, 0), xp)
        gp.sync()
        assert gp.location() == ("device" if device == "cuda" else "cpu")
        np.testing.assert_allclose(gp.numpy(), [0.0, -6.0, 0.0], rtol=1e-12, atol=1e-12)

        xc = jt.array([2.0, 0.0, -3.0], dtype="float64")
        if device == "cuda":
            xc = xc.cuda()
        xc.start_grad()
        gc = jt.grad(jt.cumprod(xc, 0).sum(), xc)
        gc.sync()
        assert gc.location() == ("device" if device == "cuda" else "cpu")
        np.testing.assert_allclose(gc.numpy(), [1.0, -4.0, 0.0], rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_18398_native_cuda_pending_cumprod_no_weakref_error():
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array([2.0, 3.0, 4.0], dtype="float32").cuda()
        y = jt.cumprod(x, 0)
        y.sync()
        assert y.location() == "device"
        np.testing.assert_allclose(y.numpy(), [2.0, 6.0, 24.0])

        with jt.no_grad():
            x2 = jt.array([2.0, 3.0, 4.0], dtype="float32").cuda()
            y2 = jt.cumprod(x2, 0)
            y2.sync()
            assert y2.location() == "device"
            np.testing.assert_allclose(y2.numpy(), [2.0, 6.0, 24.0])
