"""Regression tests for single-path CUDA pad (3D/4D/5D, FP32/FP16/BF16/FP64/int32/int64, direct-exec)."""

import importlib
import numpy as np
import pytest
import jittor as jt
import jittor.nn as nn


def _cuda_ready():
    return bool(jt.has_cuda)


def test_pad_nd_cuda_legacy_module_retired():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("jittor.backends.cuda.kernels.nn.pad_nd_cuda")


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("ndim", [3, 4, 5])
@pytest.mark.parametrize("mode", ["constant", "replicate", "reflect", "circular"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
def test_pad_single_path_cuda_nd_parity_and_grads(ndim, mode, dtype):
    rng = np.random.default_rng(801 + ndim)
    if ndim == 3:
        shape = (2, 3, 7)
        pad = (2, 3)
    elif ndim == 4:
        shape = (2, 3, 5, 6)
        pad = (1, 2, 2, 1)
    else:
        shape = (2, 3, 4, 5, 6)
        pad = (1, 2, 1, 2, 1, 1)

    ref_dt = "float64" if dtype == "float64" else "float32"
    base_dtype = np.float64 if dtype == "float64" else np.float32
    x_np = rng.standard_normal(shape).astype(base_dtype)
    if dtype == "float64":
        x_np = x_np + 1e-10 * np.arange(x_np.size, dtype=np.float64).reshape(shape)
    val = 1.25 if mode == "constant" else 0.0

    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        xc = jt.array(x_np, dtype=ref_dt)
        yc = nn.pad(xc, pad, mode=mode, value=val)
        ref_y = yc.numpy()
        w_np = rng.standard_normal(ref_y.shape).astype(base_dtype)
        gxc = jt.grad((yc * jt.array(w_np, dtype=ref_dt)).sum(), xc).numpy()

    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        xg = jt.array(x_np, dtype=ref_dt).cast(dtype)
        xg.sync()
        assert xg.dtype == dtype
        with jt.no_grad():
            yg_ng = nn.pad(xg, pad, mode=mode, value=val)
            assert yg_ng._producer_op() == "" and yg_ng.dtype == dtype
        yg = nn.pad(xg, pad, mode=mode, value=val)
        assert yg._producer_op() == "fast_pad4d" and yg.dtype == dtype
        gxg = jt.grad((yg * jt.array(w_np, dtype=ref_dt).cast(dtype)).sum(), xg)
        assert gxg.dtype == dtype

        tol = 3e-2 if dtype == "bfloat16" else (1e-2 if dtype == "float16" else (1e-12 if dtype == "float64" else 1e-5))
        np.testing.assert_allclose(yg.float64().numpy(), ref_y.astype(np.float64), rtol=tol, atol=tol)
        np.testing.assert_allclose(yg_ng.float64().numpy(), yg.float64().numpy(), rtol=0, atol=0)
        np.testing.assert_allclose(gxg.float64().numpy(), gxc.astype(np.float64), rtol=tol * 2, atol=tol * 2)


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("mode", ["constant", "replicate", "reflect", "circular"])
def test_pad_single_path_cuda_integers(dtype, mode):
    rng = np.random.default_rng(820)
    x_np = rng.integers(-100, 100, size=(2, 3, 4, 5, 6), dtype=np.int64 if dtype == "int64" else np.int32)
    pad = (1, 2, 1, 1, 2, 1)
    val = 7 if mode == "constant" else 0
    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        ref = nn.pad(jt.array(x_np, dtype=dtype), pad, mode=mode, value=val).numpy()
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        xg = jt.array(x_np, dtype=dtype)
        xg.sync()
        assert xg.dtype == dtype
        with jt.no_grad():
            yg = nn.pad(xg, pad, mode=mode, value=val)
            assert yg._producer_op() == "" and yg.dtype == dtype
        np.testing.assert_array_equal(yg.numpy(), ref)


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_ready(), reason="requires CUDA")
def test_pad_single_path_cuda_boundaries_noncontig_and_double_bwd():
    rng = np.random.default_rng(830)
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        # 1. Singleton L==1 replicate forward & backward exactness.
        x1_np = rng.standard_normal((2, 3, 1, 1, 1)).astype(np.float32)
        w1_np = rng.standard_normal((2, 3, 4, 5, 6)).astype(np.float32)
        with jt.flag_scope(use_cuda=0):
            x1c = jt.array(x1_np, dtype="float32")
            y1c = nn.pad(x1c, (2, 3, 2, 2, 1, 2), mode="replicate")
            g1c = jt.grad((y1c * jt.array(w1_np, dtype="float32")).sum(), x1c).numpy()
        x1g = jt.array(x1_np, dtype="float32")
        y1g = nn.pad(x1g, (2, 3, 2, 2, 1, 2), mode="replicate")
        g1g = jt.grad((y1g * jt.array(w1_np, dtype="float32")).sum(), x1g).numpy()
        np.testing.assert_allclose(y1g.numpy(), y1c.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g1g, g1c, rtol=1e-5, atol=1e-5)

        # 2. Tall 4D forward & tall 5D backward exceeding grid.y=65535 (H=1048561 => ceil(H/16)=65536).
        xt4 = jt.ones((1, 1, 524280, 17), dtype="float32")
        with jt.no_grad():
            yt4 = nn.pad(xt4, (1, 1, 2, 2), mode="reflect")
        assert yt4.shape == [1, 1, 524284, 19]
        np.testing.assert_allclose(float(yt4[0, 0, -1, -1].item()), 1.0, rtol=0, atol=0)

        xt5 = jt.ones((1, 1, 1, 1048561, 1), dtype="float32")
        yt5 = nn.pad(xt5, (0, 0, 1, 1, 0, 0), mode="replicate")
        gxt5 = jt.grad(yt5.sum(), xt5)
        gxt5.sync()
        np.testing.assert_allclose(float(gxt5[0, 0, 0, 0, 0].item()), 2.0, rtol=0, atol=0)
        np.testing.assert_allclose(float(gxt5[0, 0, 0, -1, 0].item()), 2.0, rtol=0, atol=0)
        np.testing.assert_allclose(float(gxt5[0, 0, 0, 500000, 0].item()), 1.0, rtol=0, atol=0)

        # 3. Wide 3D backward (W=65536, NC=1) and 5D depth > 65535 (NC*D=65540).
        xw3 = jt.ones((1, 1, 65536), dtype="float32")
        yw3 = nn.pad(xw3, (2, 3), mode="replicate")
        gxw3 = jt.grad(yw3.sum(), xw3)
        np.testing.assert_allclose(float(gxw3[0, 0, 0].item()), 3.0, rtol=0, atol=0)
        np.testing.assert_allclose(float(gxw3[0, 0, -1].item()), 4.0, rtol=0, atol=0)
        np.testing.assert_allclose(float(gxw3[0, 0, 32768].item()), 1.0, rtol=0, atol=0)

        xd5 = jt.ones((1, 1, 65540, 2, 2), dtype="float32")
        yd5 = nn.pad(xd5, (1, 1, 1, 1, 1, 1), mode="replicate")
        gxd5 = jt.grad(yd5.sum(), xd5)
        np.testing.assert_allclose(float(gxd5[0, 0, -1, -1, -1].item()), 8.0, rtol=0, atol=0)

        # 4. Non-contiguous input & upstream gradient fallback + double backward on 5D reflect pad.
        xnc = jt.array(rng.standard_normal((2, 3, 4, 6, 5)).astype(np.float32)).transpose(0, 1, 2, 4, 3)
        with jt.no_grad():
            ync = nn.pad(xnc, (1, 1, 1, 1, 1, 1), mode="reflect")
            assert ync._producer_op() == "fast_pad4d"
        dy5 = jt.array(rng.standard_normal((2, 3, 6, 7, 8)).astype(np.float32))
        x5 = jt.array(rng.standard_normal((2, 3, 4, 5, 6)).astype(np.float32))
        y5 = nn.pad(x5, (1, 1, 1, 1, 1, 1), mode="reflect")
        g5 = jt.grad((y5 * dy5).sum(), x5)
        gg_dy5 = jt.grad((g5 * x5).sum(), dy5)
        np.testing.assert_allclose(gg_dy5.numpy(), y5.numpy(), rtol=1e-5, atol=1e-5)
