"""Regression tests for single-path CUDA resize / grid_sample / affine_grid (FP32/FP16/BF16/FP64, NHWC, bicubic, direct-exec)."""

import importlib
import numpy as np
import pytest
import jittor as jt
import jittor.nn as nn
from jittor._runtime.dispatch import backend_op


def _cuda_ready():
    return bool(jt.has_cuda)


def test_legacy_interp_grid_modules_retired_or_trimmed():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("jittor.backends.cuda.kernels.nn.resize_cuda")
    mod = importlib.import_module("jittor.backends.cuda.kernels.nn.grid_sample_cuda")
    assert not hasattr(mod, "_GridSample2dCuda")
    assert not hasattr(mod, "_AffineGrid4dCuda")
    assert hasattr(mod, "try_reduce_sampled_grids")


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
@pytest.mark.parametrize("align_corners", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
def test_resize_single_path_cuda_parity_and_grads(mode, align_corners, dtype):
    if mode == "nearest" and align_corners:
        pytest.skip("align_corners not applicable to nearest")
    rng = np.random.default_rng(901)
    ref_dt = "float64" if dtype == "float64" else "float32"
    base_dt = np.float64 if dtype == "float64" else np.float32
    x_np = rng.standard_normal((2, 4, 7, 9)).astype(base_dt)
    if dtype == "float64":
        x_np = x_np + 1e-10 * np.arange(x_np.size, dtype=np.float64).reshape(x_np.shape)
    out_sz = (14, 18)

    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        xc = jt.array(x_np, dtype=ref_dt)
        yc = nn.resize(xc, out_sz, mode=mode, align_corners=align_corners)
        ref_y = yc.numpy()
        w_np = rng.standard_normal(ref_y.shape).astype(base_dt)
        gxc = jt.grad((yc * jt.array(w_np, dtype=ref_dt)).sum(), xc).numpy()

    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        xg = jt.array(x_np, dtype=ref_dt).cast(dtype)
        xg.sync()
        assert xg.dtype == dtype
        with jt.no_grad():
            yg_ng = nn.resize(xg, out_sz, mode=mode, align_corners=align_corners)
            assert yg_ng._producer_op() == "" and yg_ng.dtype == dtype
        yg = nn.resize(xg, out_sz, mode=mode, align_corners=align_corners)
        assert yg._producer_op() == "fast_resize" and yg.dtype == dtype
        gxg = jt.grad((yg * jt.array(w_np, dtype=ref_dt).cast(dtype)).sum(), xg)
        assert gxg.dtype == dtype

        tol = 3e-2 if dtype == "bfloat16" else (1e-2 if dtype == "float16" else (1e-12 if dtype == "float64" else 1e-5))
        np.testing.assert_allclose(yg.float64().numpy(), ref_y.astype(np.float64), rtol=tol, atol=tol)
        np.testing.assert_allclose(yg_ng.float64().numpy(), yg.float64().numpy(), rtol=0, atol=0)
        np.testing.assert_allclose(gxg.float64().numpy(), gxc.astype(np.float64), rtol=tol * 2, atol=tol * 2)


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("out_sz", [(14, 18), (4, 5)])
@pytest.mark.parametrize("align_corners", [False, True])
def test_resize_bicubic_and_tall_single_path_cuda(out_sz, align_corners):
    rng = np.random.default_rng(910)
    x_np = rng.standard_normal((2, 8, 7, 9)).astype(np.float32)

    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        ref_bic = nn.resize(jt.array(x_np, dtype="float32"), out_sz, mode="bicubic", align_corners=align_corners).numpy()

    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        xg = jt.array(x_np, dtype="float32")
        xg.sync()
        with jt.no_grad():
            y_bic = nn.resize(xg, out_sz, mode="bicubic", align_corners=align_corners)
            assert y_bic._producer_op() == ""
            np.testing.assert_allclose(y_bic.numpy(), ref_bic, rtol=1e-4, atol=1e-4)

    if out_sz == (14, 18) and not align_corners:
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
            xt = jt.ones((1, 1, 16, 17), dtype="float32")
            xt.sync()
            with jt.no_grad():
                yt = nn.resize(xt, (524288, 17), mode="bicubic", align_corners=False)
            assert yt.shape == [1, 1, 524288, 17]
            np.testing.assert_allclose(float(yt[0, 0, -1, -1].item()), 1.0, rtol=1e-4, atol=1e-4)
        # Exact-2x bicubic fast path (even W) + general bicubic fallback (singleton, downsample)
        for in_hw, out_hw in [
            ((32, 32), (64, 64)),
            ((1, 2), (2, 4)),
            ((2, 2), (4, 4)),
            ((1, 1), (9, 33)),
            ((8, 96), (8, 16)),
            ((64, 16), (12, 16)),
            ((64, 96), (12, 16)),
        ]:
            xm_np = rng.standard_normal((2, 4, in_hw[0], in_hw[1])).astype(np.float32)
            with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
                ref_m = nn.resize(jt.array(xm_np, dtype="float32"), out_hw, mode="bicubic", align_corners=False).numpy()
            with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
                xm = jt.array(xm_np, dtype="float32")
                xm.sync()
                with jt.no_grad():
                    ym = nn.resize(xm, out_hw, mode="bicubic", align_corners=False)
                np.testing.assert_allclose(ym.numpy(), ref_m, rtol=1e-4, atol=1e-4)
        # Capped grid.z (NC=65536 > 65535) channel-stride coverage for both fallback (1x1) and 2x fast path (1x2->2x4)
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
            vals = np.arange(65536, dtype=np.float32).reshape(1, 65536, 1, 1)
            xz = jt.array(vals, dtype="float32")
            xz.sync()
            with jt.no_grad():
                yz = backend_op("resize")(xz, 1, 1, 5, False, False)
            assert yz is not None and yz.shape == [1, 65536, 1, 1]
            np.testing.assert_allclose(yz.numpy(), vals, rtol=1e-5, atol=1e-5)

            vals2 = np.repeat(vals, 2, axis=3)
            xz2 = jt.array(vals2, dtype="float32")
            xz2.sync()
            with jt.no_grad():
                yz2 = backend_op("resize")(xz2, 2, 4, 5, False, False)
            assert yz2 is not None and yz2.shape == [1, 65536, 2, 4]
            np.testing.assert_allclose(yz2.numpy(), np.broadcast_to(vals, (1, 65536, 2, 4)), rtol=1e-4, atol=1e-4)


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
@pytest.mark.parametrize("channels", [1, 2, 3, 4, 5, 6, 7, 8])
def test_resize_nhwc_vector_and_scalar_matrix(dtype, channels):
    rng = np.random.default_rng(915 + channels)
    ref_dt = "float64" if dtype == "float64" else "float32"
    np_dt = np.float64 if dtype == "float64" else np.float32
    x_nhwc = rng.standard_normal((2, 7, 9, channels)).astype(np_dt)
    x_nchw = np.ascontiguousarray(x_nhwc.transpose(0, 3, 1, 2))
    rs = backend_op("resize")
    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        ref_bil = nn.resize(jt.array(x_nchw, dtype=ref_dt), (11, 13), mode="bilinear").numpy()
        ref_n2x = nn.resize(jt.array(x_nchw, dtype=ref_dt), (14, 18), mode="nearest").numpy()
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        buf = jt.array(x_nhwc, dtype=ref_dt).cast(dtype)
        buf.sync()
        with jt.no_grad():
            y_bil_nhwc = rs(buf, 11, 13, 3, False, False)
            y_n2x_nhwc = rs(buf, 14, 18, 4, False, False)
            assert y_bil_nhwc._producer_op() == "" and y_bil_nhwc.shape == [2, 11, 13, channels]
            assert y_n2x_nhwc._producer_op() == "" and y_n2x_nhwc.shape == [2, 14, 18, channels]
            tol = 3e-2 if dtype == "bfloat16" else (1e-2 if dtype == "float16" else (1e-12 if dtype == "float64" else 1e-5))
            np.testing.assert_allclose(y_bil_nhwc.float64().numpy().transpose(0, 3, 1, 2), ref_bil.astype(np.float64), rtol=tol, atol=tol)
            np.testing.assert_allclose(y_n2x_nhwc.float64().numpy().transpose(0, 3, 1, 2), ref_n2x.astype(np.float64), rtol=tol, atol=tol)

            x_cl = buf.transpose(0, 3, 1, 2)
            y_bil_fe = nn.resize(x_cl, (11, 13), mode="bilinear")
            y_n2x_fe = nn.resize(x_cl, (14, 18), mode="nearest")
            np.testing.assert_allclose(y_bil_fe.float64().numpy(), ref_bil.astype(np.float64), rtol=tol, atol=tol)
            np.testing.assert_allclose(y_n2x_fe.float64().numpy(), ref_n2x.astype(np.float64), rtol=tol, atol=tol)


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection"])
def test_grid_sample_and_affine_grid_single_path_cuda(dtype, mode, padding_mode):
    rng = np.random.default_rng(920)
    ref_dt = "float64" if dtype == "float64" else "float32"
    base_dt = np.float64 if dtype == "float64" else np.float32
    x_np = rng.standard_normal((2, 4, 6, 7)).astype(base_dt)
    if dtype == "float64":
        x_np = x_np + 1e-10 * np.arange(x_np.size, dtype=np.float64).reshape(x_np.shape)
    theta_np = np.array([
        [[0.9, -0.1, 0.05], [0.1, 0.85, -0.05]],
        [[1.05, 0.05, -0.08], [-0.04, 0.95, 0.06]],
    ], dtype=base_dt)
    out_shape = (2, 4, 5, 10)

    # For FP16/BF16, evaluate CPU grid_sample reference on quantized inputs & quantized affine_grid
    # output so half-precision coordinate rounding does not cross nearest/bilinear piecewise kinks
    # relative to an unquantized FP32 grid, while still verifying affine_grid fwd & bwd independently.
    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        tc = jt.array(theta_np, dtype=ref_dt)
        gc = nn.affine_grid(tc, out_shape, align_corners=False)
        ref_g = gc.numpy()
        w_np = rng.standard_normal(out_shape).astype(base_dt)
        dg_np = rng.standard_normal(ref_g.shape).astype(base_dt)
        ref_gt_ag = jt.grad((gc * jt.array(dg_np, dtype=ref_dt)).sum(), tc).numpy()
        if dtype in ("float16", "bfloat16"):
            xc = jt.array(x_np, dtype=ref_dt).cast(dtype).cast(ref_dt)
            tc_q = tc.cast(dtype).cast(ref_dt)
            gc_ref = nn.affine_grid(tc_q, out_shape, align_corners=False).cast(dtype).cast(ref_dt)
            yc = nn.grid_sample(xc, gc_ref, mode=mode, padding_mode=padding_mode, align_corners=False)
            ref_y = yc.numpy()
            w_q = jt.array(w_np, dtype=ref_dt).cast(dtype).cast(ref_dt)
            loss_c = (yc * w_q).sum()
            if mode == "bilinear":
                gxc, ggc = jt.grad(loss_c, [xc, gc_ref])
                ref_gx = gxc.numpy()
                ref_gg = ggc.numpy()
                ref_gt = None
            else:
                ref_gx = jt.grad(loss_c, xc).numpy()
                ref_gg = None
                ref_gt = None
        else:
            xc = jt.array(x_np, dtype=ref_dt)
            yc = nn.grid_sample(xc, gc, mode=mode, padding_mode=padding_mode, align_corners=False)
            ref_y = yc.numpy()
            loss_c = (yc * jt.array(w_np, dtype=ref_dt)).sum()
            gxc, gtc = jt.grad(loss_c, [xc, tc])
            ref_gx, ref_gt = gxc.numpy(), gtc.numpy()
            ref_gg = None

    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        tg = jt.array(theta_np, dtype=ref_dt).cast(dtype)
        xg = jt.array(x_np, dtype=ref_dt).cast(dtype)
        tg.sync()
        xg.sync()
        with jt.no_grad():
            gg_ng = nn.affine_grid(tg, out_shape, align_corners=False)
            assert gg_ng._producer_op() == "" and gg_ng.dtype == dtype
            yg_ng = nn.grid_sample(xg, gg_ng, mode=mode, padding_mode=padding_mode, align_corners=False)
            assert yg_ng._producer_op() == "" and yg_ng.dtype == dtype

        gg = nn.affine_grid(tg, out_shape, align_corners=False)
        assert gg._producer_op() == "fast_affine_grid" and gg.dtype == dtype
        gtg_ag = jt.grad((gg * jt.array(dg_np, dtype=ref_dt).cast(dtype)).sum(), tg)
        yg = nn.grid_sample(xg, gg, mode=mode, padding_mode=padding_mode, align_corners=False)
        assert yg._producer_op() == "fast_grid_sample" and yg.dtype == dtype
        loss_g = (yg * jt.array(w_np, dtype=ref_dt).cast(dtype)).sum()

        tol = 4e-2 if dtype == "bfloat16" else (1.5e-2 if dtype == "float16" else (1e-12 if dtype == "float64" else 1e-4))
        np.testing.assert_allclose(gg.float64().numpy(), ref_g.astype(np.float64), rtol=tol, atol=tol)
        np.testing.assert_allclose(gtg_ag.float64().numpy(), ref_gt_ag.astype(np.float64), rtol=tol * 3, atol=tol * 3)
        np.testing.assert_allclose(yg.float64().numpy(), ref_y.astype(np.float64), rtol=tol, atol=tol)
        np.testing.assert_allclose(yg_ng.float64().numpy(), yg.float64().numpy(), rtol=0, atol=0)
        if dtype in ("float16", "bfloat16"):
            if mode == "bilinear":
                gxg, ggg = jt.grad(loss_g, [xg, gg])
                np.testing.assert_allclose(gxg.float64().numpy(), ref_gx.astype(np.float64), rtol=tol * 3, atol=tol * 3)
                np.testing.assert_allclose(ggg.float64().numpy(), ref_gg.astype(np.float64), rtol=tol * 3, atol=tol * 3)
            else:
                gxg = jt.grad(loss_g, xg)
                np.testing.assert_allclose(gxg.float64().numpy(), ref_gx.astype(np.float64), rtol=tol * 3, atol=tol * 3)
        else:
            gxg, gtg = jt.grad(loss_g, [xg, tg])
            np.testing.assert_allclose(gxg.float64().numpy(), ref_gx.astype(np.float64), rtol=tol * 3, atol=tol * 3)
            if mode == "bilinear":
                np.testing.assert_allclose(gtg.float64().numpy(), ref_gt.astype(np.float64), rtol=tol * 3, atol=tol * 3)


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_ready(), reason="requires CUDA")
def test_grid_sample_high_channels_capture_bilinear_and_validation():
    rng = np.random.default_rng(930)
    gs = backend_op("grid_sample")
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        x_hi = jt.ones((1, 524281, 1, 1), dtype="float32")
        g_hi = jt.zeros((1, 1, 1, 2), dtype="float32")
        x_hi.sync()
        g_hi.sync()
        with jt.no_grad():
            y_hi = gs(x_hi, g_hi, 0, 0, False)
            assert y_hi._producer_op() == ""
            np.testing.assert_allclose(float(y_hi[0, 524280, 0, 0].item()), 1.0, rtol=0, atol=0)

        x_np = rng.standard_normal((2, 8, 6, 7)).astype(np.float32)
        g_np = rng.uniform(-0.9, 0.9, (2, 5, 6, 2)).astype(np.float32)
        with jt.flag_scope(use_cuda=0):
            ref = nn.grid_sample(jt.array(x_np), jt.array(g_np), mode="bilinear", padding_mode="zeros", align_corners=False).numpy()
        with jt.no_grad():
            y_cap = nn.grid_sample(jt.array(x_np), jt.array(g_np), mode="bilinear", padding_mode="zeros", align_corners=False)
            np.testing.assert_allclose(y_cap.numpy(), ref, rtol=1e-4, atol=1e-4)

        x_sm = jt.ones((1, 2, 4, 4), dtype="float32")
        g_sm = jt.zeros((1, 2, 2, 2), dtype="float32")
        assert gs(x_sm, g_sm, 99, 0, False) is None
        assert gs(x_sm, g_sm, 0, 99, False) is None
