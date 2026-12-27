"""Regression tests for single-path CUDA pooling (1D/2D/3D, FP32/FP16/BF16/FP64, NHWC, direct-exec)."""

import importlib
import numpy as np
import pytest
import jittor as jt
import jittor.nn as nn
from jittor._runtime.dispatch import backend_op


def _pool_cuda_ready():
    return bool(jt.has_cuda)


def _cpu_avg_pool1d_ref(x_np, k, s, p, ceil_mode, count_include_pad, dtype):
    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        x = jt.array(x_np, dtype=dtype)
        y = nn.AvgPool1d(k, stride=s, padding=p, ceil_mode=ceil_mode, count_include_pad=count_include_pad)(x)
        return y.numpy()


def _cpu_max_pool1d_ref(x_np, k, s, p, ceil_mode, return_indices, dtype):
    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        x = jt.array(x_np, dtype=dtype)
        res = nn.MaxPool1d(k, stride=s, padding=p, ceil_mode=ceil_mode, return_indices=return_indices)(x)
        if return_indices:
            return res[0].numpy(), res[1].numpy()
        return res.numpy()


def test_avg_pool_cuda_legacy_module_retired():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("jittor.backends.cuda.kernels.pooling.avg_pool_cuda")


@pytest.mark.cuda
@pytest.mark.skipif(not _pool_cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
@pytest.mark.parametrize("ceil_mode", [False, True])
@pytest.mark.parametrize("count_include_pad", [True, False])
def test_avg_pool1d_single_path_cuda_parity_and_grads(dtype, ceil_mode, count_include_pad):
    rng = np.random.default_rng(701)
    ref_dt = "float64" if dtype == "float64" else "float32"
    np_dt = np.float64 if dtype == "float64" else np.float32
    x_np = rng.standard_normal((3, 5, 19)).astype(np_dt)
    if dtype == "float64":
        x_np = x_np + 1e-9 * np.arange(x_np.size, dtype=np.float64).reshape(x_np.shape)
    ref_y = _cpu_avg_pool1d_ref(x_np, 3, 2, 1, ceil_mode, count_include_pad, ref_dt)
    w_np = rng.standard_normal(ref_y.shape).astype(np_dt)

    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        xc = jt.array(x_np, dtype=ref_dt)
        yc = nn.AvgPool1d(3, stride=2, padding=1, ceil_mode=ceil_mode, count_include_pad=count_include_pad)(xc)
        wc = jt.array(w_np, dtype=ref_dt)
        gxc = jt.grad((yc * wc).sum(), xc).numpy()

    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        xg = jt.array(x_np, dtype=ref_dt).cast(dtype)
        xg.sync()
        assert xg.dtype == dtype
        op = nn.AvgPool1d(3, stride=2, padding=1, ceil_mode=ceil_mode, count_include_pad=count_include_pad)
        with jt.no_grad():
            yg_ng = op(xg)
            assert yg_ng._producer_op() == ""
            assert yg_ng.dtype == dtype
        yg = op(xg)
        assert yg._producer_op() == "fast_avg_pool"
        assert yg.dtype == dtype
        wg = jt.array(w_np, dtype=ref_dt).cast(dtype)
        gxg = jt.grad((yg * wg).sum(), xg)
        assert gxg.dtype == dtype

        tol = 2e-2 if dtype == "bfloat16" else (5e-3 if dtype == "float16" else (1e-12 if dtype == "float64" else 1e-5))
        np.testing.assert_allclose(yg.float64().numpy(), ref_y.astype(np.float64), rtol=tol, atol=tol)
        np.testing.assert_allclose(yg_ng.float64().numpy(), yg.float64().numpy(), rtol=0, atol=0)
        np.testing.assert_allclose(gxg.float64().numpy(), gxc.astype(np.float64), rtol=tol * 2, atol=tol * 2)


@pytest.mark.cuda
@pytest.mark.skipif(not _pool_cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
@pytest.mark.parametrize("out_len", [1, 7, 19])
def test_adaptive_avg_pool1d_single_path_cuda_parity_and_grads(dtype, out_len):
    rng = np.random.default_rng(702)
    ref_dt = "float64" if dtype == "float64" else "float32"
    np_dt = np.float64 if dtype == "float64" else np.float32
    x_np = rng.standard_normal((2, 4, 17)).astype(np_dt)
    if dtype == "float64":
        x_np = x_np + 1e-10 * np.arange(x_np.size, dtype=np.float64).reshape(x_np.shape)

    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        xc = jt.array(x_np, dtype=ref_dt)
        yc = nn.AdaptiveAvgPool1d(out_len)(xc)
        w_np = rng.standard_normal(yc.shape).astype(np_dt)
        gxc = jt.grad((yc * jt.array(w_np, dtype=ref_dt)).sum(), xc).numpy()
        ref_y = yc.numpy()

    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        xg = jt.array(x_np, dtype=ref_dt).cast(dtype)
        xg.sync()
        op = nn.AdaptiveAvgPool1d(out_len)
        with jt.no_grad():
            yg_ng = op(xg)
            assert yg_ng._producer_op() == ""
        yg = op(xg)
        assert yg._producer_op() == "fast_avg_pool"
        gxg = jt.grad((yg * jt.array(w_np, dtype=ref_dt).cast(dtype)).sum(), xg)
        assert yg.dtype == dtype and gxg.dtype == dtype

        tol = 2e-2 if dtype == "bfloat16" else (5e-3 if dtype == "float16" else (1e-12 if dtype == "float64" else 1e-5))
        np.testing.assert_allclose(yg.float64().numpy(), ref_y.astype(np.float64), rtol=tol, atol=tol)
        np.testing.assert_allclose(yg_ng.float64().numpy(), yg.float64().numpy(), rtol=0, atol=0)
        np.testing.assert_allclose(gxg.float64().numpy(), gxc.astype(np.float64), rtol=tol * 2, atol=tol * 2)


@pytest.mark.cuda
@pytest.mark.skipif(not _pool_cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
@pytest.mark.parametrize("return_indices", [False, True])
def test_max_pool1d_single_path_cuda_parity_and_grads(dtype, return_indices):
    rng = np.random.default_rng(703)
    ref_dt = "float64" if dtype == "float64" else "float32"
    if dtype == "float64":
        arr = 1.0 + np.arange(2 * 4 * 15, dtype=np.float64).reshape(2, 4, 15) * 1e-10
    else:
        arr = (np.arange(2 * 4 * 15, dtype=np.float32).reshape(2, 4, 15) * 0.125 - 7.0)
    for n in range(2):
        for c in range(4):
            rng.shuffle(arr[n, c])
    x_np = arr

    ref = _cpu_max_pool1d_ref(x_np, 3, 2, 1, True, return_indices, ref_dt)
    ref_y = ref[0] if return_indices else ref
    w_np = rng.standard_normal(ref_y.shape).astype(np.float64 if dtype == "float64" else np.float32)

    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        xc = jt.array(x_np, dtype=ref_dt)
        yc = nn.MaxPool1d(3, stride=2, padding=1, ceil_mode=True, return_indices=False)(xc)
        gxc = jt.grad((yc * jt.array(w_np, dtype=ref_dt)).sum(), xc).numpy()

    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        xg = jt.array(x_np, dtype=ref_dt).cast(dtype)
        xg.sync()
        op = nn.MaxPool1d(3, stride=2, padding=1, ceil_mode=True, return_indices=return_indices)
        with jt.no_grad():
            res_ng = op(xg)
        res = op(xg)
        yg = res[0] if return_indices else res
        yg_ng = res_ng[0] if return_indices else res_ng
        assert yg_ng._producer_op() == ""
        assert yg._producer_op() == "fast_max_pool"
        gxg = jt.grad((yg * jt.array(w_np, dtype=ref_dt).cast(dtype)).sum(), xg)
        assert yg.dtype == dtype and gxg.dtype == dtype

        tol = 3e-2 if dtype == "bfloat16" else (1e-2 if dtype == "float16" else (1e-12 if dtype == "float64" else 1e-5))
        np.testing.assert_allclose(yg.float64().numpy(), ref_y.astype(np.float64), rtol=tol, atol=tol)
        np.testing.assert_allclose(yg_ng.float64().numpy(), yg.float64().numpy(), rtol=0, atol=0)
        if return_indices:
            np.testing.assert_array_equal(res[1].numpy(), ref[1])
            np.testing.assert_array_equal(res_ng[1].numpy(), ref[1])
            assert res_ng[1].is_stop_grad()
        np.testing.assert_allclose(gxg.float64().numpy(), gxc.astype(np.float64), rtol=tol * 2, atol=tol * 2)


@pytest.mark.cuda
@pytest.mark.skipif(not _pool_cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["avg2d", "avg3d", "aap2d", "max2d", "max3d"])
def test_pooling_float64_cuda_forward_and_backward(kind):
    rng = np.random.default_rng(710)
    shape = (2, 3, 6, 7, 8) if "3d" in kind else (2, 3, 9, 11)
    if kind.startswith("max"):
        arr = (1.0 + np.arange(int(np.prod(shape)), dtype=np.float64) * 1e-10).reshape(shape)
        rng.shuffle(arr.reshape(-1))
    else:
        arr = rng.standard_normal(shape).astype(np.float64) + 1e-10 * np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape)

    def _run(x):
        if kind == "avg2d":
            return nn.avg_pool2d(x, 3, stride=2, padding=1, ceil_mode=True, count_include_pad=False)
        if kind == "avg3d":
            return nn.avg_pool3d(x, 3, stride=2, padding=1, ceil_mode=True, count_include_pad=False)
        if kind == "aap2d":
            return nn.adaptive_avg_pool2d(x, (4, 5))
        if kind == "max2d":
            return nn.max_pool2d(x, 3, stride=2, padding=1, ceil_mode=True)
        return nn.max_pool3d(x, 3, stride=2, padding=1, ceil_mode=True)

    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
        xc = jt.array(arr, dtype="float64")
        yc = _run(xc)
        w_np = rng.standard_normal(yc.shape).astype(np.float64)
        gxc = jt.grad((yc * jt.array(w_np, dtype="float64")).sum(), xc).numpy()
        ref_y = yc.numpy()

    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        xg = jt.array(arr, dtype="float64")
        xg.sync()
        assert xg.dtype == "float64"
        with jt.no_grad():
            yg_ng = _run(xg)
            assert yg_ng._producer_op() == ""
        yg = _run(xg)
        gxg = jt.grad((yg * jt.array(w_np, dtype="float64")).sum(), xg)
        assert yg.dtype == "float64" and yg_ng.dtype == "float64" and gxg.dtype == "float64"
        np.testing.assert_allclose(yg.numpy(), ref_y, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(yg_ng.numpy(), ref_y, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(gxg.numpy(), gxc, rtol=1e-12, atol=1e-12)


@pytest.mark.cuda
@pytest.mark.skipif(not _pool_cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
@pytest.mark.parametrize("channels", [1, 3, 4, 5, 6, 7, 8, 16])
def test_adaptive_avg_pool2d_nhwc_vector_and_scalar_matrix(dtype, channels):
    rng = np.random.default_rng(712 + channels)
    ref_dt = "float64" if dtype == "float64" else "float32"
    np_dt = np.float64 if dtype == "float64" else np.float32
    for in_hw, out_hw in [((7, 9), (3, 4)), ((3, 4), (5, 7))]:
        x_nhwc = rng.standard_normal((2, in_hw[0], in_hw[1], channels)).astype(np_dt)
        x_nchw = np.ascontiguousarray(x_nhwc.transpose(0, 3, 1, 2))
        with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
            ref = nn.adaptive_avg_pool2d(jt.array(x_nchw, dtype=ref_dt), out_hw).numpy()
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
            buf = jt.array(x_nhwc, dtype=ref_dt).cast(dtype)
            buf.sync()
            x_cl = buf.transpose(0, 3, 1, 2)
            with jt.no_grad():
                y_cl = nn.adaptive_avg_pool2d(x_cl, out_hw)
            tol = 2e-2 if dtype == "bfloat16" else (5e-3 if dtype == "float16" else (1e-12 if dtype == "float64" else 1e-5))
            np.testing.assert_allclose(y_cl.float64().numpy(), ref.astype(np.float64), rtol=tol, atol=tol)

    if channels == 5 and dtype in ("float32", "float64"):
        ap = backend_op("avg_pool")
        x_nhwc = rng.standard_normal((2, 7, 9, channels)).astype(np_dt)
        w_nhwc = rng.standard_normal((2, 3, 4, channels)).astype(np_dt)
        with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=0, amp_reg=0):
            xc = jt.array(np.ascontiguousarray(x_nhwc.transpose(0, 3, 1, 2)), dtype=ref_dt)
            yc = nn.adaptive_avg_pool2d(xc, (3, 4))
            wc = jt.array(np.ascontiguousarray(w_nhwc.transpose(0, 3, 1, 2)), dtype=ref_dt)
            gxc = jt.grad((yc * wc).sum(), xc).numpy().transpose(0, 2, 3, 1)
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
            xg = jt.array(x_nhwc, dtype=ref_dt)
            yg = ap(xg, (), (), (), (3, 4), True, 3)
            assert yg._producer_op() == "fast_avg_pool"
            gxg = jt.grad((yg * jt.array(w_nhwc, dtype=ref_dt)).sum(), xg).numpy()
            tol = 1e-12 if dtype == "float64" else 1e-5
            np.testing.assert_allclose(gxg, gxc, rtol=tol, atol=tol)


@pytest.mark.cuda
@pytest.mark.skipif(not _pool_cuda_ready(), reason="requires CUDA")
def test_pooling_direct_exec_contracts_and_boundary_safety():
    rng = np.random.default_rng(715)
    ap = backend_op("avg_pool")
    mp = backend_op("max_pool")
    x_np = rng.standard_normal((2, 4, 8, 8)).astype(np.float32)

    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        xg = jt.array(x_np)
        xg.sync()

        with jt.no_grad():
            tup7 = mp(xg, (2, 2), (2, 2), (0, 0), (4, 4), False, False)
            assert isinstance(tup7, tuple) and len(tup7) == 2
            assert tup7[0]._producer_op() == "" and tup7[0].is_stop_grad()
            assert tup7[1].shape == [0] and tup7[1].dtype == "int64" and tup7[1].is_stop_grad()

            one8 = mp(xg, (2, 2), (2, 2), (0, 0), (4, 4), False, False, True)
            assert isinstance(one8, jt.Var) and one8._producer_op() == "" and one8.is_stop_grad()
            np.testing.assert_allclose(one8.numpy(), tup7[0].numpy(), rtol=0, atol=0)

            tup8 = mp(xg, (2, 2), (2, 2), (0, 0), (4, 4), True, False, True)
            assert isinstance(tup8, tuple) and len(tup8) == 2
            assert tup8[1].shape == [2, 4, 4, 4] and tup8[1].is_stop_grad()

            x_nc = xg.transpose(0, 1, 3, 2)
            y_nc = ap(x_nc, (2, 2), (2, 2), (0, 0), (4, 4), True, 0)
            assert y_nc._producer_op() == "fast_avg_pool"

            y_emp = ap(xg, (2, 2), (2, 2), (0, 0), (0, 4), True, 0)
            assert y_emp.shape == [2, 4, 0, 4] and y_emp._producer_op() == ""

        xg_req = jt.array(x_np)
        y_single = mp(xg_req, (2, 2), (2, 2), (0, 0), (4, 4), False, False, True)
        assert isinstance(y_single, jt.Var) and y_single._producer_op() == "fast_max_pool"
        w_np = rng.standard_normal((2, 4, 4, 4)).astype(np.float32)
        g_single = jt.grad((y_single * jt.array(w_np)).sum(), xg_req).numpy()
        y_tup, _ = mp(xg_req, (2, 2), (2, 2), (0, 0), (4, 4), True, False, False)
        g_tup = jt.grad((y_tup * jt.array(w_np)).sum(), xg_req).numpy()
        np.testing.assert_allclose(g_single, g_tup, rtol=0, atol=0)

        x_empty_out = jt.array(np.ones((1, 1, 4), dtype=np.float32))
        y_empty_out = mp(x_empty_out, (2,), (2,), (0,), (0,), False, False, True)
        gx_empty_out = jt.grad(y_empty_out.sum(), x_empty_out).numpy()
        np.testing.assert_array_equal(gx_empty_out, np.zeros((1, 1, 4), dtype=np.float32))

        # Exercise FastMaxPoolBwdOp::grad empty branch with explicit upstream dy for N=0 and oH=0.
        x_zero_b = jt.zeros((0, 2, 4, 4), dtype="float32")
        dy_zero_b = jt.zeros((0, 2, 2, 2), dtype="float32")
        y_zero_b = nn.max_pool2d(x_zero_b, 2, stride=2)
        g1 = jt.grad((y_zero_b * dy_zero_b).sum(), x_zero_b)
        g2_dy = jt.grad(g1.sum(), dy_zero_b)
        assert g2_dy.shape == [0, 2, 2, 2] and g2_dy.dtype == "float32"
        g2_dy.sync()

        x_zout = jt.ones((1, 1, 4), dtype="float32")
        dy_zout = jt.zeros((1, 1, 0), dtype="float32")
        y_zout = mp(x_zout, (2,), (2,), (0,), (0,), False, False, True)
        g1_zout = jt.grad((y_zout * dy_zout).sum(), x_zout)
        g2_zout_dy = jt.grad(g1_zout.sum(), dy_zout)
        assert g2_zout_dy.shape == [1, 1, 0] and g2_zout_dy.dtype == "float32"
        g2_zout_dy.sync()

        x1 = jt.ones((1, 1, 1, 1), dtype="float32")
        y1 = nn.avg_pool2d(x1, kernel_size=65536, stride=65536, padding=32768, count_include_pad=True)
        gx1 = jt.grad(y1.sum(), x1).numpy()
        expected_inv = np.float32(1.0 / (65536.0 * 65536.0))
        np.testing.assert_allclose(y1.numpy(), np.array([[[[expected_inv]]]], dtype=np.float32), rtol=1e-5, atol=1e-12)
        np.testing.assert_allclose(gx1, np.array([[[[expected_inv]]]], dtype=np.float32), rtol=1e-5, atol=1e-12)

        xt = jt.ones((1, 1, 524281, 17), dtype="float32")
        yt = nn.adaptive_avg_pool2d(xt, (1, 1))
        gxt = jt.grad(yt.sum(), xt)
        gxt.sync()
        np.testing.assert_allclose(float(yt.item()), 1.0, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(float(gxt[0, 0, -1, -1].item()), 1.0 / (524281.0 * 17.0), rtol=1e-4, atol=1e-9)

        with pytest.raises(RuntimeError):
            ap(xg, (2, 2), (0, 2), (0, 0), (4, 4), True, 0)


@pytest.mark.cuda
@pytest.mark.skipif(not _pool_cuda_ready(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_global_adaptive_avg_pool2d_over_2p24_no_saturation(dtype):
    # 4096 * 8192 = 33,554,432 > 2^24: sequential FP32 addition saturates at 2^24 -> 0.5;
    # parallel double-accumulated global reduction must return exact 1.0 on both direct & graph paths!
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        x = jt.ones((1, 1, 4096, 8192), dtype=dtype)
        x.sync()
        with jt.no_grad():
            y_ng = nn.adaptive_avg_pool2d(x, (1, 1))
            assert y_ng._producer_op() == ""
            np.testing.assert_allclose(float(y_ng.float32().item()), 1.0, rtol=1e-4, atol=1e-4)
        y_g = nn.adaptive_avg_pool2d(x, (1, 1))
        assert y_g._producer_op() == "fast_avg_pool"
        np.testing.assert_allclose(float(y_g.float32().item()), 1.0, rtol=1e-4, atol=1e-4)


@pytest.mark.cuda
@pytest.mark.skipif(not _pool_cuda_ready(), reason="requires CUDA")
def test_pooling_large_grid_fwd_and_3d_depth_sentinel():
    # Exercises grid.x/grid.y/grid.z > 65535 forward/backward traversal with final-element sentinels.
    ap = backend_op("avg_pool")
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0):
        # 3D depth > 65535 (oD = 65540)
        x3 = jt.ones((1, 1, 65540, 2, 2), dtype="float32")
        x3.sync()
        with jt.no_grad():
            y3 = nn.avg_pool3d(x3, 1, stride=1)
            assert y3._producer_op() == ""
            np.testing.assert_allclose(float(y3[0, 0, -1, -1, -1].item()), 1.0, rtol=0, atol=0)
        y3_g = nn.avg_pool3d(x3, 1, stride=1)
        g3 = jt.grad(y3_g.sum(), x3)
        np.testing.assert_allclose(float(g3[0, 0, -1, -1, -1].item()), 1.0, rtol=0, atol=0)

        # Explicit backend mode=3 (NHWC) direct-exec check across narrow odd channels.
        x_nhwc = jt.ones((1, 5, 7, 3), dtype="float32")
        x_nhwc.sync()
        with jt.no_grad():
            y_nhwc = ap(x_nhwc, (), (), (), (2, 3), True, 3)
            assert y_nhwc._producer_op() == "" and y_nhwc.shape == [1, 2, 3, 3]
            np.testing.assert_allclose(y_nhwc.numpy(), np.ones((1, 2, 3, 3), dtype=np.float32), rtol=1e-5, atol=1e-5)
