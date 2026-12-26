import numpy as np
import pytest
import jittor as jt


def _skip_if_no_cuda():
    if not jt.has_cuda:
        pytest.skip("CUDA not available")


def _gn_numpy_ref(x, G, w, b, eps, act="none"):
    N, C = x.shape[0], x.shape[1]
    spatial = x.shape[2:]
    x64 = x.astype(np.float64).reshape(N, G, -1)
    mean = x64.mean(axis=-1, keepdims=True)
    var = ((x64 - mean) ** 2).mean(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = ((x64 - mean) * rstd).reshape(x.shape)
    pre = xhat
    if w is not None:
        pre = pre * w.astype(np.float64).reshape((1, C) + (1,) * len(spatial))
    if b is not None:
        pre = pre + b.astype(np.float64).reshape((1, C) + (1,) * len(spatial))
    if act == "silu":
        sig = 1.0 / (1.0 + np.exp(-np.clip(pre, -80.0, 80.0)))
        y = pre * sig
    elif act == "relu":
        y = np.maximum(pre, 0.0)
    elif act == "sigmoid":
        y = 1.0 / (1.0 + np.exp(-np.clip(pre, -80.0, 80.0)))
    else:
        y = pre
    return y, xhat, pre, rstd.reshape(N, G)


def _gn_bwd_numpy_ref(x, G, w, b, eps, dout, act="none"):
    N, C = x.shape[0], x.shape[1]
    spatial = x.shape[2:]
    HW = int(np.prod(spatial)) if spatial else 1
    c_per_g = C // G
    M = c_per_g * HW
    _, xhat, pre, rstd = _gn_numpy_ref(x, G, w, b, eps, act=act)
    dy = dout.astype(np.float64)
    if act == "silu":
        sig = np.where(pre <= -88.0, 0.0, np.where(pre >= 88.0, 1.0, 1.0 / (1.0 + np.exp(-np.clip(pre, -88.0, 88.0)))))
        ds = np.where(pre <= -88.0, 0.0, np.where(pre >= 88.0, 1.0, sig * (1.0 + pre * (1.0 - sig))))
        dpre = dy * ds
    elif act == "relu":
        dpre = np.where(pre > 0.0, dy, 0.0)
    elif act == "sigmoid":
        sig = 1.0 / (1.0 + np.exp(-np.clip(pre, -88.0, 88.0)))
        dpre = dy * sig * (1.0 - sig)
    else:
        dpre = dy
    axes_n_sp = (0,) + tuple(range(2, x.ndim))
    dw = (dpre * xhat).sum(axis=axes_n_sp) if w is not None else None
    db = dpre.sum(axis=axes_n_sp) if b is not None else None
    dxhat = dpre * (w.astype(np.float64).reshape((1, C) + (1,) * len(spatial)) if w is not None else 1.0)
    dxhat_g = dxhat.reshape(N, G, M)
    xhat_g = xhat.reshape(N, G, M)
    c1 = dxhat_g.mean(axis=-1, keepdims=True)
    c2 = (dxhat_g * xhat_g).mean(axis=-1, keepdims=True)
    dx = ((dxhat_g - c1 - xhat_g * c2) * rstd[:, :, None]).reshape(x.shape)
    return dx, dw, db


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize(
    "shape,G",
    [
        ((2, 16, 4, 4), 4),       # small reg-cached
        ((4, 32, 16, 16), 8),     # medium reg-cached (group_size=1024)
        ((2, 64, 32, 32), 8),     # OpInfo geometry (group_size=8192)
        ((2, 32, 64, 64), 4),     # large 2-pass vectorized (group_size=32768)
        ((2, 6, 5, 7), 3),        # odd unaligned scalar
        ((4, 16, 1, 1), 4),       # HW == 1
    ],
)
def test_group_norm_precompiled_fwd_and_bwd(dtype, shape, G):
    """Unified precompiled GroupNorm: all 4 kernel regimes, FP32/FP16/BF16, affine & non-affine, fwd + bwd."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(303 + shape[1] + shape[2])
        C = shape[1]
        x_np = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
        w_np = rng.uniform(0.5, 1.5, size=(C,)).astype(np.float32)
        b_np = rng.uniform(-0.5, 0.5, size=(C,)).astype(np.float32)
        dy_np = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
        eps = 1e-5
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (3e-2, 3e-2)

        for use_w, use_b in ((True, True), (False, False)):
            if shape == (2, 32, 64, 64) and not use_w:
                continue
            x = jt.array(x_np).cast(dtype).sync().stop_grad()
            w = jt.array(w_np).cast(dtype).sync().stop_grad() if use_w else None
            b = jt.array(b_np).cast(dtype).sync().stop_grad() if use_b else None
            xr = np.asarray(x.float32().numpy())
            wr = np.asarray(w.float32().numpy()) if use_w else None
            br = np.asarray(b.float32().numpy()) if use_b else None

            yd = jt.nn.group_norm(x, G, w, b, eps)
            yl = jt.nn.group_norm(x + 0.0, G, w, b, eps)
            y_ref, _, _, _ = _gn_numpy_ref(xr, G, wr, br, eps)
            np.testing.assert_allclose(np.asarray(yd.float32().numpy()), y_ref.astype(np.float32), rtol=rtol, atol=atol)
            np.testing.assert_allclose(np.asarray(yd.float32().numpy()), np.asarray(yl.float32().numpy()), rtol=rtol, atol=atol)

            # Backward parity
            if shape[2] <= 32:
                xt = jt.array(x_np).cast(dtype).sync().start_grad()
                wt = jt.array(w_np).cast(dtype).sync().start_grad() if use_w else None
                bt = jt.array(b_np).cast(dtype).sync().start_grad() if use_b else None
                dy = jt.array(dy_np).cast(dtype).sync().stop_grad()
                dyr = np.asarray(dy.float32().numpy())
                yt = jt.nn.group_norm(xt, G, wt, bt, eps)
                loss = (yt * dy).sum()
                targets = [xt] + ([wt] if use_w else []) + ([bt] if use_b else [])
                grads = jt.grad(loss, targets)
                dx_ref, dw_ref, db_ref = _gn_bwd_numpy_ref(xr, G, wr, br, eps, dyr)
                bwd_rtol, bwd_atol = (2e-4, 2e-4) if dtype == "float32" else (5e-2, 5e-2)
                np.testing.assert_allclose(np.asarray(grads[0].float32().numpy()), dx_ref.astype(np.float32), rtol=bwd_rtol, atol=bwd_atol)
                if use_w:
                    np.testing.assert_allclose(np.asarray(grads[1].float32().numpy()), dw_ref.astype(np.float32), rtol=bwd_rtol, atol=bwd_atol)
                if use_b:
                    np.testing.assert_allclose(np.asarray(grads[2].float32().numpy()), db_ref.astype(np.float32), rtol=bwd_rtol, atol=bwd_atol)


@pytest.mark.parametrize("act_name", ["silu", "relu"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_group_norm_fused_activation_and_extreme_silu_grad(act_name, dtype):
    """Fused silu(group_norm) and composed relu(group_norm) training fwd + bwd, including extreme pre-activation values."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(404)
        shape = (2, 16, 8, 8)
        G = 4
        x_np = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
        w_np = rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)
        b_np = rng.uniform(-0.5, 0.5, size=(16,)).astype(np.float32)
        # Push one channel to extreme negative/positive pre-activation to test silu derivative guard
        b_np[0] = -120.0
        b_np[1] = 120.0
        dy_np = rng.normal(0.0, 1.0, size=shape).astype(np.float32)

        xt = jt.array(x_np).cast(dtype).sync().start_grad()
        wt = jt.array(w_np).cast(dtype).sync().start_grad()
        bt = jt.array(b_np).cast(dtype).sync().start_grad()
        dy = jt.array(dy_np).cast(dtype).sync().stop_grad()

        act_fn = jt.nn.silu if act_name == "silu" else jt.nn.relu
        y = act_fn(jt.nn.group_norm(xt, G, wt, bt, 1e-5))
        gx, gw, gb = jt.grad((y * dy).sum(), [xt, wt, bt])

        xr = np.asarray(xt.detach().float32().numpy())
        wr = np.asarray(wt.detach().float32().numpy())
        br = np.asarray(bt.detach().float32().numpy())
        dyr = np.asarray(dy.float32().numpy())
        y_ref, _, _, _ = _gn_numpy_ref(xr, G, wr, br, 1e-5, act=act_name)
        dx_ref, dw_ref, db_ref = _gn_bwd_numpy_ref(xr, G, wr, br, 1e-5, dyr, act=act_name)

        rtol, atol = (2e-4, 2e-4) if dtype == "float32" else (5e-2, 5e-2)
        assert np.isfinite(np.asarray(gx.float32().numpy())).all()
        np.testing.assert_allclose(np.asarray(y.float32().numpy()), y_ref.astype(np.float32), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(gx.float32().numpy()), dx_ref.astype(np.float32), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(gw.float32().numpy()), dw_ref.astype(np.float32), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(gb.float32().numpy()), db_ref.astype(np.float32), rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_cross_entropy_and_nll_loss_unified_dtype_and_grad(dtype, reduction):
    """Unified cross_entropy (_preserve_half_dtype=True) & nll_loss: exact dtype, parity, and grad."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(505)
        N, C = 32, 64
        x_np = rng.normal(0.0, 1.0, size=(N, C)).astype(np.float32)
        t_np = rng.integers(0, C, size=(N,), dtype=np.int64)
        t_np[0] = -100

        x = jt.array(x_np).cast(dtype).sync().stop_grad()
        t = jt.array(t_np).sync().stop_grad()
        y_ce = jt.nn.cross_entropy_loss(x, t, ignore_index=-100, reduction=reduction, _preserve_half_dtype=True)
        assert str(y_ce.dtype) == dtype

        # Reference CE in float64
        xr = np.asarray(x.float32().numpy(), dtype=np.float64)
        lse = np.log(np.exp(xr - xr.max(axis=-1, keepdims=True)).sum(axis=-1)) + xr.max(axis=-1)
        valid = t_np != -100
        losses = np.zeros(N, dtype=np.float64)
        losses[valid] = lse[valid] - xr[np.arange(N)[valid], t_np[valid]]
        ref = losses if reduction == "none" else (losses.sum() if reduction == "sum" else losses.sum() / valid.sum())
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)
        np.testing.assert_allclose(np.asarray(y_ce.float32().numpy()), np.asarray(ref, dtype=np.float32), rtol=rtol, atol=atol)

        # NLL loss parity
        lp = jt.nn.log_softmax(x, dim=-1).sync().stop_grad()
        y_nll = jt.nn.nll_loss(lp, t, ignore_index=-100, reduction=reduction)
        assert str(y_nll.dtype) == dtype
        np.testing.assert_allclose(np.asarray(y_nll.float32().numpy()), np.asarray(ref, dtype=np.float32), rtol=rtol, atol=atol)

        # Trainable CE grad parity
        xt = jt.array(x_np).cast(dtype).sync().start_grad()
        yt = jt.nn.cross_entropy_loss(xt, t, ignore_index=-100, reduction=reduction, _preserve_half_dtype=True)
        gx = np.asarray(jt.grad(yt.sum() if reduction == "none" else yt, xt).float32().numpy())
        probs = np.exp(xr - lse[:, None])
        g_ref = np.zeros_like(xr)
        g_ref[valid] = probs[valid]
        g_ref[np.arange(N)[valid], t_np[valid]] -= 1.0
        if reduction == "mean":
            g_ref /= valid.sum()
        np.testing.assert_allclose(gx, g_ref.astype(np.float32), rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_softmax_layer_norm_rms_norm_unified_parity(dtype):
    """Unified softmax, log_softmax, layer_norm, rms_norm direct/lazy parity."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(606)
        x_np = rng.normal(0.0, 1.0, size=(16, 256)).astype(np.float32)
        w_np = rng.uniform(0.5, 1.5, size=(256,)).astype(np.float32)
        b_np = rng.uniform(-0.5, 0.5, size=(256,)).astype(np.float32)
        x = jt.array(x_np).cast(dtype).sync().stop_grad()
        w = jt.array(w_np).cast(dtype).sync().stop_grad()
        b = jt.array(b_np).cast(dtype).sync().stop_grad()
        xr = np.asarray(x.float32().numpy(), dtype=np.float64)
        wr = np.asarray(w.float32().numpy(), dtype=np.float64)
        br = np.asarray(b.float32().numpy(), dtype=np.float64)
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)

        sm = jt.nn.softmax(x, dim=-1)
        ex = np.exp(xr - xr.max(axis=-1, keepdims=True))
        np.testing.assert_allclose(np.asarray(sm.float32().numpy()), (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32), rtol=rtol, atol=atol)

        lsm = jt.nn.log_softmax(x, dim=-1)
        np.testing.assert_allclose(
            np.asarray(lsm.float32().numpy()),
            (xr - xr.max(axis=-1, keepdims=True) - np.log(ex.sum(axis=-1, keepdims=True))).astype(np.float32),
            rtol=rtol,
            atol=atol,
        )

        ln = jt.nn.layer_norm(x, (256,), w, b, 1e-5)
        mu = xr.mean(axis=-1, keepdims=True)
        var = ((xr - mu) ** 2).mean(axis=-1, keepdims=True)
        np.testing.assert_allclose(
            np.asarray(ln.float32().numpy()),
            ((xr - mu) / np.sqrt(var + 1e-5) * wr + br).astype(np.float32),
            rtol=rtol,
            atol=atol,
        )

        rms = jt.nn.rms_norm(x, w, 1e-5)
        np.testing.assert_allclose(
            np.asarray(rms.float32().numpy()),
            (xr / np.sqrt((xr ** 2).mean(axis=-1, keepdims=True) + 1e-5) * wr).astype(np.float32),
            rtol=rtol,
            atol=atol,
        )


def test_group_norm_half_ulp_backward_double_backward_and_empty():
    """Verify P0-2 half-ULP shifted-coordinate backward, P1-1 double-backward (+ silu), and empty dw/db zero-fill."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        # P0-2: half-ULP large-offset low-variance backward parity
        x_np = np.array([[[[100000.0, 100000.0078125]]]], dtype=np.float32)
        w_np = np.array([1.0], dtype=np.float32)
        b_np = np.array([0.0], dtype=np.float32)
        x = jt.array(x_np).sync().start_grad()
        w = jt.array(w_np).sync().start_grad()
        b = jt.array(b_np).sync().start_grad()
        y = jt.nn.group_norm(x, 1, w, b, 1e-5)
        gx, gw, gb = jt.grad(y.sum(), [x, w, b])
        np.testing.assert_allclose(np.asarray(gw.numpy()), np.array([0.0], dtype=np.float32), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(gx.numpy()), np.zeros_like(x_np), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(gb.numpy()), np.array([2.0], dtype=np.float32), atol=1e-4, rtol=1e-4)

        # P1-1: Second-order derivative (Hessian-vector product) vs CPU reference for act=none and fused silu
        rng = np.random.default_rng(707)
        xa = rng.normal(size=(2, 6, 3, 4)).astype(np.float32)
        wa = rng.uniform(0.5, 1.5, size=(6,)).astype(np.float32)
        ba = rng.uniform(-0.5, 0.5, size=(6,)).astype(np.float32)
        va = rng.normal(size=(2, 6, 3, 4)).astype(np.float32)
        for use_silu in (False, True):
            def run_second_order(use_cuda_flag):
                with jt.flag_scope(use_cuda=use_cuda_flag):
                    xt = jt.array(xa).start_grad()
                    wt = jt.array(wa).start_grad()
                    bt = jt.array(ba).start_grad()
                    vt = jt.array(va).stop_grad()
                    yt = jt.nn.group_norm(xt, 3, wt, bt, 1e-5)
                    if use_silu:
                        yt = jt.nn.silu(yt)
                    gx1, gw1, gb1 = jt.grad((yt * vt).sum(), [xt, wt, bt])
                    h_loss = (gx1 * vt).sum() + (gw1 * wt.detach()).sum() + (gb1 * bt.detach()).sum()
                    gx2, gw2, gb2 = jt.grad(h_loss, [xt, wt, bt])
                    return [np.asarray(t.numpy()) for t in (gx2, gw2, gb2)]
            cuda_g2 = run_second_order(1)
            cpu_g2 = run_second_order(0)
            for cg, rg in zip(cuda_g2, cpu_g2):
                np.testing.assert_allclose(cg, rg, rtol=2e-3, atol=2e-3)

        # Empty batch (N==0) and empty spatial (H==0) both execute native fast_group_norm
        # and zero-fill dw/db in backward (no uninitialized garbage)
        for empty_shape in ((0, 8, 4, 4), (2, 8, 0, 4)):
            xe = jt.zeros(empty_shape, dtype="float32").sync().start_grad()
            we = jt.ones((8,), dtype="float32").sync().start_grad()
            be = jt.zeros((8,), dtype="float32").sync().start_grad()
            ye = jt.nn.group_norm(xe, 4, we, be, 1e-5)
            assert ye._producer_op() == "fast_group_norm", f"shape={empty_shape} producer={ye._producer_op()}"
            gxe, gwe, gbe = jt.grad(ye.sum(), [xe, we, be])
            assert tuple(gxe.shape) == empty_shape
            np.testing.assert_array_equal(np.asarray(gwe.numpy()), np.zeros((8,), dtype=np.float32))
            np.testing.assert_array_equal(np.asarray(gbe.numpy()), np.zeros((8,), dtype=np.float32))


def test_direct_exec_flags_large_n_nll_loss_cosine_and_plain_ln_lazy():
    """Verify is_finished on direct-exec for GN/LN/RMS/CE/NLL/softmax/loss/cosine_sim and lazy plain LN."""
    _skip_if_no_cuda()
    from jittor._runtime.dispatch import backend_op
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(808)
        x = jt.array(rng.normal(size=(16, 128)).astype(np.float32)).sync().stop_grad()
        w = jt.array(rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)).sync().stop_grad()
        b = jt.array(rng.uniform(-0.5, 0.5, size=(128,)).astype(np.float32)).sync().stop_grad()
        # Direct-exec assertions
        assert jt.nn.softmax(x, dim=-1).is_finished
        assert jt.nn.layer_norm(x, (128,), w, b, 1e-5).is_finished
        assert jt.nn.rms_norm(x, w, 1e-5).is_finished
        x_np = np.asarray(x.numpy())
        # Weightless RMSNorm direct-exec + numerical parity
        rms_op = backend_op("rms_norm")
        y_wl = rms_op(x, None, 1e-5, False)
        assert y_wl is not None and y_wl.is_finished
        rms_ref = x_np / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-5)
        np.testing.assert_allclose(np.asarray(y_wl.numpy()), rms_ref, rtol=1e-5, atol=1e-5)
        # Plain non-affine LayerNorm stays lazy for DiT/Flux modulation fusion
        ln_op = backend_op("layer_norm")
        y_plain = ln_op(x, 1e-5)
        assert y_plain is not None and not y_plain.is_finished
        # GroupNorm direct-exec + custom override preservation
        from jittor._runtime.dispatch import override_kernel
        xgn = jt.array(rng.normal(size=(2, 16, 8, 8)).astype(np.float32)).sync().stop_grad()
        wgn = jt.ones((16,), dtype="float32").sync().stop_grad()
        bgn = jt.zeros((16,), dtype="float32").sync().stop_grad()
        ygn = jt.nn.group_norm(xgn, 4, wgn, bgn, 1e-5)
        assert ygn.is_finished
        gn_seen = []
        with override_kernel("nn.group_norm", "cuda", lambda a, g, ww, bb, e: (gn_seen.append((g, a.is_finished)) or jt.full_like(a, 7.0))):
            ygn_ov = jt.nn.group_norm(xgn, 4, wgn, bgn, 1e-5)
            ygn_ov_l = jt.nn.group_norm(xgn + 0.0, 4, wgn, bgn, 1e-5)
            np.testing.assert_array_equal(np.asarray(ygn_ov.numpy()), np.full((2, 16, 8, 8), 7.0, dtype=np.float32))
            np.testing.assert_array_equal(np.asarray(ygn_ov_l.numpy()), np.full((2, 16, 8, 8), 7.0, dtype=np.float32))
        assert gn_seen == [(4, True), (4, False)]
        ln_seen = []
        x_lazy_ng = (x + 0.0).stop_grad()
        assert not x_lazy_ng.is_finished and not x_lazy_ng.requires_grad
        with override_kernel("nn.layer_norm.inference", "cuda", lambda a, ns, ww, bb, e: (ln_seen.append((tuple(ns), a.is_finished)) or jt.full_like(a, 5.0))):
            yln_ov = jt.nn.layer_norm(x, (128,), w, b, 1e-5)
            yln_ov_l = jt.nn.layer_norm(x_lazy_ng, (128,), w, b, 1e-5)
            np.testing.assert_array_equal(np.asarray(yln_ov.numpy()), np.full((16, 128), 5.0, dtype=np.float32))
            np.testing.assert_array_equal(np.asarray(yln_ov_l.numpy()), np.full((16, 128), 5.0, dtype=np.float32))
        assert ln_seen == [((128,), True), ((128,), False)]
        # Large-N NLL (N=2048 > 1024 temp buffer branch) & CE + numerical parity + NLL override
        xb_np = rng.normal(size=(2048, 32)).astype(np.float32)
        tb_np = rng.integers(0, 32, size=(2048,), dtype=np.int64)
        x_big = jt.array(xb_np).sync().stop_grad()
        t_big = jt.array(tb_np).sync().stop_grad()
        y_nll = jt.nn.nll_loss(x_big, t_big, reduction="mean")
        assert y_nll.is_finished
        nll_ref = float(-np.mean(xb_np[np.arange(2048), tb_np]))
        np.testing.assert_allclose(float(y_nll.item()), nll_ref, rtol=1e-5, atol=1e-5)
        y_ce = jt.nn.cross_entropy_loss(x_big, t_big, reduction="mean")
        assert y_ce.is_finished
        lse = np.log(np.sum(np.exp(xb_np - xb_np.max(axis=-1, keepdims=True)), axis=-1)) + xb_np.max(axis=-1)
        ce_ref = float(np.mean(lse - xb_np[np.arange(2048), tb_np]))
        np.testing.assert_allclose(float(y_ce.item()), ce_ref, rtol=1e-5, atol=1e-5)
        nll_seen = []
        with override_kernel("nn.nll_loss", "cuda", lambda o, t, **kw: (nll_seen.append(o.is_finished) or jt.array(12.5, dtype="float32"))):
            assert abs(float(jt.nn.nll_loss(x_big, t_big, reduction="mean").item()) - 12.5) < 1e-6
            assert abs(float(jt.nn.nll_loss(x_big + 0.0, t_big, reduction="mean").item()) - 12.5) < 1e-6
        assert nll_seen == [True, False]
        # Pointwise MSE loss (kind=3) & cosine_sim direct-exec + numerical parity
        y_other_np = rng.normal(size=(16, 128)).astype(np.float32)
        y_other = jt.array(y_other_np).sync().stop_grad()
        loss_op = backend_op("loss")
        y_mse = loss_op(x, y_other, 3, 1.0, 2)  # kind=3 MSE, red_mode=2 mean
        assert y_mse.is_finished
        np.testing.assert_allclose(float(y_mse.item()), float(np.mean((x_np - y_other_np) ** 2)), rtol=1e-5, atol=1e-5)
        cs_op = backend_op("cosine_sim")
        y_cs = cs_op(x, y_other, -1, 1e-8)
        assert y_cs.is_finished
        cs_ref = np.sum(x_np * y_other_np, axis=-1) / np.maximum(
            np.linalg.norm(x_np, axis=-1) * np.linalg.norm(y_other_np, axis=-1), 1e-8
        )
        np.testing.assert_allclose(np.asarray(y_cs.numpy()), cs_ref, rtol=1e-5, atol=1e-5)
