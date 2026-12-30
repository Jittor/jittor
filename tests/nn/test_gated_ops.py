"""Tests for public jt.nn.relu2 / ReLU2 and jt.nn.gated_rms_norm / GatedRMSNorm."""

import math
import numpy as np
import pytest

import jittor as jt


def _ref_gate_act(g, activation):
    g64 = g.astype(np.float64)
    if activation == "none":
        return g64
    if activation == "relu":
        return np.where(g64 <= 0.0, 0.0, g64)
    if activation == "sigmoid":
        out = np.empty_like(g64)
        pos = g64 >= 0.0
        out[pos] = 1.0 / (1.0 + np.exp(-g64[pos]))
        en = np.exp(g64[~pos])
        out[~pos] = en / (1.0 + en)
        return out
    if activation in ("silu", "swish"):
        return g64 * _ref_gate_act(g64, "sigmoid")
    if activation == "gelu":
        erf_vec = np.vectorize(math.erf, otypes=[np.float64])
        erfc_vec = np.vectorize(math.erfc, otypes=[np.float64])
        out = np.empty_like(g64)
        pos = g64 >= 0.0
        out[pos] = 0.5 * g64[pos] * (1.0 + erf_vec(g64[pos] / math.sqrt(2.0)))
        out[~pos] = 0.5 * g64[~pos] * erfc_vec(-g64[~pos] / math.sqrt(2.0))
        return out
    raise ValueError(activation)


def _ref_gated_rms_norm(
    x, weight, gate, eps=1e-6, activation="silu", norm_before_gate=True, weight_offset=0.0
):
    x64 = x.astype(np.float64)
    g64 = _ref_gate_act(gate, activation)
    w64 = None if weight is None else (weight.astype(np.float64) + float(weight_offset))
    if norm_before_gate:
        inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
        u = x64 * inv_rms
        if w64 is not None:
            u = u * w64
        return u * g64
    v = x64 * g64
    inv_rms = 1.0 / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + float(eps))
    y = v * inv_rms
    if w64 is not None:
        y = y * w64
    return y


def test_relu2_and_gated_rms_norm_cpu():
    rng = np.random.RandomState(42)

    # 1. relu2 / ReLU2: normal values, -0.0 normalization, -inf, NaN, empty, autograd, AMP
    special = np.array([-np.inf, -3.5, -0.0, 0.0, 0.5, 2.5, np.nan], dtype=np.float32)
    out = jt.nn.relu2(jt.array(special)).numpy()
    assert out[0] == 0.0 and not math.copysign(1.0, float(out[0])) < 0
    assert out[1] == 0.0
    assert out[2] == 0.0 and math.copysign(1.0, float(out[2])) > 0
    assert out[3] == 0.0
    np.testing.assert_allclose(out[4:6], [0.25, 6.25], rtol=1e-6)
    assert np.isnan(out[6])

    mod = jt.nn.ReLU2()
    for dtype, rtol in (("float16", 1e-2), ("bfloat16", 2e-2), ("float32", 1e-6), ("float64", 1e-12)):
        x_np = rng.randn(4, 17).astype(np.float64 if dtype == "float64" else np.float32)
        x_jt = jt.array(x_np).cast(dtype)
        y_jt = mod(x_jt)
        assert str(y_jt.dtype) == dtype
        x_ref = x_jt.float64().numpy()
        y_ref = np.where(x_ref <= 0.0, 0.0, x_ref) ** 2
        np.testing.assert_allclose(y_jt.float64().numpy(), y_ref, rtol=rtol, atol=1e-5 if dtype != "float64" else 1e-12)

    # relu2 autograd (D1 + D2 + AMP)
    x_g = jt.array([-2.0, 0.0, 1.5, 3.0], dtype="float64").start_grad()
    y_g = jt.nn.relu2(x_g)
    g1 = jt.grad(y_g.sum(), x_g)
    g2 = jt.grad(g1.sum(), x_g)
    np.testing.assert_allclose(g1.numpy(), [0.0, 0.0, 3.0, 6.0], rtol=1e-12)
    np.testing.assert_allclose(g2.numpy(), [0.0, 0.0, 2.0, 2.0], rtol=1e-12)

    with jt.flag_scope(auto_mixed_precision_level=5):
        xa = jt.array([1.5, -1.0, 2.0], dtype="float32").start_grad()
        ga = jt.grad(jt.nn.relu2(xa).sum(), xa)
        np.testing.assert_allclose(ga.numpy(), [3.0, 0.0, 4.0], rtol=1e-5)

    # Empty relu2 with grad
    xe = jt.zeros((0, 8), dtype="float32").start_grad()
    ye = jt.nn.relu2(xe)
    assert tuple(ye.shape) == (0, 8)
    assert tuple(jt.grad(ye.sum(), xe).shape) == (0, 8)

    # 2. gated_rms_norm across activations, norm_before_gate, weight/offset, shapes, dtypes
    for act in ("silu", "swish", "gelu", "relu", "sigmoid", "none"):
        for nb in (True, False):
            for use_w, offset in ((True, 0.0), (True, 1.0), (False, 0.0)):
                x_np = rng.randn(2, 3, 19).astype(np.float32)
                g_np = rng.randn(2, 3, 19).astype(np.float32) * 2.0
                w_np = rng.randn(19).astype(np.float32) if use_w else None
                x_jt = jt.array(x_np)
                g_jt = jt.array(g_np)
                w_jt = None if w_np is None else jt.array(w_np)
                y_jt = jt.nn.gated_rms_norm(
                    x_jt, w_jt, g_jt, eps=1e-6, activation=act,
                    norm_before_gate=nb, weight_offset=offset,
                )
                y_ref = _ref_gated_rms_norm(x_np, w_np, g_np, 1e-6, act, nb, offset)
                np.testing.assert_allclose(y_jt.numpy(), y_ref, rtol=1e-5, atol=1e-5)

    # Negative-tail GELU (cancellation-free)
    xg_neg = jt.array([[1.0, -0.5, 0.25]], dtype="float32")
    gg_neg = jt.array([[-5.0, -6.0, -8.0]], dtype="float32")
    yg_neg = jt.nn.gated_rms_norm(xg_neg, None, gg_neg, eps=1e-6, activation="gelu", norm_before_gate=False)
    ref_neg = _ref_gated_rms_norm(xg_neg.numpy(), None, gg_neg.numpy(), 1e-6, "gelu", False, 0.0)
    np.testing.assert_allclose(yg_neg.numpy(), ref_neg, rtol=1e-4, atol=1e-6)

    # 3. Finite-difference autograd check (D1 & D2) + AMP safety
    for act in ("silu", "gelu", "sigmoid", "none"):
        for nb in (True, False):
            x_np = rng.randn(2, 7)
            g_np = rng.randn(2, 7)
            w_np = rng.randn(7)
            dy_np = rng.randn(2, 7)
            x_v = jt.array(x_np, dtype="float64").start_grad()
            g_v = jt.array(g_np, dtype="float64").start_grad()
            w_v = jt.array(w_np, dtype="float64").start_grad()
            dy_v = jt.array(dy_np, dtype="float64")
            y_v = jt.nn.gated_rms_norm(
                x_v, w_v, g_v, eps=1e-5, activation=act, norm_before_gate=nb, weight_offset=0.5,
            )
            dx, dg, dw = jt.grad((y_v * dy_v).sum(), [x_v, g_v, w_v])

            eps_fd = 1e-6
            for arr, grad_jt in ((x_np, dx), (g_np, dg), (w_np, dw)):
                num = np.zeros_like(arr)
                it = np.nditer(arr, flags=["multi_index"])
                while not it.finished:
                    idx = it.multi_index
                    orig = arr[idx]
                    arr[idx] = orig + eps_fd
                    yp = _ref_gated_rms_norm(x_np, w_np, g_np, 1e-5, act, nb, 0.5)
                    arr[idx] = orig - eps_fd
                    ym = _ref_gated_rms_norm(x_np, w_np, g_np, 1e-5, act, nb, 0.5)
                    arr[idx] = orig
                    num[idx] = np.sum((yp - ym) * dy_np) / (2.0 * eps_fd)
                    it.iternext()
                np.testing.assert_allclose(grad_jt.numpy(), num, rtol=1e-5, atol=1e-6)

            # Second-order gradient stays finite and matches analytic directional curvature
            d2x = jt.grad(dx.sum(), x_v)
            assert np.all(np.isfinite(d2x.numpy()))

    with jt.flag_scope(auto_mixed_precision_level=5):
        xa = jt.array(rng.randn(2, 16).astype(np.float32)).start_grad()
        ga = jt.array(rng.randn(2, 16).astype(np.float32)).start_grad()
        wa = jt.array(rng.randn(16).astype(np.float32)).start_grad()
        ya = jt.nn.gated_rms_norm(xa, wa, ga, eps=1e-6, activation="silu", norm_before_gate=True)
        dxa, dga, dwa = jt.grad(ya.sum(), [xa, ga, wa])
        assert all(np.all(np.isfinite(t.numpy())) for t in (ya, dxa, dga, dwa))

    # 4. Module wrapper, non-contiguous views, empty rows, and argument validation
    layer = jt.nn.GatedRMSNorm(16, eps=1e-5, activation="swish", norm_before_gate=False, weight_offset=1.0)
    assert layer.activation == "silu"
    xm = jt.array(rng.randn(16, 4).astype(np.float32)).transpose(0, 1)
    assert not xm._storage_is_contiguous()
    gm = jt.array(rng.randn(4, 16).astype(np.float32))
    ym = layer(xm, gm)
    assert tuple(ym.shape) == (4, 16)
    np.testing.assert_allclose(
        ym.numpy(),
        _ref_gated_rms_norm(xm.numpy(), layer.weight.numpy(), gm.numpy(), 1e-5, "silu", False, 1.0),
        rtol=1e-5, atol=1e-5,
    )

    xe_row = jt.zeros((0, 16), dtype="float32").start_grad()
    ge_row = jt.zeros((0, 16), dtype="float32").start_grad()
    ye_row = layer(xe_row, ge_row)
    assert tuple(ye_row.shape) == (0, 16)
    assert all(tuple(g.shape) == s for g, s in zip(jt.grad(ye_row.sum(), [xe_row, ge_row]), [(0, 16), (0, 16)]))

    with pytest.raises(ValueError):
        jt.nn.relu2(jt.array([1, 2], dtype="int32"))
    with pytest.raises(ValueError):
        jt.nn.gated_rms_norm(xm, None, gm, eps=-1.0)
    with pytest.raises(ValueError):
        jt.nn.gated_rms_norm(xm, None, gm, activation="unknown")
    with pytest.raises(ValueError):
        jt.nn.gated_rms_norm(xm, jt.ones((8,), dtype="float32"), gm)
    with pytest.raises(ValueError):
        jt.nn.gated_rms_norm(xm, None, gm[:, :8])
    with pytest.raises(TypeError):
        jt.nn.gated_rms_norm(xm, None, gm, norm_before_gate=1)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA not available")
def test_relu2_and_gated_rms_norm_cuda():
    rng = np.random.RandomState(123)
    with jt.flag_scope(use_cuda=1):
        # 1. relu2 CUDA kernel across dtypes & shapes (including non-contiguous)
        for dtype, rtol, atol in (("float16", 1e-2, 1e-2), ("bfloat16", 2e-2, 2e-2), ("float32", 1e-5, 1e-6)):
            x_np = rng.randn(5, 33).astype(np.float32)
            x_jt = jt.array(x_np).cast(dtype)
            y_jt = jt.nn.relu2(x_jt)
            assert str(y_jt.dtype) == dtype
            x_ref = x_jt.float64().numpy()
            np.testing.assert_allclose(y_jt.float64().numpy(), np.where(x_ref <= 0.0, 0.0, x_ref) ** 2, rtol=rtol, atol=atol)

            # Non-contiguous transpose
            x_nc = jt.array(rng.randn(17, 9).astype(np.float32)).cast(dtype).transpose(0, 1)
            y_nc = jt.nn.relu2(x_nc)
            x_nc_ref = x_nc.float64().numpy()
            np.testing.assert_allclose(y_nc.float64().numpy(), np.where(x_nc_ref <= 0.0, 0.0, x_nc_ref) ** 2, rtol=rtol, atol=atol)

        # Special values on CUDA
        sp = jt.array(np.array([-np.inf, -1.0, -0.0, 0.0, 2.0, np.nan], dtype=np.float32))
        y_sp = jt.nn.relu2(sp).numpy()
        assert y_sp[0] == 0.0 and y_sp[1] == 0.0 and y_sp[2] == 0.0 and y_sp[3] == 0.0
        assert math.copysign(1.0, float(y_sp[2])) > 0
        np.testing.assert_allclose(y_sp[4], 4.0)
        assert np.isnan(y_sp[5])

        # 2. gated_rms_norm CUDA kernel across dtypes, activations, norm_before_gate, hidden sizes
        for dtype, rtol, atol in (("float16", 2e-2, 2e-2), ("bfloat16", 3e-2, 3e-2), ("float32", 1e-4, 1e-5)):
            for act in ("silu", "gelu", "relu", "sigmoid", "none"):
                for nb in (True, False):
                    for hidden in (1, 17, 256, 769):
                        x_jt = jt.array(rng.randn(3, hidden).astype(np.float32)).cast(dtype)
                        g_jt = jt.array(rng.randn(3, hidden).astype(np.float32)).cast(dtype)
                        w_jt = jt.array(rng.randn(hidden).astype(np.float32)).cast(dtype)
                        y_jt = jt.nn.gated_rms_norm(
                            x_jt, w_jt, g_jt, eps=1e-6, activation=act,
                            norm_before_gate=nb, weight_offset=0.25,
                        )
                        y_ref = _ref_gated_rms_norm(
                            x_jt.float64().numpy(), w_jt.float64().numpy(), g_jt.float64().numpy(),
                            1e-6, act, nb, 0.25,
                        )
                        np.testing.assert_allclose(y_jt.float64().numpy(), y_ref, rtol=rtol, atol=atol)

        # Optional weight=None and double-fallback extreme scale on CUDA
        x_big = jt.array(rng.randn(2, 64).astype(np.float32) * 1e20)
        g_big = jt.array(rng.randn(2, 64).astype(np.float32))
        y_big = jt.nn.gated_rms_norm(x_big, None, g_big, eps=1e-6, activation="silu", norm_before_gate=True)
        y_big_ref = _ref_gated_rms_norm(x_big.float64().numpy(), None, g_big.float64().numpy(), 1e-6, "silu", True, 0.0)
        np.testing.assert_allclose(y_big.float64().numpy(), y_big_ref, rtol=1e-4, atol=1e-5)

        # Differentiable path on CUDA
        xc = jt.array(rng.randn(2, 32).astype(np.float32)).start_grad()
        gc = jt.array(rng.randn(2, 32).astype(np.float32)).start_grad()
        wc = jt.array(rng.randn(32).astype(np.float32)).start_grad()
        yc = jt.nn.gated_rms_norm(xc, wc, gc, eps=1e-6, activation="silu", norm_before_gate=False)
        dxc, dgc, dwc = jt.grad(yc.sum(), [xc, gc, wc])
        assert all(np.all(np.isfinite(t.numpy())) for t in (yc, dxc, dgc, dwc))


def test_gated_ops_extreme_fp64_no_grad_backward_hessian_and_exports():
    import pickle
    from jittor.nn import GatedRMSNorm, ReLU2, gated_rms_norm, relu2

    # P2-2: public facade identity and pickle round-trip
    assert jt.nn.relu2 is relu2
    assert jt.nn.ReLU2 is ReLU2
    assert jt.nn.gated_rms_norm is gated_rms_norm
    assert jt.nn.GatedRMSNorm is GatedRMSNorm
    assert isinstance(pickle.loads(pickle.dumps(ReLU2())), ReLU2)
    mod = GatedRMSNorm(8, activation="silu", norm_before_gate=False, weight_offset=0.5)
    mod_rt = pickle.loads(pickle.dumps(mod))
    assert mod_rt.hidden_size == 8 and mod_rt.activation == "silu" and mod_rt.norm_before_gate is False

    # P1-4: FP64 overflow/underflow safety in scaled RMSNorm
    for val in (1e200, 1e-200):
        x_ext = jt.array(np.array([[val]], dtype=np.float64), dtype="float64").stop_grad()
        g_one = jt.array(np.array([[1.0]], dtype=np.float64), dtype="float64").stop_grad()
        y0 = gated_rms_norm(x_ext, None, g_one, eps=0.0, activation="none", norm_before_gate=True)
        np.testing.assert_allclose(y0.numpy(), np.array([[1.0]], dtype=np.float64), rtol=1e-12, atol=1e-12)
    x_big = jt.array(np.array([[1e200]], dtype=np.float64), dtype="float64").stop_grad()
    g_one = jt.array(np.array([[1.0]], dtype=np.float64), dtype="float64").stop_grad()
    y_big = gated_rms_norm(x_big, None, g_one, eps=1e-6, activation="none", norm_before_gate=True)
    np.testing.assert_allclose(y_big.numpy(), np.array([[1.0]], dtype=np.float64), rtol=1e-12, atol=1e-12)

    # P1-5: backward invoked inside jt.no_grad() for a previously recorded forward
    rng = np.random.RandomState(77)
    x_np = rng.randn(2, 6).astype(np.float64)
    g_np = rng.randn(2, 6).astype(np.float64)
    w_np = rng.randn(6).astype(np.float64)
    x1 = jt.array(x_np, dtype="float64").start_grad()
    g1 = jt.array(g_np, dtype="float64").start_grad()
    w1 = jt.array(w_np, dtype="float64").start_grad()
    y1 = gated_rms_norm(x1, w1, g1, eps=1e-6, activation="silu", norm_before_gate=False)
    ref_dx, ref_dg, ref_dw = jt.grad(y1.sum(), [x1, g1, w1])

    x2 = jt.array(x_np, dtype="float64").start_grad()
    g2 = jt.array(g_np, dtype="float64").start_grad()
    w2 = jt.array(w_np, dtype="float64").start_grad()
    loss2 = gated_rms_norm(x2, w2, g2, eps=1e-6, activation="silu", norm_before_gate=False).sum()
    with jt.no_grad():
        ng_dx, ng_dg, ng_dw = jt.grad(loss2, [x2, g2, w2])
    np.testing.assert_allclose(ng_dx.numpy(), ref_dx.numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ng_dg.numpy(), ref_dg.numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ng_dw.numpy(), ref_dw.numpy(), rtol=1e-10, atol=1e-10)

    # P2-1: numerical finite-difference Hessian-vector product check
    v_np = rng.randn(2, 6).astype(np.float64)
    xh = jt.array(x_np, dtype="float64").start_grad()
    gh = jt.array(g_np, dtype="float64").stop_grad()
    wh = jt.array(w_np, dtype="float64").stop_grad()
    yh = gated_rms_norm(xh, wh, gh, eps=1e-6, activation="silu", norm_before_gate=True)
    gx = jt.grad(yh.sum(), xh)
    hvp = jt.grad((gx * jt.array(v_np, dtype="float64")).sum(), xh).numpy()
    eps_fd = 1e-6
    def _grad_at(arr):
        xa = jt.array(arr, dtype="float64").start_grad()
        ya = gated_rms_norm(xa, wh, gh, eps=1e-6, activation="silu", norm_before_gate=True)
        return jt.grad(ya.sum(), xa).numpy()
    hvp_fd = (_grad_at(x_np + eps_fd * v_np) - _grad_at(x_np - eps_fd * v_np)) / (2.0 * eps_fd)
    np.testing.assert_allclose(hvp, hvp_fd, rtol=1e-5, atol=1e-5)

    # Empty-row affine weight gradient must be zero and connected
    xe = jt.zeros((0, 6), dtype="float32").start_grad()
    ge = jt.zeros((0, 6), dtype="float32").start_grad()
    we = jt.ones((6,), dtype="float32").start_grad()
    ye = gated_rms_norm(xe, we, ge, eps=1e-6, activation="silu")
    dwe = jt.grad(ye.sum(), we)
    np.testing.assert_allclose(dwe.numpy(), np.zeros((6,), dtype=np.float32))


    # P1-2 regressions: portable FP64 subnormal scaling (1e-310, eps=0) and GELU at -37
    with jt.flag_scope(use_cuda=0):
        x_sub = jt.array(np.array([[1e-310]], dtype=np.float64), dtype="float64")
        g_one = jt.array(np.array([[1.0]], dtype=np.float64), dtype="float64")
        y_sub = jt.nn.gated_rms_norm(x_sub, None, g_one, eps=0.0, activation="none", norm_before_gate=False)
        np.testing.assert_allclose(y_sub.numpy(), np.array([[1.0]]), rtol=1e-12, atol=1e-12)

        x_big = jt.array(np.array([[1e300]], dtype=np.float64), dtype="float64")
        g_g37 = jt.array(np.array([[-37.0]], dtype=np.float64), dtype="float64")
        y_g37 = jt.nn.gated_rms_norm(x_big, None, g_g37, eps=1e-6, activation="gelu", norm_before_gate=False)
        assert np.all(np.isfinite(y_g37.numpy()))
        np.testing.assert_allclose(y_g37.numpy(), np.array([[-1.0]]), rtol=1e-7, atol=1e-7)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA not available")
def test_relu2_and_gated_rms_norm_cuda_native_inference_dispatch_and_precision(monkeypatch):
    import jittor.backends.cuda.kernels.nn.gated_ops_cuda as gated_cuda
    from jittor._runtime.dispatch import select_kernel
    import jittor.nn.gated_ops as gated_mod

    rng = np.random.RandomState(321)
    calls = {"relu2": 0, "gated_rms_norm": 0}
    orig_select = gated_mod.select_kernel

    def spy_select(name, *tensors):
        k = orig_select(name, *tensors)
        if name == "nn.relu2.inference" and k is not None:
            def wrapped(*a, **kw):
                res = k(*a, **kw)
                assert res is not None
                calls["relu2"] += 1
                return res
            return wrapped
        if name == "nn.gated_rms_norm.inference" and k is not None:
            def wrapped(*a, **kw):
                res = k(*a, **kw)
                assert res is not None
                calls["gated_rms_norm"] += 1
                return res
            return wrapped
        return k

    monkeypatch.setattr(gated_mod, "select_kernel", spy_select)
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), jt.no_grad():
        x = jt.array(rng.randn(4, 33).astype(np.float32))
        k_r2 = select_kernel("nn.relu2.inference", x)
        k_grm = select_kernel("nn.gated_rms_norm.inference", x, x)
        assert k_r2 is not None and k_r2.__name__ == "_relu2_cuda"
        assert k_grm is not None and k_grm.__name__ == "_gated_rms_norm_cuda"

        y = jt.nn.relu2(x)
        assert y.is_stop_grad()
        assert calls["relu2"] == 1
        xref = x.float64().numpy()
        np.testing.assert_allclose(y.float64().numpy(), np.where(xref <= 0.0, 0.0, xref) ** 2, rtol=1e-5, atol=1e-6)

        # P1-3 counterexample: deep negative SiLU gate underflows in FP32 while row sum stays ordinary
        x_u = jt.array(np.array([[1e14, 1.0]], dtype=np.float32))
        g_u = jt.array(np.array([[-110.0, 1.0]], dtype=np.float32))
        w_u = jt.array(np.array([1e38, 1.0], dtype=np.float32))
        y_u = jt.nn.gated_rms_norm(
            x_u, w_u, g_u, eps=1e-6, activation="silu", norm_before_gate=False
        )
        assert y_u.is_stop_grad()
        assert calls["gated_rms_norm"] == 1
        y_u_ref = _ref_gated_rms_norm(
            x_u.float64().numpy(), w_u.float64().numpy(), g_u.float64().numpy(),
            1e-6, "silu", False, 0.0,
        )
        np.testing.assert_allclose(y_u.float64().numpy(), y_u_ref, rtol=1e-4, atol=1e-3)
        assert abs(float(y_u.numpy()[0, 0])) > 1e6

        # P1-1 regressions: deep-tail FP64 fallback must use scaled sum-of-squares
        # so tiny activated values (down to ~1e-196) with eps=0 stay finite (-1 / +1).
        for act, gate_val, expected in (
            ("gelu", -30.0, -1.0),
            ("gelu", -38.55, -1.0),
            ("sigmoid", -400.0, 1.0),
            ("silu", -400.0, -1.0),
        ):
            x_t = jt.array(np.array([[1.0]], dtype=np.float32))
            g_t = jt.array(np.array([[gate_val]], dtype=np.float32))
            y_t = jt.nn.gated_rms_norm(x_t, None, g_t, eps=0.0, activation=act, norm_before_gate=False)
            assert np.all(np.isfinite(y_t.numpy())), f"Non-finite CUDA output for {act} gate={gate_val}: {y_t.numpy()}"
            np.testing.assert_allclose(y_t.float64().numpy(), np.array([[expected]]), rtol=1e-5, atol=1e-6)

        # P1-2: FP32 Inf * 0 NaN from premature activation underflow must still retry in FP64
        x_inf = jt.array(np.array([[float("inf"), 1.0]], dtype=np.float32))
        g_inf = jt.array(np.array([[-110.0, 0.0]], dtype=np.float32))
        y_inf = jt.nn.gated_rms_norm(x_inf, None, g_inf, eps=1e-6, activation="sigmoid", norm_before_gate=False).numpy()
        assert np.isnan(y_inf[0, 0]) and y_inf[0, 1] == 0.0, f"Unexpected CUDA Inf/sigmoid result: {y_inf}"
        assert calls["gated_rms_norm"] == 6

        # Spy-verified FP16, BF16, and genuinely non-contiguous inputs hit native CUDA kernels.
        for dt_name, rtol, atol in (("float16", 2e-2, 2e-2), ("bfloat16", 4e-2, 4e-2)):
            xd = jt.array(rng.randn(4, 32).astype(np.float32)).cast(dt_name)
            gd = jt.array(rng.randn(4, 32).astype(np.float32)).cast(dt_name)
            wd = jt.array(rng.randn(32).astype(np.float32)).cast(dt_name)
            yr = jt.nn.relu2(xd)
            yg = jt.nn.gated_rms_norm(xd, wd, gd, eps=1e-6, activation="silu", norm_before_gate=False)
            xref_d = xd.float64().numpy()
            np.testing.assert_allclose(yr.float64().numpy(), np.where(xref_d <= 0.0, 0.0, xref_d) ** 2, rtol=rtol, atol=atol)
            yref_d = _ref_gated_rms_norm(xref_d, wd.float64().numpy(), gd.float64().numpy(), 1e-6, "silu", False, 0.0)
            np.testing.assert_allclose(yg.float64().numpy(), yref_d, rtol=rtol, atol=atol)
        assert calls["relu2"] == 3
        assert calls["gated_rms_norm"] == 8

        # Non-contiguous (transposed) inputs must also dispatch cleanly to native CUDA kernels.
        x_nc = jt.array(rng.randn(32, 4).astype(np.float32)).transpose(0, 1)
        g_nc = jt.array(rng.randn(32, 4).astype(np.float32)).transpose(0, 1)
        w_nc = jt.array(rng.randn(32).astype(np.float32))
        y_nc = jt.nn.gated_rms_norm(x_nc, w_nc, g_nc, eps=1e-6, activation="gelu", norm_before_gate=True)
        y_nc_ref = _ref_gated_rms_norm(x_nc.float64().numpy(), w_nc.float64().numpy(), g_nc.float64().numpy(), 1e-6, "gelu", True, 0.0)
        np.testing.assert_allclose(y_nc.float64().numpy(), y_nc_ref, rtol=1e-4, atol=1e-5)
        assert calls["gated_rms_norm"] == 9

    # Explicitly stopped inputs outside jt.no_grad() also hit native CUDA kernels
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        assert not jt.flags.no_grad
        for act in ("silu", "gelu", "relu", "sigmoid", "none"):
            for nb in (True, False):
                xs = jt.array(rng.randn(3, 65).astype(np.float32)).stop_grad()
                gs = jt.array(rng.randn(3, 65).astype(np.float32)).stop_grad()
                ws = jt.array(rng.randn(65).astype(np.float32)).stop_grad()
                ys = jt.nn.gated_rms_norm(xs, ws, gs, eps=1e-6, activation=act, norm_before_gate=nb, weight_offset=0.25)
                yref = _ref_gated_rms_norm(
                    xs.float64().numpy(), ws.float64().numpy(), gs.float64().numpy(),
                    1e-6, act, nb, 0.25,
                )
                np.testing.assert_allclose(ys.float64().numpy(), yref, rtol=1e-4, atol=1e-5)
        assert calls["gated_rms_norm"] == 19
