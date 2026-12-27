import numpy as np
import pytest
import jittor as jt
from jittor._runtime.dispatch import backend_op, override_kernel


def _skip_if_no_cuda():
    if not jt.has_cuda:
        pytest.skip("CUDA not available")


def _misaligned_view(x_dev):
    x_sync = x_dev.detach().sync()
    prefix = jt.zeros((1,), dtype=x_sync.dtype)
    base = jt.concat([prefix, x_sync.reshape((-1,))], dim=0).sync()
    strides = []
    stride = 1
    for s in reversed(x_sync.shape):
        strides.append(stride)
        stride *= int(s)
    strides.reverse()
    v = base._strided_view(tuple(int(s) for s in x_sync.shape), tuple(strides), 1).sync()
    assert v._storage_address % 16 != 0
    return v


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_relu6_and_hardtanh_direct_lazy_boundary_and_nan_grad(dtype):
    """Verify direct-exec vs graph parity, NaN propagation, and exact boundary/NaN gradients."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        vals = np.array(
            [-10.0, -2.5, -0.0, 0.0, 0.5, 3.0, 5.9, 6.0, 6.1, 100.0, float("nan"), float("-inf"), float("inf")],
            dtype=np.float32,
        )
        x = jt.array(vals).cast(dtype).sync().stop_grad()
        y_direct = jt.nn.relu6(x)
        y_lazy = jt.nn.relu6(x + 0.0)
        assert y_direct.is_finished and y_direct.location() == "device"
        assert not y_lazy.is_finished

        out_d = np.asarray(y_direct.float32().numpy())
        out_l = np.asarray(y_lazy.float32().numpy())
        xr = np.asarray(x.float32().numpy())
        ref = np.clip(xr, 0.0, 6.0)
        np.testing.assert_array_equal(np.isnan(out_d), np.isnan(ref))
        np.testing.assert_array_equal(np.isnan(out_l), np.isnan(ref))
        valid = ~np.isnan(ref)
        rtol, atol = (1e-5, 1e-5) if dtype == "float32" else (1e-2, 1e-2)
        np.testing.assert_allclose(out_d[valid], ref[valid], rtol=rtol, atol=atol)
        np.testing.assert_allclose(out_d[valid], out_l[valid], rtol=0.0, atol=0.0)

        # relu6 boundary subgradients: x <= 0 -> 0, 0 < x < 6 -> 1, x >= 6 -> 0
        g_vals = np.array([-3.0, 0.0, 0.5, 3.25, 6.0, 9.0], dtype=np.float32)
        xg = jt.array(g_vals).cast(dtype).sync().start_grad()
        yg = jt.nn.relu6(xg)
        gx = np.asarray(jt.grad(yg.sum(), xg).float32().numpy())
        g_ref = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(gx, g_ref, rtol=rtol, atol=atol)

        # hardtanh exact boundary & NaN gradient parity with jt.clamp (bounds -1.5, 2.5 INCLUDED!)
        ht_vals = np.array([-3.0, -1.5, 0.0, 2.5, 4.0, float("nan")], dtype=np.float32)
        xh = jt.array(ht_vals).cast(dtype).sync().stop_grad()
        yh_d = jt.nn.hardtanh(xh, -1.5, 2.5)
        yh_l = jt.nn.hardtanh(xh + 0.0, -1.5, 2.5)
        assert yh_d.is_finished and not yh_l.is_finished
        out_hd = np.asarray(yh_d.float32().numpy())
        out_hl = np.asarray(yh_l.float32().numpy())
        np.testing.assert_array_equal(np.isnan(out_hd), np.isnan(out_hl))
        v_h = ~np.isnan(out_hl)
        np.testing.assert_allclose(out_hd[v_h], out_hl[v_h], rtol=0.0, atol=0.0)

        xh_g = jt.array(ht_vals).cast(dtype).sync().start_grad()
        xh_c = jt.array(ht_vals).cast(dtype).sync().start_grad()
        g_ht = np.asarray(jt.grad(jt.nn.hardtanh(xh_g, -1.5, 2.5).sum(), xh_g).float32().numpy())
        g_cl = np.asarray(jt.grad(jt.clamp(xh_c, min_v=-1.5, max_v=2.5).sum(), xh_c).float32().numpy())
        np.testing.assert_allclose(g_ht, g_cl, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_unified_activations_binary_silu_glu_prelu_direct_and_analytical_grad(dtype):
    """Verify direct-exec is_finished, misaligned views, analytical grads, binary_ext, 2-arg silu, per-channel prelu, non-last-dim glu."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(2026)
        arr = rng.uniform(-2.5, 2.5, size=(16, 128)).astype(np.float32)
        x = _misaligned_view(jt.array(arr).cast(dtype)).stop_grad()
        xr = np.asarray(x.float32().numpy(), dtype=np.float64)
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2.5e-2, 2.5e-2)

        sig = 1.0 / (1.0 + np.exp(-xr))
        sp = np.where(xr > 20.0, xr, np.log1p(np.exp(np.minimum(xr, 20.0))))
        cases = [
            ("silu", lambda t: jt.nn.silu(t), xr * sig, sig * (1.0 + xr * (1.0 - sig))),
            ("leaky_relu", lambda t: jt.nn.leaky_relu(t, 0.2), np.where(xr >= 0, xr, 0.2 * xr), np.where(xr > 0, 1.0, 0.2)),
            ("elu", lambda t: jt.nn.elu(t, 1.2), np.where(xr > 0, xr, 1.2 * np.expm1(np.minimum(xr, 0.0))), np.where(xr > 0, 1.0, 1.2 * np.exp(np.minimum(xr, 0.0)))),
            ("softplus", lambda t: jt.nn.softplus(t), sp, sig),
            ("mish", lambda t: jt.nn.mish(t), xr * np.tanh(sp), np.tanh(sp) + xr * sig * (1.0 - np.tanh(sp) ** 2)),
            ("hardswish", lambda t: jt.nn.hardswish(t), xr * np.clip(xr + 3.0, 0.0, 6.0) / 6.0,
             np.where(xr <= -3.0, 0.0, np.where(xr >= 3.0, 1.0, (2.0 * xr + 3.0) / 6.0))),
            ("hardsigmoid", lambda t: jt.nn.hardsigmoid(t), np.clip(xr + 3.0, 0.0, 6.0) / 6.0,
             np.where((xr > -3.0) & (xr < 3.0), 1.0 / 6.0, 0.0)),
        ]
        for name, fn, ref_y, ref_g in cases:
            yd = fn(x)
            yl = fn(x + 0.0)
            assert yd.is_finished and yd.location() == "device", f"{name} did not direct-exec"
            assert not yl.is_finished, f"{name} lazy unexpectedly finished"
            np.testing.assert_allclose(np.asarray(yd.float32().numpy()), ref_y.astype(np.float32), rtol=rtol, atol=atol, err_msg=name)
            np.testing.assert_allclose(np.asarray(yd.float32().numpy()), np.asarray(yl.float32().numpy()), rtol=rtol, atol=atol, err_msg=f"{name}:direct_vs_lazy")

            xt = jt.array(xr[:4, :32].astype(np.float32)).cast(dtype).sync().start_grad()
            yt = fn(xt)
            assert not yt.is_finished
            gx = np.asarray(jt.grad(yt.sum(), xt).float32().numpy())
            np.testing.assert_allclose(gx, ref_g[:4, :32].astype(np.float32), rtol=rtol, atol=atol, err_msg=f"{name}:grad")

        # binary_ext (atan2) direct & lazy
        arr2 = rng.uniform(-2.5, 2.5, size=(16, 128)).astype(np.float32)
        y2 = jt.array(arr2).cast(dtype).sync().stop_grad()
        y2r = np.asarray(y2.float32().numpy(), dtype=np.float64)
        bext = backend_op("binary_ext")
        at_d = bext(x, y2, 1)
        at_l = bext(x + 0.0, y2, 1)
        assert at_d.is_finished and not at_l.is_finished
        np.testing.assert_allclose(np.asarray(at_d.float32().numpy()), np.arctan2(xr, y2r).astype(np.float32), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(at_l.float32().numpy()), np.arctan2(xr, y2r).astype(np.float32), rtol=rtol, atol=atol)

        # 2-arg silu (silu_mul) direct & lazy
        bsilu = backend_op("silu")
        sm_d = bsilu(x, y2)
        sm_l = bsilu(x + 0.0, y2)
        assert sm_d.is_finished and not sm_l.is_finished
        np.testing.assert_allclose(np.asarray(sm_d.float32().numpy()), (xr * sig * y2r).astype(np.float32), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(sm_l.float32().numpy()), (xr * sig * y2r).astype(np.float32), rtol=rtol, atol=atol)

        # Per-channel PReLU (3D)
        x3_np = rng.uniform(-2.0, 2.0, size=(2, 8, 16)).astype(np.float32)
        w8_np = rng.uniform(0.05, 0.5, size=(8,)).astype(np.float32)
        x3 = jt.array(x3_np).cast(dtype).sync().stop_grad()
        w8 = jt.array(w8_np).cast(dtype).sync().stop_grad()
        x3r = np.asarray(x3.float32().numpy(), dtype=np.float64)
        w8r = np.asarray(w8.float32().numpy(), dtype=np.float64)[None, :, None]
        yp_d = jt.nn.prelu(x3, w8)
        yp_l = jt.nn.prelu(x3 + 0.0, w8)
        assert yp_d.is_finished and not yp_l.is_finished
        np.testing.assert_allclose(np.asarray(yp_d.float32().numpy()), np.where(x3r >= 0, x3r, w8r * x3r).astype(np.float32), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(yp_l.float32().numpy()), np.where(x3r >= 0, x3r, w8r * x3r).astype(np.float32), rtol=rtol, atol=atol)

        # Non-last-dim GLU (dim=1 on 3D)
        yg_d = jt.nn.glu(x3, dim=1)
        yg_l = jt.nn.glu(x3 + 0.0, dim=1)
        assert yg_d.is_finished and not yg_l.is_finished
        a3, b3 = x3r[:, :4, :], x3r[:, 4:, :]
        np.testing.assert_allclose(np.asarray(yg_d.float32().numpy()), (a3 / (1.0 + np.exp(-b3))).astype(np.float32), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(yg_l.float32().numpy()), (a3 / (1.0 + np.exp(-b3))).astype(np.float32), rtol=rtol, atol=atol)


def test_0d_mixed_dtype_promotion_and_silu_nhwc_and_pending_operand_tag():
    """Verify P1-4 (0D _is_scalar parity), P1-2 (NHWC channels-last silu), P1-3 (pending no-grad _jt_silu_operand)."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error", amp_reg=0):
        # P1-4: 0D direct-exec vs graph mixed-dtype promotion with fp16
        s = jt.array(np.array(1.5, dtype=np.float32)).sync().stop_grad()
        h = jt.array(np.array([1.0, 2.0], dtype=np.float16)).sync().stop_grad()
        for fn in (jt.nn.relu6, jt.nn.silu, jt.nn.elu, jt.nn.mish):
            d0 = fn(s)
            l0 = fn(s + 0.0)
            assert d0.is_finished and not l0.is_finished
            assert str((d0 + h).dtype) == str((l0 + h).dtype)

        # P1-2 & P1-3 under no_grad
        with jt.no_grad():
            x_nhwc_base = jt.full((2, 17, 17, 16), 1.0, dtype="bfloat16").sync()
            x_nhwc = x_nhwc_base._storage_permute((0, 3, 1, 2))
            out_nhwc = jt.nn.silu(x_nhwc)
            assert not out_nhwc._storage_is_contiguous()
            assert tuple(out_nhwc._storage_strides()) == (4624, 1, 272, 16)

            # Pending non-elementwise producer (matmul) under no_grad keeps _jt_silu_operand tag
            dev = jt.current_device()
            a = jt.ones((32, 64), dtype="bfloat16").to_device(dev).sync()
            b = jt.ones((64, 64), dtype="bfloat16").to_device(dev).sync()
            mm = jt.matmul(a, b)
            assert mm.placement_backend == 1 and not mm.is_finished
            s_out = jt.nn.silu(mm)
            assert not s_out.is_finished
            tag = getattr(s_out, "_jt_silu_operand", None)
            assert tag is not None and tag[0] is mm

            # Empty tensor fallback & hardtanh NaN-bound check
            xe = jt.zeros((0, 8), dtype="float32").sync()
            assert jt.nn.relu6(xe).shape == (0, 8)
            assert jt.nn.silu(xe).shape == (0, 8)
            assert jt.nn.glu(xe, dim=-1).shape == (0, 4)
            x1 = jt.array(np.array([1.0], dtype=np.float32)).sync()
            assert np.isnan(np.asarray(jt.nn.hardtanh(x1, float("nan"), 2.5).numpy())).all()


def test_activation_custom_overrides_preserved():
    """Custom CUDA overrides on nn.leaky_relu and nn.silu must still take precedence."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x = jt.array(np.array([-1.0, 2.0], dtype=np.float32)).sync().stop_grad()
        seen = []

        def fake_leaky(inp, scale=0.01, inplace=False):
            seen.append("leaky")
            return jt.full_like(inp, 42.0)

        def fake_silu(inp, inplace=False):
            seen.append("silu")
            return jt.full_like(inp, 99.0)

        with override_kernel("nn.leaky_relu", "cuda", fake_leaky):
            out = jt.nn.leaky_relu(x, 0.1)
            np.testing.assert_allclose(np.asarray(out.numpy()), np.array([42.0, 42.0], dtype=np.float32))
        with override_kernel("nn.silu", "cuda", fake_silu):
            out = jt.nn.silu(x)
            np.testing.assert_allclose(np.asarray(out.numpy()), np.array([99.0, 99.0], dtype=np.float32))
        assert seen == ["leaky", "silu"]
