"""CUDA regression tests for vectorized FastSiluOp backward (silu & fused silu_mul)."""
import unittest
import numpy as np
import jittor as jt
from jittor._runtime import forbid_backend_fallbacks


def _ref_silu_bwd_f64(x, dout):
    x = np.asarray(x, dtype=np.float64)
    dout = np.asarray(dout, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        sig = 1.0 / (1.0 + np.exp(-x))
        dsilu = np.where(x < -88.0, 0.0, sig * (1.0 + x * (1.0 - sig)))
        return dout * dsilu


def _ref_silu_d2_f64(x, dout, g2):
    x = np.asarray(x, dtype=np.float64)
    dout = np.asarray(dout, dtype=np.float64)
    g2 = np.asarray(g2, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        sig = 1.0 / (1.0 + np.exp(-x))
        oms = 1.0 - sig
        d2 = np.where(x < -88.0, 0.0, sig * oms * (2.0 + x * (1.0 - 2.0 * sig)))
        return g2 * dout * d2


def _ref_silu_mul_bwd_f64(x, y, dout):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dout = np.asarray(dout, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        sig = 1.0 / (1.0 + np.exp(-x))
        dsilu = np.where(x < -88.0, 0.0, sig * (1.0 + x * (1.0 - sig)))
        dx = (dout * y) * dsilu
        dy = dout * (x * sig)
        return dx, dy


def _to_cuda(arr, dt, grad=False):
    v = jt.array(arr).cast(dt).copy()
    v = v.start_grad() if grad else v.stop_grad()
    v.sync(True)
    return v


@unittest.skipUnless(jt.has_cuda, "requires CUDA")
class TestFastSiluGradVec8Cuda(unittest.TestCase):
    def test_silu_and_silu_mul_parity_aligned_tails_and_empty(self):
        rng = np.random.default_rng(20261226)
        lengths = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 4096]
        dtypes = [
            (jt.float32, 1e-5),
            (jt.float16, 1.5e-2),
            (jt.bfloat16, 3.5e-2),
        ]
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            for dt, tol in dtypes:
                for n in lengths:
                    with self.subTest(dtype=str(dt), n=n):
                        x_np = rng.uniform(-6.0, 6.0, size=(n,)).astype(np.float32)
                        y_np = rng.uniform(-3.0, 3.0, size=(n,)).astype(np.float32)
                        d_np = rng.uniform(-2.0, 2.0, size=(n,)).astype(np.float32)

                        x = _to_cuda(x_np, dt, grad=True)
                        y = _to_cuda(y_np, dt, grad=True)
                        d = _to_cuda(d_np, dt, grad=False)

                        xq = x.float32().numpy()
                        yq = y.float32().numpy()
                        dq = d.float32().numpy()

                        # Direct vectorized backward ops (modes 1, 2, 3)
                        dx1 = jt.core.ops.fast_silu(x, d, 1)
                        dx2 = jt.core.ops.fast_silu(x, d, y, 2)
                        dy3 = jt.core.ops.fast_silu(x, d, 3)
                        jt.sync([dx1, dx2, dy3])

                        ref_dx1 = _ref_silu_bwd_f64(xq, dq)
                        ref_dx2, ref_dy3 = _ref_silu_mul_bwd_f64(xq, yq, dq)

                        self.assertEqual(dx1.dtype, dt)
                        self.assertEqual(dx2.dtype, dt)
                        self.assertEqual(dy3.dtype, dt)
                        np.testing.assert_allclose(dx1.float32().numpy(), ref_dx1, rtol=tol, atol=tol)
                        np.testing.assert_allclose(dx2.float32().numpy(), ref_dx2, rtol=tol, atol=tol)
                        np.testing.assert_allclose(dy3.float32().numpy(), ref_dy3, rtol=tol, atol=tol)

                        # Mixed fp32 dout with fp16/bf16 x, y (exercises df32_vec8 path)
                        if dt in (jt.float16, jt.bfloat16):
                            df32 = _to_cuda(d_np, jt.float32, grad=False)
                            df32q = df32.numpy()
                            m_dx1 = jt.core.ops.fast_silu(x, df32, 1)
                            m_dx2 = jt.core.ops.fast_silu(x, df32, y, 2)
                            m_dy3 = jt.core.ops.fast_silu(x, df32, 3)
                            jt.sync([m_dx1, m_dx2, m_dy3])
                            ref_m1 = _ref_silu_bwd_f64(xq, df32q)
                            ref_m2, ref_m3 = _ref_silu_mul_bwd_f64(xq, yq, df32q)
                            np.testing.assert_allclose(m_dx1.float32().numpy(), ref_m1, rtol=tol, atol=tol)
                            np.testing.assert_allclose(m_dx2.float32().numpy(), ref_m2, rtol=tol, atol=tol)
                            np.testing.assert_allclose(m_dy3.float32().numpy(), ref_m3, rtol=tol, atol=tol)

                        # Autograd path via jt.grad on FastSiluOp(x) and FastSiluOp(x, y)
                        if n > 0:
                            out1 = jt.core.ops.fast_silu(x)
                            (gx1,) = jt.grad((out1 * d).sum(), [x])
                            out2 = jt.core.ops.fast_silu(x, y)
                            gx2, gy2 = jt.grad((out2 * d).sum(), [x, y])
                            jt.sync([gx1, gx2, gy2])
                            np.testing.assert_allclose(gx1.float32().numpy(), ref_dx1, rtol=tol, atol=tol)
                            np.testing.assert_allclose(gx2.float32().numpy(), ref_dx2, rtol=tol, atol=tol)
                            np.testing.assert_allclose(gy2.float32().numpy(), ref_dy3, rtol=tol, atol=tol)

    def test_unaligned_offsets_and_non_contiguous_inputs(self):
        rng = np.random.default_rng(7711)
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            for dt, tol in ((jt.float32, 1e-5), (jt.float16, 1.5e-2), (jt.bfloat16, 3.5e-2)):
                # 1. Offset slices (deliberately misaligned pointers: 1, 2, 3, 5, 7 elements)
                base_x = _to_cuda(rng.uniform(-5.0, 5.0, size=(257,)).astype(np.float32), dt, grad=False)
                base_y = _to_cuda(rng.uniform(-3.0, 3.0, size=(257,)).astype(np.float32), dt, grad=False)
                base_d = _to_cuda(rng.uniform(-2.0, 2.0, size=(257,)).astype(np.float32), dt, grad=False)
                base_df32 = _to_cuda(rng.uniform(-2.0, 2.0, size=(257,)).astype(np.float32), jt.float32, grad=False)
                for off in (1, 2, 3, 5, 7):
                    xs = base_x[off : off + 131]
                    ys = base_y[off : off + 131]
                    ds = base_d[off : off + 131]
                    dx1 = jt.core.ops.fast_silu(xs, ds, 1)
                    dx2 = jt.core.ops.fast_silu(xs, ds, ys, 2)
                    dy3 = jt.core.ops.fast_silu(xs, ds, 3)
                    jt.sync([dx1, dx2, dy3])
                    xq, yq, dq = xs.float32().numpy(), ys.float32().numpy(), ds.float32().numpy()
                    np.testing.assert_allclose(dx1.float32().numpy(), _ref_silu_bwd_f64(xq, dq), rtol=tol, atol=tol)
                    r2, r3 = _ref_silu_mul_bwd_f64(xq, yq, dq)
                    np.testing.assert_allclose(dx2.float32().numpy(), r2, rtol=tol, atol=tol)
                    np.testing.assert_allclose(dy3.float32().numpy(), r3, rtol=tol, atol=tol)
                    if dt in (jt.float16, jt.bfloat16):
                        dfs = base_df32[off : off + 131]
                        md1 = jt.core.ops.fast_silu(xs, dfs, 1)
                        md2 = jt.core.ops.fast_silu(xs, dfs, ys, 2)
                        md3 = jt.core.ops.fast_silu(xs, dfs, 3)
                        jt.sync([md1, md2, md3])
                        dfq = dfs.numpy()
                        np.testing.assert_allclose(md1.float32().numpy(), _ref_silu_bwd_f64(xq, dfq), rtol=tol, atol=tol)
                        mr2, mr3 = _ref_silu_mul_bwd_f64(xq, yq, dfq)
                        np.testing.assert_allclose(md2.float32().numpy(), mr2, rtol=tol, atol=tol)
                        np.testing.assert_allclose(md3.float32().numpy(), mr3, rtol=tol, atol=tol)

                # 2. Strided / transposed non-contiguous inputs
                x2d = _to_cuda(rng.uniform(-4.0, 4.0, size=(24, 38)).astype(np.float32), dt, grad=True)
                y2d = _to_cuda(rng.uniform(-3.0, 3.0, size=(24, 38)).astype(np.float32), dt, grad=True)
                d2d = _to_cuda(rng.uniform(-2.0, 2.0, size=(38, 24)).astype(np.float32), dt, grad=False)
                xt = x2d.transpose(1, 0)[:, ::2]
                yt = y2d.transpose(1, 0)[:, ::2]
                dt_s = d2d[:, ::2]
                dx_nc = jt.core.ops.fast_silu(xt, dt_s, 1)
                dxm_nc = jt.core.ops.fast_silu(xt, dt_s, yt, 2)
                dym_nc = jt.core.ops.fast_silu(xt, dt_s, 3)
                jt.sync([dx_nc, dxm_nc, dym_nc])
                xq, yq, dq = xt.float32().numpy(), yt.float32().numpy(), dt_s.float32().numpy()
                np.testing.assert_allclose(dx_nc.float32().numpy(), _ref_silu_bwd_f64(xq, dq), rtol=tol, atol=tol)
                r2, r3 = _ref_silu_mul_bwd_f64(xq, yq, dq)
                np.testing.assert_allclose(dxm_nc.float32().numpy(), r2, rtol=tol, atol=tol)
                np.testing.assert_allclose(dym_nc.float32().numpy(), r3, rtol=tol, atol=tol)

    def test_extreme_values_nan_inf_and_underflow_boundary(self):
        vals = np.array(
            [0.0, -0.0, 1.0, -1.0, 10.0, -10.0, -88.0, -88.5, -89.0, -100.0, 100.0, np.inf, -np.inf, np.nan, -50.0, 50.0],
            dtype=np.float32,
        )
        ones = np.ones_like(vals)
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            for dt in (jt.float32, jt.float16, jt.bfloat16):
                x = _to_cuda(vals, dt, grad=False)
                d = _to_cuda(ones, dt, grad=False)
                y = _to_cuda(np.full_like(vals, 2.0), dt, grad=False)
                dx1 = jt.core.ops.fast_silu(x, d, 1)
                dx2 = jt.core.ops.fast_silu(x, d, y, 2)
                dy3 = jt.core.ops.fast_silu(x, d, 3)
                jt.sync([dx1, dx2, dy3])

                g1 = dx1.float32().numpy()
                g2 = dx2.float32().numpy()
                g3 = dy3.float32().numpy()

                # -88.5, -89.0, -100.0, -inf underflow cleanly to 0.0 (no NaN)
                for idx in (7, 8, 9, 12):
                    self.assertEqual(g1[idx], 0.0, f"{dt} idx={idx} got {g1[idx]}")
                    self.assertEqual(g2[idx], 0.0, f"{dt} idx={idx} got {g2[idx]}")
                # +100.0 -> dsilu = 1.0
                self.assertAlmostEqual(float(g1[10]), 1.0, places=3)
                self.assertAlmostEqual(float(g2[10]), 2.0, places=3)
                # +inf and nan -> nan
                self.assertTrue(np.isnan(g1[11]) and np.isnan(g1[13]))
                self.assertTrue(np.isnan(g2[11]) and np.isnan(g2[13]))
                self.assertTrue(np.isnan(g3[13]))
                # 0.0 and -0.0 -> dsilu = 0.5
                self.assertAlmostEqual(float(g1[0]), 0.5, places=3)
                self.assertAlmostEqual(float(g1[1]), 0.5, places=3)

    def test_second_order_double_backward_all_modes(self):
        rng = np.random.default_rng(9001)
        x_np = rng.uniform(-4.0, 4.0, size=(3, 19)).astype(np.float32)
        y_np = rng.uniform(-2.0, 2.0, size=(3, 19)).astype(np.float32)
        d_np = rng.uniform(-2.0, 2.0, size=(3, 19)).astype(np.float32)
        g2_np = rng.uniform(-1.5, 1.5, size=(3, 19)).astype(np.float32)

        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            for dt, tol in ((jt.float32, 1e-4), (jt.float16, 2e-2), (jt.bfloat16, 5e-2)):
                # 1. Double backward through standalone FastSiluOp(x) -> bwd_mode=1
                x = _to_cuda(x_np, dt, grad=True)
                d = _to_cuda(d_np, dt, grad=True)
                g2 = _to_cuda(g2_np, dt, grad=False)
                out = jt.core.ops.fast_silu(x)
                (dx,) = jt.grad((out * d).sum(), [x], retain_graph=True)
                self.assertEqual(dx._producer_op(), "fast_silu")
                d2x, d2d = jt.grad((dx * g2).sum(), [x, d])
                jt.sync([d2x, d2d])

                xq, dq, g2q = x.float32().numpy(), d.float32().numpy(), g2.float32().numpy()
                np.testing.assert_allclose(d2x.float32().numpy(), _ref_silu_d2_f64(xq, dq, g2q), rtol=tol, atol=tol)
                np.testing.assert_allclose(d2d.float32().numpy(), _ref_silu_bwd_f64(xq, g2q), rtol=tol, atol=tol)

                # 2. Double backward through fused FastSiluOp(x, y) -> bwd_mode=2 (dx) & bwd_mode=3 (dy)
                x2 = _to_cuda(x_np, dt, grad=True)
                y2 = _to_cuda(y_np, dt, grad=True)
                d2 = _to_cuda(d_np, dt, grad=True)
                out2 = jt.core.ops.fast_silu(x2, y2)
                gx2, gy2 = jt.grad((out2 * d2).sum(), [x2, y2], retain_graph=True)
                self.assertEqual(gx2._producer_op(), "fast_silu")
                self.assertEqual(gy2._producer_op(), "fast_silu")

                # Differentiate gx2 wrt (x2, y2, d2)
                h_x, h_y, h_d = jt.grad((gx2 * g2).sum(), [x2, y2, d2], retain_graph=True)
                # Differentiate gy2 wrt (x2, d2)
                k_x, k_d = jt.grad((gy2 * g2).sum(), [x2, d2])
                jt.sync([h_x, h_y, h_d, k_x, k_d])

                x2q, y2q, d2q = x2.float32().numpy(), y2.float32().numpy(), d2.float32().numpy()
                np.testing.assert_allclose(h_x.float32().numpy(), _ref_silu_d2_f64(x2q, d2q * y2q, g2q), rtol=tol, atol=tol)
                np.testing.assert_allclose(h_y.float32().numpy(), _ref_silu_bwd_f64(x2q, g2q * d2q), rtol=tol, atol=tol)
                np.testing.assert_allclose(h_d.float32().numpy(), _ref_silu_bwd_f64(x2q, g2q * y2q), rtol=tol, atol=tol)
                np.testing.assert_allclose(k_x.float32().numpy(), _ref_silu_bwd_f64(x2q, g2q * d2q), rtol=tol, atol=tol)
                sig2 = 1.0 / (1.0 + np.exp(-x2q.astype(np.float64)))
                np.testing.assert_allclose(k_d.float32().numpy(), g2q * (x2q * sig2), rtol=tol, atol=tol)

    def test_cuda_graph_capture_and_replay(self):
        rng = np.random.default_rng(12345)
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            for dt, tol in ((jt.bfloat16, 3.5e-2), (jt.float32, 1e-5)):
                x = _to_cuda(rng.uniform(-4.0, 4.0, size=(8, 128)).astype(np.float32), dt, grad=True)
                y = _to_cuda(rng.uniform(-2.0, 2.0, size=(8, 128)).astype(np.float32), dt, grad=True)
                d = _to_cuda(rng.uniform(-2.0, 2.0, size=(8, 128)).astype(np.float32), dt, grad=False)

                def step(a, b, g):
                    dx1 = jt.core.ops.fast_silu(a, g, 1)
                    dx2 = jt.core.ops.fast_silu(a, g, b, 2)
                    dy3 = jt.core.ops.fast_silu(a, g, 3)
                    return dx1, dx2, dy3

                ref1, ref2, ref3 = step(x, y, d)
                jt.sync([ref1, ref2, ref3])
                ref = [r.float32().numpy().copy() for r in (ref1, ref2, ref3)]

                captured = jt.capture_step(step)
                try:
                    for step_i in range(7):
                        if step_i >= 4:
                            x.assign(_to_cuda(rng.uniform(-4.0, 4.0, size=(8, 128)).astype(np.float32), dt, grad=False))
                            y.assign(_to_cuda(rng.uniform(-2.0, 2.0, size=(8, 128)).astype(np.float32), dt, grad=False))
                            d.assign(_to_cuda(rng.uniform(-2.0, 2.0, size=(8, 128)).astype(np.float32), dt, grad=False))
                            jt.sync([x, y, d], device_sync=True)
                        o1, o2, o3 = captured(x, y, d)
                        jt.sync([o1, o2, o3])
                        r1, r2, r3 = step(x, y, d)
                        jt.sync([r1, r2, r3])
                        for got, exp in zip((o1, o2, o3), (r1, r2, r3)):
                            np.testing.assert_allclose(
                                got.float32().numpy(), exp.float32().numpy(), rtol=tol, atol=tol
                            )
                    self.assertGreaterEqual(
                        captured.stats.get("graph", 0),
                        1,
                        f"expected CUDA graph replay, stats={captured.stats} refused={getattr(captured, 'graph_refused', None)}",
                    )
                finally:
                    captured.invalidate()

    def test_native_jt_grad_root_broadcast_ones(self):
        rng = np.random.default_rng(4242)
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            for dt, tol in ((jt.float32, 1e-5), (jt.float16, 1.5e-2), (jt.bfloat16, 3.5e-2)):
                x = _to_cuda(rng.uniform(-4.0, 4.0, size=(17, 65)).astype(np.float32), dt, grad=True)
                y = _to_cuda(rng.uniform(-2.0, 2.0, size=(17, 65)).astype(np.float32), dt, grad=True)
                out1 = jt.core.ops.fast_silu(x)
                (gx1,) = jt.grad(out1, [x])
                out2 = jt.core.ops.fast_silu(x, y)
                gx2, gy2 = jt.grad(out2, [x, y])
                jt.sync([gx1, gx2, gy2])
                xq, yq = x.float32().numpy(), y.float32().numpy()
                ones = np.ones_like(xq)
                np.testing.assert_allclose(gx1.float32().numpy(), _ref_silu_bwd_f64(xq, ones), rtol=tol, atol=tol)
                r2, r3 = _ref_silu_mul_bwd_f64(xq, yq, ones)
                np.testing.assert_allclose(gx2.float32().numpy(), r2, rtol=tol, atol=tol)
                np.testing.assert_allclose(gy2.float32().numpy(), r3, rtol=tol, atol=tol)


    def test_strict_no_fma_around_stationary_point(self):
        """Astra #184 P1-3: non-contracting IEEE rounding around SiLU stationary point x ~= -1.278464556."""
        center = np.float32(-1.278464556)
        pts = [center]
        cur_lo = center
        cur_hi = center
        for _ in range(16):
            cur_lo = np.nextafter(cur_lo, np.float32(-np.inf))
            cur_hi = np.nextafter(cur_hi, np.float32(np.inf))
            pts.extend([cur_lo, cur_hi])
        x_np = np.array(pts, dtype=np.float32)
        d_np = np.ones_like(x_np)
        y_np = np.full_like(x_np, 1.5)

        # Strict non-FMA FP32 reference matching __fdiv_rn/__fadd_rn/__fsub_rn/__fmul_rn
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-x_np, dtype=np.float32))
        oms = np.float32(1.0) - sig
        inner = np.float32(1.0) + (x_np * oms)
        dsilu_ref = sig * inner

        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            x = _to_cuda(x_np, jt.float32, grad=False)
            d = _to_cuda(d_np, jt.float32, grad=False)
            y = _to_cuda(y_np, jt.float32, grad=False)
            dx1 = jt.core.ops.fast_silu(x, d, 1)
            dx2 = jt.core.ops.fast_silu(x, d, y, 2)
            jt.sync([dx1, dx2])
            # Allow at most 1 ULP from device expf vs host expf, zero FMA cancellation drift
            np.testing.assert_allclose(dx1.numpy(), dsilu_ref, rtol=0.0, atol=2e-7)
            np.testing.assert_allclose(dx2.numpy(), (d_np * y_np) * dsilu_ref, rtol=0.0, atol=3e-7)

    def test_mode2_compensating_scales_and_mode3_unmasked_double_backward(self):
        """Astra #184 P1-1 & P1-2: mode-2 parent associativity and mode-3 unmasked derivative."""
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            # P1-1: Mode 2 compensating scales: dout=2e20, y=1e-20, g=2e20
            x_vals = np.array([0.0, 20.0, 100.0], dtype=np.float32)
            x = _to_cuda(x_vals, jt.float32, grad=True)
            y = _to_cuda(np.full_like(x_vals, 1e-20), jt.float32, grad=True)
            d = _to_cuda(np.full_like(x_vals, 2e20), jt.float32, grad=True)
            g2 = _to_cuda(np.full_like(x_vals, 2e20), jt.float32, grad=False)

            dx2 = jt.core.ops.fast_silu(x, d, y, 2)
            hx, hd, hy = jt.grad((dx2 * g2).sum(), [x, d, y])
            jt.sync([hx, hd, hy])
            hx_np = hx.numpy()
            # x=0: (2e20 * (2e20 * 1e-20)) * 0.5 = 2e20; x=20: finite; x=100: 0.0 (never Inf/NaN!)
            self.assertTrue(np.all(np.isfinite(hx_np)), f"non-finite hx: {hx_np}")
            np.testing.assert_allclose(hx_np[0], 2e20, rtol=1e-5)
            self.assertEqual(hx_np[2], 0.0)
            self.assertTrue(np.all(np.isfinite(hd.numpy())), f"non-finite hd: {hd.numpy()}")
            # Also check mode-2 v_index==1 when x=-100, g=2e20, y=2e20 -> (g * 0.0) * y = 0.0 (never NaN)
            x_neg = _to_cuda(np.array([-100.0], dtype=np.float32), jt.float32, grad=True)
            y_big = _to_cuda(np.array([2e20], dtype=np.float32), jt.float32, grad=True)
            d_one = _to_cuda(np.array([1.0], dtype=np.float32), jt.float32, grad=True)
            g_big = _to_cuda(np.array([2e20], dtype=np.float32), jt.float32, grad=False)
            dx2_neg = jt.core.ops.fast_silu(x_neg, d_one, y_big, 2)
            (hd_neg,) = jt.grad((dx2_neg * g_big).sum(), [d_one])
            hd_neg.sync(True)
            self.assertEqual(hd_neg.numpy()[0], 0.0)

            # P1-2: Mode 3 unmasked derivative at x=-88.5 with dout=1e36 and at x=-inf
            x_m3 = _to_cuda(np.array([-88.5, -np.inf, 0.0], dtype=np.float32), jt.float32, grad=True)
            d_m3 = _to_cuda(np.array([1e36, 1.0, 2.0], dtype=np.float32), jt.float32, grad=True)
            g_m3 = _to_cuda(np.array([1.0, 1.0, 1.0], dtype=np.float32), jt.float32, grad=False)
            dy3 = jt.core.ops.fast_silu(x_m3, d_m3, 3)
            (gx_m3,) = jt.grad((dy3 * g_m3).sum(), [x_m3])
            gx_m3.sync(True)
            gx_np = gx_m3.numpy()
            # At x=-88.5, dout=1e36 -> dsilu_raw(-88.5) * 1e36 ~= -0.321326 (NOT clamped to 0!)
            np.testing.assert_allclose(gx_np[0], -0.321326, rtol=2e-2, atol=1e-3)
            self.assertTrue(np.isnan(gx_np[1]), f"expected NaN at x=-inf, got {gx_np[1]}")
            np.testing.assert_allclose(gx_np[2], 1.0, rtol=1e-5)

    def test_independent_misalignment_signed_zero_and_mixed_f32_dout_double_backward(self):
        """Astra #184 P2: independent pointer misalignment, -0.0 preservation, mixed FP32 dout 2nd-order."""
        rng = np.random.default_rng(5150)
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            # 1. Verify _to_cuda preserves -0.0 bit pattern
            nz = _to_cuda(np.array([-0.0, 0.0], dtype=np.float32), jt.float32, grad=False)
            self.assertTrue(np.signbit(nz.numpy()[0]))
            self.assertFalse(np.signbit(nz.numpy()[1]))

            # 2. Independently misaligned x, dout, y (one misaligned while others 16B aligned)
            for dt, tol in ((jt.float32, 1e-5), (jt.bfloat16, 3.5e-2)):
                bx = _to_cuda(rng.uniform(-4.0, 4.0, size=(200,)).astype(np.float32), dt, grad=False)
                bd = _to_cuda(rng.uniform(-2.0, 2.0, size=(200,)).astype(np.float32), dt, grad=False)
                by = _to_cuda(rng.uniform(-2.0, 2.0, size=(200,)).astype(np.float32), dt, grad=False)
                for ox, od, oy in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (3, 0, 5)):
                    xs = bx[ox : ox + 128]
                    ds = bd[od : od + 128]
                    ys = by[oy : oy + 128]
                    o1 = jt.core.ops.fast_silu(xs, ds, 1)
                    o2 = jt.core.ops.fast_silu(xs, ds, ys, 2)
                    o3 = jt.core.ops.fast_silu(xs, ds, 3)
                    jt.sync([o1, o2, o3])
                    xq, dq, yq = xs.float32().numpy(), ds.float32().numpy(), ys.float32().numpy()
                    np.testing.assert_allclose(o1.float32().numpy(), _ref_silu_bwd_f64(xq, dq), rtol=tol, atol=tol)
                    r2, r3 = _ref_silu_mul_bwd_f64(xq, yq, dq)
                    np.testing.assert_allclose(o2.float32().numpy(), r2, rtol=tol, atol=tol)
                    np.testing.assert_allclose(o3.float32().numpy(), r3, rtol=tol, atol=tol)

            # 3. Mixed FP32 dout with BF16/FP16 x, y double backward (preserves distinct input dtypes)
            for dt, tol in ((jt.float16, 2e-2), (jt.bfloat16, 5e-2)):
                x = _to_cuda(rng.uniform(-3.0, 3.0, size=(32,)).astype(np.float32), dt, grad=True)
                y = _to_cuda(rng.uniform(-2.0, 2.0, size=(32,)).astype(np.float32), dt, grad=True)
                d32 = _to_cuda(rng.uniform(-2.0, 2.0, size=(32,)).astype(np.float32), jt.float32, grad=True)
                g2 = _to_cuda(rng.uniform(-1.5, 1.5, size=(32,)).astype(np.float32), dt, grad=False)

                dx1 = jt.core.ops.fast_silu(x, d32, 1)
                h1x, h1d = jt.grad((dx1 * g2).sum(), [x, d32])
                dx2 = jt.core.ops.fast_silu(x, d32, y, 2)
                h2x, h2d, h2y = jt.grad((dx2 * g2).sum(), [x, d32, y])
                dy3 = jt.core.ops.fast_silu(x, d32, 3)
                h3x, h3d = jt.grad((dy3 * g2).sum(), [x, d32])
                jt.sync([h1x, h1d, h2x, h2d, h2y, h3x, h3d])

                self.assertEqual(h1x.dtype, dt)
                self.assertEqual(h1d.dtype, jt.float32)
                self.assertEqual(h2x.dtype, dt)
                self.assertEqual(h2d.dtype, jt.float32)
                self.assertEqual(h2y.dtype, dt)
                self.assertEqual(h3x.dtype, dt)
                self.assertEqual(h3d.dtype, jt.float32)

                xq, yq, dq, g2q = x.float32().numpy(), y.float32().numpy(), d32.numpy(), g2.float32().numpy()
                np.testing.assert_allclose(h1x.float32().numpy(), _ref_silu_d2_f64(xq, dq, g2q), rtol=tol, atol=tol)
                np.testing.assert_allclose(h1d.numpy(), _ref_silu_bwd_f64(xq, g2q), rtol=tol, atol=tol)
                np.testing.assert_allclose(h2x.float32().numpy(), _ref_silu_d2_f64(xq, dq * yq, g2q), rtol=tol, atol=tol)
                np.testing.assert_allclose(h2d.numpy(), _ref_silu_bwd_f64(xq, g2q * yq), rtol=tol, atol=tol)
                np.testing.assert_allclose(h2y.float32().numpy(), _ref_silu_bwd_f64(xq, g2q * dq), rtol=tol, atol=tol)
                np.testing.assert_allclose(h3x.float32().numpy(), _ref_silu_bwd_f64(xq, g2q * dq), rtol=tol, atol=tol)

if __name__ == "__main__":
    unittest.main(verbosity=2)
