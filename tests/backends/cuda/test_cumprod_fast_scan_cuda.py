import textwrap
import unittest
import numpy as np
import jittor as jt
from _helpers.child_process import run_child_script


def _to_np(v, dtype_str):
    if dtype_str in ("float16", "bfloat16"):
        return v.cast("float32").numpy()
    return v.numpy()


@unittest.skipUnless(jt.has_cuda, "CUDA is required")
class TestCumprodFastScanCuda(unittest.TestCase):
    def setUp(self):
        self._prev_use_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 1

    def tearDown(self):
        jt.flags.use_cuda = self._prev_use_cuda

    def _call_tensor_cumprod(self, x, dim):
        from jittor._runtime.dispatch import select_kernel
        k = select_kernel("tensor.cumprod", x, dim)
        self.assertIsNotNone(k)
        out = k(x, dim)
        self.assertIsNotNone(out)
        return out

    def _call_tensor_cumsum(self, x, dim):
        from jittor._runtime.dispatch import select_kernel
        k = select_kernel("tensor.cumsum", x, dim)
        self.assertIsNotNone(k)
        out = k(x, dim)
        self.assertIsNotNone(out)
        return out

    def test_cached_compile_code_and_stop_grad_no_tape(self):
        from jittor.backends.cuda.kernels.misc import tensor_ops as top

        # 1. Cached jt.compile_code reuses the same compiled kernel across shapes.
        k_a = top._cumprod_fwd_kernel("float32", False)
        k_b = top._cumprod_fwd_kernel("float32", False)
        self.assertIs(k_a, k_b)
        ks_a = top._cumsum_strided_kernel("float32", False)
        ks_b = top._cumsum_strided_kernel("float32", False)
        self.assertIs(ks_a, ks_b)

        # 2. Stopped input outside no_grad must NOT attach an autograd tape,
        #    and stays shape-polymorphic across different shapes.
        for shp in ((16, 256), (4, 300), (8, 64, 16)):
            x = jt.array(np.full(shp, 1.001, dtype=np.float32)).stop_grad()
            x.sync()
            y = self._call_tensor_cumprod(x, 1)
            self.assertNotEqual(y._producer_op(), "tape")
            self.assertTrue(y.is_stop_grad())
            np.testing.assert_allclose(
                y.numpy(), np.cumprod(x.numpy(), axis=1), rtol=1e-4, atol=1e-4
            )

    def test_adversarial_finite_wide_row_forward_and_backward(self):
        from jittor.backends.cuda.kernels.misc import tensor_ops as top

        # Wide row with alternating extreme exponents must remain finite and exact.
        x_np = np.ones((1, 300), dtype=np.float32)
        x_np[0, :4] = [1e-30, 1e30, 1e30, 1e-30]
        ref = np.cumprod(x_np, axis=1)

        x_fin = jt.array(x_np).stop_grad()
        x_fin.sync()
        y_fin = self._call_tensor_cumprod(x_fin, 1)
        np.testing.assert_allclose(y_fin.numpy(), ref, rtol=1e-6, atol=0.0)
        self.assertTrue(np.all(np.isfinite(y_fin.numpy())))

        x_lazy = (jt.array(x_np) * 1.0).stop_grad()
        y_lazy = self._call_tensor_cumprod(x_lazy, 1)
        np.testing.assert_allclose(y_lazy.numpy(), ref, rtol=1e-6, atol=0.0)

        # Zero followed by huge values must stay 0 (no 0 * Inf = NaN).
        x_zero = np.ones((1, 300), dtype=np.float32)
        x_zero[0, :3] = [0.0, 1e30, 1e30]
        xz = jt.array(x_zero).stop_grad()
        xz.sync()
        yz = self._call_tensor_cumprod(xz, 1).numpy()
        np.testing.assert_array_equal(yz, np.zeros_like(x_zero))

        # Wide-row inclusive and exclusive backward must stay finite & exact.
        x_bwd_np = np.ones((1, 300), dtype=np.float32)
        x_bwd_np[0, [0, 1, 32, 33]] = [1e-30, 1e30, 1e30, 1e-30]

        xb1 = jt.array(x_bwd_np).start_grad()
        yb1 = self._call_tensor_cumprod(xb1, 1)
        g1 = np.zeros_like(x_bwd_np)
        g1[0, 0] = 1.0
        dx1 = jt.grad((yb1 * jt.array(g1)).sum(), xb1).numpy()
        self.assertTrue(np.isfinite(dx1[0, 0]))
        np.testing.assert_allclose(dx1[0, 0], 1.0, rtol=1e-6, atol=1e-6)

        # Direct native exclusive _CumprodCuda forward & backward on wide adversarial row.
        xb2 = jt.array(x_bwd_np).start_grad()
        excl = top._CumprodCuda(1, 300, 1, exclusive=True)(xb2)
        g2 = np.zeros_like(x_bwd_np)
        g2[0, 1] = 1.0
        dx2 = jt.grad((excl * jt.array(g2)).sum(), xb2).numpy()
        self.assertTrue(np.isfinite(dx2[0, 0]))
        np.testing.assert_allclose(dx2[0, 0], 1.0, rtol=1e-6, atol=1e-6)

    def test_gradual_underflow_in_prefix_and_reverse_scan(self):
        from jittor.backends.cuda.kernels.misc import tensor_ops as top

        small, large = 2.0**-70, 2.0**70
        for inner in (1, 3, 4):
            data = np.ones((2, 257, inner), dtype=np.float32)
            # Row 0 has a recoverable subnormal prefix. Row 1 has a
            # recoverable subnormal suffix in the reverse recurrence.
            data[0, 30:32] = small
            data[0, 32] = large
            data[1, 30] = large
            data[1, 31:33] = small
            data[1, 65] = -0.0
            inclusive = np.cumprod(data, axis=1)
            for exclusive in (False, True):
                with self.subTest(inner=inner, exclusive=exclusive):
                    x = jt.array(data).start_grad()
                    y = top._CumprodCuda(2, 257, inner, exclusive=exclusive)(x)
                    upstream = np.zeros_like(data)
                    upstream[:, 32 + int(exclusive)] = 1
                    dx = jt.grad((y * jt.array(upstream)).sum(), x)
                    expected = inclusive
                    if exclusive:
                        expected = np.ones_like(data)
                        expected[:, 1:] = inclusive[:, :-1]
                    got = y.numpy()
                    np.testing.assert_array_equal(got, expected)
                    np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))
                    # Each tested coefficient is exactly a power of two.
                    grad = dx.numpy()
                    np.testing.assert_array_equal(grad[0, 32], small * small)
                    np.testing.assert_array_equal(grad[1, 29], small)

    def test_float_dtypes_shapes_and_noncontig(self):
        rng = np.random.default_rng(42)
        cases = [
            ((16, 256), 1),
            ((16, 300), 1),
            ((4, 64, 64), 1),
            ((2048, 32), 1),
            ((2049, 32), 1),
            ((8, 513), 1),
        ]
        for dt, rtol, atol in [
            ("float32", 1e-5, 1e-5),
            ("float64", 1e-10, 1e-10),
            ("float16", 2e-2, 2e-2),
            ("bfloat16", 4e-2, 4e-2),
        ]:
            for shape, dim in cases:
                base_np = rng.uniform(0.98, 1.02, size=shape).astype(
                    np.float64 if dt == "float64" else np.float32
                )
                x = jt.array(base_np).cast(dt).stop_grad()
                x.sync()
                ref_in = _to_np(x, dt)
                ref = np.cumprod(ref_in, axis=dim)
                y = self._call_tensor_cumprod(x, dim)
                self.assertEqual(str(y.dtype), dt)
                np.testing.assert_allclose(_to_np(y, dt), ref, rtol=rtol, atol=atol)

        x_nc = jt.array(rng.uniform(0.98, 1.02, size=(64, 32)).astype(np.float32)).transpose(0, 1).stop_grad()
        y_nc = self._call_tensor_cumprod(x_nc, 1)
        np.testing.assert_allclose(y_nc.numpy(), np.cumprod(x_nc.numpy(), axis=1), rtol=1e-5, atol=1e-5)

    def test_int32_int64_exact_and_modular_wraparound(self):
        for dt, np_dt in [("int32", np.int32), ("int64", np.int64)]:
            for width in (32, 64, 300):
                vals = np.full((4, width), 3, dtype=np_dt)
                vals[:, 1::2] = -3
                vals[1, 0] = np_dt(100000)
                vals[1, 1] = np_dt(100000)
                vals[2, 5] = np_dt(0)
                x = jt.array(vals, dtype=dt).stop_grad()
                x.sync()
                self.assertEqual(str(x.dtype), dt)
                y = self._call_tensor_cumprod(x, 1)
                self.assertEqual(str(y.dtype), dt)
                ref = np.cumprod(vals, axis=1, dtype=np_dt)
                np.testing.assert_array_equal(y.numpy(), ref)

    def test_exclusive_cumprod_native_and_torch_fusion_wide_zero_safe(self):
        from jittor.backends.cuda.kernels.misc import tensor_ops as top

        rng = np.random.default_rng(7)
        for width in (32, 256, 257, 513):
            x_np = rng.uniform(0.95, 1.05, size=(4, width)).astype(np.float32)
            x_np[0, 5] = 0.0
            x_np[1, 0] = 0.0
            x_np[2, width - 1] = 0.0
            g_np = rng.normal(size=(4, width)).astype(np.float32)

            xd = x_np.astype(np.float64)
            gd = g_np.astype(np.float64)
            y_incl_ref = np.cumprod(xd, axis=1)
            y_excl_ref = np.concatenate([np.ones((4, 1), dtype=np.float64), y_incl_ref[:, :-1]], axis=1)
            dx_excl_ref = np.zeros_like(xd)
            if width <= 64:
                for r in range(4):
                    for j in range(width):
                        acc = 0.0
                        for k in range(j + 1, width):
                            p = 1.0
                            for m in range(k):
                                if m != j:
                                    p *= xd[r, m]
                            acc += gd[r, k] * p
                        dx_excl_ref[r, j] = acc
            else:
                for r in range(4):
                    suffix = 0.0
                    for k in range(width - 2, -1, -1):
                        suffix = gd[r, k + 1] + (0.0 if k == width - 2 else xd[r, k + 1] * suffix)
                        dx_excl_ref[r, k] = y_excl_ref[r, k] * suffix

            # Native _CumprodCuda(exclusive=True) forward + backward.
            x = jt.array(x_np).start_grad()
            excl = top._CumprodCuda(4, width, 1, exclusive=True)(x)
            np.testing.assert_allclose(excl.numpy(), y_excl_ref.astype(np.float32), rtol=1e-4, atol=1e-4)
            dx = jt.grad((excl * jt.array(g_np)).sum(), x).numpy()
            np.testing.assert_allclose(dx, dx_excl_ref.astype(np.float32), rtol=2e-3, atol=2e-3)

            # Native CodeOp exclusive forward without autograd tape.
            xs = jt.array(x_np).stop_grad()
            excls = top._cumprod_fwd_cuda_code(xs, 4, width, 1, exclusive=True)
            self.assertNotEqual(excls._producer_op(), "tape")
            np.testing.assert_allclose(excls.numpy(), y_excl_ref.astype(np.float32), rtol=1e-4, atol=1e-4)

        # Torch compatibility child process: verifies weakref-backed `torch.cat((ones, cumprod[:, :-1]))`
        # actually fires `tensor.cat_exclusive_cumprod` with exclusive=True on fwd+bwd, wide rows,
        # adversarial finite backward, and stopped-input no-tape path outside no_grad.
        child_src = textwrap.dedent("""
            import numpy as np
            import torch
            import jittor as jt
            from jittor.backends.cuda.kernels.misc import tensor_ops as top

            with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
                fwd_excl = []
                bwd_excl = []
                orig_fwd = top._cumprod_fwd_cuda_code
                orig_bwd = top._cumprod_bwd_cuda_code
                def spy_fwd(*args, **kwargs):
                    fwd_excl.append(bool(kwargs.get("exclusive", args[4] if len(args) > 4 else False)))
                    return orig_fwd(*args, **kwargs)
                def spy_bwd(*args, **kwargs):
                    bwd_excl.append(bool(kwargs.get("exclusive", args[6] if len(args) > 6 else False)))
                    return orig_bwd(*args, **kwargs)
                top._cumprod_fwd_cuda_code = spy_fwd
                top._cumprod_bwd_cuda_code = spy_bwd
                try:
                    # 1. Adversarial finite wide-row exclusive fusion backward (width=300).
                    x_np = np.ones((1, 300), dtype=np.float32)
                    x_np[0, [0, 1, 32, 33]] = [1e-30, 1e30, 1e30, 1e-30]
                    x = torch.tensor(x_np, device="cuda", requires_grad=True)
                    cp = torch.cumprod(x, dim=1)
                    ones = torch.ones((1, 1), device="cuda", dtype=x.dtype)
                    excl = torch.cat((ones, cp[:, :-1]), dim=1)
                    assert excl._producer_op() != "concat", f"expected fusion, got {excl._producer_op()}"
                    g = np.zeros_like(x_np)
                    g[0, 1] = 1.0
                    (excl * torch.tensor(g, device="cuda")).sum().backward()
                    dx = x.grad.detach().cpu().numpy()
                    assert np.isfinite(dx[0, 0]) and abs(dx[0, 0] - 1.0) < 1e-6, dx[0, 0]
                    assert True in fwd_excl and True in bwd_excl, (fwd_excl, bwd_excl)

                    # 2. Exclusive fusion under torch.no_grad() on a recorded cumprod:
                    #    fuses with exclusive=True and attaches no autograd tape.
                    fwd_excl.clear()
                    x2_np = np.full((1, 300), 1.001, dtype=np.float32)
                    x2 = torch.tensor(x2_np, device="cuda", requires_grad=True)
                    cp2 = torch.cumprod(x2, dim=1)
                    ones2 = torch.ones((1, 1), device="cuda", dtype=x2.dtype)
                    cp2_prefix = cp2[:, :-1]
                    from jittor._runtime.dispatch import select_kernel
                    k_excl = select_kernel("tensor.cat_exclusive_cumprod", ones2, cp2_prefix, 1)
                    assert k_excl is not None
                    with torch.no_grad():
                        excl2 = k_excl(ones2, cp2_prefix, 1)
                    assert excl2 is not None
                    assert excl2._producer_op() != "concat", excl2._producer_op()
                    assert excl2._producer_op() != "tape", excl2._producer_op()
                    assert True in fwd_excl, fwd_excl
                    ref = np.concatenate([
                        np.ones((1, 1), dtype=np.float32),
                        np.cumprod(x2_np, axis=1)[:, :-1],
                    ], axis=1)
                    np.testing.assert_allclose(excl2.cpu().numpy(), ref, rtol=1e-4, atol=1e-4)

                    # 3. Stopped lazy temporary input outside torch.no_grad():
                    #    no autograd tape attached, and exclusive-cat fusion still recovers
                    #    the live graph input even after the temporary Python wrapper is GCd.
                    xs_base = torch.full((4, 300), 1.001, device="cuda")
                    cps = torch.cumprod(xs_base + 0.0, dim=1)
                    assert cps._producer_op() != "tape", cps._producer_op()
                    assert cps.is_stop_grad(), "expected stop_grad on output"
                    ones_s = torch.ones((4, 1), device="cuda", dtype=cps.dtype)
                    fwd_excl.clear()
                    excl_s = torch.cat((ones_s, cps[:, :-1]), dim=1)
                    assert excl_s._producer_op() not in ("concat", "fast_cat2", "tape"), excl_s._producer_op()
                    assert excl_s.is_stop_grad(), "expected stop_grad on fused exclusive output"
                    assert True in fwd_excl, fwd_excl
                    ref_s = np.concatenate([
                        np.ones((4, 1), dtype=np.float32),
                        np.cumprod(np.full((4, 300), 1.001, dtype=np.float32), axis=1)[:, :-1],
                    ], axis=1)
                    np.testing.assert_allclose(excl_s.cpu().numpy(), ref_s, rtol=1e-4, atol=1e-4)

                    # 4. no_grad cumprod on requires_grad=True input followed by grad-enabled cat:
                    #    output MUST remain requires_grad=False (no reconnected autograd tape).
                    x_ng = torch.full((4, 300), 1.001, device="cuda", requires_grad=True)
                    with torch.no_grad():
                        cp_ng = torch.cumprod(x_ng, dim=1)
                    ones_ng = torch.ones((4, 1), device="cuda", dtype=cp_ng.dtype)
                    out_ng = torch.cat((ones_ng, cp_ng[:, :-1]), dim=1)
                    assert not out_ng.requires_grad, "no_grad cumprod must not reconnect gradients on cat"
                    assert out_ng._producer_op() != "tape", out_ng._producer_op()
                    np.testing.assert_allclose(out_ng.cpu().numpy(), ref_s, rtol=1e-4, atol=1e-4)

                    # 5. In-place mutation of input between cumprod and cat must decline fusion.
                    x_mut_base = torch.full((4, 300), 1.001, device="cuda")
                    x_mut_lazy = x_mut_base + 0.0
                    cp_mut_l = torch.cumprod(x_mut_lazy, dim=1)
                    ones_m = torch.ones((4, 1), device="cuda", dtype=cp_mut_l.dtype)
                    cp_mut_l_prefix = cp_mut_l[:, :-1]
                    x_mut_lazy.add_(2.0)
                    assert top._cat_exclusive_cumprod_cuda(ones_m, cp_mut_l_prefix, 1) is None,                         "in-place mutation must invalidate pending exclusive cumprod fusion"
                    # 6. Reversible requires_grad_(False) -> cumprod -> requires_grad_(True) -> cat:
                    #    output MUST remain requires_grad=False (no reconnected autograd tape).
                    x_frz = torch.full((4, 300), 1.001, device="cuda", requires_grad=True)
                    x_frz.requires_grad_(False)
                    cp_frz = torch.cumprod(x_frz, dim=1)
                    x_frz.requires_grad_(True)
                    ones_f = torch.ones((4, 1), device="cuda", dtype=cp_frz.dtype)
                    out_frz = torch.cat((ones_f, cp_frz[:, :-1]), dim=1)
                    assert not out_frz.requires_grad, "frozen cumprod must not reconnect gradients after requires_grad_(True)"
                    assert out_frz._producer_op() != "tape", out_frz._producer_op()
                    np.testing.assert_allclose(out_frz.cpu().numpy(), ref_s, rtol=1e-4, atol=1e-4)

                    # 7. Reversible requires_grad_(True) -> cumprod -> requires_grad_(False) -> cat:
                    #    direct fusion must decline rather than dropping gradients on the recorded cumprod.
                    x_trn = torch.full((4, 300), 1.001, device="cuda", requires_grad=True)
                    cp_trn = torch.cumprod(x_trn, dim=1)
                    ones_t = torch.ones((4, 1), device="cuda", dtype=cp_trn.dtype)
                    cp_trn_prefix = cp_trn[:, :-1]
                    x_trn.requires_grad_(False)
                    assert top._cat_exclusive_cumprod_cuda(ones_t, cp_trn_prefix, 1) is None, "disabling requires_grad after trainable cumprod must decline fusion"
                finally:
                    top._cumprod_fwd_cuda_code = orig_fwd
                    top._cumprod_bwd_cuda_code = orig_bwd
            print("TORCH_FUSION_OK", flush=True)
        """)
        res = run_child_script(
            child_src, text=True, timeout=180, env={"JITTOR_TORCH_SHIM": "1"}, name="cumprod_torch_fusion"
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("TORCH_FUSION_OK", res.stdout)

    def test_strided_cumsum_forward_backward_and_int_wraparound(self):
        rng = np.random.default_rng(19)
        for shape, dim in [((8, 64, 16), 1), ((4, 300, 12), 1)]:
            x_np = rng.normal(size=shape).astype(np.float32)
            x = jt.array(x_np).start_grad()
            y = self._call_tensor_cumsum(x, dim)
            np.testing.assert_allclose(y.numpy(), np.cumsum(x_np, axis=dim), rtol=1e-4, atol=1e-4)

            g_np = rng.normal(size=shape).astype(np.float32)
            dx = jt.grad((y * jt.array(g_np)).sum(), x).numpy()
            dx_ref = np.cumsum(g_np[:, ::-1, :], axis=dim)[:, ::-1, :]
            np.testing.assert_allclose(dx, dx_ref, rtol=1e-4, atol=1e-4)

            xs = jt.array(x_np).stop_grad()
            ys = self._call_tensor_cumsum(xs, dim)
            self.assertTrue(ys.is_stop_grad())
            self.assertNotEqual(ys._producer_op(), "tape")

        # int32/int64 strided cumsum wraparound (outer * inner = 32 >= 32 threshold).
        for dt, np_dt, big in [("int32", np.int32, 1 << 29), ("int64", np.int64, 1 << 60)]:
            vals = np.full((4, 32, 8), big, dtype=np_dt)
            x = jt.array(vals, dtype=dt).stop_grad()
            y = self._call_tensor_cumsum(x, 1)
            self.assertEqual(str(y.dtype), dt)
            np.testing.assert_array_equal(y.numpy(), np.cumsum(vals, axis=1, dtype=np_dt))

    def test_capture_step_replay_and_optional_multi_gpu(self):
        # Verify jt.capture_step actually captures and replays with changing inputs.
        runner = jt.capture_step(lambda x: self._call_tensor_cumprod(x, 1))
        for val in (1.001, 0.998, 1.002, 0.999, 1.003, 0.997, 1.004, 0.996):
            x_np = np.full((4, 300), val, dtype=np.float32)
            x = jt.array(x_np).stop_grad()
            x.sync()
            out = runner(x)
            np.testing.assert_allclose(
                out.numpy(), np.cumprod(x_np, axis=1), rtol=1e-4, atol=1e-4
            )
        self.assertGreaterEqual(runner.stats["captured"], 1)
        self.assertGreaterEqual(runner.stats["replayed"], 1)
        self.assertGreater(runner.stats["graph"], 0, f"graph_refused={runner.graph_refused!r}")

        if getattr(jt.core, "get_device_count", lambda: 1)() > 1:
            with jt.flag_scope(use_cuda=1):
                x1 = jt.array(np.full((4, 64), 1.01, dtype=np.float32)).stop_grad().to("cuda:1")
                x1.sync()
                y1 = self._call_tensor_cumprod(x1, 1)
                self.assertEqual(int(y1.device_id), 1)
                np.testing.assert_allclose(
                    y1.numpy(), np.cumprod(np.full((4, 64), 1.01, dtype=np.float32), axis=1),
                    rtol=1e-5, atol=1e-5,
                )

    def test_cumprod_short_row_fp64_avoids_tree_overflow_and_underflow(self):
        from jittor.backends.cuda.kernels.misc.tensor_ops import _CumprodCuda

        for width in (3, 31, 32, 33, 255, 256, 257):
            row_ovf = np.ones((1, width), dtype=np.float64)
            row_ovf[0, 0] = 2.0 ** -700
            row_ovf[0, 1] = 2.0 ** 700
            row_ovf[0, 2] = 2.0 ** 700

            row_udf = np.ones((1, width), dtype=np.float64)
            row_udf[0, 0] = 2.0 ** 700
            row_udf[0, 1] = 2.0 ** -700
            row_udf[0, 2] = 2.0 ** -700

            for exclusive in (False, True):
                for kind, arr in (("overflow", row_ovf), ("underflow", row_udf)):
                    with self.subTest(width=width, exclusive=exclusive, kind=kind):
                        expected = np.cumprod(arr, axis=-1)
                        if exclusive:
                            expected = np.concatenate(
                                [np.ones((1, 1), dtype=np.float64), expected[:, :-1]], axis=-1
                            )
                        x = jt.array(arr, dtype="float64")
                        self.assertEqual(str(x.dtype), "float64")
                        got = _CumprodCuda(1, width, 1, exclusive=exclusive)(x).numpy()
                        np.testing.assert_allclose(got, expected, rtol=0.0, atol=0.0)

    def test_cumprod_warp_backward_avoids_synthetic_inf_times_zero_nan(self):
        from jittor.backends.cuda.kernels.misc.tensor_ops import _CumprodCuda

        for width in (2, 3, 31, 32, 33, 255, 256):
            for exclusive in (False, True):
                for inf_val in (float("inf"), float("-inf")):
                    with self.subTest(width=width, exclusive=exclusive, inf_val=inf_val):
                        arr = np.ones((1, width), dtype=np.float64)
                        arr[0, width - 1] = inf_val
                        grad_arr = np.ones((1, width), dtype=np.float64)
                        x = jt.array(arr, dtype="float64").start_grad()
                        self.assertEqual(str(x.dtype), "float64")
                        y = _CumprodCuda(1, width, 1, exclusive=exclusive)(x)
                        g = jt.array(grad_arr, dtype="float64")
                        dx = jt.grad((y * g).sum(), x).numpy()
                        if exclusive:
                            self.assertEqual(dx[0, width - 1], 0.0)
                            self.assertTrue(np.all(np.isfinite(dx[0, :width - 1])), dx)
                        else:
                            self.assertTrue(np.all(dx[0, :width - 1] == inf_val), dx)
                            self.assertEqual(dx[0, width - 1], 1.0)

if __name__ == "__main__":
    unittest.main()
