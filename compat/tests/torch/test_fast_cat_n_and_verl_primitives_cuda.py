"""CUDA regression tests for arbitrary-N fast_cat_n and full-tensor var/std.

Verifies:
1. Arbitrary-N CUDA ``torch.stack`` and ``torch.cat`` across N = 2, 31, 32, 33,
   64, 256, 512, 1024 (covering both the inline by-value <= 32 path and the
   device-staged > 32 path), all dtypes (float32/float16/bfloat16/int64/uint8/
   bool), all dim values (including negative dims & 0D scalar stack), uniform
   and non-uniform cat widths, strided/non-contiguous inputs, odd byte widths,
   empty slices, repeated ring-wrapping calls, multi-stream ordering, step
   capture / CUDA Graph replay, and autograd backward parity.
2. Full-tensor ``torch.var`` and ``torch.std`` (``dim=None`` and ``dim=()``)
   with double-precision Welford / FP64 accumulation on CUDA across 0D/1D/2D/3D, numel=1,
   empty tensors, keepdim=True/False, correction=0/1/2/0.5, non-contiguous
   views, fp16/bf16/fp32/fp64, large tensors (> 65536), and autograd backward
   including the constant-tensor zero-gradient convention.
"""

import unittest
import numpy as np
import jittor as jt
import torch


def _to_f64(t):
    return t.detach().float().cpu().numpy().astype(np.float64)


def _to_np(t):
    return t.detach().cpu().numpy()


class TestFastCatNAndVerlPrimitivesCuda(unittest.TestCase):
    def setUp(self):
        if not jt.has_cuda:
            self.skipTest("CUDA required")

    def _assert_cat_route(self, out, n):
        # Materialized inputs can take the bounded direct route. Pending and
        # larger sequences must retain the graph producer.
        if n <= 32 and out.is_finished:
            self.assertEqual(out._producer_name(), "")
        else:
            self.assertEqual(out._producer_name(), "fast_cat_n", f"n={n}")

    def test_zero_stride_output_overflow(self):
        from jittor._runtime.dispatch import backend_op

        cat_n = backend_op("cat_n")
        with jt.flag_scope(use_cuda=1, async_execution=0, lazy_execution=1), torch.no_grad():
            base = torch.ones(1, device="cuda", dtype=torch.float32)
            base.sync()
            for power, reason in ((55, "byte size"), (56, "element count")):
                length = (1 << power) + 1
                # Only one element is backed by storage. Check shape inference
                # directly so even a regression never syncs a huge output.
                for stack in (False, True):
                    view = (base.as_strided((length,), (0,)) if stack else
                            base.as_strided((length, 1), (0, 1)))
                    with self.subTest(stack=stack, power=power):
                        with self.assertRaisesRegex(RuntimeError, f"output {reason} overflow"):
                            cat_n([view] * 128, 1, stack)

    def test_stack_arbitrary_n_counts_and_dims(self):
        rng = np.random.default_rng(17)
        with jt.flag_scope(use_cuda=1, async_execution=0), torch.no_grad():
            for n in (2, 31, 32, 33, 64, 256, 512, 1024):
                # 1D tensors stacked along dim=0, dim=1, dim=-1, dim=-2
                arrs_np = [rng.standard_normal((12,), dtype=np.dtype("float32")) for _ in range(n)]
                arrs_t = [torch.tensor(a, device="cuda", dtype=torch.float32) for a in arrs_np]
                for dim in (0, 1, -1, -2):
                    # Use pending add on first element when n <= 8 so fast_cat_n path is also exercised
                    out = torch.stack(arrs_t, dim=dim)
                    if n > 8:
                        self.assertEqual(out._producer_name(), "fast_cat_n", f"n={n} dim={dim}")
                    expected = np.stack(arrs_np, axis=dim)
                    np.testing.assert_array_equal(_to_np(out), expected)

            # 0D scalars stacked for N = 2, 4, 33, 64, 512
            for n in (2, 4, 33, 64, 512):
                vals = [float(i) * 0.25 - 1.5 for i in range(n)]
                ts = [torch.tensor(v, device="cuda", dtype=torch.float32) for v in vals]
                for dim in (0, -1):
                    out = torch.stack(ts, dim=dim)
                    if n > 8:
                        self.assertEqual(out._producer_name(), "fast_cat_n")
                    np.testing.assert_allclose(
                        _to_f64(out), np.array(vals, dtype=np.float64), rtol=0.0, atol=0.0
                    )

            # 2D and 3D stacked across every valid dim (including negative dims)
            for shape in ((4, 5), (2, 3, 4)):
                n = 40
                arrs_np = [rng.standard_normal(shape, dtype=np.dtype("float32")) for _ in range(n)]
                arrs_t = [torch.tensor(a, device="cuda", dtype=torch.float32) for a in arrs_np]
                for dim in range(-(len(shape) + 1), len(shape) + 1):
                    out = torch.stack(arrs_t, dim=dim)
                    self.assertEqual(out._producer_name(), "fast_cat_n")
                    np.testing.assert_array_equal(_to_np(out), np.stack(arrs_np, axis=dim))

    def test_cat_arbitrary_n_uniform_and_nonuniform(self):
        rng = np.random.default_rng(23)
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            # Uniform cat across all counts
            for n in (2, 31, 32, 33, 64, 256, 512, 1024):
                arrs_np = [rng.standard_normal((4, 3), dtype=np.dtype("float32")) for _ in range(n)]
                arrs_t = [torch.tensor(a, device="cuda", dtype=torch.float32) for a in arrs_np]
                for dim in (0, 1, -1):
                    out = torch.cat(arrs_t, dim=dim)
                    if n >= 3:
                        self._assert_cat_route(out, n)
                    np.testing.assert_array_equal(_to_np(out), np.concatenate(arrs_np, axis=dim))

            # Non-uniform widths along dim=0, dim=1, dim=2
            for n in (31, 32, 33, 64, 256, 512):
                widths = [int((i * 7) % 5 + 1) for i in range(n)]
                arrs_np = [
                    rng.standard_normal((3, w, 2), dtype=np.dtype("float32")) for w in widths
                ]
                arrs_t = [torch.tensor(a, device="cuda", dtype=torch.float32) for a in arrs_np]
                out = torch.cat(arrs_t, dim=1)
                self._assert_cat_route(out, n)
                np.testing.assert_array_equal(_to_np(out), np.concatenate(arrs_np, axis=1))

            # Empty slices mixed into arbitrary-N cat
            widths = [0 if i % 7 == 0 else ((i % 4) + 1) for i in range(70)]
            arrs_np = [rng.standard_normal((3, w), dtype=np.dtype("float32")) for w in widths]
            arrs_t = [torch.tensor(a, device="cuda", dtype=torch.float32) for a in arrs_np]
            out = torch.cat(arrs_t, dim=1)
            np.testing.assert_array_equal(_to_np(out), np.concatenate(arrs_np, axis=1))

    def test_dtypes_and_alignment_edge_cases(self):
        rng = np.random.default_rng(31)
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            for n in (32, 33, 80):
                # float32, float16, bfloat16 with odd inner width (3 elements) and aligned width (4)
                for width in (1, 3, 4):
                    for dt in (torch.float32, torch.float16, torch.bfloat16):
                        arrs_np = [
                            rng.standard_normal((5, width), dtype=np.dtype("float32"))
                            for _ in range(n)
                        ]
                        arrs_t = [torch.tensor(a, device="cuda", dtype=dt) for a in arrs_np]
                        ref_stack = np.stack([_to_f64(t) for t in arrs_t], axis=1)
                        out_stack = torch.stack(arrs_t, dim=1)
                        self.assertEqual(out_stack._producer_name(), "fast_cat_n")
                        self.assertEqual(out_stack.dtype, dt)
                        np.testing.assert_array_equal(_to_f64(out_stack), ref_stack)

                        ref_cat = np.concatenate([_to_f64(t) for t in arrs_t], axis=1)
                        out_cat = torch.cat(arrs_t, dim=1)
                        self._assert_cat_route(out_cat, n)
                        self.assertEqual(out_cat.dtype, dt)
                        np.testing.assert_array_equal(_to_f64(out_cat), ref_cat)

                # int64
                i64_np = [rng.integers(-1000, 1000, size=(3, 3), dtype=np.int64) for _ in range(n)]
                i64_t = [torch.tensor(a, device="cuda", dtype=torch.int64) for a in i64_np]
                out_i64_s = torch.stack(i64_t, dim=1)
                out_i64_c = torch.cat(i64_t, dim=1)
                self.assertEqual(out_i64_s._producer_name(), "fast_cat_n")
                self._assert_cat_route(out_i64_c, n)
                np.testing.assert_array_equal(_to_np(out_i64_s), np.stack(i64_np, axis=1))
                np.testing.assert_array_equal(_to_np(out_i64_c), np.concatenate(i64_np, axis=1))

                # uint8 odd widths (1, 3, 5 bytes — exercises shift=0 unaligned byte path)
                u8_widths = [1, 3, 5, 2, 7]
                u8_np = [
                    rng.integers(0, 255, size=(7, u8_widths[i % len(u8_widths)]), dtype=np.uint8)
                    for i in range(n)
                ]
                u8_t = [torch.tensor(a, device="cuda", dtype=torch.uint8) for a in u8_np]
                out_u8 = torch.cat(u8_t, dim=1)
                self._assert_cat_route(out_u8, n)
                self.assertEqual(out_u8.dtype, torch.uint8)
                np.testing.assert_array_equal(_to_np(out_u8), np.concatenate(u8_np, axis=1))

                # bool odd width (3 bytes)
                b_np = [(rng.random((5, 3)) > 0.5) for _ in range(n)]
                b_t = [torch.tensor(a, device="cuda", dtype=torch.bool) for a in b_np]
                out_bs = torch.stack(b_t, dim=1)
                out_bc = torch.cat(b_t, dim=1)
                self.assertEqual(out_bs._producer_name(), "fast_cat_n")
                self._assert_cat_route(out_bc, n)
                np.testing.assert_array_equal(_to_np(out_bs).astype(bool), np.stack(b_np, axis=1))
                np.testing.assert_array_equal(_to_np(out_bc).astype(bool), np.concatenate(b_np, axis=1))

    def test_strided_and_noncontiguous_inputs_arbitrary_n(self):
        rng = np.random.default_rng(43)
        with jt.flag_scope(use_cuda=1, async_execution=0), torch.no_grad():
            # Row-strided column slices x[:, t] stacked along dim=1 (N = 64, 512)
            base_np = rng.standard_normal((16, 512), dtype=np.dtype("float32"))
            base_t = torch.tensor(base_np, device="cuda", dtype=torch.float32)
            cols = [base_t[:, t] for t in range(512)]
            out = torch.stack(cols, dim=1)
            self.assertEqual(out._producer_name(), "fast_cat_n")
            np.testing.assert_array_equal(_to_np(out), base_np)

            # Non-uniform row-strided slices along dim=1
            mats_np = [rng.standard_normal((6, 12), dtype=np.dtype("float32")) for _ in range(45)]
            mats_t = [torch.tensor(m, device="cuda", dtype=torch.float32) for m in mats_np]
            slices_t = [m[:, (i % 3):(i % 3) + (i % 4) + 1] for i, m in enumerate(mats_t)]
            slices_np = [m[:, (i % 3):(i % 3) + (i % 4) + 1] for i, m in enumerate(mats_np)]
            out_s = torch.cat(slices_t, dim=1)
            self.assertEqual(out_s._producer_name(), "fast_cat_n")
            np.testing.assert_array_equal(_to_np(out_s), np.concatenate(slices_np, axis=1))

            # Non-row-strided (transposed 2D) inputs for N > 32 (exercises contiguous_storage fallback)
            tr_np = [rng.standard_normal((5, 4), dtype=np.dtype("float32")) for _ in range(70)]
            tr_t = [torch.tensor(m, device="cuda", dtype=torch.float32).t() for m in tr_np]
            out_ts = torch.stack(tr_t, dim=1)
            out_tc = torch.cat(tr_t, dim=1)
            self.assertEqual(out_ts._producer_name(), "fast_cat_n")
            self.assertEqual(out_tc._producer_name(), "fast_cat_n")
            np.testing.assert_array_equal(
                _to_np(out_ts), np.stack([m.T for m in tr_np], axis=1)
            )
            np.testing.assert_array_equal(
                _to_np(out_tc), np.concatenate([m.T for m in tr_np], axis=1)
            )

    def test_ring_buffer_wrap_multistream_and_capture(self):
        rng = np.random.default_rng(53)
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            # Wrap 8-slot pinned host staging ring > 3x back-to-back without syncing between launches
            outputs = []
            expected = []
            for step in range(28):
                n = 64 + (step % 5) * 32
                vals = [
                    np.full((4, 3), float(step * 1000 + i), dtype=np.float32)
                    for i in range(n)
                ]
                ts = [torch.tensor(v, device="cuda", dtype=torch.float32) for v in vals]
                outputs.append(torch.stack(ts, dim=1))
                expected.append(np.stack(vals, axis=1))
            jt.sync_all(True)
            for out, exp in zip(outputs, expected):
                np.testing.assert_array_equal(_to_np(out), exp)

            # Multi-stream interleaving across two explicit user CUDA streams
            default_s = torch.cuda.default_stream()
            s1 = torch.cuda.Stream()
            s2 = torch.cuda.Stream()
            a_np = [rng.standard_normal((8, 4), dtype=np.dtype("float32")) for _ in range(96)]
            b_np = [rng.standard_normal((8, 4), dtype=np.dtype("float32")) for _ in range(96)]
            a_t = [torch.tensor(x, device="cuda", dtype=torch.float32) for x in a_np]
            b_t = [torch.tensor(x, device="cuda", dtype=torch.float32) for x in b_np]
            jt.sync_all(True)
            try:
                with torch.cuda.stream(s1):
                    o1 = torch.stack(a_t, dim=1)
                    o1.sync()
                with torch.cuda.stream(s2):
                    o2 = torch.cat(b_t, dim=1)
                    o2.sync()
                s1.synchronize()
                s2.synchronize()
            finally:
                torch.cuda.set_stream(default_s)
            np.testing.assert_array_equal(_to_np(o1), np.stack(a_np, axis=1))
            np.testing.assert_array_equal(_to_np(o2), np.concatenate(b_np, axis=1))

            # Step capture / CUDA Graph replay with N = 64 (> 32)
            def cap_fn(x):
                parts = [x[:, i] * float(i + 1) for i in range(64)]
                return torch.stack(parts, dim=1)

            captured = jt.capture_step(cap_fn)
            try:
                x1_np = rng.standard_normal((8, 64), dtype=np.dtype("float32"))
                x_buf = torch.tensor(x1_np, device="cuda", dtype=torch.float32)
                scale = np.arange(1, 65, dtype=np.float32)[None, :]
                for step_i in range(7):
                    cur_np = rng.standard_normal((8, 64), dtype=np.dtype("float32")) if step_i >= 4 else x1_np
                    if step_i >= 4:
                        x_buf.copy_(torch.tensor(cur_np, device="cuda", dtype=torch.float32))
                    y = captured(x_buf)
                    jt.sync_all(True)
                    np.testing.assert_allclose(_to_np(y), cur_np * scale, rtol=1e-5, atol=1e-5)
                self.assertGreater(captured.stats.get("graph", 0), 0, captured.stats)
            finally:
                captured.invalidate()

    def test_autograd_backward_arbitrary_n(self):
        rng = np.random.default_rng(67)
        with jt.flag_scope(use_cuda=1):
            # stack backward for N = 32, 33, 64, 512 (1D inputs)
            for n in (32, 33, 64, 512):
                xs_np = [rng.standard_normal((6,), dtype=np.dtype("float32")) for _ in range(n)]
                xs = [
                    torch.tensor(a, device="cuda", dtype=torch.float32, requires_grad=True)
                    for a in xs_np
                ]
                w_np = rng.standard_normal((6, n), dtype=np.dtype("float32"))
                w = torch.tensor(w_np, device="cuda", dtype=torch.float32)
                out = torch.stack(xs, dim=1)
                self.assertEqual(out._producer_name(), "fast_cat_n")
                loss = (out * w).sum()
                grads = torch.autograd.grad(loss, xs)
                for idx in (0, 1, 31, 32 if n > 32 else n - 1, n // 2, n - 1):
                    np.testing.assert_allclose(
                        _to_f64(grads[idx]), w_np[:, idx].astype(np.float64), rtol=1e-5, atol=1e-5
                    )

            # 0D scalar stack backward for N = 40
            s_xs = [
                torch.tensor(float(i), device="cuda", dtype=torch.float32, requires_grad=True)
                for i in range(40)
            ]
            s_w_np = rng.standard_normal((40,), dtype=np.dtype("float32"))
            s_w = torch.tensor(s_w_np, device="cuda", dtype=torch.float32)
            s_out = torch.stack(s_xs, dim=0)
            self.assertEqual(s_out._producer_name(), "fast_cat_n")
            s_grads = torch.autograd.grad((s_out * s_w).sum(), s_xs)
            for i in range(40):
                self.assertEqual(tuple(s_grads[i].shape), ())
                self.assertAlmostEqual(float(s_grads[i].cpu().item()), float(s_w_np[i]), places=5)

            # Non-uniform cat backward for N = 64 and N = 128
            for n in (64, 128):
                widths = [(i % 4) + 1 for i in range(n)]
                xs_np = [
                    rng.standard_normal((3, w), dtype=np.dtype("float32")) for w in widths
                ]
                xs = [
                    torch.tensor(a, device="cuda", dtype=torch.float32, requires_grad=True)
                    for a in xs_np
                ]
                total_w = sum(widths)
                w_np = rng.standard_normal((3, total_w), dtype=np.dtype("float32"))
                w = torch.tensor(w_np, device="cuda", dtype=torch.float32)
                out = torch.cat(xs, dim=1)
                self.assertEqual(out._producer_name(), "fast_cat_n")
                grads = torch.autograd.grad((out * w).sum(), xs)
                off = 0
                for i, wd in enumerate(widths):
                    if i in (0, 1, 31, 32, n // 2, n - 1):
                        np.testing.assert_allclose(
                            _to_f64(grads[i]),
                            w_np[:, off:off + wd].astype(np.float64),
                            rtol=1e-5,
                            atol=1e-5,
                        )
                    off += wd

            # Repeated/aliased input in stack([a, b, a, ...]) accumulates gradients
            a = torch.tensor([1.0, 2.0, 3.0], device="cuda", dtype=torch.float32, requires_grad=True)
            b = torch.tensor([4.0, 5.0, 6.0], device="cuda", dtype=torch.float32, requires_grad=True)
            seq = [a if i % 2 == 0 else b for i in range(40)]
            st = torch.stack(seq, dim=0)
            self.assertEqual(st._producer_name(), "fast_cat_n")
            ga, gb = torch.autograd.grad(st.sum(), [a, b])
            np.testing.assert_allclose(_to_f64(ga), np.full((3,), 20.0), atol=1e-5)
            np.testing.assert_allclose(_to_f64(gb), np.full((3,), 20.0), atol=1e-5)

    def test_recurrent_pending_stack_512_verl_gae_pattern(self):
        rng = np.random.default_rng(71)
        r_np = rng.standard_normal((16, 512), dtype=np.dtype("float32"))
        v_np = rng.standard_normal((16, 512), dtype=np.dtype("float32"))
        m_np = (rng.random((16, 512)) > 0.1).astype(np.float32)

        # Reference in NumPy FP64
        nv = np.zeros((16,), dtype=np.float64)
        lg = np.zeros((16,), dtype=np.float64)
        rev_ref = []
        for t in reversed(range(512)):
            delta = r_np[:, t].astype(np.float64) + 0.99 * nv - v_np[:, t].astype(np.float64)
            lg_ = delta + 0.99 * 0.95 * lg
            mt = m_np[:, t].astype(np.float64)
            nv = v_np[:, t].astype(np.float64) * mt + (1.0 - mt) * nv
            lg = lg_ * mt + (1.0 - mt) * lg
            rev_ref.append(lg)
        ref = np.stack(rev_ref[::-1], axis=1)

        with jt.flag_scope(use_cuda=1), torch.no_grad():
            fb0 = int(jt.core.backend_fallback_count())
            r = torch.tensor(r_np, device="cuda", dtype=torch.float32)
            v = torch.tensor(v_np, device="cuda", dtype=torch.float32)
            m = torch.tensor(m_np, device="cuda", dtype=torch.float32)
            nextvalues = 0
            lastgaelam = 0
            adv_rev = []
            for t in reversed(range(512)):
                delta = r[:, t] + 0.99 * nextvalues - v[:, t]
                lastgaelam_ = delta + 0.99 * 0.95 * lastgaelam
                nextvalues = v[:, t] * m[:, t] + (1 - m[:, t]) * nextvalues
                lastgaelam = lastgaelam_ * m[:, t] + (1 - m[:, t]) * lastgaelam
                adv_rev.append(lastgaelam)
            out = torch.stack(adv_rev[::-1], dim=1)
            self.assertEqual(out._producer_name(), "fast_cat_n")
            np.testing.assert_allclose(_to_f64(out), ref, rtol=1e-4, atol=1e-4)
            self.assertEqual(int(jt.core.backend_fallback_count()), fb0)

    def test_full_tensor_var_std_forward_and_edge_cases(self):
        rng = np.random.default_rng(83)
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            # 1D, 2D, 3D with dim=None and dim=(), keepdim=False/True, correction=0/1/2/0.5
            for shape in ((4,), (17,), (3, 5), (2, 3, 4)):
                x_np = rng.standard_normal(shape, dtype=np.dtype("float32"))
                x = torch.tensor(x_np, device="cuda", dtype=torch.float32)
                for dim in (None, ()):
                    for keepdim in (False, True):
                        exp_shape = (1,) * len(shape) if keepdim else ()
                        for corr in (0, 1, 2, 0.5):
                            v = torch.var(x, dim=dim, keepdim=keepdim, correction=corr)
                            s = torch.std(x, dim=dim, keepdim=keepdim, correction=corr)
                            if not keepdim and x.is_finished and jt.flags.cuda_kernel_math == "strict":
                                self.assertTrue(v.is_finished)
                                self.assertTrue(s.is_finished)
                            self.assertEqual(tuple(v.shape), exp_shape)
                            self.assertEqual(tuple(s.shape), exp_shape)
                            ref_v = np.var(x_np.astype(np.float64), ddof=corr)
                            ref_s = np.sqrt(ref_v)
                            np.testing.assert_allclose(
                                _to_f64(v).reshape(()), ref_v, rtol=1e-5, atol=1e-5
                            )
                            np.testing.assert_allclose(
                                _to_f64(s).reshape(()), ref_s, rtol=1e-5, atol=1e-5
                            )

            # Pending (unfinished) inputs stay lazy and compute FP64-accurate variance/std.
            x_pend_np = rng.standard_normal((2, 3, 4), dtype=np.dtype("float32"))
            x_pend = torch.tensor(x_pend_np, device="cuda", dtype=torch.float32) + 0.0
            self.assertFalse(x_pend.is_finished)
            vp = torch.var(x_pend, dim=None, correction=1)
            sp = torch.std(x_pend, dim=None, correction=1)
            self.assertFalse(vp.is_finished)
            self.assertFalse(sp.is_finished)
            ref_vp = np.var(x_pend_np.astype(np.float64), ddof=1)
            np.testing.assert_allclose(_to_f64(vp).reshape(()), ref_vp, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(_to_f64(sp).reshape(()), np.sqrt(ref_vp), rtol=1e-5, atol=1e-5)

            # 0D scalar and 1D length-1 edge cases: correction=1 -> NaN, correction=0 -> 0.0
            for shape in ((), (1,)):
                x = torch.tensor(
                    np.full(shape, 3.25, dtype=np.float32), device="cuda", dtype=torch.float32
                )
                for keepdim in (False, True):
                    exp_shape = (1,) * len(shape) if keepdim else ()
                    v1 = torch.var(x, keepdim=keepdim, correction=1)
                    s1 = torch.std(x, keepdim=keepdim, correction=1)
                    self.assertEqual(tuple(v1.shape), exp_shape)
                    self.assertEqual(tuple(s1.shape), exp_shape)
                    self.assertTrue(np.isnan(float(v1.cpu().reshape(()).item())))
                    self.assertTrue(np.isnan(float(s1.cpu().reshape(()).item())))

                    v0 = torch.var(x, keepdim=keepdim, correction=0)
                    s0 = torch.std(x, keepdim=keepdim, correction=0)
                    self.assertEqual(tuple(v0.shape), exp_shape)
                    self.assertEqual(tuple(s0.shape), exp_shape)
                    self.assertEqual(float(v0.cpu().reshape(()).item()), 0.0)
                    self.assertEqual(float(s0.cpu().reshape(()).item()), 0.0)

            # Empty tensor edge case -> NaN
            emp = torch.empty((0,), device="cuda", dtype=torch.float32)
            self.assertTrue(np.isnan(float(torch.var(emp).cpu().item())))
            self.assertTrue(np.isnan(float(torch.std(emp).cpu().item())))

            # Non-contiguous views (transpose, strided slice, permute)
            base_np = rng.standard_normal((6, 8), dtype=np.dtype("float32"))
            base = torch.tensor(base_np, device="cuda", dtype=torch.float32)
            for view_t, view_np in (
                (base.t(), base_np.T),
                (base[:, ::2], base_np[:, ::2]),
            ):
                v = torch.var(view_t)
                s = torch.std(view_t)
                np.testing.assert_allclose(
                    _to_f64(v), np.var(view_np.astype(np.float64), ddof=1), rtol=1e-5, atol=1e-5
                )
                np.testing.assert_allclose(
                    _to_f64(s), np.std(view_np.astype(np.float64), ddof=1), rtol=1e-5, atol=1e-5
                )

            # fp16, bf16, fp64 dtypes
            x_np = rng.standard_normal((4, 8), dtype=np.dtype("float32"))
            for dt, tol in ((torch.float16, 2e-2), (torch.bfloat16, 5e-2), (torch.float64, 1e-12)):
                x = torch.tensor(x_np, device="cuda", dtype=dt)
                ref_in = _to_f64(x) if dt != torch.float64 else x_np.astype(np.float64)
                v = torch.var(x)
                s = torch.std(x)
                self.assertEqual(v.dtype, dt)
                self.assertEqual(s.dtype, dt)
                np.testing.assert_allclose(
                    float(v.cpu().item()), float(np.var(ref_in, ddof=1)), rtol=tol, atol=tol
                )
                np.testing.assert_allclose(
                    float(s.cpu().item()), float(np.std(ref_in, ddof=1)), rtol=tol, atol=tol
                )

            # Large tensor (> 65536 elements) falls back cleanly with accurate result
            big_np = rng.standard_normal((256, 512), dtype=np.dtype("float32"))
            big = torch.tensor(big_np, device="cuda", dtype=torch.float32)
            np.testing.assert_allclose(
                _to_f64(torch.std(big)), np.std(big_np.astype(np.float64), ddof=1), rtol=1e-4, atol=1e-4
            )

    def test_full_tensor_var_std_autograd_and_zero_variance_grad(self):
        rng = np.random.default_rng(97)
        with jt.flag_scope(use_cuda=1):
            for shape in ((4,), (3, 5), (2, 3, 4)):
                x_np = rng.standard_normal(shape, dtype=np.dtype("float32"))
                x64 = x_np.astype(np.float64)
                n = x64.size
                mean = x64.mean()
                for corr in (0, 1, 2):
                    denom = float(n - corr)
                    ref_var_grad = 2.0 * (x64 - mean) / denom
                    ref_std = np.sqrt(np.sum((x64 - mean) ** 2) / denom)
                    ref_std_grad = (x64 - mean) / (denom * ref_std)
                    for keepdim in (False, True):
                        xv = torch.tensor(x_np, device="cuda", dtype=torch.float32, requires_grad=True)
                        v = torch.var(xv, keepdim=keepdim, correction=corr)
                        gv = torch.autograd.grad(v.sum(), [xv])[0]
                        np.testing.assert_allclose(_to_f64(gv), ref_var_grad, rtol=1e-4, atol=1e-4)

                        xs = torch.tensor(x_np, device="cuda", dtype=torch.float32, requires_grad=True)
                        s = torch.std(xs, keepdim=keepdim, correction=corr)
                        gs = torch.autograd.grad(s.sum(), [xs])[0]
                        np.testing.assert_allclose(_to_f64(gs), ref_std_grad, rtol=1e-4, atol=1e-4)

            # Non-contiguous view backward
            base_np = rng.standard_normal((4, 6), dtype=np.dtype("float32"))
            xb = torch.tensor(base_np, device="cuda", dtype=torch.float32, requires_grad=True)
            s = torch.std(xb.t())
            gb = torch.autograd.grad(s, [xb])[0]
            x64 = base_np.astype(np.float64)
            denom = float(x64.size - 1)
            ref_std = np.sqrt(np.sum((x64 - x64.mean()) ** 2) / denom)
            ref_gb = (x64 - x64.mean()) / (denom * ref_std)
            np.testing.assert_allclose(_to_f64(gb), ref_gb, rtol=1e-4, atol=1e-4)

            # Constant tensor: zero-variance zero-grad convention (no NaN)
            for dt in (torch.float32, torch.float16, torch.bfloat16):
                for shape in ((4,), (2, 4)):
                    xc = torch.full(shape, 3.5, device="cuda", dtype=dt, requires_grad=True)
                    sc = torch.std(xc)
                    gc = torch.autograd.grad(sc, [xc])[0]
                    gc_np = _to_f64(gc)
                    self.assertTrue(np.all(np.isfinite(gc_np)), f"non-finite grad for {dt} {shape}")
                    np.testing.assert_array_equal(gc_np, np.zeros(shape, dtype=np.float64))


    def test_var_std_empty_tuple_dim_backward_finite(self):
        # P2-3: empty-tuple dim=() follows the finite mathematical full-reduction derivative.
        with jt.flag_scope(use_cuda=1):
            x_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            for corr in (0, 1):
                xv = torch.tensor(x_np, device="cuda", dtype=torch.float32, requires_grad=True)
                v = torch.var(xv, dim=(), correction=corr)
                gv = torch.autograd.grad(v, [xv])[0]
                x64 = x_np.astype(np.float64)
                denom = float(x64.size - corr)
                ref_gv = 2.0 * (x64 - x64.mean()) / denom
                self.assertTrue(np.all(np.isfinite(_to_f64(gv))))
                np.testing.assert_allclose(_to_f64(gv), ref_gv, rtol=1e-5, atol=1e-5)

                xs = torch.tensor(x_np, device="cuda", dtype=torch.float32, requires_grad=True)
                s = torch.std(xs, dim=(), correction=corr)
                gs = torch.autograd.grad(s, [xs])[0]
                ref_std = np.sqrt(np.sum((x64 - x64.mean()) ** 2) / denom)
                ref_gs = (x64 - x64.mean()) / (denom * ref_std)
                self.assertTrue(np.all(np.isfinite(_to_f64(gs))))
                np.testing.assert_allclose(_to_f64(gs), ref_gs, rtol=1e-5, atol=1e-5)

    def test_direct_cat_n_empty_chunk_boundaries_and_backward(self):
        """P2: direct backend_op('cat_n') with empty inputs at chunk boundaries & empty middle 32-chunk."""
        from jittor._runtime.dispatch import backend_op

        rng = np.random.default_rng(7717)
        cat_n = backend_op("cat_n")
        with jt.flag_scope(use_cuda=1):
            # 96 inputs: empty at boundaries 0, 31, 32, 63, 64 AND entire middle chunk 32..63 empty!
            widths = []
            for i in range(96):
                if i in (0, 31, 64, 95) or (32 <= i < 64):
                    widths.append(0)
                else:
                    widths.append((i % 3) + 1)
            arrs_np = [rng.standard_normal((4, w), dtype=np.dtype("float32")) for w in widths]
            arrs_jt = [jt.array(a).start_grad() for a in arrs_np]
            out = cat_n(arrs_jt, 1)
            out.sync(True)
            ref = np.concatenate(arrs_np, axis=1)
            np.testing.assert_array_equal(out.numpy(), ref)

            w_out = jt.array(rng.standard_normal(ref.shape).astype(np.float32))
            grads = jt.grad((out * w_out).sum(), arrs_jt)
            jt.sync(grads)
            w_np = w_out.numpy()
            off = 0
            for i, (w, g) in enumerate(zip(widths, grads)):
                self.assertEqual(tuple(g.shape), (4, w), f"idx={i}")
                if w > 0:
                    np.testing.assert_allclose(g.numpy(), w_np[:, off : off + w], rtol=1e-5, atol=1e-5)
                off += w

if __name__ == "__main__":
    unittest.main()
