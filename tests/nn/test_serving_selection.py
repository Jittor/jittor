"""Unit tests for ragged TopK, vocab-parallel embedding, INT8 group quant, gelu_and_mul, and repetition penalty."""
import unittest
import numpy as np

import jittor as jt


class TestServingSelectionOps(unittest.TestCase):
    def _run_ragged_topk(self, use_cuda):
        rng = np.random.RandomState(11)
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            # 1) Decode 1D lengths with next_n=2 (short row + exact ties + -0.0/+0.0)
            scores_np = rng.randn(4, 300).astype(np.float32)
            scores_np[2, 5] = 10.0
            scores_np[2, 12] = 10.0
            scores_np[2, 1] = 10.0
            scores_np[3, 0] = -0.0
            scores_np[3, 1] = 0.0
            scores_np[3, 2:] = -5.0
            scores = jt.array(scores_np).float32()
            lens_1d = jt.array(np.array([4, 200], dtype=np.int32)).int32()
            with jt.no_grad():
                idx = jt.nn.ragged_topk_indices(scores, 5, lengths=lens_1d, next_n=2, check_bounds=True)
            res = idx.numpy()
            np.testing.assert_array_equal(res[0], np.array([0, 1, 2, -1, -1], dtype=np.int32))
            np.testing.assert_array_equal(res[1], np.array([0, 1, 2, 3, -1], dtype=np.int32))
            np.testing.assert_array_equal(res[2, :3], np.array([1, 5, 12], dtype=np.int32))
            np.testing.assert_array_equal(res[3, :2], np.array([0, 1], dtype=np.int32))

            # 2) Decode 2D lengths [batch, next_n] + INT64_MIN negative length safety
            lens_2d = jt.array(np.array([[2, 10], [-5, 50]], dtype=np.int64)).int64()
            with jt.no_grad():
                idx_2d = jt.nn.ragged_topk_indices(scores, 4, lengths=lens_2d, next_n=2, check_bounds=True)
            np.testing.assert_array_equal(idx_2d.numpy()[0], np.array([0, 1, -1, -1], dtype=np.int32))
            np.testing.assert_array_equal(idx_2d.numpy()[2], np.array([-1, -1, -1, -1], dtype=np.int32))
            ref_r1 = np.argsort(-scores_np[1, :10], kind="stable")[:4].astype(np.int32)
            np.testing.assert_array_equal(idx_2d.numpy()[1], ref_r1)

            min_i64 = jt.array(np.array([np.iinfo(np.int64).min], dtype=np.int64), dtype="int64")
            self.assertEqual(int(min_i64.numpy()[0]), -(1 << 63))
            with jt.no_grad():
                idx_min = jt.nn.ragged_topk_indices(scores[:2], 3, lengths=min_i64, next_n=2, check_bounds=True)
            np.testing.assert_array_equal(idx_min.numpy(), np.full((2, 3), -1, dtype=np.int32))

            # 3) Prefill starts/ends with relative_indices=True/False + strided offset view
            big_np = rng.randn(5, 400).astype(np.float32)
            big = jt.array(big_np).float32()[1:4, 10:350]
            starts = jt.array(np.array([5, 100, 300], dtype=np.int32)).int32()
            ends = jt.array(np.array([250, 103, 300], dtype=np.int32)).int32()
            with jt.no_grad():
                r_rel = jt.nn.ragged_topk_indices(big, 6, starts=starts, ends=ends, relative_indices=True, check_bounds=True)
                r_abs = jt.nn.ragged_topk_indices(big, 6, starts=starts, ends=ends, relative_indices=False, check_bounds=True)
            sub_np = big.numpy()
            ref_r0 = np.argsort(-sub_np[0, 5:250], kind="stable")[:6].astype(np.int32)
            np.testing.assert_array_equal(r_rel.numpy()[0], ref_r0)
            np.testing.assert_array_equal(r_abs.numpy()[0], ref_r0 + 5)
            np.testing.assert_array_equal(r_rel.numpy()[1], np.array([0, 1, 2, -1, -1, -1], dtype=np.int32))
            np.testing.assert_array_equal(r_abs.numpy()[1], np.array([100, 101, 102, -1, -1, -1], dtype=np.int32))
            np.testing.assert_array_equal(r_rel.numpy()[2], np.full(6, -1, dtype=np.int32))

            # 4) Wide row (4096 cols, k=512) verifying radix-select + bitonic sort exact parity
            wide_np = rng.randn(2, 4096).astype(np.float32)
            wide_np[1, 10:30] = 3.5
            wide = jt.array(wide_np).float32()
            w_lens = jt.array(np.array([3500, 4096], dtype=np.int32)).int32()
            with jt.no_grad():
                w_out = jt.nn.ragged_topk_indices(wide, 512, lengths=w_lens, check_bounds=True)
            for r, l in enumerate((3500, 4096)):
                ref = np.argsort(-wide_np[r, :l], kind="stable")[:512].astype(np.int32)
                np.testing.assert_array_equal(w_out.numpy()[r], ref)

            # 5) Bounds / non-finite rejection when check_bounds=True
            bad = scores_np.copy()
            bad[0, 2] = np.nan
            with self.assertRaises(ValueError):
                with jt.no_grad():
                    jt.nn.ragged_topk_indices(
                        jt.array(bad).float32(), 2,
                        lengths=jt.array(np.array([10, 10, 10, 10], dtype=np.int32)).int32(),
                        check_bounds=True,
                    )

            # 5b) All-short rows must not read or weakly materialize lazy scores
            with jt.flag_scope(lazy_execution=1), jt.no_grad():
                short_scores = jt.ones((2, 8), dtype="float32") + jt.zeros((2, 8), dtype="float32")
                self.assertFalse(short_scores.is_finished)
                short_lens = jt.array(np.array([0, 3], dtype=np.int32), dtype="int32")
                short_out = jt.nn.ragged_topk_indices(
                    short_scores, 4, lengths=short_lens, check_bounds=True
                )
                if not use_cuda:
                    self.assertFalse(short_scores.is_finished)
            np.testing.assert_array_equal(
                short_out.numpy(),
                np.array([[-1, -1, -1, -1], [0, 1, 2, -1]], dtype=np.int32),
            )
            short_nan = jt.array(np.full((2, 8), np.nan, dtype=np.float32), dtype="float32")
            with jt.no_grad():
                short_nan_out = jt.nn.ragged_topk_indices(
                    short_nan, 4, lengths=jt.array(np.array([0, 3], dtype=np.int32), dtype="int32"),
                    check_bounds=True,
                )
            np.testing.assert_array_equal(
                short_nan_out.numpy(),
                np.array([[-1, -1, -1, -1], [0, 1, 2, -1]], dtype=np.int32),
            )

            # 6) Grid-stride block reuse regression (rows=65536, row 0 has NaN, row 65535 valid)
            if use_cuda:
                grid_np = np.ones((65536, 4), dtype=np.float32)
                grid_np[0, 1] = np.nan
                grid_lens = jt.array(np.full((65536,), 4, dtype=np.int32)).int32()
                with self.assertRaises(ValueError):
                    with jt.no_grad():
                        jt.nn.ragged_topk_indices(jt.array(grid_np).float32(), 2, lengths=grid_lens, check_bounds=True)

    def _run_vocab_embedding(self, use_cuda):
        rng = np.random.RandomState(23)
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            for dtype in ("float32", "float16", "bfloat16"):
                w_np = rng.randn(20, 16).astype(np.float32)
                w = jt.array(w_np).cast(dtype)
                ids_np = np.array([9, 10, 16, 17, 18, 21, 22, -5, 100000], dtype=np.int64)
                ids = jt.array(ids_np).int64()
                with jt.no_grad():
                    out = jt.nn.vocab_parallel_embedding(
                        ids, w, vocab_range=(10, 18), added_range=(16, 22), padding=4,
                    )
                self.assertEqual(tuple(out.shape), (9, 16))
                self.assertEqual(str(out.dtype), dtype)
                w_q = w.detach().float32().numpy()
                o_q = out.detach().float32().numpy()
                np.testing.assert_array_equal(o_q[0], np.zeros(16, dtype=np.float32))
                np.testing.assert_array_equal(o_q[1], w_q[0])
                np.testing.assert_array_equal(o_q[2], w_q[6])
                np.testing.assert_array_equal(o_q[3], w_q[7])
                np.testing.assert_array_equal(o_q[4], w_q[14])
                np.testing.assert_array_equal(o_q[5], w_q[17])
                np.testing.assert_array_equal(o_q[6], np.zeros(16, dtype=np.float32))
                np.testing.assert_array_equal(o_q[7], np.zeros(16, dtype=np.float32))
                np.testing.assert_array_equal(o_q[8], np.zeros(16, dtype=np.float32))

            # Out-of-range extreme int64 IDs (INT64_MIN / INT64_MAX) must not overflow subtraction
            w_ext = jt.array(rng.randn(6, 4).astype(np.float32), dtype="float32")
            ext_ids = jt.array(
                np.array([np.iinfo(np.int64).min, 10, np.iinfo(np.int64).max, 14], dtype=np.int64),
                dtype="int64",
            )
            with jt.no_grad():
                o_ext = jt.nn.vocab_parallel_embedding(
                    ext_ids, w_ext, vocab_range=(10, 12), added_range=(14, 16), padding=1,
                )
            o_ext_np = o_ext.numpy()
            np.testing.assert_array_equal(o_ext_np[0], np.zeros(4, dtype=np.float32))
            np.testing.assert_array_equal(o_ext_np[1], w_ext.numpy()[0])
            np.testing.assert_array_equal(o_ext_np[2], np.zeros(4, dtype=np.float32))
            np.testing.assert_array_equal(o_ext_np[3], w_ext.numpy()[3])

            # Frozen inputs outside jt.no_grad() must produce stop_grad outputs (empty & non-empty)
            w_frz = jt.ones((4, 8), dtype="float32").stop_grad()
            y_frz = jt.nn.vocab_parallel_embedding(jt.array([0, 1], dtype="int32"), w_frz, vocab_range=(0, 4))
            y_frz_empty = jt.nn.vocab_parallel_embedding(jt.empty((0,), dtype="int32"), w_frz, vocab_range=(0, 4))
            self.assertFalse(bool(y_frz.requires_grad))
            self.assertFalse(bool(y_frz_empty.requires_grad))

            # Raw bit-pattern preservation (FP16 -0.0 and subnormal) + non-contiguous weight view
            bits = np.array([[0x8000, 0x0001, 0x7bff, 0x0000]], dtype=np.uint16)
            w_bits = jt.array(bits.view(np.float16)).float16()
            with jt.no_grad():
                o_bits = jt.nn.vocab_parallel_embedding(jt.array([0, 5]).int32(), w_bits, vocab_range=(0, 1))
            out_u16 = o_bits.numpy().view(np.uint16)
            np.testing.assert_array_equal(out_u16[0], bits[0])
            np.testing.assert_array_equal(out_u16[1], np.zeros(4, dtype=np.uint16))

            # Empty shard weight.shape == (0, 8) with non-empty ids must safely return zeros
            w_empty = jt.empty((0, 8), dtype="float32")
            with jt.no_grad():
                o_empty = jt.nn.vocab_parallel_embedding(jt.array([0, 1]).int32(), w_empty, vocab_range=(0, 0))
            self.assertEqual(tuple(o_empty.shape), (2, 8))
            np.testing.assert_array_equal(o_empty.numpy(), np.zeros((2, 8), dtype=np.float32))

            # Autograd on empty ids/ranges/weights preserves graph connectivity
            # and never leaks NaN/Inf/FP32_MAX from weight into zero outputs.
            for bad_vals in (
                np.array([[np.nan]], dtype=np.float32),
                np.array([[np.inf]], dtype=np.float32),
                np.array([[3.4e38, 3.4e38]], dtype=np.float32),
            ):
                w_bad = jt.array(bad_vals, dtype="float32")
                w_bad.requires_grad = True
                y_bad = jt.nn.vocab_parallel_embedding(
                    jt.array([0], dtype="int32"), w_bad, vocab_range=(0, 0)
                )
                np.testing.assert_array_equal(
                    y_bad.numpy(), np.zeros((1, bad_vals.shape[1]), dtype=np.float32)
                )
                g_bad = jt.core.grad_optional(y_bad.sum(), [w_bad])[0]
                self.assertIsNotNone(g_bad)
                np.testing.assert_array_equal(
                    g_bad.numpy(), np.zeros_like(bad_vals, dtype=np.float32)
                )

            for empty_shape in ((0, 8), (4, 0)):
                w_ez = jt.zeros(empty_shape, dtype="float32")
                w_ez.requires_grad = True
                y_ez = jt.nn.vocab_parallel_embedding(
                    jt.array([0, 1], dtype="int32"), w_ez, vocab_range=(0, 0)
                )
                g_ez = jt.core.grad_optional(y_ez.sum(), [w_ez])[0]
                self.assertIsNotNone(g_ez)
                self.assertEqual(tuple(g_ez.shape), empty_shape)

            w_g = jt.array(rng.randn(4, 8).astype(np.float32))
            w_g.requires_grad = True
            y_e = jt.nn.vocab_parallel_embedding(jt.empty((0,), dtype="int32"), w_g, vocab_range=(0, 4))
            g_w = jt.core.grad_optional(y_e.sum(), [w_g])[0]
            self.assertIsNotNone(g_w)
            np.testing.assert_array_equal(g_w.numpy(), np.zeros((4, 8), dtype=np.float32))

            # AMP levels 5/6 with requires_grad=True must preserve FP32 output dtype on empty & non-empty shards
            ids_nonempty = jt.array([0, 1], dtype="int32")
            ids_empty = jt.empty((0,), dtype="int32")
            w_amp = jt.array(rng.randn(4, 8).astype(np.float32))
            w_amp.requires_grad = True
            w_amp_empty = jt.zeros((0, 8), dtype="float32")
            w_amp_empty.requires_grad = True
            for amp_level in (5, 6):
                with jt.flag_scope(auto_mixed_precision_level=amp_level):
                    y_norm = jt.nn.vocab_parallel_embedding(ids_nonempty, w_amp, vocab_range=(0, 4))
                    y_empty_shard = jt.nn.vocab_parallel_embedding(ids_nonempty, w_amp, vocab_range=(0, 0))
                    y_empty_ids = jt.nn.vocab_parallel_embedding(ids_empty, w_amp, vocab_range=(0, 4))
                    y_empty_w = jt.nn.vocab_parallel_embedding(ids_nonempty, w_amp_empty, vocab_range=(0, 0))
                    for y_case, w_case in (
                        (y_norm, w_amp),
                        (y_empty_shard, w_amp),
                        (y_empty_ids, w_amp),
                        (y_empty_w, w_amp_empty),
                    ):
                        self.assertEqual(str(y_case.dtype), "float32")
                        g_case = jt.core.grad_optional(y_case.sum(), [w_case])[0]
                        self.assertIsNotNone(g_case)
                        self.assertEqual(tuple(g_case.shape), tuple(w_case.shape))

    def _run_int8_quant(self, use_cuda):
        rng = np.random.RandomState(31)
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            for dtype in ("float32", "float16", "bfloat16"):
                for gsize in (64, 128):
                    raw = rng.randn(4, gsize * 3).astype(np.float32) * 3.0
                    raw[2, gsize:2 * gsize] = 0.0
                    x = jt.array(raw).cast(dtype)
                    with jt.no_grad():
                        q, s = jt.nn.per_token_group_quant_int8(x, gsize, eps=1e-10)
                    self.assertEqual(tuple(q.shape), (4, gsize * 3))
                    self.assertEqual(str(q.dtype), "int8")
                    self.assertEqual(tuple(s.shape), (4, 3))
                    self.assertEqual(str(s.dtype), "float32")
                    x_ref = x.detach().float32().numpy().reshape(4, 3, gsize)
                    s_ref = (np.maximum(np.max(np.abs(x_ref), axis=-1), np.float32(1e-10)) / np.float32(127.0)).astype(np.float32)
                    q_ref = np.rint(np.clip(x_ref / s_ref[:, :, None], -128.0, 127.0)).astype(np.int8).reshape(4, gsize * 3)
                    np.testing.assert_allclose(s.numpy(), s_ref, rtol=1e-6, atol=1e-12)
                    np.testing.assert_array_equal(q.numpy(), q_ref)

            # Non-finite NaN input parity: NaN propagates to scale, q emits 0
            nan_x = np.ones((1, 8), dtype=np.float32)
            nan_x[0, 0] = np.nan
            with jt.no_grad():
                qn, sn = jt.nn.per_token_group_quant_int8(jt.array(nan_x).float32(), 4)
            self.assertTrue(np.isnan(sn.numpy()[0, 0]))
            self.assertAlmostEqual(float(sn.numpy()[0, 1]), 1.0 / 127.0, places=6)
            np.testing.assert_array_equal(qn.numpy()[0, :4], np.zeros(4, dtype=np.int8))
            np.testing.assert_array_equal(qn.numpy()[0, 4:], np.full(4, 127, dtype=np.int8))

            # Non-finite +/-Inf input parity: scale becomes +Inf and quantized codes emit 0
            inf_x = np.array([[np.inf, -1.0, 2.0, 0.5, -np.inf, 1.0, -2.0, 3.0]], dtype=np.float32)
            with jt.no_grad():
                qi, si = jt.nn.per_token_group_quant_int8(jt.array(inf_x).float32(), 4)
            self.assertTrue(np.isposinf(si.numpy()[0, 0]))
            self.assertTrue(np.isposinf(si.numpy()[0, 1]))
            np.testing.assert_array_equal(qi.numpy(), np.zeros((1, 8), dtype=np.int8))

            # Real AMP levels 5 and 6 must not downcast FP32 scales to FP16 (0 underflow)
            z_amp = jt.zeros((1, 8), dtype="float32")
            for amp_level in (5, 6):
                with jt.flag_scope(auto_mixed_precision_level=amp_level), jt.no_grad():
                    q_amp, s_amp = jt.nn.per_token_group_quant_int8(z_amp, 4, eps=1e-10)
                self.assertEqual(str(s_amp.dtype), "float32")
                np.testing.assert_allclose(
                    s_amp.numpy(),
                    np.full((1, 2), np.float32(1e-10) / np.float32(127.0), dtype=np.float32),
                    rtol=1e-6, atol=1e-16,
                )

            # Non-contiguous strided slice
            x_big = jt.array(rng.randn(5, 16).astype(np.float32))[1:4, 4:12]
            with jt.no_grad():
                qs, ss = jt.nn.per_token_group_quant_int8(x_big, 4)
                qc, sc = jt.nn.per_token_group_quant_int8(x_big.contiguous(), 4)
            np.testing.assert_array_equal(qs.numpy(), qc.numpy())
            np.testing.assert_allclose(ss.numpy(), sc.numpy(), rtol=1e-6, atol=1e-12)

    def _run_gelu_and_mul(self, use_cuda):
        rng = np.random.RandomState(37)
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            for dtype in ("float32", "float16", "bfloat16"):
                x = jt.array(rng.randn(3, 5, 32).astype(np.float32)).cast(dtype)
                for approx in ("none", "tanh"):
                    with jt.no_grad():
                        y = jt.nn.gelu_and_mul(x, approximate=approx)
                    self.assertEqual(tuple(y.shape), (3, 5, 16))
                    self.assertEqual(str(y.dtype), dtype)
                    ref = (jt.nn.gelu(x[..., :16].float32(), approximate=approx) * x[..., 16:].float32()).cast(dtype)
                    np.testing.assert_allclose(
                        y.detach().float32().numpy(),
                        ref.detach().float32().numpy(),
                        rtol=1e-2 if dtype != "float32" else 1e-5,
                        atol=1e-2 if dtype != "float32" else 1e-5,
                    )

            # Exact GELU negative tail avoids 1 + erf(-x) cancellation before multiplying by large up
            neg_tail = jt.array(np.array([[-6.0, 1e8], [-8.0, 1e15]], dtype=np.float32), dtype="float32")
            with jt.no_grad():
                y_tail = jt.nn.gelu_and_mul(neg_tail, approximate="none").numpy()
            np.testing.assert_allclose(y_tail[0, 0], -0.5919526, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(y_tail[1, 0], -4.976765, rtol=1e-3, atol=1e-4)

            # Frozen inputs outside jt.no_grad() must preserve requires_grad=False (empty & non-empty)
            x_frz = jt.ones((2, 6), dtype="float32").stop_grad()
            xe_frz = jt.empty((0, 6), dtype="float32").stop_grad()
            self.assertFalse(bool(jt.nn.gelu_and_mul(x_frz).requires_grad))
            self.assertFalse(bool(jt.nn.gelu_and_mul(xe_frz).requires_grad))

            # FP16 rounding-order parity regression (gate=1.146484375, up=65376 -> FP32 product overflows FP16 to +Inf)
            edge = jt.array(np.array([[1.146484375, 65376.0]], dtype=np.float16), dtype="float16")
            for amp_level in (0, 5, 6):
                with jt.flag_scope(auto_mixed_precision_level=amp_level), jt.no_grad():
                    y_edge = jt.nn.gelu_and_mul(edge, approximate="none")
                self.assertTrue(np.isposinf(y_edge.float32().numpy()[0, 0]))

            # Autograd on empty and non-empty tensors
            xg = jt.array(rng.randn(2, 6).astype(np.float32))
            xg.requires_grad = True
            yg = jt.nn.gelu_and_mul(xg, approximate="tanh")
            gx = jt.grad(yg.sum(), xg).numpy()
            self.assertEqual(gx.shape, (2, 6))
            self.assertTrue(np.all(np.isfinite(gx)))

            xe = jt.empty((0, 6), dtype="float32")
            xe.requires_grad = True
            ge = jt.grad(jt.nn.gelu_and_mul(xe).sum(), xe).numpy()
            self.assertEqual(ge.shape, (0, 6))
            for amp_level in (5, 6):
                with jt.flag_scope(auto_mixed_precision_level=amp_level):
                    ye_amp = jt.nn.gelu_and_mul(xe)
                    self.assertEqual(str(ye_amp.dtype), "float32")
                    ge_amp = jt.core.grad_optional(ye_amp.sum(), [xe])[0]
                    self.assertIsNotNone(ge_amp)
                    self.assertEqual(tuple(ge_amp.shape), (0, 6))

    def _run_repetition_penalty(self, use_cuda):
        rng = np.random.RandomState(43)
        with jt.flag_scope(use_cuda=1 if use_cuda else 0):
            for dtype in ("float32", "float16", "bfloat16"):
                l_np = rng.randn(4, 32).astype(np.float32) * 2.0
                l_np[0, 0] = 0.0
                m_np = rng.randint(0, 2, size=(4, 32)).astype(np.bool_)
                p_np = np.array([1.2, 1.5, 2.0, 1.1], dtype=np.float32)
                logits = jt.array(l_np).cast(dtype)
                mask = jt.array(m_np).bool()
                pens = jt.array(p_np).float32()
                with jt.no_grad():
                    out = jt.nn.apply_repetition_penalty(logits, mask, pens)
                self.assertEqual(tuple(out.shape), (4, 32))
                self.assertEqual(str(out.dtype), dtype)
                lq = logits.detach().float32().numpy()
                adj = np.where(lq > 0.0, lq / p_np[:, None], lq * p_np[:, None])
                ref = jt.array(np.where(m_np, adj, lq).astype(np.float32)).cast(dtype).float32().numpy()
                np.testing.assert_allclose(out.detach().float32().numpy(), ref, rtol=1e-5, atol=1e-6)

            # Frozen inputs outside jt.no_grad() must preserve requires_grad=False (empty & non-empty)
            lf = jt.ones((2, 4), dtype="float32").stop_grad()
            mf = jt.ones((2, 4), dtype="bool").stop_grad()
            pf = jt.ones((2,), dtype="float32").stop_grad()
            self.assertFalse(bool(jt.nn.apply_repetition_penalty(lf, mf, pf).requires_grad))
            self.assertFalse(
                bool(
                    jt.nn.apply_repetition_penalty(
                        jt.empty((0, 4), dtype="float32").stop_grad(),
                        jt.empty((0, 4), dtype="bool").stop_grad(),
                        jt.empty((0,), dtype="float32").stop_grad(),
                    ).requires_grad
                )
            )

            # Zero penalty on unseen / non-positive entries must not produce NaN gradient
            lg = jt.array(np.array([[-1.5, 2.0], [3.0, -0.5]], dtype=np.float32))
            lg.requires_grad = True
            mg = jt.array(np.array([[True, False], [True, True]], dtype=np.bool_)).bool()
            pg = jt.array(np.array([0.0, 2.0], dtype=np.float32))
            pg.requires_grad = True
            og = jt.nn.apply_repetition_penalty(lg, mg, pg)
            gl, gp = jt.grad(og.sum(), [lg, pg])
            np.testing.assert_allclose(gl.numpy(), np.array([[0.0, 1.0], [0.5, 2.0]], dtype=np.float32), atol=1e-6)
            np.testing.assert_allclose(gp.numpy(), np.array([-1.5, -3.0 / 4.0 - 0.5], dtype=np.float32), atol=1e-5)

            # Non-finite penalty on unseen entry must not pollute forward or backward
            ln = jt.array(np.array([[1.0]], dtype=np.float32), dtype="float32")
            ln.requires_grad = True
            mn = jt.array(np.array([[False]], dtype=np.bool_), dtype="bool")
            pn = jt.array(np.array([np.nan], dtype=np.float32), dtype="float32")
            pn.requires_grad = True
            on = jt.nn.apply_repetition_penalty(ln, mn, pn)
            self.assertAlmostEqual(float(on.numpy()[0, 0]), 1.0, places=6)
            gln, gpn = jt.grad(on.sum(), [ln, pn])
            np.testing.assert_allclose(gln.numpy(), np.array([[1.0]], dtype=np.float32), atol=1e-6)
            np.testing.assert_allclose(gpn.numpy(), np.array([0.0], dtype=np.float32), atol=1e-6)

            # Real AMP levels 5 and 6 must preserve FP32 repetition-penalty division accuracy
            l_amp = jt.array(np.array([[1e-20, -1e-20]], dtype=np.float32), dtype="float32")
            m_amp = jt.array(np.array([[True, True]], dtype=np.bool_), dtype="bool")
            p_amp = jt.array(np.array([2.0], dtype=np.float32), dtype="float32")
            for amp_level in (5, 6):
                with jt.flag_scope(auto_mixed_precision_level=amp_level), jt.no_grad():
                    o_amp = jt.nn.apply_repetition_penalty(l_amp, m_amp, p_amp)
                np.testing.assert_allclose(
                    o_amp.numpy(),
                    np.array([[0.5e-20, -2.0e-20]], dtype=np.float32),
                    rtol=1e-6, atol=1e-28,
                )

    def test_cpu_ragged_topk(self):
        self._run_ragged_topk(use_cuda=False)

    def test_cpu_vocab_embedding(self):
        self._run_vocab_embedding(use_cuda=False)

    def test_cpu_int8_quant(self):
        self._run_int8_quant(use_cuda=False)

    def test_cpu_gelu_and_mul(self):
        self._run_gelu_and_mul(use_cuda=False)

    def test_cpu_repetition_penalty(self):
        self._run_repetition_penalty(use_cuda=False)

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_cuda_serving_selection_ops(self):
        from jittor._runtime.dispatch import override_kernel, select_kernel
        from jittor.backends.cuda.kernels.nn import serving_selection_cuda as _sc

        self._run_ragged_topk(use_cuda=True)
        self._run_vocab_embedding(use_cuda=True)
        self._run_int8_quant(use_cuda=True)
        self._run_gelu_and_mul(use_cuda=True)
        self._run_repetition_penalty(use_cuda=True)

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            raw_topk = getattr(_sc._ragged_topk_indices_cuda, "__wrapped__", _sc._ragged_topk_indices_cuda)
            raw_emb = getattr(_sc._vocab_parallel_embedding_cuda, "__wrapped__", _sc._vocab_parallel_embedding_cuda)
            raw_q = getattr(_sc._per_token_group_quant_int8_cuda, "__wrapped__", _sc._per_token_group_quant_int8_cuda)
            raw_gm = getattr(_sc._gelu_and_mul_cuda, "__wrapped__", _sc._gelu_and_mul_cuda)
            raw_rep = getattr(_sc._apply_repetition_penalty_cuda, "__wrapped__", _sc._apply_repetition_penalty_cuda)

            for idt in ("int32", "int64"):
                self.assertIs(
                    select_kernel("nn.ragged_topk_indices.inference", jt.ones((2, 16), "float32"), jt.ones((2,), idt), None, None),
                    raw_topk,
                )
            for fdt in ("float32", "float16", "bfloat16"):
                for idt in ("int32", "int64"):
                    self.assertIs(
                        select_kernel("nn.vocab_parallel_embedding.inference", jt.zeros((4,), idt), jt.ones((8, 16), fdt)),
                        raw_emb,
                    )
                self.assertIs(select_kernel("nn.per_token_group_quant_int8.inference", jt.ones((2, 64), fdt)), raw_q)
                self.assertIs(select_kernel("nn.packed_gelu_and_mul.inference", jt.ones((2, 16), fdt)), raw_gm)
                self.assertIs(
                    select_kernel("nn.apply_repetition_penalty.inference", jt.ones((2, 16), fdt), jt.zeros((2, 16), "bool"), jt.ones((2,), "float32")),
                    raw_rep,
                )

        hits = {"topk": 0, "emb": 0, "quant": 0, "gelu": 0, "rep": 0}

        def _spy(key, fn):
            raw = getattr(fn, "__wrapped__", fn)

            def _wrapped(*args, **kwargs):
                res = raw(*args, **kwargs)
                self.assertIsNotNone(res, "%s CUDA kernel unexpectedly returned None" % key)
                hits[key] += 1
                return res

            return _wrapped

        with jt.flag_scope(use_cuda=1), \
             override_kernel("nn.ragged_topk_indices.inference", "cuda", _spy("topk", _sc._ragged_topk_indices_cuda)), \
             override_kernel("nn.vocab_parallel_embedding.inference", "cuda", _spy("emb", _sc._vocab_parallel_embedding_cuda)), \
             override_kernel("nn.per_token_group_quant_int8.inference", "cuda", _spy("quant", _sc._per_token_group_quant_int8_cuda)), \
             override_kernel("nn.packed_gelu_and_mul.inference", "cuda", _spy("gelu", _sc._gelu_and_mul_cuda)), \
             override_kernel("nn.apply_repetition_penalty.inference", "cuda", _spy("rep", _sc._apply_repetition_penalty_cuda)):
            with jt.no_grad():
                jt.nn.ragged_topk_indices(jt.ones((2, 16), "float32"), 4, lengths=jt.array([10, 10]).int32()).sync()
                jt.nn.vocab_parallel_embedding(jt.array([0, 1]).int32(), jt.ones((4, 8), "bfloat16"), vocab_range=(0, 4)).sync()
                jt.nn.per_token_group_quant_int8(jt.ones((2, 64), "bfloat16"), 64)[0].sync()
                jt.nn.gelu_and_mul(jt.ones((2, 16), "float16"), approximate="tanh").sync()
                jt.nn.apply_repetition_penalty(jt.ones((2, 16), "float32"), jt.ones((2, 16), "bool"), jt.ones((2,), "float32")).sync()
        self.assertEqual(hits, {"topk": 1, "emb": 1, "quant": 1, "gelu": 1, "rep": 1})

        # Explicitly CPU-placed tensors under use_cuda=1 must retain CPU placement (including empty shapes)
        with jt.flag_scope(use_cuda=0):
            cpu_scores = jt.ones((2, 8), "float32").cpu()
            cpu_scores_e = jt.empty((0, 8), "float32").cpu()
            cpu_lens = jt.array([4, 4], "int32").cpu()
            cpu_lens_e = jt.empty((0,), "int32").cpu()
            cpu_ids = jt.array([0, 1], "int32").cpu()
            cpu_ids_e = jt.empty((0,), "int32").cpu()
            cpu_w = jt.ones((4, 8), "float32").cpu().stop_grad()
            cpu_qx = jt.ones((2, 8), "float32").cpu()
            cpu_qx_e = jt.empty((0, 8), "float32").cpu()
            cpu_gx = jt.ones((2, 8), "float32").cpu().stop_grad()
            cpu_gx_e = jt.empty((0, 8), "float32").cpu().stop_grad()
            cpu_mask = jt.ones((2, 8), "bool").cpu()
            cpu_pen = jt.ones((2,), "float32").cpu().stop_grad()
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            for out_t in (
                jt.nn.ragged_topk_indices(cpu_scores, 2, lengths=cpu_lens),
                jt.nn.ragged_topk_indices(cpu_scores_e, 2, lengths=cpu_lens_e),
                jt.nn.vocab_parallel_embedding(cpu_ids, cpu_w, vocab_range=(0, 4)),
                jt.nn.vocab_parallel_embedding(cpu_ids_e, cpu_w, vocab_range=(0, 4)),
                *jt.nn.per_token_group_quant_int8(cpu_qx, 4),
                *jt.nn.per_token_group_quant_int8(cpu_qx_e, 4),
                jt.nn.gelu_and_mul(cpu_gx),
                jt.nn.gelu_and_mul(cpu_gx_e),
                jt.nn.apply_repetition_penalty(cpu_gx, cpu_mask, cpu_pen),
            ):
                self.assertEqual(int(out_t.placement_backend), 0)


if __name__ == "__main__":
    unittest.main()


def test_serving_selection_p1_nonfinite_gelu_and_trainable_nondiff_cuda(monkeypatch):
    """P1-1: consistent GELU on -inf/+inf/NaN across CPU/CUDA and grad/no-grad.
    P1-2: non-differentiable ragged_topk_indices & per_token_group_quant_int8 dispatch
    to CUDA even for trainable inputs outside jt.no_grad() and return stopped outputs.
    P2-3: negative 1D and 2D lengths represent empty rows under check_bounds=True."""
    import importlib
    import pytest
    from tests._helpers import capability as _cap
    ss_mod = importlib.import_module("jittor.nn.serving_selection")

    arr = np.array([[-np.inf, 1.0], [np.inf, 1.0], [np.nan, 1.0], [-1.0, 2.0]], dtype=np.float32)
    with jt.flag_scope(use_cuda=0):
        for approx in ("none", "tanh"):
            x_g = jt.array(arr).start_grad()
            y_g = jt.nn.gelu_and_mul(x_g, approximate=approx).numpy()
            assert y_g[0, 0] == 0.0, f"portable {approx} -inf gave {y_g[0, 0]}"
            assert np.isposinf(y_g[1, 0]), f"portable {approx} +inf gave {y_g[1, 0]}"
            assert np.isnan(y_g[2, 0]), f"portable {approx} NaN gave {y_g[2, 0]}"

    sc_cpu = jt.array(np.arange(16, dtype=np.float32).reshape(2, 8)).stop_grad()
    with jt.flag_scope(use_cuda=0):
        for neg_len in (jt.array(np.array([-1, 4], dtype=np.int32)), jt.array(np.array([[-1], [4]], dtype=np.int32))):
            out_neg = jt.nn.ragged_topk_indices(sc_cpu, k=2, lengths=neg_len, check_bounds=True).numpy()
            np.testing.assert_array_equal(out_neg[0], np.array([-1, -1], dtype=np.int32))

    if _cap.check_accelerator("cuda", backend=jt).enabled:
        hits = {"topk": 0, "quant": 0, "gelu": 0}
        orig_sel = ss_mod.select_kernel
        def spy_sel(name, *tensors):
            k = orig_sel(name, *tensors)
            if k is not None:
                for key, tag in (("ragged_topk_indices", "topk"), ("per_token_group_quant_int8", "quant"), ("gelu_and_mul", "gelu")):
                    if key in name:
                        def wrap(*a, _k=k, _tag=tag, **kw):
                            r = _k(*a, **kw)
                            assert r is not None
                            hits[_tag] += 1
                            return r
                        return wrap
            return k
        monkeypatch.setattr(ss_mod, "select_kernel", spy_sel)

        with jt.flag_scope(use_cuda=1):
            assert not jt.flags.no_grad
            with jt.no_grad():
                for approx in ("none", "tanh"):
                    x_c = jt.array(arr)
                    y_c = jt.nn.gelu_and_mul(x_c, approximate=approx).numpy()
                    assert y_c[0, 0] == 0.0, f"CUDA {approx} -inf gave {y_c[0, 0]}"
                    assert np.isposinf(y_c[1, 0]), f"CUDA {approx} +inf gave {y_c[1, 0]}"
                    assert np.isnan(y_c[2, 0]), f"CUDA {approx} NaN gave {y_c[2, 0]}"
            assert hits["gelu"] == 2

            sc_tr = jt.array(np.random.RandomState(0).randn(4, 16).astype(np.float32)).start_grad()
            lens_tr = jt.array(np.array([10, 12, 8, 16], dtype=np.int32)).stop_grad()
            idx_out = jt.nn.ragged_topk_indices(sc_tr, k=4, lengths=lens_tr, check_bounds=True)
            assert idx_out.is_stop_grad()
            assert hits["topk"] == 1

            x_tr = jt.array(np.random.RandomState(1).randn(4, 32).astype(np.float32)).start_grad()
            q_out, s_out = jt.nn.per_token_group_quant_int8(x_tr, group_size=16)
            assert q_out.is_stop_grad() and s_out.is_stop_grad()
            assert hits["quant"] == 1

            for neg_len in (jt.array(np.array([-1, 4, 4, 4], dtype=np.int32)), jt.array(np.array([[-1], [4], [4], [4]], dtype=np.int32))):
                out_neg = jt.nn.ragged_topk_indices(sc_tr, k=2, lengths=neg_len, check_bounds=True).numpy()
                np.testing.assert_array_equal(out_neg[0], np.array([-1, -1], dtype=np.int32))


def test_gelu_and_mul_large_finite_gate_gradients_cpu_and_cuda():
    """P1-1: Large finite gates (+1e20, -1e20) must produce exact finite gradients
    in both tanh and exact modes on CPU and CUDA."""
    from tests._helpers import capability as _cap
    devs = [0, 1] if _cap.check_accelerator("cuda", backend=jt).enabled else [0]
    for dev_cuda in devs:
        with jt.flag_scope(use_cuda=dev_cuda):
            for approx in ("tanh", "none"):
                x_pos = jt.array(np.array([[1e20, 1.0]], dtype=np.float32), dtype="float32").start_grad()
                y_pos = jt.nn.gelu_and_mul(x_pos, approximate=approx)
                np.testing.assert_allclose(y_pos.numpy(), np.array([[1e20]], dtype=np.float32), rtol=1e-5)
                gx_pos = jt.grad(y_pos.sum(), x_pos).numpy()
                assert np.all(np.isfinite(gx_pos)), f"Non-finite +1e20 grad dev={dev_cuda} approx={approx}: {gx_pos}"
                np.testing.assert_allclose(gx_pos, np.array([[1.0, 1e20]], dtype=np.float32), rtol=1e-5, atol=1e-5)

                x_neg = jt.array(np.array([[-1e20, 1.0]], dtype=np.float32), dtype="float32").start_grad()
                y_neg = jt.nn.gelu_and_mul(x_neg, approximate=approx)
                np.testing.assert_allclose(y_neg.numpy(), np.array([[0.0]], dtype=np.float32), atol=0.0)
                gx_neg = jt.grad(y_neg.sum(), x_neg).numpy()
                assert np.all(np.isfinite(gx_neg)), f"Non-finite -1e20 grad dev={dev_cuda} approx={approx}: {gx_neg}"
                np.testing.assert_allclose(gx_neg, np.array([[0.0, 0.0]], dtype=np.float32), atol=1e-6)
