"""Regression tests for FastCosineSimOp::grad() numerical stability (MC-13)."""

import unittest

import numpy as np
import pytest

import jittor as jt


def _analytical_cosine_grad_fp64(a_np, b_np, dout_np, dim, eps):
    a = a_np.astype(np.float64)
    b = b_np.astype(np.float64)
    dout = np.expand_dims(dout_np.astype(np.float64), axis=dim)
    w12 = np.sum(a * b, axis=dim, keepdims=True)
    wa = np.sum(a * a, axis=dim, keepdims=True)
    wb = np.sum(b * b, axis=dim, keepdims=True)
    eps2 = float(eps) * float(eps)
    na = np.sqrt(np.maximum(wa, eps2))
    nb = np.sqrt(np.maximum(wb, eps2))
    denom = na * nb
    sim = w12 / denom
    mask_a = (wa > eps2).astype(np.float64)
    mask_b = (wb > eps2).astype(np.float64)
    da = dout * (b / denom - mask_a * (sim / na) * (a / na))
    db = dout * (a / denom - mask_b * (sim / nb) * (b / nb))
    return da, db


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA is required for fast_cosine_sim")
class TestFastCosineSimGradOverflow(unittest.TestCase):
    def test_large_magnitude_fp32_does_not_overflow_grad(self):
        # Exact MC-13 repro: a = b = [2^35], dout = [2^35].
        # Old wa_c * na * nb = 2^140 overflowed to +Inf, giving da = 1.0 instead of 0.0.
        for exp in (35, 50):
            scale = float(2 ** exp)
            with jt.flag_scope(use_cuda=1):
                a = jt.array([[scale]], dtype="float32").start_grad()
                b = jt.array([[scale]], dtype="float32").start_grad()
                sim = jt.nn.cosine_similarity(a, b, dim=1)
                self.assertEqual(sim._producer_name(), "fast_cosine_sim")
                ga, gb = jt.grad((sim * scale).sum(), [a, b])
                np.testing.assert_allclose(sim.numpy(), [1.0], rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(ga.numpy(), [[0.0]], atol=1e-6)
                np.testing.assert_allclose(gb.numpy(), [[0.0]], atol=1e-6)

                # Anti-parallel large vectors
                b_neg = jt.array([[-scale]], dtype="float32").start_grad()
                sim_neg = jt.nn.cosine_similarity(a, b_neg, dim=1)
                ga_n, gb_n = jt.grad((sim_neg * scale).sum(), [a, b_neg])
                np.testing.assert_allclose(sim_neg.numpy(), [-1.0], rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(ga_n.numpy(), [[0.0]], atol=1e-6)
                np.testing.assert_allclose(gb_n.numpy(), [[0.0]], atol=1e-6)

    def test_large_magnitude_orthogonal_and_oblique_match_fp64_ref(self):
        scale = float(2 ** 45)
        # Row 0: orthogonal (dot=0)
        # Row 1: genuinely oblique (dot=24*scale^2 != 0, cos=24/25)
        # Row 2: genuinely oblique negative dot (dot=-2*scale^2 != 0)
        a_np = np.array(
            [[1.0, 0.0], [3.0, 4.0], [-2.0, 5.0]], dtype=np.float32
        ) * scale
        b_np = np.array(
            [[0.0, 1.0], [4.0, 3.0], [6.0, 2.0]], dtype=np.float32
        ) * scale
        dout_np = np.array([scale, 0.5 * scale, -1.25 * scale], dtype=np.float32)
        eps = 1e-8
        ref_da, ref_db = _analytical_cosine_grad_fp64(a_np, b_np, dout_np, dim=1, eps=eps)

        with jt.flag_scope(use_cuda=1):
            a = jt.array(a_np).start_grad()
            b = jt.array(b_np).start_grad()
            dout = jt.array(dout_np)
            sim = jt.nn.cosine_similarity(a, b, dim=1, eps=eps)
            self.assertEqual(sim._producer_name(), "fast_cosine_sim")
            ga, gb = jt.grad((sim * dout).sum(), [a, b])
            ga_np = ga.numpy()
            gb_np = gb.numpy()

        assert np.isfinite(ga_np).all()
        assert np.isfinite(gb_np).all()
        np.testing.assert_allclose(ga_np, ref_da, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gb_np, ref_db, rtol=1e-5, atol=1e-5)

    def test_large_magnitude_strided_non_last_dim(self):
        scale = float(2 ** 40)
        rng = np.random.RandomState(42)
        a_np = (rng.randn(2, 4, 3).astype(np.float32) + 2.0) * scale
        b_np = (rng.randn(2, 4, 3).astype(np.float32) - 1.5) * scale
        dout_np = rng.randn(2, 3).astype(np.float32) * scale
        eps = 1e-8
        ref_da, ref_db = _analytical_cosine_grad_fp64(a_np, b_np, dout_np, dim=1, eps=eps)

        with jt.flag_scope(use_cuda=1):
            a = jt.array(a_np).start_grad()
            b = jt.array(b_np).start_grad()
            dout = jt.array(dout_np)
            sim = jt.nn.cosine_similarity(a, b, dim=-2, eps=eps)
            self.assertEqual(sim._producer_name(), "fast_cosine_sim")
            ga, gb = jt.grad((sim * dout).sum(), [a, b])
            ga_np, gb_np = ga.numpy(), gb.numpy()

        assert np.isfinite(ga_np).all()
        assert np.isfinite(gb_np).all()
        np.testing.assert_allclose(ga_np, ref_da, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gb_np, ref_db, rtol=1e-5, atol=1e-5)

    def test_eps_clamp_boundary_zero_and_asymmetric(self):
        # Exact power-of-two eps so wa == eps^2 is bit-exact in FP32.
        eps = float(2 ** -10)
        a_np = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.5 * eps, 0.0],
                [eps, 0.0],
                [2.0 * eps, 0.0],
                [4.0 * eps, 0.0],
            ],
            dtype=np.float32,
        )
        b_np = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.5 * eps, 0.0],
                [eps, 0.0],
                [2.0 * eps, 0.0],
                [0.5 * eps, 0.0],
            ],
            dtype=np.float32,
        )
        dout_np = np.ones((6,), dtype=np.float32)
        ref_da, ref_db = _analytical_cosine_grad_fp64(a_np, b_np, dout_np, dim=1, eps=eps)

        with jt.flag_scope(use_cuda=1):
            a = jt.array(a_np).start_grad()
            b = jt.array(b_np).start_grad()
            sim = jt.nn.cosine_similarity(a, b, dim=1, eps=eps)
            self.assertEqual(sim._producer_name(), "fast_cosine_sim")
            ga, gb = jt.grad(sim.sum(), [a, b])
            ga_np, gb_np = ga.numpy(), gb.numpy()

        assert np.isfinite(ga_np).all()
        assert np.isfinite(gb_np).all()
        np.testing.assert_allclose(ga_np, ref_da, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gb_np, ref_db, rtol=1e-5, atol=1e-5)

        # Decimal eps=1e-4 row [2e-4, 0] cancels cleanly to 0 without ULP drift.
        eps_dec = 1e-4
        a_dec = np.array([[0.0, 0.0], [0.5 * eps_dec, 0.0], [2.0 * eps_dec, 0.0]], dtype=np.float32)
        b_dec = np.array([[1.0, 0.0], [0.5 * eps_dec, 0.0], [2.0 * eps_dec, 0.0]], dtype=np.float32)
        ref_da_d, ref_db_d = _analytical_cosine_grad_fp64(
            a_dec, b_dec, np.ones((3,), dtype=np.float32), dim=1, eps=eps_dec
        )
        with jt.flag_scope(use_cuda=1):
            ad = jt.array(a_dec).start_grad()
            bd = jt.array(b_dec).start_grad()
            sd = jt.nn.cosine_similarity(ad, bd, dim=1, eps=eps_dec)
            gad, gbd = jt.grad(sd.sum(), [ad, bd])
            np.testing.assert_allclose(gad.numpy(), ref_da_d, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(gbd.numpy(), ref_db_d, rtol=1e-5, atol=1e-5)

    def test_large_dout_small_eps_and_heterogeneous_components_no_overflow_or_underflow(self):
        # MC-13-02: large dout with tiny eps and zero a must not overflow dout / na to Inf/NaN.
        eps = float(2 ** -20)
        dout_big = float(2 ** 110)
        with jt.flag_scope(use_cuda=1):
            a = jt.array([[0.0, 0.0]], dtype="float32").start_grad()
            b = jt.array([[float(2 ** -40), 0.0]], dtype="float32").start_grad()
            sim = jt.nn.cosine_similarity(a, b, dim=1, eps=eps)
            self.assertEqual(sim._producer_name(), "fast_cosine_sim")
            ga, gb = jt.grad((sim * dout_big).sum(), [a, b])
            ga_np, gb_np = ga.numpy(), gb.numpy()
            assert np.isfinite(ga_np).all() and np.isfinite(gb_np).all()
            np.testing.assert_allclose(ga_np, [[dout_big, 0.0]], rtol=1e-6, atol=0.0)
            np.testing.assert_allclose(gb_np, [[0.0, 0.0]], atol=1e-6)

            # Both-zero inputs with large dout must stay finite zero (no Inf * 0 NaN).
            bz = jt.array([[0.0, 0.0]], dtype="float32").start_grad()
            sim_z = jt.nn.cosine_similarity(a, bz, dim=1, eps=eps)
            gaz, gbz = jt.grad((sim_z * dout_big).sum(), [a, bz])
            np.testing.assert_array_equal(gaz.numpy(), np.array([[0.0, 0.0]], dtype=np.float32))
            np.testing.assert_array_equal(gbz.numpy(), np.array([[0.0, 0.0]], dtype=np.float32))

        # MC-13-03: heterogeneous components must not prematurely underflow b[0] / nb.
        a_het = np.array([[0.0, 0.0, float(2 ** -26)]], dtype=np.float32)
        b_het = np.array([[float(2 ** -100), float(2 ** 50), 0.0]], dtype=np.float32)
        dout_het = float(2 ** 100)
        with jt.flag_scope(use_cuda=1):
            ah = jt.array(a_het).start_grad()
            bh = jt.array(b_het).start_grad()
            sh = jt.nn.cosine_similarity(ah, bh, dim=1)
            self.assertEqual(sh._producer_name(), "fast_cosine_sim")
            gah, _ = jt.grad((sh * dout_het).sum(), [ah, bh])
            gah_np = gah.numpy()
        assert np.isfinite(gah_np).all()
        np.testing.assert_allclose(
            gah_np,
            [[float(2 ** -24), float(2 ** 126), 0.0]],
            rtol=1e-5,
            atol=0.0,
        )

    def test_second_order_hvp_ordinary_and_large_scale(self):
        # Verify scaled double backward (HVP with O(scale) upstream seeds so the
        # reverse-sqrt intermediate stays representable) across ordinary, 2^35,
        # and 2^50 magnitudes. (Unscaled 2nd-order grad at 2^50 still hits the
        # pre-existing FP32 reverse-sqrt underflow -2^-151.)
        for scale in (float(2 ** -20), 1.0, 2.0, float(2 ** 35), float(2 ** 50)):
            with jt.flag_scope(use_cuda=1):
                a = jt.array([[scale, 0.0]], dtype="float32").start_grad()
                b = jt.array([[0.0, scale]], dtype="float32").start_grad()
                sim = jt.nn.cosine_similarity(a, b, dim=1)
                self.assertEqual(sim._producer_name(), "fast_cosine_sim")
                (ga,) = jt.grad((sim * scale).sum(), [a], retain_graph=True)
                (h_a,) = jt.grad((ga[0, 1] * scale), [a])
                h_np = h_a.numpy()
            assert np.isfinite(h_np).all(), (scale, h_np)
            np.testing.assert_allclose(h_np, [[-1.0, 0.0]], rtol=1e-4, atol=1e-4)

    def test_fp16_and_bf16_large_valid_range_grad_parity(self):
        for dtype, scale, rtol, atol in (
            ("float16", 1024.0, 2e-2, 2e-2),
            ("bfloat16", float(2 ** 35), 2e-2, 2e-2),
        ):
            a_np = np.array([[1.0, 0.0], [3.0, 4.0]], dtype=np.float32) * scale
            b_np = np.array([[1.0, 0.0], [4.0, 3.0]], dtype=np.float32) * scale
            with jt.flag_scope(use_cuda=1):
                a = jt.array(a_np).cast(dtype).start_grad()
                b = jt.array(b_np).cast(dtype).start_grad()
                sim = jt.nn.cosine_similarity(a, b, dim=1)
                self.assertEqual(sim._producer_name(), "fast_cosine_sim")
                dout = jt.array(np.array([scale, scale], dtype=np.float32)).cast(dtype)
                ga, gb = jt.grad((sim * dout).sum(), [a, b])
                ga_f = ga.float32().numpy()
                gb_f = gb.float32().numpy()
            ref_da, ref_db = _analytical_cosine_grad_fp64(
                a_np, b_np, np.array([scale, scale], dtype=np.float32), dim=1, eps=1e-8
            )
            assert np.isfinite(ga_f).all(), (dtype, ga_f)
            assert np.isfinite(gb_f).all(), (dtype, gb_f)
            np.testing.assert_allclose(ga_f, ref_da, rtol=rtol, atol=atol)
            np.testing.assert_allclose(gb_f, ref_db, rtol=rtol, atol=atol)

    def test_multidim_identical_cancellation_and_small_dot_no_sim_underflow(self):
        # MC-13-R3-01: multidimensional identical vectors where sqrt(wa)*sqrt(wa) != wa in FP32.
        a_id = (np.array([[1.0, 10.0]], dtype=np.float32) * float(2 ** -26))
        with jt.flag_scope(use_cuda=1):
            a = jt.array(a_id).start_grad()
            b = jt.array(a_id.copy()).start_grad()
            sim = jt.nn.cosine_similarity(a, b, dim=1, eps=1e-8)
            self.assertEqual(sim._producer_name(), "fast_cosine_sim")
            ga, gb = jt.grad(sim.sum(), [a, b])
            np.testing.assert_array_equal(ga.numpy(), np.zeros((1, 2), dtype=np.float32))
            np.testing.assert_array_equal(gb.numpy(), np.zeros((1, 2), dtype=np.float32))

        # MC-13-R3-02: tiny dot product where w12 / (na * nb) would underflow to 0 in FP32,
        # while (w12 / wa_c) * a / (na * nb) * dout remains representable (-2^-24).
        a_u = np.array([[float(2 ** -26), float(2 ** -76), 0.0]], dtype=np.float32)
        b_u = np.array([[0.0, float(2 ** -50), float(2 ** 50)]], dtype=np.float32)
        dout_u = float(2 ** 100)
        with jt.flag_scope(use_cuda=1):
            au = jt.array(a_u).start_grad()
            bu = jt.array(b_u).start_grad()
            su = jt.nn.cosine_similarity(au, bu, dim=1, eps=1e-8)
            self.assertEqual(su._producer_name(), "fast_cosine_sim")
            gau, _ = jt.grad((su * dout_u).sum(), [au, bu])
            gau_np = gau.numpy()
        assert np.isfinite(gau_np).all()
        np.testing.assert_allclose(gau_np[0, 0], -float(2 ** -24), rtol=1e-5, atol=0.0)

    def test_small_denom_projection_does_not_underflow(self):
        # MC-13-R4-01: When denom < 1, computing proj * a before dividing by denom
        # underflows tiny components to 0; pre-scaling operands by denom preserves
        # the representable gradient for both inputs.
        a_np = np.array([[float(2 ** -25), float(2 ** -99)]], dtype=np.float32)
        b_np = np.array([[float(2 ** -77), 0.0]], dtype=np.float32)
        dout_np = np.array([float(2 ** 100)], dtype=np.float32)

        for eps in (float(2 ** -26), 1e-8):
            ref_ga, ref_gb = _analytical_cosine_grad_fp64(a_np, b_np, dout_np, dim=1, eps=eps)
            with jt.flag_scope(use_cuda=1):
                a = jt.array(a_np).start_grad()
                b = jt.array(b_np).start_grad()
                dout = jt.array(dout_np)
                sim = jt.nn.cosine_similarity(a, b, dim=1, eps=eps)
                self.assertEqual(sim._producer_name(), "fast_cosine_sim")
                ga, gb = jt.grad((sim * dout).sum(), [a, b])
                ga_v, gb_v = ga.numpy(), gb.numpy()
            assert np.isfinite(ga_v).all() and np.isfinite(gb_v).all(), (eps, ga_v, gb_v)
            np.testing.assert_allclose(ga_v, ref_ga, rtol=1e-5, atol=0.0)
            np.testing.assert_allclose(gb_v, ref_gb, rtol=1e-5, atol=0.0)

            # Symmetric check (v_index == 1): swap a and b.
            ref_ga_s, ref_gb_s = _analytical_cosine_grad_fp64(b_np, a_np, dout_np, dim=1, eps=eps)
            with jt.flag_scope(use_cuda=1):
                a_s = jt.array(b_np).start_grad()
                b_s = jt.array(a_np).start_grad()
                dout_s = jt.array(dout_np)
                sim_s = jt.nn.cosine_similarity(a_s, b_s, dim=1, eps=eps)
                self.assertEqual(sim_s._producer_name(), "fast_cosine_sim")
                ga_s, gb_s = jt.grad((sim_s * dout_s).sum(), [a_s, b_s])
                ga_sv, gb_sv = ga_s.numpy(), gb_s.numpy()
            assert np.isfinite(ga_sv).all() and np.isfinite(gb_sv).all(), (eps, ga_sv, gb_sv)
            np.testing.assert_allclose(ga_sv, ref_ga_s, rtol=1e-5, atol=0.0)
            np.testing.assert_allclose(gb_sv, ref_gb_s, rtol=1e-5, atol=0.0)

    def test_large_wa_small_denom_proj_does_not_underflow(self):
        # MC-13-R5-01: When wa_c >= 1 and denom < 1 with tiny b, absorbing pre
        # into wa_c * proj_pre prevents w12 / wa_c from underflowing to 0.
        a_np = np.array([[float(2 ** 24)]], dtype=np.float32)
        b_np = np.array([[float(2 ** -126)]], dtype=np.float32)
        dout_np = np.array([float(2 ** 100)], dtype=np.float32)
        eps = float(2 ** -50)

        with jt.flag_scope(use_cuda=1):
            a = jt.array(a_np).start_grad()
            b = jt.array(b_np).stop_grad()
            dout = jt.array(dout_np)
            sim = jt.nn.cosine_similarity(a, b, dim=1, eps=eps)
            self.assertEqual(sim._producer_name(), "fast_cosine_sim")
            (ga,) = jt.grad((sim * dout).sum(), [a])
            ga_v = ga.numpy()
        assert np.isfinite(ga_v).all(), ga_v
        np.testing.assert_array_equal(ga_v, np.zeros((1, 1), dtype=np.float32))

        # Symmetric check (v_index == 1): swap a and b, differentiate w.r.t. b.
        with jt.flag_scope(use_cuda=1):
            a_s = jt.array(b_np).stop_grad()
            b_s = jt.array(a_np).start_grad()
            dout_s = jt.array(dout_np)
            sim_s = jt.nn.cosine_similarity(a_s, b_s, dim=1, eps=eps)
            self.assertEqual(sim_s._producer_name(), "fast_cosine_sim")
            (gb_s,) = jt.grad((sim_s * dout_s).sum(), [b_s])
            gb_sv = gb_s.numpy()
        assert np.isfinite(gb_sv).all(), gb_sv
        np.testing.assert_array_equal(gb_sv, np.zeros((1, 1), dtype=np.float32))
