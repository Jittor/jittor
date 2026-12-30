"""Unit tests for rotary_inv_freq, qk_rms_norm_rotary_separate, and rms_norm_exact."""
import unittest
import numpy as np

import jittor as jt
from _helpers import capability
from jittor._runtime.dispatch import override_kernel, select_kernel


def _make_cos_sin(max_pos, rotary_dim, dtype="float32"):
    half = rotary_dim // 2
    inv = np.float32(1.0) / np.power(
        np.float32(10000.0),
        (np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim)).astype(np.float32),
        dtype=np.float32,
    )
    pos = np.arange(max_pos, dtype=np.float32)[:, None]
    freqs = pos * inv[None, :]
    cs = np.concatenate([np.cos(freqs), np.sin(freqs)], axis=-1).astype(np.float32)
    return jt.array(cs).cast(dtype)


class TestServingNormRopeOps(unittest.TestCase):
    def test_cpu_rotary_inv_freq(self):
        with jt.flag_scope(use_cuda=0):
            for rdim, base in ((0, 10000.0), (64, 10000.0), (128, 500000.0), (96, 1000000.0)):
                for amp_level in (0, 5, 6):
                    with jt.flag_scope(auto_mixed_precision_level=amp_level):
                        inv = jt.nn.rotary_inv_freq(rdim, base=base)
                    self.assertEqual(str(inv.dtype), "float32")
                    self.assertEqual(tuple(inv.shape), (rdim // 2,))
                    self.assertFalse(bool(inv.requires_grad))
                    if rdim > 0:
                        exp_v = (np.arange(0, rdim, 2, dtype=np.float32) / np.float32(rdim)).astype(np.float32)
                        ref = (np.float32(1.0) / np.power(np.float32(base), exp_v, dtype=np.float32)).astype(np.float32)
                        np.testing.assert_allclose(inv.numpy(), ref, rtol=1e-6, atol=1e-12)

            with self.assertRaises(ValueError):
                jt.nn.rotary_inv_freq(63)
            with self.assertRaises(ValueError):
                jt.nn.rotary_inv_freq(64, base=0.0)
            with self.assertRaises(ValueError):
                jt.nn.rotary_inv_freq(64, base=1e-50)
            with self.assertRaises(ValueError):
                jt.nn.rotary_inv_freq(64, base=1e40)
            with self.assertRaises(ValueError):
                jt.nn.rotary_inv_freq(1 << 62)

    def test_cpu_qk_rms_norm_rotary_separate(self):
        rng = np.random.RandomState(51)
        with jt.flag_scope(use_cuda=0):
            for is_neox in (True, False):
                for head_dim, rotary_dim in ((16, 16), (24, 16), (12, 0)):
                    q_np = rng.randn(5, 4, head_dim).astype(np.float32)
                    k_np = rng.randn(5, 2, head_dim).astype(np.float32)
                    qw_np = rng.randn(head_dim).astype(np.float32)
                    kw_np = rng.randn(head_dim).astype(np.float32)
                    pos_np = np.array([0, 3, 7, -1, 100], dtype=np.int64)
                    cs = _make_cos_sin(16, max(rotary_dim, 2), "float32") if rotary_dim > 0 else jt.zeros((16, 0), dtype="float32")

                    # Compare 3D and packed 2D shapes
                    q3, k3 = jt.nn.qk_rms_norm_rotary_separate(
                        jt.array(q_np), jt.array(k_np),
                        jt.array(qw_np), jt.array(kw_np),
                        cs, jt.array(pos_np, dtype="int64"),
                        eps=1e-6, rotary_dim=rotary_dim, is_neox_style=is_neox, weight_offset=1.0,
                    )
                    q2, k2 = jt.nn.qk_rms_norm_rotary_separate(
                        jt.array(q_np.reshape(5, -1)), jt.array(k_np.reshape(5, -1)),
                        jt.array(qw_np), jt.array(kw_np),
                        cs, jt.array(pos_np, dtype="int64"),
                        eps=1e-6, rotary_dim=rotary_dim, is_neox_style=is_neox, weight_offset=1.0,
                    )
                    np.testing.assert_allclose(q2.numpy().reshape(5, 4, head_dim), q3.numpy(), rtol=1e-5, atol=1e-6)
                    np.testing.assert_allclose(k2.numpy().reshape(5, 2, head_dim), k3.numpy(), rtol=1e-5, atol=1e-6)

            # Out-of-range positions must bypass rotation completely (no 0 * Inf contamination,
            # preserve signed zero, handle negative / extreme int64 positions)
            q_inf = jt.array(np.array([[[1.0, 1.0, 1.0, -0.0], [1.0, 1.0, 1.0, -0.0]]], dtype=np.float32))
            k_inf = jt.array(np.array([[[1.0, 1.0, 1.0, -0.0], [1.0, 1.0, 1.0, -0.0]]], dtype=np.float32))
            w_inf = jt.array(np.array([1.0, 1.0, np.inf, 1.0], dtype=np.float32))
            cs_inf = _make_cos_sin(4, 4, "float32")
            for bad_pos in (-1, -(1 << 62), 1 << 62, 100):
                for neox in (True, False):
                    qo_i, ko_i = jt.nn.qk_rms_norm_rotary_separate(
                        q_inf, k_inf, w_inf, w_inf, cs_inf,
                        jt.array(np.array([bad_pos], dtype=np.int64), dtype="int64"),
                        eps=0.0, rotary_dim=4, is_neox_style=neox,
                    )
                    q_arr = qo_i.numpy()[0, 0]
                    self.assertTrue(np.isfinite(q_arr[0]) and abs(q_arr[0] - np.sqrt(4.0 / 3.0)) < 1e-5)
                    self.assertTrue(np.isposinf(q_arr[2]))
                    self.assertEqual(np.signbit(q_arr[3]), True)

            # Large finite inputs (1e19) must not overflow sum-of-squares in QK norm
            q_big_f = jt.full((2, 2, 4), 1e19, dtype="float32")
            k_big_f = jt.full((2, 2, 4), 1e19, dtype="float32")
            w_one = jt.ones((4,), dtype="float32")
            qo_bf, ko_bf = jt.nn.qk_rms_norm_rotary_separate(
                q_big_f, k_big_f, w_one, w_one, _make_cos_sin(4, 4, "float32"),
                jt.array([-1, -1], dtype="int32"), eps=1e-6, rotary_dim=4,
            )
            np.testing.assert_allclose(qo_bf.numpy(), np.ones((2, 2, 4), dtype=np.float32), rtol=1e-5, atol=1e-5)

            # Validation rejects FP32 eps underflow/overflow and weight_offset overflow
            for bad_kw in ({"eps": 1e-50}, {"eps": 1e40}, {"weight_offset": 1e40}):
                with self.assertRaises(ValueError):
                    jt.nn.qk_rms_norm_rotary_separate(
                        jt.ones((1, 1, 4), dtype="float32"),
                        jt.ones((1, 1, 4), dtype="float32"),
                        jt.ones((4,), dtype="float32"),
                        jt.ones((4,), dtype="float32"),
                        _make_cos_sin(4, 4, "float32"),
                        jt.array([0], dtype="int32"),
                        **bad_kw,
                    )

            # Reject wide cos_sin_cache that does not match rotary_dim
            with self.assertRaises(ValueError):
                jt.nn.qk_rms_norm_rotary_separate(
                    jt.ones((2, 1, 8), dtype="float32"),
                    jt.ones((2, 1, 8), dtype="float32"),
                    jt.ones((8,), dtype="float32"),
                    jt.ones((8,), dtype="float32"),
                    _make_cos_sin(4, 4, "float32"),
                    jt.array([0, 1], dtype="int32"),
                    rotary_dim=2,
                )

            # Partial frozen inputs: only Q grad keeps K stop_grad; rotary_dim=0 ignores cache grad
            q_only = jt.array(rng.randn(2, 2, 8).astype(np.float32))
            q_only.requires_grad = True
            k_frz = jt.array(rng.randn(2, 2, 8).astype(np.float32)).stop_grad()
            qw_frz = jt.ones((8,), dtype="float32").stop_grad()
            kw_frz = jt.ones((8,), dtype="float32").stop_grad()
            cs_frz = _make_cos_sin(4, 8, "float32").stop_grad()
            qo_p, ko_p = jt.nn.qk_rms_norm_rotary_separate(
                q_only, k_frz, qw_frz, kw_frz, cs_frz, jt.array([0, 1], dtype="int32"),
            )
            self.assertTrue(bool(qo_p.requires_grad))
            self.assertFalse(bool(ko_p.requires_grad))

            cs_only = _make_cos_sin(4, 8, "float32")
            cs_only.requires_grad = True
            for n_tok in (0, 2):
                qf0 = jt.zeros((n_tok, 2, 8), dtype="float32").stop_grad()
                kf0 = jt.zeros((n_tok, 2, 8), dtype="float32").stop_grad()
                p0 = jt.zeros((n_tok,), dtype="int32").stop_grad()
                qr0, kr0 = jt.nn.qk_rms_norm_rotary_separate(
                    qf0, kf0, qw_frz, kw_frz, cs_only, p0, rotary_dim=0,
                )
                self.assertFalse(bool(qr0.requires_grad))
                self.assertFalse(bool(kr0.requires_grad))
                self.assertIsNone(jt.core.grad_optional(qr0.sum(), [cs_only])[0])

            # Autograd + empty tokens + AMP 5/6
            qg = jt.array(rng.randn(3, 2, 16).astype(np.float32))
            kg = jt.array(rng.randn(3, 2, 16).astype(np.float32))
            qw = jt.array(rng.randn(16).astype(np.float32))
            kw = jt.array(rng.randn(16).astype(np.float32))
            cs_g = _make_cos_sin(8, 8, "float32")
            for t in (qg, kg, qw, kw, cs_g):
                t.requires_grad = True
            qo, ko = jt.nn.qk_rms_norm_rotary_separate(
                qg, kg, qw, kw, cs_g, jt.array([1, 2, 4], dtype="int32"),
                rotary_dim=8, is_neox_style=True,
            )
            grads = jt.grad((qo.sum() + ko.sum()), [qg, kg, qw, kw, cs_g])
            for g in grads:
                self.assertTrue(np.all(np.isfinite(g.numpy())))

            qe = jt.empty((0, 2, 16), dtype="float32")
            ke = jt.empty((0, 2, 16), dtype="float32")
            qe.requires_grad = True
            ke.requires_grad = True
            for amp_level in (5, 6):
                with jt.flag_scope(auto_mixed_precision_level=amp_level):
                    qeo, keo = jt.nn.qk_rms_norm_rotary_separate(
                        qe, ke, qw, kw, cs_g, jt.empty((0,), dtype="int32"), rotary_dim=8,
                    )
                    self.assertEqual(str(qeo.dtype), "float32")
                    self.assertIsNotNone(jt.core.grad_optional(qeo.sum(), [qe])[0])
                    self.assertIsNotNone(jt.core.grad_optional(keo.sum(), [ke])[0])

    def test_cpu_rms_norm_exact(self):
        rng = np.random.RandomState(59)
        with jt.flag_scope(use_cuda=0):
            # Weightless, 1D weight, batched 2D weight, weight_offset, fp32_residual vs rounded residual
            x_np = rng.randn(3, 4, 32).astype(np.float32)
            r_np = rng.randn(3, 4, 32).astype(np.float32)
            w1_np = rng.randn(32).astype(np.float32)
            wb_np = rng.randn(3, 32).astype(np.float32)

            # Weightless
            y0 = jt.nn.rms_norm_exact(jt.array(x_np), weight=None, eps=1e-6)
            ref0 = x_np / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-6)
            np.testing.assert_allclose(y0.numpy(), ref0, rtol=1e-5, atol=1e-5)

            # Batched affine weight [3, 32] on 3D [3, 4, 32]
            yb = jt.nn.rms_norm_exact(jt.array(x_np), weight=jt.array(wb_np), eps=1e-6, weight_offset=1.0)
            refb = ref0 * (wb_np[:, None, :] + 1.0)
            np.testing.assert_allclose(yb.numpy(), refb, rtol=1e-5, atol=1e-5)

            # fp32_residual=True vs fp32_residual=False must distinguish non-uniform BF16 rounding
            x_bf_np = np.array([[1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5]], dtype=np.float32)
            r_bf_np = np.array([[2.0**-8, 0.0, 2.0**-8, 0.0, 2.0**-8, 0.0, 2.0**-8, 0.0]], dtype=np.float32)
            x_bf = jt.array(x_bf_np).bfloat16()
            r_bf = jt.array(r_bf_np).bfloat16()
            w_bf = jt.ones((8,), dtype="bfloat16")
            with jt.no_grad():
                y_r, rr_r = jt.nn.rms_norm_exact(x_bf, w_bf, 1e-6, residual=r_bf, fp32_residual=False)
                y_f, rr_f = jt.nn.rms_norm_exact(x_bf, w_bf, 1e-6, residual=r_bf, fp32_residual=True)
            np.testing.assert_array_equal(rr_r.float32().numpy(), rr_f.float32().numpy())
            self.assertEqual(str(y_r.dtype), "bfloat16")
            self.assertEqual(str(y_f.dtype), "bfloat16")
            # Rounded sum drops 2^-8 on 1.0 (rounds to 1.0 in BF16), while fp32_residual keeps 1 + 2^-8
            r_rounded = rr_r.float32().numpy()
            ref_r = r_rounded / np.sqrt(np.mean(r_rounded * r_rounded, axis=-1, keepdims=True) + 1e-6)
            r_unrounded = x_bf.float32().numpy() + r_bf.float32().numpy()
            ref_f = r_unrounded / np.sqrt(np.mean(r_unrounded * r_unrounded, axis=-1, keepdims=True) + 1e-6)
            ref_r_bf = jt.array(ref_r.astype(np.float32)).bfloat16().float32().numpy()
            ref_f_bf = jt.array(ref_f.astype(np.float32)).bfloat16().float32().numpy()
            self.assertFalse(np.array_equal(ref_r_bf, ref_f_bf))
            np.testing.assert_array_equal(y_r.float32().numpy(), ref_r_bf)
            np.testing.assert_array_equal(y_f.float32().numpy(), ref_f_bf)

            # Large finite inputs (1e19) must not overflow sum-of-squares (and preserve NaN/Inf)
            x_huge = jt.full((1, 4), 1e19, dtype="float32")
            y_huge = jt.nn.rms_norm_exact(x_huge, weight=None, eps=1e-6)
            np.testing.assert_allclose(y_huge.numpy(), np.ones((1, 4), dtype=np.float32), rtol=1e-5, atol=1e-5)
            x_huge_g = jt.array(np.array([[1e19, 2e19, 1e19, 2e19]], dtype=np.float32))
            x_huge_g.requires_grad = True
            gh = jt.grad(jt.nn.rms_norm_exact(x_huge_g, weight=None, eps=1e-6).sum(), x_huge_g).numpy()
            self.assertTrue(np.all(np.isfinite(gh)))
            y_nan = jt.nn.rms_norm_exact(jt.array(np.array([[1.0, np.nan, 2.0, 3.0]], dtype=np.float32)), weight=None)
            self.assertTrue(np.all(np.isnan(y_nan.numpy())))

            # Portable batch_invariant=True gives bitwise parity across batch sizes including autograd
            bi_np = rng.randn(5, 37).astype(np.float32)
            bi_w = jt.array(rng.randn(37).astype(np.float32))
            bi_full = jt.array(bi_np)
            bi_full.requires_grad = True
            bi_one = jt.array(bi_np[:1])
            bi_one.requires_grad = True
            y_bi_full = jt.nn.rms_norm_exact(bi_full, bi_w, 1e-6, batch_invariant=True)
            y_bi_one = jt.nn.rms_norm_exact(bi_one, bi_w, 1e-6, batch_invariant=True)
            np.testing.assert_array_equal(y_bi_full.numpy()[:1], y_bi_one.numpy())
            g_bi_full = jt.grad(y_bi_full[0].sum(), bi_full).numpy()[:1]
            g_bi_one = jt.grad(y_bi_one[0].sum(), bi_one).numpy()
            np.testing.assert_array_equal(g_bi_full, g_bi_one)

            # FP64 precision + analytical gradient check + small eps allowed on FP64
            x64_np = np.array([[1.0, 1.0 + 1e-10, 1.0 + 2e-10, 1.0 + 3e-10]], dtype=np.float64)
            x64 = jt.array(x64_np, dtype="float64")
            x64.requires_grad = True
            y64 = jt.nn.rms_norm_exact(x64, weight=None, eps=1e-50)
            ref64 = x64_np / np.sqrt(np.mean(x64_np * x64_np, axis=-1, keepdims=True) + 1e-50)
            np.testing.assert_allclose(y64.numpy(), ref64, rtol=1e-13, atol=1e-13)
            g64 = jt.grad((y64 * jt.array(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64))).sum(), x64).numpy()
            w_loss = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64)
            inv_r = 1.0 / np.sqrt(np.mean(x64_np * x64_np, axis=-1, keepdims=True) + 1e-50)
            dot = np.mean(w_loss * x64_np, axis=-1, keepdims=True)
            ref_g64 = w_loss * inv_r - x64_np * dot * (inv_r ** 3)
            np.testing.assert_allclose(g64, ref_g64, rtol=1e-12, atol=1e-12)

            # Strided/transposed/offset-sliced input parity
            x_base = jt.array(rng.randn(6, 20).astype(np.float32))
            x_slice = x_base[1:5, 2:18].transpose(1, 0)
            y_slice = jt.nn.rms_norm_exact(x_slice, weight=None, eps=1e-6)
            y_contig = jt.nn.rms_norm_exact(x_slice.contiguous(), weight=None, eps=1e-6)
            np.testing.assert_allclose(y_slice.numpy(), y_contig.numpy(), rtol=1e-6, atol=1e-6)

            # Validation rejects FP32 eps underflow/overflow and weight_offset overflow
            for bad_kw in ({"eps": 1e-50}, {"eps": 1e40}, {"weight_offset": 1e40}):
                with self.assertRaises(ValueError):
                    jt.nn.rms_norm_exact(jt.ones((1, 4), dtype="float32"), **bad_kw)

            # Autograd + empty rows + stop_grad
            xg = jt.array(rng.randn(2, 16).astype(np.float32))
            rg = jt.array(rng.randn(2, 16).astype(np.float32))
            wg = jt.array(rng.randn(2, 16).astype(np.float32))
            for t in (xg, rg, wg):
                t.requires_grad = True
            yg, resg = jt.nn.rms_norm_exact(xg, wg, 1e-6, residual=rg, fp32_residual=True)
            gx, gr, gw = jt.grad((yg.sum() + resg.sum()), [xg, rg, wg])
            for g in (gx, gr, gw):
                self.assertTrue(np.all(np.isfinite(g.numpy())))

            x_sg = jt.ones((2, 16), dtype="float32").stop_grad()
            y_sg = jt.nn.rms_norm_exact(x_sg, weight=None)
            self.assertFalse(bool(y_sg.requires_grad))

            # Partial frozen residual: only weight requires grad -> updated residual stays stop_grad
            w_only = jt.ones((16,), dtype="float32")
            w_only.requires_grad = True
            for n_r in (0, 2):
                xf = jt.ones((n_r, 16), dtype="float32").stop_grad()
                rf = jt.ones((n_r, 16), dtype="float32").stop_grad()
                yo_p, ro_p = jt.nn.rms_norm_exact(xf, w_only, 1e-6, residual=rf)
                self.assertTrue(bool(yo_p.requires_grad))
                self.assertFalse(bool(ro_p.requires_grad))

    @unittest.skipUnless(capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required")
    def test_cuda_dispatch_and_parity(self):
        import jittor.backends.cuda.kernels.nn.serving_norm_rope_cuda as cuda_mod

        rng = np.random.RandomState(67)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            raw_inv = cuda_mod._rotary_inv_freq_cuda.__wrapped__
            raw_qk = cuda_mod._qk_rms_norm_rotary_separate_cuda.__wrapped__
            raw_rms = cuda_mod._rms_norm_exact_cuda.__wrapped__

            hits = []

            def _spy(name, fn):
                def _wrapped(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    if out is not None:
                        hits.append(name)
                    return out
                return _wrapped

            # 1. rotary_inv_freq CUDA exact FP32 division parity (including dim=96, base=1e6)
            for rdim, base in ((128, 500000.0), (96, 1000000.0)):
                with jt.flag_scope(use_cuda=0):
                    inv_cpu = jt.nn.rotary_inv_freq(rdim, base=base).numpy()
                hits.clear()
                with override_kernel("nn.rotary_inv_freq_cuda", "cuda", _spy("inv", raw_inv)):
                    inv_gpu = jt.nn.rotary_inv_freq(rdim, base=base).numpy()
                self.assertEqual(hits, ["inv"])
                np.testing.assert_allclose(inv_gpu, inv_cpu, rtol=1e-6, atol=1e-12)

            # 2. qk_rms_norm_rotary_separate CUDA vs CPU parity (partial + full, neox + interleaved)
            for dtype, tol in (("float32", 1e-4), ("float16", 2e-2), ("bfloat16", 3e-2)):
                for is_neox in (True, False):
                    q_np = rng.randn(6, 8, 96).astype(np.float32) * 0.5
                    k_np = rng.randn(6, 2, 96).astype(np.float32) * 0.5
                    qw_np = rng.randn(96).astype(np.float32) * 0.5
                    kw_np = rng.randn(96).astype(np.float32) * 0.5
                    pos_np = np.array([0, 4, 15, -1, 3, 200], dtype=np.int64)
                    with jt.flag_scope(use_cuda=0):
                        cs0 = _make_cos_sin(32, 64, dtype)
                        q0, k0 = jt.nn.qk_rms_norm_rotary_separate(
                            jt.array(q_np).cast(dtype), jt.array(k_np).cast(dtype),
                            jt.array(qw_np).cast(dtype), jt.array(kw_np).cast(dtype),
                            cs0, jt.array(pos_np, dtype="int64"),
                            eps=1e-6, rotary_dim=64, is_neox_style=is_neox, weight_offset=1.0,
                        )
                        q0_np, k0_np = q0.float32().numpy(), k0.float32().numpy()
                    hits.clear()
                    cs1 = _make_cos_sin(32, 64, dtype)
                    with override_kernel("nn.qk_rms_norm_rotary_separate_cuda", "cuda", _spy("qk", raw_qk)):
                        q1, k1 = jt.nn.qk_rms_norm_rotary_separate(
                            jt.array(q_np).cast(dtype), jt.array(k_np).cast(dtype),
                            jt.array(qw_np).cast(dtype), jt.array(kw_np).cast(dtype),
                            cs1, jt.array(pos_np, dtype="int64"),
                            eps=1e-6, rotary_dim=64, is_neox_style=is_neox, weight_offset=1.0,
                        )
                    self.assertEqual(hits, ["qk"])
                    np.testing.assert_allclose(q1.float32().numpy(), q0_np, rtol=tol, atol=tol)
                    np.testing.assert_allclose(k1.float32().numpy(), k0_np, rtol=tol, atol=tol)

            # 3. rms_norm_exact CUDA vs CPU parity + batch invariance across widths (2560, 5120, 7168)
            for width in (2560, 5120):
                x_np = rng.randn(4, width).astype(np.float32) * 0.5
                r_np = rng.randn(4, width).astype(np.float32) * 0.5
                w_np = rng.randn(width).astype(np.float32) * 0.5
                with jt.flag_scope(use_cuda=0):
                    y0, r0 = jt.nn.rms_norm_exact(
                        jt.array(x_np).bfloat16(), jt.array(w_np).bfloat16(), 1e-6,
                        residual=jt.array(r_np).bfloat16(), weight_offset=1.0, fp32_residual=True,
                    )
                    y0_np, r0_np = y0.float32().numpy(), r0.float32().numpy()
                hits.clear()
                with override_kernel("nn.rms_norm_exact_cuda", "cuda", _spy("rms", raw_rms)):
                    y1, r1 = jt.nn.rms_norm_exact(
                        jt.array(x_np).bfloat16(), jt.array(w_np).bfloat16(), 1e-6,
                        residual=jt.array(r_np).bfloat16(), weight_offset=1.0, fp32_residual=True,
                        batch_invariant=True,
                    )
                    # Batch-size invariance: single row must match row 0 of 4-row batch bit-for-bit
                    y1_single, r1_single = jt.nn.rms_norm_exact(
                        jt.array(x_np[:1]).bfloat16(), jt.array(w_np).bfloat16(), 1e-6,
                        residual=jt.array(r_np[:1]).bfloat16(), weight_offset=1.0, fp32_residual=True,
                        batch_invariant=True,
                    )
                self.assertEqual(hits, ["rms", "rms"])
                np.testing.assert_allclose(y1.float32().numpy(), y0_np, rtol=3e-2, atol=3e-2)
                np.testing.assert_allclose(r1.float32().numpy(), r0_np, rtol=1e-2, atol=1e-2)
                np.testing.assert_array_equal(y1.float32().numpy()[:1], y1_single.float32().numpy())
                np.testing.assert_array_equal(r1.float32().numpy()[:1], r1_single.float32().numpy())

            # 4. >65535 grid-stride loop shared-memory race regression for both block_reduce_sum_256 kernels
            # 4a. CUDA overflow-safe RMSNorm (1e19) + out-of-range Inf bypass + strided input
            y_huge_g = jt.nn.rms_norm_exact(jt.full((2, 4), 1e19, dtype="float32"), weight=None, eps=1e-6)
            np.testing.assert_allclose(y_huge_g.numpy(), np.ones((2, 4), dtype=np.float32), rtol=1e-5, atol=1e-5)
            q_inf_g = jt.array(np.array([[[1.0, 1.0, 1.0, -0.0]]], dtype=np.float32))
            w_inf_g = jt.array(np.array([1.0, 1.0, np.inf, 1.0], dtype=np.float32))
            qo_ig, _ = jt.nn.qk_rms_norm_rotary_separate(
                q_inf_g, q_inf_g, w_inf_g, w_inf_g, _make_cos_sin(4, 4, "float32"),
                jt.array(np.array([-1], dtype=np.int64), dtype="int64"), eps=0.0, rotary_dim=4,
            )
            self.assertTrue(np.isfinite(qo_ig.numpy()[0, 0, 0]))
            self.assertTrue(np.isposinf(qo_ig.numpy()[0, 0, 2]))
            x_tr_g = jt.array(rng.randn(6, 20).astype(np.float32))[1:5, 2:18].transpose(1, 0)
            np.testing.assert_allclose(
                jt.nn.rms_norm_exact(x_tr_g, weight=None, eps=1e-6).numpy(),
                jt.nn.rms_norm_exact(x_tr_g.contiguous(), weight=None, eps=1e-6).numpy(),
                rtol=1e-5, atol=1e-5,
            )

            n_big = 65536
            x_big_np = np.full((n_big, 64), 2.0, dtype=np.float32)
            x_big_np[0, :] = 1.0
            y_big = jt.nn.rms_norm_exact(jt.array(x_big_np), weight=None, eps=0.0)
            y_big_np = y_big.numpy()
            np.testing.assert_allclose(y_big_np[0], np.ones((64,), dtype=np.float32), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(y_big_np[-1], np.ones((64,), dtype=np.float32), rtol=1e-5, atol=1e-5)

            q_big = jt.array(x_big_np.reshape(n_big, 1, 64))
            k_big = jt.ones((n_big, 1, 64), dtype="float32")
            w_big = jt.ones((64,), dtype="float32")
            cs_big = jt.zeros((1, 0), dtype="float32")
            pos_big = jt.zeros((n_big,), dtype="int32")
            q_bo, _ = jt.nn.qk_rms_norm_rotary_separate(
                q_big, k_big, w_big, w_big, cs_big, pos_big, eps=0.0, rotary_dim=0,
            )
            q_bo_np = q_bo.numpy()
            np.testing.assert_allclose(q_bo_np[0, 0], np.ones((64,), dtype=np.float32), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(q_bo_np[-1, 0], np.ones((64,), dtype=np.float32), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()


def test_serving_norm_rope_p1_underflow_eps_overflow_and_rotary0_cuda_spy(monkeypatch):
    """P1-1: tiny nonzero inputs [[1e-30, -1e-30]] with eps=0 normalize to [1, -1]
    in both portable (FP32/FP64 + gradients) and CUDA kernels.
    P1-2: [[1e19, -1e19]] with eps=3e38 avoids total_sq/width + eps overflow -> [0.5, -0.5].
    P2-3: rotary_dim=0 with trainable unused cos_sin_cache still dispatches to CUDA.
    P2-4: full-width rotation, fp32_residual=False, batched weights, and hidden=7168."""
    import importlib
    from tests._helpers import capability as _cap
    snr_mod = importlib.import_module("jittor.nn.serving_norm_rope")

    with jt.flag_scope(use_cuda=0):
        for dt_name, val in (("float32", 1e-30), ("float64", 1e-300)):
            x = jt.array(np.array([[val, -val]], dtype=np.float64), dtype=dt_name).start_grad()
            w = jt.ones((2,), dtype=dt_name).stop_grad()
            y = jt.nn.rms_norm_exact(x, w, eps=0.0)
            np.testing.assert_allclose(y.float64().numpy(), np.array([[1.0, -1.0]]), rtol=1e-5, atol=1e-6)
            gx = jt.grad((y * jt.array(np.array([[1.0, 2.0]], dtype=np.float64), dtype=dt_name)).sum(), x)
            assert np.all(np.isfinite(gx.float64().numpy()))
            if dt_name == "float32":
                xe = jt.array(np.array([[1e19, -1e19]], dtype=np.float32)).stop_grad()
                ye = jt.nn.rms_norm_exact(xe, w, eps=3e38)
                np.testing.assert_allclose(ye.float64().numpy(), np.array([[0.5, -0.5]]), rtol=1e-4, atol=1e-5)

    if _cap.check_accelerator("cuda", backend=jt).enabled:
        hits = {"rms": 0, "qk": 0}
        orig_sel = snr_mod.select_kernel
        def spy_sel(name, *tensors):
            k = orig_sel(name, *tensors)
            if k is not None:
                if "rms_norm_exact" in name:
                    def w(*a, _k=k, **kw):
                        r = _k(*a, **kw)
                        assert r is not None
                        hits["rms"] += 1
                        return r
                    return w
                if "qk_rms_norm_rotary_separate" in name:
                    def w(*a, _k=k, **kw):
                        r = _k(*a, **kw)
                        assert r is not None
                        hits["qk"] += 1
                        return r
                    return w
            return k
        monkeypatch.setattr(snr_mod, "select_kernel", spy_sel)

        with jt.flag_scope(use_cuda=1):
            assert not jt.flags.no_grad
            q0 = jt.array(np.array([[[1e-30, -1e-30, 1e-30, -1e-30]]], dtype=np.float32)).stop_grad()
            k0 = jt.array(np.array([[[1e19, -1e19, 1e19, -1e19]]], dtype=np.float32)).stop_grad()
            wq0 = jt.ones((4,), dtype="float32").stop_grad()
            wk0 = jt.ones((4,), dtype="float32").stop_grad()
            cs_tr = jt.zeros((4, 4), dtype="float32").start_grad()
            pos0 = jt.array(np.array([0], dtype=np.int32)).stop_grad()
            qo, ko = jt.nn.qk_rms_norm_rotary_separate(q0, k0, wq0, wk0, cs_tr, pos0, rotary_dim=0, eps=0.0)
            assert qo.is_stop_grad() and ko.is_stop_grad()
            assert hits["qk"] == 1
            np.testing.assert_allclose(qo.numpy(), np.array([[[1.0, -1.0, 1.0, -1.0]]]), rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(ko.numpy(), np.array([[[1.0, -1.0, 1.0, -1.0]]]), rtol=1e-5, atol=1e-6)

            with jt.no_grad():
                xt = jt.array(np.array([[1e-30, -1e-30]], dtype=np.float32))
                wt2 = jt.ones((2,), dtype="float32")
                yt = jt.nn.rms_norm_exact(xt, wt2, eps=0.0)
                np.testing.assert_allclose(yt.numpy(), np.array([[1.0, -1.0]]), rtol=1e-5, atol=1e-6)

                xe = jt.array(np.array([[1e19, -1e19]], dtype=np.float32))
                ye = jt.nn.rms_norm_exact(xe, wt2, eps=3e38)
                np.testing.assert_allclose(ye.numpy(), np.array([[0.5, -0.5]]), rtol=1e-4, atol=1e-5)

                qo2, ko2 = jt.nn.qk_rms_norm_rotary_separate(k0, k0, wq0, wk0, cs_tr.stop_grad(), pos0, rotary_dim=0, eps=3e38)
                np.testing.assert_allclose(qo2.numpy(), np.array([[[0.5, -0.5, 0.5, -0.5]]]), rtol=1e-4, atol=1e-5)

                rng = np.random.RandomState(42)
                x7 = rng.randn(2, 7168).astype(np.float32)
                r7 = rng.randn(2, 7168).astype(np.float32)
                w7 = rng.randn(7168).astype(np.float32)
                yc, rc = jt.nn.rms_norm_exact(jt.array(x7).cast("float16"), jt.array(w7).cast("float16"), residual=jt.array(r7).cast("float16"), eps=1e-5, fp32_residual=False)
                with jt.flag_scope(use_cuda=0):
                    yp, rp = jt.nn.rms_norm_exact(jt.array(x7).cast("float16"), jt.array(w7).cast("float16"), residual=jt.array(r7).cast("float16"), eps=1e-5, fp32_residual=False)
                np.testing.assert_allclose(yc.float32().numpy(), yp.float32().numpy(), rtol=2e-2, atol=2e-2)
                np.testing.assert_allclose(rc.float32().numpy(), rp.float32().numpy(), rtol=1e-3, atol=1e-3)

                qf = rng.randn(3, 2, 16).astype(np.float32)
                kf = rng.randn(3, 1, 16).astype(np.float32)
                wqf = rng.randn(16).astype(np.float32)
                wkf = rng.randn(16).astype(np.float32)
                csf = rng.randn(8, 16).astype(np.float32)
                posf = np.array([0, 2, 5], dtype=np.int32)
                qoc, koc = jt.nn.qk_rms_norm_rotary_separate(jt.array(qf), jt.array(kf), jt.array(wqf), jt.array(wkf), jt.array(csf), jt.array(posf), rotary_dim=16, eps=1e-6)
                with jt.flag_scope(use_cuda=0):
                    qop, kop = jt.nn.qk_rms_norm_rotary_separate(jt.array(qf), jt.array(kf), jt.array(wqf), jt.array(wkf), jt.array(csf), jt.array(posf), rotary_dim=16, eps=1e-6)
                np.testing.assert_allclose(qoc.numpy(), qop.numpy(), rtol=1e-4, atol=1e-5)
                np.testing.assert_allclose(koc.numpy(), kop.numpy(), rtol=1e-4, atol=1e-5)

                xb = rng.randn(2, 3, 16).astype(np.float32)
                wb = rng.randn(2, 16).astype(np.float32)
                ybc = jt.nn.rms_norm_exact(jt.array(xb), jt.array(wb), eps=1e-5)
                with jt.flag_scope(use_cuda=0):
                    ybp = jt.nn.rms_norm_exact(jt.array(xb), jt.array(wb), eps=1e-5)
                np.testing.assert_allclose(ybc.numpy(), ybp.numpy(), rtol=1e-4, atol=1e-5)
                assert hits["rms"] >= 4 and hits["qk"] >= 3


def test_rms_norm_mid_small_backward_and_subnormal_eps_parity():
    """P1-1: CUDA rsqrt backward around 1e-12/1e-14/1e-15 must match analytical gradients without overflow.
    P1-2: Subnormal FP32 eps values (e.g. 8e-46, FLT_TRUE_MIN, midpoints) must match CPU and CUDA."""
    devs = [0, 1] if jt.has_cuda else [0]
    for dev_cuda in devs:
        with jt.flag_scope(use_cuda=dev_cuda):
            for mag in (1e-12, 1e-14, 1e-15):
                x = jt.array(np.array([[mag, mag]], dtype=np.float32), dtype="float32").start_grad()
                y = jt.nn.rms_norm_exact(x, eps=0.0)
                np.testing.assert_allclose(y.numpy(), np.array([[1.0, 1.0]], dtype=np.float32), rtol=1e-5)
                gx = jt.grad(y[0, 0], x).numpy()
                expected = np.array([[0.5 / mag, -0.5 / mag]], dtype=np.float32)
                assert np.all(np.isfinite(gx)), f"Non-finite rms_norm_exact grad dev={dev_cuda} mag={mag}: {gx}"
                np.testing.assert_allclose(gx, expected, rtol=1e-4)

                # Also verify qk_rms_norm_rotary_separate (rotary_dim=0) on the same magnitude
                q = jt.array(np.array([[[mag, mag]]], dtype=np.float32), dtype="float32").start_grad()
                k = jt.array(np.array([[[mag, mag]]], dtype=np.float32), dtype="float32").start_grad()
                w = jt.ones((2,), dtype="float32").stop_grad()
                cs_dummy = jt.zeros((2, 2), dtype="float32").stop_grad()
                pos_dummy = jt.zeros((1,), dtype="int64").stop_grad()
                q_out, k_out = jt.nn.qk_rms_norm_rotary_separate(
                    q, k, w, w, cs_dummy, pos_dummy, rotary_dim=0, eps=0.0,
                )
                gq, gk = jt.grad(q_out[0, 0, 0] + k_out[0, 0, 0], [q, k])
                for g_arr in (gq.numpy(), gk.numpy()):
                    assert np.all(np.isfinite(g_arr)), f"Non-finite qk grad dev={dev_cuda} mag={mag}: {g_arr}"
                    np.testing.assert_allclose(g_arr.reshape(1, 2), expected, rtol=1e-4)

    # P1-2: CPU/CUDA & grad/no-grad parity for accepted subnormal FP32 eps values
    f32_min_sub = float(np.nextafter(np.float32(0.0), np.float32(1.0)))  # ~1.401298e-45
    sub_eps_cases = (8e-46, f32_min_sub, 1.5 * f32_min_sub, 2.5 * f32_min_sub)
    x_sub_np = np.array([[3e-23, 3e-23]], dtype=np.float32)
    for eps_val in sub_eps_cases:
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            y_cpu = jt.nn.rms_norm_exact(jt.array(x_sub_np), eps=eps_val).numpy()
        with jt.flag_scope(use_cuda=0):
            xg = jt.array(x_sub_np).start_grad()
            y_cpu_g = jt.nn.rms_norm_exact(xg, eps=eps_val).numpy()
        np.testing.assert_allclose(y_cpu, y_cpu_g, rtol=1e-5, atol=1e-6)
        if jt.has_cuda:
            with jt.flag_scope(use_cuda=1), jt.no_grad():
                y_cuda = jt.nn.rms_norm_exact(jt.array(x_sub_np), eps=eps_val).numpy()
            with jt.flag_scope(use_cuda=1):
                xg_c = jt.array(x_sub_np).start_grad()
                y_cuda_g = jt.nn.rms_norm_exact(xg_c, eps=eps_val).numpy()
            np.testing.assert_allclose(y_cuda, y_cpu, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(y_cuda_g, y_cpu, rtol=1e-5, atol=1e-6)
