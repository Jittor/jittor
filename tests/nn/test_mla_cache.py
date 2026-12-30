import unittest
import numpy as np

import jittor as jt
from jittor._runtime.dispatch import override_kernel, select_kernel


def _make_cos_sin(max_pos, dim_pe, dtype="float32"):
    half = dim_pe // 2
    pos = np.arange(max_pos, dtype=np.float64)[:, None]
    inv = 1.0 / (10000.0 ** (np.arange(0, half, dtype=np.float64) / max(half, 1)))
    angles = pos * inv[None, :]
    table = np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32)
    return jt.array(table).cast(dtype)


def _ref_rope(pe_np, pos_np, cs_np, interleaved=True, out_dtype=np.float32):
    half = pe_np.shape[-1] // 2
    max_pos = cs_np.shape[0]
    compute = np.float64 if out_dtype == np.float64 else np.float32
    pe = pe_np.astype(compute)
    cs = cs_np.astype(compute)
    out = np.zeros_like(pe)
    for tok in range(pe.shape[0]):
        p = int(pos_np[tok])
        if p < 0 or p >= max_pos:
            continue
        c = cs[p, :half]
        s = cs[p, half:]
        if pe.ndim == 3:
            c = c[None, :]
            s = s[None, :]
        if interleaved:
            x = pe[tok, ..., 0::2]
            y = pe[tok, ..., 1::2]
            out[tok, ..., 0::2] = x * c - y * s
            out[tok, ..., 1::2] = x * s + y * c
        else:
            x = pe[tok, ..., :half]
            y = pe[tok, ..., half:]
            out[tok, ..., :half] = x * c - y * s
            out[tok, ..., half:] = x * s + y * c
    return out.astype(out_dtype)


class TestMlaCacheOps(unittest.TestCase):
    def test_cpu_mla_concat_and_rope(self):
        rng = np.random.default_rng(100)
        with jt.flag_scope(use_cuda=0):
            # 3D nope + 3D pe, no RoPE (512 + 64)
            nope_np = rng.standard_normal((3, 4, 512)).astype(np.float16)
            pe_np = rng.standard_normal((3, 4, 64)).astype(np.float16)
            out = jt.nn.mla_concat(jt.array(nope_np), jt.array(pe_np))
            ref = np.concatenate([nope_np, pe_np], axis=-1)
            np.testing.assert_array_equal(out.numpy(), ref)

            # 3D nope + 2D shared pe broadcast (128 + 64)
            kn_np = rng.standard_normal((4, 6, 128)).astype(np.float32)
            kp_np = rng.standard_normal((4, 64)).astype(np.float32)
            out_b = jt.nn.mla_concat(jt.array(kn_np), jt.array(kp_np), broadcast_pe=True)
            ref_b = np.concatenate([kn_np, np.broadcast_to(kp_np[:, None, :], (4, 6, 64))], axis=-1)
            np.testing.assert_array_equal(out_b.numpy(), ref_b)

            # Interleaved + NeoX RoPE with out-of-bounds positions
            cs = _make_cos_sin(16, 64, "float32")
            pos_np = np.array([0, 5, -1, 16], dtype=np.int64)
            for interleaved in (True, False):
                out_r = jt.nn.mla_concat(
                    jt.array(kn_np),
                    jt.array(kp_np),
                    broadcast_pe=True,
                    positions=jt.array(pos_np),
                    cos_sin_cache=cs,
                    rotary_interleaved=interleaved,
                )
                ref_pe = _ref_rope(kp_np, pos_np, cs.numpy(), interleaved=interleaved)
                ref_r = np.concatenate(
                    [kn_np, np.broadcast_to(ref_pe[:, None, :], (4, 6, 64))], axis=-1
                )
                np.testing.assert_allclose(out_r.numpy(), ref_r, rtol=1e-5, atol=1e-5)

            # Differentiability + empty shape graph connectivity
            n_g = jt.array(rng.standard_normal((2, 3, 8)).astype(np.float32))
            p_g = jt.array(rng.standard_normal((2, 4)).astype(np.float32))
            cs4 = _make_cos_sin(8, 4, "float32")
            pos2 = jt.array(np.array([1, 3], dtype=np.int32))
            y = jt.nn.mla_concat(
                n_g, p_g, broadcast_pe=True, positions=pos2, cos_sin_cache=cs4
            )
            gn, gp = jt.grad((y * y).sum(), [n_g, p_g])
            np.testing.assert_allclose(gn.numpy(), 2.0 * n_g.numpy(), rtol=1e-5, atol=1e-5)
            # Orthogonal rotation preserves norm: sum over 3 heads => d/dp = 2 * 3 * p
            np.testing.assert_allclose(gp.numpy(), 6.0 * p_g.numpy(), rtol=1e-4, atol=1e-4)

            empty_n = jt.zeros((0, 2, 8), dtype="float32")
            empty_p = jt.zeros((0, 2, 4), dtype="float32")
            empty_out = jt.nn.mla_concat(empty_n, empty_p)
            self.assertEqual(tuple(empty_out.shape), (0, 2, 12))
            eg_n, eg_p = jt.grad(empty_out.sum(), [empty_n, empty_p])
            self.assertEqual(tuple(eg_n.shape), (0, 2, 8))
            self.assertEqual(tuple(eg_p.shape), (0, 2, 4))

            # Differentiability when ONLY cos_sin_cache requires grad
            n_stop = jt.zeros((1, 1, 2), dtype="float32").stop_grad()
            p_stop = jt.array(np.array([[2.0, 3.0]], dtype=np.float32), dtype="float32").stop_grad()
            cs_only = jt.array(np.array([[1.0, 0.0]], dtype=np.float32), dtype="float32")
            cs_only.requires_grad = True
            y_cs = jt.nn.mla_concat(
                n_stop, p_stop, broadcast_pe=True,
                positions=jt.array([0], dtype="int32"), cos_sin_cache=cs_only,
            )
            g_cs = jt.grad(y_cs.sum(), cs_only).numpy()
            np.testing.assert_allclose(g_cs, np.array([[5.0, -1.0]], dtype=np.float32), atol=1e-5)

            # Empty concat under real AMP levels 5 & 6 preserves FP32 and FP64 dtypes
            for dt in ("float32", "float64"):
                en_a = jt.zeros((1, 0, 1), dtype=dt)
                ep_a = jt.zeros((1, 2), dtype=dt)
                for amp_level in (5, 6):
                    with jt.flag_scope(auto_mixed_precision_level=amp_level), jt.no_grad():
                        eo_a = jt.nn.mla_concat(en_a, ep_a, broadcast_pe=True)
                    self.assertEqual(str(eo_a.dtype), dt)

    def test_cpu_mla_concat_and_cache(self):
        rng = np.random.default_rng(101)
        with jt.flag_scope(use_cuda=0):
            latent_np = rng.standard_normal((5, 32)).astype(np.float32)
            pe_np = rng.standard_normal((5, 16)).astype(np.float32)
            cache_init = rng.standard_normal((3, 4, 48)).astype(np.float32)
            slots_np = np.array([1, -1, 10, 12, 4], dtype=np.int64)
            cs = _make_cos_sin(16, 16, "float32")
            pos_np = np.array([2, 3, 7, 1, 9], dtype=np.int32)

            # Out-of-place keeps input untouched
            c_in = jt.array(cache_init.copy())
            c_out = jt.nn.mla_concat_and_cache(
                jt.array(latent_np),
                jt.array(pe_np),
                c_in,
                jt.array(slots_np),
                positions=jt.array(pos_np),
                cos_sin_cache=cs,
                inplace=False,
            )
            np.testing.assert_array_equal(c_in.numpy(), cache_init)

            ref = cache_init.copy()
            rot_pe = _ref_rope(pe_np, pos_np, cs.numpy(), interleaved=True)
            for tok, s in enumerate(slots_np):
                if 0 <= s < 12:
                    ref[s // 4, s % 4, :32] = latent_np[tok]
                    ref[s // 4, s % 4, 32:] = rot_pe[tok]
            np.testing.assert_allclose(c_out.numpy(), ref, rtol=1e-5, atol=1e-5)

            # In-place updates target
            c_ip = jt.array(cache_init.copy())
            with jt.no_grad():
                ret = jt.nn.mla_concat_and_cache(
                    jt.array(latent_np),
                    jt.array(pe_np),
                    c_ip,
                    jt.array(slots_np),
                    positions=jt.array(pos_np),
                    cos_sin_cache=cs,
                    inplace=True,
                )
            self.assertIs(ret, c_ip)
            np.testing.assert_allclose(c_ip.numpy(), ref, rtol=1e-5, atol=1e-5)

            # In-place aliasing regressions on CPU: zero-dim side, two-sided split view, and view cache
            with jt.no_grad():
                c_zpe = jt.array(np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32))
                x_zpe = c_zpe.reshape((2, 2))
                jt.nn.mla_concat_and_cache(
                    x_zpe, jt.zeros((2, 0), dtype="float32"), c_zpe,
                    jt.array([1, 0], dtype="int64"),
                )
                np.testing.assert_array_equal(
                    c_zpe.numpy(), np.array([[[3.0, 4.0], [1.0, 2.0]]], dtype=np.float32)
                )

                c_zlat = jt.array(np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32))
                p_zlat = c_zlat.reshape((2, 2))
                jt.nn.mla_concat_and_cache(
                    jt.zeros((2, 0), dtype="float32"), p_zlat, c_zlat,
                    jt.array([1, 0], dtype="int64"),
                )
                np.testing.assert_array_equal(
                    c_zlat.numpy(), np.array([[[3.0, 4.0], [1.0, 2.0]]], dtype=np.float32)
                )

                c_split = jt.array(np.array([[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]], dtype=np.float32))
                flat = c_split.reshape((2, 4))
                jt.nn.mla_concat_and_cache(
                    flat[:, :2], flat[:, 2:], c_split,
                    jt.array([1, 0], dtype="int64"),
                )
                np.testing.assert_array_equal(
                    c_split.numpy(),
                    np.array([[[5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0]]], dtype=np.float32),
                )

                # View cache keeps sibling pool slices untouched
                pool = jt.zeros((2, 1, 2, 2), dtype="float32")
                view_cache = pool[0]
                jt.nn.mla_concat_and_cache(
                    jt.array(np.array([[10.0], [20.0]], dtype=np.float32)),
                    jt.array(np.array([[1.0], [2.0]], dtype=np.float32)),
                    view_cache,
                    jt.array([1, 0], dtype="int64"),
                )
                np.testing.assert_array_equal(
                    view_cache.numpy(), np.array([[[20.0, 2.0], [10.0, 1.0]]], dtype=np.float32)
                )
                np.testing.assert_array_equal(pool[1].numpy(), np.zeros((1, 2, 2), dtype=np.float32))

    def test_cpu_paged_cache_gather(self):
        rng = np.random.default_rng(102)
        with jt.flag_scope(use_cuda=0):
            cache_np = rng.standard_normal((5, 4, 16)).astype(np.float32)
            # Include empty request in the middle and non-zero seq_starts
            table_np = np.array([[2, 0, 4], [1, 3, -1], [4, 1, 2]], dtype=np.int32)
            cu_np = np.array([0, 5, 5, 9], dtype=np.int32)
            starts_np = np.array([1, 0, 2], dtype=np.int32)

            out = jt.nn.paged_cache_gather(
                jt.array(cache_np),
                jt.array(table_np),
                jt.array(cu_np),
                num_tokens=10,  # 1 past cu[-1] => zero-filled
                seq_starts=jt.array(starts_np),
            )
            ref = np.zeros((10, 16), dtype=np.float32)
            for req in range(3):
                for local in range(cu_np[req + 1] - cu_np[req]):
                    src_tok = local + starts_np[req]
                    blk = table_np[req, src_tok // 4]
                    ref[cu_np[req] + local] = cache_np[blk, src_tok % 4]
            np.testing.assert_array_equal(out.numpy(), ref)

            # INT64_MIN negative begin must safely zero-fill without signed overflow
            cu_neg = jt.array(np.array([np.iinfo(np.int64).min, 1], dtype=np.int64), dtype="int64")
            self.assertEqual(int(cu_neg.numpy()[0]), -(1 << 63))
            out_neg = jt.nn.paged_cache_gather(
                jt.array(cache_np), jt.array(table_np[:1]), cu_neg, num_tokens=1
            )
            np.testing.assert_array_equal(out_neg.numpy(), np.zeros((1, 16), dtype=np.float32))

            # Empty gather
            empty = jt.nn.paged_cache_gather(
                jt.array(cache_np), jt.array(table_np), jt.array(np.zeros((4,), dtype=np.int32))
            )
            self.assertEqual(tuple(empty.shape), (0, 16))

    def test_cpu_quantize_mla_and_indexer_roundtrip(self):
        rng = np.random.default_rng(103)
        with jt.flag_scope(use_cuda=0):
            # DS-MLA 656-byte row layout: 512 latent + 4*4 scales + 64*2 BF16 pe
            lat_np = rng.standard_normal((4, 512)).astype(np.float32) * 3.0
            lat_np[1, :128] = 0.0
            lat_np[2, 256] = np.nan
            lat_np[3, 128] = np.inf
            pe_np = rng.standard_normal((4, 64)).astype(np.float32)
            slots_np = np.array([2, -1, 5, 0], dtype=np.int64)
            cache = jt.zeros((2, 4, 656), dtype="uint8")

            jt.nn.quantize_and_cache_mla(
                jt.array(lat_np).bfloat16(),
                jt.array(pe_np).bfloat16(),
                cache,
                jt.array(slots_np),
                quant_block_size=128,
            )
            c_np = cache.numpy()
            # Slot -1 did not overwrite untouched slots (e.g. block 0, off 1)
            self.assertTrue(np.all(c_np[0, 1] == 0))
            # Token 2 (slot 5 => block 1, off 1): group 2 had NaN => scale NaN and bytes 0x7F
            row2 = c_np[1, 1]
            scales2 = row2[512:528].copy().view(np.float32)
            self.assertTrue(np.isnan(scales2[2]))
            self.assertTrue(np.all(row2[256:384] == 0x7F))
            self.assertTrue(np.isfinite(scales2[0]))
            # Token 3 (slot 0 => block 0, off 0): group 1 had +Inf => scale +Inf
            row3 = c_np[0, 0]
            scales3 = row3[512:528].copy().view(np.float32)
            self.assertTrue(np.isposinf(scales3[1]))
            self.assertEqual(int(row3[128]), 0x7F)
            # Raw BF16 PE bytes preserved bit-for-bit for token 0 (slot 2 => block 0, off 2)
            pe_bf16 = jt.array(pe_np).bfloat16()
            pe_u16 = (pe_bf16.numpy().view(np.uint32) >> 16).astype(np.uint16)
            np.testing.assert_array_equal(
                c_np[0, 2, 528:].copy().view(np.uint16), pe_u16[0]
            )

            # Indexer quantize (ue8m0) + paged_indexer_gather roundtrip
            keys_np = rng.standard_normal((6, 128)).astype(np.float32) * 2.5
            keys_np[4, 7] = np.nan
            idx_slots = np.array([0, 1, 2, 4, 5, -5], dtype=np.int64)
            idx_cache = jt.zeros((2, 4, 132), dtype="uint8")
            jt.nn.quantize_and_cache_indexer(
                jt.array(keys_np).bfloat16(),
                idx_cache,
                jt.array(idx_slots),
                quant_block_size=128,
                scale_mode="ue8m0",
            )
            table = jt.array(np.array([[0, 1], [1, 0]], dtype=np.int32))
            cu = jt.array(np.array([0, 3, 5], dtype=np.int32))
            gk, gs = jt.nn.paged_indexer_gather(
                idx_cache, table, cu, quant_block_size=128
            )
            self.assertEqual(tuple(gk.shape), (5, 128))
            self.assertEqual(tuple(gs.shape), (5, 4))
            scales_out = gs.numpy().copy().view(np.float32).reshape(-1)
            # First 4 valid tokens have exact power-of-2 ue8m0 scales
            for i in range(4):
                s = float(scales_out[i])
                self.assertGreater(s, 0.0)
                self.assertEqual(np.frexp(s)[0], 0.5)
            # Token 4 (slot 5 => req 1, local 1 => block 1, off 1) had NaN
            self.assertTrue(np.isnan(scales_out[4]))
            self.assertTrue(np.all(gk.numpy()[4] == 0x7F))

    def test_validation_errors(self):
        with jt.flag_scope(use_cuda=0):
            with self.assertRaises(ValueError):
                jt.nn.mla_concat(
                    jt.zeros((2, 2, 8)),
                    jt.zeros((2, 2, 4)),
                    positions=jt.zeros((2,), dtype="int32"),
                )
            with self.assertRaises(ValueError):
                jt.nn.mla_concat(jt.zeros((2, 2, 8)), jt.zeros((2, 2, 4)), broadcast_pe=True)
            with self.assertRaises(ValueError):
                jt.nn.quantize_and_cache_mla(
                    jt.zeros((2, 100), dtype="float32"),
                    jt.zeros((2, 16), dtype="float32"),
                    jt.zeros((1, 4, 168), dtype="uint8"),
                    jt.zeros((2,), dtype="int64"),
                    quant_block_size=128,
                )
            with self.assertRaises(ValueError):
                jt.nn.quantize_and_cache_indexer(
                    jt.zeros((2, 128), dtype="float32"),
                    jt.zeros((1, 4, 132), dtype="uint8"),
                    jt.zeros((2,), dtype="int64"),
                    scale_mode="invalid",
                )
            with self.assertRaises(ValueError):
                jt.nn.paged_indexer_gather(
                    jt.zeros((1, 4, 130), dtype="uint8"),
                    jt.zeros((1, 1), dtype="int32"),
                    jt.zeros((2,), dtype="int32"),
                    quant_block_size=128,
                )

            # Regression: CUDA storage-isolation guard on independent DLPack buffers
            # (strided ancestor byte span, 4-hop reshape over pending code, fused_sgd)
            import jittor.backends.cuda.kernels.nn.mla_cache_cuda as cuda_mod

            # 1) Strided DLPack ancestor where logical nbytes < physical byte span
            buf_strided = np.arange(8, dtype=np.float32).reshape(2, 4)
            v_strided = jt.from_dlpack(buf_strided[:, :2], copy=False)
            v_target = jt.from_dlpack(buf_strided[1, :2].reshape(1, 1, 2), copy=False)
            v_strided.sync()
            v_target.sync()
            with jt.flag_scope(keep_graph=1):
                inp_slice = v_strided[0:1]
                iso_s = cuda_mod._isolate_overlapping_inputs([inp_slice], v_target)
            self.assertIsNot(iso_s[0], inp_slice)
            # Disjoint DLPack buffer stays uncloned
            buf_disj = np.zeros((1, 1, 2), dtype=np.float32)
            v_disj = jt.from_dlpack(buf_disj, copy=False)
            v_disj.sync()
            iso_d = cuda_mod._isolate_overlapping_inputs([v_disj], v_target)
            self.assertIs(iso_d[0], v_disj)

            # 2) Multi-hop reshape chain over pending jt.code output aliasing independent DLPack target
            buf_mh = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
            t_mh = jt.from_dlpack(buf_mh, copy=False)
            a_mh = jt.from_dlpack(buf_mh, copy=False)
            t_mh.sync()
            a_mh.sync()
            pending_t, = jt.code(
                [t_mh], [t_mh],
                cpu_src="for (int i = 0; i < out0->num; ++i) out0_p[i] = in0_p[i];",
                data={"_order_prepared_storage_writes": 1},
            )
            chain_in = pending_t.reshape((2, 2)).reshape((4,)).reshape((1, 4)).reshape((2, 2))
            iso_mh = cuda_mod._isolate_overlapping_inputs([chain_in], a_mh)
            self.assertIsNot(iso_mh[0], chain_in)
            pending_t.sync()

            # 3) Pending fused_sgd output over independent DLPack alias
            if hasattr(jt, "fused_sgd"):
                buf_sgd = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
                c_sgd_cpu = jt.from_dlpack(buf_sgd, copy=False)
                a_sgd_cpu = jt.from_dlpack(buf_sgd, copy=False)
                v_sgd_cpu = jt.zeros_like(c_sgd_cpu)
                g_sgd_cpu = jt.zeros_like(c_sgd_cpu)
                c_sgd_cpu.sync()
                a_sgd_cpu.sync()
                v_sgd_cpu.sync()
                g_sgd_cpu.sync()
                c_pend_cpu = jt.fused_sgd(
                    [c_sgd_cpu], [v_sgd_cpu], [g_sgd_cpu],
                    0.1, 0.0, 0.0, 0.0, False, False, False, [],
                )[0]
                in_sgd = a_sgd_cpu.reshape((2, 2))
                iso_sgd = cuda_mod._isolate_overlapping_inputs([in_sgd], c_pend_cpu)
                self.assertIsNot(iso_sgd[0], in_sgd)
                c_pend_cpu.sync()

    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_cuda_dispatch_and_parity(self):
        import jittor.backends.cuda.kernels.nn.mla_cache_cuda as cuda_mod

        rng = np.random.default_rng(2026)

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # 1. Verify REAL select_kernel dispatch BEFORE any override_kernel
            q_nope = jt.array(rng.standard_normal((4, 8, 512)).astype(np.float16))
            q_pe = jt.array(rng.standard_normal((4, 8, 64)).astype(np.float16))
            pos = jt.array(np.array([0, 3, 7, 15], dtype=np.int64))
            cs = _make_cos_sin(32, 64, "float32")
            self.assertIs(
                select_kernel("nn.mla_concat_cuda", q_nope, q_pe),
                cuda_mod._mla_concat_cuda.__wrapped__,
            )
            self.assertIs(
                select_kernel("nn.mla_concat_cuda", q_nope, q_pe, pos, cs),
                cuda_mod._mla_concat_cuda.__wrapped__,
            )

            lat = jt.array(rng.standard_normal((4, 512)).astype(np.float16))
            k_pe = jt.array(rng.standard_normal((4, 64)).astype(np.float16))
            kv_f = jt.zeros((2, 4, 576), dtype="float16")
            slots = jt.array(np.array([0, 3, -1, 6], dtype=np.int64), dtype="int64")
            self.assertIs(
                select_kernel("nn.mla_concat_and_cache_cuda", lat, k_pe, kv_f, slots),
                cuda_mod._mla_concat_and_cache_cuda.__wrapped__,
            )
            self.assertIs(
                select_kernel(
                    "nn.mla_concat_and_cache_cuda", lat, k_pe, kv_f, slots, pos, cs
                ),
                cuda_mod._mla_concat_and_cache_cuda.__wrapped__,
            )

            bt = jt.array(np.array([[0, 1], [1, 0]], dtype=np.int32), dtype="int32")
            cu = jt.array(np.array([0, 3, 5], dtype=np.int32), dtype="int32")
            st = jt.array(np.array([0, 1], dtype=np.int32), dtype="int32")
            self.assertIs(
                select_kernel("nn.paged_cache_gather_cuda", kv_f, bt, cu, st),
                cuda_mod._paged_cache_gather_cuda.__wrapped__,
            )

            lat_bf = jt.array(rng.standard_normal((4, 512)).astype(np.float32)).bfloat16()
            pe_bf = jt.array(rng.standard_normal((4, 64)).astype(np.float32)).bfloat16()
            mla_u8 = jt.zeros((2, 4, 656), dtype="uint8")
            self.assertIs(
                select_kernel("nn.quantize_and_cache_mla_cuda", lat_bf, pe_bf, mla_u8, slots),
                cuda_mod._quantize_and_cache_mla_cuda.__wrapped__,
            )

            idx_k = jt.array(rng.standard_normal((4, 128)).astype(np.float32)).bfloat16()
            idx_u8 = jt.zeros((2, 4, 132), dtype="uint8")
            self.assertIs(
                select_kernel("nn.quantize_and_cache_indexer_cuda", idx_k, idx_u8, slots),
                cuda_mod._quantize_and_cache_indexer_cuda.__wrapped__,
            )
            self.assertIs(
                select_kernel("nn.paged_indexer_gather_cuda", idx_u8, bt, cu),
                cuda_mod._paged_indexer_gather_cuda.__wrapped__,
            )

            # 2. Verify spy hit + non-None return for all 6 CUDA kernels
            hits = []

            def _make_spy(name, fn):
                def _wrapped(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    self.assertIsNotNone(out)
                    hits.append(name)
                    return out
                return _wrapped

            with override_kernel(
                "nn.mla_concat_cuda",
                "cuda",
                _make_spy("concat", cuda_mod._mla_concat_cuda.__wrapped__),
            ), override_kernel(
                "nn.mla_concat_and_cache_cuda",
                "cuda",
                _make_spy("cache", cuda_mod._mla_concat_and_cache_cuda.__wrapped__),
            ), override_kernel(
                "nn.paged_cache_gather_cuda",
                "cuda",
                _make_spy("gather", cuda_mod._paged_cache_gather_cuda.__wrapped__),
            ), override_kernel(
                "nn.quantize_and_cache_mla_cuda",
                "cuda",
                _make_spy("q_mla", cuda_mod._quantize_and_cache_mla_cuda.__wrapped__),
            ), override_kernel(
                "nn.quantize_and_cache_indexer_cuda",
                "cuda",
                _make_spy("q_idx", cuda_mod._quantize_and_cache_indexer_cuda.__wrapped__),
            ), override_kernel(
                "nn.paged_indexer_gather_cuda",
                "cuda",
                _make_spy("g_idx", cuda_mod._paged_indexer_gather_cuda.__wrapped__),
            ):
                y_c = jt.nn.mla_concat(q_nope, q_pe, positions=pos, cos_sin_cache=cs)
                jt.nn.mla_concat_and_cache(lat, k_pe, kv_f, slots, positions=pos, cos_sin_cache=cs)
                g_f = jt.nn.paged_cache_gather(kv_f, bt, cu, num_tokens=5, seq_starts=st)
                jt.nn.quantize_and_cache_mla(lat_bf, pe_bf, mla_u8, slots)
                jt.nn.quantize_and_cache_indexer(idx_k, idx_u8, slots)
                gk, gs = jt.nn.paged_indexer_gather(idx_u8, bt, cu, num_tokens=5)
                jt.sync([y_c, kv_f, g_f, mla_u8, idx_u8, gk, gs])

            self.assertEqual(hits, ["concat", "cache", "gather", "q_mla", "q_idx", "g_idx"])

        # 3. CPU vs CUDA numerical & bit-exact parity across dtypes and edge cases
        # 3a. mla_concat (raw bit preservation on FP16 NaN payload / -0.0 + RoPE)
        raw_u16 = np.array(
            [[[0x7E13, 0x8000, 0x0001, 0xFC00] * 16] * 3] * 2, dtype=np.uint16
        )
        nope_fp16 = raw_u16.view(np.float16)
        pe_fp16 = rng.standard_normal((2, 3, 16)).astype(np.float16)
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            ref_bits = jt.nn.mla_concat(jt.array(nope_fp16), jt.array(pe_fp16)).numpy()
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            gpu_bits = jt.nn.mla_concat(jt.array(nope_fp16), jt.array(pe_fp16)).numpy()
        np.testing.assert_array_equal(gpu_bits.view(np.uint16), ref_bits.view(np.uint16))

        for dtype_name, atol in (("float16", 1e-2), ("bfloat16", 2e-2), ("float32", 1e-5), ("float64", 1e-12)):
            for bcast in (False, True):
                for interleaved in (True, False):
                    n_arr = rng.standard_normal((5, 4, 32)).astype(np.float64)
                    p_arr = rng.standard_normal((5, 16) if bcast else (5, 4, 16)).astype(np.float64)
                    pos_arr = np.array([0, 4, -1, 10, 7], dtype=np.int64)
                    with jt.flag_scope(use_cuda=0), jt.no_grad():
                        cs_cpu = _make_cos_sin(10, 16, "float64" if dtype_name == "float64" else "float32")
                        y_cpu = jt.nn.mla_concat(
                            jt.array(n_arr).cast(dtype_name),
                            jt.array(p_arr).cast(dtype_name),
                            broadcast_pe=bcast,
                            positions=jt.array(pos_arr),
                            cos_sin_cache=cs_cpu,
                            rotary_interleaved=interleaved,
                        ).float64().numpy()
                    with jt.flag_scope(use_cuda=1), jt.no_grad():
                        cs_gpu = _make_cos_sin(10, 16, "float64" if dtype_name == "float64" else "float32")
                        y_gpu = jt.nn.mla_concat(
                            jt.array(n_arr).cast(dtype_name),
                            jt.array(p_arr).cast(dtype_name),
                            broadcast_pe=bcast,
                            positions=jt.array(pos_arr),
                            cos_sin_cache=cs_gpu,
                            rotary_interleaved=interleaved,
                        ).float64().numpy()
                    np.testing.assert_allclose(y_gpu, y_cpu, rtol=atol, atol=atol)

        # 3b. mla_concat_and_cache + paged_cache_gather (including lazy-reader ordering)
        lat_np = rng.standard_normal((6, 64)).astype(np.float32)
        kpe_np = rng.standard_normal((6, 16)).astype(np.float32)
        cache_init = rng.standard_normal((4, 4, 80)).astype(np.float32)
        slots_np = np.array([0, -1, 7, 15, 16, 3], dtype=np.int64)
        pos_np = np.array([1, 2, 3, -2, 4, 6], dtype=np.int32)
        table_np = np.array([[0, 1, 3], [2, 0, -1], [3, 1, 0]], dtype=np.int32)
        cu_np = np.array([0, 4, 4, 9], dtype=np.int32)
        starts_np = np.array([0, 0, 1], dtype=np.int32)

        with jt.flag_scope(use_cuda=0), jt.no_grad():
            cs0 = _make_cos_sin(16, 16, "float32")
            c0 = jt.array(cache_init.copy())
            jt.nn.mla_concat_and_cache(
                jt.array(lat_np), jt.array(kpe_np), c0, jt.array(slots_np),
                positions=jt.array(pos_np), cos_sin_cache=cs0,
            )
            g0 = jt.nn.paged_cache_gather(
                c0, jt.array(table_np), jt.array(cu_np), num_tokens=10, seq_starts=jt.array(starts_np)
            )
            c0_np, g0_np = c0.numpy(), g0.numpy()

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            cs1 = _make_cos_sin(16, 16, "float32")
            c1 = jt.array(cache_init.copy())
            # Lazy reader before in-place scatter must observe pre-scatter values
            lazy_before = c1.clone()
            jt.nn.mla_concat_and_cache(
                jt.array(lat_np), jt.array(kpe_np), c1, jt.array(slots_np),
                positions=jt.array(pos_np), cos_sin_cache=cs1,
            )
            g1 = jt.nn.paged_cache_gather(
                c1, jt.array(table_np), jt.array(cu_np), num_tokens=10, seq_starts=jt.array(starts_np)
            )
            before_np, c1_np, g1_np = lazy_before.numpy(), c1.numpy(), g1.numpy()

        np.testing.assert_array_equal(before_np, cache_init)
        np.testing.assert_allclose(c1_np, c0_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g1_np, g0_np, rtol=1e-5, atol=1e-5)

        # 3b2. Overlapping input/cache storage views must not race on CUDA
        ov_init = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            c_ov = jt.array(ov_init.copy(), dtype="float32")
            flat_ov = c_ov.reshape((-1,))
            lat_ov = flat_ov[:2].reshape((2, 1))
            pe_ov = flat_ov[2:].reshape((2, 1))
            jt.nn.mla_concat_and_cache(
                lat_ov, pe_ov, c_ov, jt.array([1, 0], dtype="int64")
            )
            np.testing.assert_array_equal(
                c_ov.numpy(), np.array([[[2.0, 4.0], [1.0, 3.0]]], dtype=np.float32)
            )

        # 3b3. Differentiable cos_sin_cache only must preserve gradient on CUDA too
        with jt.flag_scope(use_cuda=1):
            n_s = jt.zeros((1, 1, 2), dtype="float32").stop_grad()
            p_s = jt.array(np.array([[2.0, 3.0]], dtype=np.float32), dtype="float32").stop_grad()
            cs_s = jt.array(np.array([[1.0, 0.0]], dtype=np.float32), dtype="float32")
            cs_s.requires_grad = True
            y_s = jt.nn.mla_concat(
                n_s, p_s, broadcast_pe=True,
                positions=jt.array([0], dtype="int32"), cos_sin_cache=cs_s,
            )
            np.testing.assert_allclose(
                jt.grad(y_s.sum(), cs_s).numpy(),
                np.array([[5.0, -1.0]], dtype=np.float32),
                atol=1e-5,
            )

        # 3c. Bit-exact CPU vs CUDA FP8 E4M3FN parity across all 65,536 BF16 values
        all_bf16_u16 = np.arange(65536, dtype=np.uint16)
        all_bf16_f32 = (all_bf16_u16.astype(np.uint32) << 16).view(np.float32)
        # Keep finite values in one test (512 rows of 128) + special NaN/Inf/zero/subnormal rows
        finite_vals = np.where(np.isfinite(all_bf16_f32), all_bf16_f32, np.float32(0.0)).reshape(128, 512)
        pe_dummy = rng.standard_normal((128, 64)).astype(np.float32)
        slots_all = np.arange(128, dtype=np.int64)
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            c_mla_cpu = jt.zeros((16, 8, 656), dtype="uint8")
            jt.nn.quantize_and_cache_mla(
                jt.array(finite_vals).bfloat16(),
                jt.array(pe_dummy).bfloat16(),
                c_mla_cpu,
                jt.array(slots_all),
            )
            mla_cpu_np = c_mla_cpu.numpy()
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            c_mla_gpu = jt.zeros((16, 8, 656), dtype="uint8")
            jt.nn.quantize_and_cache_mla(
                jt.array(finite_vals).bfloat16(),
                jt.array(pe_dummy).bfloat16(),
                c_mla_gpu,
                jt.array(slots_all),
            )
            mla_gpu_np = c_mla_gpu.numpy()
        np.testing.assert_array_equal(mla_gpu_np, mla_cpu_np)

        # Special values (NaN, -NaN, +Inf, -Inf, -0.0, subnormals, 448.0, 432.0)
        special_lat = np.zeros((4, 512), dtype=np.float32)
        special_lat[0, :8] = [0.0, -0.0, 2.0**-9, 1.5 * 2.0**-9, 2.5 * 2.0**-9, 432.0, 448.0, -448.0]
        special_lat[1, 10] = np.nan
        special_lat[2, 200] = np.inf
        special_lat[2, 201] = -np.inf
        special_lat[3, :] = 1e-40
        spec_pe = rng.standard_normal((4, 64)).astype(np.float32)
        spec_slots = np.array([0, 3, 5, -2], dtype=np.int64)
        for dtype_name in ("float32", "float16", "bfloat16"):
            with jt.flag_scope(use_cuda=0), jt.no_grad():
                row_b = 512 + 16 + 64 * (4 if dtype_name == "float32" else 2)
                c0 = jt.zeros((2, 4, row_b), dtype="uint8")
                jt.nn.quantize_and_cache_mla(
                    jt.array(special_lat).cast(dtype_name),
                    jt.array(spec_pe).cast(dtype_name),
                    c0,
                    jt.array(spec_slots),
                )
                r0 = c0.numpy()
            with jt.flag_scope(use_cuda=1), jt.no_grad():
                c1 = jt.zeros((2, 4, row_b), dtype="uint8")
                jt.nn.quantize_and_cache_mla(
                    jt.array(special_lat).cast(dtype_name),
                    jt.array(spec_pe).cast(dtype_name),
                    c1,
                    jt.array(spec_slots),
                )
                r1 = c1.numpy()
            np.testing.assert_array_equal(r1, r0)

        # 3d. Indexer quantize (ue8m0 + fp32) + paged_indexer_gather bit-exact parity
        idx_vals = finite_vals.reshape(512, 128)[:32].copy()
        idx_vals[5, 13] = np.nan
        idx_vals[7, 0] = np.inf
        idx_vals[9, :] = 0.0
        idx_slots = np.arange(32, dtype=np.int64)
        idx_slots[3] = -1
        idx_table = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [7, 0, -1, -1]], dtype=np.int32)
        idx_cu = np.array([0, 10, 10, 22], dtype=np.int32)
        for mode in ("ue8m0", "fp32"):
            with jt.flag_scope(use_cuda=0), jt.no_grad():
                ic0 = jt.zeros((8, 4, 132), dtype="uint8")
                jt.nn.quantize_and_cache_indexer(
                    jt.array(idx_vals).bfloat16(), ic0, jt.array(idx_slots), scale_mode=mode
                )
                gk0, gs0 = jt.nn.paged_indexer_gather(
                    ic0, jt.array(idx_table), jt.array(idx_cu), num_tokens=24
                )
                ic0_np, gk0_np, gs0_np = ic0.numpy(), gk0.numpy(), gs0.numpy()
            with jt.flag_scope(use_cuda=1), jt.no_grad():
                ic1 = jt.zeros((8, 4, 132), dtype="uint8")
                jt.nn.quantize_and_cache_indexer(
                    jt.array(idx_vals).bfloat16(), ic1, jt.array(idx_slots), scale_mode=mode
                )
                gk1, gs1 = jt.nn.paged_indexer_gather(
                    ic1, jt.array(idx_table), jt.array(idx_cu), num_tokens=24
                )
                ic1_np, gk1_np, gs1_np = ic1.numpy(), gk1.numpy(), gs1.numpy()
            np.testing.assert_array_equal(ic1_np, ic0_np)
            np.testing.assert_array_equal(gk1_np, gk0_np)
            np.testing.assert_array_equal(gs1_np, gs0_np)

        # 3e. Multi-row block loop safety (> 65535 rows)
        big_keys = jt.ones((70000, 128), dtype="bfloat16")
        big_slots = jt.arange(70000, dtype="int64")
        big_cache = jt.zeros((1100, 64, 132), dtype="uint8")
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            jt.nn.quantize_and_cache_indexer(big_keys, big_cache, big_slots, scale_mode="ue8m0")
            # Check first and last token
            last_slot = 69999
            b, o = last_slot // 64, last_slot % 64
            c_last = big_cache[b].numpy().reshape(-1)
            self.assertGreater(int(c_last[o * 128]), 0)

        # 3f. CUDA overlapping-input isolation (contiguous view of cache), synced root dispatch, and non-root view cache
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            from jittor.backends.cuda.kernels.nn import mla_cache_cuda as _mc

            raw_mla = getattr(_mc._mla_concat_and_cache_cuda, "__wrapped__", _mc._mla_concat_and_cache_cuda)
            raw_qmla = getattr(_mc._quantize_and_cache_mla_cuda, "__wrapped__", _mc._quantize_and_cache_mla_cuda)
            raw_qidx = getattr(_mc._quantize_and_cache_indexer_cuda, "__wrapped__", _mc._quantize_and_cache_indexer_cuda)
            hits = []

            def _spy(name, fn):
                def _wrapped(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    if out is not None:
                        hits.append(name)
                    return out
                return _wrapped

            # Synced materialized root caches MUST still execute on the CUDA fast path
            c_sync_mla = jt.zeros((2, 4, 4), dtype="float32")
            c_sync_mla.sync()
            c_sync_qmla = jt.zeros((2, 4, 148), dtype="uint8")
            c_sync_qmla.sync()
            c_sync_qidx = jt.zeros((2, 4, 132), dtype="uint8")
            c_sync_qidx.sync()
            with override_kernel("nn.mla_concat_and_cache_cuda", "cuda", _spy("mla", raw_mla)), \
                    override_kernel("nn.quantize_and_cache_mla_cuda", "cuda", _spy("qmla", raw_qmla)), \
                    override_kernel("nn.quantize_and_cache_indexer_cuda", "cuda", _spy("qidx", raw_qidx)):
                jt.nn.mla_concat_and_cache(
                    jt.ones((2, 2), dtype="float32"),
                    jt.ones((2, 2), dtype="float32"),
                    c_sync_mla,
                    jt.array([0, 1], dtype="int64"),
                )
                jt.nn.quantize_and_cache_mla(
                    jt.ones((2, 128), dtype="bfloat16"),
                    jt.ones((2, 8), dtype="bfloat16"),
                    c_sync_qmla,
                    jt.array([0, 1], dtype="int64"),
                    quant_block_size=128,
                )
                jt.nn.quantize_and_cache_indexer(
                    jt.ones((2, 128), dtype="bfloat16"),
                    c_sync_qidx,
                    jt.array([0, 1], dtype="int64"),
                    quant_block_size=128,
                )
            self.assertEqual(hits, ["mla", "qmla", "qidx"])

            c_ov = jt.array(np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32))
            c_ov.sync()
            flat_ov = c_ov.reshape((2, 2))
            hits.clear()
            with override_kernel("nn.mla_concat_and_cache_cuda", "cuda", _spy("mla_ov", raw_mla)):
                jt.nn.mla_concat_and_cache(
                    flat_ov[:, :1], flat_ov[:, 1:], c_ov,
                    jt.array([1, 0], dtype="int64"),
                )
            self.assertEqual(hits, ["mla_ov"])
            np.testing.assert_array_equal(
                c_ov.numpy(), np.array([[[3.0, 4.0], [1.0, 2.0]]], dtype=np.float32)
            )
            c_z = jt.array(np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32))
            c_z.sync()
            hits.clear()
            with override_kernel("nn.mla_concat_and_cache_cuda", "cuda", _spy("mla_z", raw_mla)):
                jt.nn.mla_concat_and_cache(
                    c_z.reshape((2, 2)), jt.zeros((2, 0), dtype="float32"), c_z,
                    jt.array([1, 0], dtype="int64"),
                )
            self.assertEqual(hits, ["mla_z"])
            np.testing.assert_array_equal(
                c_z.numpy(), np.array([[[3.0, 4.0], [1.0, 2.0]]], dtype=np.float32)
            )
            pool_cu = jt.zeros((2, 1, 2, 2), dtype="float32")
            pool_cu.sync()
            vc = pool_cu[0]
            jt.nn.mla_concat_and_cache(
                jt.array(np.array([[10.0], [20.0]], dtype=np.float32)),
                jt.array(np.array([[1.0], [2.0]], dtype=np.float32)),
                vc,
                jt.array([1, 0], dtype="int64"),
            )
            np.testing.assert_array_equal(
                vc.numpy(), np.array([[[20.0, 2.0], [10.0, 1.0]]], dtype=np.float32)
            )
            np.testing.assert_array_equal(pool_cu[1].numpy(), np.zeros((1, 2, 2), dtype="float32"))

            # Multi-hop reshape chain over DLPack/pending-code & pending fused_sgd isolation
            c_mh = jt.array(np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32))
            c_mh.sync()
            x_mh = c_mh.reshape((2, 2)).reshape((4,)).reshape((1, 4)).reshape((2, 2))
            hits.clear()
            with override_kernel("nn.mla_concat_and_cache_cuda", "cuda", _spy("mla_mh", raw_mla)):
                jt.nn.mla_concat_and_cache(
                    x_mh, jt.zeros((2, 0), dtype="float32"), c_mh,
                    jt.array([1, 0], dtype="int64"),
                )
            self.assertEqual(hits, ["mla_mh"])
            np.testing.assert_array_equal(
                c_mh.numpy(), np.array([[[3.0, 4.0], [1.0, 2.0]]], dtype=np.float32)
            )

            # Pending fused_sgd output aliasing via shared buffer
            if hasattr(jt, "fused_sgd"):
                c_sgd = jt.array(np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32))
                v_sgd = jt.zeros_like(c_sgd)
                g_sgd = jt.zeros_like(c_sgd)
                c_sgd.sync()
                v_sgd.sync()
                g_sgd.sync()
                c_pend = jt.fused_sgd(
                    [c_sgd], [v_sgd], [g_sgd],
                    0.1, 0.0, 0.0, 0.0, False, False, False, [],
                )[0]
                x_sgd = c_sgd.reshape((2, 2))
                jt.nn.mla_concat_and_cache(
                    x_sgd, jt.zeros((2, 0), dtype="float32"), c_pend,
                    jt.array([1, 0], dtype="int64"),
                )
                np.testing.assert_array_equal(
                    c_pend.numpy(), np.array([[[3.0, 4.0], [1.0, 2.0]]], dtype=np.float32)
                )

    def test_review_regressions_and_fp8_oracles(self):
        # P0-1: Unchecked gather dimensions must raise ValueError before allocation
        with jt.flag_scope(use_cuda=0):
            with self.assertRaises(ValueError):
                jt.nn.paged_cache_gather(
                    jt.zeros((1, 2, 16), dtype="float32"),
                    jt.zeros((1, 1), dtype="int32"),
                    jt.array([0, 1], dtype="int32"),
                    num_tokens=1 << 60,
                )
            with self.assertRaises(ValueError):
                jt.nn.paged_indexer_gather(
                    jt.zeros((1, 2, 132), dtype="uint8"),
                    jt.zeros((1, 1), dtype="int32"),
                    jt.array([0, 1], dtype="int32"),
                    num_tokens=1 << 60,
                    quant_block_size=128,
                )

        # P2-6: Independent expected-byte oracle vectors for FP8 E4M3FN and UE8M0
        from jittor.nn.mla_cache import _ceil_pow2_f32_numpy, _encode_fp8_e4m3fn_numpy
        fp8_inputs = np.array([
            0.0, -0.0,
            2.0**-9, -(2.0**-9),        # smallest subnormal -> 0x01 / 0x81
            2.0**-10,                   # exact half-way to 0 (tie-to-even -> 0x00)
            3.0 * 2.0**-10,             # tie-to-even -> 0x02
            1.0, -1.0,                  # 0x38 / 0xB8
            1.5,                        # 0x3C
            448.0, -448.0,              # max finite -> 0x7E / 0xFE
            500.0, -500.0,              # saturate finite -> 0x7E / 0xFE
            np.inf, -np.inf,            # satfinite -> 0x7E / 0xFE
            np.nan,                     # canonical quiet NaN -> 0x7F
        ], dtype=np.float32)
        fp8_expected = np.array([
            0x00, 0x80,
            0x01, 0x81,
            0x00,
            0x02,
            0x38, 0xB8,
            0x3C,
            0x7E, 0xFE,
            0x7E, 0xFE,
            0x7E, 0xFE,
            0x7F,
        ], dtype=np.uint8)
        np.testing.assert_array_equal(_encode_fp8_e4m3fn_numpy(fp8_inputs), fp8_expected)

        ue_in = np.array([0.25, 0.2500001, 0.5, 1.0, 1.000001, 2.0**-127, 3.0 * 2.0**-129], dtype=np.float32)
        ue_exp = np.array([0.25, 0.5, 0.5, 1.0, 2.0, 2.0**-127, 2.0**-127], dtype=np.float32)
        np.testing.assert_array_equal(_ceil_pow2_f32_numpy(ue_in), ue_exp)

        devices = [0, 1] if jt.has_cuda else [0]
        for use_cuda in devices:
            with jt.flag_scope(use_cuda=use_cuda):
                # P1-3: Trainable kv_cache rejected outside no_grad; requires_grad preserved inside no_grad
                lat = jt.ones((2, 4), dtype="float32")
                pe = jt.ones((2, 2), dtype="float32")
                c_tr = jt.zeros((1, 4, 6), dtype="float32")
                c_tr.requires_grad = True
                slots = jt.array([0, 1], dtype="int64")
                with self.assertRaises(RuntimeError):
                    jt.nn.mla_concat_and_cache(lat, pe, c_tr, slots, inplace=True)
                with jt.no_grad():
                    jt.nn.mla_concat_and_cache(lat, pe, c_tr, slots, inplace=True)
                    self.assertTrue(bool(c_tr.requires_grad))
                    jt.nn.mla_concat_and_cache(
                        jt.empty((0, 4), dtype="float32"),
                        jt.empty((0, 2), dtype="float32"),
                        c_tr,
                        jt.empty((0,), dtype="int64"),
                        inplace=True,
                    )
                    self.assertTrue(bool(c_tr.requires_grad))

                # P1-2: Portable quantized cache updates preserve caller physical storage & sliced pool views
                with jt.no_grad():
                    pool_mla = jt.zeros((2, 1, 2, 140), dtype="uint8")
                    pool_mla.sync()
                    view_mla = pool_mla[0]
                    ptr_before = int(view_mla._mem_ptr_now)
                    jt.nn.quantize_and_cache_mla(
                        jt.full((1, 128), 2.0, dtype="float32"),
                        jt.full((1, 2), 3.0, dtype="float32"),
                        view_mla,
                        jt.array([1], dtype="int64"),
                        quant_block_size=128,
                        inplace=True,
                    )
                    view_mla.sync()
                    self.assertEqual(int(view_mla._mem_ptr_now), ptr_before)
                    self.assertTrue(np.any(pool_mla[0].numpy()[0, 1] != 0))
                    self.assertTrue(np.all(pool_mla[1].numpy() == 0))

                    pool_idx = jt.zeros((2, 1, 2, 132), dtype="uint8")
                    pool_idx.sync()
                    view_idx = pool_idx[0]
                    ptr_idx_before = int(view_idx._mem_ptr_now)
                    jt.nn.quantize_and_cache_indexer(
                        jt.full((1, 128), 2.0, dtype="float32"),
                        view_idx,
                        jt.array([0], dtype="int64"),
                        quant_block_size=128,
                        inplace=True,
                    )
                    view_idx.sync()
                    self.assertEqual(int(view_idx._mem_ptr_now), ptr_idx_before)
                    self.assertTrue(np.any(pool_idx[0].numpy() != 0))
                    self.assertTrue(np.all(pool_idx[1].numpy() == 0))

                # P1-4: Duplicate active slots deterministically follow last-token-wins across all 3 scatter ops
                with jt.no_grad():
                    dup_slots = jt.array([1, 1, 0, 1], dtype="int64")
                    lat_d = jt.array(
                        np.stack([np.full(128, float(i + 1), dtype=np.float32) for i in range(4)]),
                        dtype="float32",
                    )
                    pe_d = jt.array(
                        np.stack([np.full(4, float(i + 10), dtype=np.float32) for i in range(4)]),
                        dtype="float32",
                    )
                    for _ in range(5):
                        c_dup = jt.zeros((1, 2, 132), dtype="float32")
                        jt.nn.mla_concat_and_cache(lat_d, pe_d, c_dup, dup_slots)
                        np.testing.assert_array_equal(c_dup.numpy()[0, 0, :128], np.full(128, 3.0, dtype=np.float32))
                        np.testing.assert_array_equal(c_dup.numpy()[0, 1, :128], np.full(128, 4.0, dtype=np.float32))
                        np.testing.assert_array_equal(c_dup.numpy()[0, 1, 128:], np.full(4, 13.0, dtype=np.float32))

                        c_qdup = jt.zeros((1, 2, 128 + 4 + 16), dtype="uint8")
                        jt.nn.quantize_and_cache_mla(lat_d, pe_d, c_qdup, dup_slots, quant_block_size=128)
                        c_qref = jt.zeros((1, 2, 128 + 4 + 16), dtype="uint8")
                        jt.nn.quantize_and_cache_mla(
                            lat_d[jt.array([2, 3], dtype="int32")],
                            pe_d[jt.array([2, 3], dtype="int32")],
                            c_qref,
                            jt.array([0, 1], dtype="int64"),
                            quant_block_size=128,
                        )
                        np.testing.assert_array_equal(c_qdup.numpy(), c_qref.numpy())

                        c_idup = jt.zeros((1, 2, 132), dtype="uint8")
                        jt.nn.quantize_and_cache_indexer(lat_d, c_idup, dup_slots, quant_block_size=128)
                        c_iref = jt.zeros((1, 2, 132), dtype="uint8")
                        jt.nn.quantize_and_cache_indexer(
                            lat_d[jt.array([2, 3], dtype="int32")],
                            c_iref,
                            jt.array([0, 1], dtype="int64"),
                            quant_block_size=128,
                        )
                        np.testing.assert_array_equal(c_idup.numpy(), c_iref.numpy())

        # P1-5: Explicit CPU placement preserved under use_cuda=1
        if jt.has_cuda:
            with jt.flag_scope(use_cuda=0):
                cn = jt.zeros((0, 2, 4), dtype="float32").cpu()
                cp = jt.zeros((0, 2, 2), dtype="float32").cpu()
                cc = jt.zeros((1, 2, 4), dtype="float32").cpu()
                cbt = jt.zeros((1, 1), dtype="int32").cpu()
                ccu = jt.array([0, 1], dtype="int32").cpu()
            with jt.flag_scope(use_cuda=1), jt.no_grad():
                self.assertEqual(int(jt.nn.mla_concat(cn, cp).placement_backend), 0)
                self.assertEqual(int(jt.nn.paged_cache_gather(cc, cbt, ccu).placement_backend), 0)


    def test_invalid_rope_position_nonfinite_pe_grad_isolation(self):
        """P1-2: Invalid RoPE tokens with Inf/NaN PE must not contaminate row-0 cos/sin grads."""
        with jt.flag_scope(use_cuda=0):
            nope = jt.array(np.ones((3, 2, 4), dtype=np.float32), dtype="float32")
            pe_np = np.array(
                [
                    [[1.5, -0.5, 2.0, 0.25], [-1.0, 0.75, 0.5, -1.25]],
                    [[np.inf, -np.inf, np.nan, 1.0], [np.nan, np.inf, -np.inf, 2.0]],
                    [[np.nan, 3.0, np.inf, -np.inf], [1.0, np.nan, 2.0, np.inf]],
                ],
                dtype=np.float32,
            )
            cs_np = np.array(
                [
                    [0.8, 0.6, 0.6, -0.8],
                    [0.5, 0.8660254, 0.8660254, -0.5],
                ],
                dtype=np.float32,
            )
            pos = jt.array([0, -1, 5], dtype="int64")
            for interleaved in (True, False):
                pe = jt.array(pe_np, dtype="float32")
                cs = jt.array(cs_np, dtype="float32")
                pe.requires_grad = True
                cs.requires_grad = True
                out = jt.nn.mla_concat(
                    nope,
                    pe,
                    broadcast_pe=False,
                    positions=pos,
                    cos_sin_cache=cs,
                    rotary_interleaved=interleaved,
                )
                loss = (out * jt.array(np.arange(1, out.numel() + 1, dtype=np.float32).reshape(out.shape))).sum()
                g_pe, g_cs = jt.grad(loss, [pe, cs])
                g_pe_np = g_pe.numpy()
                g_cs_np = g_cs.numpy()
                self.assertTrue(np.all(np.isfinite(g_pe_np)), f"non-finite g_pe ({interleaved}): {g_pe_np}")
                self.assertTrue(np.all(np.isfinite(g_cs_np)), f"non-finite g_cs ({interleaved}): {g_cs_np}")
                np.testing.assert_array_equal(g_pe_np[1:], np.zeros_like(g_pe_np[1:]))
                np.testing.assert_array_equal(g_cs_np[1:], np.zeros_like(g_cs_np[1:]))
                # Compare row-0 grads against clean single-token reference (no invalid tokens)
                pe_ref = jt.array(pe_np[:1], dtype="float32")
                cs_ref = jt.array(cs_np, dtype="float32")
                pe_ref.requires_grad = True
                cs_ref.requires_grad = True
                out_ref = jt.nn.mla_concat(
                    nope[:1],
                    pe_ref,
                    broadcast_pe=False,
                    positions=pos[:1],
                    cos_sin_cache=cs_ref,
                    rotary_interleaved=interleaved,
                )
                w0 = jt.array(np.arange(1, out_ref.numel() + 1, dtype=np.float32).reshape(out_ref.shape))
                g_pe_ref, g_cs_ref = jt.grad((out_ref * w0).sum(), [pe_ref, cs_ref])
                np.testing.assert_allclose(g_pe_np[:1], g_pe_ref.numpy(), rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(g_cs_np, g_cs_ref.numpy(), rtol=1e-5, atol=1e-6)

    @unittest.skipUnless(jt.has_cuda, "requires CUDA")
    def test_cuda_frozen_leaves_dispatch_and_multiwarp_duplicate_slots(self):
        """P2-4 & P1-1: Reversibly frozen leaves outside no_grad hit CUDA; multi-warp duplicate slots are deterministic."""
        import importlib
        mla_mod = importlib.import_module("jittor.nn.mla_cache")
        orig_select = mla_mod.select_kernel
        dispatched = []

        def spy_select(name, *args, **kwargs):
            kernel = orig_select(name, *args, **kwargs)
            dispatched.append((name, kernel is not None))
            return kernel

        with jt.flag_scope(use_cuda=1):
            nope = jt.array(np.random.randn(4, 2, 8).astype(np.float32), dtype="float32")
            pe = jt.array(np.random.randn(4, 2, 4).astype(np.float32), dtype="float32")
            pos = jt.array([0, 1, 2, 3], dtype="int64")
            cs = jt.array(np.ones((8, 4), dtype=np.float32), dtype="float32")
            # Reversibly frozen leaves (requires_grad=False without stop_grad()) outside no_grad()
            nope.requires_grad = False
            pe.requires_grad = False
            cs.requires_grad = False
            mla_mod.select_kernel = spy_select
            try:
                out_g = jt.nn.mla_concat(nope, pe, positions=pos, cos_sin_cache=cs)
                out_g.sync()
            finally:
                mla_mod.select_kernel = orig_select
            self.assertIn(("nn.mla_concat_cuda", True), dispatched)
            with jt.flag_scope(use_cuda=0):
                out_c = jt.nn.mla_concat(nope.cpu(), pe.cpu(), positions=pos.cpu(), cos_sin_cache=cs.cpu())
            np.testing.assert_allclose(out_g.numpy(), out_c.numpy(), rtol=1e-5, atol=1e-6)

            # Multi-warp duplicate slots (512 tokens all hitting a handful of slots)
            with jt.no_grad():
                n_tok = 512
                slots_np = np.array([i % 7 for i in range(n_tok)], dtype=np.int64)
                lat_np = np.arange(n_tok * 128, dtype=np.float32).reshape(n_tok, 128) * 1e-3
                pe_np = np.arange(n_tok * 4, dtype=np.float32).reshape(n_tok, 4) * 1e-2
                cache_g = jt.zeros((4, 4, 132), dtype="float32")
                jt.nn.mla_concat_and_cache(
                    jt.array(lat_np), jt.array(pe_np), cache_g, jt.array(slots_np), inplace=True,
                )
                cache_g.sync()
                with jt.flag_scope(use_cuda=0):
                    cache_c = jt.zeros((4, 4, 132), dtype="float32")
                    jt.nn.mla_concat_and_cache(
                        jt.array(lat_np), jt.array(pe_np), cache_c, jt.array(slots_np), inplace=True,
                    )
                np.testing.assert_allclose(cache_g.numpy(), cache_c.numpy(), rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
