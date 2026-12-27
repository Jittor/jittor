"""Regression and safety tests for the varlen SDPA metadata/offset cache."""

import gc
import unittest
from unittest import mock

import numpy as np
import jittor as jt
from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca
from jittor.nn import attention as attn


def _cuda_varlen_ready():
    if not jt.has_cuda:
        return False
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        q = jt.ones((8, 4, 64), dtype="bfloat16")
        k = jt.ones((8, 4, 64), dtype="bfloat16")
        v = jt.ones((8, 4, 64), dtype="bfloat16")
        return bool(ca.varlen_supported(q, k, 2, 4, 4, 0.125, True, value=v))


class TestVarlenSdpaOffsetCache(unittest.TestCase):
    def setUp(self):
        self.rs = np.random.RandomState(2026)

    def tearDown(self):
        gc.collect()
        jt.gc()

    def _ref_attention(self, q, k, v, q_lens, kv_lens, scale, causal):
        qf = q.float32().numpy()
        kf = k.float32().numpy()
        vf = v.float32().numpy()
        h, hk = qf.shape[1], kf.shape[1]
        rep = h // hk
        outs = []
        q_off = 0
        kv_off = 0
        for ql, kvl in zip(q_lens, kv_lens):
            qi = qf[q_off:q_off + ql]
            ki = np.repeat(kf[kv_off:kv_off + kvl], rep, axis=1)
            vi = np.repeat(vf[kv_off:kv_off + kvl], rep, axis=1)
            q_off += ql
            kv_off += kvl
            if ql == 0:
                continue
            scores = np.einsum("qhd,khd->hqk", qi, ki) * scale
            if causal:
                mask = np.triu(np.ones((ql, kvl), dtype=bool), k=1)
                scores = np.where(mask[None, :, :], -1e9, scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            outs.append(np.einsum("hqk,khd->qhd", probs, vi))
        return np.concatenate(outs, axis=0)

    def _make_qkv(self, q_tok, kv_tok, h, hk, d, seed=0):
        rs = np.random.RandomState(seed)
        q = jt.array((rs.randn(q_tok, h, d) * 0.2).astype("float32")).cast("bfloat16")
        k = jt.array((rs.randn(kv_tok, hk, d) * 0.2).astype("float32")).cast("bfloat16")
        v = jt.array((rs.randn(kv_tok, hk, d) * 0.2).astype("float32")).cast("bfloat16")
        return q, k, v

    @unittest.skipUnless(_cuda_varlen_ready(), "cuDNN 9 varlen SDPA required")
    def test_lazy_hits_keep_validated_lengths_and_supplied_offsets(self):
        with jt.flag_scope(use_cuda=1, lazy_execution=1, auto_flush_ops=0,
                           async_flush_ops=0, keep_graph=0), jt.no_grad():
            h, d = 4, 64
            q, k, v = self._make_qkv(12, 12, h, h, d, seed=91)
            jt.sync([q, k, v])
            scale = d ** -0.5
            old, new = [4, 6], [6, 4]
            refs = [self._ref_attention(q[:10], k[:10], v[:10], lens, lens, scale, True)
                    for lens in (old, new)]
            for tier2 in (False, True):
                for supplied in (False, True):
                    with self.subTest(tier2=tier2, supplied=supplied):
                        sq = jt.array(old, dtype="int32")
                        metadata = dict(seq_lens_q=sq)
                        if supplied:
                            rq = jt.array([0, 4*h*d, 10*h*d], dtype="int32")
                            metadata["ragged_q"] = rq
                        if tier2:
                            # Expose a separate input so sq and any supplied rq
                            # stay guarded even on the value-based lookup path.
                            cu = jt.array([0, 4, 10], dtype="int32").sync()
                            _ = cu._storage_address
                            metadata["cu_seqlens_q"] = cu

                        def attention():
                            return jt.nn.varlen_scaled_dot_product_attention(
                                q, k, v, max_seqlen_q=8, scale=scale,
                                is_causal=True, **metadata)

                        attention().sync()
                        self.assertTrue(sq._step_guarded_storage_version())
                        before = jt.core._host_readback_count()
                        pending = attention()
                        self.assertFalse(pending.is_finished)
                        self.assertEqual(jt.core._host_readback_count() - before, int(tier2))
                        sq._write_inplace(np.array(new, dtype=np.int32))
                        if supplied:
                            rq._write_inplace(np.array([0, 6*h*d, 10*h*d], dtype=np.int32))
                        if tier2:
                            cu._write_inplace(np.array([0, 6, 10], dtype=np.int32))
                        self.assertFalse(pending.is_finished)
                        pending.sync()
                        np.testing.assert_allclose(pending.float32().numpy()[:10], refs[0], atol=0.015)
                        np.testing.assert_allclose(attention().float32().numpy()[:10], refs[1], atol=0.015)

    def test_fully_supplied_value_cache_freezes_and_keys_each_slot(self):
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            q, k, v = self._make_qkv(12, 12, 2, 2, 8)
            layout = [[4, 4], [4, 4], [0, 80, 192], [0, 80, 192]]
            supplied = [jt.array(values, dtype="int32") for values in layout]
            jt.sync(supplied)
            _ = supplied[0]._storage_address
            names = ("seq_lens_q", "seq_lens_kv", "ragged_q", "ragged_kv")
            with mock.patch.object(attn, "try_dispatch", return_value=q) as dispatch:
                def call():
                    jt.nn.varlen_scaled_dot_product_attention(
                        q, k, v, max_seqlen_q=6, max_seqlen_kv=6,
                        **dict(zip(names, supplied)))
                    return [dispatch.call_args.kwargs[name] for name in names]

                original = call()
                warm = call()
                for i, (frozen, live) in enumerate(zip(warm, supplied)):
                    self.assertIs(frozen, original[i])
                    self.assertIsNot(frozen, live)
                    self.assertTrue(frozen.is_finished)
                    values = [3, 4] if i < 2 else [0, 96, 192]
                    live._write_inplace(np.array(values, dtype=np.int32))
                    self.assertEqual(frozen.numpy().tolist(), layout[i])
                    self.assertEqual(call()[i].numpy().tolist(), values)

    @unittest.skipUnless(_cuda_varlen_ready(), "cuDNN 9 varlen SDPA required")
    def test_multi_layer_cache_hit_eliminates_readbacks_and_matches_eager(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            h, hk, d = 8, 2, 64
            scale = d ** -0.5
            q_lens = [4, 6, 8]
            kv_lens = [6, 8, 10]
            q_tok, kv_tok = sum(q_lens), sum(kv_lens)
            q, k, v = self._make_qkv(q_tok, q_tok, h, hk, d, seed=1)
            qk, kk, vk = self._make_qkv(q_tok, kv_tok, h, hk, d, seed=2)
            jt.sync([q, k, v, qk, kk, vk])

            cu_q_np = np.array([0, 4, 10, 18], dtype=np.int32)
            cu_kv_np = np.array([0, 6, 14, 24], dtype=np.int32)
            rq_np = cu_q_np * (h * d)

            # 1) Fresh unsynced jt.array inputs: call 0 validates
            #    and populates cache; calls 1..11 do ZERO host readbacks!
            sq = jt.array(np.array(q_lens, dtype=np.int32))
            cuq = jt.array(cu_q_np)
            rb0 = jt.core._host_readback_count()
            out0 = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq, cu_seqlens_q=cuq,
                max_seqlen_q=max(q_lens), scale=scale, is_causal=True,
            )
            rb1 = jt.core._host_readback_count()
            outs = [out0]
            for _ in range(11):
                outs.append(jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq, cu_seqlens_q=cuq,
                    max_seqlen_q=max(q_lens), scale=scale, is_causal=True,
                ))
            rb2 = jt.core._host_readback_count()
            jt.sync(outs)
            self.assertLessEqual(rb1 - rb0, 2)
            self.assertEqual(rb2 - rb1, 0)
            ref = self._ref_attention(q, k, v, q_lens, q_lens, scale, True)
            out0_np = out0.float32().numpy()
            self.assertLess(float(np.max(np.abs(out0_np - ref))), 1.5e-2)
            np.testing.assert_array_equal(outs[-1].float32().numpy(), out0_np)

            # 2) cu_seqlens_q only, seq_lens_q only, and GQA ragged_q only
            for kwargs in (
                dict(cu_seqlens_q=jt.array(cu_q_np), max_seqlen_q=max(q_lens)),
                dict(seq_lens_q=jt.array(np.array(q_lens, dtype=np.int32)), max_seqlen_q=max(q_lens)),
                dict(seq_lens_q=jt.array(np.array(q_lens, dtype=np.int32)),
                     ragged_q=jt.array(rq_np), max_seqlen_q=max(q_lens)),
            ):
                o_a = jt.nn.varlen_scaled_dot_product_attention(q, k, v, scale=scale, is_causal=True, **kwargs)
                rb_a = jt.core._host_readback_count()
                o_b = jt.nn.varlen_scaled_dot_product_attention(q, k, v, scale=scale, is_causal=True, **kwargs)
                rb_b = jt.core._host_readback_count()
                jt.sync([o_a, o_b])
                self.assertEqual(rb_b - rb_a, 0)
                np.testing.assert_array_equal(o_a.float32().numpy(), out0_np)
                np.testing.assert_array_equal(o_b.float32().numpy(), out0_np)

            # 3) Separate KV metadata (cross-attention): seq_lens_q+seq_lens_kv & cu_seqlens_q+cu_seqlens_kv
            ref_cross = self._ref_attention(qk, kk, vk, q_lens, kv_lens, scale, False)
            for kwargs in (
                dict(seq_lens_q=jt.array(np.array(q_lens, dtype=np.int32)),
                     seq_lens_kv=jt.array(np.array(kv_lens, dtype=np.int32)),
                     max_seqlen_q=max(q_lens), max_seqlen_kv=max(kv_lens)),
                dict(cu_seqlens_q=jt.array(cu_q_np),
                     cu_seqlens_kv=jt.array(cu_kv_np),
                     max_seqlen_q=max(q_lens), max_seqlen_kv=max(kv_lens)),
            ):
                o_a = jt.nn.varlen_scaled_dot_product_attention(qk, kk, vk, scale=scale, is_causal=False, **kwargs)
                rb_a = jt.core._host_readback_count()
                o_b = jt.nn.varlen_scaled_dot_product_attention(qk, kk, vk, scale=scale, is_causal=False, **kwargs)
                rb_b = jt.core._host_readback_count()
                jt.sync([o_a, o_b])
                self.assertEqual(rb_b - rb_a, 0)
                self.assertLess(float(np.max(np.abs(o_b.float32().numpy() - ref_cross))), 1.5e-2)

            # 4) Explicit CUDA placement under ambient use_cuda=0 (Torch shim mode)
            with jt.flag_scope(use_cuda=0):
                qe, ke, ve = q.to("cuda:0"), k.to("cuda:0"), v.to("cuda:0")
                sqe = jt.array(np.array(q_lens, dtype=np.int32)).to("cuda:0")
                cuqe = jt.array(cu_q_np).to("cuda:0")
                jt.sync([qe, ke, ve, sqe, cuqe])
                oe0 = jt.nn.varlen_scaled_dot_product_attention(
                    qe, ke, ve, seq_lens_q=sqe, cu_seqlens_q=cuqe,
                    max_seqlen_q=max(q_lens), scale=scale, is_causal=True,
                )
                rb_e0 = jt.core._host_readback_count()
                oe1 = jt.nn.varlen_scaled_dot_product_attention(
                    qe, ke, ve, seq_lens_q=sqe, cu_seqlens_q=cuqe,
                    max_seqlen_q=max(q_lens), scale=scale, is_causal=True,
                )
                rb_e1 = jt.core._host_readback_count()
                jt.sync([oe0, oe1])
                self.assertEqual(rb_e1 - rb_e0, 0)
                np.testing.assert_array_equal(oe1.float32().numpy(), out0_np)

    @unittest.skipUnless(_cuda_varlen_ready(), "cuDNN 9 varlen SDPA required")
    def test_inplace_mutations_invalidate_cache_and_revalidate(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            h, hk, d = 8, 2, 64
            scale = d ** -0.5
            q, k, v = self._make_qkv(12, 12, h, hk, d, seed=10)
            jt.sync([q, k, v])
            ref_4_6 = self._ref_attention(q[:10], k[:10], v[:10], [4, 6], [4, 6], scale, True)
            ref_6_4 = self._ref_attention(q[:10], k[:10], v[:10], [6, 4], [6, 4], scale, True)

            # 1) setitem mutation on seq_lens_q (valid change + overflow rejection)
            sq = jt.array(np.array([4, 6], dtype=np.int32))
            jt.sync([sq])
            o1 = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=sq, max_seqlen_q=8, scale=scale, is_causal=True)
            jt.sync([o1])
            self.assertLess(float(np.max(np.abs(o1.float32().numpy()[:10] - ref_4_6))), 1.5e-2)
            sq[0] = 6
            sq[1] = 4
            o2 = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=sq, max_seqlen_q=8, scale=scale, is_causal=True)
            jt.sync([o2])
            self.assertLess(float(np.max(np.abs(o2.float32().numpy()[:10] - ref_6_4))), 1.5e-2)
            sq[0] = 9  # exceeds max_seqlen_q=8
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=sq, max_seqlen_q=8, scale=scale, is_causal=True)

            # 2) _write_inplace on cu_seqlens_q (valid change + overflow rejection)
            cu = jt.array(np.array([0, 4, 10], dtype=np.int32))
            jt.sync([cu])
            o_cu1 = jt.nn.varlen_scaled_dot_product_attention(q, k, v, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True)
            jt.sync([o_cu1])
            cu._write_inplace(np.array([0, 6, 10], dtype=np.int32))
            o_cu2 = jt.nn.varlen_scaled_dot_product_attention(q, k, v, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True)
            jt.sync([o_cu2])
            self.assertLess(float(np.max(np.abs(o_cu2.float32().numpy()[:10] - ref_6_4))), 1.5e-2)
            cu._write_inplace(np.array([0, 6, 15], dtype=np.int32))  # > 12 allocated tokens
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(q, k, v, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True)

            # 3) assign() and update() (both unsynced and synced)
            for mut_fn in (lambda dst, src: dst.assign(src), lambda dst, src: dst.update(src)):
                holder = jt.array(np.array([4, 6], dtype=np.int32))
                jt.sync([holder])
                _ = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=holder, max_seqlen_q=8, scale=scale, is_causal=True)
                mut_fn(holder, jt.array(np.array([6, 4], dtype=np.int32)))  # unsynced!
                out_mut = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=holder, max_seqlen_q=8, scale=scale, is_causal=True)
                jt.sync([out_mut])
                self.assertLess(float(np.max(np.abs(out_mut.float32().numpy()[:10] - ref_6_4))), 1.5e-2)
                mut_fn(holder, jt.array(np.array([9, 4], dtype=np.int32)))
                with self.assertRaises(ValueError):
                    jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=holder, max_seqlen_q=8, scale=scale, is_causal=True)

            # 4) Writable .data NumPy view and raw_ptr / _storage_address escape
            sq_d = jt.array(np.array([4, 6], dtype=np.int32))
            jt.sync([sq_d])
            _ = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=sq_d, max_seqlen_q=8, scale=scale, is_causal=True)
            sq_d.data[0] = 9  # marks externally_visible -> must bypass cache & raise!
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=sq_d, max_seqlen_q=8, scale=scale, is_causal=True)

            sq_p = jt.array(np.array([4, 6], dtype=np.int32))
            jt.sync([sq_p])
            _ = sq_p._storage_address  # marks externally_visible
            before_n = len(attn._VARLEN_META_CACHE)
            _ = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=sq_p, max_seqlen_q=8, scale=scale, is_causal=True)
            self.assertEqual(len(attn._VARLEN_META_CACHE), before_n)

    @unittest.skipUnless(_cuda_varlen_ready(), "cuDNN 9 varlen SDPA required")
    def test_view_offsets_strides_aliases_and_broadcast_isolation(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            h, hk, d = 8, 2, 64
            scale = d ** -0.5
            q, k, v = self._make_qkv(12, 12, h, hk, d, seed=20)
            jt.sync([q, k, v])

            # 1) Distinct offset slices of the same buffer must not collide
            buf = jt.array(np.array([4, 6, 2], dtype=np.int32))
            jt.sync([buf])
            s0 = buf[0:2]  # [4, 6]
            s1 = buf[1:3]  # [6, 2]
            jt.sync([s0, s1])
            o0 = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=s0, max_seqlen_q=8, scale=scale, is_causal=True)
            o1 = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=s1, max_seqlen_q=8, scale=scale, is_causal=True)
            jt.sync([o0, o1])
            ref0 = self._ref_attention(q[:10], k[:10], v[:10], [4, 6], [4, 6], scale, True)
            ref1 = self._ref_attention(q[:8], k[:8], v[:8], [6, 2], [6, 2], scale, True)
            self.assertLess(float(np.max(np.abs(o0.float32().numpy()[:10] - ref0))), 1.5e-2)
            self.assertLess(float(np.max(np.abs(o1.float32().numpy()[:8] - ref1))), 1.5e-2)

            # Mutating base buffer invalidates cached slice s0 immediately
            buf._write_inplace(np.array([9, 6, 2], dtype=np.int32))
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=s0, max_seqlen_q=8, scale=scale, is_causal=True)

            # 2) Non-contiguous strided slice + base mutation
            buf2 = jt.array(np.array([4, 99, 6, 99], dtype=np.int32))
            jt.sync([buf2])
            st = buf2[::2]  # [4, 6] stride=2
            jt.sync([st])
            ost0 = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=st, max_seqlen_q=8, scale=scale, is_causal=True)
            rb0 = jt.core._host_readback_count()
            ost1 = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=st, max_seqlen_q=8, scale=scale, is_causal=True)
            rb1 = jt.core._host_readback_count()
            jt.sync([ost0, ost1])
            self.assertEqual(rb1 - rb0, 0)
            self.assertLess(float(np.max(np.abs(ost1.float32().numpy()[:10] - ref0))), 1.5e-2)
            buf2.data[2] = 9  # base .data write invalidates strided view!
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=st, max_seqlen_q=8, scale=scale, is_causal=True)

            # 3) Zero-stride storage view (shared storage with stride=(0,))
            base_b = jt.array(np.array([4], dtype=np.int32))
            jt.sync([base_b])
            sq_b = base_b._strided_view((2,), (0,), 0)  # [4, 4] with stride (0,)
            jt.sync([sq_b])
            self.assertEqual(tuple(int(s) for s in sq_b._storage_strides()), (0,))
            ob0 = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=sq_b, max_seqlen_q=6, scale=scale, is_causal=True)
            rb_b0 = jt.core._host_readback_count()
            ob1 = jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=sq_b, max_seqlen_q=6, scale=scale, is_causal=True)
            rb_b1 = jt.core._host_readback_count()
            jt.sync([ob0, ob1])
            self.assertEqual(rb_b1 - rb_b0, 0)
            ref_4_4 = self._ref_attention(q[:8], k[:8], v[:8], [4, 4], [4, 4], scale, True)
            self.assertLess(float(np.max(np.abs(ob1.float32().numpy()[:8] - ref_4_4))), 1.5e-2)
            base_b._write_inplace(np.array([9], dtype=np.int32))  # exceeds max_seqlen_q=6
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(q, k, v, seq_lens_q=sq_b, max_seqlen_q=6, scale=scale, is_causal=True)

    @unittest.skipUnless(_cuda_varlen_ready(), "cuDNN 9 varlen SDPA required")
    def test_structural_shape_and_bounds_changes_never_collide(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            h, hk, d = 8, 2, 64
            scale = d ** -0.5
            q, k, v = self._make_qkv(16, 16, h, hk, d, seed=30)
            sq = jt.array(np.array([4, 6], dtype=np.int32))
            cu = jt.array(np.array([0, 4, 10], dtype=np.int32))
            jt.sync([q, k, v, sq, cu])

            # Warm cache with valid (q_tok=16, max_q=8, h=8, hk=2)
            _ = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True,
            )

            # Smaller q_tok=8 (< cu[-1]=10) must miss cache and raise ValueError
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    q[:8], k[:8], v[:8], seq_lens_q=sq, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True,
                )

            # Smaller max_seqlen_q=5 (< sq[1]=6) must miss cache and raise ValueError
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq, cu_seqlens_q=cu, max_seqlen_q=5, scale=scale, is_causal=True,
                )

            # Different head layout (h2=4, hk2=4) with same sq/cu must recompute ragged offsets
            q2, k2, v2 = self._make_qkv(16, 16, 4, 4, d, seed=31)
            jt.sync([q2, k2, v2])
            out2 = jt.nn.varlen_scaled_dot_product_attention(
                q2, k2, v2, seq_lens_q=sq, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True,
            )
            ref2 = self._ref_attention(q2[:10], k2[:10], v2[:10], [4, 6], [4, 6], scale, True)
            self.assertLess(float(np.max(np.abs(out2.float32().numpy()[:10] - ref2))), 1.5e-2)

    @unittest.skipUnless(_cuda_varlen_ready(), "cuDNN 9 varlen SDPA required")
    def test_cuda_graph_step_capture_and_keep_graph_bypass_cache(self):
        from jittor._runtime.step_capture import StepCapture

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            h, hk, d = 8, 2, 64
            scale = d ** -0.5
            q, k, v = self._make_qkv(16, 16, h, hk, d, seed=40)
            cu1 = jt.array(np.array([0, 4, 10], dtype=np.int32))
            sq1 = jt.array(np.array([4, 6], dtype=np.int32))
            cu2 = jt.array(np.array([0, 6, 14], dtype=np.int32))
            sq2 = jt.array(np.array([6, 8], dtype=np.int32))
            sq_bad = jt.array(np.array([7, 6], dtype=np.int32))
            jt.sync([q, k, v, cu1, sq1, cu2, sq2, sq_bad])

            # Pre-populate eager offset cache with (cu1, sq1) BEFORE StepCapture
            eager_pre = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, cu_seqlens_q=cu1, seq_lens_q=sq1, max_seqlen_q=8, scale=scale, is_causal=True,
            )
            jt.sync([eager_pre])

            def step(q_in, k_in, v_in, cu_in, sq_in):
                return jt.nn.varlen_scaled_dot_product_attention(
                    q_in, k_in, v_in, cu_seqlens_q=cu_in, seq_lens_q=sq_in,
                    max_seqlen_q=8, scale=scale, is_causal=True,
                )

            cap = StepCapture(step, record=True, _record_delay=0)
            try:
                _ = cap(q, k, v, cu1, sq1)
                _ = cap(q, k, v, cu1, sq1)
                _ = cap(q, k, v, cu1, sq1)
                before_launches = jt.core.graph_launch_count()
                # Replay CUDA Graph with DIFFERENT dynamic metadata (cu2, sq2)
                out2 = cap(q, k, v, cu2, sq2)
                self.assertGreater(jt.core.graph_launch_count(), before_launches)
                self.assertGreaterEqual(cap.stats["graph"], 1)
                ref2 = self._ref_attention(q[:14], k[:14], v[:14], [6, 8], [6, 8], scale, True)
                self.assertLess(float(np.max(np.abs(out2.float32().numpy()[:14] - ref2))), 1.5e-2)
                # Overflowing metadata must raise before launching graph
                launches_before_bad = jt.core.graph_launch_count()
                with self.assertRaises(ValueError):
                    cap(q, k, v, cu1, sq_bad)
                self.assertEqual(jt.core.graph_launch_count(), launches_before_bad)
            finally:
                cap.invalidate()

            # keep_graph=1 must bypass cache insertion
            sq_kg = jt.array(np.array([4, 6], dtype=np.int32))
            cu_kg = jt.array(np.array([0, 4, 10], dtype=np.int32))
            jt.sync([sq_kg, cu_kg])
            n_before = len(attn._VARLEN_META_CACHE)
            with jt.flag_scope(keep_graph=1):
                out_kg = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_kg, seq_lens_q=sq_kg, max_seqlen_q=8, scale=scale, is_causal=True,
                )
            jt.sync([out_kg])
            self.assertEqual(len(attn._VARLEN_META_CACHE), n_before)

    @unittest.skipUnless(_cuda_varlen_ready(), "cuDNN 9 varlen SDPA required")
    def test_non_default_cuda_stream_bypasses_cache(self):
        if not hasattr(jt.core, "_cuda_user_stream_create"):
            self.skipTest("CUDA user stream API unavailable")
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            h, hk, d = 8, 2, 64
            scale = d ** -0.5
            q, k, v = self._make_qkv(12, 12, h, hk, d, seed=50)
            sq = jt.array(np.array([4, 6], dtype=np.int32))
            cu = jt.array(np.array([0, 4, 10], dtype=np.int32))
            jt.sync([q, k, v, sq, cu])
            ref = self._ref_attention(q[:10], k[:10], v[:10], [4, 6], [4, 6], scale, True)

            user_stream = jt.core._cuda_user_stream_create(0)
            try:
                jt.core._cuda_user_stream_set_current(0, user_stream)
                n_before = len(attn._VARLEN_META_CACHE)
                rb0 = jt.core._host_readback_count()
                out_s = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True,
                )
                rb1 = jt.core._host_readback_count()
                jt.sync([out_s])
                jt.core._cuda_user_stream_synchronize(0, user_stream)
                # Must bypass cache (no insertion, eager validation performed)
                self.assertEqual(len(attn._VARLEN_META_CACHE), n_before)
                self.assertGreaterEqual(rb1 - rb0, 1)
                self.assertLess(float(np.max(np.abs(out_s.float32().numpy()[:10] - ref))), 1.5e-2)
            finally:
                jt.core._cuda_user_stream_set_current(0, 0)
                jt.core._cuda_user_stream_destroy(0, user_stream)

    @unittest.skipUnless(_cuda_varlen_ready(), "cuDNN 9 varlen SDPA required")
    def test_weakref_gc_eviction_bounded_lru_and_tampered_derived_recovery(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            h, hk, d = 8, 2, 64
            scale = d ** -0.5
            q, k, v = self._make_qkv(12, 12, h, hk, d, seed=60)
            jt.sync([q, k, v])

            gc.collect()
            jt.gc()
            self.assertEqual(len(attn._VARLEN_META_CACHE), 0)
            hold_before = jt.core.number_of_hold_vars()

            # 1) Single entry populated then automatically evicted when either input is GCd
            sq = jt.array(np.array([4, 6], dtype=np.int32))
            cu = jt.array(np.array([0, 4, 10], dtype=np.int32))
            jt.sync([sq, cu])
            out = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True,
            )
            jt.sync([out])
            self.assertEqual(len(attn._VARLEN_META_CACHE), 1)
            del out
            del cu  # drop only one of the two inputs -> entry must still evict immediately!
            gc.collect()
            jt.gc()
            self.assertEqual(len(attn._VARLEN_META_CACHE), 0)
            del sq
            gc.collect()
            jt.gc()
            self.assertEqual(jt.core.number_of_hold_vars(), hold_before)

            # 2) Bounded LRU limit enforcement + full GC cleanup
            live_pairs = []
            for _ in range(attn._VARLEN_META_CACHE_LIMIT + 16):
                sq_i = jt.array(np.array([4, 6], dtype=np.int32))
                cu_i = jt.array(np.array([0, 4, 10], dtype=np.int32))
                jt.sync([sq_i, cu_i])
                o_i = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq_i, cu_seqlens_q=cu_i, max_seqlen_q=8, scale=scale, is_causal=True,
                )
                jt.sync([o_i])
                live_pairs.append((sq_i, cu_i))
                self.assertLessEqual(len(attn._VARLEN_META_CACHE), attn._VARLEN_META_CACHE_LIMIT)
            self.assertEqual(len(attn._VARLEN_META_CACHE), attn._VARLEN_META_CACHE_LIMIT)
            live_pairs.clear()
            del live_pairs, sq_i, cu_i, o_i
            gc.collect()
            jt.gc()
            self.assertEqual(len(attn._VARLEN_META_CACHE), 0)
            self.assertEqual(jt.core.number_of_hold_vars(), hold_before)

            # 3) Tampered cached derived tensor is detected, evicted, and recomputed safely
            sq_t = jt.array(np.array([4, 6], dtype=np.int32))
            cu_t = jt.array(np.array([0, 4, 10], dtype=np.int32))
            jt.sync([sq_t, cu_t])
            o_good = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq_t, cu_seqlens_q=cu_t, max_seqlen_q=8, scale=scale, is_causal=True,
            ).float32().numpy()
            self.assertEqual(len(attn._VARLEN_META_CACHE), 1)
            entry = next(iter(attn._VARLEN_META_CACHE.values()))
            entry[1][2][0].data[1] = 0  # corrupt the cached private ragged_q
            o_rec = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq_t, cu_seqlens_q=cu_t, max_seqlen_q=8, scale=scale, is_causal=True,
            ).float32().numpy()
            np.testing.assert_array_equal(o_rec, o_good)

    def test_cache_guard_helpers_and_cpu_unsupported_does_not_cache(self):
        ctx_cuda = attn.dispatch_context()
        with mock.patch.object(jt.core, "graph_capture_active", return_value=True, create=True):
            self.assertFalse(attn._varlen_cache_allowed(ctx_cuda, is_tracing=False))
        with mock.patch.object(jt.core, "_state_capture_active", return_value=True, create=True):
            self.assertFalse(attn._varlen_cache_allowed(ctx_cuda, is_tracing=False))
        self.assertFalse(attn._varlen_cache_allowed(ctx_cuda, is_tracing=True))

        # CPU call raises NotImplementedError and never inserts into cache
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            q = jt.ones((8, 4, 64), dtype="float32")
            k = jt.ones((8, 4, 64), dtype="float32")
            v = jt.ones((8, 4, 64), dtype="float32")
            sq = jt.array(np.array([4, 4], dtype=np.int32))
            jt.sync([q, k, v, sq])
            n_before = len(attn._VARLEN_META_CACHE)
            with self.assertRaises(NotImplementedError):
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq, max_seqlen_q=4, scale=0.125, is_causal=True,
                )
            self.assertEqual(len(attn._VARLEN_META_CACHE), n_before)

    @unittest.skipUnless(_cuda_varlen_ready(), "cuDNN 9 varlen SDPA required")
    def test_externally_visible_input_revalidates_while_reusing_derived_offsets(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            h, hk, d = 8, 2, 64
            scale = d ** -0.5
            q, k, v = self._make_qkv(12, 12, h, hk, d, seed=70)
            jt.sync([q, k, v])
            gc.collect()
            jt.gc()
            hold_before = jt.number_of_hold_vars()
            meta_before = len(attn._VARLEN_META_CACHE)
            val_before = len(attn._VARLEN_DERIVED_VALUE_CACHE)

            sq = jt.array(np.array([4, 6], dtype=np.int32))
            cu = jt.array(np.array([0, 4, 10], dtype=np.int32))
            jt.sync([sq, cu])

            # A raw pointer escape marks persistent cumulative offsets externally_visible
            # while sq remains guarded.
            _ = cu._storage_address
            self.assertEqual(tuple(cu._step_guarded_storage_version()), ())
            self.assertTrue(bool(sq._step_guarded_storage_version()))

            # Call 0 validates cu + sq and populates Tier 2 derived value cache (never Tier 1).
            o0 = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True,
            )
            self.assertEqual(len(attn._VARLEN_META_CACHE), meta_before)
            self.assertEqual(len(attn._VARLEN_DERIVED_VALUE_CACHE), val_before + 1)

            # Calls 1..10 still run 1 host validation readback per call on externally_visible cu,
            # but reuse finished derived ragged offsets so downstream cuDNN skips its 2nd readback!
            rb0 = jt.core._host_readback_count()
            outs = [
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True,
                )
                for _ in range(10)
            ]
            rb1 = jt.core._host_readback_count()
            jt.sync([o0] + outs)
            self.assertEqual(rb1 - rb0, 10)  # 1/layer (validation) instead of 2/layer (20)!
            np.testing.assert_array_equal(outs[-1].float32().numpy(), o0.float32().numpy())

            # Mutating cu via writable .data to a NEW valid layout updates derived offsets!
            cu.data[1] = 6
            sq._write_inplace(np.array([6, 4], dtype=np.int32))
            o_new = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True,
            )
            jt.sync([o_new])
            ref_6_4 = self._ref_attention(q[:10], k[:10], v[:10], [6, 4], [6, 4], scale, True)
            self.assertLess(float(np.max(np.abs(o_new.float32().numpy()[:10] - ref_6_4))), 1.5e-2)

            # Mutating cu via writable .data to an overflowing offset MUST raise ValueError!
            cu.data[2] = 99
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq, cu_seqlens_q=cu, max_seqlen_q=8, scale=scale, is_causal=True,
                )

            # Both validated layouts must be evicted when just one owner dies.
            self.assertEqual(len(attn._VARLEN_DERIVED_VALUE_CACHE), val_before + 2)
            del o0, outs, o_new, cu
            gc.collect()
            jt.gc()
            self.assertEqual(len(attn._VARLEN_DERIVED_VALUE_CACHE), val_before)
            self.assertEqual(len(attn._VARLEN_META_CACHE), meta_before)
            del sq
            gc.collect()
            jt.gc()
            self.assertEqual(jt.number_of_hold_vars(), hold_before)

    def test_mid_fetch_sync_rebind_and_inplace_mutation_do_not_poison_cache(self):
        # Deterministic CPU-portable repro for concurrent holder rebind (`assign`/`update`)
        # and in-place mutation (`setitem`) occurring while `jt.fetch_sync` releases the GIL.
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            q = jt.ones((4, 2, 8), dtype="float32")
            k = jt.ones((4, 2, 8), dtype="float32")
            v = jt.ones((4, 2, 8), dtype="float32")
            jt.sync([q, k, v])

            dispatched = []

            def fake_dispatch(op_name, *args, **kwargs):
                self.assertEqual(op_name, "nn.varlen_scaled_dot_product_attention")
                dispatched.append((
                    kwargs["seq_lens_q"].numpy().tolist(),
                    kwargs["ragged_q"].numpy().tolist(),
                ))
                return q

            orig_fetch_sync = jt.fetch_sync

            # 1) Holder rebind during fetch_sync (both finished and initially-lazy cuq, plus
            #    externally_visible -> guarded rebind) must NOT poison Tier 1 or Tier 2 cache!
            for init_mode in ("finished", "lazy", "externally_visible"):
                cuq = jt.array(np.array([0, 2, 4], dtype=np.int32))
                var_b = jt.array(np.array([0, 1, 999], dtype=np.int32))
                jt.sync([var_b])
                if init_mode != "lazy":
                    jt.sync([cuq])
                if init_mode == "externally_visible":
                    _ = cuq._storage_address

                meta_before = len(attn._VARLEN_META_CACHE)
                val_before = len(attn._VARLEN_DERIVED_VALUE_CACHE)
                triggered = [False]

                def racing_fetch_rebind(vars_list):
                    snap = orig_fetch_sync(vars_list)
                    if not triggered[0]:
                        triggered[0] = True
                        cuq.assign(var_b)
                        jt.sync([cuq])
                    return snap

                with mock.patch.object(attn, "try_dispatch", side_effect=fake_dispatch):
                    with mock.patch.object(jt, "fetch_sync", side_effect=racing_fetch_rebind):
                        with self.assertRaisesRegex(ValueError, "out of token bounds"):
                            jt.nn.varlen_scaled_dot_product_attention(
                                q, k, v, cu_seqlens_q=cuq, max_seqlen_q=4, scale=0.25, is_causal=True,
                            )
                    self.assertFalse(dispatched)
                    self.assertTrue(triggered[0])
                    self.assertEqual(len(attn._VARLEN_META_CACHE), meta_before)
                    self.assertEqual(len(attn._VARLEN_DERIVED_VALUE_CACHE), val_before)
                    # Call 2 (normal single-threaded call with cuq=[0, 1, 999]) MUST raise ValueError!
                    with self.assertRaises(ValueError):
                        jt.nn.varlen_scaled_dot_product_attention(
                            q, k, v, cu_seqlens_q=cuq, max_seqlen_q=4, scale=0.25, is_causal=True,
                        )

            # 2) In-place setitem mutation during fetch_sync ([0, 2, 4] -> [0, 3, 4]) must NOT
            #    poison cache; Call 2 must dispatch [3, 1] rather than stale [2, 2].
            cuq2 = jt.array(np.array([0, 2, 4], dtype=np.int32))
            jt.sync([cuq2])
            dispatched.clear()
            meta_before2 = len(attn._VARLEN_META_CACHE)
            triggered2 = [False]

            def racing_fetch_setitem(vars_list):
                snap = orig_fetch_sync(vars_list)
                if not triggered2[0]:
                    triggered2[0] = True
                    cuq2[1] = 3
                    jt.sync([cuq2])
                return snap

            with mock.patch.object(attn, "try_dispatch", side_effect=fake_dispatch):
                with mock.patch.object(jt, "fetch_sync", side_effect=racing_fetch_setitem):
                    _ = jt.nn.varlen_scaled_dot_product_attention(
                        q, k, v, cu_seqlens_q=cuq2, max_seqlen_q=4, scale=0.25, is_causal=True,
                    )
                self.assertTrue(triggered2[0])
                self.assertEqual(len(attn._VARLEN_META_CACHE), meta_before2)
                # Call 2 sees actual [0, 3, 4] -> seq_lens_q=[3, 1], ragged_q=[0, 48, 64]
                dispatched.clear()
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cuq2, max_seqlen_q=4, scale=0.25, is_causal=True,
                )
                self.assertEqual(dispatched[-1], ([3, 1], [0, 48, 64]))

    def test_shorter_batch_during_lookup_miss_or_fetch_restarts_validation(self):
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            q = jt.ones((4, 2, 8))
            shorter = jt.array([0, 4], dtype="int32")
            for owner, name in ((attn, "_lookup_varlen_cache"), (jt, "fetch_sync")):
                with self.subTest(name=name):
                    cu = jt.array([0, 2, 4], dtype="int32")
                    jt.sync([q, cu, shorter])
                    original = getattr(owner, name)
                    changed = False

                    def rebind(*args):
                        nonlocal changed
                        if not changed:
                            changed = True
                            cu.assign(shorter)
                        return original(*args)

                    with mock.patch.object(attn, "try_dispatch", return_value=q) as dispatch:
                        with mock.patch.object(owner, name, rebind):
                            jt.nn.varlen_scaled_dot_product_attention(
                                q, q, q, cu_seqlens_q=cu, max_seqlen_q=4,
                            )
                    self.assertTrue(changed)
                    dispatch.assert_called_once()
                    meta = dispatch.call_args[1]
                    self.assertEqual(meta["seq_lens_q"].numpy().tolist(), [4])
                    self.assertEqual(meta["ragged_q"].numpy().tolist(), [0, 64])

    def test_derived_sync_rechecks_bounds_and_limits_retries(self):
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            q = jt.ones((4, 2, 8))
            invalid = jt.array([0, 2, 5], dtype="int32")
            alternate = jt.array([0, 1, 4], dtype="int32")
            original = jt.array([0, 2, 4], dtype="int32")
            sync = jt.sync
            for replacements, message in (
                ([invalid], "out of token bounds"),
                ([alternate, original], "changed repeatedly"),
            ):
                with self.subTest(message=message):
                    cu = jt.array([0, 2, 4], dtype="int32")
                    sync([q, cu, invalid, alternate, original])
                    changes = iter(replacements)

                    def rebind_on_sync(*args, **kwargs):
                        result = sync(*args, **kwargs)
                        cu.assign(next(changes))
                        return result

                    with mock.patch.object(attn, "try_dispatch") as dispatch:
                        with mock.patch.object(jt, "sync", rebind_on_sync):
                            with self.assertRaisesRegex(ValueError, message):
                                jt.nn.varlen_scaled_dot_product_attention(
                                    q, q, q, cu_seqlens_q=cu, max_seqlen_q=4,
                                )
                    dispatch.assert_not_called()
                    self.assertIsNone(next(changes, None))

    @unittest.skipUnless(_cuda_varlen_ready(), "cuDNN 9 varlen SDPA required")
    def test_mid_fetch_sync_rebind_and_inplace_mutation_cuda(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            h, hk, d = 8, 2, 64
            scale = d ** -0.5
            q, k, v = self._make_qkv(12, 12, h, hk, d, seed=80)
            jt.sync([q, k, v])
            orig_fetch_sync = jt.fetch_sync

            # 1) Holder rebind during fetch_sync on CUDA
            cuq = jt.array(np.array([0, 4, 10], dtype=np.int32))
            jt.sync([cuq])
            cuq_alt = jt.array(np.array([0, 6, 10], dtype=np.int32))
            jt.sync([cuq_alt])
            fired = [False]

            def racing_rebind(vars_list):
                snap = orig_fetch_sync(vars_list)
                if not fired[0]:
                    fired[0] = True
                    cuq.assign(cuq_alt)
                    jt.sync([cuq])
                return snap

            meta_before = len(attn._VARLEN_META_CACHE)
            with mock.patch.object(jt, "fetch_sync", side_effect=racing_rebind):
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cuq, max_seqlen_q=8, scale=scale, is_causal=True,
                )
            self.assertEqual(len(attn._VARLEN_META_CACHE), meta_before)
            out_alt = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, cu_seqlens_q=cuq, max_seqlen_q=8, scale=scale, is_causal=True,
            )
            jt.sync([out_alt])
            ref_6_4 = self._ref_attention(q[:10], k[:10], v[:10], [6, 4], [6, 4], scale, True)
            self.assertLess(float(np.max(np.abs(out_alt.float32().numpy()[:10] - ref_6_4))), 1.5e-2)

            # 2) In-place setitem mutation during fetch_sync on CUDA ([0, 4, 10] -> [0, 6, 10])
            cuq2 = jt.array(np.array([0, 4, 10], dtype=np.int32))
            jt.sync([cuq2])
            fired2 = [False]

            def racing_setitem(vars_list):
                snap = orig_fetch_sync(vars_list)
                if not fired2[0]:
                    fired2[0] = True
                    cuq2[1] = 6
                    jt.sync([cuq2])
                return snap

            meta_before2 = len(attn._VARLEN_META_CACHE)
            with mock.patch.object(jt, "fetch_sync", side_effect=racing_setitem):
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cuq2, max_seqlen_q=8, scale=scale, is_causal=True,
                )
            self.assertEqual(len(attn._VARLEN_META_CACHE), meta_before2)
            out2 = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, cu_seqlens_q=cuq2, max_seqlen_q=8, scale=scale, is_causal=True,
            )
            jt.sync([out2])
            self.assertLess(float(np.max(np.abs(out2.float32().numpy()[:10] - ref_6_4))), 1.5e-2)

    def test_mixed_guarded_and_unguarded_mid_fetch_sync_and_mid_dispatch_races(self):
        # P1-1 regression: mixed guarded seq_lens_q + externally_visible seq_lens_kv.
        # If seq_lens_q is rebound [4, 6] -> [3, 6] during fetch_sync (on BOTH cold and warm
        # Tier 2 paths), the racing call must fall back to deriving ragged_q from live
        # seq_lens_q -> [0, 3*row, 9*row] instead of pairing live [3, 6] with stale [0, 4*row, 10*row]!
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            h, hk, d = 2, 2, 8
            row = h * d  # 16
            q = jt.ones((10, h, d), dtype="float32")
            k = jt.ones((10, hk, d), dtype="float32")
            v = jt.ones((10, hk, d), dtype="float32")
            jt.sync([q, k, v])
            orig_fetch_sync = jt.fetch_sync

            for warm_tier2 in (False, True):
                sq = jt.array(np.array([4, 6], dtype=np.int32))
                skv = jt.array(np.array([4, 6], dtype=np.int32))
                sq_new = jt.array(np.array([3, 6], dtype=np.int32))
                jt.sync([sq, skv, sq_new])
                _ = skv._storage_address  # marks skv externally_visible while sq stays guarded

                dispatched = []

                def fake_dispatch(op_name, *args, **kwargs):
                    self.assertEqual(op_name, "nn.varlen_scaled_dot_product_attention")
                    dispatched.append((
                        kwargs["seq_lens_q"].numpy().tolist(),
                        kwargs["ragged_q"].numpy().tolist(),
                        kwargs["seq_lens_kv"].numpy().tolist(),
                        kwargs["ragged_kv"].numpy().tolist(),
                    ))
                    return q

                with mock.patch.object(attn, "try_dispatch", side_effect=fake_dispatch):
                    if warm_tier2:
                        # Populate Tier 2 for ([4, 6], [4, 6]) first
                        _ = jt.nn.varlen_scaled_dot_product_attention(
                            q, k, v, seq_lens_q=sq, seq_lens_kv=skv,
                            max_seqlen_q=6, max_seqlen_kv=6, scale=0.25, is_causal=False,
                        )
                        dispatched.clear()

                    val_before = len(attn._VARLEN_DERIVED_VALUE_CACHE)
                    fired = [False]

                    def racing_mixed_fetch(vars_list):
                        snap = orig_fetch_sync(vars_list)
                        if not fired[0]:
                            fired[0] = True
                            sq.assign(sq_new)
                            jt.sync([sq])
                        return snap

                    with mock.patch.object(jt, "fetch_sync", side_effect=racing_mixed_fetch):
                        _ = jt.nn.varlen_scaled_dot_product_attention(
                            q, k, v, seq_lens_q=sq, seq_lens_kv=skv,
                            max_seqlen_q=6, max_seqlen_kv=6, scale=0.25, is_causal=False,
                        )
                    self.assertTrue(fired[0])
                    # Racing call must derive ragged_q=[0, 3*row, 9*row] matching live sq=[3, 6]
                    self.assertEqual(dispatched[-1][0], [3, 6])
                    self.assertEqual(dispatched[-1][1], [0, 3 * row, 9 * row])
                    # Must not have inserted a mismatched Tier 2 entry on cold path
                    self.assertEqual(len(attn._VARLEN_DERIVED_VALUE_CACHE), val_before)

            # P2-1 regression: mutation / rebind occurring inside try_dispatch must prevent
            # both Tier 1 and Tier 2 cache insertion.
            # (a) Guarded input mutated inside try_dispatch -> no Tier 1 insertion
            cu_t1 = jt.array(np.array([0, 4, 10], dtype=np.int32))
            jt.sync([cu_t1])
            meta_before = len(attn._VARLEN_META_CACHE)
            mutated_t1 = [False]

            def dispatch_mutates_t1(op_name, *args, **kwargs):
                if not mutated_t1[0]:
                    mutated_t1[0] = True
                    cu_t1[1] = 6
                    jt.sync([cu_t1])
                return q

            with mock.patch.object(attn, "try_dispatch", side_effect=dispatch_mutates_t1):
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_t1, max_seqlen_q=6, scale=0.25, is_causal=True,
                )
            self.assertTrue(mutated_t1[0])
            self.assertEqual(len(attn._VARLEN_META_CACHE), meta_before)

            # (b) Unguarded input rebound to guarded var inside try_dispatch -> no Tier 2 insertion
            cu_t2 = jt.array(np.array([0, 4, 10], dtype=np.int32))
            cu_guarded = jt.array(np.array([0, 6, 10], dtype=np.int32))
            jt.sync([cu_t2, cu_guarded])
            _ = cu_t2._storage_address
            val_before2 = len(attn._VARLEN_DERIVED_VALUE_CACHE)
            mutated_t2 = [False]

            def dispatch_rebinds_t2(op_name, *args, **kwargs):
                if not mutated_t2[0]:
                    mutated_t2[0] = True
                    cu_t2.assign(cu_guarded)
                    jt.sync([cu_t2])
                return q

            with mock.patch.object(attn, "try_dispatch", side_effect=dispatch_rebinds_t2):
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_t2, max_seqlen_q=6, scale=0.25, is_causal=True,
                )
            self.assertTrue(mutated_t2[0])
            self.assertEqual(len(attn._VARLEN_DERIVED_VALUE_CACHE), val_before2)
            self.assertEqual(len(attn._VARLEN_META_CACHE), meta_before)

    def test_mid_derived_sync_mutation_falls_back_before_dispatch(self):
        # P1-2 regression: jt.sync([newly_derived]) can release the GIL. If a caller
        # input is rebound during that sync on either a Tier 1 or Tier 2 cold miss,
        # the racing call must discard the stale host-derived bundle, suppress caching,
        # and dispatch live-derived consistent tensors ([3, 6] + [0, 3*row, 9*row]).
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            h, hk, d = 2, 2, 8
            row = h * d  # 16
            kv_row = hk * d  # 16
            q = jt.ones((10, h, d), dtype="float32")
            k = jt.ones((10, hk, d), dtype="float32")
            v = jt.ones((10, hk, d), dtype="float32")
            jt.sync([q, k, v])
            orig_sync = jt.sync

            # (1) Tier 1 cold miss: guarded seq_lens_q rebound [4, 6] -> [3, 6] during derived sync
            sq_t1 = jt.array(np.array([4, 6], dtype=np.int32))
            sq_new = jt.array(np.array([3, 6], dtype=np.int32))
            orig_sync([sq_t1, sq_new])
            meta_before = len(attn._VARLEN_META_CACHE)
            dispatched_t1 = []
            fired_t1 = [False]

            def fake_dispatch_t1(op_name, *args, **kwargs):
                self.assertEqual(op_name, "nn.varlen_scaled_dot_product_attention")
                dispatched_t1.append((
                    kwargs["seq_lens_q"].numpy().tolist(),
                    kwargs["ragged_q"].numpy().tolist(),
                    kwargs["seq_lens_kv"].numpy().tolist(),
                    kwargs["ragged_kv"].numpy().tolist(),
                ))
                return q

            def racing_sync_t1(vars_list=None, *args, **kwargs):
                res = orig_sync(vars_list, *args, **kwargs)
                if not fired_t1[0] and vars_list:
                    fired_t1[0] = True
                    sq_t1.assign(sq_new)
                    orig_sync([sq_t1])
                return res

            with mock.patch.object(attn, "try_dispatch", side_effect=fake_dispatch_t1), \
                    mock.patch.object(jt, "sync", side_effect=racing_sync_t1):
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq_t1, max_seqlen_q=6, scale=0.25, is_causal=False,
                )
            self.assertTrue(fired_t1[0])
            self.assertEqual(dispatched_t1[-1][0], [3, 6])
            self.assertEqual(dispatched_t1[-1][1], [0, 3 * row, 9 * row])
            self.assertEqual(dispatched_t1[-1][2], [3, 6])
            self.assertEqual(dispatched_t1[-1][3], [0, 3 * kv_row, 9 * kv_row])
            self.assertEqual(len(attn._VARLEN_META_CACHE), meta_before)

            # (2) Tier 2 cold miss (mixed guarded seq_lens_q + externally_visible seq_lens_kv):
            # guarded seq_lens_q rebound [4, 6] -> [3, 6] during derived sync
            sq_t2 = jt.array(np.array([4, 6], dtype=np.int32))
            skv_t2 = jt.array(np.array([4, 6], dtype=np.int32))
            orig_sync([sq_t2, skv_t2])
            _ = skv_t2._storage_address
            val_before = len(attn._VARLEN_DERIVED_VALUE_CACHE)
            dispatched_t2 = []
            fired_t2 = [False]

            def fake_dispatch_t2(op_name, *args, **kwargs):
                self.assertEqual(op_name, "nn.varlen_scaled_dot_product_attention")
                dispatched_t2.append((
                    kwargs["seq_lens_q"].numpy().tolist(),
                    kwargs["ragged_q"].numpy().tolist(),
                    kwargs["seq_lens_kv"].numpy().tolist(),
                    kwargs["ragged_kv"].numpy().tolist(),
                ))
                return q

            def racing_sync_t2(vars_list=None, *args, **kwargs):
                res = orig_sync(vars_list, *args, **kwargs)
                if not fired_t2[0] and vars_list:
                    fired_t2[0] = True
                    sq_t2.assign(sq_new)
                    orig_sync([sq_t2])
                return res

            with mock.patch.object(attn, "try_dispatch", side_effect=fake_dispatch_t2), \
                    mock.patch.object(jt, "sync", side_effect=racing_sync_t2):
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq_t2, seq_lens_kv=skv_t2,
                    max_seqlen_q=6, max_seqlen_kv=6, scale=0.25, is_causal=False,
                )
            self.assertTrue(fired_t2[0])
            self.assertEqual(dispatched_t2[-1][0], [3, 6])
            self.assertEqual(dispatched_t2[-1][1], [0, 3 * row, 9 * row])
            self.assertEqual(dispatched_t2[-1][2], [4, 6])
            self.assertEqual(dispatched_t2[-1][3], [0, 4 * kv_row, 10 * kv_row])
            self.assertEqual(len(attn._VARLEN_DERIVED_VALUE_CACHE), val_before)

            # (3) Tier 2 cold miss (externally_visible cu_seqlens_q rebound [0, 4, 10] -> [0, 3, 9]
            # during derived sync)
            cu_t2 = jt.array(np.array([0, 4, 10], dtype=np.int32))
            cu_new = jt.array(np.array([0, 3, 9], dtype=np.int32))
            orig_sync([cu_t2, cu_new])
            _ = cu_t2._storage_address
            val_before_cu = len(attn._VARLEN_DERIVED_VALUE_CACHE)
            dispatched_cu = []
            fired_cu = [False]

            def fake_dispatch_cu(op_name, *args, **kwargs):
                self.assertEqual(op_name, "nn.varlen_scaled_dot_product_attention")
                dispatched_cu.append((
                    kwargs["seq_lens_q"].numpy().tolist(),
                    kwargs["ragged_q"].numpy().tolist(),
                ))
                return q

            def racing_sync_cu(vars_list=None, *args, **kwargs):
                res = orig_sync(vars_list, *args, **kwargs)
                if not fired_cu[0] and vars_list:
                    fired_cu[0] = True
                    cu_t2.assign(cu_new)
                    orig_sync([cu_t2])
                return res

            with mock.patch.object(attn, "try_dispatch", side_effect=fake_dispatch_cu), \
                    mock.patch.object(jt, "sync", side_effect=racing_sync_cu):
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_t2, max_seqlen_q=6, scale=0.25, is_causal=False,
                )
            self.assertTrue(fired_cu[0])
            self.assertEqual(dispatched_cu[-1][0], [3, 6])
            self.assertEqual(dispatched_cu[-1][1], [0, 3 * row, 9 * row])
            self.assertEqual(len(attn._VARLEN_DERIVED_VALUE_CACHE), val_before_cu)

    def test_tier1_warm_hit_lock_contention_rechecks_snapshot(self):
        # P1-1 regression: if a caller input mutates while waiting for
        # _VARLEN_META_CACHE_LOCK on a warm Tier 1 hit, the stale hit must be
        # rejected, structural checks re-run, and live consistent metadata dispatched.
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            h, hk, d = 2, 2, 8
            row = h * d  # 16
            q = jt.ones((10, h, d), dtype="float32")
            k = jt.ones((10, hk, d), dtype="float32")
            v = jt.ones((10, hk, d), dtype="float32")
            sq = jt.array(np.array([4, 6], dtype=np.int32))
            sq_new = jt.array(np.array([3, 6], dtype=np.int32))
            sq_bad = jt.array(np.array([3.5, 6.0], dtype=np.float32))
            jt.sync([q, k, v, sq, sq_new, sq_bad])

            dispatched = []

            def fake_dispatch(op_name, *args, **kwargs):
                self.assertEqual(op_name, "nn.varlen_scaled_dot_product_attention")
                dispatched.append((
                    kwargs["seq_lens_q"].numpy().tolist(),
                    kwargs["ragged_q"].numpy().tolist(),
                ))
                return q

            orig_lookup = attn._lookup_varlen_cache
            with mock.patch.object(attn, "try_dispatch", side_effect=fake_dispatch):
                # Populate Tier 1 for sq=[4, 6]
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq, max_seqlen_q=6, scale=0.25, is_causal=False,
                )
                self.assertEqual(dispatched[-1], ([4, 6], [0, 4 * row, 10 * row]))

                # (a) Contended lookup: sq mutates [4, 6] -> [3, 6] during lookup
                fired = [False]

                def contended_lookup(cache, cache_key):
                    res = orig_lookup(cache, cache_key)
                    if not fired[0] and cache is attn._VARLEN_META_CACHE and res is not None:
                        fired[0] = True
                        sq.assign(sq_new)
                        jt.sync([sq])
                    return res

                with mock.patch.object(attn, "_lookup_varlen_cache", side_effect=contended_lookup):
                    _ = jt.nn.varlen_scaled_dot_product_attention(
                        q, k, v, seq_lens_q=sq, max_seqlen_q=6, scale=0.25, is_causal=False,
                    )
                self.assertTrue(fired[0])
                self.assertEqual(dispatched[-1], ([3, 6], [0, 3 * row, 9 * row]))

                # (b) Contended lookup rebinding sq to float32 -> raises ValueError
                fired_bad = [False]

                def contended_lookup_bad(cache, cache_key):
                    res = orig_lookup(cache, cache_key)
                    if not fired_bad[0] and cache is attn._VARLEN_META_CACHE and res is not None:
                        fired_bad[0] = True
                        sq.assign(sq_bad)
                        jt.sync([sq])
                    return res

                with mock.patch.object(attn, "_lookup_varlen_cache", side_effect=contended_lookup_bad):
                    with self.assertRaisesRegex(ValueError, "int32"):
                        _ = jt.nn.varlen_scaled_dot_product_attention(
                            q, k, v, seq_lens_q=sq, max_seqlen_q=6, scale=0.25, is_causal=False,
                        )
                self.assertTrue(fired_bad[0])

    def test_tier2_retained_writable_data_alias_mutation_dispatches_coherent_bundle(self):
        # P1-2 regression: mutating a retained writable `.data` NumPy view during
        # derived-tensor jt.sync (or warm Tier 2 lookup) does not bump
        # `_saved_storage_version()`. Tier 2 must dispatch coherent private immutable
        # materialized copies for unguarded dispatched slots, never tearing [3, 6]
        # against [0, 4*row, 10*row].
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            h, hk, d = 2, 2, 8
            row = h * d  # 16
            q = jt.ones((10, h, d), dtype="float32")
            k = jt.ones((10, hk, d), dtype="float32")
            v = jt.ones((10, hk, d), dtype="float32")
            sq = jt.array(np.array([4, 6], dtype=np.int32))
            jt.sync([q, k, v, sq])

            alias = sq.data
            self.assertEqual(tuple(sq._step_guarded_storage_version()), ())
            ver_before = sq._saved_storage_version()

            dispatched = []

            def fake_dispatch(op_name, *args, **kwargs):
                self.assertEqual(op_name, "nn.varlen_scaled_dot_product_attention")
                dispatched.append((
                    kwargs["seq_lens_q"],
                    kwargs["seq_lens_q"].numpy().tolist(),
                    kwargs["ragged_q"].numpy().tolist(),
                    kwargs["seq_lens_kv"].numpy().tolist(),
                    kwargs["ragged_kv"].numpy().tolist(),
                ))
                return q

            orig_sync = jt.sync
            fired_cold = [False]

            def racing_alias_sync(vars_list=None, *args, **kwargs):
                res = orig_sync(vars_list, *args, **kwargs)
                if not fired_cold[0] and vars_list:
                    fired_cold[0] = True
                    alias[0] = 3
                return res

            with mock.patch.object(attn, "try_dispatch", side_effect=fake_dispatch):
                # (1) Cold Tier 2 miss with in-place `.data` alias write during derived sync
                with mock.patch.object(jt, "sync", side_effect=racing_alias_sync):
                    _ = jt.nn.varlen_scaled_dot_product_attention(
                        q, k, v, seq_lens_q=sq, max_seqlen_q=6, scale=0.25, is_causal=False,
                    )
                self.assertTrue(fired_cold[0])
                # Confirm the `.data` write actually bypassed `_saved_storage_version()`
                self.assertEqual(sq._saved_storage_version(), ver_before)
                self.assertEqual(sq.numpy().tolist(), [3, 6])
                # Call 1 must have dispatched a coherent immutable [4, 6] + [0, 4*row, 10*row] bundle
                sq_disp1, sq_vals1, rq_vals1, skv_vals1, rkv_vals1 = dispatched[-1]
                self.assertIsNot(sq_disp1, sq)
                self.assertEqual(sq_vals1, [4, 6])
                self.assertEqual(rq_vals1, [0, 4 * row, 10 * row])
                self.assertEqual(skv_vals1, [4, 6])
                self.assertEqual(rkv_vals1, [0, 4 * row, 10 * row])

                # (2) Next call sees live [3, 6] and dispatches coherent [3, 6] + [0, 3*row, 9*row]
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq, max_seqlen_q=6, scale=0.25, is_causal=False,
                )
                sq_disp2, sq_vals2, rq_vals2, skv_vals2, rkv_vals2 = dispatched[-1]
                self.assertIsNot(sq_disp2, sq)
                self.assertEqual(sq_vals2, [3, 6])
                self.assertEqual(rq_vals2, [0, 3 * row, 9 * row])
                self.assertEqual(skv_vals2, [3, 6])
                self.assertEqual(rkv_vals2, [0, 3 * row, 9 * row])

                # (3) Warm Tier 2 hit for [4, 6] with `.data` write during lookup stays coherent
                alias[0] = 4
                orig_lookup = attn._lookup_varlen_cache
                fired_warm = [False]

                def racing_warm_lookup(cache, cache_key):
                    res = orig_lookup(cache, cache_key)
                    if not fired_warm[0] and cache is attn._VARLEN_DERIVED_VALUE_CACHE and res is not None:
                        fired_warm[0] = True
                        alias[0] = 3
                    return res

                with mock.patch.object(attn, "_lookup_varlen_cache", side_effect=racing_warm_lookup):
                    _ = jt.nn.varlen_scaled_dot_product_attention(
                        q, k, v, seq_lens_q=sq, max_seqlen_q=6, scale=0.25, is_causal=False,
                    )
                self.assertTrue(fired_warm[0])
                sq_disp3, sq_vals3, rq_vals3, _, _ = dispatched[-1]
                self.assertIs(sq_disp3, sq_disp1)
                self.assertEqual(sq_vals3, [4, 6])
                self.assertEqual(rq_vals3, [0, 4 * row, 10 * row])

    def test_initial_pending_sync_revalidates_dtype_and_shape(self):
        # P1-3 regression: initial jt.sync(pending) releases the GIL before
        # _validate_native_meta_bundle(). Rebinding a pending holder to a non-int32
        # dtype or incompatible rank/shape during that sync must raise ValueError;
        # rebinding to a new valid batch size must recompute batch and dispatch coherently.
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            h, hk, d = 2, 2, 8
            row = h * d  # 16
            q = jt.ones((10, h, d), dtype="float32")
            k = jt.ones((10, hk, d), dtype="float32")
            v = jt.ones((10, hk, d), dtype="float32")
            jt.sync([q, k, v])
            orig_sync = jt.sync

            def _make_pending_cu():
                base = jt.array(np.array([0, 4, 10], dtype=np.int32))
                return (base + 0).int32()

            # (a) Pending int32 cu_seqlens_q rebound to float32 [0.0, 3.5, 9.0] -> ValueError
            cu_f32_target = jt.array(np.array([0.0, 3.5, 9.0], dtype=np.float32))
            orig_sync([cu_f32_target])
            cu_a = _make_pending_cu()
            self.assertFalse(cu_a.is_finished)
            fired_a = [False]

            def sync_rebind_f32(vars_list=None, *args, **kwargs):
                res = orig_sync(vars_list, *args, **kwargs)
                if not fired_a[0] and vars_list and any(v is cu_a for v in vars_list):
                    fired_a[0] = True
                    cu_a.assign(cu_f32_target)
                    orig_sync([cu_a])
                return res

            with mock.patch.object(attn, "try_dispatch", return_value=q), \
                    mock.patch.object(jt, "sync", side_effect=sync_rebind_f32):
                with self.assertRaisesRegex(ValueError, "int32"):
                    _ = jt.nn.varlen_scaled_dot_product_attention(
                        q, k, v, cu_seqlens_q=cu_a, max_seqlen_q=6, scale=0.25, is_causal=False,
                    )
            self.assertTrue(fired_a[0])

            # (b) Pending int32 cu_seqlens_q rebound to 2D shape (2, 2) -> ValueError
            cu_2d_target = jt.array(np.array([[0, 4], [4, 10]], dtype=np.int32))
            orig_sync([cu_2d_target])
            cu_b = _make_pending_cu()
            self.assertFalse(cu_b.is_finished)
            fired_b = [False]

            def sync_rebind_2d(vars_list=None, *args, **kwargs):
                res = orig_sync(vars_list, *args, **kwargs)
                if not fired_b[0] and vars_list and any(v is cu_b for v in vars_list):
                    fired_b[0] = True
                    cu_b.assign(cu_2d_target)
                    orig_sync([cu_b])
                return res

            with mock.patch.object(attn, "try_dispatch", return_value=q), \
                    mock.patch.object(jt, "sync", side_effect=sync_rebind_2d):
                with self.assertRaisesRegex(ValueError, "1D"):
                    _ = jt.nn.varlen_scaled_dot_product_attention(
                        q, k, v, cu_seqlens_q=cu_b, max_seqlen_q=6, scale=0.25, is_causal=False,
                    )
            self.assertTrue(fired_b[0])

            # (c) Pending cu_seqlens_q rebound to shape (4,) while seq_lens_q stays (2,) -> ValueError
            cu_b3_target = jt.array(np.array([0, 2, 5, 10], dtype=np.int32))
            sq_b2 = jt.array(np.array([4, 6], dtype=np.int32))
            orig_sync([cu_b3_target, sq_b2])
            cu_c = _make_pending_cu()
            self.assertFalse(cu_c.is_finished)
            fired_c = [False]

            def sync_rebind_mismatch_batch(vars_list=None, *args, **kwargs):
                res = orig_sync(vars_list, *args, **kwargs)
                if not fired_c[0] and vars_list and any(v is cu_c for v in vars_list):
                    fired_c[0] = True
                    cu_c.assign(cu_b3_target)
                    orig_sync([cu_c])
                return res

            with mock.patch.object(attn, "try_dispatch", return_value=q), \
                    mock.patch.object(jt, "sync", side_effect=sync_rebind_mismatch_batch):
                with self.assertRaisesRegex(ValueError, "shape"):
                    _ = jt.nn.varlen_scaled_dot_product_attention(
                        q, k, v, seq_lens_q=sq_b2, cu_seqlens_q=cu_c,
                        max_seqlen_q=6, scale=0.25, is_causal=False,
                    )
            self.assertTrue(fired_c[0])

            # (d) Pending cu_seqlens_q alone rebound to valid batch=3 [0, 2, 5, 10] -> recomputes batch=3
            cu_d = _make_pending_cu()
            self.assertFalse(cu_d.is_finished)
            fired_d = [False]
            dispatched_d = []

            def fake_dispatch_d(op_name, *args, **kwargs):
                dispatched_d.append((
                    kwargs["seq_lens_q"].numpy().tolist(),
                    kwargs["ragged_q"].numpy().tolist(),
                ))
                return q

            def sync_rebind_valid_b3(vars_list=None, *args, **kwargs):
                res = orig_sync(vars_list, *args, **kwargs)
                if not fired_d[0] and vars_list and any(v is cu_d for v in vars_list):
                    fired_d[0] = True
                    cu_d.assign(cu_b3_target)
                    orig_sync([cu_d])
                return res

            with mock.patch.object(attn, "try_dispatch", side_effect=fake_dispatch_d), \
                    mock.patch.object(jt, "sync", side_effect=sync_rebind_valid_b3):
                _ = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_d, max_seqlen_q=6, scale=0.25, is_causal=False,
                )
            self.assertTrue(fired_d[0])
            self.assertEqual(dispatched_d[-1], ([2, 3, 5], [0, 2 * row, 5 * row, 10 * row]))

    def test_tier1_and_tier2_lru_eviction_order_and_replaced_entry_finalizer(self):
        # P2-1 regression: verify true LRU eviction order (A, B -> touch A -> insert C
        # evicts B while keeping A) for BOTH Tier 1 and Tier 2, plus replaced-entry
        # finalizer non-eviction.
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            h, hk, d = 2, 2, 8
            q = jt.ones((10, h, d), dtype="float32")
            k = jt.ones((10, hk, d), dtype="float32")
            v = jt.ones((10, hk, d), dtype="float32")
            jt.sync([q, k, v])

            gc.collect()
            jt.gc()
            hold_before = jt.core.number_of_hold_vars()

            # (1) Tier 1 LRU order with limit=2
            cu_a = jt.array(np.array([0, 4, 10], dtype=np.int32))
            cu_b = jt.array(np.array([0, 3, 10], dtype=np.int32))
            cu_c = jt.array(np.array([0, 5, 10], dtype=np.int32))
            jt.sync([cu_a, cu_b, cu_c])

            fetch_calls = [0]
            orig_fetch = jt.fetch_sync

            def counting_fetch(vars_list):
                fetch_calls[0] += 1
                return orig_fetch(vars_list)

            self.assertFalse(attn._VARLEN_META_CACHE)
            self.assertFalse(attn._VARLEN_DERIVED_VALUE_CACHE)
            with mock.patch.object(attn, "_VARLEN_META_CACHE_LIMIT", 2), \
                    mock.patch.object(attn, "try_dispatch", return_value=q), \
                    mock.patch.object(jt, "fetch_sync", side_effect=counting_fetch):
                # Insert A, B
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_a, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_b, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                self.assertEqual(len(attn._VARLEN_META_CACHE), 2)
                self.assertEqual(fetch_calls[0], 2)

                # Touch A -> promotes A to MRU, B becomes LRU
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_a, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                self.assertEqual(fetch_calls[0], 2)

                # Insert C -> must evict B, keeping A and C
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_c, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                self.assertEqual(len(attn._VARLEN_META_CACHE), 2)
                self.assertEqual(fetch_calls[0], 3)

                # Access A -> STILL a Tier 1 hit (no fetch_sync)
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_a, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                self.assertEqual(fetch_calls[0], 3)

                # Access B -> evicted, so must re-fetch!
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_b, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                self.assertEqual(fetch_calls[0], 4)

            # (2) Tier 2 LRU order with limit=2
            cu2_a = jt.array(np.array([0, 4, 10], dtype=np.int32))
            cu2_b = jt.array(np.array([0, 3, 10], dtype=np.int32))
            cu2_c = jt.array(np.array([0, 5, 10], dtype=np.int32))
            jt.sync([cu2_a, cu2_b, cu2_c])
            _ = (cu2_a._storage_address, cu2_b._storage_address, cu2_c._storage_address)

            rq_ids = []

            def capture_rq_dispatch(op_name, *args, **kwargs):
                rq_ids.append(id(kwargs["ragged_q"]))
                return q

            del cu_a, cu_b, cu_c
            gc.collect()
            self.assertFalse(attn._VARLEN_META_CACHE)
            with mock.patch.object(attn, "_VARLEN_DERIVED_VALUE_CACHE_LIMIT", 2), \
                    mock.patch.object(attn, "try_dispatch", side_effect=capture_rq_dispatch):
                # Insert A, B
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu2_a, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                rq_a_id = rq_ids[-1]
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu2_b, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                rq_b_id = rq_ids[-1]
                self.assertEqual(len(attn._VARLEN_DERIVED_VALUE_CACHE), 2)

                # Touch A -> hits Tier 2 (same ragged_q object), promotes A to MRU
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu2_a, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                self.assertEqual(rq_ids[-1], rq_a_id)

                # Insert C -> evicts B, keeps A and C
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu2_c, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                self.assertEqual(len(attn._VARLEN_DERIVED_VALUE_CACHE), 2)

                # Access A -> STILL hits Tier 2 (same ragged_q object!)
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu2_a, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                self.assertEqual(rq_ids[-1], rq_a_id)

                # Access B -> evicted, so allocates a fresh ragged_q object
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu2_b, max_seqlen_q=7, scale=0.25, is_causal=False,
                )
                self.assertNotEqual(rq_ids[-1], rq_b_id)

            # (3) Replaced-entry finalizer must not evict the newer replacement entry
            from collections import OrderedDict as _OD
            test_cache = _OD()
            owner1 = jt.array(np.array([0, 4, 10], dtype=np.int32))
            owner2 = jt.array(np.array([0, 4, 10], dtype=np.int32))
            d1 = jt.array(np.array([4, 6], dtype=np.int32))
            d2 = jt.array(np.array([4, 6], dtype=np.int32))
            jt.sync([owner1, owner2, d1, d2])
            shared_key = ("replaced-entry-test-key",)
            attn._store_varlen_cache(test_cache, 4, shared_key, (d1, d1, d1, d1), [owner1])
            attn._store_varlen_cache(test_cache, 4, shared_key, (d2, d2, d2, d2), [owner2])
            del owner1, d1
            gc.collect()
            self.assertIn(shared_key, test_cache)
            del owner2, d2
            gc.collect()
            self.assertNotIn(shared_key, test_cache)

            del cu2_a, cu2_b, cu2_c
            gc.collect()
            jt.gc()
            self.assertFalse(attn._VARLEN_DERIVED_VALUE_CACHE)
            self.assertEqual(jt.core.number_of_hold_vars(), hold_before)


if __name__ == "__main__":
    unittest.main()
