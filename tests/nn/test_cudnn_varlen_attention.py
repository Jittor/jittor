"""Tests for cuDNN 9 native packed ragged/varlen forward SDPA."""
import unittest
from _helpers.child_process import run_python_child
import numpy as np
import jittor as jt
from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca


@unittest.skipUnless(jt.has_cuda, "CUDA is required")
class TestCudnnVarlenAttention(unittest.TestCase):
    def setUp(self):
        self.rs = np.random.RandomState(42)

    def _ref_attention(self, q, k, v, q_lens, kv_lens, scale, causal):
        q_cu = [0]
        kv_cu = [0]
        for l in q_lens:
            q_cu.append(q_cu[-1] + l)
        for l in kv_lens:
            kv_cu.append(kv_cu[-1] + l)
        heads = int(q.shape[1])
        kv_heads = int(k.shape[1])
        group = heads // kv_heads
        q_np = q.float32().numpy()
        k_np = k.float32().numpy()
        v_np = v.float32().numpy()
        parts = []
        for idx, (ql, kvl) in enumerate(zip(q_lens, kv_lens)):
            if ql == 0:
                continue
            qs, qe = q_cu[idx], q_cu[idx + 1]
            ks, ke = kv_cu[idx], kv_cu[idx + 1]
            qi = q_np[qs:qe].transpose(1, 0, 2)  # [H, ql, D]
            ki = np.repeat(k_np[ks:ke].transpose(1, 0, 2), group, axis=0)  # [H, kvl, D]
            vi = np.repeat(v_np[ks:ke].transpose(1, 0, 2), group, axis=0)
            scores = np.matmul(qi, ki.transpose(0, 2, 1)) * scale
            if causal:
                mask = np.triu(np.ones((ql, kvl), dtype=bool), k=1)
                scores = np.where(mask[None, :, :], -1e9, scores)
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            oi = np.matmul(probs, vi).transpose(1, 0, 2)
            parts.append(oi)
        return np.concatenate(parts, axis=0)

    def _make_meta(self, q_lens, kv_lens, heads, kv_heads, head_dim):
        q_cu = [0]
        kv_cu = [0]
        for l in q_lens:
            q_cu.append(q_cu[-1] + l)
        for l in kv_lens:
            kv_cu.append(kv_cu[-1] + l)
        seq_q = jt.array(np.array(q_lens, dtype=np.int32))
        seq_kv = jt.array(np.array(kv_lens, dtype=np.int32))
        cu_q = jt.array(np.array(q_cu, dtype=np.int32))
        cu_kv = jt.array(np.array(kv_cu, dtype=np.int32))
        ro_q = (cu_q * (heads * head_dim)).int32()
        ro_kv = (cu_kv * (kv_heads * head_dim)).int32()
        return seq_q, seq_kv, cu_q, cu_kv, ro_q, ro_kv

    def _run_varlen_parity(self, dtype, lens, heads=16, kv_heads=4, head_dim=128):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            total = sum(lens)
            q = jt.array(self.rs.randn(total, heads, head_dim).astype("float32") * 0.2).cast(dtype)
            k = jt.array(self.rs.randn(total, kv_heads, head_dim).astype("float32") * 0.2).cast(dtype)
            v = jt.array(self.rs.randn(total, kv_heads, head_dim).astype("float32") * 0.2).cast(dtype)
            scale = head_dim ** -0.5
            max_s = max(lens)
            if not ca.varlen_supported(q, k, len(lens), max_s, max_s, scale, True, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")

            seq_t, _, cu_t, _, ro_q, ro_kv = self._make_meta(lens, lens, heads, kv_heads, head_dim)
            out_var = ca.varlen_forward(
                q, k, v, seq_t, seq_t, ro_q, ro_kv, max_s, max_s, scale, True
            )
            out_pub = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v,
                cu_seqlens_q=cu_t, cu_seqlens_kv=cu_t,
                max_seqlen_q=max_s, max_seqlen_kv=max_s,
                scale=scale, is_causal=True,
            )
            np.testing.assert_array_equal(out_var.float32().numpy(), out_pub.float32().numpy())

            ref = self._ref_attention(q, k, v, lens, lens, scale, True)
            max_diff = float(np.max(np.abs(out_var.float32().numpy() - ref)))
            self.assertLess(max_diff, 1.5e-2, f"varlen mismatch for {dtype}: {max_diff}")

            # Verify CUDA-graph capture_step replays bitwise identically.
            def step(qq, kk, vv, sq, rq, rkv):
                return ca.varlen_forward(qq, kk, vv, sq, sq, rq, rkv, max_s, max_s, scale, True)

            runner = jt.capture_step(step, record=True)
            expected = out_var.float32().numpy()
            for _ in range(5):
                got = runner(q, k, v, seq_t, ro_q, ro_kv).float32().numpy()
                np.testing.assert_array_equal(got, expected)
            self.assertGreaterEqual(runner.stats["graph"], 1)

    def test_varlen_bf16_gqa_causal_and_capture(self):
        self._run_varlen_parity("bfloat16", [32, 64, 96, 128])

    def test_varlen_fp16_gqa_causal_and_capture(self):
        self._run_varlen_parity("float16", [32, 48, 80, 128])

    def test_varlen_non_causal_unequal_zero_len_len1_and_noncontiguous(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 8, 2, 64
            scale = head_dim ** -0.5
            # 1) Non-causal GQA with unequal Q/KV lengths + non-contiguous V
            q_lens = [12, 5, 19]
            kv_lens = [16, 9, 24]
            q = jt.array(self.rs.randn(sum(q_lens), heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            k = jt.array(self.rs.randn(sum(kv_lens), kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            v_src = jt.array(self.rs.randn(sum(kv_lens), head_dim, kv_heads).astype("float32") * 0.2).cast("bfloat16")
            v = v_src.transpose(1, 2)  # non-contiguous [T, kv_heads, head_dim]
            if not ca.varlen_supported(q, k, len(q_lens), max(q_lens), max(kv_lens), scale, False, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")
            seq_q, seq_kv, cu_q, cu_kv, ro_q, ro_kv = self._make_meta(q_lens, kv_lens, heads, kv_heads, head_dim)
            out = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v,
                seq_lens_q=seq_q, seq_lens_kv=seq_kv,
                ragged_q=ro_q, ragged_kv=ro_kv,
                max_seqlen_q=max(q_lens), max_seqlen_kv=max(kv_lens),
                scale=scale, is_causal=False,
            )
            ref = self._ref_attention(q, k, v, q_lens, kv_lens, scale, False)
            self.assertLess(float(np.max(np.abs(out.float32().numpy() - ref))), 1.5e-2)

            # 2) Causal with zero-length sequence [1, 0, 15, 16] and all length-1 [1, 1, 1]
            for lens in ([1, 0, 15, 16], [1, 1, 1]):
                total = sum(lens)
                q2 = jt.array(self.rs.randn(total, heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
                k2 = jt.array(self.rs.randn(total, kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
                v2 = jt.array(self.rs.randn(total, kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
                sq, skv, cuq, cukv, rq, rkv = self._make_meta(lens, lens, heads, kv_heads, head_dim)
                out2 = ca.varlen_forward(q2, k2, v2, sq, skv, rq, rkv, max(lens), max(lens), scale, True)
                ref2 = self._ref_attention(q2, k2, v2, lens, lens, scale, True)
                self.assertLess(float(np.max(np.abs(out2.float32().numpy() - ref2))), 1.5e-2)

    def test_varlen_misaligned_offset_view_does_not_crash(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 4, 4, 64
            lens = [16, 16]
            total = sum(lens)
            scale = head_dim ** -0.5
            # 1-element storage offset -> pointer % 16 == 2 (contiguous but misaligned)
            q_buf = jt.array(self.rs.randn(total * heads * head_dim + 1).astype("float32") * 0.2).cast("bfloat16")
            k_buf = jt.array(self.rs.randn(total * kv_heads * head_dim + 1).astype("float32") * 0.2).cast("bfloat16")
            v_buf = jt.array(self.rs.randn(total * kv_heads * head_dim + 1).astype("float32") * 0.2).cast("bfloat16")
            q = q_buf[1:].reshape(total, heads, head_dim)
            k = k_buf[1:].reshape(total, kv_heads, head_dim)
            v = v_buf[1:].reshape(total, kv_heads, head_dim)
            if not ca.varlen_supported(q, k, len(lens), max(lens), max(lens), scale, True, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")
            sq, skv, _, _, rq, rkv = self._make_meta(lens, lens, heads, kv_heads, head_dim)
            out = ca.varlen_forward(q, k, v, sq, skv, rq, rkv, 16, 16, scale, True)
            ref = self._ref_attention(q, k, v, lens, lens, scale, True)
            self.assertLess(float(np.max(np.abs(out.float32().numpy() - ref))), 1.5e-2)

    def test_varlen_cold_probe_inside_capture_and_dynamic_offsets(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 8, 2, 64
            max_s = 32
            total = 48
            scale = head_dim ** -0.5
            q = jt.array(self.rs.randn(total, heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            k = jt.array(self.rs.randn(total, kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            v = jt.array(self.rs.randn(total, kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            if not ca.varlen_supported(q, k, 2, max_s, max_s, scale, True, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")

            # Force a cold varlen_supported probe during capture_step tracing.
            ca._supported_varlen_shapes.clear()

            def step(qq, kk, vv, sq, rq, rkv):
                assert ca.varlen_supported(qq, kk, 2, max_s, max_s, scale, True, value=vv)
                return ca.varlen_forward(qq, kk, vv, sq, sq, rq, rkv, max_s, max_s, scale, True)

            runner = jt.capture_step(step, record=True)
            for lens in ([16, 32], [24, 24], [32, 16], [20, 28], [18, 30]):
                sq, _, _, _, rq, rkv = self._make_meta(lens, lens, heads, kv_heads, head_dim)
                got = runner(q, k, v, sq, rq, rkv).float32().numpy()
                ref = self._ref_attention(q, k, v, lens, lens, scale, True)
                self.assertLess(float(np.max(np.abs(got - ref))), 1.5e-2)
            self.assertGreaterEqual(runner.stats["graph"], 1)

    def test_varlen_direct_cold_forward_in_fresh_process(self):
        if ca._library() is None:
            self.skipTest("cuDNN frontend library not installed")
        script = (
            "import numpy as np, jittor as jt\n"
            "from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca\n"
            "with jt.flag_scope(use_cuda=1), jt.no_grad():\n"
            "    q = jt.ones((24, 4, 64), dtype=\'bfloat16\')\n"
            "    k = jt.ones((24, 4, 64), dtype=\'bfloat16\')\n"
            "    v = jt.ones((24, 4, 64), dtype=\'bfloat16\')\n"
            "    sq = jt.array(np.array([8, 16], dtype=np.int32))\n"
            "    ro = jt.array(np.array([0, 8 * 4 * 64, 24 * 4 * 64], dtype=np.int32))\n"
            "    out = ca.varlen_forward(q, k, v, sq, sq, ro, ro, 16, 16, 0.125, True)\n"
            "    assert abs(float(out.float32().mean().item()) - 1.0) < 1e-2\n"
            "    print(\'DIRECT_OK\')\n"
        )
        res = run_python_child(["-c", script], text=True, without_torch_mode=True)
        self.assertEqual(res.returncode, 0, f"direct cold varlen_forward failed: {res.stderr}")
        self.assertIn("DIRECT_OK", res.stdout)

    def test_varlen_rejects_invalid_inputs_dtypes_and_metadata(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            q_f32 = jt.randn((64, 8, 64), dtype="float32")
            k_f32 = jt.randn((64, 8, 64), dtype="float32")
            self.assertFalse(ca.varlen_supported(q_f32, k_f32, 2, 32, 32, 0.125, True))

            q_bf = jt.randn((64, 8, 64), dtype="bfloat16")
            k_bf = jt.randn((64, 4, 64), dtype="bfloat16")
            v_bf = jt.randn((64, 4, 64), dtype="bfloat16")
            k_fp16 = jt.randn((64, 4, 64), dtype="float16")
            v_fp16 = jt.randn((64, 4, 64), dtype="float16")
            k_bad = jt.randn((64, 3, 64), dtype="bfloat16")

            self.assertFalse(ca.varlen_supported(q_bf, k_bad, 2, 32, 32, 0.125, True))
            self.assertFalse(ca.varlen_supported(q_bf, k_fp16, 2, 32, 32, 0.125, True))
            self.assertFalse(ca.varlen_supported(q_bf, k_bf, 2, 32, 32, 0.125, True, value=v_fp16))

            sq = jt.array(np.array([32, 32], dtype=np.int32))
            ro_q = jt.array(np.array([0, 32 * 8 * 64, 64 * 8 * 64], dtype=np.int32))
            ro_kv = jt.array(np.array([0, 32 * 4 * 64, 64 * 4 * 64], dtype=np.int32))

            with self.assertRaises(ValueError):
                ca.varlen_forward(q_bf, k_fp16, v_bf, sq, sq, ro_q, ro_kv, 32, 32, 0.125, True)
            with self.assertRaises(ValueError):
                ca.varlen_forward(q_bf, k_bf, v_fp16, sq, sq, ro_q, ro_kv, 32, 32, 0.125, True)
            with self.assertRaises(ValueError):
                ca.varlen_forward(q_bf, k_bf, v_bf, sq, sq, ro_q, ro_kv.int64(), 32, 32, 0.125, True)
            with self.assertRaises(ValueError):
                ca.varlen_forward(q_bf, k_bf, v_bf, sq.int64(), sq, ro_q, ro_kv, 32, 32, 0.125, True)
            with self.assertRaises(ValueError):
                ca.varlen_forward(q_bf, k_bf, v_bf, sq, sq, ro_q, ro_kv[:2], 32, 32, 0.125, True)


    def test_public_api_separate_kv_lengths_without_kv_offsets(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 8, 2, 64
            scale = head_dim ** -0.5
            q_lens = [4, 6]
            kv_lens = [8, 12]
            q = jt.array(self.rs.randn(sum(q_lens), heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            k = jt.array(self.rs.randn(sum(kv_lens), kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            # Distinct per-sequence V values so wrong KV offsets immediately produce large errors.
            v_np = np.concatenate([
                np.full((kv_lens[0], kv_heads, head_dim), 0.25, dtype=np.float32),
                np.full((kv_lens[1], kv_heads, head_dim), 0.75, dtype=np.float32),
            ], axis=0)
            v = jt.array(v_np).cast("bfloat16")
            if not ca.varlen_supported(q, k, 2, max(q_lens), max(kv_lens), scale, False, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")
            sq, skv, cu_q, cu_kv, rq, rkv = self._make_meta(q_lens, kv_lens, heads, kv_heads, head_dim)
            ref = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v,
                seq_lens_q=sq, seq_lens_kv=skv,
                ragged_q=rq, ragged_kv=rkv,
                max_seqlen_q=max(q_lens), max_seqlen_kv=max(kv_lens),
                scale=scale, is_causal=False,
            ).float32().numpy()
            # Separate seq_lens_kv with cu_seqlens_q provided but cu_seqlens_kv/ragged_kv omitted:
            out_a = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v,
                seq_lens_q=sq, seq_lens_kv=skv,
                cu_seqlens_q=cu_q,
                max_seqlen_q=max(q_lens), max_seqlen_kv=max(kv_lens),
                scale=scale, is_causal=False,
            ).float32().numpy()
            np.testing.assert_array_equal(out_a, ref)
            # Only seq_lens_q and seq_lens_kv (no cu_seqlens_* or ragged_*):
            out_b = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v,
                seq_lens_q=sq, seq_lens_kv=skv,
                max_seqlen_q=max(q_lens), max_seqlen_kv=max(kv_lens),
                scale=scale, is_causal=False,
            ).float32().numpy()
            np.testing.assert_array_equal(out_b, ref)
            # Separate seq_lens_kv without max_seqlen_kv must fail explicitly:
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, seq_lens_q=sq, seq_lens_kv=skv,
                    max_seqlen_q=max(q_lens), scale=scale, is_causal=False,
                )
            # Non-int32 metadata must fail explicitly:
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu_q.int64(),
                    max_seqlen_q=max(q_lens), scale=scale, is_causal=True,
                )


    def test_varlen_underfilled_packed_batch_zeros_unused_tail(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 8, 2, 64
            scale = head_dim ** -0.5
            q_lens = [8, 12]
            total_allocated = 32  # 12 trailing unused token slots
            q = jt.array(self.rs.randn(total_allocated, heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            k = jt.array(self.rs.randn(total_allocated, kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            v = jt.array(self.rs.randn(total_allocated, kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            if not ca.varlen_supported(q, k, 2, 12, 12, scale, True, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")
            sq, _, _, _, rq, rkv = self._make_meta(q_lens, q_lens, heads, kv_heads, head_dim)
            out = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v,
                seq_lens_q=sq, seq_lens_kv=sq,
                ragged_q=rq, ragged_kv=rkv,
                max_seqlen_q=12, max_seqlen_kv=12,
                scale=scale, is_causal=True,
            ).float32().numpy()
            ref = self._ref_attention(q[:20], k[:20], v[:20], q_lens, q_lens, scale, True)
            self.assertLess(float(np.max(np.abs(out[:20] - ref))), 1.5e-2)
            np.testing.assert_array_equal(out[20:], np.zeros_like(out[20:]))


    def test_varlen_rejects_undersized_maxima_inconsistent_offsets_and_mixed_args(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 4, 4, 64
            scale = head_dim ** -0.5
            q = jt.ones((512, heads, head_dim), dtype="bfloat16")
            k = jt.ones((16, kv_heads, head_dim), dtype="bfloat16")
            v = jt.ones((16, kv_heads, head_dim), dtype="bfloat16")
            if not ca.varlen_supported(q, k, 1, 512, 16, scale, False, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")
            cu_q = jt.array(np.array([0, 512], dtype=np.int32))
            cu_kv = jt.array(np.array([0, 16], dtype=np.int32))
            # Undersized max_seqlen_q (16 < actual 512) must raise ValueError instead of silently truncating.
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v,
                    cu_seqlens_q=cu_q, cu_seqlens_kv=cu_kv,
                    max_seqlen_q=16, max_seqlen_kv=16,
                    scale=scale, is_causal=False,
                )
            # Out-of-bounds ragged_kv offset must raise ValueError.
            bad_ro_kv = jt.array(np.array([0, 32 * kv_heads * head_dim], dtype=np.int32))
            sq = jt.array(np.array([16], dtype=np.int32))
            ro_q = jt.array(np.array([0, 16 * heads * head_dim], dtype=np.int32))
            with self.assertRaises(ValueError):
                ca.varlen_forward(q[:16], k, v, sq, sq, ro_q, bad_ro_kv, 16, 16, scale, False)
            # Mixing legacy kv_lengths or q_lengths with native tensor metadata must raise ValueError.
            sq2 = jt.array(np.array([8, 8], dtype=np.int32))
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    q[:16], k, v,
                    seq_lens_q=sq2, kv_lengths=[8, 8],
                    max_seqlen_q=8, scale=scale, is_causal=False,
                )
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    q[:16], k, v,
                    q_lengths=[8, 8], seq_lens_kv=sq2,
                    max_seqlen_q=8, max_seqlen_kv=8, scale=scale, is_causal=False,
                )


    def test_public_api_gqa_padded_ragged_q_and_oversized_cu_seqlens_wraparound(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 8, 2, 64
            scale = head_dim ** -0.5
            # 1) GQA with padded ragged_q (tokens 0..3 = seq0, tokens 4..7 = padding, tokens 8..13 = seq1)
            #    and omitted ragged_kv: must derive KV offsets from ragged_q, not compact cumsum(seq_lens)!
            total_alloc = 16
            q = jt.array(self.rs.randn(total_alloc, heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            k = jt.array(self.rs.randn(total_alloc, kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            v_np = np.zeros((total_alloc, kv_heads, head_dim), dtype=np.float32)
            v_np[0:4] = 0.25
            v_np[4:8] = -9.0  # poison padding region
            v_np[8:14] = 0.75
            v = jt.array(v_np).cast("bfloat16")
            if not ca.varlen_supported(q, k, 2, 6, 6, scale, False, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")
            sq = jt.array(np.array([4, 6], dtype=np.int32))
            rq = jt.array(np.array([0, 8 * heads * head_dim, 14 * heads * head_dim], dtype=np.int32))
            rkv = jt.array(np.array([0, 8 * kv_heads * head_dim, 14 * kv_heads * head_dim], dtype=np.int32))
            ref = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq, seq_lens_kv=sq, ragged_q=rq, ragged_kv=rkv,
                max_seqlen_q=6, max_seqlen_kv=6, scale=scale, is_causal=False,
            ).float32().numpy()
            got = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq, ragged_q=rq,
                max_seqlen_q=6, scale=scale, is_causal=False,
            ).float32().numpy()
            np.testing.assert_array_equal(got, ref)
            self.assertAlmostEqual(float(got[0:4].mean()), 0.25, places=2)
            self.assertAlmostEqual(float(got[8:14].mean()), 0.75, places=2)

            # Same padded GQA check when cu_seqlens_q AND padded ragged_q are both supplied:
            cu_compact = jt.array(np.array([0, 4, 10], dtype=np.int32))
            got_cu = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, cu_seqlens_q=cu_compact, ragged_q=rq,
                max_seqlen_q=6, scale=scale, is_causal=False,
            ).float32().numpy()
            np.testing.assert_array_equal(got_cu, ref)
            self.assertAlmostEqual(float(got_cu[8:14].mean()), 0.75, places=2)

            # 2) Oversized cu_seqlens_q that would wrap int32 when multiplied by (h * d) must raise ValueError!
            wrap_tok = (1 << 32) // (heads * head_dim) + 4  # wraps to 4 * h * d in int32!
            bad_cu = jt.array(np.array([0, wrap_tok], dtype=np.int32))
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=bad_cu, max_seqlen_q=16, scale=scale, is_causal=False,
                )


    def test_external_metadata_mutation_revalidates_and_legacy_callable_rejects_native_args(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 4, 4, 64
            scale = head_dim ** -0.5
            q = jt.ones((12, heads, head_dim), dtype="bfloat16")
            k = jt.ones((12, kv_heads, head_dim), dtype="bfloat16")
            v = jt.ones((12, kv_heads, head_dim), dtype="bfloat16")
            if not ca.varlen_supported(q, k, 2, 6, 6, scale, False, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")
            sq = jt.array(np.array([4, 6], dtype=np.int32))
            rq = jt.array(np.array([0, 4 * heads * head_dim, 10 * heads * head_dim], dtype=np.int32))
            out = ca.varlen_forward(q, k, v, sq, sq, rq, rq, 6, 6, scale, False)
            jt.sync([out])
            # Mutate length via writable Var.data NumPy view after warm validation; must reject!
            sq.data[0] = 7
            with self.assertRaises(ValueError):
                ca.varlen_forward(q, k, v, sq, sq, rq, rq, 6, 6, scale, False)

            # Mutate ragged offset via writable Var.data NumPy view after warm validation; must reject!
            sq2 = jt.array(np.array([4, 6], dtype=np.int32))
            rq2 = jt.array(np.array([0, 4 * heads * head_dim, 10 * heads * head_dim], dtype=np.int32))
            out2 = ca.varlen_forward(q, k, v, sq2, sq2, rq2, rq2, 6, 6, scale, False)
            jt.sync([out2])
            rq2.data[2] = 20 * heads * head_dim
            with self.assertRaises(ValueError):
                ca.varlen_forward(q, k, v, sq2, sq2, rq2, rq2, 6, 6, scale, False)

            # Legacy varlen_func callable must reject native tensor metadata, scale, or is_causal=True.
            dense_q = jt.ones((2, 3, 2, 64), dtype="bfloat16")
            cu = jt.array(np.array([0, 1, 3], dtype=np.int32))
            rec = lambda *args: args[0]
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    dense_q, dense_q, dense_q, varlen_func=rec, cu_seqlens_q=cu, max_seqlen_q=2
                )
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    dense_q, dense_q, dense_q, varlen_func=rec, scale=0.25
                )
            with self.assertRaises(ValueError):
                jt.nn.varlen_scaled_dot_product_attention(
                    dense_q, dense_q, dense_q, varlen_func=rec, is_causal=True
                )


    def test_cuda_graph_replay_validates_dynamic_metadata_and_rejects_overflow(self):
        from jittor._runtime.step_capture import StepCapture
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 8, 2, 64
            scale = head_dim ** -0.5
            total_alloc = 16
            q = jt.array(self.rs.randn(total_alloc, heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            k = jt.array(self.rs.randn(total_alloc, kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            v = jt.array(self.rs.randn(total_alloc, kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            if not ca.varlen_supported(q, k, 2, 8, 8, scale, True, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")

            # 1) Public API with finished leaf inputs captures CUDA Graph and validates on every replay.
            def step_pub(q_in, k_in, v_in, cu_in, sq_in):
                return jt.nn.varlen_scaled_dot_product_attention(
                    q_in, k_in, v_in,
                    cu_seqlens_q=cu_in, seq_lens_q=sq_in,
                    max_seqlen_q=8, scale=scale, is_causal=True,
                )

            cap_pub = StepCapture(step_pub, record=True, _record_delay=0)
            cu_ok1 = jt.array(np.array([0, 4, 10], dtype=np.int32))
            sq_ok1 = jt.array(np.array([4, 6], dtype=np.int32))
            cu_ok2 = jt.array(np.array([0, 6, 14], dtype=np.int32))
            sq_ok2 = jt.array(np.array([6, 8], dtype=np.int32))
            jt.sync([q, k, v, cu_ok1, sq_ok1, cu_ok2, sq_ok2])

            out1 = cap_pub(q, k, v, cu_ok1, sq_ok1)  # Call 1 (eager)
            out2 = cap_pub(q, k, v, cu_ok1, sq_ok1)  # Call 2 (capture)
            _ = cap_pub(q, k, v, cu_ok1, sq_ok1)     # Call 3 (record CUDA Graph)
            before_launches = jt.core.graph_launch_count()
            out3 = cap_pub(q, k, v, cu_ok2, sq_ok2)  # Call 4 (CUDA Graph replay with valid new metadata)
            self.assertGreater(jt.core.graph_launch_count(), before_launches)
            ref2 = self._ref_attention(q[:14], k[:14], v[:14], [6, 8], [6, 8], scale, True)
            self.assertLess(float(np.max(np.abs(out3.float32().numpy()[:14] - ref2))), 1.5e-2)

            # Call 4: replay with segment-overflow seq_lens_q (sq[0]=7 > cu[1]-cu[0]=4) must raise ValueError
            # before launching CUDA Graph, leaving the CUDA context healthy for Call 5!
            sq_bad = jt.array(np.array([7, 6], dtype=np.int32))
            jt.sync([sq_bad])
            launches_before_bad = jt.core.graph_launch_count()
            with self.assertRaises(ValueError):
                cap_pub(q, k, v, cu_ok1, sq_bad)
            self.assertEqual(jt.core.graph_launch_count(), launches_before_bad)

            # Call 5: valid replay immediately after rejected replay still succeeds cleanly!
            out5 = cap_pub(q, k, v, cu_ok1, sq_ok1)
            np.testing.assert_array_equal(out5.float32().numpy(), out1.float32().numpy())

            # 2) Direct varlen_forward with derived (non-leaf) metadata refuses capture and rejects overflow cleanly.
            def step_dyn(q_in, k_in, v_in, sq_in, rq_in, rkv_in, delta_in):
                sq_dyn = (sq_in + delta_in).int32()
                return ca.varlen_forward(q_in, k_in, v_in, sq_dyn, sq_dyn, rq_in, rkv_in, 8, 8, scale, True)

            cap_dyn = StepCapture(step_dyn, record=True, _record_delay=0)
            rq_ok1 = jt.array(np.array([0, 4 * heads * head_dim, 10 * heads * head_dim], dtype=np.int32))
            rkv_ok1 = jt.array(np.array([0, 4 * kv_heads * head_dim, 10 * kv_heads * head_dim], dtype=np.int32))
            d0 = jt.array(np.array([0, 0], dtype=np.int32))
            d_bad = jt.array(np.array([3, 0], dtype=np.int32))
            jt.sync([rq_ok1, rkv_ok1, d0, d_bad])
            _ = cap_dyn(q, k, v, sq_ok1, rq_ok1, rkv_ok1, d0)  # Call 1 (eager)
            with self.assertRaises(ValueError):
                cap_dyn(q, k, v, sq_ok1, rq_ok1, rkv_ok1, d_bad)  # Call 2 (refused + validated before cuDNN!)
            # Subsequent valid call still runs cleanly!
            out_dyn_ok = cap_dyn(q, k, v, sq_ok1, rq_ok1, rkv_ok1, d0)
            np.testing.assert_array_equal(out_dyn_ok.float32().numpy(), out1.float32().numpy())


    def test_public_api_padded_gqa_object_identity_independence(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 8, 2, 64
            scale = head_dim ** -0.5
            total_alloc = 16
            q = jt.array(self.rs.randn(total_alloc, heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            k = jt.array(self.rs.randn(total_alloc, kv_heads, head_dim).astype("float32") * 0.2).cast("bfloat16")
            v_np = np.zeros((total_alloc, kv_heads, head_dim), dtype=np.float32)
            v_np[0:4] = 0.25
            v_np[4:8] = -9.0
            v_np[8:14] = 0.75
            v = jt.array(v_np).cast("bfloat16")
            if not ca.varlen_supported(q, k, 2, 6, 6, scale, False, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")
            sq = jt.array(np.array([4, 6], dtype=np.int32))
            sq_clone = sq.clone()
            rq = jt.array(np.array([0, 8 * heads * head_dim, 14 * heads * head_dim], dtype=np.int32))
            rkv = jt.array(np.array([0, 8 * kv_heads * head_dim, 14 * kv_heads * head_dim], dtype=np.int32))

            # Identical error for both `sq` and `sq.clone()` when ragged_q + seq_lens_kv are given without ragged_kv/cu_seqlens_kv
            for skv_arg in (sq, sq_clone):
                with self.assertRaises(ValueError):
                    jt.nn.varlen_scaled_dot_product_attention(
                        q, k, v, seq_lens_q=sq, seq_lens_kv=skv_arg, ragged_q=rq,
                        max_seqlen_q=6, max_seqlen_kv=6, scale=scale, is_causal=False,
                    )
                with self.assertRaises(ValueError):
                    jt.nn.varlen_scaled_dot_product_attention(
                        q, k, v, seq_lens_q=sq, seq_lens_kv=skv_arg, ragged_q=rq,
                        max_seqlen_q=6, scale=scale, is_causal=False,
                    )
            # Identical valid output for both `sq` and `sq.clone()` when ragged_kv is explicitly supplied
            out_same = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq, seq_lens_kv=sq, ragged_q=rq, ragged_kv=rkv,
                max_seqlen_q=6, max_seqlen_kv=6, scale=scale, is_causal=False,
            ).float32().numpy()
            out_cloned = jt.nn.varlen_scaled_dot_product_attention(
                q, k, v, seq_lens_q=sq, seq_lens_kv=sq_clone, ragged_q=rq, ragged_kv=rkv,
                max_seqlen_q=6, max_seqlen_kv=6, scale=scale, is_causal=False,
            ).float32().numpy()
            np.testing.assert_array_equal(out_same, out_cloned)


    def test_step_capture_blocks_inplace_reassigned_metadata_and_tracing_readback(self):
        from jittor._runtime.step_capture import StepCapture
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 8, 2, 64
            scale = head_dim ** -0.5
            q = jt.ones((16, heads, head_dim), dtype="bfloat16")
            k = jt.ones((16, kv_heads, head_dim), dtype="bfloat16")
            v = jt.ones((16, kv_heads, head_dim), dtype="bfloat16")
            if not ca.varlen_supported(q, k, 2, 8, 8, scale, True, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")
            cu = jt.array(np.array([0, 4, 8], dtype=np.int32))
            rq = jt.array(np.array([0, 4 * heads * head_dim, 8 * heads * head_dim], dtype=np.int32))
            rkv = jt.array(np.array([0, 4 * kv_heads * head_dim, 8 * kv_heads * head_dim], dtype=np.int32))
            jt.sync([q, k, v, cu, rq, rkv])

            # 1) Reassigning a state length tensor inside a captured step (assign/update) must refuse capture
            #    so replay cannot bypass validation with stale pre-update metadata.
            for mut in (lambda b, x: b.assign(x), lambda b, x: b.update(x)):
                buf = jt.array(np.array([4, 4], dtype=np.int32))
                sq_ok = jt.array(np.array([4, 4], dtype=np.int32))
                sq_bad = jt.array(np.array([5, 4], dtype=np.int32))
                jt.sync([buf, sq_ok, sq_bad])

                def make_step(b, fn_mut):
                    def step(q_in, k_in, v_in, cu_in, new_sq):
                        fn_mut(b, new_sq)
                        return jt.nn.varlen_scaled_dot_product_attention(
                            q_in, k_in, v_in, cu_seqlens_q=cu_in, seq_lens_q=b,
                            max_seqlen_q=8, scale=scale, is_causal=True,
                        )
                    return step

                cap = StepCapture(make_step(buf, mut), record=True, _record_delay=0)
                cap(q, k, v, cu, sq_ok)
                cap(q, k, v, cu, sq_ok)
                self.assertIsNotNone(cap._refused)
                self.assertFalse(bool(cap._cuda_graph))
                with self.assertRaises(ValueError):
                    cap(q, k, v, cu, sq_bad)

            # 2) Reading attention output during Call-2 tracing must NOT execute cuDNN before validation raises.
            sq_ok = jt.array(np.array([4, 4], dtype=np.int32))
            sq_bad = jt.array(np.array([5, 4], dtype=np.int32))
            jt.sync([sq_ok, sq_bad])
            read_flag = [False]

            def step_pub_read(q_in, k_in, v_in, cu_in, sq_in):
                out = jt.nn.varlen_scaled_dot_product_attention(
                    q_in, k_in, v_in, cu_seqlens_q=cu_in, seq_lens_q=sq_in,
                    max_seqlen_q=8, scale=scale, is_causal=True,
                )
                _ = float(out[4].float32().mean().item())
                read_flag[0] = True
                return out

            cap_r = StepCapture(step_pub_read, record=True, _record_delay=0)
            cap_r(q, k, v, cu, sq_ok)
            read_flag[0] = False
            with self.assertRaises(ValueError):
                cap_r(q, k, v, cu, sq_bad)
            self.assertFalse(read_flag[0])

            def step_direct_read(q_in, k_in, v_in, rq_in, rkv_in, sq_in):
                out = ca.varlen_forward(q_in, k_in, v_in, sq_in, sq_in, rq_in, rkv_in, 8, 8, scale, True)
                _ = float(out[4].float32().mean().item())
                read_flag[0] = True
                return out

            cap_dr = StepCapture(step_direct_read, record=True, _record_delay=0)
            cap_dr(q, k, v, rq, rkv, sq_ok)
            read_flag[0] = False
            with self.assertRaises(ValueError):
                cap_dr(q, k, v, rq, rkv, sq_bad)
            self.assertFalse(read_flag[0])


    def test_external_metadata_rebinding_invalidates_and_varlen_plus_linear_captures(self):
        from jittor._runtime.step_capture import StepCapture
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            heads, kv_heads, head_dim = 8, 2, 64
            scale = head_dim ** -0.5
            q = jt.ones((8, heads, head_dim), dtype="bfloat16")
            k = jt.ones((8, kv_heads, head_dim), dtype="bfloat16")
            v = jt.ones((8, kv_heads, head_dim), dtype="bfloat16")
            if not ca.varlen_supported(q, k, 2, 4, 4, scale, True, value=v):
                self.skipTest("cuDNN 9 varlen SDPA not supported on this CUDA/cuDNN stack")
            cu = jt.array(np.array([0, 4, 8], dtype=np.int32))
            jt.sync([q, k, v, cu])

            # P1.1: Rebinding a closed-over metadata holder via .assign() or .update() between
            # calls must invalidate the capture so replay never consumes stale storage.
            for mut_name, mut in (
                ("assign", lambda b, x: b.assign(x)),
                ("update", lambda b, x: b.update(x)),
            ):
                sq_holder = jt.array(np.array([4, 4], dtype=np.int32))
                sq_small = jt.array(np.array([2, 2], dtype=np.int32))
                jt.sync([sq_holder, sq_small])

                def make_step(holder):
                    def step(q_in, k_in, v_in, cu_in):
                        return jt.nn.varlen_scaled_dot_product_attention(
                            q_in, k_in, v_in, cu_seqlens_q=cu_in, seq_lens_q=holder,
                            max_seqlen_q=4, scale=scale, is_causal=True,
                        )
                    return step

                cap = StepCapture(make_step(sq_holder), record=True, _record_delay=0)
                cap(q, k, v, cu)
                cap(q, k, v, cu)
                cap(q, k, v, cu)
                self.assertTrue(bool(cap._cuda_graph))
                mut(sq_holder, sq_small)
                jt.sync([sq_holder])
                got = cap(q, k, v, cu).float32().numpy()
                ref = jt.nn.varlen_scaled_dot_product_attention(
                    q, k, v, cu_seqlens_q=cu, seq_lens_q=sq_small,
                    max_seqlen_q=4, scale=scale, is_causal=True,
                ).float32().numpy()
                np.testing.assert_array_equal(got, ref, err_msg=f"{mut_name} rebind produced stale output")

            # P1.2: Varlen attention feeding jt.nn.linear (o_proj pattern) must keep CUDA Graph
            # capture enabled despite internal leaf validation readbacks.
            sq = jt.array(np.array([4, 4], dtype=np.int32))
            w_o = jt.array((self.rs.randn(heads * head_dim, heads * head_dim) * 0.05).astype("float32")).cast("bfloat16")
            jt.sync([sq, w_o])

            def attn_plus_linear(q_in, k_in, v_in, cu_in, sq_in):
                attn_out = jt.nn.varlen_scaled_dot_product_attention(
                    q_in, k_in, v_in, cu_seqlens_q=cu_in, seq_lens_q=sq_in,
                    max_seqlen_q=4, scale=scale, is_causal=True,
                )
                return jt.nn.linear(attn_out.reshape((8, heads * head_dim)), w_o)

            eager_ref = attn_plus_linear(q, k, v, cu, sq).float32().numpy()
            cap_lin = StepCapture(attn_plus_linear, record=True, _record_delay=0)
            before_launches = jt.core.graph_launch_count()
            for _ in range(6):
                got_lin = cap_lin(q, k, v, cu, sq).float32().numpy()
            self.assertIsNone(cap_lin._refused)
            self.assertGreaterEqual(cap_lin.stats["replayed"], 3)
            self.assertGreaterEqual(cap_lin.stats["graph"], 2)
            self.assertGreater(jt.core.graph_launch_count(), before_launches)
            self.assertLess(float(np.max(np.abs(got_lin - eager_ref))), 1.5e-2)


if __name__ == "__main__":
    unittest.main()
