"""Native Jittor parity & regression tests for Batch D1 ACL eager ops & fusions."""

import math
import unittest

import numpy as np
import pytest
import jittor as jt
from jittor import nn
from jittor.backends.acl.kernels._soc import supports_bfloat16

pytestmark = pytest.mark.npu


@unittest.skipUnless(getattr(jt.compiler, "has_acl", False), "ACL backend required")
class TestAclBatchD1EagerOpsNative(unittest.TestCase):
    def setUp(self):
        self._saved_use_cuda = jt.flags.use_cuda
        self._saved_hf32 = getattr(jt.flags, "acl_allow_hf32", 0)
        jt.flags.use_cuda = 1
        if hasattr(jt.flags, "acl_allow_hf32"):
            jt.flags.acl_allow_hf32 = 0

    def tearDown(self):
        from jittor.backends.acl.kernels.ops import (
            concat_op as _acl_concat,
            index_op as _acl_index,
            stack_op as _acl_stack,
        )
        _acl_index._RANGE_PROGRAMS.clear()
        _acl_concat._SPLIT_WITH_SIZE_PROGRAMS.clear()
        _acl_stack._STACK_PROGRAMS.clear()
        jt.flags.use_cuda = self._saved_use_cuda
        if hasattr(jt.flags, "acl_allow_hf32"):
            jt.flags.acl_allow_hf32 = self._saved_hf32
        jt.gc()

    def test_d1_1_native_aclnn_mean_fwd_bwd_and_edge_cases(self):
        rng = np.random.default_rng(501)
        x_np = rng.standard_normal((4, 8, 16)).astype(np.float32)

        # Single-axis & multi-axis fwd + bwd
        for dims in (2, (1, 2), (0, 1, 2)):
            x = jt.array(x_np)
            y = x.mean(dims)
            gy = jt.grad(y.sum(), x)
            ref = x_np.mean(axis=dims)
            np.testing.assert_allclose(y.numpy(), ref, rtol=1e-5, atol=1e-5)
            denom = x_np.size // ref.size
            np.testing.assert_allclose(gy.numpy(), np.full_like(x_np, 1.0 / denom), rtol=1e-5, atol=1e-5)

        # Non-contiguous transposed input + fp16
        xt = jt.array(x_np).transpose(0, 2, 1)
        yt = xt.mean(-1)
        np.testing.assert_allclose(yt.numpy(), x_np.transpose(0, 2, 1).mean(axis=-1), rtol=1e-5, atol=1e-5)

        x16 = jt.array(x_np).cast("float16")
        y16 = x16.mean(-1)
        np.testing.assert_allclose(y16.cast("float32").numpy(), x_np.mean(axis=-1), rtol=1e-2, atol=1e-2)

    def test_d1_2_aclnn_stack_fast_and_descriptor_pool_safety(self):
        from jittor.backends.acl.kernels.ops import stack_op as _acl_stack
        from jittor.backends.acl.kernels.ops.stack_op import stack_acl_fast

        rng = np.random.default_rng(502)
        arrs = [rng.standard_normal((4, 8)).astype(np.float32) for _ in range(5)]
        with jt.no_grad():
            for dim in (0, 1, 2):
                vs = [jt.array(a) for a in arrs]
                out = stack_acl_fast(vs, dim)
                ref = np.stack(arrs, axis=dim)
                np.testing.assert_allclose(out.numpy(), ref, rtol=0, atol=0)
            # Zero-JIT no_grad path must handle arbitrary arity (incl. 33..65, 0D, empty, neg dim)
            # without per-(n, dim) compiled programs or ConcatOpRunner descriptor leaks.
            for n in (2, 7, 13, 16, 24, 32, 33, 64, 65):
                many = [rng.standard_normal((3, 5)).astype(np.float32) for _ in range(n)]
                out_n = stack_acl_fast([jt.array(a) for a in many], 0)
                np.testing.assert_allclose(out_n.numpy(), np.stack(many, axis=0), rtol=0, atol=0)
            out_neg = stack_acl_fast([jt.array(a) for a in arrs], -1)
            np.testing.assert_allclose(out_neg.numpy(), np.stack(arrs, axis=-1), rtol=0, atol=0)
            scalars = [jt.array(np.float32(i + 0.5)) for i in range(6)]
            np.testing.assert_allclose(
                stack_acl_fast(scalars, 0).numpy(),
                np.array([i + 0.5 for i in range(6)], dtype=np.float32),
                rtol=0, atol=0,
            )
            empties = [jt.empty((0, 4), dtype="float32") for _ in range(4)]
            self.assertEqual(tuple(stack_acl_fast(empties, 1).shape), (0, 4, 4))
            self.assertEqual(len(_acl_stack._STACK_PROGRAMS), 0)
            with self.assertRaises(ValueError):
                stack_acl_fast([jt.zeros((2, 3), dtype="float32"), jt.zeros((2, 3), dtype="int32")], 0)

            # torch.stack compat path across eager (2..64), mapped (65), 0D, out=, and grad
            import torch
            for n in (2, 32, 33, 64, 65):
                ts = [torch.tensor(rng.standard_normal((2, 4)).astype(np.float32), device="cuda") for _ in range(n)]
                jt.sync(ts)
                st = torch.stack(ts, dim=1)
                ref = np.stack([t.numpy() for t in ts], axis=1)
                np.testing.assert_allclose(st.numpy(), ref, rtol=0, atol=0)
            out_buf = torch.empty((2, 4, 4), dtype=torch.float32, device="cuda")
            ts4 = [torch.tensor(rng.standard_normal((2, 4)).astype(np.float32), device="cuda") for _ in range(4)]
            jt.sync(ts4)
            torch.stack(ts4, dim=1, out=out_buf)
            np.testing.assert_allclose(out_buf.numpy(), np.stack([t.numpy() for t in ts4], axis=1), rtol=0, atol=0)
            ts0d = [torch.tensor(float(i), device="cuda") for i in range(5)]
            jt.sync(ts0d)
            np.testing.assert_allclose(torch.stack(ts0d, dim=0).numpy(), np.arange(5, dtype=np.float32), rtol=0, atol=0)
            # Subsequent unary/binary ops must not hit poisoned recycled descriptors.
            z = jt.zeros((4, 8), dtype="float32")
            self.assertEqual(float(jt.abs(z).max().item()), 0.0)

        # Grad mode preserves differentiability via public stack API (torch.stack & jt.stack)
        import torch
        g_in = [jt.array(a).start_grad() for a in arrs[:3]]
        g_out = jt.stack(g_in, dim=0)
        grads = jt.grad(g_out.sum(), g_in)
        for g in grads:
            np.testing.assert_allclose(g.numpy(), np.ones((4, 8), dtype=np.float32), rtol=0, atol=0)
        tg_in = [torch.tensor(a, device="cuda", requires_grad=True) for a in arrs[:3]]
        tg_out = torch.stack(tg_in, dim=1)
        tg_out.sum().backward()
        for t in tg_in:
            np.testing.assert_allclose(t.grad.numpy(), np.ones((4, 8), dtype=np.float32), rtol=0, atol=0)

    def test_d1_3_cross_boundary_scalar_fold_and_ieee754_identity_elision(self):
        with jt.no_grad():
            edge_np = np.array([-0.0, 0.0, np.nan, np.inf, -np.inf, 3.5, -2.25], dtype=np.float32)
            x = jt.array(edge_np)
            # Multiply / divide by 1.0 preserves -0.0, NaN, +/-Inf bit-for-bit.
            for y in (x * 1.0, x / 1.0):
                arr = y.numpy()
                self.assertTrue(bool(np.signbit(arr[0])))
                self.assertFalse(bool(np.signbit(arr[1])))
                self.assertTrue(bool(np.isnan(arr[2])))
                self.assertTrue(bool(np.isposinf(arr[3])))
                self.assertTrue(bool(np.isneginf(arr[4])))
                self.assertEqual(float(arr[5]), 3.5)
                self.assertEqual(float(arr[6]), -2.25)

            # x + 0.0 MUST NOT elide -0.0 (IEEE-754: -0.0 + 0.0 == +0.0)
            add0 = (x + 0.0).numpy()
            self.assertFalse(bool(np.signbit(add0[0])))

            # Integer identity elision (+/- 0, * 1)
            iv_np = np.array([-5, 0, 7, 10000000000], dtype=np.int64)
            iv = jt.array(iv_np, dtype="int64")
            np.testing.assert_array_equal((iv * jt.array(1, dtype="int64")).numpy(), iv_np)
            np.testing.assert_array_equal((iv + jt.array(0, dtype="int64")).numpy(), iv_np)
            np.testing.assert_array_equal((iv - jt.array(0, dtype="int64")).numpy(), iv_np)

            # Cross-boundary scalar fold (shared external scalar reused across two ops)
            s = jt.array(np.float32(2.5))
            a = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
            b = jt.array(np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float32))
            jt.sync([s, a, b])
            r1 = a * s
            r2 = b + s
            np.testing.assert_allclose(r1.numpy(), np.array([2.5, 5.0, 7.5, 10.0], dtype=np.float32), atol=1e-6)
            np.testing.assert_allclose(r2.numpy(), np.array([6.5, 5.5, 4.5, 3.5], dtype=np.float32), atol=1e-6)

    def test_d1_4_getitem_stop_grad_view_and_cached_range_split_rope(self):
        from jittor.backends.acl.kernels.neural import neox_rope_acl
        from jittor.backends.acl.kernels.ops.concat_op import SplitWithSizeACL
        from jittor.backends.acl.kernels.ops.index_op import IndexACL

        # Non-differentiable tensor sliced inside grad mode, then consumed by trainable op
        x_stop = jt.array(np.arange(24, dtype=np.float32).reshape(4, 6)).stop_grad()
        w = jt.array(np.ones((4, 3), dtype=np.float32))
        y = (x_stop[:, :3] * w).sum()
        gw = jt.grad(y, w)
        np.testing.assert_allclose(gw.numpy(), np.arange(24, dtype=np.float32).reshape(4, 6)[:, :3], atol=1e-6)

        # Cached Range & SplitWithSize
        with jt.no_grad():
            r1 = IndexACL()([16], dim=0, dtype="int64")
            r2 = IndexACL()([16], dim=0, dtype="int64")
            np.testing.assert_array_equal(r1.numpy(), np.arange(16, dtype=np.int64))
            np.testing.assert_array_equal(r2.numpy(), np.arange(16, dtype=np.int64))

            src = jt.array(np.arange(48, dtype=np.float32).reshape(4, 12))
            s1 = SplitWithSizeACL()(src, [3, 4, 5], dim=1)
            s2 = SplitWithSizeACL()(src, [3, 4, 5], dim=1)
            self.assertEqual([tuple(t.shape) for t in s1], [(4, 3), (4, 4), (4, 5)])
            np.testing.assert_allclose(s2[1].numpy(), src.numpy()[:, 3:7], atol=0)

            # RoPE batch=1 direct in no_grad (bf16 if supported else fp16)
            dt = "bfloat16" if supports_bfloat16() else "float16"
            rng = np.random.default_rng(504)
            xq = jt.array(rng.standard_normal((4, 8, 32, 64)).astype(np.float32)).cast(dt)
            cos = jt.array(rng.standard_normal((1, 1, 32, 64)).astype(np.float32)).cast(dt).stop_grad()
            sin = jt.array(rng.standard_normal((1, 1, 32, 64)).astype(np.float32)).cast(dt).stop_grad()
            y_direct = neox_rope_acl(xq, cos, sin)
            cos4 = cos.broadcast((4, 1, 32, 64)).contiguous().stop_grad()
            sin4 = sin.broadcast((4, 1, 32, 64)).contiguous().stop_grad()
            y_exp = neox_rope_acl(xq, cos4, sin4)
            np.testing.assert_allclose(
                y_direct.cast("float32").numpy(),
                y_exp.cast("float32").numpy(),
                rtol=0,
                atol=0,
            )

    def test_d1_5_algebraic_silu_tanh_gelu_and_noncontig_linear_bias(self):
        rng = np.random.default_rng(505)
        x_np = rng.standard_normal((4, 16, 32)).astype(np.float32)
        y_np = rng.standard_normal((4, 16, 32)).astype(np.float32)
        z_np = rng.standard_normal((4, 16, 32)).astype(np.float32)

        # Standalone SiLU + intra-FusedOp SiLU (x*sigmoid(x) + y*tanh(z)) + backward
        x = jt.array(x_np)
        silu = x * jt.sigmoid(x)
        gsilu = jt.grad(silu.sum(), x)
        sig_np = 1.0 / (1.0 + np.exp(-x_np))
        ref_silu = x_np * sig_np
        ref_gsilu = sig_np * (1.0 + x_np * (1.0 - sig_np))
        np.testing.assert_allclose(silu.numpy(), ref_silu, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gsilu.numpy(), ref_gsilu, rtol=1e-4, atol=1e-4)

        with jt.no_grad():
            x2 = jt.array(x_np)
            y2 = jt.array(y_np)
            z2 = jt.array(z_np)
            chain = x2 * jt.sigmoid(x2) + y2 * jt.tanh(z2)
            np.testing.assert_allclose(chain.numpy(), ref_silu + y_np * np.tanh(z_np), rtol=1e-5, atol=1e-5)

            # Tanh-approx GELU (both x*x*x and pow(x, 3.0) forms)
            k = math.sqrt(2.0 / math.pi)
            g_mul = 0.5 * x2 * (1.0 + jt.tanh(k * (x2 + 0.044715 * (x2 * x2 * x2))))
            g_pow = 0.5 * x2 * (1.0 + jt.tanh(k * (x2 + 0.044715 * jt.pow(x2, 3.0))))
            ref_gelu = 0.5 * x_np * (1.0 + np.tanh(k * (x_np + 0.044715 * (x_np ** 3))))
            np.testing.assert_allclose(g_mul.numpy(), ref_gelu, rtol=2e-5, atol=2e-5)
            np.testing.assert_allclose(g_pow.numpy(), ref_gelu, rtol=2e-5, atol=2e-5)

        # Non-contiguous 3-D linear with fused bias (e.g. after transpose(1, 2))
        w_np = rng.standard_normal((24, 16)).astype(np.float32)
        b_np = rng.standard_normal((24,)).astype(np.float32)
        x_nc = jt.array(x_np).transpose(0, 2, 1)  # (4, 32, 16), non-contiguous
        w_v = jt.array(w_np)
        b_v = jt.array(b_np)
        out_lin = nn.linear(x_nc, w_v, b_v)
        ref_lin = x_np.transpose(0, 2, 1) @ w_np.T + b_np
        np.testing.assert_allclose(out_lin.numpy(), ref_lin, rtol=1e-4, atol=1e-4)

    def test_d1_6_gdn_mixed_forward_parity_and_validation(self):
        if not supports_bfloat16():
            self.skipTest("bfloat16 required for GDN kernels")
        import jittor.kernels as jtk

        rng = np.random.default_rng(506)
        hk, hv, hd = 2, 4, 128
        qkv_dim = (2 * hk + hv) * hd
        qkvz_dim = qkv_dim + hv * hd
        n_dec = 3
        pf_lens = [0, 5, 70]
        t_pf = sum(pf_lens)
        t_tot = n_dec + t_pf
        cu = [0]
        for l in pf_lens:
            cu.append(cu[-1] + l)
        num_slots = 8
        dec_slots = [0, 2, -1]
        pf_slots = [0, 3, 4]  # slot 0 reused from decode with L==0 (must NOT clobber conv/ssm!)
        pf_init = [0, 0, 1]

        qkvz = jt.array(rng.standard_normal((t_tot, qkvz_dim)).astype(np.float32) * 0.1).cast("bfloat16")
        ba = jt.array(rng.standard_normal((t_tot, 2 * hv)).astype(np.float32) * 0.1).cast("bfloat16")
        conv_w = jt.array(rng.standard_normal((4, qkv_dim)).astype(np.float32) * 0.1).cast("bfloat16")
        a_log = jt.array(rng.uniform(-2.0, -0.5, size=(hv,)).astype(np.float32))
        dt_bias = jt.array(rng.standard_normal((hv,)).astype(np.float32) * 0.1).cast("bfloat16")
        norm_w = jt.array(rng.standard_normal((hd,)).astype(np.float32) * 0.1).cast("bfloat16")
        cs_init = rng.standard_normal((num_slots, 3, qkv_dim)).astype(np.float32) * 0.1
        ss_init = rng.standard_normal((num_slots, hv, hd, hd)).astype(np.float32) * 0.05
        dec_idx_v = jt.array(np.asarray(dec_slots, dtype=np.int32))

        with jt.no_grad():
            cs_seq = jt.array(cs_init).cast("bfloat16").contiguous()
            ss_seq = jt.array(ss_init).contiguous()
            cs_mix = jt.array(cs_init).cast("bfloat16").contiguous()
            ss_mix = jt.array(ss_init).contiguous()
            jt.sync([qkvz, ba, conv_w, a_log, dt_bias, norm_w, cs_seq, ss_seq, cs_mix, ss_mix, dec_idx_v])

            o_d = jtk.acl_gdn_decode_fused(
                qkvz[:n_dec].contiguous(), ba[:n_dec].contiguous(),
                cs_seq, conv_w, a_log, dt_bias, norm_w, ss_seq, dec_idx_v, hk, hv,
            )
            plan = jtk.acl_gdn_build_prefill_plan(cu, pf_slots, pf_init)
            o_p = jtk.acl_gdn_prefill_chunked(
                qkvz[n_dec:].contiguous(), ba[n_dec:].contiguous(),
                cs_seq, conv_w, a_log, dt_bias, norm_w, ss_seq,
                None, None, None, hk, hv, plan=plan,
            )
            o_ref = jt.concat([o_d, o_p], dim=0)

            o_mix = jtk.acl_gdn_mixed_forward(
                qkvz, ba, cs_mix, conv_w, a_log, dt_bias, norm_w, ss_mix,
                n_dec, dec_idx_v, None, None, None, hk, hv,
                plan=plan, decode_state_idx_list=dec_slots,
            )
            jt.sync([o_ref, o_mix, cs_seq, ss_seq, cs_mix, ss_mix])
            np.testing.assert_allclose(o_mix.cast("float32").numpy(), o_ref.cast("float32").numpy(), rtol=0, atol=0)
            np.testing.assert_allclose(cs_mix.cast("float32").numpy(), cs_seq.cast("float32").numpy(), rtol=0, atol=0)
            np.testing.assert_allclose(ss_mix.numpy(), ss_seq.numpy(), rtol=0, atol=0)
            # Empty L==0 prefill on slot 0 must preserve decode-updated conv_state (not zero it!)
            self.assertGreater(float(np.abs(cs_mix[0].cast("float32").numpy()).max()), 0.0)

            # Tampered external GdnPrefillPlan must be rejected via canonical rebuild
            forged = jtk.GdnPrefillPlan(tuple(plan), max_slot=0, total_tokens=1, num_seqs=1)
            with self.assertRaises(ValueError):
                jtk.acl_gdn_mixed_forward(
                    qkvz[:n_dec + 1].contiguous(), ba[:n_dec + 1].contiguous(),
                    cs_mix, conv_w, a_log, dt_bias, norm_w, ss_mix,
                    n_dec, dec_idx_v, None, None, None, hk, hv, plan=forged,
                )
            with self.assertRaises(AttributeError):
                plan.total_tokens = 1

            # Duplicate valid decode slot must be rejected; duplicate negative padding is allowed
            with self.assertRaises(ValueError):
                jtk.acl_gdn_mixed_forward(
                    qkvz, ba, cs_mix, conv_w, a_log, dt_bias, norm_w, ss_mix,
                    n_dec, dec_idx_v, None, None, None, hk, hv,
                    plan=plan, decode_state_idx_list=[1, 1, -1],
                )
            # Mismatched conv_state / ssm_state slot counts must be rejected
            with self.assertRaises(ValueError):
                jtk.acl_gdn_mixed_forward(
                    qkvz, ba, cs_mix[:4].contiguous(), conv_w, a_log, dt_bias, norm_w, ss_mix,
                    n_dec, dec_idx_v, None, None, None, hk, hv, plan=plan,
                )

    def test_e1_gdn_grouped_prep_v7_parity_against_decode(self):
        """Verify grouped-H_k + ping-pong TQue prep_v2 matches step-by-step decode tightly."""
        if not supports_bfloat16():
            self.skipTest("bfloat16 required for GDN kernels")
        import jittor.kernels as jtk

        rng = np.random.default_rng(601)
        # Cover rep=1, rep=2 (Qwen4), rep=3 (27B), rep=5 (n_rblk=2), and H_v > 64 fallback table.
        cases = (
            (4, 4, [65]),
            (4, 8, [67]),
            (8, 24, [5, 70]),
            (2, 10, [66]),
            (33, 66, [5]),
        )
        for hk, hv, pf_lens in cases:
            hd = 128
            qkv_dim = (2 * hk + hv) * hd
            qkvz_dim = qkv_dim + hv * hd
            t_pf = sum(pf_lens)
            cu = [0]
            for l in pf_lens:
                cu.append(cu[-1] + l)
            num_slots = 4
            slots = list(range(len(pf_lens)))
            inits = [1 if i % 2 == 0 else 0 for i in range(len(pf_lens))]

            qkvz = jt.array(rng.standard_normal((t_pf, qkvz_dim)).astype(np.float32) * 0.08).cast("bfloat16")
            ba = jt.array(rng.standard_normal((t_pf, 2 * hv)).astype(np.float32) * 0.1).cast("bfloat16")
            conv_w = jt.array(rng.standard_normal((4, qkv_dim)).astype(np.float32) * 0.1).cast("bfloat16")
            a_log = jt.array(rng.uniform(-2.0, -0.5, size=(hv,)).astype(np.float32))
            dt_bias = jt.array(rng.standard_normal((hv,)).astype(np.float32) * 0.1).cast("bfloat16")
            norm_w = jt.array(rng.standard_normal((hd,)).astype(np.float32) * 0.1).cast("bfloat16")
            cs_init = rng.standard_normal((num_slots, 3, qkv_dim)).astype(np.float32) * 0.1
            ss_init = rng.standard_normal((num_slots, hv, hd, hd)).astype(np.float32) * 0.05

            with jt.no_grad():
                # 1. Chunked prefill via grouped-H_k prep_v2
                cs_pf = jt.array(cs_init).cast("bfloat16").contiguous()
                ss_pf = jt.array(ss_init).contiguous()
                plan = jtk.acl_gdn_build_prefill_plan(cu, slots, inits)
                o_pf = jtk.acl_gdn_prefill_chunked(
                    qkvz, ba, cs_pf, conv_w, a_log, dt_bias, norm_w, ss_pf,
                    None, None, None, hk, hv, plan=plan,
                )
                jt.sync([o_pf, cs_pf, ss_pf])

                # 2. Token-by-token reference via fused decode kernel
                cs_ref = jt.array(cs_init).cast("bfloat16").contiguous()
                ss_ref = jt.array(ss_init).contiguous()
                ref_outs = []
                for seq_i, seq_len in enumerate(pf_lens):
                    slot = slots[seq_i]
                    if inits[seq_i] == 0:
                        cs_ref[slot] = jt.zeros((3, qkv_dim), dtype="bfloat16")
                        ss_ref[slot] = jt.zeros((hv, hd, hd), dtype="float32")
                    s_idx = jt.array([slot], dtype="int32")
                    for tok in range(cu[seq_i], cu[seq_i + 1]):
                        od = jtk.acl_gdn_decode_fused(
                            qkvz[tok : tok + 1].contiguous(),
                            ba[tok : tok + 1].contiguous(),
                            cs_ref, conv_w, a_log, dt_bias, norm_w, ss_ref, s_idx, hk, hv,
                        )
                        ref_outs.append(od)
                o_ref = jt.concat(ref_outs, dim=0)
                jt.sync([o_ref, cs_ref, ss_ref])

                np.testing.assert_allclose(o_pf.cast("float32").numpy(), o_ref.cast("float32").numpy(), rtol=3e-2, atol=1e-3)
                np.testing.assert_allclose(ss_pf.numpy(), ss_ref.numpy(), rtol=3e-2, atol=1e-3)
                np.testing.assert_allclose(cs_pf.cast("float32").numpy(), cs_ref.cast("float32").numpy(), rtol=0, atol=0)

    def test_e2_fused_add_gemma_rmsnorm_bf16_parity(self):
        if not supports_bfloat16():
            self.skipTest("bfloat16 required for fused AddGemmaRmsNorm")
        import os
        import jittor.kernels as jtk
        from jittor.backends.acl.kernels.ops import norms_op as _norms

        rng = np.random.default_rng(602)
        saved = os.environ.get("JT_ACL_FUSED_ADD_GEMMA_NORM")
        try:
            with jt.no_grad():
                # Cover depth-2 (D<=5120) and depth-1 (5120<D<=8192) with >40 rows so
                # every AIV core executes multi-row reuse; plus 1-row decode and 3D shape.
                for shape in ((1, 256), (81, 16), (17, 2048), (128, 5120), (81, 5136), (81, 8192), (2, 8, 256)):
                    d = shape[-1]
                    x_bf = jt.array(rng.standard_normal(shape).astype(np.float32)).cast("bfloat16")
                    r_bf = jt.array(rng.standard_normal(shape).astype(np.float32)).cast("bfloat16")
                    w_bf = jt.array(rng.standard_normal((d,)).astype(np.float32) * 0.2).cast("bfloat16")
                    jt.sync([x_bf, r_bf, w_bf])

                    # Strict mode asserts the AscendC fused kernel actually executed (never fell back).
                    os.environ["JT_ACL_FUSED_ADD_GEMMA_NORM"] = "strict"
                    self.assertTrue(_norms._can_use_fused_add_gemma_bf16(x_bf, r_bf, w_bf))
                    y_fused, xr_fused = jtk.acl_gemma_rms_norm(x_bf, w_bf, eps=1e-6, residual=r_bf)

                    os.environ["JT_ACL_FUSED_ADD_GEMMA_NORM"] = "0"
                    self.assertFalse(_norms._can_use_fused_add_gemma_bf16(x_bf, r_bf, w_bf))
                    y_ref, xr_ref = jtk.acl_gemma_rms_norm(x_bf, w_bf, eps=1e-6, residual=r_bf)
                    jt.sync([y_ref, xr_ref, y_fused, xr_fused])

                    # Residual sum matches aclnnAdd bit-for-bit; normalized output within 1-2 BF16 ULP.
                    np.testing.assert_allclose(
                        xr_fused.cast("float32").numpy(),
                        xr_ref.cast("float32").numpy(),
                        rtol=0, atol=0,
                    )
                    np.testing.assert_allclose(
                        y_fused.cast("float32").numpy(),
                        y_ref.cast("float32").numpy(),
                        rtol=2e-2, atol=2e-2,
                    )

                # Zero & FLT32_MAX inputs + unaligned BF16 view (strict fails, default falls back to aclnn)
                os.environ["JT_ACL_FUSED_ADD_GEMMA_NORM"] = "strict"
                z_bf = jt.zeros((4, 64), dtype="bfloat16")
                w64 = jt.zeros((64,), dtype="bfloat16")
                flt32_max = float(np.finfo(np.float32).max)
                for ok_eps in (0.0, 1e-6, flt32_max):
                    yz, xrz = jtk.acl_gemma_rms_norm(z_bf, w64, eps=ok_eps, residual=z_bf)
                    jt.sync([yz, xrz])
                    np.testing.assert_allclose(xrz.cast("float32").numpy(), np.zeros((4, 64), dtype=np.float32), atol=0)
                    if ok_eps > 0.0:
                        np.testing.assert_allclose(yz.cast("float32").numpy(), np.zeros((4, 64), dtype=np.float32), atol=0)

                flat_x = jt.array(rng.standard_normal((4 * 64 + 1,)).astype(np.float32)).cast("bfloat16")
                flat_r = jt.array(rng.standard_normal((4 * 64 + 1,)).astype(np.float32)).cast("bfloat16")
                jt.sync([flat_x, flat_r])
                xu = flat_x[1:].reshape((4, 64))
                ru = flat_r[1:].reshape((4, 64))
                os.environ["JT_ACL_FUSED_ADD_GEMMA_NORM"] = "strict"
                with self.assertRaises(RuntimeError):
                    yu_bad, _ = jtk.acl_gemma_rms_norm(xu, w64, eps=1e-6, residual=ru)
                    jt.sync([yu_bad])
                os.environ["JT_ACL_FUSED_ADD_GEMMA_NORM"] = "1"
                yu_f, xru_f = jtk.acl_gemma_rms_norm(xu, w64, eps=1e-6, residual=ru)
                os.environ["JT_ACL_FUSED_ADD_GEMMA_NORM"] = "0"
                yu_r, xru_r = jtk.acl_gemma_rms_norm(xu, w64, eps=1e-6, residual=ru)
                jt.sync([yu_f, xru_f, yu_r, xru_r])
                np.testing.assert_allclose(xru_f.cast("float32").numpy(), xru_r.cast("float32").numpy(), rtol=0, atol=0)
                np.testing.assert_allclose(yu_f.cast("float32").numpy(), yu_r.cast("float32").numpy(), rtol=2e-2, atol=2e-2)

                # Invalid eps (NaN / Inf / negative / > FLT_MAX) rejected under both fused and aclnn modes
                above_flt32 = float(np.nextafter(np.float64(flt32_max), np.float64(np.inf)))
                for mode in ("1", "0"):
                    os.environ["JT_ACL_FUSED_ADD_GEMMA_NORM"] = mode
                    for bad_eps in (float("nan"), float("inf"), -1e-6, above_flt32):
                        with self.assertRaises(ValueError):
                            jtk.acl_gemma_rms_norm(z_bf, w64, eps=bad_eps, residual=z_bf)
        finally:
            if saved is None:
                os.environ.pop("JT_ACL_FUSED_ADD_GEMMA_NORM", None)
            else:
                os.environ["JT_ACL_FUSED_ADD_GEMMA_NORM"] = saved
