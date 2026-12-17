"""Batch C2 ACL parity & regression tests (DDP bucketing, direct BN stats,
multi-optimizer zero_grad, FlashAttention dropout_p > 0, ACL scalar folding,
and unmaterialized in-place add/sub + scalar torch.tensor).
"""
import unittest

import numpy as np
import jittor as jt
import jittor.compiler as compiler


def _c2_skip_without_acl():
    if not compiler.has_acl:
        raise unittest.SkipTest("ACL backend unavailable")
    jt.flags.use_acl = 1


class TestAclBatchC2TrainScalar(unittest.TestCase):
    def setUp(self):
        _c2_skip_without_acl()
        import torch
        self.torch = torch

    def test_c2_1_raw_var_hccl_bucketing_many_tensors(self):
        from jittor.compat.torch.installers.tensor.distributed import (
            _ddp_all_reduce_hccl_bucketed,
        )
        from jittor.compat.torch.installers import tensor as tensor_owner

        torch = self.torch
        calls = []

        class _FakeHccl:
            def hccl_all_reduce(self, flat, op):
                calls.append((tuple(flat.shape), str(flat.dtype), op))
                return flat * 2.0

        grads = []
        expected = []
        for idx in range(96):
            shape = (4, 8) if idx % 3 == 0 else (16,)
            g = torch.randn(shape, device="npu", dtype=torch.float32)
            if idx % 7 == 0 and g.ndim == 2:
                # Non-contiguous gradient view
                g = g.transpose(0, 1)
            expected.append(g.numpy().copy())
            grads.append((idx, g, {}))
        # Include an empty grad to verify skip handling
        grads.append((96, torch.empty((0,), device="npu", dtype=torch.float32), {}))

        _ddp_all_reduce_hccl_bucketed(tensor_owner, grads, _FakeHccl(), world_size=2)
        jt.sync_all(True)
        # All 96 float32 grads (<128MB, <=256 tensors) pack into 1 single HCCL bucket!
        self.assertEqual(len(calls), 1)
        self.assertIn("float32", calls[0][1])
        for idx in range(96):
            np.testing.assert_allclose(grads[idx][1].numpy(), expected[idx], rtol=1e-5, atol=1e-5)

    def test_c2_2_batchnorm_direct_inplace_running_stats_multistep_and_eval(self):
        torch = self.torch
        for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2), (torch.float16, 1e-2)):
            bn = torch.nn.BatchNorm2d(16, eps=1e-5, momentum=0.1).to("npu")
            # Reference running stats initialized identically
            rm_ref = np.zeros((16,), dtype=np.float32)
            rv_ref = np.ones((16,), dtype=np.float32)
            w_np = bn.weight.detach().float().numpy().copy()
            b_np = bn.bias.detach().float().numpy().copy()

            for step in range(3):
                x_np = np.random.RandomState(10 + step).randn(4, 16, 6, 6).astype(np.float32)
                x = torch.tensor(x_np, device="npu", dtype=dtype, requires_grad=True)
                y = bn(x)
                # Read running_mean BEFORE syncing y on step 2 to verify graph ordering!
                if step == 2:
                    rm_early = bn.running_mean.float().numpy().copy()
                dy = torch.randn_like(y)
                y.backward(dy)
                jt.sync_all(True)

                x_in = x.detach().float().numpy()
                mean_ref = x_in.mean(axis=(0, 2, 3))
                var_biased = x_in.var(axis=(0, 2, 3), ddof=0)
                var_unbiased = x_in.var(axis=(0, 2, 3), ddof=1)
                rm_ref = 0.9 * rm_ref + 0.1 * mean_ref
                rv_ref = 0.9 * rv_ref + 0.1 * var_unbiased
                y_ref = ((x_in - mean_ref[None, :, None, None]) / np.sqrt(var_biased[None, :, None, None] + 1e-5)) * w_np[None, :, None, None] + b_np[None, :, None, None]

                np.testing.assert_allclose(y.detach().float().numpy(), y_ref, rtol=atol, atol=atol)
                np.testing.assert_allclose(bn.running_mean.float().numpy(), rm_ref, rtol=atol, atol=atol)
                np.testing.assert_allclose(bn.running_var.float().numpy(), rv_ref, rtol=atol, atol=atol)
                if step == 2:
                    np.testing.assert_allclose(rm_early, rm_ref, rtol=atol, atol=atol)
                self.assertIsNotNone(x.grad)
                self.assertIsNotNone(bn.weight.grad)
                self.assertIsNotNone(bn.bias.grad)
                self.assertTrue(np.all(np.isfinite(x.grad.float().numpy())))
                bn.zero_grad(set_to_none=True)

            # Eval transition must see updated running stats (no stale _EVAL_COEFFICIENTS)
            bn.eval()
            with torch.no_grad():
                x_eval = torch.randn(2, 16, 4, 4, device="npu", dtype=dtype)
                y_eval = bn(x_eval)
                jt.sync_all(True)
                xe_np = x_eval.float().numpy()
                ye_ref = ((xe_np - rm_ref[None, :, None, None]) / np.sqrt(rv_ref[None, :, None, None] + 1e-5)) * w_np[None, :, None, None] + b_np[None, :, None, None]
                np.testing.assert_allclose(y_eval.float().numpy(), ye_ref, rtol=atol, atol=atol)

    def test_c2_2_batchnorm_grad_parity_vs_reference(self):
        torch = self.torch
        torch.manual_seed(42)
        x0 = torch.randn(4, 12, 8, 8, device="npu", dtype=torch.float32)
        w0 = torch.randn(12, device="npu", dtype=torch.float32)
        b0 = torch.randn(12, device="npu", dtype=torch.float32)
        dy = torch.randn(4, 12, 8, 8, device="npu", dtype=torch.float32)

        # Direct ACL in-place path (contiguous running_mean/running_var)
        x1 = x0.clone().detach().requires_grad_(True)
        w1 = w0.clone().detach().requires_grad_(True)
        b1 = b0.clone().detach().requires_grad_(True)
        rm1 = torch.zeros(12, device="npu")
        rv1 = torch.ones(12, device="npu")
        y1 = torch.nn.functional.batch_norm(x1, rm1, rv1, w1, b1, training=True, momentum=0.1, eps=1e-5)
        y1.backward(dy)

        # Reference via running_mean=None (no running stats -> fallback statistics path)
        x2 = x0.clone().detach().requires_grad_(True)
        w2 = w0.clone().detach().requires_grad_(True)
        b2 = b0.clone().detach().requires_grad_(True)
        y2 = torch.nn.functional.batch_norm(x2, None, None, w2, b2, training=True, momentum=0.1, eps=1e-5)
        y2.backward(dy)
        jt.sync_all(True)

        np.testing.assert_allclose(y1.numpy(), y2.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(x1.grad.numpy(), x2.grad.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(w1.grad.numpy(), w2.grad.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(b1.grad.numpy(), b2.grad.numpy(), rtol=1e-5, atol=1e-5)

    def test_c2_3_multi_optimizer_fast_zero_grad(self):
        torch = self.torch
        p_shared = torch.nn.Parameter(torch.randn(8, 8, device="npu"))
        p_only_a = torch.nn.Parameter(torch.randn(8, 8, device="npu"))
        p_only_b = torch.nn.Parameter(torch.randn(8, 8, device="npu"))
        opt_a = torch.optim.AdamW([p_shared, p_only_a], lr=1e-3)
        opt_b = torch.optim.AdamW([p_shared, p_only_b], lr=1e-3)

        loss = (p_shared.sum() + p_only_a.sum() + p_only_b.sum())
        loss.backward()
        jt.sync_all(True)
        self.assertIsNotNone(p_shared.grad)
        self.assertIsNotNone(p_only_a.grad)
        self.assertIsNotNone(p_only_b.grad)

        opt_a.zero_grad(set_to_none=True)
        self.assertIsNone(p_shared.grad)
        self.assertIsNone(p_only_a.grad)
        self.assertIsNotNone(p_only_b.grad)
        # Shared param slot in opt_b must also be cleared
        self.assertIsNone(opt_b.param_groups[0]["grads"][0])
        self.assertIsNotNone(opt_b.param_groups[0]["grads"][1])

    def test_c2_3_flash_attention_dropout_fwd_bwd(self):
        from jittor.backends.acl.kernels.ops.flashattention_op import (
            scaled_dot_product_attention_acl,
        )
        from jittor.backends.acl.kernels._soc import kernel_available

        if not kernel_available("FlashAttention"):
            self.skipTest("FlashAttentionScore unavailable on this SoC")

        torch = self.torch
        B, N, S, D = 2, 4, 64, 64
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            q = torch.randn(B, N, S, D, device="npu", dtype=dt, requires_grad=True)
            k = torch.randn(B, N, S, D, device="npu", dtype=dt, requires_grad=True)
            v = torch.randn(B, N, S, D, device="npu", dtype=dt, requires_grad=True)
            mask = torch.zeros(B, 1, 1, S, device="npu", dtype=dt)

            out1 = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.2, is_causal=False
            )
            self.assertEqual(
                scaled_dot_product_attention_acl.backend_name,
                "acl_flash_attention_score_v2",
            )
            out2 = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.2, is_causal=False
            )
            dy = torch.randn_like(out1)
            out1.backward(dy)
            jt.sync_all(True)

            o1 = out1.detach().float().numpy()
            o2 = out2.detach().float().numpy()
            self.assertTrue(np.all(np.isfinite(o1)))
            self.assertTrue(np.all(np.isfinite(q.grad.float().numpy())))
            self.assertTrue(np.all(np.isfinite(k.grad.float().numpy())))
            self.assertTrue(np.all(np.isfinite(v.grad.float().numpy())))
            # Two stochastic calls with dropout_p=0.2 must not be bit-identical
            self.assertGreater(float(np.max(np.abs(o1 - o2))), 1e-4)

    def test_c2_4_scalar_folding_rsub_mod_and_cast_through(self):
        torch = self.torch
        # 1. int64 hash arithmetic (int32 scalar -> bcast -> cast(int64) -> mul/add/mod)
        ix = torch.tensor([-17, -1, 0, 1, 42, 1023], dtype=torch.int64, device="npu")
        iy = torch.tensor([5, -3, 11, 2, 99, 7], dtype=torch.int64, device="npu")
        out_hash = (ix * 73856093 + iy * 19349663) % 65536 + 65536
        # 2. Reverse scalar subtract (1.0 - x) across float32, bfloat16, float16, int64
        x_f32 = torch.tensor([-2.5, 0.0, 0.25, 1.0, 3.5], dtype=torch.float32, device="npu", requires_grad=True)
        rsub_f32 = 1.0 - x_f32
        rsub_f32.sum().backward()

        x_bf16 = torch.tensor([-2.5, 0.0, 0.25, 1.0, 3.5], dtype=torch.bfloat16, device="npu")
        rsub_bf16 = 1.0 - x_bf16
        add_bf16 = 1 + x_bf16

        x_i64 = torch.tensor([-5, 0, 7, 100], dtype=torch.int64, device="npu")
        rsub_i64 = 10 - x_i64

        x_fmod = torch.tensor([-7.5, -1.0, 0.0, 2.25, 9.5], dtype=torch.float32, device="npu")
        rem_f32 = x_fmod % 4.0

        jt.sync_all(True)

        ix_np = np.array([-17, -1, 0, 1, 42, 1023], dtype=np.int64)
        iy_np = np.array([5, -3, 11, 2, 99, 7], dtype=np.int64)
        exp_hash = (ix_np * 73856093 + iy_np * 19349663) % 65536 + 65536
        np.testing.assert_array_equal(out_hash.numpy(), exp_hash)

        xf = np.array([-2.5, 0.0, 0.25, 1.0, 3.5], dtype=np.float32)
        np.testing.assert_allclose(rsub_f32.detach().numpy(), 1.0 - xf, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(x_f32.grad.numpy(), np.full_like(xf, -1.0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(rsub_bf16.float().numpy(), 1.0 - xf, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(add_bf16.float().numpy(), 1.0 + xf, rtol=2e-2, atol=2e-2)
        np.testing.assert_array_equal(rsub_i64.numpy(), 10 - np.array([-5, 0, 7, 100], dtype=np.int64))
        np.testing.assert_allclose(rem_f32.numpy(), np.mod(np.array([-7.5, -1.0, 0.0, 2.25, 9.5], dtype=np.float32), 4.0), rtol=1e-6, atol=1e-6)

    def test_c2_4_inplace_add_sub_no_sync_and_scalar_tensor(self):
        torch = self.torch
        a = torch.randn(4, 16, device="npu")
        b = torch.randn(4, 16, device="npu")
        jt.sync_all(True)

        sync_calls = [0]
        orig_sync = jt.Var.sync

        def _counting_sync(var, *args, **kwargs):
            sync_calls[0] += 1
            return orig_sync(var, *args, **kwargs)

        with torch.no_grad():
            jt.Var.sync = _counting_sync
            try:
                score = a * 2.0
                score += b
                score -= a * 0.5
            finally:
                jt.Var.sync = orig_sync
        jt.sync_all(True)
        self.assertEqual(sync_calls[0], 0)
        np.testing.assert_allclose(
            score.numpy(), a.numpy() * 1.5 + b.numpy(), rtol=1e-5, atol=1e-5
        )

        # Scalar torch.tensor fast path parity
        t_f = torch.tensor(64, dtype=torch.float)
        self.assertEqual(t_f.dtype, torch.float32)
        self.assertEqual(tuple(t_f.shape), ())
        self.assertFalse(t_f.requires_grad)
        self.assertTrue(t_f.is_leaf)
        self.assertEqual(float(t_f.item()), 64.0)

        t_i = torch.tensor(-7)
        self.assertEqual(t_i.dtype, torch.int64)
        self.assertEqual(int(t_i.item()), -7)

        t_b = torch.tensor(True)
        self.assertEqual(t_b.dtype, torch.bool)
        self.assertEqual(bool(t_b.item()), True)

        t_bf = torch.tensor(1.5, dtype=torch.bfloat16)
        self.assertEqual(t_bf.dtype, torch.bfloat16)
        self.assertAlmostEqual(float(t_bf.float().item()), 1.5, places=3)


if __name__ == "__main__":
    unittest.main()
