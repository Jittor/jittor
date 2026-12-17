import unittest

import numpy as np

import jittor as jt




@unittest.skipUnless(
    getattr(jt.flags, "use_acl", 0) or jt.has_cuda,
    "ACL/accelerator backend required",
)
class TestAclBatchC1PresetModels(unittest.TestCase):
    def setUp(self):
        self._prev_acl = int(getattr(jt.flags, "use_acl", 0))
        self._prev_hf32 = int(getattr(jt.flags, "acl_allow_hf32", 0))
        jt.flags.use_acl = 1
        jt.flags.acl_allow_hf32 = 0

    def tearDown(self):
        jt.flags.use_acl = self._prev_acl
        jt.flags.acl_allow_hf32 = self._prev_hf32
        jt.sync_all(True)

    def test_inplace_static_cache_setitem_and_reader_order(self):
        from jittor.backends.acl.kernels._soc import supports_bfloat16

        from jittor.compat import shim; shim.activate(); import torch
        rng = np.random.default_rng(101)
        dtypes = [
            (torch.float32, 1e-5),
            (torch.float16, 1e-3),
        ]
        if supports_bfloat16():
            dtypes.append((torch.bfloat16, 1e-2))

        with torch.no_grad():
            for td, tol in dtypes:
                # Fresh zeros cache (prefill + decode + negative index)
                cache = torch.zeros((1, 4, 16, 8), dtype=td, device="npu")
                ref = np.zeros((1, 4, 16, 8), dtype=np.float32)

                prefill_np = rng.standard_normal((1, 4, 5, 8)).astype(np.float32)
                prefill = torch.tensor(prefill_np, dtype=td, device="npu")
                pos_pre = torch.arange(5, dtype=torch.int64, device="npu")
                cache[:, :, pos_pre] = prefill
                ref[:, :, :5, :] = prefill.float().cpu().numpy()

                jt.sync_all(True)
                base_ptr = cache._mem_ptr_now
                self.assertNotEqual(base_ptr, 0)

                # Subsequent single-token decode writes (positive + negative index)
                for step_pos, ref_idx in [(5, 5), (6, 6), (-1, 15)]:
                    tok_np = rng.standard_normal((1, 4, 1, 8)).astype(np.float32)
                    tok = torch.tensor(tok_np, dtype=td, device="npu")
                    pos = torch.tensor([step_pos], dtype=torch.int64, device="npu")
                    cache[:, :, pos] = tok
                    ref[:, :, ref_idx : ref_idx + 1, :] = tok.float().cpu().numpy()

                jt.sync_all(True)
                self.assertEqual(cache._mem_ptr_now, base_ptr)
                np.testing.assert_allclose(
                    cache.float().cpu().numpy(), ref, atol=tol, rtol=tol
                )

            # Verify reader ordering: pending read of cache must see pre-write bytes
            cache = torch.zeros((1, 2, 8, 4), dtype=torch.float32, device="npu")
            jt.sync_all(True)
            v1 = torch.full((1, 2, 1, 4), 3.0, dtype=torch.float32, device="npu")
            v2 = torch.full((1, 2, 1, 4), 7.0, dtype=torch.float32, device="npu")
            p0 = torch.tensor([2], dtype=torch.int64, device="npu")
            cache[:, :, p0] = v1
            snap = cache.sum()  # Pending reader before overwrite
            cache[:, :, p0] = v2
            jt.sync_all(True)
            self.assertAlmostEqual(float(snap.cpu().item()), 3.0 * 8, places=4)
            self.assertAlmostEqual(float(cache.sum().cpu().item()), 7.0 * 8, places=4)

    def test_layer_norm_affine_false_fwd_bwd(self):
        from jittor.backends.acl.kernels._soc import supports_bfloat16

        from jittor.compat import shim; shim.activate(); import torch
        rng = np.random.default_rng(202)
        dtypes = [
            (torch.float32, 1e-4, 1e-4),
            (torch.float16, 3e-3, 1e-2),
        ]
        if supports_bfloat16():
            dtypes.append((torch.bfloat16, 2e-2, 5e-2))

        for td, y_tol, g_tol in dtypes:
            ln = torch.nn.LayerNorm(64, eps=1e-5, elementwise_affine=False).to(device="npu")
            x_np = rng.standard_normal((2, 16, 64)).astype(np.float32)
            dy_np = rng.standard_normal((2, 16, 64)).astype(np.float32)
            x = torch.tensor(x_np, dtype=td, device="npu", requires_grad=True)
            dy = torch.tensor(dy_np, dtype=td, device="npu")
            y = ln(x)
            (y * dy).mean().backward()
            jt.sync_all(True)

            x_r = x.detach().float().cpu().numpy()
            dy_r = dy.float().cpu().numpy() / x_r.size
            mean_r = x_r.mean(axis=-1, keepdims=True)
            var_r = ((x_r - mean_r) ** 2).mean(axis=-1, keepdims=True)
            rstd_r = 1.0 / np.sqrt(var_r + 1e-5)
            xhat_r = (x_r - mean_r) * rstd_r
            dx_r = rstd_r * (
                dy_r - dy_r.mean(axis=-1, keepdims=True) - xhat_r * (dy_r * xhat_r).mean(axis=-1, keepdims=True)
            )
            np.testing.assert_allclose(y.detach().float().cpu().numpy(), xhat_r, atol=y_tol, rtol=y_tol)
            np.testing.assert_allclose(x.grad.detach().float().cpu().numpy(), dx_r, atol=g_tol, rtol=g_tol)

        # Partial affine regressions: weight-only, bias-only, and 1-elem weight==1.0 grad preservation
        for td, y_tol, g_tol in dtypes:
            x_np = rng.standard_normal((2, 8, 16)).astype(np.float32)
            w_np = rng.uniform(0.5, 1.5, (16,)).astype(np.float32)
            b_np = rng.uniform(-0.5, 0.5, (16,)).astype(np.float32)
            dy_np = rng.standard_normal((2, 8, 16)).astype(np.float32)
            dy = torch.tensor(dy_np, dtype=td, device="npu")

            # weight=Var, bias=None
            x1 = torch.tensor(x_np, dtype=td, device="npu", requires_grad=True)
            w1 = torch.tensor(w_np, dtype=td, device="npu", requires_grad=True)
            y1 = torch.nn.functional.layer_norm(x1, (16,), weight=w1, bias=None, eps=1e-5)
            (y1 * dy).mean().backward()
            jt.sync_all(True)
            self.assertIsNotNone(x1.grad)
            self.assertIsNotNone(w1.grad)
            self.assertTrue(np.all(np.isfinite(w1.grad.detach().float().cpu().numpy())))

            # weight=None, bias=Var
            x2 = torch.tensor(x_np, dtype=td, device="npu", requires_grad=True)
            b2 = torch.tensor(b_np, dtype=td, device="npu", requires_grad=True)
            y2 = torch.nn.functional.layer_norm(x2, (16,), weight=None, bias=b2, eps=1e-5)
            (y2 * dy).mean().backward()
            jt.sync_all(True)
            self.assertIsNotNone(x2.grad)
            self.assertIsNotNone(b2.grad)
            self.assertTrue(np.all(np.isfinite(b2.grad.detach().float().cpu().numpy())))

        # 1-element learnable weight=[1.0] with bias=None must keep weight.grad
        x3 = torch.tensor(rng.standard_normal((2, 4, 1)).astype(np.float32), dtype=torch.float32, device="npu", requires_grad=True)
        w3 = torch.tensor([1.0], dtype=torch.float32, device="npu", requires_grad=True)
        y3 = torch.nn.functional.layer_norm(x3, (1,), weight=w3, bias=None, eps=1e-5)
        y3.sum().backward()
        jt.sync_all(True)
        self.assertIsNotNone(w3.grad)
        self.assertTrue(np.all(np.isfinite(w3.grad.detach().cpu().numpy())))

    def test_addmm_fused_bias_and_allow_reduced_precision(self):
        from jittor.backends.acl.kernels._soc import allow_reduced_precision, supports_bfloat16

        from jittor.compat import shim; shim.activate(); import torch
        rng = np.random.default_rng(303)
        dtypes = [
            (torch.float32, 1e-4, 1e-4),
            (torch.float16, 5e-3, 2e-2),
        ]
        if supports_bfloat16():
            dtypes.append((torch.bfloat16, 3e-2, 8e-2))

        for td, y_tol, g_tol in dtypes:
            m1_np = rng.standard_normal((12, 32)).astype(np.float32)
            m2_np = rng.standard_normal((32, 24)).astype(np.float32)
            b_np = rng.standard_normal((24,)).astype(np.float32)
            dy_np = rng.standard_normal((12, 24)).astype(np.float32)

            m1 = torch.tensor(m1_np, dtype=td, device="npu", requires_grad=True)
            m2 = torch.tensor(m2_np, dtype=td, device="npu", requires_grad=True)
            b = torch.tensor(b_np, dtype=td, device="npu", requires_grad=True)
            dy = torch.tensor(dy_np, dtype=td, device="npu")
            y = torch.addmm(b, m1, m2)
            (y * dy).mean().backward()
            jt.sync_all(True)

            m1_r = m1.detach().float().cpu().numpy()
            m2_r = m2.detach().float().cpu().numpy()
            b_r = b.detach().float().cpu().numpy()
            dy_r = dy.float().cpu().numpy() / (12 * 24)
            y_r = m1_r @ m2_r + b_r
            dm1_r = dy_r @ m2_r.T
            dm2_r = m1_r.T @ dy_r
            db_r = dy_r.sum(axis=0)

            np.testing.assert_allclose(y.detach().float().cpu().numpy(), y_r, atol=y_tol, rtol=y_tol)
            np.testing.assert_allclose(m1.grad.detach().float().cpu().numpy(), dm1_r, atol=g_tol, rtol=g_tol)
            np.testing.assert_allclose(m2.grad.detach().float().cpu().numpy(), dm2_r, atol=g_tol, rtol=g_tol)
            np.testing.assert_allclose(b.grad.detach().float().cpu().numpy(), db_r, atol=g_tol, rtol=g_tol)

        # Verify allow_reduced_precision responds live to flag changes
        jt.flags.acl_allow_hf32 = 0
        self.assertFalse(allow_reduced_precision())
        jt.flags.acl_allow_hf32 = 1
        self.assertTrue(allow_reduced_precision())
        jt.flags.acl_allow_hf32 = 0

    def test_zero_copy_leading_slice_and_acl_host_cache_iter(self):
        from jittor.compat import shim; shim.activate(); import torch
        rng = np.random.default_rng(404)
        with torch.no_grad():
            x_np = rng.standard_normal((16, 8)).astype(np.float32)
            x = torch.tensor(x_np, dtype=torch.float32, device="npu")
            jt.sync_all(True)
            sl = x[4:10]
            jt.sync_all(True)
            # Zero-copy offset view (4 * 8 * 4 = 128 bytes offset)
            self.assertEqual(sl._mem_ptr_now - x._mem_ptr_now, 4 * 8 * 4)
            np.testing.assert_allclose(sl.cpu().numpy(), x_np[4:10], atol=1e-6)

            # DeepSeek-V2 MoE routing pattern: iter over 1D int64 counts on NPU
            counts = torch.tensor([0, 3, 0, 5, 2, 0, 6], dtype=torch.int64, device="npu")
            start = 0
            chunks = []
            for n in counts:
                if n == 0:
                    continue
                end = start + n
                chunks.append(x[start:end].sum().item())
                start = end
            expected = [
                float(x_np[0:3].sum()),
                float(x_np[3:8].sum()),
                float(x_np[8:10].sum()),
                float(x_np[10:16].sum()),
            ]
            np.testing.assert_allclose(chunks, expected, atol=1e-4)

            # Mutating counts in-place must invalidate cached host snapshot
            counts.fill_(1)
            mutated = [int(v.item()) for v in counts]
            self.assertEqual(mutated, [1] * 7)


if __name__ == "__main__":
    unittest.main()
