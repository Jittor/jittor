"""Gradient reference tests for ACL FusedChunkedLinearCE (reduced and none)."""

import unittest
import numpy as np
import jittor as jt


class TestACLFusedLinearCEGrad(unittest.TestCase):
    def _skip_if_no_acl(self):
        if not (bool(getattr(getattr(jt, "compiler", None), "has_acl", False))
                and bool(getattr(jt.flags, "use_cuda", 0))):
            self.skipTest("ACL backend required")

    def test_fused_linear_ce_reduced_grad_and_fp16_scale(self):
        self._skip_if_no_acl()
        from jittor.backends.acl.kernels.ops.fused_linear_ce import fused_chunked_linear_ce
        rng = np.random.default_rng(7)
        h_np = rng.standard_normal((16, 32)).astype(np.float32) * 0.1
        w_np = rng.standard_normal((64, 32)).astype(np.float32) * 0.1
        t_np = rng.integers(0, 64, size=(16,), dtype=np.int64)
        t_np[0] = -100

        h_ref = jt.array(h_np); h_ref.start_grad()
        w_ref = jt.array(w_np); w_ref.start_grad()
        t_ref = jt.array(t_np)
        loss_ref = jt.nn.cross_entropy_loss(jt.matmul(h_ref, w_ref.transpose(0, 1)), t_ref, ignore_index=-100)
        dh_ref, dw_ref = jt.grad(loss_ref, [h_ref, w_ref], retain_graph=True)

        h_f = jt.array(h_np); h_f.start_grad()
        w_f = jt.array(w_np); w_f.start_grad()
        t_f = jt.array(t_np)
        loss_f = fused_chunked_linear_ce(h_f, w_f, True, t_f, (16,), -100, "mean", "float32", chunk_size=8)
        # Verify repeated backward (retain_graph=True) works without losing gradients
        dh_f1, dw_f1 = jt.grad(loss_f, [h_f, w_f], retain_graph=True)
        dh_f2, dw_f2 = jt.grad(loss_f, [h_f, w_f], retain_graph=True)
        np.testing.assert_allclose(loss_f.numpy(), loss_ref.numpy(), rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(dh_f1.numpy(), dh_ref.numpy(), rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(dw_f1.numpy(), dw_ref.numpy(), rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(dh_f2.numpy(), dh_f1.numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(dw_f2.numpy(), dw_f1.numpy(), rtol=1e-6, atol=1e-6)

        # Verify all-ignored labels return NaN for mean reduction
        t_ign = jt.array(np.full((16,), -100, dtype=np.int64))
        loss_ign = fused_chunked_linear_ce(h_f, w_f, True, t_ign, (16,), -100, "mean", "float32", chunk_size=8)
        self.assertTrue(np.isnan(float(loss_ign.numpy())))

        # Verify FP16 large loss scale (65536) does not produce Inf/NaN
        h16 = jt.array(h_np).float16(); h16.start_grad()
        w16 = jt.array(w_np).float16(); w16.start_grad()
        l16 = fused_chunked_linear_ce(h16, w16, True, t_f, (16,), -100, "mean", "float32", chunk_size=8)
        dh16, dw16 = jt.grad(l16 * 65536.0, [h16, w16])
        self.assertTrue(np.all(np.isfinite(dh16.float32().numpy())))
        self.assertTrue(np.all(np.isfinite(dw16.float32().numpy())))

    def test_fused_linear_ce_none_grad(self):
        self._skip_if_no_acl()
        from jittor.backends.acl.kernels.ops.fused_linear_ce import fused_chunked_linear_ce
        rng = np.random.default_rng(11)
        h_np = rng.standard_normal((12, 24)).astype(np.float32) * 0.1
        w_np = rng.standard_normal((48, 24)).astype(np.float32) * 0.1
        t_np = rng.integers(0, 48, size=(12,), dtype=np.int64)
        t_np[3] = -100
        g_np = rng.uniform(0.5, 1.5, size=(12,)).astype(np.float32)

        h_ref = jt.array(h_np); h_ref.start_grad()
        w_ref = jt.array(w_np); w_ref.start_grad()
        loss_ref = jt.nn.cross_entropy_loss(
            jt.matmul(h_ref, w_ref.transpose(0, 1)), jt.array(t_np), ignore_index=-100, reduction="none"
        )
        dh_ref, dw_ref = jt.grad((loss_ref * jt.array(g_np)).sum(), [h_ref, w_ref], retain_graph=True)

        h_f = jt.array(h_np); h_f.start_grad()
        w_f = jt.array(w_np); w_f.start_grad()
        loss_f = fused_chunked_linear_ce(h_f, w_f, True, jt.array(t_np), (12,), -100, "none", "float32", chunk_size=5)
        dh_f1, dw_f1 = jt.grad((loss_f * jt.array(g_np)).sum(), [h_f, w_f], retain_graph=True)
        dh_f2, dw_f2 = jt.grad((loss_f * jt.array(g_np)).sum(), [h_f, w_f], retain_graph=True)
        np.testing.assert_allclose(loss_f.numpy(), loss_ref.numpy(), rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(dh_f1.numpy(), dh_ref.numpy(), rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(dw_f1.numpy(), dw_ref.numpy(), rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(dh_f2.numpy(), dh_f1.numpy(), rtol=1e-6, atol=1e-6)
