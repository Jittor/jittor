# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""CUDA regression tests for attention backward causal alignment, SDPA decode
KV-head permutations, RoPE broadcast strides, NHWC norm/mean matchers,
transpose-sensitive BMM/gather fusions, and Winograd capture safety."""

import math
import unittest

import numpy as np

import jittor as jt
import torch
import torch.nn.functional as F


_HAS_CUDA = bool(torch.cuda.is_available() and getattr(jt.compiler, "has_cuda", False))


@unittest.skipUnless(_HAS_CUDA, "requires CUDA")
class TestCudaAttentionAndFusionRegressions(unittest.TestCase):
    def test_rectangular_causal_bf16_sdpa_backward_top_left_alignment(self):
        q = torch.zeros((1, 2, 64, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.zeros((1, 2, 128, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.zeros((1, 2, 128, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        # Upstream gradient only at query 0 -> top-left causal attends ONLY to key 0.
        loss = out[:, :, 0, :].sum()
        loss.backward()
        dv = v.grad.float().cpu().numpy()
        np.testing.assert_allclose(dv[:, :, 0, :], 1.0, atol=1e-2)
        np.testing.assert_allclose(dv[:, :, 1:, :], 0.0, atol=1e-4)

    def test_sdpa_decode_preserves_kv_head_permutation(self):
        with torch.no_grad():
            q = torch.zeros((1, 4, 1, 64), device="cuda", dtype=torch.float32)
            base = torch.ones((1, 2, 2, 64), device="cuda", dtype=torch.float32)
            base[:, 1] = 2.0
            k = base[:, [1, 0], None, :, :].expand(1, 2, 2, 2, 64).reshape(1, 4, 2, 64)
            v = base[:, [1, 0], None, :, :].expand(1, 2, 2, 2, 64).reshape(1, 4, 2, 64)
            out = F.scaled_dot_product_attention(q, k, v).cpu().numpy()
            expected = np.array([2.0, 2.0, 1.0, 1.0], dtype=np.float32).reshape(1, 4, 1, 1)
            np.testing.assert_allclose(out, np.broadcast_to(expected, out.shape), atol=1e-5)

    def test_sdpa_bf16_rejects_mismatched_heads_without_enable_gqa(self):
        with torch.no_grad():
            q = torch.randn((1, 4, 128, 64), device="cuda", dtype=torch.bfloat16)
            k = torch.randn((1, 2, 128, 64), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((1, 2, 128, 64), device="cuda", dtype=torch.bfloat16)
            with self.assertRaises(Exception):
                F.scaled_dot_product_attention(q, k, v, enable_gqa=False)

    def test_sdpa_trainable_additive_mask_receives_gradient(self):
        q = torch.zeros((1, 1, 128, 64), device="cuda", dtype=torch.float32)
        k = torch.zeros((1, 1, 128, 64), device="cuda", dtype=torch.float32)
        v = torch.zeros((1, 1, 128, 64), device="cuda", dtype=torch.float32)
        v[0, 0, 0, 0] = 1.0
        mask = torch.zeros((128, 128), device="cuda", dtype=torch.float32, requires_grad=True)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out[0, 0, 0, 0].backward()
        self.assertIsNotNone(mask.grad)
        self.assertAlmostEqual(float(mask.grad[0, 0].item()), 127.0 / 16384.0, places=5)

        # BF16 sliding-window-shaped trainable additive mask must also receive grad.
        q_bf = torch.zeros((1, 1, 128, 64), device="cuda", dtype=torch.bfloat16)
        k_bf = torch.zeros((1, 1, 128, 64), device="cuda", dtype=torch.bfloat16)
        v_bf = torch.zeros((1, 1, 128, 64), device="cuda", dtype=torch.bfloat16)
        v_bf[0, 0, 1, 0] = 1.0
        idx = torch.arange(128, device="cuda")
        win = (idx[:, None] >= idx[None, :]) & (idx[:, None] - idx[None, :] < 2)
        mask_bf = torch.where(win, torch.zeros((128, 128), device="cuda"), torch.full((128, 128), -float("inf"), device="cuda"))
        mask_bf.requires_grad_(True)
        out_bf = F.scaled_dot_product_attention(q_bf, k_bf, v_bf, attn_mask=mask_bf)
        out_bf[0, 0, 1, 0].backward()
        self.assertIsNotNone(mask_bf.grad)
        self.assertAlmostEqual(float(mask_bf.grad[1, 0].item()), -0.25, places=2)
        self.assertAlmostEqual(float(mask_bf.grad[1, 1].item()), 0.25, places=2)

    def test_sdpa_fp32_short_seq_with_flt_min_padding_mask(self):
        torch.manual_seed(0)
        b, h, seq_len, d = 2, 4, 54, 64
        q = torch.randn(b, h, seq_len, d, device="cuda", dtype=torch.float32)
        k = torch.randn(b, h, seq_len, d, device="cuda", dtype=torch.float32)
        v = torch.randn(b, h, seq_len, d, device="cuda", dtype=torch.float32)
        mask = torch.zeros(b, 1, 1, seq_len, device="cuda", dtype=torch.float32)
        mask[:, :, :, 30:] = torch.finfo(torch.float32).min
        with torch.no_grad():
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d) + mask
            ref = torch.matmul(torch.softmax(scores, dim=-1), v)
        np.testing.assert_allclose(out.cpu().numpy(), ref.cpu().numpy(), atol=1e-4, rtol=1e-4)

    def test_neox_rope_non_right_aligned_broadcast_strides(self):
        with jt.flag_scope(use_cuda=1, no_grad=1):
            x = jt.array([[[[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]]]], dtype="float32")
            cos_h = jt.array([[1.0, 1.0], [0.0, 0.0]], dtype="float32")
            sin_h = jt.array([[0.0, 0.0], [1.0, 1.0]], dtype="float32")
            cos = jt.broadcast(cos_h, x.shape, dims=[0, 2])
            sin = jt.broadcast(sin_h, x.shape, dims=[0, 2])
            # Standard NeoX rotate_half: [-x[..., 1:], x[..., :1]]
            rot = jt.concat([-x[..., 1:], x[..., :1]], dim=-1)
            out = (x * cos + rot * sin).numpy()
            # Head 0 has identity rotation (1, 0) on both tokens; head 1 rotates (1, 0) -> (0, 1).
            np.testing.assert_allclose(out[0, 0, :, :], [[1.0, 0.0], [1.0, 0.0]], atol=1e-5)
            np.testing.assert_allclose(out[0, 1, :, :], [[0.0, 1.0], [0.0, 1.0]], atol=1e-5)

    def test_nhwc_channel_norm_and_spatial_permutation_guards(self):
        with torch.no_grad():
            # Non-mean center u=0 must not be replaced by mean(x)=1.
            x = torch.ones((1, 2, 2, 4), device="cuda", dtype=torch.float32).permute(0, 3, 1, 2)
            u = torch.zeros((1, 1, 2, 2), device="cuda", dtype=torch.float32)
            s = (x - u).pow(2).mean(1, keepdim=True)
            y = (x - u) / torch.sqrt(s + 1.0)
            np.testing.assert_allclose(y.cpu().numpy(), 1.0 / math.sqrt(2.0), atol=1e-5)

            # Spatial transpose permute(0, 3, 2, 1) must not be read as (0, 3, 1, 2).
            pix = torch.tensor([[0.0, 1.0], [2.0, 3.0]], device="cuda", dtype=torch.float32)
            storage = pix.view(1, 2, 2, 1).expand(1, 2, 2, 4).contiguous()
            m = storage.permute(0, 3, 2, 1).mean(1, keepdim=True)
            np.testing.assert_allclose(m.cpu().numpy().reshape(2, 2), [[0.0, 2.0], [1.0, 3.0]], atol=1e-5)

    def test_scaled_bmm_cyclic_permutation_and_moe_host_reduction_axes(self):
        with torch.no_grad():
            r = torch.zeros((2, 2, 3), device="cuda", dtype=torch.float32)
            r[1] = 1.0
            eye = torch.eye(3, device="cuda", dtype=torch.float32).unsqueeze(0).expand(2, 3, 3).contiguous()
            out = torch.bmm(eye, r.permute(1, 2, 0) * 0.5)
            expected = np.broadcast_to(np.array([0.0, 0.5], dtype=np.float32), (2, 3, 2))
            np.testing.assert_allclose(out.cpu().numpy(), expected, atol=1e-5)

            base = torch.zeros((2, 3, 2), device="cuda", dtype=torch.int64)
            base[1, 0, 0] = 1
            nz = (base.permute(2, 1, 0).sum((0, 1)) > 0).nonzero()
            np.testing.assert_array_equal(nz.cpu().numpy(), np.array([[1]], dtype=np.int64))

    def test_cuda_nll_loss_trainable_weight_and_rms_norm_grad(self):
        # Trainable class weight in F.nll_loss must receive gradients on CUDA.
        log_probs = torch.log_softmax(torch.zeros((2, 3), device="cuda"), dim=-1)
        target = torch.tensor([0, 2], device="cuda", dtype=torch.long)
        w = torch.tensor([1.0, 2.0, 3.0], device="cuda", requires_grad=True)
        loss = F.nll_loss(log_probs, target, weight=w, reduction="sum")
        loss.backward()
        self.assertIsNotNone(w.grad)
        np.testing.assert_allclose(w.grad.cpu().numpy(), [-math.log(1.0 / 3.0), 0.0, -math.log(1.0 / 3.0)], atol=1e-4)

        # Differentiable input to F.rms_norm with frozen weight must propagate gradients.
        x = torch.randn((4, 32), device="cuda", requires_grad=True)
        gw = torch.ones((32,), device="cuda", requires_grad=False)
        y = F.rms_norm(x, (32,), weight=gw, eps=1e-5)
        y.pow(2).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(np.isfinite(x.grad.cpu().numpy()).all())

    def test_last_dim_gather_explicit_broadcast_and_point_cloud_broadcast(self):
        with jt.flag_scope(use_cuda=1, no_grad=1):
            # Explicit broadcast of 1D arange along dims=[1, 2]: index[b, r, c] = b.
            src = jt.array([10.0, 20.0, 30.0, 40.0], dtype="float32").reshape(1, 1, 4).broadcast((4, 4, 4)).contiguous()
            idx = jt.broadcast(jt.arange(4, dtype="int64"), (4, 4, 4), dims=[1, 2])
            out = jt.gather(src, 2, idx).numpy()
            np.testing.assert_allclose(out[0, 0], [10.0, 10.0, 10.0, 10.0])
            np.testing.assert_allclose(out[2, 1], [30.0, 30.0, 30.0, 30.0])

            # Point-cloud broadcast along axis 0 (not axis 1) must not be stripped as neighbor broadcast.
            q = jt.arange(16, dtype="float32").reshape(16, 1).broadcast((16, 128)).contiguous()
            q_b = jt.broadcast(q, (16, 16, 128), dims=[0])
            k_table = jt.zeros((16, 128), dtype="float32")
            k_idx = jt.zeros((16, 16), dtype="int64")
            k_g = k_table[k_idx.reshape(-1)].reshape(16, 16, 128)
            delta = jt.zeros((16, 16, 128), dtype="float32")
            w = jt.init.eye(128, dtype="float32")
            res = jt.matmul((q_b - k_g) + delta, w).numpy()
            self.assertAlmostEqual(float(res[0, 1, 0]), 1.0, places=5)

    def test_winograd_conv2d_filter_mutation_not_stale_under_step_capture(self):
        from jittor._runtime.step_capture import capture_step

        with torch.no_grad():
            x = torch.ones((1, 16, 16, 16), device="cuda", dtype=torch.float16).permute(0, 3, 1, 2)
            w = torch.zeros((16, 16, 3, 3), device="cuda", dtype=torch.float16)
            for c in range(16):
                w[c, c, 1, 1] = 1.0
            # Warm cache eagerly first.
            y_warm = F.conv2d(x, w, padding=1)
            np.testing.assert_allclose(y_warm.float().cpu().numpy(), 1.0, atol=1e-2)

            @capture_step
            def step(inp):
                return F.conv2d(inp, w, padding=1)

            y1 = step(x)
            y2 = step(x)
            np.testing.assert_allclose(y2.float().cpu().numpy(), 1.0, atol=1e-2)
            w.zero_()
            y3 = step(x)
            np.testing.assert_allclose(y3.float().cpu().numpy(), 0.0, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
