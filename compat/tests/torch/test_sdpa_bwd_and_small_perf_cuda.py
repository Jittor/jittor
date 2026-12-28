"""Regression tests for native SM80/SM89 FA2 D=128 backward and SDPA fast-dispatch paths."""

import gc
import math
import os
import unittest

import numpy as np
import pytest

import jittor as jt
import torch
import torch.nn.functional as F


def _cuda_ready():
    return bool(jt.compiler.has_cuda and jt.flags.use_cuda and torch.cuda.is_available())


def _sm_arch():
    if not _cuda_ready():
        return 0
    dev = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev)
    return major * 10 + minor


def _fp64_sdpa_fwd_bwd(q, k, v, do, is_causal, scale=None, attn_mask=None):
    qn = q.detach().cpu().float().numpy().astype(np.float64)
    kn = k.detach().cpu().float().numpy().astype(np.float64)
    vn = v.detach().cpu().float().numpy().astype(np.float64)
    don = do.detach().cpu().float().numpy().astype(np.float64)
    b, hq, sq, d = qn.shape
    _, hkv, skv, _ = kn.shape
    g = hq // hkv
    ke = np.repeat(kn, g, axis=1)
    ve = np.repeat(vn, g, axis=1)
    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    scores = np.einsum("bhqd,bhkd->bhqk", qn, ke) * sc
    if is_causal:
        causal_mask = np.triu(np.ones((sq, skv), dtype=bool), k=1)
        scores = np.where(causal_mask[None, None, :, :], -np.inf, scores)
    if attn_mask is not None:
        mn = attn_mask.detach().cpu().numpy()
        if mn.dtype == np.bool_:
            scores = np.where(mn, scores, -np.inf)
        else:
            scores = scores + mn.astype(np.float64)
    row_max = np.max(scores, axis=-1, keepdims=True)
    all_masked = ~np.isfinite(row_max)
    safe_scores = np.where(all_masked, 0.0, scores - np.where(all_masked, 0.0, row_max))
    p = np.where(all_masked, 0.0, np.exp(safe_scores))
    denom = p.sum(axis=-1, keepdims=True)
    p = np.where(denom > 0.0, p / np.where(denom > 0.0, denom, 1.0), 0.0)
    o = np.einsum("bhqk,bhkd->bhqd", p, ve)
    dp = np.einsum("bhqd,bhkd->bhqk", don, ve)
    delta = (o * don).sum(axis=-1, keepdims=True)
    ds = p * (dp - delta) * sc
    dq = np.einsum("bhqk,bhkd->bhqd", ds, ke)
    dk = np.einsum("bhqk,bhqd->bhkd", ds, qn).reshape(b, hkv, g, skv, d).sum(axis=2)
    dv = np.einsum("bhqk,bhqd->bhkd", p, don).reshape(b, hkv, g, skv, d).sum(axis=2)
    return o, dq, dk, dv


def _rel_err(actual, ref):
    arr = actual.detach().cpu().float().numpy().astype(np.float64)
    return float(np.linalg.norm(arr - ref) / (np.linalg.norm(ref) + 1e-12))


def _make_qkv(b, hq, hkv, sq, skv, d, dtype, q_bshd, k_bshd, v_bshd, requires_grad=True):
    def _mk(h, s, bshd):
        if bshd:
            base = (torch.randn(b, s, h, d, device="cuda", dtype=dtype) * 0.5).detach()
            if requires_grad:
                base.requires_grad_(True)
            return base.transpose(1, 2)
        t = (torch.randn(b, h, s, d, device="cuda", dtype=dtype) * 0.5).detach()
        if requires_grad:
            t.requires_grad_(True)
        return t

    return _mk(hq, sq, q_bshd), _mk(hkv, skv, k_bshd), _mk(hkv, skv, v_bshd)


@unittest.skipUnless(_cuda_ready(), "CUDA required")
class TestSdpaBwdAndSmallPerfCuda(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def tearDown(self):
        from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca
        ca._MASK_TERMS.clear()

    def _assert_fwd_bwd_parity(
        self, b, hq, hkv, sq, skv, dtype, is_causal,
        q_bshd=True, k_bshd=True, v_bshd=True, do_bshd=False,
        scale=None,
    ):
        q, k, v = _make_qkv(b, hq, hkv, sq, skv, 128, dtype, q_bshd, k_bshd, v_bshd, True)
        if do_bshd:
            do = (torch.randn(b, sq, hq, 128, device="cuda", dtype=dtype) * 0.5).transpose(1, 2)
        else:
            do = torch.randn(b, hq, sq, 128, device="cuda", dtype=dtype) * 0.5
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, scale=scale, enable_gqa=(hq != hkv)
        )
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
        jt.sync_all(True)

        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, is_causal, scale=scale)
        tol = 0.025 if dtype == torch.bfloat16 else 0.006
        for label, actual, ref in (("out", out, ro), ("dq", dq, rdq), ("dk", dk, rdk), ("dv", dv, rdv)):
            err = _rel_err(actual, ref)
            self.assertLess(
                err, tol,
                f"{label} rel_err={err:.5f} >= {tol} for "
                f"(B={b}, Hq={hq}, Hkv={hkv}, Sq={sq}, Skv={skv}, dtype={dtype}, "
                f"causal={is_causal}, layouts={(q_bshd, k_bshd, v_bshd, do_bshd)}, scale={scale})"
            )
        if q_bshd and hq > 1 and sq > 1:
            self.assertTrue(out.transpose(1, 2).is_contiguous())

    def test_d128_gqa_and_mha_bf16_causal_and_noncausal_paths(self):
        # Covers both GQA_LOOP (large CTA grid), MHA direct, and SPLIT_HEAD + SPLIT_M=2 (small grid).
        configs = [
            (1, 16, 8, 512, 512, True),     # smallbw: SPLIT_HEAD + SPLIT_M=2 + REDUCE_DKV
            (1, 16, 16, 512, 512, True),    # small MHA: SPLIT_HEAD + SPLIT_M=2 + REDUCE_DKV (group=1)
            (1, 16, 8, 512, 512, False),    # small non-causal + SPLIT_M=2
            (1, 16, 8, 1024, 1024, True),   # GQA_LOOP causal
            (1, 16, 8, 1024, 1024, False),  # GQA_LOOP non-causal
            (1, 16, 16, 1024, 1024, True),  # MHA causal (SPLIT_HEAD, SPLIT_M=1)
            (2, 8, 2, 256, 256, True),      # multi-batch group=4
            (1, 4, 1, 320, 320, True),      # MQA (Hkv=1)
        ]
        for b, hq, hkv, sq, skv, causal in configs:
            self._assert_fwd_bwd_parity(b, hq, hkv, sq, skv, torch.bfloat16, causal)

    def test_d128_fp16_rectangular_and_non_multiple_of_64(self):
        configs = [
            (1, 8, 2, 320, 320, torch.float16, True, 0.11),
            (2, 4, 4, 193, 193, torch.float16, False, None),
            (1, 8, 4, 257, 131, torch.bfloat16, True, None),
            (1, 8, 4, 129, 260, torch.bfloat16, True, None),
            (1, 4, 2, 260, 300, torch.bfloat16, True, None),   # SPLIT_M=2 with empty causal tail CTAs
            (2, 4, 1, 65, 13, torch.bfloat16, True, None),
            (1, 8, 4, 261, 259, torch.bfloat16, True, None),
            (1, 4, 2, 128, 128, torch.bfloat16, False, 0.0),   # zero scale
            (1, 4, 2, 128, 128, torch.bfloat16, True, -0.05),  # negative scale
        ]
        for b, hq, hkv, sq, skv, dt, causal, scale in configs:
            self._assert_fwd_bwd_parity(b, hq, hkv, sq, skv, dt, causal, scale=scale)

    def test_d128_all_16_bhsd_bshd_layout_combinations(self):
        for mask in range(16):
            q_bshd = bool(mask & 1)
            k_bshd = bool(mask & 2)
            v_bshd = bool(mask & 4)
            do_bshd = bool(mask & 8)
            self._assert_fwd_bwd_parity(
                1, 8, 4, 256, 256, torch.bfloat16, True,
                q_bshd=q_bshd, k_bshd=k_bshd, v_bshd=v_bshd, do_bshd=do_bshd,
            )

    def test_views_offsets_slices_double_transpose_and_detached_inputs(self):
        # 1) Detached transpose view (non-live transpose view must never throw in fast resolver)
        q_det = (torch.randn(1, 512, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.5).transpose(1, 2).detach().requires_grad_(True)
        k_det = (torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5).transpose(1, 2).detach().requires_grad_(True)
        v_det = (torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5).transpose(1, 2).detach().requires_grad_(True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        for _ in range(3):
            o = F.scaled_dot_product_attention(q_det, k_det, v_det, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(o, (q_det, k_det, v_det), do)
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q_det, k_det, v_det, do, True)
        self.assertLess(_rel_err(o, ro), 0.025)
        self.assertLess(_rel_err(dq, rdq), 0.025)
        self.assertLess(_rel_err(dk, rdk), 0.025)
        self.assertLess(_rel_err(dv, rdv), 0.025)

        # 2) Sliced non-zero offset + transpose view in both no_grad and training
        big_q = torch.randn(1, 640, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        big_k = torch.randn(1, 640, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        big_v = torch.randn(1, 640, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        qs = big_q[:, 17:529, :, :].transpose(1, 2)
        ks = big_k[:, 19:531, :, :].transpose(1, 2)
        vs = big_v[:, 21:533, :, :].transpose(1, 2)
        with torch.no_grad():
            for _ in range(3):
                os_inf = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, enable_gqa=True)
        jt.sync_all(True)
        ro_s, _, _, _ = _fp64_sdpa_fwd_bwd(qs, ks, vs, do, True)
        self.assertLess(_rel_err(os_inf, ro_s), 0.025)

        # 3) Double-transposed tensor (contiguous again!) and reshape+transpose trick
        b_q = torch.randn(1, 512, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        q_tricky = b_q.reshape(1, 16, 512, 128).transpose(1, 2).transpose(1, 2)
        b_k = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        k_tricky = b_k.reshape(1, 8, 512, 128).transpose(1, 2).transpose(1, 2)
        v_tricky = b_k.reshape(1, 8, 512, 128).transpose(1, 2).transpose(1, 2)
        with torch.no_grad():
            for _ in range(3):
                ot = F.scaled_dot_product_attention(q_tricky, k_tricky, v_tricky, is_causal=True, enable_gqa=True)
        jt.sync_all(True)
        ro_t, _, _, _ = _fp64_sdpa_fwd_bwd(q_tricky, k_tricky, v_tricky, do, True)
        self.assertLess(_rel_err(ot, ro_t), 0.025)

    def test_warm_d128_training_rebind_preserves_saved_inputs(self):
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native FA2 D=128")
        from unittest import mock
        from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as provider

        leaves = _make_qkv(1, 16, 8, 256, 256, 128, torch.bfloat16, False, False, False)
        q, k, v = [leaf * 1.0 for leaf in leaves]
        do = torch.randn_like(q)
        jt.sync_all(True)
        for _ in range(2):
            F.scaled_dot_product_attention(q, k, v, enable_gqa=True).sync()
        with mock.patch.object(provider, "_fast_training_phys_resolve",
                               wraps=provider._fast_training_phys_resolve) as resolve:
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
            out.sync()
            self.assertGreaterEqual(resolve.call_count, 3)
        k.assign(k + 0.3)
        k.sync()
        grads = torch.autograd.grad(out, leaves, do)
        jt.sync_all(True)
        expected = _fp64_sdpa_fwd_bwd(*leaves, do, False)
        for actual, ref in zip((out, *grads), expected):
            self.assertLess(_rel_err(actual, ref), 0.025)

        # A write into the same allocation must still trip the saved version.
        q, k, v = [leaf * 1.0 for leaf in leaves]
        jt.sync_all(True)
        out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        out.sync()
        with torch.no_grad():
            k._copy_into(torch.zeros_like(k))
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
            torch.autograd.grad(out, leaves, do)

    def test_d128_identical_large_logits_remain_finite(self):
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native FA2 D=128")
        from jittor.backends.cuda.kernels.nn import fa2_bwd_cuda as fb
        from jittor.backends.cuda.kernels.nn import flash_attention_cuda as fa

        shape = (1, 24, 128, 128)
        q, k, v = [torch.full(shape, x, device="cuda", dtype=torch.bfloat16)
                   for x in (12288., 12288., 1.)]
        jt.sync_all(True)
        eager = fb.fa2_d128_eager_fwd_bf16(
            q, k, v, 1., False, False, False, False, False, True, torch.Tensor,
            (1, 24, 128, 24, 128))
        self.assertIsNotNone(eager)
        generated = fa._bf16_mma_fa2_wide_forward_with_stats(
            q, k, v, 1., False, False, False, False)
        for name, (out, stats) in (("eager", eager), ("generated", generated)):
            with self.subTest(path=name):
                np.testing.assert_array_equal(out.float().cpu().numpy(), 1.)
                self.assertTrue(np.isfinite(stats.cpu().numpy()).all())

    def test_inplace_mutation_and_rebind_invalidation_on_fast_view_path(self):
        q0 = torch.randn(1, 512, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        k0 = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        v0 = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        q, k, v = q0.transpose(1, 2), k0.transpose(1, 2), v0.transpose(1, 2)
        jt.sync_all(True)
        with torch.no_grad():
            # Warm the inference route
            o1 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).clone()
            jt.sync_all(True)
            # In-place mutation through base tensor
            v0.mul_(2.0)
            o2 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).clone()
            jt.sync_all(True)
            diff_mul = (o2.float() - 2.0 * o1.float()).abs().max().item()
            self.assertLess(diff_mul, 0.05)

            # In-place setitem through transpose view
            v[:, :, :, :] = 0.0
            o3 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).clone()
            jt.sync_all(True)
            self.assertEqual(o3.float().abs().max().item(), 0.0)

            # Rebind base.data: view q/v must stay attached to old buffer, not new data
            v0.data = torch.ones(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16)
            o4 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).clone()
            jt.sync_all(True)
            self.assertEqual(o4.float().abs().max().item(), 0.0)

    def test_autograd_partial_requires_grad_hooks_and_retains_grad(self):
        # Partial requires_grad (only K requires grad)
        q, k, v = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, True, True, True, False)
        k = k.detach().requires_grad_(True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        (dk,) = torch.autograd.grad(o, (k,), do)
        jt.sync_all(True)
        _, _, rdk, _ = _fp64_sdpa_fwd_bwd(q, k, v, do, True)
        self.assertLess(_rel_err(dk, rdk), 0.025)

        # Gradient hook + retains_grad on view tensors must still fire on warm route
        q0 = (torch.randn(1, 512, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        k0 = (torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        v0 = (torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        qh, kh, vh = q0.transpose(1, 2), k0.transpose(1, 2), v0.transpose(1, 2)
        qh.retain_grad()
        hook_calls = []
        qh.register_hook(lambda g: (hook_calls.append(tuple(g.shape)), g * 2.0)[1])
        o2 = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, enable_gqa=True)
        o2.backward(do)
        jt.sync_all(True)
        self.assertEqual(hook_calls, [(1, 16, 512, 128)])
        self.assertIsNotNone(qh.grad)
        self.assertIsNotNone(q0.grad)

    def test_masks_dropout_fp32_and_route_invalidation_toggles(self):
        # 1) Explicit bool mask & additive float mask (including a fully masked row)
        q, k, v = _make_qkv(1, 8, 4, 128, 128, 128, torch.bfloat16, True, True, True, True)
        do = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        bmask = torch.tril(torch.ones(128, 128, device="cuda", dtype=torch.bool))
        o_bm = F.scaled_dot_product_attention(q, k, v, attn_mask=bmask, enable_gqa=True)
        dq_bm, dk_bm, dv_bm = torch.autograd.grad(o_bm, (q, k, v), do)
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, False, attn_mask=bmask)
        self.assertLess(_rel_err(o_bm, ro), 0.03)
        self.assertLess(_rel_err(dq_bm, rdq), 0.03)

        amask = torch.zeros(1, 1, 128, 128, device="cuda", dtype=torch.bfloat16)
        amask[:, :, :, 64:] = -1.5
        o_am = F.scaled_dot_product_attention(q, k, v, attn_mask=amask, enable_gqa=True)
        dq_am, _, _ = torch.autograd.grad(o_am, (q, k, v), do)
        jt.sync_all(True)
        ro_a, rdq_a, _, _ = _fp64_sdpa_fwd_bwd(q, k, v, do, False, attn_mask=amask)
        self.assertLess(_rel_err(o_am, ro_a), 0.03)
        self.assertLess(_rel_err(dq_am, rdq_a), 0.03)

        # 2) Dropout > 0 runs cleanly without hitting no-dropout fast path
        o_dp = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1, is_causal=True, enable_gqa=True)
        dq_dp, dk_dp, dv_dp = torch.autograd.grad(o_dp, (q, k, v), do)
        jt.sync_all(True)
        self.assertTrue(torch.isfinite(o_dp).all().item())
        self.assertTrue(torch.isfinite(dq_dp).all().item())

        # 3) FP32 fallback numerical parity
        qf, kf, vf = _make_qkv(1, 4, 2, 128, 128, 128, torch.float32, True, True, True, True)
        dof = torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.float32) * 0.5
        of = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True, enable_gqa=True)
        dqf, dkf, dvf = torch.autograd.grad(of, (qf, kf, vf), dof)
        jt.sync_all(True)
        rof, rdqf, rdkf, rdvf = _fp64_sdpa_fwd_bwd(qf, kf, vf, dof, True)
        self.assertLess(_rel_err(of, rof), 1e-4)
        self.assertLess(_rel_err(dqf, rdqf), 1e-4)
        self.assertLess(_rel_err(dkf, rdkf), 1e-4)
        self.assertLess(_rel_err(dvf, rdvf), 1e-4)

        # 4) Deterministic algorithms toggle invalidates fast training route cleanly
        q2, k2, v2 = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, True, True, True, True)
        do2 = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        o_warm = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True, enable_gqa=True)
        torch.autograd.grad(o_warm, (q2, k2, v2), do2)
        jt.sync_all(True)
        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            o_d1 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True, enable_gqa=True)
            g1 = torch.autograd.grad(o_d1, (q2, k2, v2), do2)
            o_d2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True, enable_gqa=True)
            g2 = torch.autograd.grad(o_d2, (q2, k2, v2), do2)
            jt.sync_all(True)
            self.assertEqual((o_d1 - o_d2).abs().max().item(), 0.0)
            for a, b_g in zip(g1, g2):
                self.assertEqual((a - b_g).abs().max().item(), 0.0)
        finally:
            torch.use_deterministic_algorithms(prev_det)

        # 5) training_min_scores env cache invalidation
        from jittor.compat.shim.backends import flash_attention as fa_loader
        prev_env = os.environ.get("JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES")
        try:
            os.environ["JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES"] = "12345"
            self.assertEqual(fa_loader.training_min_scores(), 12345)
            os.environ["JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES"] = "0"
            self.assertEqual(fa_loader.training_min_scores(), 0)
        finally:
            if prev_env is None:
                os.environ.pop("JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES", None)
            else:
                os.environ["JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES"] = prev_env

    def test_step_capture_and_zero_vram_leak(self):
        # Verify StepCapture replays cleanly with mutated inputs and updates outputs across replays.
        from jittor._runtime import step_capture
        q, k, v = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, True, True, True, True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5

        def _step(qi, ki, vi, doi):
            o = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(o, (qi, ki, vi), doi)
            return o, dq, dk, dv

        cap = step_capture.StepCapture(_step)
        for step_idx in range(6):
            q_s, k_s, v_s = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, True, True, True, True)
            do_s = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * (0.3 + 0.1 * step_idx)
            jt.sync([q_s, k_s, v_s, do_s], True)
            res = cap(q_s, k_s, v_s, do_s)
            ref = _step(q_s, k_s, v_s, do_s)
            jt.sync_all(True)
            for a, b_r in zip(res, ref):
                self.assertLess((a.float() - b_r.float()).abs().max().item(), 0.02)
        self.assertGreater(
            cap.stats.get("replayed", 0) + cap.stats.get("graph", 0), 0,
            f"Expected StepCapture replayed/graph hits, stats={cap.stats}",
        )
        del cap

        # Verify zero VRAM & hold-var leak across repeated warm fwd+bwd steps
        gc.collect()
        jt.gc()
        jt.sync_all(True)
        base_mem = torch.cuda.memory_allocated()
        for _ in range(15):
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(o, (q, k, v), do)
            jt.sync_all(True)
            del o, dq, dk, dv
        gc.collect()
        jt.gc()
        jt.sync_all(True)
        end_mem = torch.cuda.memory_allocated()
        self.assertEqual(end_mem - base_mem, 0)


    def test_eager_fa2_d128_direct_hits_parameter_and_backward_dot_api(self):
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native eager FA2 D=128")
        from jittor.backends.cuda.kernels.nn import fa2_bwd_cuda as fb

        mod = fb._load_eager_module()
        self.assertIsNotNone(mod)
        self.assertTrue(mod.stream_hooks_ready())

        # Warm routes first so _ROUTES fast path is active
        q, k, v = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, False, False, False, True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        jt.sync_all(True)
        for _ in range(2):
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            torch.autograd.grad(o, (q, k, v), do)
            jt.sync_all(True)

        fwd_hits = [0]
        bwd_hits = [0]
        orig_fwd = fb._EAGER_LAUNCH_FWD[0]
        orig_bwd = fb._EAGER_LAUNCH_BWD[0]

        def _wrap_fwd(*a):
            res = orig_fwd(*a)
            if res:
                fwd_hits[0] += 1
            return res

        def _wrap_bwd(*a):
            res = orig_bwd(*a)
            if res:
                bwd_hits[0] += 1
            return res

        try:
            fb._EAGER_LAUNCH_FWD[0] = _wrap_fwd
            fb._EAGER_LAUNCH_BWD[0] = _wrap_bwd

            # 1) Training eager fwd via SDPA + autograd parity (SPLIT_M=2 GQA causal, BHSD)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(o, (q, k, v), do)
            jt.sync_all(True)
            self.assertGreaterEqual(fwd_hits[0], 1)
            self.assertIs(type(o), torch.Tensor)
            self.assertIs(type(dq), torch.Tensor)
            ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, True)
            for actual, ref in ((o, ro), (dq, rdq), (dk, rdk), (dv, rdv)):
                self.assertLess(_rel_err(actual, ref), 0.025)

            # 1b) Direct eager bwd hit with all 6 finished CUDA inputs (works with or without VJP direct seed)
            bwd_before = bwd_hits[0]
            oe, lsee = fb.fa2_d128_eager_fwd_bf16(
                q.detach(), k.detach(), v.detach(), 128 ** -0.5, True,
                False, False, False, False, True, torch.Tensor, (1, 16, 512, 8, 512),
            )
            dqe, dke, dve = fb.fa2_d128_backward(
                q.detach(), k.detach(), v.detach(), oe, do, lsee,
                128 ** -0.5, True, False, False, False, False, dims=(1, 16, 512, 8, 512),
            )
            jt.sync_all(True)
            self.assertGreater(bwd_hits[0], bwd_before)
            self.assertIs(type(dqe), torch.Tensor)
            for actual, ref in ((oe, ro), (dqe, rdq), (dke, rdk), (dve, rdv)):
                self.assertLess(_rel_err(actual, ref), 0.025)

            # 2) Inference eager fwd (return_stats=False) + SDPA no_grad parity
            fwd_before = fwd_hits[0]
            with torch.no_grad():
                qi, ki, vi = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, False, False, False, False)
                jt.sync_all(True)
                oi_e, lse_none = fb.fa2_d128_eager_fwd_bf16(
                    qi, ki, vi, 128 ** -0.5, True,
                    False, False, False, False, False, torch.Tensor, (1, 16, 512, 8, 512),
                )
                self.assertIsNone(lse_none)
                for _ in range(2):
                    oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=True)
                jt.sync_all(True)
            self.assertGreater(fwd_hits[0], fwd_before)
            self.assertIs(type(oi_e), torch.Tensor)
            self.assertIs(type(oi), torch.Tensor)
            roi, _, _, _ = _fp64_sdpa_fwd_bwd(qi, ki, vi, do, True)
            self.assertLess(_rel_err(oi_e, roi), 0.025)
            self.assertLess(_rel_err(oi, roi), 0.025)

            # 3) torch.nn.Parameter inputs + .backward() API -> outputs must be plain torch.Tensor
            qp = torch.nn.Parameter((torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5).detach())
            kp = torch.nn.Parameter((torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5).detach())
            vp = torch.nn.Parameter((torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5).detach())
            jt.sync_all(True)
            op = F.scaled_dot_product_attention(qp, kp, vp, is_causal=True, enable_gqa=True)
            self.assertIs(type(op), torch.Tensor)
            self.assertNotIsInstance(op, torch.nn.Parameter)
            (op * do).sum().backward()
            jt.sync_all(True)
            self.assertIs(type(qp.grad), torch.Tensor)
            rop, rdqp, rdkp, rdvp = _fp64_sdpa_fwd_bwd(qp, kp, vp, do, True)
            self.assertLess(_rel_err(op, rop), 0.025)
            self.assertLess(_rel_err(qp.grad, rdqp), 0.025)
            self.assertLess(_rel_err(kp.grad, rdkp), 0.025)
            self.assertLess(_rel_err(vp.grad, rdvp), 0.025)

            # 4) Partial requires_grad (only Q requires grad; K/V frozen)
            kf = kp.detach()
            vf = vp.detach()
            qp.grad = None
            jt.sync_all(True)
            op_part = F.scaled_dot_product_attention(qp, kf, vf, is_causal=True, enable_gqa=True)
            self.assertTrue(op_part.requires_grad)
            (dq_only,) = torch.autograd.grad(op_part, (qp,), do)
            jt.sync_all(True)
            self.assertLess(_rel_err(dq_only, rdqp), 0.025)
        finally:
            fb._EAGER_LAUNCH_FWD[0] = orig_fwd
            fb._EAGER_LAUNCH_BWD[0] = orig_bwd

    def test_eager_fallback_on_unfinished_inputs_offset_keep_graph_and_user_stream(self):
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native eager FA2 D=128")
        from jittor.backends.cuda.kernels.nn import fa2_bwd_cuda as fb

        # Warm eager module
        self.assertIsNotNone(fb._load_eager_module())

        q0, k0, v0 = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, False, False, False, True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        jt.sync_all(True)

        # 1) Unfinished lazy inputs fall back cleanly to jt.code with exact parity
        q_lazy = (q0 + 0.0).detach().requires_grad_(True)
        k_lazy = (k0 + 0.0).detach().requires_grad_(True)
        v_lazy = (v0 + 0.0).detach().requires_grad_(True)
        o_lazy = F.scaled_dot_product_attention(q_lazy, k_lazy, v_lazy, is_causal=True, enable_gqa=True)
        dq_l, dk_l, dv_l = torch.autograd.grad(o_lazy, (q_lazy, k_lazy, v_lazy), do)
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q0, k0, v0, do, True)
        for actual, ref in ((o_lazy, ro), (dq_l, rdq), (dk_l, rdk), (dv_l, rdv)):
            self.assertLess(_rel_err(actual, ref), 0.025)

        # 2) Non-zero storage offset slice falls back cleanly
        q_big = torch.randn(1, 16, 544, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        k_big = torch.randn(1, 8, 544, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        v_big = torch.randn(1, 8, 544, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        jt.sync_all(True)
        q_off = q_big[:, :, 16:528, :].detach().requires_grad_(True)
        k_off = k_big[:, :, 16:528, :].detach().requires_grad_(True)
        v_off = v_big[:, :, 16:528, :].detach().requires_grad_(True)
        o_off = F.scaled_dot_product_attention(q_off, k_off, v_off, is_causal=True, enable_gqa=True)
        dq_o, dk_o, dv_o = torch.autograd.grad(o_off, (q_off, k_off, v_off), do)
        jt.sync_all(True)
        ro2, rdq2, rdk2, rdv2 = _fp64_sdpa_fwd_bwd(q_off, k_off, v_off, do, True)
        for actual, ref in ((o_off, ro2), (dq_o, rdq2), (dk_o, rdk2), (dv_o, rdv2)):
            self.assertLess(_rel_err(actual, ref), 0.025)

        # 3) Custom user torch.cuda.Stream bypasses eager launch safely (enter_eager_stream returns False)
        orig_fwd = fb._EAGER_LAUNCH_FWD[0]
        orig_bwd = fb._EAGER_LAUNCH_BWD[0]
        stream_eager_ok = [0]

        def _chk_fwd(*a):
            r = orig_fwd(*a)
            if r:
                stream_eager_ok[0] += 1
            return r

        def _chk_bwd(*a):
            r = orig_bwd(*a)
            if r:
                stream_eager_ok[0] += 1
            return r

        try:
            fb._EAGER_LAUNCH_FWD[0] = _chk_fwd
            fb._EAGER_LAUNCH_BWD[0] = _chk_bwd
            user_stream = torch.cuda.Stream()
            with torch.cuda.stream(user_stream):
                o_s = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True, enable_gqa=True)
                dq_s, dk_s, dv_s = torch.autograd.grad(o_s, (q0, k0, v0), do)
            user_stream.synchronize()
            jt.sync_all(True)
            self.assertEqual(stream_eager_ok[0], 0)
            for actual, ref in ((o_s, ro), (dq_s, rdq), (dk_s, rdk), (dv_s, rdv)):
                self.assertLess(_rel_err(actual, ref), 0.025)

            # 4) keep_graph=1 bypasses eager launch cleanly
            with jt.flag_scope(keep_graph=1):
                o_kg = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True, enable_gqa=True)
                dq_kg, dk_kg, dv_kg = torch.autograd.grad(o_kg, (q0, k0, v0), do)
                jt.sync_all(True)
            self.assertEqual(stream_eager_ok[0], 0)
            for actual, ref in ((o_kg, ro), (dq_kg, rdq), (dk_kg, rdk), (dv_kg, rdv)):
                self.assertLess(_rel_err(actual, ref), 0.025)
        finally:
            fb._EAGER_LAUNCH_FWD[0] = orig_fwd
            fb._EAGER_LAUNCH_BWD[0] = orig_bwd

    def test_eager_cross_thread_and_empty_cache_safety(self):
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native eager FA2 D=128")
        import threading

        q, k, v = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, False, False, False, True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, True)

        # Warm on main thread
        o0 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.autograd.grad(o0, (q, k, v), do)
        jt.sync_all(True)

        # Run on a worker thread (verifies backend_compute_stream_acquire/release handoff)
        box = {}
        def _worker():
            try:
                ow = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                dqw, dkw, dvw = torch.autograd.grad(ow, (q, k, v), do)
                jt.sync_all(True)
                box["res"] = (ow, dqw, dkw, dvw)
            except BaseException as exc:
                box["err"] = exc

        th = threading.Thread(target=_worker)
        th.start()
        th.join()
        if "err" in box:
            raise box["err"]
        for actual, ref in zip(box["res"], (ro, rdq, rdk, rdv)):
            self.assertLess(_rel_err(actual, ref), 0.025)
        del box, o0

        # Repeated eager steps + torch.cuda.empty_cache() leaves 0 B leaked
        gc.collect()
        jt.gc()
        torch.cuda.empty_cache()
        jt.sync_all(True)
        base_alloc = torch.cuda.memory_allocated()
        for _ in range(25):
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(o, (q, k, v), do)
            jt.sync_all(True)
            del o, dq, dk, dv
        gc.collect()
        jt.gc()
        torch.cuda.empty_cache()
        jt.sync_all(True)
        self.assertEqual(torch.cuda.memory_allocated() - base_alloc, 0)

    def test_eager_fa2_rejects_cpu_materialized_cuda_storage_fwd_and_all_6_bwd_inputs(self):
        """Astra P0-3: CPU-materialized CUDA tensor (location()==cpu, device_id==0) must be rejected."""
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native eager FA2 D=128")
        from jittor.backends.cuda.kernels.nn import fa2_bwd_cuda as fb

        mod = fb._load_eager_module()
        self.assertIsNotNone(mod)
        self.assertTrue(mod.stream_hooks_ready())

        b, hq, hkv, s, d = 1, 16, 4, 256, 128
        q, k, v = _make_qkv(b, hq, hkv, s, s, d, torch.bfloat16, False, False, False, True)
        do = torch.randn(b, hq, s, d, device="cuda", dtype=torch.bfloat16) * 0.5
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, True)

        def _force_host_materialized(t):
            # Accessing .data on a Jittor Var migrates storage to host while retaining
            # device_id == 0 and is_finished == True (exact Astra P0-3 repro).
            _ = jt.Var.data.__get__(t, jt.Var)
            self.assertEqual(t.location(), "cpu")
            self.assertEqual(t.device_id, 0)
            self.assertTrue(t.is_finished)
            return t

        # 1) Eager forward must reject CPU-materialized Q (and K, V) and return None
        for target_idx in range(3):
            inputs = [
                torch.randn(b, hq, s, d, device="cuda", dtype=torch.bfloat16) * 0.5,
                torch.randn(b, hkv, s, d, device="cuda", dtype=torch.bfloat16) * 0.5,
                torch.randn(b, hkv, s, d, device="cuda", dtype=torch.bfloat16) * 0.5,
            ]
            jt.sync_all(True)
            _force_host_materialized(inputs[target_idx])
            res = fb.fa2_d128_eager_fwd_bf16(
                inputs[0], inputs[1], inputs[2], d ** -0.5, True,
                False, False, False, False, True, torch.Tensor, (b, hq, s, hkv, s),
            )
            self.assertIsNone(res, f"eager fwd accepted CPU-resident input {target_idx}")

        # 2) End-to-end SDPA with CPU-materialized Q must fall back safely and match FP64
        q_host = q.detach().clone().requires_grad_(True)
        k_dev = k.detach().clone().requires_grad_(True)
        v_dev = v.detach().clone().requires_grad_(True)
        jt.sync_all(True)
        _force_host_materialized(q_host)
        eager_fwd_ok = [0]
        orig_fwd = fb._EAGER_LAUNCH_FWD[0]

        def _spy_fwd(*a):
            r = orig_fwd(*a)
            if r:
                eager_fwd_ok[0] += 1
            return r

        try:
            fb._EAGER_LAUNCH_FWD[0] = _spy_fwd
            out_fb = F.scaled_dot_product_attention(q_host, k_dev, v_dev, is_causal=True, enable_gqa=True)
            dq_fb, dk_fb, dv_fb = torch.autograd.grad(out_fb, (q_host, k_dev, v_dev), do)
            jt.sync_all(True)
        finally:
            fb._EAGER_LAUNCH_FWD[0] = orig_fwd
        self.assertEqual(eager_fwd_ok[0], 0)
        for actual, ref in ((out_fb, ro), (dq_fb, rdq), (dk_fb, rdk), (dv_fb, rdv)):
            self.assertLess(_rel_err(actual, ref), 0.025)

        # 3) Eager backward must reject CPU-materialized storage across ALL 6 inputs
        #    (q, k, v, o, grad_out, stats) directly at launch_bwd_d128 and still compute exact grads
        out_ref, stats_ref = fb.fa2_d128_eager_fwd_bf16(
            q.detach(), k.detach(), v.detach(), d ** -0.5, True,
            False, False, False, False, True, torch.Tensor, (b, hq, s, hkv, s),
        )
        jt.sync_all(True)
        for bad_idx in range(6):
            bwd_in = [
                q.detach().clone(),
                k.detach().clone(),
                v.detach().clone(),
                out_ref.detach().clone(),
                do.detach().clone(),
                stats_ref.detach().clone(),
            ]
            jt.sync_all(True)
            _force_host_materialized(bwd_in[bad_idx])
            # Direct C++ eager launch check must return False
            dq_buf = torch.empty_like(bwd_in[0])
            dk_buf = torch.empty_like(bwd_in[1])
            dv_buf = torch.empty_like(bwd_in[2])
            ws_buf = jt.empty((64 * 1024 * 1024,), dtype="uint8").cuda()
            jt.sync_all(True)
            ok = mod.launch_bwd_d128(
                bwd_in[0].var_ptr, bwd_in[1].var_ptr, bwd_in[2].var_ptr,
                bwd_in[3].var_ptr, bwd_in[4].var_ptr, bwd_in[5].var_ptr,
                dq_buf.var_ptr, dk_buf.var_ptr, dv_buf.var_ptr, ws_buf.var_ptr, ws_buf.nbytes,
                b, hq, hkv, s, s,
                False, False, False, False,
                True, True, True, 1, True, d ** -0.5, 0,
            )
            self.assertFalse(ok, f"launch_bwd_d128 accepted CPU-resident input {bad_idx}")
            # High-level fa2_d128_backward must fall back cleanly to jt.code and match FP64
            dq_g, dk_g, dv_g = fb.fa2_d128_backward(
                bwd_in[0], bwd_in[1], bwd_in[2], bwd_in[3], bwd_in[4], bwd_in[5],
                d ** -0.5, True, False, False, False, False, dims=(b, hq, s, hkv, s),
            )
            jt.sync_all(True)
            for actual, ref in ((dq_g, rdq), (dk_g, rdk), (dv_g, rdv)):
                self.assertLess(_rel_err(actual, ref), 0.025)

    def test_eager_fa2_concurrent_async_executor_serialization(self):
        """Astra P1-3: concurrent host eager FA2 submission & async executor work stay serialized."""
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native eager FA2 D=128")
        import threading

        q, k, v = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, False, False, False, True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        a = torch.randn(256, 256, device="cuda", dtype=torch.float32)
        b_mat = torch.randn(256, 256, device="cuda", dtype=torch.float32)
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, True)
        ref_mm = (a @ b_mat).cpu().numpy()

        # Warm caches before concurrent stress
        o0 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.autograd.grad(o0, (q, k, v), do)
        jt.sync_all(True)

        errors = []
        stop = threading.Event()

        def _bg_executor_worker():
            try:
                for _ in range(20):
                    if stop.is_set():
                        break
                    c = a @ b_mat
                    c = c + 0.0
                    c.sync(False)
                    val = c.cpu().numpy()
                    if not np.allclose(val, ref_mm, atol=1e-3, rtol=1e-3):
                        errors.append(AssertionError("bg matmul mismatch under concurrent eager FA2"))
                        break
            except BaseException as exc:
                errors.append(exc)

        th = threading.Thread(target=_bg_executor_worker)
        th.start()
        try:
            for _ in range(15):
                ow = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                dqw, dkw, dvw = torch.autograd.grad(ow, (q, k, v), do)
                jt.sync_all(True)
                for actual, ref in ((ow, ro), (dqw, rdq), (dkw, rdk), (dvw, rdv)):
                    self.assertLess(_rel_err(actual, ref), 0.025)
        finally:
            stop.set()
            th.join()
        if errors:
            raise errors[0]

    def test_fa2_d128_grid_y_bounds_reject_oversized_skv_cleanly(self):
        """Astra P1-4: Skv >= 4,194,241 (n_tiles > 65535) must be cleanly rejected with overflow-safe math."""
        from types import SimpleNamespace
        from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca, fa2_bwd_cuda as fb

        # Boundary checks: 65535 * 64 = 4,194,240 is max valid Skv; 4,194,241 exceeds grid.y max
        self.assertTrue(fb.fa2_d128_bwd_shape_supported(1, 1, 3072, 1, 4194240))
        self.assertFalse(fb.fa2_d128_bwd_shape_supported(1, 1, 3072, 1, 4194241))
        self.assertFalse(fb.fa2_d128_bwd_shape_supported(1, 1, 3072, 1, 4194305))
        self.assertFalse(fb.fa2_d128_bwd_shape_supported(1, 1, 128, 1, (1 << 31) - 1))
        self.assertFalse(fb.fa2_d128_bwd_shape_supported(1 << 20, 4096, 128, 4096, 128))

        # Arch-independent direct Python fa2_d128_backward must raise ValueError cleanly on any GPU
        tiny = torch.zeros((1, 1, 128, 128), device="cuda", dtype=torch.bfloat16)
        tiny_lse = torch.zeros((1, 1, 128, 1), device="cuda", dtype=torch.float32)
        jt.sync_all(True)
        with self.assertRaises(ValueError):
            fb.fa2_d128_backward(
                tiny, tiny, tiny, tiny, tiny, tiny_lse,
                128 ** -0.5, False, False, False, False, False,
                dims=(1, 1, 3072, 1, 4194241),
            )

        # SM8x-only selector & C++ eager launcher checks (skipped on Hopper SM90+ where _load_eager_module is None)
        if fb._fa2_ampere_ada_device(tiny.device_id):
            bf16 = jt.NanoString("bfloat16")
            fake_q = SimpleNamespace(shape=(1, 1, 3072, 128), dtype=bf16, device_id=tiny.device_id)
            fake_k_ok = SimpleNamespace(shape=(1, 1, 4194240, 128), dtype=bf16, device_id=tiny.device_id)
            fake_k_bad = SimpleNamespace(shape=(1, 1, 4194241, 128), dtype=bf16, device_id=tiny.device_id)
            fake_k_astra = SimpleNamespace(shape=(1, 1, 4194305, 128), dtype=bf16, device_id=tiny.device_id)
            self.assertTrue(ca._fa2_d128_bwd_supported(fake_q, fake_k_ok, fake_k_ok, None, 0))
            self.assertFalse(ca._fa2_d128_bwd_supported(fake_q, fake_k_bad, fake_k_bad, None, 0))
            self.assertFalse(ca._fa2_d128_bwd_supported(fake_q, fake_k_astra, fake_k_astra, None, 0))

            mod = fb._load_eager_module()
            self.assertIsNotNone(mod)
            ws = jt.empty((1024,), dtype="uint8").cuda()
            jt.sync_all(True)
            for bad_skv in (4194241, 4194305, (1 << 31) - 1):
                ok = mod.launch_bwd_d128(
                    tiny.var_ptr, tiny.var_ptr, tiny.var_ptr,
                    tiny.var_ptr, tiny.var_ptr, tiny_lse.var_ptr,
                    tiny.var_ptr, tiny.var_ptr, tiny.var_ptr, ws.var_ptr, ws.nbytes,
                    1, 1, 1, 3072, bad_skv,
                    False, False, False, False,
                    False, True, True, 1, False, 128 ** -0.5, tiny.device_id,
                )
                self.assertFalse(ok, f"launch_bwd_d128 must reject oversized Skv={bad_skv}")

    def test_lazy_fa2_forward_does_not_force_mid_forward_sync_bubble(self):
        """model-verl-grpo #87: lazy FA2 training forward (unfinished inputs) must not force jt.sync."""
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native FA2 D=128")
        from unittest import mock

        q, k, v = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, False, False, False, True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        jt.sync_all(True)
        # Warm route cache so _pre_fast path runs
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        jt.sync_all(True)

        # Unfinished producer (mirrors apply_rotary_pos_emb in real LLM training):
        # b * h * sq * skv = 1 * 16 * 512 * 512 = 4,194,304 == (1 << 22)
        q_lazy = q + 0.0
        k_lazy = k + 0.0
        v_lazy = v + 0.0
        sync_calls = [0]
        orig_sync = jt.sync

        def _spy_sync(*a, **kw):
            sync_calls[0] += 1
            return orig_sync(*a, **kw)

        with mock.patch.object(jt, "sync", side_effect=_spy_sync):
            out = F.scaled_dot_product_attention(q_lazy, k_lazy, v_lazy, is_causal=True, enable_gqa=True)
        self.assertEqual(sync_calls[0], 0, "Lazy FA2 forward must not issue forced per-layer jt.sync")
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, True)
        for actual, ref in ((out, ro), (dq, rdq), (dk, rdk), (dv, rdv)):
            self.assertLess(_rel_err(actual, ref), 0.025)

    def test_causal_gqa_l1024_and_l2048_select_split_head_and_match_fp64(self):
        """model-llm-train #91: causal GQA (b*hkv*n_tiles <= 256) selects split_head=True."""
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native FA2 D=128")
        from jittor.backends.cuda.kernels.nn import fa2_bwd_cuda as fb

        for seq in (1024, 2048):
            q, k, v = _make_qkv(1, 16, 8, seq, seq, 128, torch.bfloat16, False, False, False, True)
            do = torch.randn(1, 16, seq, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            jt.sync_all(True)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
            jt.sync_all(True)
            # Verify plan selected split_head=True for causal GQA at L=1024 (128 tiles) & L=2048 (256 tiles)
            pkey = (1, 16, seq, 8, seq, 128 ** -0.5, True, False, False, False, False, None, True)
            plan = fb._FA2_D128_PLAN_CACHE.get(pkey)
            self.assertIsNotNone(plan, f"Expected FA2 D=128 plan cache entry for L={seq}")
            self.assertTrue(plan[2], f"Expected split_head=True for causal GQA L={seq}")
            if seq == 1024:
                ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, True)
                for actual, ref in ((out, ro), (dq, rdq), (dk, rdk), (dv, rdv)):
                    self.assertLess(_rel_err(actual, ref), 0.025)
            else:
                # L=2048 GQA numerical check against FP32 math SDPA reference on GPU
                with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                    q_ref = q.detach().float().requires_grad_(True)
                    k_ref = k.detach().float().requires_grad_(True)
                    v_ref = v.detach().float().requires_grad_(True)
                    o_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=True, enable_gqa=True)
                    dq_ref, dk_ref, dv_ref = torch.autograd.grad(o_ref, (q_ref, k_ref, v_ref), do.float())
                    jt.sync_all(True)
                for actual, ref in ((out, o_ref), (dq, dq_ref), (dk, dk_ref), (dv, dv_ref)):
                    self.assertLess(_rel_err(actual, ref.cpu().numpy()), 0.025)

    def test_fp16_split_and_gqa_backward_cancellation_no_nan_overflow(self):
        """Astra #192 P1-1: FP16 split_m=2 & GQA split_head keep FP32 partials through reduction (no +-65504 NaN)."""
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native FA2 D=128")
        # 1) Exact Astra repro: [1, 1, 256, 128] FP16 non-causal scale=1.0, split_m=2:
        #    first 128 rows have dO=+1024, last 128 rows have dO=-1024 -> partials +-131072, exact sum dV=0.
        q = torch.ones((1, 1, 256, 128), device="cuda", dtype=torch.float16, requires_grad=True)
        k_np = np.zeros((1, 1, 256, 128), dtype=np.float16)
        k_np[0, 0, 0, :] = 1.0
        k = torch.tensor(k_np, device="cuda", dtype=torch.float16, requires_grad=True)
        v = torch.zeros((1, 1, 256, 128), device="cuda", dtype=torch.float16, requires_grad=True)
        do_np = np.empty((1, 1, 256, 128), dtype=np.float16)
        do_np[0, 0, :128, :] = 1024.0
        do_np[0, 0, 128:, :] = -1024.0
        do = torch.tensor(do_np, device="cuda", dtype=torch.float16)
        jt.sync_all(True)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=1.0)
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
        jt.sync_all(True)
        dv_np = dv.float().cpu().numpy()
        self.assertFalse(np.isnan(dv_np).any(), f"FP16 split_m=2 backward dV overflowed to NaN: {dv_np[0,0,0,:4]}")
        self.assertFalse(np.isinf(dv_np).any(), f"FP16 split_m=2 backward dV overflowed to Inf: {dv_np[0,0,0,:4]}")
        np.testing.assert_allclose(dv_np, np.zeros_like(dv_np), atol=1e-2, rtol=0.0)

        # 2) GQA split_head FP16 cancellation: 4 Q heads -> 1 KV head, heads 0..1 (+512) cancel heads 2..3 (-512)
        qg = torch.ones((1, 4, 256, 128), device="cuda", dtype=torch.float16, requires_grad=True)
        kg = torch.tensor(k_np, device="cuda", dtype=torch.float16, requires_grad=True)
        vg = torch.zeros((1, 1, 256, 128), device="cuda", dtype=torch.float16, requires_grad=True)
        dog_np = np.empty((1, 4, 256, 128), dtype=np.float16)
        dog_np[0, :2, :, :] = 512.0
        dog_np[0, 2:, :, :] = -512.0
        dog = torch.tensor(dog_np, device="cuda", dtype=torch.float16)
        jt.sync_all(True)
        og = F.scaled_dot_product_attention(qg, kg, vg, is_causal=False, scale=1.0, enable_gqa=True)
        dqg, dkg, dvg = torch.autograd.grad(og, (qg, kg, vg), dog)
        jt.sync_all(True)
        dvg_np = dvg.float().cpu().numpy()
        self.assertFalse(np.isnan(dvg_np).any(), "FP16 GQA split_head dV overflowed to NaN")
        self.assertFalse(np.isinf(dvg_np).any(), "FP16 GQA split_head dV overflowed to Inf")
        np.testing.assert_allclose(dvg_np, np.zeros_like(dvg_np), atol=1e-2, rtol=0.0)

    def test_nvcc_arch_target_selection_filters_unsupported_visible_sm(self):
        """Astra #201 P1-2: visible SM89 on CUDA 11.7 nvcc ([80, 86]) must not emit sm_89."""
        from types import SimpleNamespace
        from jittor.backends.cuda.kernels.nn import fa2_bwd_cuda as fb

        fake_cuda117 = SimpleNamespace(query_nvcc_archs=lambda _nvcc: [75, 80, 86])
        native, ptx = fb._select_eager_nvcc_targets({89}, "/fake/nvcc", fake_cuda117)
        self.assertEqual(native, ())
        self.assertEqual(ptx, 80)

        native2, ptx2 = fb._select_eager_nvcc_targets({86, 89}, "/fake/nvcc", fake_cuda117)
        self.assertEqual(native2, (86,))
        self.assertEqual(ptx2, 80)

        fake_cuda12 = SimpleNamespace(query_nvcc_archs=lambda _nvcc: [75, 80, 86, 89, 90])
        native3, ptx3 = fb._select_eager_nvcc_targets({89}, "/fake/nvcc", fake_cuda12)
        self.assertEqual(native3, (89,))
        self.assertEqual(ptx3, 80)

        # Conservative PTX-only fallback when query_nvcc_archs returns empty or raises (Astra #207 P2)
        fake_empty = SimpleNamespace(query_nvcc_archs=lambda _nvcc: [])
        native4, ptx4 = fb._select_eager_nvcc_targets({89}, "/fake/nvcc", fake_empty)
        self.assertEqual(native4, ())
        self.assertEqual(ptx4, 80)

        def _boom(_nvcc):
            raise RuntimeError("nvcc probe failed")
        fake_raise = SimpleNamespace(query_nvcc_archs=_boom)
        native5, ptx5 = fb._select_eager_nvcc_targets({86, 89}, "/fake/nvcc", fake_raise)
        self.assertEqual(native5, ())
        self.assertEqual(ptx5, 80)


    def test_eager_c_abi_rejects_undersized_buffers(self):
        """Verifier P1 #143: jittor_cuda_eager_launch enforces in_min_bytes/out_min_bytes."""
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native FA2 D=128")
        from jittor.backends.cuda.kernels.nn import fa2_bwd_cuda as fb

        mod = fb._load_eager_module()
        self.assertIsNotNone(mod)
        self.assertTrue(mod.stream_hooks_ready())

        tiny = jt.zeros((16,), dtype="bfloat16")
        q = jt.randn((1, 2, 32, 128)).cast("bfloat16")
        k = jt.randn((1, 2, 32, 128)).cast("bfloat16")
        v = jt.randn((1, 2, 32, 128)).cast("bfloat16")
        o = jt.zeros((1, 2, 32, 128), dtype="bfloat16")
        lse = jt.zeros((1, 2, 32, 1), dtype="float32")
        do = jt.randn((1, 2, 32, 128)).cast("bfloat16")
        dq = jt.zeros((1, 2, 32, 128), dtype="bfloat16")
        dk = jt.zeros((1, 2, 32, 128), dtype="bfloat16")
        dv = jt.zeros((1, 2, 32, 128), dtype="bfloat16")
        ws = jt.zeros((1024 * 1024,), dtype="uint8")
        jt.sync([tiny, q, k, v, o, lse, do, dq, dk, dv, ws], True)

        # Undersized q / o / lse in fwd must decline cleanly (False).
        self.assertFalse(mod.launch_fwd_bf16(
            tiny.var_ptr, k.var_ptr, v.var_ptr, o.var_ptr, lse.var_ptr,
            1, 2, 2, 32, 32, False, False, False, False, True, 0.125, 0))
        self.assertFalse(mod.launch_fwd_bf16(
            q.var_ptr, k.var_ptr, v.var_ptr, tiny.var_ptr, lse.var_ptr,
            1, 2, 2, 32, 32, False, False, False, False, True, 0.125, 0))
        self.assertFalse(mod.launch_fwd_bf16(
            q.var_ptr, k.var_ptr, v.var_ptr, o.var_ptr, tiny.var_ptr,
            1, 2, 2, 32, 32, False, False, False, False, True, 0.125, 0))

        # Undersized input / output / workspace in bwd must decline cleanly (False).
        self.assertFalse(mod.launch_bwd_d128(
            tiny.var_ptr, k.var_ptr, v.var_ptr, o.var_ptr, do.var_ptr, lse.var_ptr,
            dq.var_ptr, dk.var_ptr, dv.var_ptr, ws.var_ptr, 1024 * 1024,
            1, 2, 2, 32, 32, False, False, False, False, True, True, False, 1, False, 0.088, 0))
        self.assertFalse(mod.launch_bwd_d128(
            q.var_ptr, k.var_ptr, v.var_ptr, o.var_ptr, do.var_ptr, lse.var_ptr,
            tiny.var_ptr, dk.var_ptr, dv.var_ptr, ws.var_ptr, 1024 * 1024,
            1, 2, 2, 32, 32, False, False, False, False, True, True, False, 1, False, 0.088, 0))
        self.assertFalse(mod.launch_bwd_d128(
            q.var_ptr, k.var_ptr, v.var_ptr, o.var_ptr, do.var_ptr, lse.var_ptr,
            dq.var_ptr, dk.var_ptr, dv.var_ptr, tiny.var_ptr, 1024 * 1024,
            1, 2, 2, 32, 32, False, False, False, False, True, True, False, 1, False, 0.088, 0))
        self.assertFalse(mod.launch_bwd_d128(
            q.var_ptr, k.var_ptr, v.var_ptr, o.var_ptr, do.var_ptr, lse.var_ptr,
            dq.var_ptr, dk.var_ptr, dv.var_ptr, ws.var_ptr, 64,
            1, 2, 2, 32, 32, False, False, False, False, True, True, False, 1, False, 0.088, 0))

        # Astra P0-1: inconsistent GQA/split launch modes must be rejected cleanly (False).
        k_gqa = jt.zeros((1, 1, 32, 128), dtype="bfloat16")
        v_gqa = jt.zeros((1, 1, 32, 128), dtype="bfloat16")
        dk_gqa = jt.zeros((1, 1, 32, 128), dtype="bfloat16")
        dv_gqa = jt.zeros((1, 1, 32, 128), dtype="bfloat16")
        jt.sync([k_gqa, v_gqa, dk_gqa, dv_gqa], True)
        # Hq=2, Hkv=1, split_head=True, split_m=1, reduce_dkv=False -> would write Hq heads into Hkv buffer
        self.assertFalse(mod.launch_bwd_d128(
            q.var_ptr, k_gqa.var_ptr, v_gqa.var_ptr, o.var_ptr, do.var_ptr, lse.var_ptr,
            dq.var_ptr, dk_gqa.var_ptr, dv_gqa.var_ptr, ws.var_ptr, 1024 * 1024,
            1, 2, 1, 32, 32, False, False, False, False, True, True, True, 1, False, 0.088, 0))
        # split_m=2 without split_head/reduce_dkv -> invalid
        self.assertFalse(mod.launch_bwd_d128(
            q.var_ptr, k.var_ptr, v.var_ptr, o.var_ptr, do.var_ptr, lse.var_ptr,
            dq.var_ptr, dk.var_ptr, dv.var_ptr, ws.var_ptr, 1024 * 1024,
            1, 2, 2, 32, 32, False, False, False, False, True, True, False, 2, False, 0.088, 0))
        self.assertFalse(mod.launch_bwd_d128(
            q.var_ptr, k.var_ptr, v.var_ptr, o.var_ptr, do.var_ptr, lse.var_ptr,
            dq.var_ptr, dk.var_ptr, dv.var_ptr, ws.var_ptr, 1024 * 1024,
            1, 2, 2, 32, 32, False, False, False, False, True, True, True, 2, False, 0.088, 0))

    def test_fast_training_phys_resolve_validates_placement_and_dtype(self):
        """Verifier P1 #143: _fast_training_phys_resolve checks pb/dev/dtype on view bases."""
        from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca

        base = jt.randn((1, 32, 4, 128)).cast("bfloat16")
        jt.sync([base], True)
        t = base.transpose((0, 2, 1, 3))
        # Matching dtype/pb/dev resolves cleanly to base, seq_major=True.
        phys, seq_m = ca._fast_training_phys_resolve(
            t, (1, 4, 32, 128), dt=t.dtype, pb=t.placement_backend, dev=t.device_id)
        self.assertIs(phys, base)
        self.assertTrue(seq_m)
        # Mismatched placement backend or device id or dtype must reject cleanly.
        phys_pb, _ = ca._fast_training_phys_resolve(
            t, (1, 4, 32, 128), dt=t.dtype, pb=0 if t.placement_backend != 0 else 2, dev=t.device_id)
        self.assertIsNone(phys_pb)
        phys_dev, _ = ca._fast_training_phys_resolve(
            t, (1, 4, 32, 128), dt=t.dtype, pb=t.placement_backend, dev=t.device_id + 1)
        self.assertIsNone(phys_dev)
        phys_dt, _ = ca._fast_training_phys_resolve(
            t, (1, 4, 32, 128), dt=jt.core.NanoString("float16"), pb=t.placement_backend, dev=t.device_id)
        self.assertIsNone(phys_dt)

if __name__ == "__main__":
    unittest.main()
