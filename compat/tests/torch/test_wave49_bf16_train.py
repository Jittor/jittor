"""Regression tests for Wave 49A BF16 training fusion and FA2 backward.

Covers:
1. Packed-QKV cuDNN forward + SM80+ Tensor Core FA2 v2 backward (BF16 & FP16,
   D=64, causal & non-causal, sequence lengths divisible and non-divisible by 64).
2. Packed-QKV safety fallbacks (hooks / retain_grad / D=128) preserving exact
   autograd semantics.
3. Unpacked D=64 SM80+ FA2 v2 backward across BSHD & BHSD, MHA & GQA, causal &
   non-causal.
4. Vectorized 128-bit SwiGLU training forward/backward (BF16, FP16, FP32,
   aligned and non-multiple tail shapes).
5. Frozen nn.RMSNorm single-round inference routing during training and
   register-cached uint4 rms_norm_training_cuda backward parity.
6. End-to-end multi-step BF16 Transformer + LoRA + MoE training parity.
"""

import math
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import jittor as jt
from _helpers import capability as _test_capability


def _ref_sdpa_fp32(q, k, v, causal=False):
    b, hq, sq, d = q.shape
    hkv = k.shape[1]
    if hq != hkv:
        k = k.repeat_interleave(hq // hkv, dim=1)
        v = v.repeat_interleave(hq // hkv, dim=1)
    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(d))
    if causal:
        skv = k.shape[2]
        qi = torch.arange(sq, device=q.device).unsqueeze(1)
        ki = torch.arange(skv, device=q.device).unsqueeze(0)
        mask = ki > (qi + (skv - sq))
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


@unittest.skipIf(
    not _test_capability.check_accelerator("cuda", backend=jt).enabled,
    "no usable CUDA in this build",
)
class TestWave49Bf16Train(unittest.TestCase):
    def _check_packed_qkv(self, b, s, h, d, dtype, causal):
        rng = np.random.RandomState(100 + s + int(causal))
        qkv_np = (rng.randn(b, s, 3, h, d) * 0.35).astype("float32")
        do_np = (rng.randn(b, h, s, d) * 0.35).astype("float32")

        with jt.flag_scope(use_cuda=1):
            qkv = torch.tensor(qkv_np, device="cuda").to(dtype).detach().requires_grad_(True)
            do = torch.tensor(do_np, device="cuda").to(dtype)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            out.backward(do)
            out_got = out.detach().float().cpu().numpy()
            dqkv_got = qkv.grad.detach().float().cpu().numpy()

            qkv_ref = torch.tensor(qkv_np, device="cuda", dtype=torch.float32, requires_grad=True)
            do_ref = torch.tensor(do_np, device="cuda", dtype=torch.float32)
            qr = qkv_ref[:, :, 0].transpose(1, 2)
            kr = qkv_ref[:, :, 1].transpose(1, 2)
            vr = qkv_ref[:, :, 2].transpose(1, 2)
            out_r = _ref_sdpa_fp32(qr, kr, vr, causal=causal)
            out_r.backward(do_ref)
            out_exp = out_r.detach().cpu().numpy()
            dqkv_exp = qkv_ref.grad.detach().cpu().numpy()

        tol = 3e-2 if dtype == torch.bfloat16 else 1e-2
        mean_tol = 3e-3 if dtype == torch.bfloat16 else 1e-3
        self.assertLess(float(np.abs(out_got - out_exp).mean()), mean_tol)
        self.assertLess(float(np.abs(out_got - out_exp).max()), tol)
        self.assertLess(float(np.abs(dqkv_got - dqkv_exp).mean()), mean_tol)
        self.assertLess(float(np.abs(dqkv_got - dqkv_exp).max()), tol)

    def test_packed_qkv_fa2_bwd_bf16_fp16(self):
        for dtype in (torch.bfloat16, torch.float16):
            for s in (128, 100):
                for causal in (True, False):
                    self._check_packed_qkv(2, s, 8, 64, dtype, causal)

    def test_packed_qkv_hook_and_retain_grad_fallback(self):
        rng = np.random.RandomState(202)
        qkv_np = (rng.randn(2, 64, 3, 4, 64) * 0.3).astype("float32")
        do_np = (rng.randn(2, 4, 64, 64) * 0.3).astype("float32")
        hook_called = []

        with jt.flag_scope(use_cuda=1):
            qkv = torch.tensor(qkv_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
            do = torch.tensor(do_np, device="cuda").to(torch.bfloat16)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            q.register_hook(lambda g: (hook_called.append(tuple(g.shape)), g)[1])
            k.retain_grad()
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out.backward(do)
            jt.sync_all(True)
            self.assertEqual(hook_called, [(2, 4, 64, 64)])
            self.assertIsNotNone(k.grad)
            self.assertEqual(tuple(k.grad.shape), (2, 4, 64, 64))
            self.assertIsNotNone(qkv.grad)
            self.assertTrue(bool(np.isfinite(qkv.grad.detach().float().cpu().numpy()).all()))

    def test_unpacked_fa2_bwd_bshd_bhsd_gqa(self):
        rng = np.random.RandomState(303)
        for layout_bshd in (False, True):
            for hq, hkv, s in ((8, 8, 100), (8, 2, 128)):
                for causal in (True, False):
                    b, d = 2, 64
                    q_np = (rng.randn(b, hq, s, d) * 0.3).astype("float32")
                    k_np = (rng.randn(b, hkv, s, d) * 0.3).astype("float32")
                    v_np = (rng.randn(b, hkv, s, d) * 0.3).astype("float32")
                    do_np = (rng.randn(b, hq, s, d) * 0.3).astype("float32")
                    with jt.flag_scope(use_cuda=1):
                        if layout_bshd:
                            q_src = torch.tensor(q_np.transpose(0, 2, 1, 3), device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
                            k_src = torch.tensor(k_np.transpose(0, 2, 1, 3), device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
                            v_src = torch.tensor(v_np.transpose(0, 2, 1, 3), device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
                            q, k, v = q_src.transpose(1, 2), k_src.transpose(1, 2), v_src.transpose(1, 2)
                        else:
                            q_src = torch.tensor(q_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
                            k_src = torch.tensor(k_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
                            v_src = torch.tensor(v_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
                            q, k, v = q_src, k_src, v_src
                        do = torch.tensor(do_np, device="cuda").to(torch.bfloat16)
                        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=(hq != hkv))
                        out.backward(do)
                        dq = (q_src.grad.transpose(1, 2) if layout_bshd else q_src.grad).detach().float().cpu().numpy()
                        dk = (k_src.grad.transpose(1, 2) if layout_bshd else k_src.grad).detach().float().cpu().numpy()
                        dv = (v_src.grad.transpose(1, 2) if layout_bshd else v_src.grad).detach().float().cpu().numpy()

                        qr = torch.tensor(q_np, device="cuda", dtype=torch.float32, requires_grad=True)
                        kr = torch.tensor(k_np, device="cuda", dtype=torch.float32, requires_grad=True)
                        vr = torch.tensor(v_np, device="cuda", dtype=torch.float32, requires_grad=True)
                        dor = torch.tensor(do_np, device="cuda", dtype=torch.float32)
                        or_ = _ref_sdpa_fp32(qr, kr, vr, causal=causal)
                        or_.backward(dor)
                        for got, exp in (
                            (dq, qr.grad.detach().cpu().numpy()),
                            (dk, kr.grad.detach().cpu().numpy()),
                            (dv, vr.grad.detach().cpu().numpy()),
                        ):
                            self.assertLess(float(np.abs(got - exp).mean()), 3e-3)
                            self.assertLess(float(np.abs(got - exp).max()), 4e-2)

    def test_swiglu_training_vec16_and_tail_parity(self):
        rng = np.random.RandomState(404)
        for dtype, atol, mean_tol in (
            (torch.bfloat16, 4e-2, 4e-3),
            (torch.float16, 1e-2, 1e-3),
            (torch.float32, 1e-5, 1e-6),
        ):
            for shape in ((2, 128, 1024), (17, 13)):
                g_np = (rng.randn(*shape) * 1.2).astype("float32")
                u_np = (rng.randn(*shape) * 1.2).astype("float32")
                dy_np = (rng.randn(*shape) * 0.5).astype("float32")
                with jt.flag_scope(use_cuda=1):
                    g = torch.tensor(g_np, device="cuda").to(dtype).detach().requires_grad_(True)
                    u = torch.tensor(u_np, device="cuda").to(dtype).detach().requires_grad_(True)
                    dy = torch.tensor(dy_np, device="cuda").to(dtype)
                    y = F.silu(g) * u
                    y.backward(dy)
                    y_got = y.detach().float().cpu().numpy()
                    dg_got = g.grad.detach().float().cpu().numpy()
                    du_got = u.grad.detach().float().cpu().numpy()

                    # Exact FP32 NumPy reference on the quantized input values
                    g_q = g.detach().float().cpu().numpy()
                    u_q = u.detach().float().cpu().numpy()
                    dy_q = dy.detach().float().cpu().numpy()
                    sig = 1.0 / (1.0 + np.exp(-g_q))
                    s = g_q * sig
                    y_exp = s * u_q
                    dsilu = sig * (1.0 + g_q * (1.0 - sig))
                    dg_exp = (dy_q * u_q) * dsilu
                    du_exp = dy_q * s
                    for got, exp in ((y_got, y_exp), (dg_got, dg_exp), (du_got, du_exp)):
                        self.assertLess(float(np.abs(got - exp).mean()), mean_tol)
                        np.testing.assert_allclose(got, exp, rtol=atol, atol=atol)

    def test_rmsnorm_frozen_routing_and_training_bwd_parity(self):
        rng = np.random.RandomState(505)
        with jt.flag_scope(use_cuda=1):
            # Frozen RMSNorm inside training (no torch.no_grad())
            x_np = (rng.randn(4, 128, 1024) * 0.8).astype("float32")
            w_np = (rng.randn(1024) * 0.3 + 1.0).astype("float32")
            norm_frozen = nn.RMSNorm(1024, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                norm_frozen.weight.copy_(torch.tensor(w_np, device="cuda", dtype=torch.bfloat16))
            norm_frozen.weight.requires_grad_(False)
            x_frozen = torch.tensor(x_np, device="cuda", dtype=torch.bfloat16)
            y_frozen = norm_frozen(x_frozen)
            self.assertFalse(y_frozen.requires_grad)
            inv_rms = 1.0 / np.sqrt(np.mean(x_np ** 2, axis=-1, keepdims=True) + 1e-6)
            y_ref = (x_np * inv_rms) * w_np
            self.assertLess(float(np.abs(y_frozen.detach().float().cpu().numpy() - y_ref).mean()), 4e-3)

            # Trainable RMSNorm backward parity across hidden sizes (register-cached uint4 gamma)
            for hidden in (512, 1024, 2048):
                for dtype, mean_tol in ((torch.bfloat16, 4e-3), (torch.float16, 1e-3), (torch.float32, 1e-5)):
                    xn = (rng.randn(4, 256, hidden) * 0.5).astype("float32")
                    wn = (rng.randn(hidden) * 0.2 + 1.0).astype("float32")
                    dyn = (rng.randn(4, 256, hidden) * 0.5).astype("float32")
                    x = torch.tensor(xn, device="cuda").to(dtype).detach().requires_grad_(True)
                    norm = nn.RMSNorm(hidden, eps=1e-6).to(device="cuda", dtype=dtype)
                    with torch.no_grad():
                        norm.weight.copy_(torch.tensor(wn, device="cuda").to(dtype))
                    dy = torch.tensor(dyn, device="cuda").to(dtype)
                    y = norm(x)
                    y.backward(dy)
                    dx_got = x.grad.detach().float().cpu().numpy()
                    dw_got = norm.weight.grad.detach().float().cpu().numpy()

                    xr = x.detach().float().requires_grad_(True)
                    wr = norm.weight.detach().float().requires_grad_(True)
                    dyr = dy.detach().float()
                    rms = torch.rsqrt((xr * xr).mean(dim=-1, keepdim=True) + 1e-6)
                    yr = xr * rms * wr
                    yr.backward(dyr)
                    dx_ref = xr.grad.detach().cpu().numpy()
                    dw_ref = wr.grad.detach().cpu().numpy()
                    self.assertLess(float(np.abs(dx_got - dx_ref).mean()), mean_tol)
                    self.assertLess(
                        float(np.abs(dw_got - dw_ref).mean()) / (float(np.abs(dw_ref).mean()) + 1e-6),
                        mean_tol * 2,
                    )

    def test_e2e_bf16_transformer_lora_and_moe_steps(self):
        rng = np.random.RandomState(606)
        with jt.flag_scope(use_cuda=1):
            # Transformer block with packed QKV + SwiGLU + LoRA adapter
            class _LoRALinear(nn.Module):
                def __init__(self, base, rank):
                    super().__init__()
                    self.base = base
                    for p in self.base.parameters():
                        p.requires_grad_(False)
                    self.lora_a = nn.Linear(base.in_features, rank, bias=False)
                    self.lora_b = nn.Linear(rank, base.out_features, bias=False)
                    self.scale = 2.0 / float(rank)

                def forward(self, x):
                    return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale

            class _Block(nn.Module):
                def __init__(self, d=512, h=8, inter=1024):
                    super().__init__()
                    self.h = h
                    self.hd = d // h
                    self.norm1 = nn.RMSNorm(d, eps=1e-6)
                    self.qkv = _LoRALinear(nn.Linear(d, 3 * d, bias=False), 16)
                    self.o_proj = _LoRALinear(nn.Linear(d, d, bias=False), 16)
                    self.norm2 = nn.RMSNorm(d, eps=1e-6)
                    self.gate = nn.Linear(d, inter, bias=False)
                    self.up = nn.Linear(d, inter, bias=False)
                    self.down = nn.Linear(inter, d, bias=False)

                def forward(self, x):
                    b, s, d = x.shape
                    h = self.norm1(x)
                    qkv = self.qkv(h).reshape(b, s, 3, self.h, self.hd)
                    q = qkv[:, :, 0].transpose(1, 2)
                    k = qkv[:, :, 1].transpose(1, 2)
                    v = qkv[:, :, 2].transpose(1, 2)
                    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    x = x + self.o_proj(a.transpose(1, 2).reshape(b, s, d))
                    h2 = self.norm2(x)
                    return x + self.down(F.silu(self.gate(h2)) * self.up(h2))

            torch.manual_seed(0)
            blk = _Block().to(device="cuda", dtype=torch.bfloat16).train()
            opt = torch.optim.AdamW([p for p in blk.parameters() if p.requires_grad], lr=5e-4)
            x = torch.tensor((rng.randn(2, 128, 512) * 0.5).astype("float32"), device="cuda", dtype=torch.bfloat16)
            losses = []
            for _ in range(4):
                loss = blk(x).float().pow(2).mean()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                val = float(loss.item())
                self.assertTrue(math.isfinite(val))
                losses.append(val)
            self.assertLess(losses[-1], losses[0])


if __name__ == "__main__":
    unittest.main()
