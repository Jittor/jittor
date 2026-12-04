"""Regression tests for Wave 48B BF16 training optimizations.

Covers:
1. 128-bit uint4 / 64-bit uint2 / scalar BF16 & FP16 fused_adamw paths, 64-tensor
   batching, L2 cache-streaming loads/stores, and large zero-moment fast skip.
2. Warp-direct and 128-bit vectorized CUDA last-axis reductions (including
   non-power-of-2 shapes, unaligned slices, and BF16/FP16 direct warp outputs).
3. End-to-end BF16 MoE & LoRA training steps exercising exec_plan terminal
   last-reader L2 locality and post-compute optimizer ordering.
"""

import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import jittor as jt
from _helpers import capability as _test_capability


@unittest.skipIf(
    not _test_capability.check_accelerator("cuda", backend=jt).enabled,
    "no usable CUDA in this build",
)
class TestWave48Bf16Train(unittest.TestCase):
    def _run_adamw_compare(self, shapes, dtype, steps=3, zero_grad_mask=None):
        rng = np.random.RandomState(42)
        init_arrays = [rng.randn(*s).astype("float32") * 0.25 for s in shapes]
        grad_steps = [
            [
                np.zeros(s, dtype="float32")
                if (zero_grad_mask and zero_grad_mask[i])
                else rng.randn(*s).astype("float32") * 0.1
                for i, s in enumerate(shapes)
            ]
            for _ in range(steps)
        ]

        def run_fused(pad_to_scalar):
            params = []
            for a in init_arrays:
                flat = a.reshape(-1)
                if pad_to_scalar and flat.size % 4 == 0:
                    # Non-multiple-of-4 element count forces vec_mode=0 (scalar path).
                    arr = np.concatenate([flat, np.zeros(1, dtype="float32")])
                else:
                    arr = a
                params.append(nn.Parameter(torch.tensor(arr, device="cuda").to(dtype)))
            opt = torch.optim.AdamW(
                params, lr=1e-2, betas=(0.9, 0.99), weight_decay=0.05, eps=1e-6, fused=True
            )
            for step_grads in grad_steps:
                for p, g in zip(params, step_grads):
                    g_flat = g.reshape(-1)
                    g_arr = (
                        np.concatenate([g_flat, np.zeros(1, dtype="float32")])
                        if (pad_to_scalar and g_flat.size % 4 == 0)
                        else g
                    )
                    p.grad = torch.tensor(g_arr, device="cuda").to(dtype)
                opt.step()
            out_p, out_m, out_v = [], [], []
            for p, s in zip(params, shapes):
                n = int(np.prod(s))
                out_p.append(p.detach().float().cpu().numpy().reshape(-1)[:n].reshape(s))
                out_m.append(opt.state[p]["exp_avg"].detach().float().cpu().numpy().reshape(-1)[:n].reshape(s))
                out_v.append(opt.state[p]["exp_avg_sq"].detach().float().cpu().numpy().reshape(-1)[:n].reshape(s))
            return out_p, out_m, out_v

        with jt.flag_scope(use_cuda=1):
            # Vectorized (uint4 / uint2 / skip_zero_moments) must be bit-identical
            # to the scalar fused_adamw path on every element and moment tensor.
            ref_p, ref_m, ref_v = run_fused(pad_to_scalar=True)
            got_p, got_m, got_v = run_fused(pad_to_scalar=False)

        for i in range(len(shapes)):
            np.testing.assert_array_equal(got_p[i], ref_p[i])
            np.testing.assert_array_equal(got_m[i], ref_m[i])
            np.testing.assert_array_equal(got_v[i], ref_v[i])

    def test_fused_adamw_bf16_vec_modes_and_64_batch(self):
        # Mix of uint4 (numel%8==0), uint2 (numel%8==4), and scalar (odd numel),
        # plus >36 tensors to exercise 64-tensor single-launch batching.
        shapes = [
            (256, 256),  # uint4 (65536)
            (128, 64),   # uint4 (8192)
            (3, 4),      # uint2 (12, numel%4==0, numel%8==4)
            (5, 4),      # uint2 (20)
            (17,),       # scalar (odd)
            (1023,),     # scalar (odd)
        ] + [(64, 64) for _ in range(42)]
        self._run_adamw_compare(shapes, torch.bfloat16, steps=3)

    def test_fused_adamw_fp16_vec_modes(self):
        shapes = [(128, 128), (7, 4), (31,), (64, 24)]
        self._run_adamw_compare(shapes, torch.float16, steps=3)

    def test_fused_adamw_bf16_skip_zero_moments_large(self):
        # >= 1<<20 elements triggers skip_zero_moments on uint4 path.
        shapes = [(1024, 1024), (1024, 1024)]
        self._run_adamw_compare(
            shapes, torch.bfloat16, steps=2, zero_grad_mask=[True, False]
        )

    def test_warp_direct_and_vectorized_reductions(self):
        rng = np.random.RandomState(7)
        cases = [
            # Exact MoE d_token_w shape (warp-direct + uint4)
            ((2048, 1024), 1),
            # Exact Transformer/LoRA 3D reduction shape
            ((4, 512, 1024), 2),
            # Non-power-of-2 outer & inner with tail elements
            ((300, 1003), 1),
            ((3, 127, 67), 2),
            # Boundary cases around warp-direct thresholds
            ((512, 64), 1),
            ((16, 64), 1),
            ((16, 1024), 1),
            ((300, 31), 1),
        ]
        with jt.flag_scope(use_cuda=1):
            for shape, dim in cases:
                a_np = (rng.randn(*shape) * 0.2).astype("float32")
                b_np = (rng.randn(*shape) * 0.2).astype("float32")
                a = torch.tensor(a_np, device="cuda", dtype=torch.bfloat16)
                b = torch.tensor(b_np, device="cuda", dtype=torch.bfloat16)
                # Pattern 1: mul -> float32 -> sum (float32 output)
                got = (a * b).float().sum(dim=dim).cpu().numpy()
                a_q = a.float().cpu().numpy()
                b_q = b.float().cpu().numpy()
                prod_q = torch.tensor(a_q * b_q, dtype=torch.bfloat16).float().numpy()
                ref = prod_q.sum(axis=dim)
                np.testing.assert_allclose(got, ref, rtol=2e-3, atol=2e-3)

                # Pattern 2: BF16 output reduction (exercises BF16 warp shuffle)
                got_bf16 = (a + b).sum(dim=dim).float().cpu().numpy()
                ref_bf16 = (a_q + b_q).sum(axis=dim)
                np.testing.assert_allclose(got_bf16, ref_bf16, rtol=3e-2, atol=5e-2)

            # Unaligned slice (odd column offset) exercises runtime alignment fallback
            big = torch.tensor(
                (rng.randn(512, 1030) * 0.2).astype("float32"),
                device="cuda",
                dtype=torch.bfloat16,
            )
            a_u = big[:, 1:1025]
            b_u = big[:, 3:1027]
            got_u = (a_u * b_u).float().sum(dim=1).cpu().numpy()
            a_uq = a_u.float().cpu().numpy()
            b_uq = b_u.float().cpu().numpy()
            ref_u = torch.tensor(a_uq * b_uq, dtype=torch.bfloat16).float().numpy().sum(axis=1)
            np.testing.assert_allclose(got_u, ref_u, rtol=2e-3, atol=2e-3)

    def test_e2e_bf16_moe_step_parity(self):
        rng = np.random.RandomState(123)
        n_experts, hidden, ffn = 4, 256, 256
        x_np = (rng.randn(256, hidden) * 0.2).astype("float32")
        router_np = (rng.randn(n_experts, hidden) * 0.05).astype("float32")
        w_gate_np = (rng.randn(n_experts, ffn, hidden) * 0.05).astype("float32")
        w_up_np = (rng.randn(n_experts, ffn, hidden) * 0.05).astype("float32")
        w_down_np = (rng.randn(n_experts, hidden, ffn) * 0.05).astype("float32")

        def run(fused):
            router = nn.Parameter(torch.tensor(router_np, device="cuda", dtype=torch.bfloat16))
            w_gate = nn.Parameter(torch.tensor(w_gate_np, device="cuda", dtype=torch.bfloat16))
            w_up = nn.Parameter(torch.tensor(w_up_np, device="cuda", dtype=torch.bfloat16))
            w_down = nn.Parameter(torch.tensor(w_down_np, device="cuda", dtype=torch.bfloat16))
            opt = torch.optim.AdamW([router, w_gate, w_up, w_down], lr=1e-2, fused=fused)
            x = torch.tensor(x_np, device="cuda", dtype=torch.bfloat16)
            losses = []
            for _ in range(3):
                opt.zero_grad()
                logits = F.linear(x, router).float()
                probs = F.softmax(logits, dim=-1)
                top_w, top_idx = torch.topk(probs, k=2, dim=-1)
                top_w = top_w / top_w.sum(dim=-1, keepdim=True)
                out = None
                for e in range(n_experts):
                    mask = (top_idx == e).float()
                    w = (top_w * mask).sum(dim=-1, keepdim=True).to(torch.bfloat16)
                    h = F.silu(F.linear(x, w_gate[e])) * F.linear(x, w_up[e])
                    contrib = F.linear(h, w_down[e]) * w
                    out = contrib if out is None else out + contrib
                loss = (out.float() ** 2).mean()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu().item()))
            weights = [p.detach().float().cpu().numpy() for p in (router, w_gate, w_up, w_down)]
            return losses, weights

        with jt.flag_scope(use_cuda=1):
            ref_losses, ref_w = run(fused=False)
            got_losses, got_w = run(fused=True)

        self.assertTrue(all(np.isfinite(v) for v in got_losses))
        np.testing.assert_allclose(got_losses, ref_losses, rtol=1e-3, atol=1e-4)
        for rw, gw in zip(ref_w, got_w):
            np.testing.assert_allclose(gw, rw, rtol=2e-2, atol=2e-3)

    def test_setitem_disjoint_and_overlapping_slice_order(self):
        with jt.flag_scope(use_cuda=1):
            # Disjoint slices written from independent computations into one tensor
            buf = jt.zeros((8, 64, 64), dtype="bfloat16")
            src = [jt.full((64, 64), float(i + 1), dtype="bfloat16") for i in range(8)]
            for i in range(8):
                buf[i] = src[i] * 2.0
            got = buf.float32().numpy()
            for i in range(8):
                np.testing.assert_allclose(got[i], float(2 * (i + 1)), rtol=1e-2, atol=1e-2)

            # Overlapping slice write must strictly preserve last-writer-wins order
            buf2 = jt.zeros((4, 32, 32), dtype="bfloat16")
            a = jt.full((32, 32), 3.0, dtype="bfloat16")
            b = jt.full((32, 32), 7.0, dtype="bfloat16")
            c = jt.full((32, 32), 11.0, dtype="bfloat16")
            buf2[1] = a + 1.0
            buf2[2] = c + 0.0
            buf2[1] = b + 2.0
            got2 = buf2.float32().numpy()
            np.testing.assert_allclose(got2[0], 0.0, atol=1e-3)
            np.testing.assert_allclose(got2[1], 9.0, rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(got2[2], 11.0, rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(got2[3], 0.0, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
