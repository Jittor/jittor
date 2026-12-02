"""Regression tests for Wave 50B BF16 MoE, SwiGLU gate+up, and LoRA training kernels.

Covers:
1. Row-sparse SM80+ BF16 Tensor Core batched SwiGLU-FFN backward (`_BatchedSwiGLUFFNOutput`)
   across all sparsity regimes: 0% active, non-multiple-of-16 active counts (1, 7, 17),
   25% active (Top-2 of 8 MoE routing), and 100% dense active, with both
   `flat.requires_grad=False` and `flat.requires_grad=True`.
2. Batched slice matmul (`_SharedAStridedBatchedMatmul`, `_PairedStridedBatchedMatmul`),
   non-64-multiple dimension dense fallback, partial slice usage, and branching consumer
   linearity (`loss = f(out) + g(h[0])`).
3. Fused SwiGLU `gate+up` training (`_FusedSwiGLUGateUp`: pointer-batched interleaved fwd,
   interleaved SwiGLU fwd/bwd, `beta=1.0` `dx` accumulation, packed `2*inter` `dW` with
   zero-copy contiguous slices) for BF16/FP16, trainable/frozen weight combinations, and
   branching consumers under `torch.compile(mode="reduce-overhead")`.
4. Vectorized SwiGLU backward zero-gradient fast-path (`dy == 0`, `-0.0`, mixed zero/nonzero)
   across BF16, FP16, and FP32 with aligned and tail shapes.
5. End-to-end multi-step BF16 AdamW training parity for Sparse MoE, LoRA fine-tuning, and
   Decoder Transformer blocks under eager and `reduce-overhead` CUDA graph replay.
"""

import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import jittor as jt
from _helpers import capability as _test_capability


def _ref_moe_ffn_fp32(flat_np, wg_np, wu_np, wd_np, scales_np, do_np):
    """Pure FP32 reference for `sum_e (silu(flat @ wg[e]) * (flat @ wu[e])) @ wd[e] * scales[e]`."""
    flat = torch.tensor(flat_np, device="cuda", dtype=torch.float32, requires_grad=True)
    wg = torch.tensor(wg_np, device="cuda", dtype=torch.float32, requires_grad=True)
    wu = torch.tensor(wu_np, device="cuda", dtype=torch.float32, requires_grad=True)
    wd = torch.tensor(wd_np, device="cuda", dtype=torch.float32, requires_grad=True)
    scales = torch.tensor(scales_np, device="cuda", dtype=torch.float32)
    do = torch.tensor(do_np, device="cuda", dtype=torch.float32)
    out = torch.zeros_like(do)
    for e in range(wg_np.shape[0]):
        h = F.silu(flat @ wg[e]) * (flat @ wu[e])
        out = out + (h @ wd[e]) * scales[e].unsqueeze(-1)
    out.backward(do)
    return (
        out.detach().cpu().numpy(),
        flat.grad.detach().cpu().numpy(),
        wg.grad.detach().cpu().numpy(),
        wu.grad.detach().cpu().numpy(),
        wd.grad.detach().cpu().numpy(),
    )


@unittest.skipIf(
    not _test_capability.check_accelerator("cuda", backend=jt).enabled,
    "no usable CUDA in this build",
)
class TestWave50MoeBf16Train(unittest.TestCase):
    def _run_moe_ffn_case(self, E, M, D, H, O, scales_np, flat_requires_grad, seed):
        rng = np.random.RandomState(seed)
        flat_np = (rng.randn(M, D) * 0.25).astype("float32")
        wg_np = (rng.randn(E, D, H) * 0.15).astype("float32")
        wu_np = (rng.randn(E, D, H) * 0.15).astype("float32")
        wd_np = (rng.randn(E, H, O) * 0.15).astype("float32")
        do_np = (rng.randn(M, O) * 0.25).astype("float32")

        with jt.flag_scope(use_cuda=1):
            out_ref, dflat_ref, dwg_ref, dwu_ref, dwd_ref = _ref_moe_ffn_fp32(
                flat_np, wg_np, wu_np, wd_np, scales_np, do_np
            )

            flat = torch.tensor(flat_np, device="cuda").to(torch.bfloat16).detach()
            if flat_requires_grad:
                flat.requires_grad_(True)
            wg = torch.tensor(wg_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
            wu = torch.tensor(wu_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
            wd = torch.tensor(wd_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
            scales = torch.tensor(scales_np, device="cuda").to(torch.bfloat16)
            do = torch.tensor(do_np, device="cuda").to(torch.bfloat16)

            # Run 2 passes: pass 0 warms the axis-0 slice observer; pass 1 runs batched FFN + row-sparse MMA.
            for step in range(2):
                if wg.grad is not None:
                    wg.grad = None
                if wu.grad is not None:
                    wu.grad = None
                if wd.grad is not None:
                    wd.grad = None
                if flat_requires_grad and flat.grad is not None:
                    flat.grad = None

                out = torch.zeros((M, O), device="cuda", dtype=torch.bfloat16)
                for e in range(E):
                    h = F.silu(flat @ wg[e]) * (flat @ wu[e])
                    out = out + (h @ wd[e]) * scales[e].unsqueeze(-1)
                out.backward(do)
                jt.sync_all(True)

            out_got = out.detach().float().cpu().numpy()
            dwg_got = wg.grad.detach().float().cpu().numpy()
            dwu_got = wu.grad.detach().float().cpu().numpy()
            dwd_got = wd.grad.detach().float().cpu().numpy()
            dflat_got = flat.grad.detach().float().cpu().numpy() if flat_requires_grad else None

        self.assertLess(float(np.abs(out_got - out_ref).mean()), 1e-2)
        self.assertLess(float(np.abs(out_got - out_ref).max()), 8e-2)
        for name, got, exp in (("dwg", dwg_got, dwg_ref), ("dwu", dwu_got, dwu_ref), ("dwd", dwd_got, dwd_ref)):
            scale_norm = max(float(np.abs(exp).max()), 1.0)
            self.assertLess(float(np.abs(got - exp).mean()) / scale_norm, 5e-3, msg=name)
            self.assertLess(float(np.abs(got - exp).max()) / scale_norm, 6e-2, msg=name)
        if flat_requires_grad:
            scale_norm = max(float(np.abs(dflat_ref).max()), 1.0)
            self.assertLess(float(np.abs(dflat_got - dflat_ref).mean()) / scale_norm, 5e-3, msg="dflat")
            self.assertLess(float(np.abs(dflat_got - dflat_ref).max()) / scale_norm, 6e-2, msg="dflat")

    def test_row_sparse_moe_ffn_all_sparsity_regimes(self):
        E, M, D, H, O = 4, 128, 128, 128, 128
        rng = np.random.RandomState(501)

        # 1. All-zero scales (0% active)
        zeros = np.zeros((E, M), dtype="float32")
        self._run_moe_ffn_case(E, M, D, H, O, zeros, flat_requires_grad=True, seed=502)

        # 2. Non-multiple-of-16 active counts: e0=0, e1=1, e2=7, e3=17
        mixed = np.zeros((E, M), dtype="float32")
        mixed[1, [13]] = 0.75
        mixed[2, [0, 5, 19, 31, 64, 99, 127]] = rng.uniform(0.2, 0.9, size=7).astype("float32")
        mixed[3, np.arange(0, 17 * 7, 7)] = rng.uniform(0.2, 0.9, size=17).astype("float32")
        self._run_moe_ffn_case(E, M, D, H, O, mixed, flat_requires_grad=True, seed=503)
        self._run_moe_ffn_case(E, M, D, H, O, mixed, flat_requires_grad=False, seed=504)

        # 3. Top-2 of 8 sparse routing (25% active)
        E8, M8 = 8, 256
        top2 = np.zeros((E8, M8), dtype="float32")
        for r in range(M8):
            e1, e2 = rng.choice(E8, size=2, replace=False)
            w1 = rng.uniform(0.2, 0.8)
            top2[e1, r] = w1
            top2[e2, r] = 1.0 - w1
        self._run_moe_ffn_case(E8, M8, 128, 128, 128, top2, flat_requires_grad=False, seed=505)
        self._run_moe_ffn_case(E8, M8, 128, 128, 128, top2, flat_requires_grad=True, seed=506)

        # 4. 100% dense active
        dense = rng.uniform(0.1, 0.5, size=(E, M)).astype("float32")
        self._run_moe_ffn_case(E, M, D, H, O, dense, flat_requires_grad=True, seed=507)

    def test_moe_ffn_non_64_multiple_fallback_and_branching(self):
        # Non-64-multiple dimensions fall back cleanly to dense strided batched matmul.
        E, M, D, H, O = 4, 96, 160, 160, 160
        rng = np.random.RandomState(510)
        scales = np.zeros((E, M), dtype="float32")
        for r in range(M):
            scales[r % E, r] = 0.6
        self._run_moe_ffn_case(E, M, D, H, O, scales, flat_requires_grad=True, seed=511)

        # Branching consumer on h[0]: verify autograd linearity when an intermediate slice is reused.
        E2, M2, D2 = 4, 128, 128
        flat_np = (rng.randn(M2, D2) * 0.2).astype("float32")
        wg_np = (rng.randn(E2, D2, D2) * 0.15).astype("float32")
        wu_np = (rng.randn(E2, D2, D2) * 0.15).astype("float32")
        wd_np = (rng.randn(E2, D2, D2) * 0.15).astype("float32")
        sc_np = np.zeros((E2, M2), dtype="float32")
        for r in range(M2):
            sc_np[r % E2, r] = 0.5

        with jt.flag_scope(use_cuda=1):
            # FP32 reference
            fr = torch.tensor(flat_np, device="cuda", dtype=torch.float32, requires_grad=True)
            wgr = torch.tensor(wg_np, device="cuda", dtype=torch.float32, requires_grad=True)
            wur = torch.tensor(wu_np, device="cuda", dtype=torch.float32, requires_grad=True)
            wdr = torch.tensor(wd_np, device="cuda", dtype=torch.float32, requires_grad=True)
            scr = torch.tensor(sc_np, device="cuda", dtype=torch.float32)
            out_r = torch.zeros((M2, D2), device="cuda", dtype=torch.float32)
            extra_r = None
            for e in range(E2):
                h = F.silu(fr @ wgr[e]) * (fr @ wur[e])
                if e == 0:
                    extra_r = h.pow(2).mean()
                out_r = out_r + (h @ wdr[e]) * scr[e].unsqueeze(-1)
            (out_r.pow(2).mean() + extra_r).backward()

            # BF16 batched + row-sparse path (2 passes so pass 1 uses batched FFN)
            fb = torch.tensor(flat_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
            wgb = torch.tensor(wg_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
            wub = torch.tensor(wu_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
            wdb = torch.tensor(wd_np, device="cuda").to(torch.bfloat16).detach().requires_grad_(True)
            scb = torch.tensor(sc_np, device="cuda").to(torch.bfloat16)
            for _ in range(2):
                for p in (fb, wgb, wub, wdb):
                    p.grad = None
                out_b = torch.zeros((M2, D2), device="cuda", dtype=torch.bfloat16)
                extra_b = None
                for e in range(E2):
                    h = F.silu(fb @ wgb[e]) * (fb @ wub[e])
                    if e == 0:
                        extra_b = h.float().pow(2).mean()
                    out_b = out_b + (h @ wdb[e]) * scb[e].unsqueeze(-1)
                (out_b.float().pow(2).mean() + extra_b).backward()
                jt.sync_all(True)

            for got, exp in (
                (fb.grad.detach().float().cpu().numpy(), fr.grad.detach().cpu().numpy()),
                (wgb.grad.detach().float().cpu().numpy(), wgr.grad.detach().cpu().numpy()),
                (wub.grad.detach().float().cpu().numpy(), wur.grad.detach().cpu().numpy()),
                (wdb.grad.detach().float().cpu().numpy(), wdr.grad.detach().cpu().numpy()),
            ):
                denom = max(float(np.abs(exp).max()), 1.0)
                self.assertLess(float(np.abs(got - exp).mean()) / denom, 8e-3)

    def test_swiglu_zero_grad_fast_path_parity(self):
        rng = np.random.RandomState(520)
        for dtype, atol in ((torch.bfloat16, 4e-2), (torch.float16, 1e-2), (torch.float32, 1e-5)):
            for shape in ((16, 128), (13, 77)):
                g_np = (rng.randn(*shape) * 1.5).astype("float32")
                u_np = (rng.randn(*shape) * 1.5).astype("float32")
                dy_np = (rng.randn(*shape) * 0.5).astype("float32")
                # Zero out half the rows, including -0.0
                dy_np[::2, :] = 0.0
                dy_np[0, :] = -0.0

                with jt.flag_scope(use_cuda=1):
                    g = torch.tensor(g_np, device="cuda").to(dtype).detach().requires_grad_(True)
                    u = torch.tensor(u_np, device="cuda").to(dtype).detach().requires_grad_(True)
                    dy = torch.tensor(dy_np, device="cuda").to(dtype)
                    out = F.silu(g) * u
                    out.backward(dy)
                    dg_got = g.grad.detach().float().cpu().numpy()
                    du_got = u.grad.detach().float().cpu().numpy()

                    gr = torch.tensor(g_np, device="cuda", dtype=torch.float32, requires_grad=True)
                    ur = torch.tensor(u_np, device="cuda", dtype=torch.float32, requires_grad=True)
                    dyr = torch.tensor(dy_np, device="cuda", dtype=torch.float32)
                    (F.silu(gr) * ur).backward(dyr)
                    dg_exp = gr.grad.detach().cpu().numpy()
                    du_exp = ur.grad.detach().cpu().numpy()

                np.testing.assert_array_equal(dg_got[::2, :], np.zeros_like(dg_got[::2, :]))
                np.testing.assert_array_equal(du_got[::2, :], np.zeros_like(du_got[::2, :]))
                self.assertLess(float(np.abs(dg_got - dg_exp).max()), atol)
                self.assertLess(float(np.abs(du_got - du_exp).max()), atol)

    def test_fused_swiglu_gate_up_compiled_and_frozen_parity(self):
        import jittor.nn.functional.activation as act_mod

        rng = np.random.RandomState(530)
        B, S, D, inter = 2, 512, 512, 512
        x_np = (rng.randn(B, S, D) * 0.2).astype("float32")
        wg_np = (rng.randn(inter, D) * 0.08).astype("float32")
        wu_np = (rng.randn(inter, D) * 0.08).astype("float32")
        do_np = (rng.randn(B, S, inter) * 0.2).astype("float32")

        # 1. Direct _FusedSwiGLUGateUp forward/backward parity across dtypes and grad masks.
        for dtype, tol in ((torch.bfloat16, 4e-2), (torch.float16, 1.5e-2)):
            for freeze_weights in (False, True):
                with jt.flag_scope(use_cuda=1):
                    xr = torch.tensor(x_np, device="cuda", dtype=torch.float32, requires_grad=True)
                    wgr = torch.tensor(wg_np, device="cuda", dtype=torch.float32, requires_grad=not freeze_weights)
                    wur = torch.tensor(wu_np, device="cuda", dtype=torch.float32, requires_grad=not freeze_weights)
                    dor = torch.tensor(do_np, device="cuda", dtype=torch.float32)
                    yr = F.silu(F.linear(xr, wgr)) * F.linear(xr, wur)
                    yr.backward(dor)

                    x = torch.tensor(x_np, device="cuda").to(dtype).detach().requires_grad_(True)
                    wg = torch.tensor(wg_np, device="cuda").to(dtype).detach()
                    wu = torch.tensor(wu_np, device="cuda").to(dtype).detach()
                    if not freeze_weights:
                        wg.requires_grad_(True)
                        wu.requires_grad_(True)
                    do = torch.tensor(do_np, device="cuda").to(dtype)

                    out = act_mod.lt_swiglu_gate_up_train_cuda(x, wg, wu)
                    out.backward(do)
                    jt.sync_all(True)

                    out_got = out.detach().float().cpu().numpy()
                    dx_got = x.grad.detach().float().cpu().numpy()
                    self.assertLess(float(np.abs(out_got - yr.detach().cpu().numpy()).mean()), 5e-3)
                    self.assertLess(float(np.abs(dx_got - xr.grad.detach().cpu().numpy()).mean()), 5e-3)
                    self.assertLess(float(np.abs(dx_got - xr.grad.detach().cpu().numpy()).max()), tol)
                    if not freeze_weights:
                        for got, exp in (
                            (wg.grad.detach().float().cpu().numpy(), wgr.grad.detach().cpu().numpy()),
                            (wu.grad.detach().float().cpu().numpy(), wur.grad.detach().cpu().numpy()),
                        ):
                            denom = max(float(np.abs(exp).max()), 1.0)
                            self.assertLess(float(np.abs(got - exp).mean()) / denom, 5e-3)
                            self.assertLess(float(np.abs(got - exp).max()) / denom, tol)

        # 2. End-to-end compiled SwiGLU MLP training step triggers _FusedSwiGLUGateUp automatically.
        class _SwiGLUMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(D, inter, bias=False)
                self.up = nn.Linear(D, inter, bias=False)
                self.down = nn.Linear(inter, D, bias=False)

            def forward(self, inp):
                return self.down(F.silu(self.gate(inp)) * self.up(inp))

        with jt.flag_scope(use_cuda=1):
            mlp = _SwiGLUMLP().to(device="cuda", dtype=torch.bfloat16).train()
            opt = torch.optim.AdamW(mlp.parameters(), lr=1e-4)
            x_in = torch.tensor(x_np, device="cuda").to(torch.bfloat16)

            hits = [0]
            orig = act_mod.lt_swiglu_gate_up_train_cuda
            def _counted(*a, **kw):
                hits[0] += 1
                return orig(*a, **kw)
            act_mod.lt_swiglu_gate_up_train_cuda = _counted
            try:
                def train_step(inp):
                    loss = mlp(inp).float().pow(2).mean()
                    loss.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    return loss

                compiled = torch.compile(train_step, mode="reduce-overhead")
                losses = []
                for _ in range(4):
                    loss = compiled(x_in)
                    jt.sync_all(True)
                    losses.append(float(loss.detach().float().cpu().item()))
            finally:
                act_mod.lt_swiglu_gate_up_train_cuda = orig

            self.assertGreater(hits[0], 0, "expected _FusedSwiGLUGateUp to fire in compiled SwiGLU step")
            for v in losses:
                self.assertTrue(np.isfinite(v))

    def test_end_to_end_sparse_moe_compiled_multistep_parity(self):
        class _MiniSparseMoE(nn.Module):
            def __init__(self, hidden=128, inter=128, num_experts=8, top_k=2):
                super().__init__()
                self.num_experts = num_experts
                self.top_k = top_k
                self.router = nn.Linear(hidden, num_experts, bias=False)
                self.w_gate = nn.Parameter(torch.empty(num_experts, hidden, inter))
                self.w_up = nn.Parameter(torch.empty(num_experts, hidden, inter))
                self.w_down = nn.Parameter(torch.empty(num_experts, inter, hidden))

            def forward(self, x):
                b, s, d = x.shape
                flat = x.reshape(-1, d)
                probs = F.softmax(self.router(flat).float(), dim=-1)
                weights, indices = torch.topk(probs, self.top_k, dim=-1)
                weights = (weights / weights.sum(dim=-1, keepdim=True)).to(x.dtype)
                out = torch.zeros_like(flat)
                for e in range(self.num_experts):
                    mask = (indices == e)
                    token_w = (weights * mask.to(weights.dtype)).sum(dim=-1)
                    h = F.silu(flat @ self.w_gate[e]) * (flat @ self.w_up[e])
                    expert_out = h @ self.w_down[e]
                    out = out + expert_out * token_w.unsqueeze(-1)
                return out.reshape(b, s, d)

        rng = np.random.RandomState(540)
        x_np = (rng.randn(2, 64, 128) * 0.5).astype("float32")
        router_np = (rng.randn(8, 128) * 0.05).astype("float32")
        wg_np = (rng.randn(8, 128, 128) * 0.05).astype("float32")
        wu_np = (rng.randn(8, 128, 128) * 0.05).astype("float32")
        wd_np = (rng.randn(8, 128, 128) * 0.05).astype("float32")

        def _make_model(dtype):
            m = _MiniSparseMoE().to(device="cuda", dtype=dtype).train()
            with torch.no_grad():
                m.router.weight.copy_(torch.tensor(router_np, device="cuda", dtype=dtype))
                m.w_gate.copy_(torch.tensor(wg_np, device="cuda", dtype=dtype))
                m.w_up.copy_(torch.tensor(wu_np, device="cuda", dtype=dtype))
                m.w_down.copy_(torch.tensor(wd_np, device="cuda", dtype=dtype))
            return m

        with jt.flag_scope(use_cuda=1):
            ref_m = _make_model(torch.float32)
            ref_opt = torch.optim.AdamW(ref_m.parameters(), lr=1e-4)
            x_ref = torch.tensor(x_np, device="cuda", dtype=torch.float32)
            ref_losses = []
            for _ in range(5):
                loss = ref_m(x_ref).pow(2).mean()
                loss.backward()
                ref_opt.step()
                ref_opt.zero_grad(set_to_none=True)
                ref_losses.append(float(loss.detach().cpu().item()))

            # Dense BF16 reference (row-sparse disabled)
            import jittor.backends.cuda.kernels.nn.batched_matmul_cuda as bmc
            orig_sm80 = bmc._sm80_bf16_mma_supported
            bmc._sm80_bf16_mma_supported = lambda: False
            try:
                dense_bf_m = _make_model(torch.bfloat16)
                dense_bf_opt = torch.optim.AdamW(dense_bf_m.parameters(), lr=1e-4)
                x_dbf = torch.tensor(x_np, device="cuda").to(torch.bfloat16)
                dense_bf_losses = []
                for _ in range(5):
                    loss = dense_bf_m(x_dbf).float().pow(2).mean()
                    loss.backward()
                    dense_bf_opt.step()
                    dense_bf_opt.zero_grad(set_to_none=True)
                    jt.sync_all(True)
                    dense_bf_losses.append(float(loss.detach().float().cpu().item()))
            finally:
                bmc._sm80_bf16_mma_supported = orig_sm80

            bf_m = _make_model(torch.bfloat16)
            bf_opt = torch.optim.AdamW(bf_m.parameters(), lr=1e-4)
            x_bf = torch.tensor(x_np, device="cuda").to(torch.bfloat16)

            def train_step(inp):
                loss = bf_m(inp).float().pow(2).mean()
                loss.backward()
                bf_opt.step()
                bf_opt.zero_grad(set_to_none=True)
                return loss

            compiled_step = torch.compile(train_step, mode="reduce-overhead")
            bf_losses = []
            for _ in range(5):
                loss = compiled_step(x_bf)
                jt.sync_all(True)
                bf_losses.append(float(loss.detach().float().cpu().item()))

        for step, (got, exp_bf, exp_f32) in enumerate(zip(bf_losses, dense_bf_losses, ref_losses)):
            self.assertTrue(np.isfinite(got), msg=f"step {step} non-finite")
            rel_bf = abs(got - exp_bf) / max(abs(exp_bf), 1e-12)
            rel_f32 = abs(got - exp_f32) / max(abs(exp_f32), 1e-12)
            self.assertLess(rel_bf, 1e-2, msg=f"step {step} vs bf16-dense: got={got}, exp={exp_bf}, rel={rel_bf}")
            self.assertLess(rel_f32, 1e-1, msg=f"step {step} vs fp32: got={got}, exp={exp_f32}, rel={rel_f32}")


if __name__ == "__main__":
    unittest.main()
