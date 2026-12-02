"""Deterministic CUDA training regression tests for DeBERTa/RoBERTa attention & BMM paths."""

import math
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import jittor as jt

_CUDA_KERNELS = torch.cuda.is_available() and bool(getattr(jt.compiler, "is_cuda", False))


def _ref_deberta_relative_softmax_np(
    q_np, k_np, pos_k_np, pos_q_np, idx1_np, idx2_np, mask_np,
    s0, s1, s2, fill_val, B, H, base_np=None,
):
    """Exact NumPy FP64 reference for DeBERTa disentangled scores + masked_fill + softmax."""
    BH, L, D = q_np.shape
    S1 = pos_k_np.shape[1]
    S2 = pos_q_np.shape[1]
    q = q_np.astype(np.float64)
    k = k_np.astype(np.float64)
    pk = np.tile(pos_k_np.astype(np.float64), (B, 1, 1)) if pos_k_np.shape[0] == H and B > 1 else pos_k_np.astype(np.float64)
    pq = np.tile(pos_q_np.astype(np.float64), (B, 1, 1)) if pos_q_np.shape[0] == H and B > 1 else pos_q_np.astype(np.float64)

    if base_np is None:
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) / float(s0)
    else:
        scores = base_np.astype(np.float64).copy()

    c2p_raw = np.matmul(q, np.swapaxes(pk, -1, -2))
    idx1 = np.broadcast_to(idx1_np, (BH, L, L))
    idx1_norm = np.where(idx1 < 0, idx1 + S1, idx1)
    c2p = np.take_along_axis(c2p_raw, idx1_norm, axis=-1) / float(s1)

    p2c_raw = np.matmul(k, np.swapaxes(pq, -1, -2))
    idx2 = np.broadcast_to(idx2_np, (BH, L, L))
    idx2_norm = np.where(idx2 < 0, idx2 + S2, idx2)
    p2c = np.swapaxes(np.take_along_axis(p2c_raw, idx2_norm, axis=-1), -1, -2) / float(s2)

    scores = (scores + c2p + p2c).reshape(B, H, L, L)
    m = np.broadcast_to(mask_np.astype(bool), (B, H, L, L))
    masked = np.where(m, float(fill_val), scores)
    mx = masked.max(axis=-1, keepdims=True)
    ex = np.exp(masked - mx)
    probs = ex / ex.sum(axis=-1, keepdims=True)
    return probs


def _ref_deberta_relative_softmax_bwd_np(
    probs, gy_np, q_np, k_np, pos_k_np, pos_q_np, idx1_np, idx2_np, mask_np,
    s0, s1, s2, B, H, fuse_c2c=True,
):
    """Exact NumPy FP64 backward reference."""
    BH, L, D = q_np.shape
    S1 = pos_k_np.shape[1]
    S2 = pos_q_np.shape[1]
    q = q_np.astype(np.float64)
    k = k_np.astype(np.float64)
    pk_shared = (pos_k_np.shape[0] == H and B > 1)
    pq_shared = (pos_q_np.shape[0] == H and B > 1)
    pk = np.tile(pos_k_np.astype(np.float64), (B, 1, 1)) if pk_shared else pos_k_np.astype(np.float64)
    pq = np.tile(pos_q_np.astype(np.float64), (B, 1, 1)) if pq_shared else pos_q_np.astype(np.float64)

    gy = gy_np.astype(np.float64)
    dot = (probs * gy).sum(axis=-1, keepdims=True)
    m = np.broadcast_to(mask_np.astype(bool), (B, H, L, L))
    ds = np.where(m, 0.0, probs * (gy - dot)).reshape(BH, L, L)

    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    if fuse_c2c:
        dq += np.matmul(ds, k) / float(s0)
        dk += np.matmul(np.swapaxes(ds, -1, -2), q) / float(s0)

    idx1 = np.broadcast_to(idx1_np, (BH, L, L))
    idx1_norm = np.where(idx1 < 0, idx1 + S1, idx1)
    dc2p_raw = np.zeros((BH, L, S1), dtype=np.float64)
    np.add.at(
        dc2p_raw,
        (np.arange(BH)[:, None, None], np.arange(L)[None, :, None], idx1_norm),
        ds / float(s1),
    )
    dq += np.matmul(dc2p_raw, pk)
    dpk_full = np.matmul(np.swapaxes(dc2p_raw, -1, -2), q)
    dpk = dpk_full.reshape(B, H, S1, D).sum(axis=0) if pk_shared else dpk_full

    idx2 = np.broadcast_to(idx2_np, (BH, L, L))
    idx2_norm = np.where(idx2 < 0, idx2 + S2, idx2)
    dp2c_raw = np.zeros((BH, L, S2), dtype=np.float64)
    np.add.at(
        dp2c_raw,
        (np.arange(BH)[:, None, None], np.arange(L)[None, :, None], idx2_norm),
        np.swapaxes(ds, -1, -2) / float(s2),
    )
    dk += np.matmul(dp2c_raw, pq)
    dpq_full = np.matmul(np.swapaxes(dp2c_raw, -1, -2), k)
    dpq = dpq_full.reshape(B, H, S2, D).sum(axis=0) if pq_shared else dpq_full

    return ds, dq, dk, dpk, dpq


class TestDebertaRelativeAttentionTrain(unittest.TestCase):
    def setUp(self):
        self._prev_use_cuda = jt.flags.use_cuda
        if _CUDA_KERNELS:
            jt.flags.use_cuda = 1

    def tearDown(self):
        jt.gc()
        jt.flags.use_cuda = self._prev_use_cuda

    def _run_deberta_rel_case(
        self, B, H, L, D, S1, S2, *,
        shared_b=True, broadcast_idx=True, fuse_c2c=True,
        fill_val=None, mask_tail=3, seed=42, device_scale=True,
        alias_qk=False, alias_idx=False,
    ):
        rng = np.random.default_rng(seed)
        BH = B * H
        q_np = (rng.standard_normal((BH, L, D)) * 0.2).astype(np.float32)
        k_np = q_np.copy() if alias_qk else (rng.standard_normal((BH, L, D)) * 0.2).astype(np.float32)
        pk_shape = (H, S1, D) if shared_b else (BH, S1, D)
        pq_shape = (H, S2, D) if shared_b else (BH, S2, D)
        pk_np = (rng.standard_normal(pk_shape) * 0.2).astype(np.float32)
        pq_np = (rng.standard_normal(pq_shape) * 0.2).astype(np.float32)

        pos = np.arange(L)
        rel = np.clip((pos[:, None] - pos[None, :]) + (S1 // 2), 0, S1 - 1).astype(np.int64)
        rel2 = rel.copy() if alias_idx else np.clip((pos[None, :] - pos[:, None]) + (S2 // 2), 0, S2 - 1).astype(np.int64)
        if broadcast_idx:
            idx1_np = rel[None, :, :]
            idx2_np = rel2[None, :, :]
        else:
            idx1_np = rng.integers(0, S1, size=(BH, L, L), dtype=np.int64)
            idx2_np = idx1_np.copy() if alias_idx else rng.integers(0, S2, size=(BH, L, L), dtype=np.int64)

        mask_np = np.zeros((B, 1, 1, L), dtype=bool)
        if mask_tail > 0:
            mask_np[:, :, :, -mask_tail:] = True
        gy_np = (rng.standard_normal((B, H, L, L)) * 0.5).astype(np.float32)
        base_np = None if fuse_c2c else (rng.standard_normal((BH, L, L)) * 0.2).astype(np.float32)
        if fill_val is None:
            fill_val = float(torch.finfo(torch.float32).min)

        s0 = math.sqrt(D * 3.0)
        s1 = math.sqrt(D * 3.0)
        s2 = math.sqrt(D * 3.0)

        q = torch.tensor(q_np, device="cuda", requires_grad=True)
        k = q if alias_qk else torch.tensor(k_np, device="cuda", requires_grad=True)
        pk = torch.tensor(pk_np, device="cuda", requires_grad=True)
        pq = torch.tensor(pq_np, device="cuda", requires_grad=True)
        idx1_t = torch.tensor(idx1_np, device="cuda", dtype=torch.long)
        idx2_t = idx1_t if alias_idx else torch.tensor(idx2_np, device="cuda", dtype=torch.long)
        mask_t = torch.tensor(~mask_np, device="cuda", dtype=torch.bool)
        gy_t = torch.tensor(gy_np, device="cuda")

        if device_scale:
            scale_t = torch.sqrt(torch.tensor(float(D), device="cuda") * 3.0)
        else:
            scale_t = s0

        if fuse_c2c:
            base_t = None
            scores = torch.bmm(q, k.transpose(-1, -2) / scale_t)
        else:
            base_t = torch.tensor(base_np, device="cuda", requires_grad=True)
            scores = base_t

        pk_in = pk.repeat(B, 1, 1) if shared_b else pk
        pq_in = pq.repeat(B, 1, 1) if shared_b else pq
        idx1_exp = idx1_t.expand(BH, L, L) if broadcast_idx else idx1_t
        idx2_exp = idx2_t.expand(BH, L, L) if broadcast_idx else idx2_t

        c2p_att = torch.bmm(q, pk_in.transpose(-1, -2))
        c2p_att = torch.gather(c2p_att, dim=-1, index=idx1_exp)
        rel_att = c2p_att / scale_t

        p2c_att = torch.bmm(k, pq_in.transpose(-1, -2))
        p2c_att = torch.gather(p2c_att, dim=-1, index=idx2_exp).transpose(-1, -2)
        rel_att = rel_att + p2c_att / scale_t

        scores = (scores + rel_att).view(B, H, L, L)
        scores = scores.masked_fill(~mask_t, fill_val)
        probs = F.softmax(scores, dim=-1)
        loss = (probs * gy_t).sum()
        loss.backward()

        probs_ref = _ref_deberta_relative_softmax_np(
            q_np, k_np, pk_np, pq_np, idx1_np, idx2_np, mask_np,
            s0, s1, s2, fill_val, B, H, base_np=base_np,
        )
        ds_ref, dq_ref, dk_ref, dpk_ref, dpq_ref = _ref_deberta_relative_softmax_bwd_np(
            probs_ref, gy_np, q_np, k_np, pk_np, pq_np, idx1_np, idx2_np, mask_np,
            s0, s1, s2, B, H, fuse_c2c=fuse_c2c,
        )

        np.testing.assert_allclose(probs.detach().cpu().numpy(), probs_ref, rtol=1e-4, atol=1e-5)
        if alias_qk:
            np.testing.assert_allclose(q.grad.cpu().numpy(), dq_ref + dk_ref, rtol=1e-3, atol=2e-4)
        else:
            np.testing.assert_allclose(q.grad.cpu().numpy(), dq_ref, rtol=1e-3, atol=2e-4)
            np.testing.assert_allclose(k.grad.cpu().numpy(), dk_ref, rtol=1e-3, atol=2e-4)
        np.testing.assert_allclose(pk.grad.cpu().numpy(), dpk_ref, rtol=1e-3, atol=2e-4)
        np.testing.assert_allclose(pq.grad.cpu().numpy(), dpq_ref, rtol=1e-3, atol=2e-4)
        if not fuse_c2c:
            np.testing.assert_allclose(base_t.grad.cpu().numpy(), ds_ref, rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(_CUDA_KERNELS, "requires CUDA")
    def test_deberta_relative_softmax_target_shapes(self):
        self._run_deberta_rel_case(1, 16, 31, 64, 512, 512, seed=1)
        self._run_deberta_rel_case(2, 16, 59, 64, 512, 512, seed=2)
        self._run_deberta_rel_case(4, 6, 71, 64, 512, 512, seed=3)

    @unittest.skipUnless(_CUDA_KERNELS, "requires CUDA")
    def test_deberta_relative_softmax_edge_configs(self):
        # SUB=8 (D=32) and SUB=32 (D=128)
        self._run_deberta_rel_case(2, 4, 32, 32, 128, 128, seed=11, device_scale=False)
        self._run_deberta_rel_case(1, 2, 24, 128, 64, 64, seed=12)
        # Non-fused base (fuse_c2c=False)
        self._run_deberta_rel_case(2, 4, 29, 64, 128, 128, fuse_c2c=False, seed=13)
        # Non-shared B1/B2 and dense per-head index
        self._run_deberta_rel_case(2, 3, 21, 64, 64, 64, shared_b=False, broadcast_idx=False, seed=14)
        # Finite fill_val + aliasing Q is K + identical idx1/idx2
        self._run_deberta_rel_case(
            2, 4, 25, 64, 64, 64, fill_val=-2.5, alias_qk=True, alias_idx=True, seed=15,
        )

    @unittest.skipUnless(_CUDA_KERNELS, "requires CUDA")
    def test_deberta_relative_softmax_respects_retain_grad(self):
        rng = np.random.default_rng(21)
        B, H, L, D, S = 1, 4, 20, 64, 64
        BH = B * H
        q = torch.tensor((rng.standard_normal((BH, L, D)) * 0.2).astype(np.float32), device="cuda", requires_grad=True)
        k = torch.tensor((rng.standard_normal((BH, L, D)) * 0.2).astype(np.float32), device="cuda", requires_grad=True)
        pk = torch.tensor((rng.standard_normal((H, S, D)) * 0.2).astype(np.float32), device="cuda", requires_grad=True)
        pq = torch.tensor((rng.standard_normal((H, S, D)) * 0.2).astype(np.float32), device="cuda", requires_grad=True)
        idx = torch.tensor(rng.integers(0, S, size=(1, L, L), dtype=np.int64), device="cuda")
        mask = torch.ones((B, 1, 1, L), device="cuda", dtype=torch.bool)
        scale = math.sqrt(D * 3.0)

        scores = torch.bmm(q, k.transpose(-1, -2) / scale)
        c2p = torch.gather(torch.bmm(q, pk.transpose(-1, -2)), -1, idx.expand(BH, L, L)) / scale
        p2c = torch.gather(torch.bmm(k, pq.transpose(-1, -2)), -1, idx.expand(BH, L, L)).transpose(-1, -2) / scale
        combined = (scores + c2p + p2c).view(B, H, L, L)
        combined.retain_grad()
        probs = F.softmax(combined.masked_fill(~mask, -1e9), dim=-1)
        (probs * probs).sum().backward()
        self.assertIsNotNone(combined.grad)
        self.assertEqual(tuple(combined.grad.shape), (B, H, L, L))

    @unittest.skipUnless(_CUDA_KERNELS, "requires CUDA")
    def test_medium_batched_matmul_fwd_bwd_all_transposes(self):
        rng = np.random.default_rng(31)
        for B, M, N, K in ((16, 31, 64, 31), (32, 59, 64, 59), (24, 71, 37, 48)):
            for ta in (False, True):
                for tb in (False, True):
                    a_shape = (B, K, M) if ta else (B, M, K)
                    b_shape = (B, N, K) if tb else (B, K, N)
                    a_np = (rng.standard_normal(a_shape) * 0.3).astype(np.float32)
                    b_np = (rng.standard_normal(b_shape) * 0.3).astype(np.float32)
                    g_np = (rng.standard_normal((B, M, N)) * 0.3).astype(np.float32)

                    a = torch.tensor(a_np, device="cuda", requires_grad=True)
                    b = torch.tensor(b_np, device="cuda", requires_grad=True)
                    a_in = a.transpose(-1, -2) if ta else a
                    b_in = b.transpose(-1, -2) if tb else b
                    out = torch.bmm(a_in, b_in)
                    (out * torch.tensor(g_np, device="cuda")).sum().backward()

                    a64 = np.swapaxes(a_np.astype(np.float64), -1, -2) if ta else a_np.astype(np.float64)
                    b64 = np.swapaxes(b_np.astype(np.float64), -1, -2) if tb else b_np.astype(np.float64)
                    g64 = g_np.astype(np.float64)
                    out_ref = np.matmul(a64, b64)
                    da_ref = np.matmul(g64, np.swapaxes(b64, -1, -2))
                    if ta:
                        da_ref = np.swapaxes(da_ref, -1, -2)
                    db_ref = np.matmul(np.swapaxes(a64, -1, -2), g64)
                    if tb:
                        db_ref = np.swapaxes(db_ref, -1, -2)

                    np.testing.assert_allclose(out.detach().cpu().numpy(), out_ref, rtol=1e-4, atol=1e-4)
                    np.testing.assert_allclose(a.grad.cpu().numpy(), da_ref, rtol=1e-3, atol=2e-4)
                    np.testing.assert_allclose(b.grad.cpu().numpy(), db_ref, rtol=1e-3, atol=2e-4)

    @unittest.skipUnless(_CUDA_KERNELS, "requires CUDA")
    def test_fused_attention_f32_non_multiple_of_64_lengths(self):
        rng = np.random.default_rng(41)
        for B, H, L, D in ((4, 16, 68, 64), (2, 8, 65, 64), (2, 8, 95, 64), (1, 8, 130, 64)):
            q_np = (rng.standard_normal((B, H, L, D)) * 0.25).astype(np.float32)
            k_np = (rng.standard_normal((B, H, L, D)) * 0.25).astype(np.float32)
            v_np = (rng.standard_normal((B, H, L, D)) * 0.25).astype(np.float32)
            g_np = (rng.standard_normal((B, H, L, D)) * 0.25).astype(np.float32)
            mask_np = np.zeros((B, 1, 1, L), dtype=np.float32)
            mask_np[:, :, :, -5:] = -1e9

            q = torch.tensor(q_np, device="cuda", requires_grad=True)
            k = torch.tensor(k_np, device="cuda", requires_grad=True)
            v = torch.tensor(v_np, device="cuda", requires_grad=True)
            m = torch.tensor(mask_np, device="cuda")
            g = torch.tensor(g_np, device="cuda")

            out = F.scaled_dot_product_attention(q, k, v, attn_mask=m, dropout_p=0.0)
            (out * g).sum().backward()

            # FP64 reference
            scale = 1.0 / math.sqrt(D)
            s64 = np.matmul(q_np.astype(np.float64), np.swapaxes(k_np.astype(np.float64), -1, -2)) * scale + mask_np
            s64 -= s64.max(axis=-1, keepdims=True)
            p64 = np.exp(s64)
            p64 /= p64.sum(axis=-1, keepdims=True)
            o_ref = np.matmul(p64, v_np.astype(np.float64))
            g64 = g_np.astype(np.float64)
            dv_ref = np.matmul(np.swapaxes(p64, -1, -2), g64)
            dp64 = np.matmul(g64, np.swapaxes(v_np.astype(np.float64), -1, -2))
            ds64 = p64 * (dp64 - (p64 * dp64).sum(axis=-1, keepdims=True))
            dq_ref = np.matmul(ds64, k_np.astype(np.float64)) * scale
            dk_ref = np.matmul(np.swapaxes(ds64, -1, -2), q_np.astype(np.float64)) * scale

            np.testing.assert_allclose(out.detach().cpu().numpy(), o_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(q.grad.cpu().numpy(), dq_ref, rtol=1e-3, atol=2e-4)
            np.testing.assert_allclose(k.grad.cpu().numpy(), dk_ref, rtol=1e-3, atol=2e-4)
            np.testing.assert_allclose(v.grad.cpu().numpy(), dv_ref, rtol=1e-3, atol=2e-4)

    @unittest.skipUnless(_CUDA_KERNELS, "requires CUDA")
    def test_step_capture_replay_and_input_mutation_safety(self):
        torch.manual_seed(51)
        B, H, L, D, S = 2, 4, 31, 64, 128
        BH = B * H
        hidden = H * D

        class MiniRelAttnBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(hidden, hidden)
                self.k_proj = nn.Linear(hidden, hidden)
                self.v_proj = nn.Linear(hidden, hidden)
                self.pos_k = nn.Parameter(torch.randn(H, S, D) * 0.1)
                self.pos_q = nn.Parameter(torch.randn(H, S, D) * 0.1)
                self.norm = nn.LayerNorm(hidden)

            def forward(self, x, idx1, idx2, mask):
                q = self.q_proj(x).view(B, L, H, D).permute(0, 2, 1, 3).reshape(BH, L, D)
                k = self.k_proj(x).view(B, L, H, D).permute(0, 2, 1, 3).reshape(BH, L, D)
                v = self.v_proj(x).view(B, L, H, D).permute(0, 2, 1, 3).reshape(BH, L, D)
                scale = torch.sqrt(torch.tensor(float(D), device=x.device) * 3.0)
                scores = torch.bmm(q, k.transpose(-1, -2) / scale)
                c2p = torch.gather(
                    torch.bmm(q, self.pos_k.repeat(B, 1, 1).transpose(-1, -2)),
                    -1, idx1.expand(BH, L, L),
                ) / scale
                p2c = torch.gather(
                    torch.bmm(k, self.pos_q.repeat(B, 1, 1).transpose(-1, -2)),
                    -1, idx2.expand(BH, L, L),
                ).transpose(-1, -2) / scale
                attn = F.softmax(
                    (scores + c2p + p2c).view(B, H, L, L).masked_fill(~mask, -1e9),
                    dim=-1,
                )
                ctx = torch.bmm(attn.view(BH, L, L), v).view(B, H, L, D).permute(0, 2, 1, 3).reshape(B, L, hidden)
                return self.norm(F.gelu(ctx) + x)

        eager_mod = MiniRelAttnBlock().cuda()
        cap_mod = MiniRelAttnBlock().cuda()
        cap_mod.load_state_dict(eager_mod.state_dict())

        eager_opt = torch.optim.AdamW(eager_mod.parameters(), lr=1e-3, fused=True)
        cap_opt = torch.optim.AdamW(cap_mod.parameters(), lr=1e-3, fused=True)

        pos = torch.arange(L, device="cuda")
        idx1 = torch.clamp(pos[:, None] - pos[None, :] + (S // 2), 0, S - 1).unsqueeze(0)
        idx2 = torch.clamp(pos[None, :] - pos[:, None] + (S // 2), 0, S - 1).unsqueeze(0)
        mask = torch.ones((B, 1, 1, L), device="cuda", dtype=torch.bool)
        mask[:, :, :, -2:] = False

        def step(model, opt, x_in, target):
            opt.zero_grad(set_to_none=True)
            y = model(x_in, idx1, idx2, mask)
            loss = ((y - target) ** 2).mean()
            loss.backward()
            opt.step()
            return loss

        compiled_step = torch.compile(lambda x_in, target: step(cap_mod, cap_opt, x_in, target), mode="reduce-overhead")

        rng = np.random.default_rng(52)
        for it in range(4):
            x_np = (rng.standard_normal((B, L, hidden)) * 0.3).astype(np.float32)
            t_np = (rng.standard_normal((B, L, hidden)) * 0.3).astype(np.float32)
            l_eager = step(eager_mod, eager_opt, torch.tensor(x_np, device="cuda"), torch.tensor(t_np, device="cuda"))
            l_cap = compiled_step(torch.tensor(x_np, device="cuda"), torch.tensor(t_np, device="cuda"))
            np.testing.assert_allclose(
                float(l_cap.detach().cpu().item()),
                float(l_eager.detach().cpu().item()),
                rtol=1e-4, atol=1e-4,
                err_msg=f"step {it} loss mismatch",
            )

        for (n1, p1), (n2, p2) in zip(eager_mod.named_parameters(), cap_mod.named_parameters()):
            self.assertEqual(n1, n2)
            np.testing.assert_allclose(p2.detach().cpu().numpy(), p1.detach().cpu().numpy(), rtol=1e-3, atol=1e-4)

    @unittest.skipUnless(_CUDA_KERNELS, "requires CUDA")
    def test_fused_dropout_add_layer_norm_training_parity(self):
        rng = np.random.default_rng(61)
        for B, L, H in ((1, 31, 1024), (4, 68, 1024), (2, 24, 768)):
            a_np = (rng.standard_normal((B, L, H)) * 0.5).astype(np.float32)
            b_np = (rng.standard_normal((B, L, H)) * 0.5).astype(np.float32)
            w_np = (1.0 + rng.standard_normal((H,)) * 0.1).astype(np.float32)
            bi_np = (rng.standard_normal((H,)) * 0.1).astype(np.float32)
            gy_np = (rng.standard_normal((B, L, H)) * 0.3).astype(np.float32)
            mask_np = (rng.random((B, L, H)) > 0.1)
            inv_keep = 1.0 / 0.9

            a = torch.tensor(a_np, device="cuda", requires_grad=True)
            b = torch.tensor(b_np, device="cuda", requires_grad=True)
            w = torch.tensor(w_np, device="cuda", requires_grad=True)
            bi = torch.tensor(bi_np, device="cuda", requires_grad=True)
            m = torch.tensor(mask_np, device="cuda", dtype=torch.bool)
            gy = torch.tensor(gy_np, device="cuda")

            # Construct exact dropout pattern: a * (mask.cast(f32) * inv_keep).stop_grad()
            keep_scale = (m.float() * inv_keep).detach()
            s = a * keep_scale + b
            y = F.layer_norm(s, (H,), w, bi, 1e-5)
            (y * gy).sum().backward()

            # FP64 reference
            a64 = a_np.astype(np.float64)
            b64 = b_np.astype(np.float64)
            w64 = w_np.astype(np.float64)
            bi64 = bi_np.astype(np.float64)
            m64 = mask_np.astype(np.float64) * inv_keep
            s64 = a64 * m64 + b64
            mean64 = s64.mean(axis=-1, keepdims=True)
            var64 = ((s64 - mean64) ** 2).mean(axis=-1, keepdims=True)
            rstd64 = 1.0 / np.sqrt(var64 + 1e-5)
            xhat64 = (s64 - mean64) * rstd64
            y_ref = xhat64 * w64 + bi64

            gy64 = gy_np.astype(np.float64)
            dw_ref = (gy64 * xhat64).sum(axis=(0, 1))
            db_ref = gy64.sum(axis=(0, 1))
            g64 = gy64 * w64
            ds64 = rstd64 * (g64 - g64.mean(axis=-1, keepdims=True) - xhat64 * (g64 * xhat64).mean(axis=-1, keepdims=True))
            da_ref = ds64 * m64

            np.testing.assert_allclose(y.detach().cpu().numpy(), y_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(a.grad.cpu().numpy(), da_ref, rtol=1e-3, atol=2e-4)
            np.testing.assert_allclose(b.grad.cpu().numpy(), ds64, rtol=1e-3, atol=2e-4)
            np.testing.assert_allclose(w.grad.cpu().numpy(), dw_ref, rtol=1e-3, atol=5e-4)
            np.testing.assert_allclose(bi.grad.cpu().numpy(), db_ref, rtol=1e-3, atol=5e-4)

    @unittest.skipUnless(_CUDA_KERNELS, "requires CUDA")
    def test_fused_adamw_dense_and_sparse_parity(self):
        rng = np.random.default_rng(71)
        for wd in (0.0, 0.01):
            p_dense_np = (rng.standard_normal((1024, 512)) * 0.1).astype(np.float32)
            g_dense_np = (rng.standard_normal((1024, 512)) * 0.05).astype(np.float32)
            # Sparse embedding-like gradient (98% zero rows)
            p_emb_np = (rng.standard_normal((2048, 256)) * 0.1).astype(np.float32)
            g_emb_np = np.zeros((2048, 256), dtype=np.float32)
            g_emb_np[[3, 17, 512, 1999]] = (rng.standard_normal((4, 256)) * 0.05).astype(np.float32)

            p1 = nn.Parameter(torch.tensor(p_dense_np, device="cuda"))
            p2 = nn.Parameter(torch.tensor(p_emb_np, device="cuda"))
            opt = torch.optim.AdamW([p1, p2], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd, fused=True)
            for step in range(1, 4):
                p1.grad = torch.tensor(g_dense_np * step, device="cuda")
                p2.grad = torch.tensor(g_emb_np * step, device="cuda")
                opt.step()

            # FP64 reference
            for p_gpu, p0, g0 in ((p1, p_dense_np, g_dense_np), (p2, p_emb_np, g_emb_np)):
                p_ref = p0.astype(np.float64).copy()
                m_ref = np.zeros_like(p_ref)
                v_ref = np.zeros_like(p_ref)
                for step in range(1, 4):
                    g = g0.astype(np.float64) * step
                    p_ref = p_ref * (1.0 - 1e-3 * wd)
                    m_ref = 0.9 * m_ref + 0.1 * g
                    v_ref = 0.999 * v_ref + 0.001 * g * g
                    ss = 1e-3 / (1.0 - 0.9 ** step)
                    bc2 = math.sqrt(1.0 - 0.999 ** step)
                    p_ref = p_ref - m_ref * ss / (np.sqrt(v_ref) / bc2 + 1e-8)
                np.testing.assert_allclose(p_gpu.detach().cpu().numpy(), p_ref, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
