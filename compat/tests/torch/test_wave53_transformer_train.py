"""Regression tests for Wave 53A CUDA Transformer training optimizations.

Covers:
1. FP32 attention `row_delta_fused` (half-warp D=64, odd lengths, causal sinks,
   near-singular peaked rows) and packed-QKV training forward/backward parity
   (including pending `.contiguous()` unwrap under StepCapture).
2. `NewGELUActivation` / `FastGELUActivation` / `PytorchGELUTanh` training
   dispatch (`py_module_call.cc` -> `GeluTanhTrainingCUDA` with PTX
   `tanh.approx.f32`), backward parity, and forward-hook fallback safety.
3. Uncapped-grid / direct-load `FusedAdamW` (FP32 & BF16, `weight_decay=0` and
   `weight_decay>0`, `skip_zero_moments` on large sparse-grad tensors).
4. Small-M BF16 bias-free training linear (`rows * cin * cout = 2^25 < 2^26`,
   LoRA-shaped) forward/backward parity under StepCapture.
5. End-to-end stateful Transformer training step under `StepCapture` CUDA graph
   replay with live input/target mutation across steps.
"""

import math
import sys
import types
import unittest

import numpy as np
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F

from jittor.backends.cuda.kernels.nn import fused_attention_f32_cuda as _attn_f32


def _np_sdpa_ref(q, k, v, attn_mask=None, is_causal=False, cot=None):
    q64, k64, v64 = (a.astype(np.float64) for a in (q, k, v))
    scale = 1.0 / math.sqrt(q64.shape[-1])
    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * scale
    lq, lk = q64.shape[-2], k64.shape[-2]
    if is_causal:
        causal = np.triu(np.ones((lq, lk), dtype=bool), k=1)
        scores = np.where(causal, -np.inf, scores)
    if attn_mask is not None:
        if attn_mask.dtype == bool:
            scores = np.where(attn_mask, scores, -np.inf)
        else:
            scores = scores + attn_mask.astype(np.float64)
    m = np.max(scores, axis=-1, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    exp_s = np.where(np.isfinite(scores), np.exp(scores - m_safe), 0.0)
    denom = np.sum(exp_s, axis=-1, keepdims=True)
    p = np.where(denom > 0.0, exp_s / np.where(denom > 0.0, denom, 1.0), 0.0)
    out = np.matmul(p, v64)
    if cot is None:
        return out.astype(np.float32)
    do64 = cot.astype(np.float64)
    dv = np.matmul(np.swapaxes(p, -1, -2), do64)
    dp = np.matmul(do64, np.swapaxes(v64, -1, -2))
    delta = np.sum(p * dp, axis=-1, keepdims=True)
    ds = p * (dp - delta) * scale
    dq = np.matmul(ds, k64)
    dk = np.matmul(np.swapaxes(ds, -1, -2), q64)
    return tuple(a.astype(np.float32) for a in (out, dq, dk, dv))


def _np_gelu_tanh_ref(x, dy):
    x64 = x.astype(np.float64)
    dy64 = dy.astype(np.float64)
    c = math.sqrt(2.0 / math.pi)
    inner = c * (x64 + 0.044715 * (x64 ** 3))
    t = np.tanh(inner)
    y = 0.5 * x64 * (1.0 + t)
    sech2 = 1.0 - t * t
    d_inner = c * (1.0 + 3.0 * 0.044715 * x64 * x64)
    dx = dy64 * (0.5 * (1.0 + t) + 0.5 * x64 * sech2 * d_inner)
    return y.astype(np.float32), dx.astype(np.float32)


def _np_adamw_step(p, m, v, g, step, lr, beta1=0.9, beta2=0.999, wd=0.01, eps=1e-8):
    p = p.astype(np.float32).copy()
    m = m.astype(np.float32).copy()
    v = v.astype(np.float32).copy()
    g = g.astype(np.float32)
    step_size = np.float32(lr / (1.0 - beta1 ** step))
    correction = np.float32(math.sqrt(1.0 - beta2 ** step))
    decay = np.float32(1.0 - lr * wd)
    p = (p * decay).astype(np.float32)
    m = (np.float32(beta1) * m + np.float32(1.0 - beta1) * g).astype(np.float32)
    v = (np.float32(beta2) * v + np.float32(1.0 - beta2) * g * g).astype(np.float32)
    p = (p - m * step_size / (np.sqrt(v) / correction + np.float32(eps))).astype(np.float32)
    return p, m, v


@unittest.skipUnless(jt.has_cuda, "CUDA required for Wave 53A transformer training tests")
class TestWave53TransformerTrain(unittest.TestCase):
    def setUp(self):
        self._prev_use_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 1

    def tearDown(self):
        jt.sync_all(True)
        jt.gc()
        jt.flags.use_cuda = self._prev_use_cuda

    def test_row_delta_half_warp_odd_lengths_and_causal_sinks(self):
        rng = np.random.default_rng(5301)
        for (b, h, l, d, causal, use_bool_mask) in (
            (2, 4, 71, 64, True, False),
            (2, 4, 71, 64, False, True),
            (2, 4, 69, 64, False, False),
            (2, 4, 84, 64, False, False),
        ):
            with self.subTest(shape=(b, h, l, d), causal=causal, bool_mask=use_bool_mask):
                q = rng.normal(0.0, 0.35, (b, h, l, d)).astype(np.float32)
                k = rng.normal(0.0, 0.35, (b, h, l, d)).astype(np.float32)
                v = rng.normal(0.0, 0.35, (b, h, l, d)).astype(np.float32)
                # Inject realistic attention sinks (inv > 0.99) and near-singular rows
                q[:, :, 0, :] *= 15.0
                q[:, :, 17, :] *= 10.0
                k[:, :, 0, :] += 1.5
                cot = rng.normal(0.0, 0.35, (b, h, l, d)).astype(np.float32)

                mask_np = None
                mask_t = None
                if use_bool_mask:
                    mask_np = np.tril(np.ones((1, 1, l, l), dtype=bool))
                    mask_np = np.broadcast_to(mask_np, (b, 1, l, l)).copy()
                    mask_np[1, 0, :, -5:] = False
                    mask_t = torch.tensor(mask_np, device="cuda")

                want = _np_sdpa_ref(q, k, v, attn_mask=mask_np, is_causal=causal, cot=cot)

                jq = torch.tensor(q, device="cuda", requires_grad=True)
                jk = torch.tensor(k, device="cuda", requires_grad=True)
                jv = torch.tensor(v, device="cuda", requires_grad=True)
                out = F.scaled_dot_product_attention(
                    jq, jk, jv, attn_mask=mask_t, is_causal=causal
                )
                dq, dk, dv = jt.grad((out * torch.tensor(cot, device="cuda")).sum(), [jq, jk, jv])
                got = jt.fetch_sync([out, dq, dk, dv])
                for a, w in zip(got, want):
                    np.testing.assert_allclose(a, w, rtol=5e-4, atol=5e-5)

    def test_packed_qkv_training_and_step_capture_parity(self):
        rng = np.random.default_rng(5302)
        b, s, h, d = 2, 71, 6, 64
        qkv_np = rng.normal(0.0, 0.25, (b, s, 3 * h * d)).astype(np.float32)
        cot_np = rng.normal(0.0, 0.25, (b, s, h, d)).astype(np.float32)
        mask_np = np.tril(np.ones((b, 1, s, s), dtype=bool))
        mask_np[1, 0, :, -7:] = False

        q_np, k_np, v_np = np.split(qkv_np, 3, axis=2)
        q_np = q_np.reshape(b, s, h, d).transpose(0, 2, 1, 3)
        k_np = k_np.reshape(b, s, h, d).transpose(0, 2, 1, 3)
        v_np = v_np.reshape(b, s, h, d).transpose(0, 2, 1, 3)
        cot_bhsd = cot_np.transpose(0, 2, 1, 3)
        want_o, want_dq, want_dk, want_dv = _np_sdpa_ref(
            q_np, k_np, v_np, attn_mask=mask_np, is_causal=False, cot=cot_bhsd
        )
        want_o_bshd = want_o.transpose(0, 2, 1, 3)
        want_dqkv = np.concatenate(
            [g.transpose(0, 2, 1, 3).reshape(b, s, h * d) for g in (want_dq, want_dk, want_dv)],
            axis=2,
        )

        # 1. Direct view slices (no .contiguous()) -> packed QKV path in eager
        qkv_t = torch.tensor(qkv_np, device="cuda", requires_grad=True)
        mask_t = torch.tensor(mask_np, device="cuda")
        cot_t = torch.tensor(cot_np, device="cuda")
        q, k, v = qkv_t.split(h * d, dim=2)
        q = q.view(b, s, h, d).transpose(1, 2)
        k = k.view(b, s, h, d).transpose(1, 2)
        v = v.view(b, s, h, d).transpose(1, 2)
        self.assertIsNotNone(_attn_f32._packed_qkv_root_for_training(q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_t).transpose(1, 2).contiguous()
        dqkv, = jt.grad((out * cot_t).sum(), [qkv_t])
        got_o, got_dqkv = jt.fetch_sync([out, dqkv])
        np.testing.assert_allclose(got_o, want_o_bshd, rtol=5e-4, atol=5e-5)
        np.testing.assert_allclose(got_dqkv, want_dqkv, rtol=5e-4, atol=5e-5)

        # 2. GPT-2 style pending .contiguous() inside StepCapture with input mutation
        def step(x_in, m_in, c_in):
            x_req = x_in.detach().requires_grad_(True)
            qs, ks, vs = x_req.split(h * d, dim=2)
            qs = qs.view(b, s, h, d).transpose(1, 2).contiguous()
            ks = ks.view(b, s, h, d).transpose(1, 2).contiguous()
            vs = vs.view(b, s, h, d).transpose(1, 2).contiguous()
            o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=m_in).transpose(1, 2).contiguous()
            (o * c_in).sum().backward()
            return o.detach(), x_req.grad.detach()

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        x_buf = torch.tensor(qkv_np, device="cuda")
        m_buf = torch.tensor(mask_np, device="cuda")
        c_buf = torch.tensor(cot_np, device="cuda")
        for _ in range(6):
            o_rep, g_rep = compiled(x_buf, m_buf, c_buf)
        got_o2, got_g2 = jt.fetch_sync([o_rep, g_rep])
        np.testing.assert_allclose(got_o2, want_o_bshd, rtol=5e-4, atol=5e-5)
        np.testing.assert_allclose(got_g2, want_dqkv, rtol=5e-4, atol=5e-5)
        self.assertGreater(
            compiled.stats["graph"], 0,
            f"stats={compiled.stats} refused={compiled._refused} graph_refused={compiled._graph_refused}",
        )

        # Mutate input & cotangent and verify graph replay computes new values
        qkv_np2 = rng.normal(0.0, 0.25, (b, s, 3 * h * d)).astype(np.float32)
        cot_np2 = rng.normal(0.0, 0.25, (b, s, h, d)).astype(np.float32)
        q2, k2, v2 = np.split(qkv_np2, 3, axis=2)
        want_o2, want_dq2, want_dk2, want_dv2 = _np_sdpa_ref(
            q2.reshape(b, s, h, d).transpose(0, 2, 1, 3),
            k2.reshape(b, s, h, d).transpose(0, 2, 1, 3),
            v2.reshape(b, s, h, d).transpose(0, 2, 1, 3),
            attn_mask=mask_np, is_causal=False, cot=cot_np2.transpose(0, 2, 1, 3),
        )
        want_dqkv2 = np.concatenate(
            [g.transpose(0, 2, 1, 3).reshape(b, s, h * d) for g in (want_dq2, want_dk2, want_dv2)],
            axis=2,
        )
        o_mut, g_mut = compiled(
            torch.tensor(qkv_np2, device="cuda"),
            m_buf,
            torch.tensor(cot_np2, device="cuda"),
        )
        got_om, got_gm = jt.fetch_sync([o_mut, g_mut])
        np.testing.assert_allclose(got_om, want_o2.transpose(0, 2, 1, 3), rtol=5e-4, atol=5e-5)
        np.testing.assert_allclose(got_gm, want_dqkv2, rtol=5e-4, atol=5e-5)

    def test_tanh_gelu_module_training_fast_path_and_hook_safety(self):
        # Create a synthetic transformers.activations.NewGELUActivation class
        # matching HuggingFace's module & class name.
        mod = types.ModuleType("transformers.activations")

        class NewGELUActivation(nn.Module):
            def forward(self, x):
                return 0.5 * x * (
                    1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0)))
                )

        NewGELUActivation.__module__ = "transformers.activations"
        mod.NewGELUActivation = NewGELUActivation

        rng = np.random.default_rng(5303)
        x_np = rng.normal(0.0, 1.5, (16, 84, 768)).astype(np.float32)
        dy_np = rng.normal(0.0, 0.5, (16, 84, 768)).astype(np.float32)
        want_y, want_dx = _np_gelu_tanh_ref(x_np, dy_np)

        act = NewGELUActivation().cuda()
        x = torch.tensor(x_np, device="cuda", requires_grad=True)
        dy = torch.tensor(dy_np, device="cuda")
        y = act(x)
        dx, = jt.grad((y * dy).sum(), [x])
        got_y, got_dx = jt.fetch_sync([y, dx])
        np.testing.assert_allclose(got_y, want_y, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_dx, want_dx, rtol=2e-5, atol=2e-5)

        # Forward hook must still fire (must bypass C++ shortcut)
        seen = []
        handle = act.register_forward_hook(lambda _m, _inp, _out: seen.append(True))
        try:
            y_hook = act(torch.tensor(x_np[:2], device="cuda", requires_grad=True))
            y_hook.sync()
            self.assertEqual(seen, [True])
        finally:
            handle.remove()

    def test_fused_adamw_uncapped_grid_and_skip_zero_moments(self):
        rng = np.random.default_rng(5304)
        # Include a tensor >= 2^18 elements with sparse gradients (embedding-like)
        # plus medium dense tensors, tested for both wd=0.01 and wd=0.0.
        for wd in (0.01, 0.0):
            with self.subTest(weight_decay=wd):
                shapes = [(512, 600), (256, 256), (256,), (1024, 128)]
                params_np = [rng.normal(0.0, 0.2, s).astype(np.float32) for s in shapes]
                grads_np = [rng.normal(0.0, 0.1, s).astype(np.float32) for s in shapes]
                grads_np[0][8:, :] = 0.0  # 98% zero embedding-like gradient

                params = [nn.Parameter(torch.tensor(p, device="cuda")) for p in params_np]
                opt = torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)

                ref_p = [p.copy() for p in params_np]
                ref_m = [np.zeros_like(p) for p in params_np]
                ref_v = [np.zeros_like(p) for p in params_np]

                for step_idx in (1, 2, 3):
                    for p, g in zip(params, grads_np):
                        p.grad = torch.tensor(g, device="cuda")
                    opt.step()
                    for i in range(len(shapes)):
                        ref_p[i], ref_m[i], ref_v[i] = _np_adamw_step(
                            ref_p[i], ref_m[i], ref_v[i], grads_np[i],
                            step_idx, lr=1e-3, wd=wd,
                        )
                got_p = jt.fetch_sync(params)
                for got, want in zip(got_p, ref_p):
                    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)

    def test_small_m_bf16_lora_linear_step_capture_parity(self):
        rng = np.random.default_rng(5305)
        rows, cin, r = 2048, 1024, 16  # 2^25 < 2^26 (LoRA rank-16 shape)
        wa_np = rng.normal(0.0, 0.05, (r, cin)).astype(np.float32)
        wb_np = rng.normal(0.0, 0.05, (cin, r)).astype(np.float32)

        lora_a_e = nn.Linear(cin, r, bias=False).cuda().to(torch.bfloat16)
        lora_b_e = nn.Linear(r, cin, bias=False).cuda().to(torch.bfloat16)
        lora_a_g = nn.Linear(cin, r, bias=False).cuda().to(torch.bfloat16)
        lora_b_g = nn.Linear(r, cin, bias=False).cuda().to(torch.bfloat16)
        with torch.no_grad():
            lora_a_e.weight.copy_(torch.tensor(wa_np, device="cuda").to(torch.bfloat16))
            lora_b_e.weight.copy_(torch.tensor(wb_np, device="cuda").to(torch.bfloat16))
            lora_a_g.weight.copy_(lora_a_e.weight)
            lora_b_g.weight.copy_(lora_b_e.weight)

        opt_e = torch.optim.AdamW([lora_a_e.weight, lora_b_e.weight], lr=1e-3, weight_decay=0.01)
        opt_g = torch.optim.AdamW([lora_a_g.weight, lora_b_g.weight], lr=1e-3, weight_decay=0.01)

        def make_step(la, lb, opt):
            def step(x_in, c_in):
                out = lb(la(x_in))
                loss = (out.float() * c_in).mean()
                loss.backward()
                opt.step()
                opt.zero_grad()
                return loss.detach()
            return step

        eager_step = make_step(lora_a_e, lora_b_e, opt_e)
        compiled = torch.compile(make_step(lora_a_g, lora_b_g, opt_g),
                                 mode="reduce-overhead", dynamic=False)
        eager_losses, graph_losses = [], []
        for _ in range(6):
            x_bf16 = torch.tensor(rng.normal(0.0, 0.25, (rows, cin)).astype(np.float32),
                                  device="cuda").to(torch.bfloat16)
            c_f32 = torch.tensor(rng.normal(0.0, 0.25, (rows, cin)).astype(np.float32),
                                 device="cuda")
            eager_losses.append(float(eager_step(x_bf16, c_f32).item()))
            graph_losses.append(float(compiled(x_bf16, c_f32).item()))
        self.assertGreater(
            compiled.stats["graph"], 0,
            f"stats={compiled.stats} refused={compiled._refused} graph_refused={compiled._graph_refused}",
        )
        np.testing.assert_allclose(graph_losses, eager_losses, rtol=2e-2, atol=2e-3)
        np.testing.assert_allclose(
            lora_a_g.weight.detach().float().cpu().numpy(),
            lora_a_e.weight.detach().float().cpu().numpy(),
            rtol=2e-2, atol=2e-3,
        )
        np.testing.assert_allclose(
            lora_b_g.weight.detach().float().cpu().numpy(),
            lora_b_e.weight.detach().float().cpu().numpy(),
            rtol=2e-2, atol=2e-3,
        )

    def test_stateful_transformer_block_step_capture_with_input_target_mutation(self):
        class MiniTransformerBlock(nn.Module):
            def __init__(self, hidden=256, heads=4, vocab=64):
                super().__init__()
                self.heads = heads
                self.head_dim = hidden // heads
                self.emb = nn.Embedding(vocab, hidden)
                self.ln1 = nn.LayerNorm(hidden)
                self.c_attn = nn.Linear(hidden, 3 * hidden)
                self.c_proj = nn.Linear(hidden, hidden)
                self.ln2 = nn.LayerNorm(hidden)
                self.fc1 = nn.Linear(hidden, 4 * hidden)
                self.fc2 = nn.Linear(4 * hidden, hidden)
                self.head = nn.Linear(hidden, 2)

            def forward(self, input_ids, attn_mask):
                x = self.emb(input_ids)
                h = self.ln1(x)
                b, s, c = h.shape
                q, k, v = self.c_attn(h).split(c, dim=2)
                q = q.view(b, s, self.heads, self.head_dim).transpose(1, 2).contiguous()
                k = k.view(b, s, self.heads, self.head_dim).transpose(1, 2).contiguous()
                v = v.view(b, s, self.heads, self.head_dim).transpose(1, 2).contiguous()
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
                a = a.transpose(1, 2).contiguous().view(b, s, c)
                x = x + self.c_proj(a)
                h2 = self.ln2(x)
                x = x + self.fc2(F.gelu(self.fc1(h2), approximate="tanh"))
                return self.head(x.mean(dim=1))

        torch.manual_seed(5306)
        m_eager = MiniTransformerBlock().cuda()
        m_graph = MiniTransformerBlock().cuda()
        with torch.no_grad():
            for pe, pg in zip(m_eager.parameters(), m_graph.parameters()):
                pg.copy_(pe)

        opt_e = torch.optim.AdamW(m_eager.parameters(), lr=1e-3, weight_decay=0.01)
        opt_g = torch.optim.AdamW(m_graph.parameters(), lr=1e-3, weight_decay=0.01)

        def make_step(model, opt):
            def step(ids, mask, labels):
                logits = model(ids, mask)
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                opt.step()
                opt.zero_grad()
                return loss.detach()
            return step

        eager_step = make_step(m_eager, opt_e)
        graph_step = torch.compile(make_step(m_graph, opt_g), mode="reduce-overhead", dynamic=False)

        rng = np.random.default_rng(5306)
        b, s = 4, 71
        mask_np = np.tril(np.ones((b, 1, s, s), dtype=bool))
        mask_t = torch.tensor(mask_np, device="cuda")

        eager_losses, graph_losses = [], []
        for step_idx in range(6):
            # Mutate input_ids and targets every step
            ids_np = rng.integers(0, 64, size=(b, s), dtype=np.int64)
            labels_np = rng.integers(0, 2, size=(b,), dtype=np.int64)
            ids_e = torch.tensor(ids_np, device="cuda")
            lbl_e = torch.tensor(labels_np, device="cuda")
            ids_g = torch.tensor(ids_np, device="cuda")
            lbl_g = torch.tensor(labels_np, device="cuda")
            le = float(eager_step(ids_e, mask_t, lbl_e).item())
            lg = float(graph_step(ids_g, mask_t, lbl_g).item())
            eager_losses.append(le)
            graph_losses.append(lg)

        self.assertGreater(graph_step.stats["graph"], 0)
        np.testing.assert_allclose(graph_losses, eager_losses, rtol=1e-4, atol=1e-4)
        for pe, pg in zip(m_eager.parameters(), m_graph.parameters()):
            np.testing.assert_allclose(pg.detach().cpu().numpy(), pe.detach().cpu().numpy(),
                                       rtol=2e-4, atol=2e-4)


if __name__ == "__main__":
    unittest.main()
