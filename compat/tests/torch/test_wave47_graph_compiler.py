"""Wave 47D graph-level compiler & training-graph optimization regression tests.

Covers:
1. Complete single-axis disjoint slice partition backward in `src/core/grad.cc`
   (axis-0 zero-copy aliasing via `make_empty` + `setitem(ns_void)` and
   non-axis-0 single-kernel `fast_cat_n`, plus partial/overlapping safety).
2. Differentiable fast small/medium/wide CUDA `torch.topk` forward + backward
   (no `cub_argsort` fallback on small rows, exact tie-breaking & scatter grad).
3. Vectorized BF16/FP16 & frozen-gamma training `RMSNorm` + single-round
   `torch.nn.RMSNorm` / `F.rms_norm` training dispatch.
4. End-to-end CUDA-Graph-captured (`torch.compile(mode="reduce-overhead")`)
   training step parity for MoE and Decoder/LoRA blocks.
"""

import os
import numpy as np
import pytest
import torch
import jittor as jt


def _test_devices():
    return [d.strip() for d in os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",") if d.strip()]


@pytest.mark.parametrize("device", _test_devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_disjoint_axis0_slice_partition_backward_parity(device, dtype):
    if device == "cpu" and dtype == torch.bfloat16:
        pytest.skip("BF16 matmul backward fast path targets CUDA")
    rng = np.random.default_rng(4701)
    num_experts, tokens, hidden, inter = 8, 64, 32, 48
    x_np = rng.standard_normal((tokens, hidden)).astype(np.float32) * 0.2
    w_np = rng.standard_normal((num_experts, hidden, inter)).astype(np.float32) * 0.2
    g_np = rng.standard_normal((tokens, inter)).astype(np.float32) * 0.2

    x = torch.tensor(x_np, device=device, dtype=dtype, requires_grad=True)
    w = torch.tensor(w_np, device=device, dtype=dtype, requires_grad=True)
    upstream = torch.tensor(g_np, device=device, dtype=dtype)

    out = torch.zeros((tokens, inter), device=device, dtype=dtype)
    for e in range(num_experts):
        out = out + (x @ w[e]) * (0.1 * (e + 1))
    loss = (out * upstream).float().sum()
    loss.backward()

    # Reference in FP64
    x64 = x.detach().float().cpu().numpy().astype(np.float64)
    w64 = w.detach().float().cpu().numpy().astype(np.float64)
    g64 = upstream.detach().float().cpu().numpy().astype(np.float64)
    ref_dw = np.stack([(x64.T @ g64) * (0.1 * (e + 1)) for e in range(num_experts)], axis=0)
    ref_dx = sum((g64 @ w64[e].T) * (0.1 * (e + 1)) for e in range(num_experts))

    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    np.testing.assert_allclose(w.grad.float().cpu().numpy(), ref_dw, rtol=rtol, atol=atol)
    np.testing.assert_allclose(x.grad.float().cpu().numpy(), ref_dx, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _test_devices())
def test_slice_partition_edge_cases_negative_ranges_partial_and_overlap(device):
    rng = np.random.default_rng(4702)
    base_np = rng.standard_normal((6, 8, 4)).astype(np.float32)

    # 1. Negative indices covering all of axis 0 in reverse order
    x = torch.tensor(base_np, device=device, requires_grad=True)
    loss = sum((x[-1 - i] * float(i + 1)).sum() for i in range(6))
    loss.backward()
    expected = np.stack([np.full((8, 4), float(6 - j), dtype=np.float32) for j in range(6)], axis=0)
    np.testing.assert_allclose(x.grad.cpu().numpy(), expected, rtol=1e-5, atol=1e-5)

    # 2. Contiguous range slices covering axis 1: [:, 0:2, :], [:, 2:5, :], [:, 5:8, :]
    x2 = torch.tensor(base_np, device=device, requires_grad=True)
    loss2 = (x2[:, 0:2, :] * 2.0).sum() + (x2[:, 2:5, :] * 3.0).sum() + (x2[:, 5:8, :] * 5.0).sum()
    loss2.backward()
    exp2 = np.empty_like(base_np)
    exp2[:, 0:2, :] = 2.0
    exp2[:, 2:5, :] = 3.0
    exp2[:, 5:8, :] = 5.0
    np.testing.assert_allclose(x2.grad.cpu().numpy(), exp2, rtol=1e-5, atol=1e-5)

    # 3. Partial slices (missing indices must stay zero!)
    x3 = torch.tensor(base_np, device=device, requires_grad=True)
    loss3 = (x3[1] * 4.0).sum() + (x3[4] * 7.0).sum()
    loss3.backward()
    exp3 = np.zeros_like(base_np)
    exp3[1] = 4.0
    exp3[4] = 7.0
    np.testing.assert_allclose(x3.grad.cpu().numpy(), exp3, rtol=1e-5, atol=1e-5)

    # 4. Overlapping / duplicate slices must accumulate properly!
    x4 = torch.tensor(base_np, device=device, requires_grad=True)
    loss4 = (x4[0] * 2.0).sum() + (x4[0] * 3.0).sum() + (x4[1:6] * 1.0).sum()
    loss4.backward()
    exp4 = np.ones_like(base_np)
    exp4[0] = 5.0
    np.testing.assert_allclose(x4.grad.cpu().numpy(), exp4, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _test_devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_disjoint_inner_axis_qkv_slice_partition_backward_parity(device, dtype):
    if device == "cpu" and dtype == torch.bfloat16:
        pytest.skip("BF16 fast_cat_n backward targets CUDA")
    rng = np.random.default_rng(4703)
    shape = (2, 32, 3, 4, 16)
    qkv_np = rng.standard_normal(shape).astype(np.float32)
    gq_np = rng.standard_normal((2, 32, 4, 16)).astype(np.float32)
    gk_np = rng.standard_normal((2, 32, 4, 16)).astype(np.float32)
    gv_np = rng.standard_normal((2, 32, 4, 16)).astype(np.float32)

    qkv = torch.tensor(qkv_np, device=device, dtype=dtype, requires_grad=True)
    q = qkv[:, :, 0]
    k = qkv[:, :, 1]
    v = qkv[:, :, 2]
    gq = torch.tensor(gq_np, device=device, dtype=dtype)
    gk = torch.tensor(gk_np, device=device, dtype=dtype)
    gv = torch.tensor(gv_np, device=device, dtype=dtype)

    loss = ((q * gq) + (k * gk) + (v * gv)).float().sum()
    loss.backward()

    expected = np.stack([
        gq.detach().float().cpu().numpy(),
        gk.detach().float().cpu().numpy(),
        gv.detach().float().cpu().numpy(),
    ], axis=2)
    rtol, atol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    np.testing.assert_allclose(qkv.grad.float().cpu().numpy(), expected, rtol=rtol, atol=atol)

    if device == "cuda":
        # Verify zero setitem ops are launched for the QKV backward partition!
        qkv2 = torch.tensor(qkv_np, device=device, dtype=dtype, requires_grad=True)
        q2, k2, v2 = qkv2[:, :, 0], qkv2[:, :, 1], qkv2[:, :, 2]
        loss2 = ((q2 * gq) + (k2 * gk) + (v2 * gv)).float().sum()
        with jt.profile(device=False, memory=False, shapes=False, nvml=False) as prof:
            loss2.backward()
            jt.sync([qkv2.grad], device_sync=True)
        op_names = [prof.result.strings[o["name"]] for o in prof.result.op_records]
        assert "setitem" not in op_names, f"Expected fast_cat_n instead of setitem, got {op_names}"
        assert "fast_cat_n" in op_names, f"Expected fast_cat_n in {op_names}"


@pytest.mark.parametrize("cols,k", [(4, 2), (8, 2), (16, 4), (32, 4), (64, 8), (128, 4)])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_differentiable_topk_small_and_wide_parity(cols, k, largest, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rng = np.random.default_rng(4704 + cols * 17 + k + int(largest))
    rows = 37
    x_np = rng.standard_normal((rows, cols)).astype(np.float32)
    # Inject deterministic ties to verify stable smaller-index tie breaking
    if cols >= 4:
        x_np[0, 1] = x_np[0, 3] = 5.0 if largest else -5.0
    g_np = rng.standard_normal((rows, k)).astype(np.float32)

    x = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
    gv = torch.tensor(g_np, device="cuda", dtype=dtype)
    vals, inds = torch.topk(x, k, dim=-1, largest=largest, sorted=True)
    assert inds.dtype == torch.int64
    assert not inds.requires_grad
    loss = (vals * gv).float().sum()
    loss.backward()

    # Exact reference on quantized input values
    xq = x.detach().float().cpu().numpy()
    gq = gv.detach().float().cpu().numpy()
    ref_vals = np.empty((rows, k), dtype=np.float32)
    ref_inds = np.empty((rows, k), dtype=np.int64)
    ref_dx = np.zeros_like(xq)
    for r in range(rows):
        order = sorted(range(cols), key=lambda c: (-xq[r, c] if largest else xq[r, c], c))[:k]
        ref_inds[r] = order
        ref_vals[r] = xq[r, order]
        for j, c in enumerate(order):
            ref_dx[r, c] = gq[r, j]

    np.testing.assert_array_equal(inds.cpu().numpy(), ref_inds)
    np.testing.assert_allclose(vals.detach().float().cpu().numpy(), ref_vals, rtol=0, atol=0)
    np.testing.assert_allclose(x.grad.float().cpu().numpy(), ref_dx, rtol=0, atol=0)

    # Confirm no cub_argsort fallback on small rows
    if cols == 8 and k == 2 and dtype == torch.float32 and largest:
        x2 = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
        with jt.profile(device=False, memory=False, shapes=False, nvml=False) as prof:
            v2, _ = torch.topk(x2, k, dim=-1, largest=True, sorted=True)
            (v2 * gv).sum().backward()
            jt.sync([x2.grad], device_sync=True)
        op_names = [prof.result.strings[o["name"]] for o in prof.result.op_records]
        assert "cub_argsort" not in op_names, f"Unexpected cub_argsort fallback: {op_names}"


@pytest.mark.parametrize("hidden", [1024, 2048])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("freeze_weight", [False, True])
def test_cuda_single_round_rms_norm_training_parity(hidden, dtype, freeze_weight):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rng = np.random.default_rng(4705 + hidden + int(freeze_weight))
    shape = (2, 64, hidden)
    x_np = rng.standard_normal(shape).astype(np.float32) * 0.5
    w_np = rng.uniform(0.5, 1.5, size=(hidden,)).astype(np.float32)
    dy_np = rng.standard_normal(shape).astype(np.float32) * 0.5
    eps = 1e-6

    norm = torch.nn.RMSNorm(hidden, eps=eps).to(device="cuda", dtype=dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor(w_np, device="cuda", dtype=dtype))
    norm.weight.requires_grad_(not freeze_weight)

    x = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.tensor(dy_np, device="cuda", dtype=dtype)

    y = norm(x)
    assert y.dtype == dtype
    loss = (y * dy).float().sum()
    loss.backward()

    # Exact FP64 single-round reference matching torch.nn.RMSNorm
    x64 = x.detach().float().cpu().numpy().astype(np.float64)
    w64 = norm.weight.detach().float().cpu().numpy().astype(np.float64)
    dy64 = dy.detach().float().cpu().numpy().astype(np.float64)
    rstd = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    ref_y = (x64 * rstd) * w64
    g64 = dy64 * w64
    ref_dx = rstd * (g64 - (x64 * rstd) * np.mean(g64 * (x64 * rstd), axis=-1, keepdims=True))
    ref_dw = np.sum(dy64 * (x64 * rstd), axis=(0, 1))

    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    np.testing.assert_allclose(y.detach().float().cpu().numpy(), ref_y, rtol=rtol, atol=atol)
    np.testing.assert_allclose(x.grad.float().cpu().numpy(), ref_dx, rtol=rtol, atol=atol)
    if freeze_weight:
        assert norm.weight.grad is None
    else:
        assert norm.weight.grad is not None
        np.testing.assert_allclose(norm.weight.grad.float().cpu().numpy(), ref_dw, rtol=rtol, atol=atol)


def test_cuda_graph_captured_moe_and_rmsnorm_training_parity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rng = np.random.default_rng(4706)
    hidden, inter, num_experts, top_k = 64, 64, 8, 2

    class _MiniMoERMS(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.RMSNorm(hidden, eps=1e-6)
            self.router = torch.nn.Linear(hidden, num_experts, bias=False)
            self.w_gate = torch.nn.Parameter(torch.empty(num_experts, hidden, inter))
            self.w_up = torch.nn.Parameter(torch.empty(num_experts, hidden, inter))
            self.w_down = torch.nn.Parameter(torch.empty(num_experts, inter, hidden))

        def forward(self, x):
            x = self.norm(x)
            b, s, d = x.shape
            flat = x.reshape(-1, d)
            probs = torch.nn.functional.softmax(self.router(flat).float(), dim=-1)
            weights, indices = torch.topk(probs, top_k, dim=-1)
            weights = (weights / weights.sum(dim=-1, keepdim=True)).to(x.dtype)
            out = torch.zeros_like(flat)
            for e in range(num_experts):
                mask = (indices == e)
                token_w = (weights * mask.to(weights.dtype)).sum(dim=-1)
                h = torch.nn.functional.silu(flat @ self.w_gate[e]) * (flat @ self.w_up[e])
                out = out + (h @ self.w_down[e]) * token_w.unsqueeze(-1)
            return out.reshape(b, s, d)

    def _init_model():
        m = _MiniMoERMS().to(device="cuda", dtype=torch.bfloat16)
        r = np.random.default_rng(4707)
        with torch.no_grad():
            for p in m.parameters():
                arr = r.standard_normal(tuple(p.shape)).astype(np.float32) * 0.1
                p.copy_(torch.tensor(arr, device="cuda", dtype=torch.bfloat16))
        return m

    batches = [
        torch.tensor(rng.standard_normal((2, 32, hidden)).astype(np.float32),
                     device="cuda", dtype=torch.bfloat16)
        for _ in range(4)
    ]

    # Eager reference
    m_eager = _init_model()
    opt_eager = torch.optim.AdamW(m_eager.parameters(), lr=1e-3)
    eager_losses = []
    for step in range(6):
        loss = m_eager(batches[step % 4]).float().pow(2).mean()
        loss.backward()
        opt_eager.step()
        opt_eager.zero_grad(set_to_none=True)
        eager_losses.append(float(loss.detach().cpu().item()))

    # Compiled reduce-overhead (CUDA Graph)
    m_cg = _init_model()
    opt_cg = torch.optim.AdamW(m_cg.parameters(), lr=1e-3)

    def train_step(x):
        loss = m_cg(x).float().pow(2).mean()
        loss.backward()
        opt_cg.step()
        opt_cg.zero_grad(set_to_none=True)
        return loss

    cg_losses = []
    # Step 0 eager to init optimizer state, then compile("reduce-overhead")
    l0 = train_step(batches[0])
    cg_losses.append(float(l0.detach().cpu().item()))
    compiled = torch.compile(train_step, mode="reduce-overhead")
    for step in range(1, 6):
        torch.compiler.cudagraph_mark_step_begin()
        li = compiled(batches[step % 4])
        cg_losses.append(float(li.detach().cpu().item()))

    np.testing.assert_allclose(cg_losses, eager_losses, rtol=1e-2, atol=1e-3)
    stats = getattr(compiled, "stats", {})
    assert stats.get("graph", 0) >= 1, f"Expected CUDA graph replay, got stats={stats}"


@pytest.mark.parametrize("device", ["cuda", "cpu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ellipsis_and_through_reshape_slice_partition_backward_parity(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if device == "cpu" and dtype == torch.bfloat16:
        pytest.skip("bfloat16 requires cuda accelerator")
    rng = np.random.default_rng(4708)

    # 1. Ellipsis partition alongside non-slice consumer (RoPE rotate_half pattern).
    q_np = rng.standard_normal((2, 4, 16, 32)).astype(np.float32)
    cos_np = rng.standard_normal((1, 1, 16, 32)).astype(np.float32)
    sin_np = rng.standard_normal((1, 1, 16, 32)).astype(np.float32)
    w_np = rng.standard_normal((2, 4, 16, 32)).astype(np.float32)

    q = torch.tensor(q_np, device=device, dtype=dtype, requires_grad=True)
    cos = torch.tensor(cos_np, device=device, dtype=dtype)
    sin = torch.tensor(sin_np, device=device, dtype=dtype)
    w = torch.tensor(w_np, device=device, dtype=dtype)

    x1 = q[..., :16]
    x2 = q[..., 16:]
    rh = torch.cat((-x2, x1), dim=-1)
    y = (q * cos + rh * sin)
    loss = (y * w).float().sum()
    if device == "cuda":
        with jt.profile() as prof:
            loss.backward()
            q.grad.sync()
        setitems = [s.name for s in prof.op_stats() if s.name.startswith("setitem")]
        assert len(setitems) == 0, f"Expected ellipsis partition to avoid setitem, got {setitems}"
    else:
        loss.backward()

    # Analytic reference: dy = w; dq = dy * cos + (dy[..., 16:] * sin[..., 16:], -dy[..., :16] * sin[..., :16])
    dq_ref = w_np * cos_np
    dq_ref_lo = dq_ref[..., :16] + w_np[..., 16:] * sin_np[..., 16:]
    dq_ref_hi = dq_ref[..., 16:] - w_np[..., :16] * sin_np[..., :16]
    dq_expected = np.concatenate([dq_ref_lo, dq_ref_hi], axis=-1)
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    np.testing.assert_allclose(q.grad.float().cpu().numpy(), dq_expected, rtol=rtol, atol=atol)

    # 2. Through-reshape separate getitem consumers (unwrapped QKV SDPA pattern).
    qkv_np = rng.standard_normal((2, 16, 3 * 4 * 16)).astype(np.float32)
    gq_np = rng.standard_normal((2, 16, 4, 16)).astype(np.float32)
    gk_np = rng.standard_normal((2, 16, 4, 16)).astype(np.float32)
    gv_np = rng.standard_normal((2, 16, 4, 16)).astype(np.float32)

    qkv = torch.tensor(qkv_np, device=device, dtype=dtype, requires_grad=True)
    # Deliberately create 3 separate reshape nodes feeding 3 disjoint getitems.
    q_s = qkv.reshape(2, 16, 3, 4, 16)[:, :, 0, :, :]
    k_s = qkv.reshape(2, 16, 3, 4, 16)[:, :, 1, :, :]
    v_s = qkv.reshape(2, 16, 3, 4, 16)[:, :, 2, :, :]
    gq = torch.tensor(gq_np, device=device, dtype=dtype)
    gk = torch.tensor(gk_np, device=device, dtype=dtype)
    gv = torch.tensor(gv_np, device=device, dtype=dtype)
    loss2 = ((q_s * gq).float().sum() + (k_s * gk).float().sum() + (v_s * gv).float().sum())
    if device == "cuda":
        with jt.profile() as prof2:
            loss2.backward()
            qkv.grad.sync()
        setitems2 = [s.name for s in prof2.op_stats() if s.name.startswith("setitem")]
        assert len(setitems2) == 0, f"Expected through-reshape partition to avoid setitem, got {setitems2}"
    else:
        loss2.backward()

    expected_qkv = np.stack([gq_np, gk_np, gv_np], axis=2).reshape(2, 16, 3 * 4 * 16)
    np.testing.assert_allclose(qkv.grad.float().cpu().numpy(), expected_qkv, rtol=rtol, atol=atol)


def test_step_capture_training_pure_constant_causal_mask_rewrite():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from jittor.nn.functional.attention import causal_mask_rewrite

    rng = np.random.default_rng(4710)
    b, h, s, d = 2, 4, 32, 64
    q_in = torch.tensor(rng.standard_normal((b, h, s, d)).astype(np.float32),
                        device="cuda", dtype=torch.bfloat16)
    k_in = torch.tensor(rng.standard_normal((b, h, s, d)).astype(np.float32),
                        device="cuda", dtype=torch.bfloat16)
    v_in = torch.tensor(rng.standard_normal((b, h, s, d)).astype(np.float32),
                        device="cuda", dtype=torch.bfloat16)
    w = torch.nn.Parameter(torch.ones((b, h, s, d), device="cuda", dtype=torch.bfloat16))
    verdicts = []

    def train_step(q0, k0, v0):
        q = q0 * w
        k = k0
        v = v0
        # Pure constant causal bool mask (matches transformers create_causal_mask under compile).
        kv_idx = torch.arange(s, device="cuda").reshape(1, 1, 1, s)
        q_idx = torch.arange(s, device="cuda").reshape(1, 1, s, 1)
        const_mask = (kv_idx <= q_idx).expand(b, 1, s, s)
        verdicts.append(("const", causal_mask_rewrite(q, k, const_mask, False)))
        # Dynamic input-dependent mask must NOT rewrite.
        dyn_mask = (q0[:, :1, :, :s].float() > -100.0)
        verdicts.append(("dyn", causal_mask_rewrite(q, k, dyn_mask, False)))
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=const_mask, is_causal=False)
        loss = out.float().pow(2).mean()
        loss.backward()
        g = w.grad.detach().clone()
        w.grad = None
        return loss, g

    compiled = torch.compile(train_step, mode="reduce-overhead")
    for _ in range(7):
        torch.compiler.cudagraph_mark_step_begin()
        loss, g = compiled(q_in, k_in, v_in)
        assert np.isfinite(float(loss.detach().cpu().item()))
        assert np.isfinite(g.float().cpu().numpy()).all()

    assert ("const", True) in verdicts, f"Expected pure constant causal mask rewrite during training StepCapture, got {verdicts}"
    assert ("dyn", False) in verdicts, f"Dynamic mask must NOT rewrite, got {verdicts}"
    stats = getattr(compiled, "stats", {})
    assert stats.get("graph", 0) >= 1, f"Expected CUDA graph replay with constant causal mask, got stats={stats} graph_refused={getattr(compiled, 'graph_refused', None)}"
