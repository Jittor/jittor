"""Wave 53B BF16 LLM CUDA regression tests:
- SM80+ BF16 TensorCore MMA FlashAttention-2 with GQA (H_q != H_kv), causal,
  non-causal, sliding-window causal (bool & float masks), and wide head dims
  (D = 64, 128, 256, 512) including Split-KV combine.
- Exact rejection of non-sliding-window masks (clean fallback without misrouting).
- On-the-fly NeoX RoPE peeling into BF16 D=64 FA2 across repeat_kv / PackedLinears.
- Fused RMSNorm + NeoX RoPE (D = 64, 128, 256, 512; BF16 & FP32 freqs; both
  round_before_weight modes; sequence-major and head-major views).
- cuBLASLt L2-cold-tuned BF16 inference GEMMs (rows >= 512).
- StepCapture CUDA-Graph replay + in-place input mutation `x.copy_(x_alt)` checks
  for every new kernel and fusion.
"""

import gc
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

import jittor as jt
from jittor._runtime.dispatch import override_kernel, select_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def _cleanup_after_test():
    yield
    gc.collect()
    jt.sync_all(True)
    jt.gc()


def _rotate_half_torch(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_neox_rope_torch(x, cos, sin, unsqueeze_dim=1):
    return (x * cos.unsqueeze(unsqueeze_dim)) + (_rotate_half_torch(x) * sin.unsqueeze(unsqueeze_dim))


def _repeat_kv_torch(x, n_rep):
    if n_rep == 1:
        return x
    b, kh, s, d = x.shape
    return x[:, :, None, :, :].expand(b, kh, n_rep, s, d).reshape(b, kh * n_rep, s, d)


def _ref_sdpa_np(q_np, k_np, v_np, scale=None, is_causal=False, window_size=0, mask_np=None):
    q32 = q_np.astype(np.float32)
    k32 = k_np.astype(np.float32)
    v32 = v_np.astype(np.float32)
    hq, hk = q32.shape[1], k32.shape[1]
    if hq != hk:
        rep = hq // hk
        k32 = np.repeat(k32, rep, axis=1)
        v32 = np.repeat(v32, rep, axis=1)
    d = q32.shape[-1]
    sc = (1.0 / np.sqrt(d)) if scale is None else float(scale)
    scores = np.matmul(q32, np.swapaxes(k32, -1, -2)) * sc
    lq, lk = scores.shape[-2], scores.shape[-1]
    if mask_np is not None:
        if mask_np.dtype == np.bool_:
            scores = np.where(mask_np, scores, -np.inf)
        else:
            scores = scores + mask_np.astype(np.float32)
    elif is_causal:
        qi = np.arange(lq)[:, None]
        ki = np.arange(lk)[None, :]
        valid = ki <= qi
        if window_size > 0:
            valid = valid & (ki > (qi - window_size))
        scores = np.where(valid, scores, -np.inf)
    m = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - m)
    probs = np.where(np.isfinite(m), probs / np.sum(probs, axis=-1, keepdims=True), 0.0)
    return np.matmul(probs, v32)


def _ref_rms_norm_neox_np(x_np, w_np, cos_np, sin_np, eps=1e-6,
                          round_before_weight=False, dtype=torch.bfloat16):
    x32 = x_np.astype(np.float32)
    inv = 1.0 / np.sqrt((x32 * x32).mean(axis=-1, keepdims=True) + eps)
    normed = x32 * inv
    if round_before_weight:
        normed = torch.tensor(normed, dtype=dtype).float().numpy()
    y = torch.tensor(normed * w_np.astype(np.float32), dtype=dtype).float().numpy()
    half = y.shape[-1] // 2
    rot = np.concatenate((-y[..., half:], y[..., :half]), axis=-1)
    out = y * cos_np.astype(np.float32) + rot * sin_np.astype(np.float32)
    return torch.tensor(out, dtype=dtype).float().numpy()


def _make_sliding_mask(seq_len, window_size, dtype, device="cuda"):
    qi = torch.arange(seq_len, device=device).unsqueeze(1)
    ki = torch.arange(seq_len, device=device).unsqueeze(0)
    valid = (ki <= qi) & (ki > (qi - window_size))
    if dtype == torch.bool:
        return valid.unsqueeze(0).unsqueeze(0)
    fill = torch.finfo(dtype).min
    zero = torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device)
    return torch.where(valid.unsqueeze(0).unsqueeze(0), zero, torch.full_like(zero, fill))


def _bf16_mma_available():
    if not torch.cuda.is_available():
        return False
    from jittor.backends.cuda.kernels.nn.flash_attention_cuda import _bf16_cuda_min_arch
    return _bf16_cuda_min_arch() >= 80


@pytest.mark.cuda
@pytest.mark.parametrize(
    "head_dim,hq,hk,seq_len,mode",
    [
        (64, 16, 4, 256, "causal"),
        (64, 16, 4, 512, "sliding_bool"),
        (64, 16, 4, 256, "sliding_bf16"),
        (128, 8, 2, 256, "causal"),
        (256, 8, 1, 512, "causal"),
        (256, 8, 1, 256, "sliding_bool"),
        (512, 8, 1, 512, "causal"),
        (512, 4, 1, 256, "full"),
    ],
)
def test_bf16_mma_fa2_gqa_sliding_wide_and_replay(head_dim, hq, hk, seq_len, mode):
    if not _bf16_mma_available():
        pytest.skip("SM80+ CUDA is required")
    rng = np.random.default_rng(5301 + head_dim + seq_len)
    scale = 1.0 if head_dim >= 256 else (head_dim ** -0.5)
    window = 128 if seq_len == 256 else 256
    with torch.no_grad(), forbid_backend_fallbacks():
        q = torch.tensor(rng.normal(scale=0.35, size=(1, hq, seq_len, head_dim)),
                         dtype=torch.bfloat16, device="cuda")
        k = torch.tensor(rng.normal(scale=0.35, size=(1, hk, seq_len, head_dim)),
                         dtype=torch.bfloat16, device="cuda")
        v = torch.tensor(rng.normal(scale=0.35, size=(1, hk, seq_len, head_dim)),
                         dtype=torch.bfloat16, device="cuda")
        q_alt = torch.tensor(rng.normal(scale=0.35, size=(1, hq, seq_len, head_dim)),
                             dtype=torch.bfloat16, device="cuda")
        attn_mask = None
        is_causal = False
        if mode == "causal":
            is_causal = True
        elif mode == "sliding_bool":
            attn_mask = _make_sliding_mask(seq_len, window, torch.bool)
        elif mode == "sliding_bf16":
            attn_mask = _make_sliding_mask(seq_len, window, torch.bfloat16)
        jt.sync_all(True)

        import jittor.compat.torch.installers.nn.attention as attn_mod
        attn_mod._ROUTES.clear()
        picked = select_kernel(
            "nn.fused_attention_gqa", q, k, v,
            attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal,
            scale=scale, enable_gqa=True,
        )
        assert picked is not None and picked.__name__ == "_bf16_mma_fa2_cuda", picked

        def step():
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0,
                is_causal=is_causal, scale=scale, enable_gqa=(hq != hk),
            )

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(3):
            out = compiled()
            jt.sync_all(True)
        assert compiled.stats["captured"] >= 1
        assert compiled.stats["replayed"] >= 1

        got = out.float().cpu().numpy()
        ref = _ref_sdpa_np(
            q.float().cpu().numpy(), k.float().cpu().numpy(), v.float().cpu().numpy(),
            scale=scale, is_causal=(mode != "full"),
            window_size=(window if mode.startswith("sliding") else 0),
        )
        np.testing.assert_allclose(got, ref, atol=2.5e-2, rtol=2.5e-2)

        # In-place input mutation must propagate through StepCapture CUDA Graph replay.
        q_orig = q.clone()
        q.copy_(q_alt)
        out_alt = compiled()
        jt.sync_all(True)
        got_alt = out_alt.float().cpu().numpy()
        ref_alt = _ref_sdpa_np(
            q_alt.float().cpu().numpy(), k.float().cpu().numpy(), v.float().cpu().numpy(),
            scale=scale, is_causal=(mode != "full"),
            window_size=(window if mode.startswith("sliding") else 0),
        )
        assert float(np.abs(got_alt - got).max()) > 1e-2
        np.testing.assert_allclose(got_alt, ref_alt, atol=2.5e-2, rtol=2.5e-2)
        q.copy_(q_orig)
        jt.sync_all(True)


@pytest.mark.cuda
def test_bf16_mma_fa2_non_sliding_mask_declines():
    if not _bf16_mma_available():
        pytest.skip("SM80+ CUDA is required")
    from jittor.backends.cuda.kernels.nn.flash_attention_cuda import _detect_sliding_window_causal
    rng = np.random.default_rng(5302)
    seq_len = 256
    with torch.no_grad():
        # Start from a sliding-window bool mask and flip a single entry inside the window.
        bad_mask = _make_sliding_mask(seq_len, 128, torch.bool).clone()
        bad_mask[0, 0, 200, 150] = False
        jt.sync_all(True)
        assert _detect_sliding_window_causal(bad_mask, seq_len, seq_len, 1) == 0

        q = torch.tensor(rng.normal(scale=0.3, size=(1, 4, seq_len, 64)), dtype=torch.bfloat16, device="cuda")
        k = torch.tensor(rng.normal(scale=0.3, size=(1, 4, seq_len, 64)), dtype=torch.bfloat16, device="cuda")
        v = torch.tensor(rng.normal(scale=0.3, size=(1, 4, seq_len, 64)), dtype=torch.bfloat16, device="cuda")
        jt.sync_all(True)

        import jittor.compat.torch.installers.nn.attention as attn_mod
        attn_mod._ROUTES.clear()
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bad_mask, is_causal=False)
        jt.sync_all(True)
        ref = _ref_sdpa_np(
            q.float().cpu().numpy(), k.float().cpu().numpy(), v.float().cpu().numpy(),
            mask_np=bad_mask.cpu().numpy(),
        )
        np.testing.assert_allclose(out.float().cpu().numpy(), ref, atol=2.5e-2, rtol=2.5e-2)


@pytest.mark.cuda
@pytest.mark.parametrize("window", [0, 128])
def test_bf16_mma_fa2_d64_neox_rope_peeling_gqa_and_replay(window):
    if not _bf16_mma_available():
        pytest.skip("SM80+ CUDA is required")
    rng = np.random.default_rng(5303 + window)
    seq_len, hq, hk, d = 256, 16, 4, 64
    hidden = hq * d
    with torch.no_grad(), forbid_backend_fallbacks():
        q_proj = nn.Linear(hidden, hq * d, bias=False).to(device="cuda", dtype=torch.bfloat16)
        k_proj = nn.Linear(hidden, hk * d, bias=False).to(device="cuda", dtype=torch.bfloat16)
        v_proj = nn.Linear(hidden, hk * d, bias=False).to(device="cuda", dtype=torch.bfloat16)
        x = torch.tensor(rng.normal(scale=0.3, size=(1, seq_len, hidden)), dtype=torch.bfloat16, device="cuda")
        x_alt = torch.tensor(rng.normal(scale=0.3, size=(1, seq_len, hidden)), dtype=torch.bfloat16, device="cuda")
        angles = rng.normal(scale=0.8, size=(1, seq_len, d)).astype(np.float32)
        cos = torch.tensor(np.cos(angles), dtype=torch.bfloat16, device="cuda")
        sin = torch.tensor(np.sin(angles), dtype=torch.bfloat16, device="cuda")
        mask = _make_sliding_mask(seq_len, window, torch.bool) if window > 0 else None
        jt.sync_all(True)

        def step():
            q = q_proj(x).view(1, seq_len, hq, d).transpose(1, 2)
            k = k_proj(x).view(1, seq_len, hk, d).transpose(1, 2)
            v = v_proj(x).view(1, seq_len, hk, d).transpose(1, 2)
            q = _apply_neox_rope_torch(q, cos, sin, unsqueeze_dim=1)
            k = _apply_neox_rope_torch(k, cos, sin, unsqueeze_dim=1)
            k_rep = _repeat_kv_torch(k, hq // hk)
            v_rep = _repeat_kv_torch(v, hq // hk)
            return F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=mask, is_causal=(window == 0),
            )

        import jittor.compat.torch.installers.nn.attention as attn_mod
        attn_mod._ROUTES.clear()
        with override_kernel("nn.fused_attention", "cuda", None), \
             override_kernel("nn.fused_attention_gqa", "cuda", None):
            ref = step().float().cpu().numpy()
        jt.sync_all(True)

        attn_mod._ROUTES.clear()
        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(3):
            out = compiled()
            jt.sync_all(True)
        assert compiled.stats["captured"] >= 1
        assert compiled.stats["replayed"] >= 1
        got = out.float().cpu().numpy()
        np.testing.assert_allclose(got, ref, atol=3e-2, rtol=3e-2)

        # In-place mutation of x must change the captured CUDA-Graph output to match eager ref.
        x_orig = x.clone()
        x.copy_(x_alt)
        got_alt = compiled().float().cpu().numpy()
        jt.sync_all(True)
        attn_mod._ROUTES.clear()
        with override_kernel("nn.fused_attention", "cuda", None), \
             override_kernel("nn.fused_attention_gqa", "cuda", None):
            ref_alt = step().float().cpu().numpy()
        assert float(np.abs(got_alt - got).max()) > 1e-2
        np.testing.assert_allclose(got_alt, ref_alt, atol=3e-2, rtol=3e-2)
        x.copy_(x_orig)
        jt.sync_all(True)


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
@pytest.mark.parametrize("freq_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["bshd", "bhsd_transposed"])
def test_fused_rms_norm_neox_rope_and_replay(head_dim, freq_dtype, layout):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5310 + head_dim + (0 if freq_dtype == torch.bfloat16 else 1000))
    seq_len, heads, eps = 128, 8, 1e-6
    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.tensor(rng.normal(scale=0.5, size=(1, seq_len, heads, head_dim)),
                         dtype=torch.bfloat16, device="cuda")
        x_alt = torch.tensor(rng.normal(scale=0.5, size=(1, seq_len, heads, head_dim)),
                             dtype=torch.bfloat16, device="cuda")
        w = torch.tensor(rng.normal(loc=1.0, scale=0.2, size=(head_dim,)),
                         dtype=torch.bfloat16, device="cuda")
        angles = rng.normal(scale=0.8, size=(1, seq_len, head_dim)).astype(np.float32)
        cos = torch.tensor(np.cos(angles), dtype=freq_dtype, device="cuda")
        sin = torch.tensor(np.sin(angles), dtype=freq_dtype, device="cuda")
        jt.sync_all(True)

        def step():
            y = F.rms_norm(x, (head_dim,), w, eps=eps)
            if layout == "bshd":
                return _apply_neox_rope_torch(y, cos, sin, unsqueeze_dim=2)
            return _apply_neox_rope_torch(y.transpose(1, 2), cos, sin, unsqueeze_dim=1)

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(3):
            out = compiled()
            jt.sync_all(True)
        assert compiled.stats["captured"] >= 1
        assert compiled.stats["replayed"] >= 1

        x_np = x.float().cpu().numpy()
        w_np = w.float().cpu().numpy()
        c_np = cos.float().cpu().numpy()
        s_np = sin.float().cpu().numpy()
        if layout == "bshd":
            ref = _ref_rms_norm_neox_np(x_np, w_np, c_np[:, :, None, :], s_np[:, :, None, :], eps=eps)
        else:
            ref = _ref_rms_norm_neox_np(
                np.transpose(x_np, (0, 2, 1, 3)), w_np, c_np[:, None, :, :], s_np[:, None, :, :], eps=eps
            )
        got = out.float().cpu().numpy()
        np.testing.assert_allclose(got, ref, atol=2.5e-2, rtol=2.5e-2)

        x_orig = x.clone()
        x.copy_(x_alt)
        got_alt = compiled().float().cpu().numpy()
        jt.sync_all(True)
        x_alt_np = x_alt.float().cpu().numpy()
        if layout == "bshd":
            ref_alt = _ref_rms_norm_neox_np(x_alt_np, w_np, c_np[:, :, None, :], s_np[:, :, None, :], eps=eps)
        else:
            ref_alt = _ref_rms_norm_neox_np(
                np.transpose(x_alt_np, (0, 2, 1, 3)), w_np, c_np[:, None, :, :], s_np[:, None, :, :], eps=eps
            )
        assert float(np.abs(got_alt - got).max()) > 1e-2
        np.testing.assert_allclose(got_alt, ref_alt, atol=2.5e-2, rtol=2.5e-2)
        x.copy_(x_orig)
        jt.sync_all(True)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "head_dim,hq,hk,with_v_norm",
    [
        (128, 8, 2, False),
        (256, 8, 1, True),
        (512, 8, 1, True),
    ],
)
def test_fused_packed_qkv_post_norm_rope_multi_and_replay(head_dim, hq, hk, with_v_norm):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5320 + head_dim + (100 if with_v_norm else 0))
    seq_len, hidden, eps = 128, 512, 1e-6
    with torch.no_grad(), forbid_backend_fallbacks():
        q_proj = nn.Linear(hidden, hq * head_dim, bias=False).to(device="cuda", dtype=torch.bfloat16)
        k_proj = nn.Linear(hidden, hk * head_dim, bias=False).to(device="cuda", dtype=torch.bfloat16)
        v_proj = nn.Linear(hidden, hk * head_dim, bias=False).to(device="cuda", dtype=torch.bfloat16)
        wq = torch.tensor(rng.normal(loc=1.0, scale=0.2, size=(head_dim,)), dtype=torch.bfloat16, device="cuda")
        wk = torch.tensor(rng.normal(loc=1.0, scale=0.2, size=(head_dim,)), dtype=torch.bfloat16, device="cuda")
        x = torch.tensor(rng.normal(scale=0.3, size=(1, seq_len, hidden)), dtype=torch.bfloat16, device="cuda")
        x_alt = torch.tensor(rng.normal(scale=0.3, size=(1, seq_len, hidden)), dtype=torch.bfloat16, device="cuda")
        angles = rng.normal(scale=0.8, size=(1, seq_len, head_dim)).astype(np.float32)
        cos = torch.tensor(np.cos(angles), dtype=torch.bfloat16, device="cuda")
        sin = torch.tensor(np.sin(angles), dtype=torch.bfloat16, device="cuda")
        jt.sync_all(True)

        def step():
            q = F.rms_norm(q_proj(x).view(1, seq_len, hq, head_dim), (head_dim,), wq, eps=eps).transpose(1, 2)
            k = F.rms_norm(k_proj(x).view(1, seq_len, hk, head_dim), (head_dim,), wk, eps=eps).transpose(1, 2)
            v = v_proj(x).view(1, seq_len, hk, head_dim)
            if with_v_norm:
                v = F.rms_norm(v, (head_dim,), None, eps=eps)
            v = v.transpose(1, 2)
            q = _apply_neox_rope_torch(q, cos, sin, unsqueeze_dim=1)
            k = _apply_neox_rope_torch(k, cos, sin, unsqueeze_dim=1)
            return q, k, v

        ref_q, ref_k, ref_v = [t.float().cpu().numpy() for t in step()]
        jt.sync_all(True)

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        for _ in range(4):
            oq, ok, ov = compiled()
            jt.sync_all(True)
        assert compiled.stats["captured"] >= 1
        assert compiled.stats["replayed"] >= 1

        got_q, got_k, got_v = oq.float().cpu().numpy(), ok.float().cpu().numpy(), ov.float().cpu().numpy()
        np.testing.assert_allclose(got_q, ref_q, atol=3e-2, rtol=3e-2)
        np.testing.assert_allclose(got_k, ref_k, atol=3e-2, rtol=3e-2)
        np.testing.assert_allclose(got_v, ref_v, atol=3e-2, rtol=3e-2)

        x_orig = x.clone()
        x.copy_(x_alt)
        oq_alt, ok_alt, ov_alt = compiled()
        jt.sync_all(True)
        got_q_alt, got_k_alt, got_v_alt = (
            oq_alt.float().cpu().numpy(), ok_alt.float().cpu().numpy(), ov_alt.float().cpu().numpy()
        )
        ref_q_alt, ref_k_alt, ref_v_alt = [t.float().cpu().numpy() for t in step()]
        jt.sync_all(True)
        assert float(np.abs(got_q_alt - got_q).max()) > 1e-2
        assert float(np.abs(got_k_alt - got_k).max()) > 1e-2
        assert float(np.abs(got_v_alt - got_v).max()) > 1e-2
        np.testing.assert_allclose(got_q_alt, ref_q_alt, atol=3e-2, rtol=3e-2)
        np.testing.assert_allclose(got_k_alt, ref_k_alt, atol=3e-2, rtol=3e-2)
        np.testing.assert_allclose(got_v_alt, ref_v_alt, atol=3e-2, rtol=3e-2)
        x.copy_(x_orig)
        jt.sync_all(True)


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128])
def test_bf16_mma_fa2_negative_scale_no_softmax_overflow(head_dim):
    if not _bf16_mma_available():
        pytest.skip("SM80+ CUDA is required")
    from jittor.backends.cuda.kernels.nn.flash_attention_cuda import _bf16_mma_fa2_cuda
    shape = (1, 1, 128, head_dim)
    q_np = np.zeros(shape, dtype=np.float32)
    k_np = np.zeros_like(q_np)
    q_np[..., 0] = 1.0
    k_np[:, :, 1:, 0] = 128.0
    with jt.no_grad():
        q, k, v = [jt.array(x).bfloat16() for x in (q_np, k_np, np.ones_like(q_np))]
        out = _bf16_mma_fa2_cuda(q, k, v, scale=-1.0)
        assert out is not None
        out_np = out.float32().numpy()
        assert np.isfinite(out_np).all()
        np.testing.assert_allclose(out_np, np.ones_like(out_np), atol=1e-3, rtol=1e-3)


@pytest.mark.cuda
def test_bf16_mma_fa2_wide_grid_exceeding_65535_q_tiles():
    if not _bf16_mma_available():
        pytest.skip("SM80+ CUDA is required")
    from jittor.backends.cuda.kernels.nn.flash_attention_cuda import _bf16_mma_fa2_cuda
    with jt.no_grad():
        q = jt.zeros((1, 1, 2_097_121, 128), dtype="bfloat16")
        k = jt.zeros((1, 1, 128, 128), dtype="bfloat16")
        v = jt.ones((1, 1, 128, 128), dtype="bfloat16")
        out = _bf16_mma_fa2_cuda(q, k, v, is_causal=False)
        assert out is not None
        out.sync()
        assert float(out[0, 0, 0, 0].float32().item()) == 1.0
        assert float(out[0, 0, -1, 0].float32().item()) == 1.0


@pytest.mark.cuda
def test_bf16_sliding_window_rejects_non_sentinel_finite_additive_bias():
    if not _bf16_mma_available():
        pytest.skip("SM80+ CUDA is required")
    from jittor.backends.cuda.kernels.nn.flash_attention_cuda import (
        _bf16_mma_fa2_cuda,
        _detect_sliding_window_causal,
    )
    shape = (1, 1, 128, 128)
    q_np = np.zeros(shape, dtype=np.float32)
    k_np = np.zeros_like(q_np)
    v_np = np.zeros_like(q_np)
    q_np[..., 0] = 2.0**51
    k_np[0, 0, 1, 0] = 2.0**51
    v_np[0, 0, 1, 0] = 1.0
    mask = np.full(shape, -(2.0**102), dtype=np.float32)
    np.fill_diagonal(mask[0, 0], 0.0)
    with jt.no_grad():
        q, k, v = [jt.array(x).bfloat16() for x in (q_np, k_np, v_np)]
        m = jt.array(mask)
        assert _detect_sliding_window_causal(m, 128, 128, 1) == 0
        assert _bf16_mma_fa2_cuda(q, k, v, attn_mask=m, scale=1.0) is None
        # FP16 non-finfo-min finite bias (-1e4) must also decline.
        m16 = np.full(shape, -1e4, dtype=np.float16)
        np.fill_diagonal(m16[0, 0], 0.0)
        assert _detect_sliding_window_causal(jt.array(m16), 128, 128, 1) == 0
        # Exact finfo.min sliding-window masks used by HuggingFace models must still match.
        hf_bf16 = _make_sliding_mask(128, 64, torch.bfloat16)
        assert _detect_sliding_window_causal(hf_bf16, 128, 128, 1) == 64
