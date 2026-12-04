"""Wave 49C regression tests for general Audio & Encoder CUDA inference optimizations."""

import math

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


def _ref_attention(q, k, v, attn_mask=None, is_causal=False, scale=None):
    """Exact FP32 math reference for 4D (B, H, L, D) attention."""
    qf = q.detach().cpu().numpy().astype(np.float32)
    kf = k.detach().cpu().numpy().astype(np.float32)
    vf = v.detach().cpu().numpy().astype(np.float32)
    d = qf.shape[-1]
    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    scores = np.matmul(qf, np.swapaxes(kf, -1, -2)) * sc
    lq, lk = qf.shape[2], kf.shape[2]
    if is_causal:
        causal = np.triu(np.ones((lq, lk), dtype=bool), k=1)
        scores = np.where(causal[None, None, :, :], -np.inf, scores)
    if attn_mask is not None:
        m = attn_mask.detach().cpu().numpy()
        while m.ndim < 4:
            m = m[None, ...]
        if m.dtype == np.bool_:
            scores = np.where(m, scores, -np.inf)
        else:
            scores = scores + m.astype(np.float32)
    mmax = np.max(scores, axis=-1, keepdims=True)
    all_masked = ~np.isfinite(mmax)
    safe_max = np.where(all_masked, 0.0, mmax)
    exp_s = np.where(all_masked, 0.0, np.exp(scores - safe_max))
    denom = np.sum(exp_s, axis=-1, keepdims=True)
    probs = np.where(denom > 0.0, exp_s / np.where(denom > 0.0, denom, 1.0), 0.0)
    return np.matmul(probs, vf)


@pytest.mark.parametrize("lq,lk,is_causal", [
    (128, 128, False),
    (128, 128, True),
    (197, 197, False),
    (512, 512, False),
    (512, 512, True),
    (300, 300, False),
])
def test_fp32_tiled_attention_unmasked_and_causal(lq, lk, is_causal):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
    )

    torch.manual_seed(17)
    b, h, d = 1, 8, 64
    q = torch.randn((b, h, lq, d), device="cuda", dtype=torch.float32)
    k = torch.randn((b, h, lk, d), device="cuda", dtype=torch.float32)
    v = torch.randn((b, h, lk, d), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        out = _fast_encoder_attention_cuda(q, k, v, is_causal=is_causal)
    assert out is not None
    ref = _ref_attention(q, k, v, is_causal=is_causal)
    got = out.detach().cpu().numpy()
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-4)


@pytest.mark.parametrize("mask_kind", ["bool_pad", "bool_all_masked_row", "float_key_pad", "float_2d_causal"])
def test_fp32_tiled_attention_broadcast_masks(mask_kind):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
    )

    torch.manual_seed(23)
    b, h, lq, lk, d = 1, 6, 140, 140, 64
    q = torch.randn((b, h, lq, d), device="cuda", dtype=torch.float32)
    k = torch.randn((b, h, lk, d), device="cuda", dtype=torch.float32)
    v = torch.randn((b, h, lk, d), device="cuda", dtype=torch.float32)
    if mask_kind == "bool_pad":
        mask = torch.ones((1, 1, 1, lk), device="cuda", dtype=torch.bool)
        mask[..., 60:] = False
    elif mask_kind == "bool_all_masked_row":
        mask = torch.ones((1, 1, lq, lk), device="cuda", dtype=torch.bool)
        mask[..., 5, :] = False
        mask[..., 70, :] = False
    elif mask_kind == "float_key_pad":
        mask = torch.zeros((1, 1, 1, lk), device="cuda", dtype=torch.float32)
        mask[..., 75:] = -1e4
    else:
        causal = torch.triu(torch.ones((lq, lk), device="cuda", dtype=torch.bool), diagonal=1)
        mask = torch.where(causal, torch.full((lq, lk), -1e9, device="cuda"), torch.zeros((lq, lk), device="cuda"))
        mask = mask.view(1, 1, lq, lk)
    with torch.no_grad():
        out = _fast_encoder_attention_cuda(q, k, v, attn_mask=mask)
    assert out is not None
    ref = _ref_attention(q, k, v, attn_mask=mask)
    got = out.detach().cpu().numpy()
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-4)


def test_fp32_tiled_attention_zero_copy_packed_qkv_views():
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
    )

    torch.manual_seed(31)
    b, s, h, d = 1, 130, 12, 64
    qkv = torch.randn((b, s, 3, h, d), device="cuda", dtype=torch.float32)
    q = qkv[:, :, 0, :, :].transpose(1, 2)
    k = qkv[:, :, 1, :, :].transpose(1, 2)
    v = qkv[:, :, 2, :, :].transpose(1, 2)
    with torch.no_grad():
        out = _fast_encoder_attention_cuda(q, k, v, scale=0.1)
    assert out is not None
    ref = _ref_attention(q, k, v, scale=0.1)
    np.testing.assert_allclose(out.detach().cpu().numpy(), ref, rtol=1e-4, atol=2e-4)


@pytest.mark.parametrize("lq,lk", [(1, 300), (16, 1500), (32, 513)])
def test_fp32_splitkv_cross_attention(lq, lk):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
    )

    torch.manual_seed(41)
    b, h, d = 1, 6, 64
    q = torch.randn((b, lq, h, d), device="cuda", dtype=torch.float32).transpose(1, 2)
    kv = torch.randn((b, lk, 2, h, d), device="cuda", dtype=torch.float32)
    k = kv[:, :, 0, :, :].transpose(1, 2)
    v = kv[:, :, 1, :, :].transpose(1, 2)
    with torch.no_grad():
        out = _fast_encoder_attention_cuda(q, k, v)
    assert out is not None
    ref = _ref_attention(q, k, v)
    got = out.detach().cpu().numpy()
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-4)


@pytest.mark.parametrize("lq,lk,is_causal,packed", [
    (256, 256, False, True),
    (512, 512, True, False),
    (1500, 1500, False, True),
    (385, 385, True, True),
])
def test_fp16_mma_fa2_d64_parity_and_packed_views(lq, lk, is_causal, packed):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
    )

    torch.manual_seed(53)
    b, h, d = 1, 16, 64
    if packed:
        assert lq == lk
        qkv = (torch.randn((b, lq, 3, h, d), device="cuda", dtype=torch.float32) * 0.5).half()
        q = qkv[:, :, 0, :, :].transpose(1, 2)
        k = qkv[:, :, 1, :, :].transpose(1, 2)
        v = qkv[:, :, 2, :, :].transpose(1, 2)
    else:
        q = (torch.randn((b, h, lq, d), device="cuda", dtype=torch.float32) * 0.5).half()
        k = (torch.randn((b, h, lk, d), device="cuda", dtype=torch.float32) * 0.5).half()
        v = (torch.randn((b, h, lk, d), device="cuda", dtype=torch.float32) * 0.5).half()
    with torch.no_grad():
        out = _fast_encoder_attention_cuda(q, k, v, is_causal=is_causal)
    assert out is not None
    ref = _ref_attention(q, k, v, is_causal=is_causal)
    got = out.detach().cpu().numpy().astype(np.float32)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=5e-3)


def test_fp16_mma_fa2_d64_long_uniform_fp32_accum_no_overflow():
    """Verify FP32 output accumulation prevents overflow on long uniform attention."""
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
    )

    b, h, s, d = 1, 16, 1500, 64
    q = torch.zeros((b, h, s, d), device="cuda", dtype=torch.float16)
    k = torch.zeros((b, h, s, d), device="cuda", dtype=torch.float16)
    v = torch.full((b, h, s, d), 60.0, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        out = _fast_encoder_attention_cuda(q, k, v, is_causal=False)
    assert out is not None
    got = out.detach().cpu().numpy().astype(np.float32)
    assert np.all(np.isfinite(got))
    # Without periodic renorm, 1500 * 60.0 = 90000 > 65504 would overflow to inf!
    np.testing.assert_allclose(got, np.full_like(got, 60.0), rtol=2e-2, atol=0.5)


def test_fp16_mma_fa2_d64_unaligned_storage_offset():
    """Verify aligned_qkv=False fallback for views whose base offset is not 8-half aligned."""
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
    )

    torch.manual_seed(59)
    b, h, s, d = 1, 16, 256, 64
    raw = (torch.randn((b * h * s * d + 3,), device="cuda", dtype=torch.float32) * 0.5).half()
    q = raw[1:1 + b * h * s * d].view(b, h, s, d)
    k = raw[2:2 + b * h * s * d].view(b, h, s, d)
    v = raw[3:3 + b * h * s * d].view(b, h, s, d)
    with torch.no_grad():
        out = _fast_encoder_attention_cuda(q, k, v, is_causal=False)
    assert out is not None
    ref = _ref_attention(q, k, v, is_causal=False)
    got = out.detach().cpu().numpy().astype(np.float32)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=5e-3)


def test_step_capture_fp32_nn_linear_and_mutation_invalidation():
    _require_cuda()
    from jittor._runtime.step_capture import capture_step

    torch.manual_seed(61)

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(512, 512, bias=True)
            self.k = nn.Linear(512, 512, bias=True)
            self.v = nn.Linear(512, 512, bias=True)
            self.fc1 = nn.Linear(512, 2048, bias=True)
            self.fc2 = nn.Linear(2048, 512, bias=True)

        def forward(self, x):
            y = self.q(x) + self.k(x) + self.v(x)
            return self.fc2(F.gelu(self.fc1(y)))

    mod = _Block().cuda().eval()
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        cap = capture_step(mod)
        for step in range(5):
            x = torch.randn((1, 77, 512), device="cuda", dtype=torch.float32)
            y1 = cap(x)
        ref1 = mod(x).detach().cpu().numpy()
        np.testing.assert_allclose(y1.detach().cpu().numpy(), ref1, rtol=1e-4, atol=2e-4)
        assert cap.stats["graph"] >= 1

        # Mutate both a packed bias and a standalone pre-transposed weight in place.
        mod.fc1.weight.mul_(0.5)
        mod.q.bias.add_(0.25)
        x2 = torch.randn((1, 77, 512), device="cuda", dtype=torch.float32)
        ref2 = mod(x2).detach().cpu().numpy()
        y2 = cap(x2)
        assert cap.last_invalidated is not None
        np.testing.assert_allclose(y2.detach().cpu().numpy(), ref2, rtol=1e-4, atol=2e-4)


def test_step_capture_small_m_and_cross_kv_half_packing():
    _require_cuda()
    from jittor._runtime.step_capture import capture_step

    torch.manual_seed(71)

    class _MiniDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(512, 512, bias=True)
            self.k = nn.Linear(512, 512, bias=False)
            self.v = nn.Linear(512, 512, bias=True)
            self.ck = nn.ModuleList([nn.Linear(512, 512, bias=False) for _ in range(4)])
            self.cv = nn.ModuleList([nn.Linear(512, 512, bias=True) for _ in range(4)])

        def forward(self, dec, enc):
            s = self.q(dec) + self.k(dec) + self.v(dec)
            e = sum(self.ck[i](enc) + self.cv[i](enc) for i in range(4))
            return s.sum(dim=1) + e.sum(dim=1)

    mod = _MiniDecoder().cuda().half().eval()
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        cap = capture_step(mod)
        for _ in range(5):
            dec = torch.randn((1, 16, 512), device="cuda", dtype=torch.float16)
            enc = torch.randn((1, 256, 512), device="cuda", dtype=torch.float16)
            y1 = cap(dec, enc)
        ref1 = mod(dec, enc).detach().cpu().numpy().astype(np.float32)
        np.testing.assert_allclose(y1.detach().cpu().numpy().astype(np.float32), ref1, rtol=2e-2, atol=5e-2)
        assert cap.stats["graph"] >= 1

        mod.ck[2].weight.mul_(0.5)
        dec2 = torch.randn((1, 16, 512), device="cuda", dtype=torch.float16)
        enc2 = torch.randn((1, 256, 512), device="cuda", dtype=torch.float16)
        ref2 = mod(dec2, enc2).detach().cpu().numpy().astype(np.float32)
        y2 = cap(dec2, enc2)
        assert cap.last_invalidated is not None
        np.testing.assert_allclose(y2.detach().cpu().numpy().astype(np.float32), ref2, rtol=2e-2, atol=5e-2)


def test_gelu_module_capture_and_exact_vs_tanh_semantics():
    _require_cuda()
    from jittor._runtime.step_capture import capture_step

    torch.manual_seed(83)

    class _MLP(nn.Module):
        def __init__(self, approx):
            super().__init__()
            self.fc = nn.Linear(256, 512, bias=True)
            self.act = nn.GELU(approximate=approx)

        def forward(self, x):
            return self.act(self.fc(x))

    x = torch.randn((1, 64, 256), device="cuda", dtype=torch.float16)
    for approx in ("none", "tanh"):
        mod = _MLP(approx).cuda().half().eval()
        with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
            ref = F.gelu(mod.fc(x), approximate=approx).detach().cpu().numpy().astype(np.float32)
            cap = capture_step(mod)
            for _ in range(3):
                out = cap(x)
            np.testing.assert_allclose(out.detach().cpu().numpy().astype(np.float32), ref, rtol=1e-2, atol=1e-2)

    # Forward hooks on nn.GELU must remain observable.
    mod = _MLP("tanh").cuda().half().eval()
    seen = []
    handle = mod.act.register_forward_hook(lambda m, inp, out: seen.append(tuple(out.shape)))
    try:
        with torch.no_grad():
            _ = mod(x)
    finally:
        handle.remove()
    assert seen == [(1, 64, 512)]


@pytest.mark.parametrize("hidden,dtype,clipped", [
    (1280, torch.float16, False),
    (1280, torch.float16, True),
    (1280, torch.bfloat16, False),
    (768, torch.float32, False),
])
def test_residual_layer_norm_exact_vector_blocks(hidden, dtype, clipped):
    _require_cuda()
    torch.manual_seed(97)
    rows = 256
    a = torch.randn((1, rows, hidden), device="cuda", dtype=dtype)
    b = torch.randn((1, rows, hidden), device="cuda", dtype=dtype)
    ln = nn.LayerNorm(hidden, eps=1e-5).cuda().to(dtype=dtype).eval()
    with torch.no_grad():
        s = a + b
        if clipped:
            s = torch.clamp(s, min=-10.0, max=10.0)
        y = ln(s)
    # Compare against FP32 NumPy reference
    af = a.detach().cpu().float().numpy()
    bf = b.detach().cpu().float().numpy()
    sf = af + bf
    if clipped:
        sf = np.clip(sf, -10.0, 10.0)
    mean = sf.mean(axis=-1, keepdims=True)
    var = ((sf - mean) ** 2).mean(axis=-1, keepdims=True)
    wf = ln.weight.detach().cpu().float().numpy()
    biasf = ln.bias.detach().cpu().float().numpy()
    ref = (sf - mean) / np.sqrt(var + 1e-5) * wf + biasf
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    np.testing.assert_allclose(y.detach().cpu().float().numpy(), ref, rtol=rtol, atol=atol)
