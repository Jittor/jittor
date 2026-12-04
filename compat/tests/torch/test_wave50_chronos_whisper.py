"""Wave 50C regression tests for general FP16/FP32 CUDA inference attention optimizations."""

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


def _reference_sdpa_f64(q, k, v, attn_mask=None, is_causal=False, scale=None):
    """Independent FP64 NumPy reference for 4D (B, H, L, D) SDPA."""
    q64 = q.detach().cpu().numpy().astype(np.float64)
    k64 = k.detach().cpu().numpy().astype(np.float64)
    v64 = v.detach().cpu().numpy().astype(np.float64)
    factor = (1.0 / math.sqrt(q64.shape[-1])) if scale is None else float(scale)
    logits = np.einsum("bhqd,bhkd->bhqk", q64, k64) * factor
    if is_causal:
        tri = np.triu(np.ones(logits.shape[-2:], dtype=bool), k=1)
        logits = np.where(tri, -np.inf, logits)
    if attn_mask is not None:
        m = attn_mask.detach().cpu().numpy()
        m = np.reshape(m, (1,) * (4 - m.ndim) + m.shape)
        if m.dtype == np.bool_:
            logits = np.where(m, logits, -np.inf)
        else:
            logits = logits + m.astype(np.float64)
    row_max = np.max(logits, axis=-1, keepdims=True)
    valid_row = np.isfinite(row_max)
    shifted = np.where(valid_row, logits - np.where(valid_row, row_max, 0.0), -np.inf)
    weights = np.exp(shifted)
    row_sum = np.sum(weights, axis=-1, keepdims=True)
    probs = np.divide(weights, np.where(row_sum > 0.0, row_sum, 1.0))
    return np.einsum("bhqk,bhkd->bhqd", probs, v64).astype(np.float32)


@pytest.mark.parametrize("lq,lk,is_causal,scale", [
    (256, 256, False, None),
    (256, 256, True, None),
    (385, 385, False, None),
    (385, 385, True, None),
    (300, 500, False, None),
    (1500, 1500, False, 0.125),
    (300, 300, False, 0.01),   # prescale_q=False (small scale)
    (300, 300, False, 4.0),    # prescale_q=False (large scale)
])
def test_fp16_fa2_double_buffered_parity(lq, lk, is_causal, scale):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
    )

    torch.manual_seed(101)
    b, h, d = 1, 20 if lq == 1500 else 8, 64
    q_scale = 0.25 if (scale is not None and scale > 2.0) else 1.0
    q_bshd = (torch.randn((b, lq, h, d), device="cuda", dtype=torch.float32) * q_scale).half()
    k_bshd = (torch.randn((b, lk, h, d), device="cuda", dtype=torch.float32) * q_scale).half()
    v_bshd = torch.randn((b, lk, h, d), device="cuda", dtype=torch.float16)
    q = q_bshd.transpose(1, 2)
    k = k_bshd.transpose(1, 2)
    v = v_bshd.transpose(1, 2)
    with torch.no_grad():
        out = _fast_encoder_attention_cuda(q, k, v, is_causal=is_causal, scale=scale)
    assert out is not None
    assert tuple(out.shape) == (b, h, lq, d)
    # Sequence-major output view avoids an extra copy on .transpose(1, 2).reshape(...)
    assert tuple(out._storage_strides()) == (lq * h * d, d, h * d, 1)
    ref = _reference_sdpa_f64(q, k, v, is_causal=is_causal, scale=scale)
    got = out.detach().cpu().numpy().astype(np.float32)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2)


def test_fp16_fa2_pending_contiguous_unwrap_and_unaligned():
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
        _unwrap_dense_storage_layout_4d,
    )

    torch.manual_seed(102)
    b, h, lq, lk, d = 1, 8, 260, 260, 64
    q_src = torch.randn((b, lq, h, d), device="cuda", dtype=torch.float16)
    k_src = torch.randn((b, lk, h, d), device="cuda", dtype=torch.float16)
    v_src = torch.randn((b, lk, h, d), device="cuda", dtype=torch.float16)
    jt.sync_all(True)

    # Pending `.transpose(1, 2).contiguous()` (as produced by HuggingFace Whisper)
    with torch.no_grad():
        q = q_src.transpose(1, 2)
        k = k_src.transpose(1, 2).contiguous()
        v = v_src.transpose(1, 2).contiguous()
        lay_k = _unwrap_dense_storage_layout_4d(k)
        assert lay_k is not None
        assert lay_k[1] == (lk * h * d, d, h * d, 1)
        assert lay_k[2] == 0
        assert tuple(lay_k[0].shape) == (b, lk, h, d)
        out = _fast_encoder_attention_cuda(q, k, v)
    assert out is not None
    ref = _reference_sdpa_f64(q, k_src.transpose(1, 2), v_src.transpose(1, 2))
    got = out.detach().cpu().numpy().astype(np.float32)
    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2)

    # Unaligned storage offset (tests aligned_qkv=False fallback path)
    buf = torch.randn((b * h * lq * d + 3,), device="cuda", dtype=torch.float16)
    q_un = buf[3:].reshape((b, h, lq, d))
    with torch.no_grad():
        out_un = _fast_encoder_attention_cuda(q_un, k_src.transpose(1, 2), v_src.transpose(1, 2))
    assert out_un is not None
    ref_un = _reference_sdpa_f64(q_un, k_src.transpose(1, 2), v_src.transpose(1, 2))
    np.testing.assert_allclose(out_un.detach().cpu().numpy().astype(np.float32), ref_un, rtol=2e-2, atol=2e-2)


def test_fp16_fa2_overflow_safe_pow2_renorm():
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
    )

    torch.manual_seed(103)
    b, h, s, d = 1, 20, 1500, 64
    q = torch.randn((b, h, s, d), device="cuda", dtype=torch.float16) * 0.1
    k = torch.randn((b, h, s, d), device="cuda", dtype=torch.float16) * 0.1
    v = torch.full((b, h, s, d), 60.0, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        out = _fast_encoder_attention_cuda(q, k, v)
    assert out is not None
    got = out.detach().cpu().numpy().astype(np.float32)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, np.full_like(got, 60.0), rtol=2e-2, atol=1.0)


@pytest.mark.parametrize("mask_mode", [
    "none_noncausal",
    "none_causal",
    "bool_causal",
    "fp16_causal_min",
    "fp16_neginf_all_masked",
    "fp32_additive",
])
def test_fp16_short_d64_masks_and_whisper_decoder_shape(mask_mode):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _fast_encoder_attention_cuda,
    )

    torch.manual_seed(104)
    b, h, lq, lk, d = 1, 20, 16, 16, 64
    q_bshd = torch.randn((b, lq, h, d), device="cuda", dtype=torch.float16)
    k_bshd = torch.randn((b, lk, h, d), device="cuda", dtype=torch.float16)
    v_bshd = torch.randn((b, lk, h, d), device="cuda", dtype=torch.float16)
    q = q_bshd.transpose(1, 2)
    k = k_bshd.transpose(1, 2).contiguous()
    v = v_bshd.transpose(1, 2).contiguous()

    is_causal = False
    attn_mask = None
    if mask_mode == "none_causal":
        is_causal = True
    elif mask_mode == "bool_causal":
        attn_mask = torch.tril(torch.ones((1, 1, lq, lk), device="cuda", dtype=torch.bool))
    elif mask_mode == "fp16_causal_min":
        upper = torch.triu(torch.ones((lq, lk), device="cuda", dtype=torch.bool), diagonal=1)
        attn_mask = torch.where(upper, torch.tensor(-65504.0, device="cuda", dtype=torch.float16),
                                torch.tensor(0.0, device="cuda", dtype=torch.float16)).reshape((1, 1, lq, lk))
    elif mask_mode == "fp16_neginf_all_masked":
        attn_mask = torch.zeros((1, 1, lq, lk), device="cuda", dtype=torch.float16)
        attn_mask[:, :, 0, :] = float("-inf")
        attn_mask[:, :, 1:, -3:] = float("-inf")
    elif mask_mode == "fp32_additive":
        attn_mask = torch.randn((1, 1, lq, lk), device="cuda", dtype=torch.float32) * 0.5

    with torch.no_grad():
        out = _fast_encoder_attention_cuda(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
    assert out is not None
    assert tuple(out._storage_strides()) == (lq * h * d, d, h * d, 1)
    ref = _reference_sdpa_f64(q, k_bshd.transpose(1, 2), v_bshd.transpose(1, 2),
                         attn_mask=attn_mask, is_causal=is_causal)
    got = out.detach().cpu().numpy().astype(np.float32)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("mask_kind", ["none", "bool", "float_chronos", "float_all_masked", "causal"])
def test_fp32_short_tile_chronos_time_attention(mask_kind):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.fused_attention_f32_cuda import _fused_attention_f32

    torch.manual_seed(105)
    b, h, lq, lk, d = 4, 12, 35, 35, 64
    # Simulate Chronos TimeSelfAttention: Q, K head-major (post-RoPE), V seq-major view
    q = torch.randn((b, h, lq, d), device="cuda", dtype=torch.float32)
    k = torch.randn((b, h, lk, d), device="cuda", dtype=torch.float32)
    v_bshd = torch.randn((b, lk, h, d), device="cuda", dtype=torch.float32)
    v = v_bshd.transpose(1, 2)

    is_causal = (mask_kind == "causal")
    attn_mask = None
    if mask_kind == "bool":
        attn_mask = torch.ones((b, 1, 1, lk), device="cuda", dtype=torch.bool)
        attn_mask[:, :, :, -4:] = False
    elif mask_kind == "float_chronos":
        attn_mask = torch.zeros((b, 1, 1, lk), device="cuda", dtype=torch.float32)
        attn_mask[0, :, :, -5:] = float(np.finfo(np.float32).min)
        attn_mask[1, :, :, -2:] = float("-inf")
    elif mask_kind == "float_all_masked":
        attn_mask = torch.zeros((b, 1, lq, lk), device="cuda", dtype=torch.float32)
        attn_mask[0, :, 0, :] = float("-inf")

    with torch.no_grad():
        out = _fused_attention_f32(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=1.0)
    assert out is not None
    # Because V is seq-major and lq == lk, output should be seq-major view (no copy on unshape!)
    assert tuple(out._storage_strides()) == (lq * h * d, d, h * d, 1)
    ref = _reference_sdpa_f64(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=1.0)
    got = out.detach().cpu().numpy()
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-4)


@pytest.mark.parametrize("lk", [1, 2, 3, 4])
@pytest.mark.parametrize("mask_kind", ["none", "bool", "float_group", "causal", "all_masked"])
def test_fp32_short_ilp4_chronos_group_attention(lk, mask_kind):
    _require_cuda()
    from jittor.backends.cuda.kernels.nn.fused_attention_f32_cuda import _fused_attention_f32

    torch.manual_seed(106 + lk)
    b, h, lq, d = 35, 12, lk, 64
    q_bshd = torch.randn((b, lq, h, d), device="cuda", dtype=torch.float32)
    k_bshd = torch.randn((b, lk, h, d), device="cuda", dtype=torch.float32)
    v_bshd = torch.randn((b, lk, h, d), device="cuda", dtype=torch.float32)
    q = q_bshd.transpose(1, 2)
    k = k_bshd.transpose(1, 2)
    v = v_bshd.transpose(1, 2)

    is_causal = (mask_kind == "causal")
    attn_mask = None
    if mask_kind == "bool":
        attn_mask = torch.ones((b, 1, lq, lk), device="cuda", dtype=torch.bool)
        if lk > 1:
            attn_mask[:, :, :, -1] = False
    elif mask_kind == "float_group":
        attn_mask = torch.zeros((b, 1, lq, lk), device="cuda", dtype=torch.float32)
        if lk > 1:
            attn_mask[0::2, :, :, -1] = float(np.finfo(np.float32).min)
    elif mask_kind == "all_masked":
        attn_mask = torch.zeros((b, 1, lq, lk), device="cuda", dtype=torch.float32)
        attn_mask[0, :, 0, :] = float("-inf")

    with torch.no_grad():
        out = _fused_attention_f32(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=1.0)
    assert out is not None
    ref = _reference_sdpa_f64(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=1.0)
    got = out.detach().cpu().numpy()
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-4)


def test_cuda_graph_capture_whisper_and_chronos_attention_and_cudnn_warn():
    _require_cuda()
    from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as cac

    # 1) Whisper-like encoder + masked decoder with peeled query scale + fresh cudnn _state["checked"]=False
    #    must capture CUDA graph cleanly without refusing!
    class MiniWhisperBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.h, self.d = 20, 64
            self.q_enc = nn.Linear(self.h * self.d, self.h * self.d, bias=True)
            self.k_enc = nn.Linear(self.h * self.d, self.h * self.d, bias=False)
            self.v_enc = nn.Linear(self.h * self.d, self.h * self.d, bias=True)
            self.q_dec = nn.Linear(self.h * self.d, self.h * self.d, bias=True)
            self.k_dec = nn.Linear(self.h * self.d, self.h * self.d, bias=False)
            self.v_dec = nn.Linear(self.h * self.d, self.h * self.d, bias=True)

        def forward(self, x_enc, x_dec, dec_mask):
            b, se, _ = x_enc.shape
            _, sd, _ = x_dec.shape
            qe = (self.q_enc(x_enc) * 0.125).view(b, se, self.h, self.d).transpose(1, 2)
            ke = self.k_enc(x_enc).view(b, se, self.h, self.d).transpose(1, 2).contiguous()
            ve = self.v_enc(x_enc).view(b, se, self.h, self.d).transpose(1, 2).contiguous()
            oe = F.scaled_dot_product_attention(qe, ke, ve, scale=1.0).transpose(1, 2).reshape(b, se, self.h * self.d)

            qd = (self.q_dec(x_dec) * 0.125).view(b, sd, self.h, self.d).transpose(1, 2)
            kd = self.k_dec(x_dec).view(b, sd, self.h, self.d).transpose(1, 2).contiguous()
            vd = self.v_dec(x_dec).view(b, sd, self.h, self.d).transpose(1, 2).contiguous()
            od = F.scaled_dot_product_attention(qd, kd, vd, attn_mask=dec_mask, scale=1.0).transpose(1, 2).reshape(b, sd, self.h * self.d)
            return oe.mean() + od.mean()

    torch.manual_seed(107)
    mod = MiniWhisperBlock().cuda().half().eval()
    x_enc = torch.randn((1, 260, 1280), device="cuda", dtype=torch.float16)
    x_dec = torch.randn((1, 16, 1280), device="cuda", dtype=torch.float16)
    upper = torch.triu(torch.ones((16, 16), device="cuda", dtype=torch.bool), diagonal=1)
    dec_mask = torch.where(upper, torch.tensor(-65504.0, device="cuda", dtype=torch.float16),
                           torch.tensor(0.0, device="cuda", dtype=torch.float16)).reshape((1, 1, 16, 16))

    # Simulate _warn_if_unusable not yet having run before capture
    prev_checked = cac._state.get("checked")
    cac._state["checked"] = False
    compiled = None
    try:
        with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
            eager_out = mod(x_enc, x_dec, dec_mask)
            compiled = torch.compile(lambda: mod(x_enc, x_dec, dec_mask), mode="reduce-overhead", dynamic=False)
            for _ in range(5):
                torch.compiler.cudagraph_mark_step_begin()
                comp_out = compiled()
                jt.sync_all(True)
            assert getattr(compiled, "refused", None) is None
            assert compiled.stats["graph"] > 0
            np.testing.assert_allclose(
                comp_out.detach().cpu().numpy().astype(np.float32),
                eager_out.detach().cpu().numpy().astype(np.float32),
                rtol=2e-2, atol=2e-2,
            )
    finally:
        if prev_checked is not None:
            cac._state["checked"] = prev_checked
        del compiled, mod
        jt.sync_all(True)
        jt.gc()
