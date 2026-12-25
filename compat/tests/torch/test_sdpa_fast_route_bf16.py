"""Regression tests for SDPA fast-entry route and cached BF16 MMA FA2 launcher."""
import gc
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from jittor._runtime.dispatch import override_kernel
from jittor.compat import diagnostics
from jittor.compat.torch.installers.nn import attention
from tests._helpers import capability


def _sm80_89_route_cache_eligible():
    archs = tuple(int(a) for a in (getattr(jt.flags, "cuda_archs", None) or ()))
    if not archs or min(archs) < 80:
        return False
    return not attention._architecture(archs)[0]


@pytest.fixture(autouse=True)
def sdpa_fast_route_env(monkeypatch):
    capability.require_accelerator("cuda")
    # Isolate route cache without clobbering pre-existing entries on teardown (P2-3)
    # and control external FlashAttention providers so dispatch assertions are deterministic (P1-1).
    monkeypatch.setattr(attention, "_ROUTES", {})
    monkeypatch.delenv("JITTOR_EFFICIENT_ATTN_SRC", raising=False)
    for var_name in (
        "JITTOR_FLASH_ATTN_JITTOR",
        "JITTOR_TORCH_INFERENCE",
        "JITTOR_FLASH_ATTN_CAST_FLOAT32",
        "JITTOR_FLASH_ATTN_JITTOR_REQUIRED",
        "JITTOR_FLASHATTN_JITTOR_REQUIRED",
        "JITTOR_FLASH_ATTN_REQUIRED",
        "JITTOR_FLASH_ATTN_FA3",
    ):
        monkeypatch.setenv(var_name, "0")
    monkeypatch.setenv("JITTOR_FLASH_ATTN_HEAD_DIMS", "32,64,128,256")
    monkeypatch.setenv("JITTOR_FLASH_ATTN_DTYPES", "fp16,bf16")
    prior_stats = diagnostics.sdpa_flash_stats(attention.jt)
    prior_fused = attention._NATIVE_LAST_FUSED[0]
    prior_grouped = attention._NATIVE_LAST_GROUPED[0]
    prior_miss = attention._LAST_MISS[0]
    diagnostics.set_sdpa_flash_stats(
        {"hits": 0, "misses": {}, "casts": {}, "backend": None}, owner=attention.jt
    )
    try:
        with jt.flag_scope(use_cuda=1, amp_reg=0):
            yield
    finally:
        attention._NATIVE_LAST_FUSED[0] = prior_fused
        attention._NATIVE_LAST_GROUPED[0] = prior_grouped
        attention._LAST_MISS[0] = prior_miss
        diagnostics.set_sdpa_flash_stats(prior_stats, owner=attention.jt)
        gc.collect()


def _ref_sdpa_fp32(q, k, v, is_causal=False, scale=None, enable_gqa=False):
    qf = q.float()
    kf = k.float()
    vf = v.float()
    if enable_gqa and qf.shape[1] != kf.shape[1]:
        rep = qf.shape[1] // kf.shape[1]
        kf = kf.repeat_interleave(rep, dim=1)
        vf = vf.repeat_interleave(rep, dim=1)
    s = (1.0 / (qf.shape[-1] ** 0.5)) if scale is None else float(scale)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * s
    if is_causal:
        lq, lk = qf.shape[2], kf.shape[2]
        mask = torch.triu(torch.ones((lq, lk), device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf)


@pytest.mark.parametrize(
    "shape,kv_heads,is_causal,scale,transposed",
    [
        # Standard shapes (d=64 always fast; d=128/256/512 when bh*q_blocks >= 96)
        ((2, 16, 256, 128), 16, True, None, False),
        ((2, 16, 256, 128), 16, False, None, False),
        ((2, 16, 256, 128), 16, True, 0.125, False),
        ((2, 16, 256, 128), 16, True, None, True),  # (B,L,H,D).transpose(1,2) layout
        ((2, 16, 256, 128), 4, True, None, False),  # GQA
        ((2, 16, 256, 64), 16, True, None, False),   # d=64
        ((2, 16, 256, 256), 16, True, None, False),  # d=256 wide fast path
        ((2, 12, 256, 512), 12, True, None, False),  # d=512 wide fast path
        # Split-KV fallback shape (bh * q_blocks = 64 < 96)
        ((2, 4, 256, 128), 4, True, None, False),
    ],
)
def test_sdpa_bf16_fast_route_hits_and_parity(shape, kv_heads, is_causal, scale, transposed):
    b, h, lq, d = shape
    enable_gqa = kv_heads != h
    torch.manual_seed(123)
    if transposed:
        q = (torch.randn((b, lq, h, d), device="cuda", dtype=torch.bfloat16) * 0.2).transpose(1, 2)
        k = (torch.randn((b, lq, kv_heads, d), device="cuda", dtype=torch.bfloat16) * 0.2).transpose(1, 2)
        v = (torch.randn((b, lq, kv_heads, d), device="cuda", dtype=torch.bfloat16) * 0.2).transpose(1, 2)
    else:
        q = torch.randn((b, h, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
        k = torch.randn((b, kv_heads, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
        v = torch.randn((b, kv_heads, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    jt.sync_all(True)

    hits = []
    orig_ic = attention._INFERENCE_CODE

    def spy_ic(*args, **kwargs):
        hits.append(args[0])
        return orig_ic(*args, **kwargs)

    expect_fast_hit = (d == 64) or (b * h * ((lq + 31) // 32) >= 96)
    sm_eligible = _sm80_89_route_cache_eligible()
    with torch.no_grad():
        # Warm route cache (first call probes backend availability, second populates _ROUTES)
        _ = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
        )
        out1 = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
        )
        if sm_eligible:
            # P1-2: Prove fast-entry shortcut itself runs (bypassing _scaled_dot_product_attention_body)
            with mock.patch.object(
                attention, "_scaled_dot_product_attention_body",
                side_effect=AssertionError("warm fast entry must bypass body"),
            ), mock.patch.object(attention, "_INFERENCE_CODE", side_effect=spy_ic):
                out2 = F.scaled_dot_product_attention(
                    q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
                )
        else:
            out2 = F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
            )
        ref = _ref_sdpa_fp32(q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    jt.sync_all(True)

    if sm_eligible and orig_ic is not None:
        if expect_fast_hit:
            assert len(hits) >= 1, f"Expected _try_fast_bf16_mma_fa2 fast hit for {shape} kv={kv_heads}"
        else:
            # P1-2: Split-KV fallback must bypass _try_fast_bf16_mma_fa2 (_INFERENCE_CODE)
            assert len(hits) == 0, f"Split-KV shape {shape} must not invoke fast MMA launcher"
    np.testing.assert_allclose(out1.float().cpu().numpy(), out2.float().cpu().numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out2.float().cpu().numpy(), ref.cpu().numpy(), rtol=2e-2, atol=2e-2)


def test_sdpa_fp16_and_decode_fast_entry_bypass_body():
    """P1-2 & P2-1: Verify FP16 cached fast entry, decode fast entry, and single-attempt declined decode."""
    sm_eligible = _sm80_89_route_cache_eligible()

    # 1. FP16 positive fast-entry bypass
    torch.manual_seed(31)
    q16 = torch.randn((2, 8, 128, 64), device="cuda", dtype=torch.float16) * 0.2
    k16 = torch.randn((2, 8, 128, 64), device="cuda", dtype=torch.float16) * 0.2
    v16 = torch.randn((2, 8, 128, 64), device="cuda", dtype=torch.float16) * 0.2
    jt.sync_all(True)
    with torch.no_grad():
        _ = F.scaled_dot_product_attention(q16, k16, v16, is_causal=True)
        out16_cold = F.scaled_dot_product_attention(q16, k16, v16, is_causal=True)
        if sm_eligible:
            with mock.patch.object(
                attention, "_scaled_dot_product_attention_body",
                side_effect=AssertionError("FP16 warm fast entry must bypass body"),
            ):
                out16_warm = F.scaled_dot_product_attention(q16, k16, v16, is_causal=True)
        else:
            out16_warm = F.scaled_dot_product_attention(q16, k16, v16, is_causal=True)
        ref16 = _ref_sdpa_fp32(q16, k16, v16, is_causal=True)
    jt.sync_all(True)
    np.testing.assert_allclose(out16_cold.float().cpu().numpy(), out16_warm.float().cpu().numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out16_warm.float().cpu().numpy(), ref16.cpu().numpy(), rtol=1e-2, atol=1e-2)

    # 2. Decode (Lq=1, Lk=64, non-causal) positive fast-entry bypass
    qd = torch.randn((1, 4, 1, 64), device="cuda", dtype=torch.bfloat16) * 0.2
    kd = torch.randn((1, 4, 64, 64), device="cuda", dtype=torch.bfloat16) * 0.2
    vd = torch.randn((1, 4, 64, 64), device="cuda", dtype=torch.bfloat16) * 0.2
    jt.sync_all(True)
    with torch.no_grad():
        ref_d = _ref_sdpa_fp32(qd, kd, vd, is_causal=False)
        if attention._FAST_SDPA_DECODE is not None:
            with mock.patch.object(
                attention, "_scaled_dot_product_attention_body",
                side_effect=AssertionError("decode fast entry must bypass body"),
            ):
                out_d = F.scaled_dot_product_attention(qd, kd, vd, is_causal=False)
        else:
            out_d = F.scaled_dot_product_attention(qd, kd, vd, is_causal=False)
    jt.sync_all(True)
    np.testing.assert_allclose(out_d.float().cpu().numpy(), ref_d.cpu().numpy(), rtol=2e-2, atol=2e-2)

    # 3. P2-1: Declined decode (causal Lq=1, Lk=64) attempts _FAST_SDPA_DECODE at most once
    if attention._FAST_SDPA_DECODE is not None:
        orig_dec = attention._FAST_SDPA_DECODE
        calls = [0]

        def spy_dec(*a, **kw):
            calls[0] += 1
            return orig_dec(*a, **kw)

        with torch.no_grad(), mock.patch.object(attention, "_FAST_SDPA_DECODE", side_effect=spy_dec):
            out_cd = F.scaled_dot_product_attention(qd, kd, vd, is_causal=True)
        assert calls[0] == 1, f"Declined _FAST_SDPA_DECODE should be called once, got {calls[0]}"
        assert out_cd.shape == qd.shape


def test_sdpa_bf16_d64_gqa_pending_neox_rope_preserves_fusion():
    """P1-1: Cached D64 GQA route must decline pending NeoX RoPE Q so stock fused launcher runs."""
    from jittor.backends.cuda.kernels.nn.rms_norm_cuda import (
        _lookup_neox_rope_bf16_src,
        _neox_rope_rms_or_tag_cuda,
    )

    b, h, kh, lq, d = 2, 16, 4, 256, 64
    torch.manual_seed(42)
    q_fin = torch.randn((b, h, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn((b, kh, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    v = torch.randn((b, kh, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    q_raw = torch.randn((b, h, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    angles = torch.linspace(0.0, 1.5, lq * d, device="cuda", dtype=torch.float32).view(1, 1, lq, d)
    cos = torch.cos(angles).to(torch.bfloat16)
    sin = torch.sin(angles).to(torch.bfloat16)
    jt.sync_all(True)

    sm_eligible = _sm80_89_route_cache_eligible()
    orig_ic = attention._INFERENCE_CODE
    orig_code = jt.code

    def _make_pending_rope_q():
        q_rot = _neox_rope_rms_or_tag_cuda(q_raw, cos, sin)
        assert not q_rot.is_finished
        assert _lookup_neox_rope_bf16_src(q_rot) is not None
        return q_rot

    # Cold reference with empty route cache (uses stock fused 5-input launcher when SM80-89 eligible)
    with torch.no_grad():
        q_rot_cold = _make_pending_rope_q()
        cold_out = F.scaled_dot_product_attention(q_rot_cold, k, v, is_causal=True, enable_gqa=True)
    jt.sync_all(True)

    # Warm the D64 GQA route with finished Q and verify finished Q hits fast launcher
    with torch.no_grad():
        _ = F.scaled_dot_product_attention(q_fin, k, v, is_causal=True, enable_gqa=True)
        _ = F.scaled_dot_product_attention(q_fin, k, v, is_causal=True, enable_gqa=True)
        if sm_eligible and orig_ic is not None:
            fin_hits = []
            with mock.patch.object(
                attention, "_scaled_dot_product_attention_body",
                side_effect=AssertionError("warm finished D64 GQA must bypass body"),
            ), mock.patch.object(
                attention, "_INFERENCE_CODE",
                side_effect=lambda *a, **kw: (fin_hits.append(a[0]), orig_ic(*a, **kw))[1],
            ):
                _ = F.scaled_dot_product_attention(q_fin, k, v, is_causal=True, enable_gqa=True)
            assert len(fin_hits) >= 1

        # Now supply a fresh pending NeoX RoPE Q under the warm D64 GQA route:
        # shortcut must decline so stock 5-input fused NeoX RoPE FA2 remains reachable.
        ic_hits = []
        code_input_counts = []

        def spy_code(shape, dtype, inputs, *a, **kw):
            code_input_counts.append(len(inputs))
            return orig_code(shape, dtype, inputs, *a, **kw)

        q_rot_warm = _make_pending_rope_q()
        with mock.patch.object(
            attention, "_INFERENCE_CODE",
            side_effect=lambda *a, **kw: (ic_hits.append(a[0]), orig_ic(*a, **kw))[1],
        ), mock.patch.object(jt, "code", side_effect=spy_code):
            warm_out = F.scaled_dot_product_attention(q_rot_warm, k, v, is_causal=True, enable_gqa=True)
    jt.sync_all(True)

    if sm_eligible:
        assert len(ic_hits) == 0, "Pending NeoX RoPE D64 GQA must not enter _try_fast_bf16_mma_fa2"
        assert 5 in code_input_counts, f"Expected 5-input fused NeoX RoPE FA2 launch, saw {code_input_counts}"
    np.testing.assert_allclose(cold_out.float().cpu().numpy(), warm_out.float().cpu().numpy(), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("offset_elems", [8, 3])  # 8 = aligned (16B), 3 = misaligned
def test_sdpa_bf16_fast_route_nonzero_storage_offset_parity(offset_elems):
    b, h, lq, d = 2, 16, 256, 128
    torch.manual_seed(77)
    base_q = torch.randn((b * lq * h * d + offset_elems + 16,), device="cuda", dtype=torch.bfloat16) * 0.2
    base_k = torch.randn((b * lq * h * d + offset_elems + 16,), device="cuda", dtype=torch.bfloat16) * 0.2
    base_v = torch.randn((b * lq * h * d + offset_elems + 16,), device="cuda", dtype=torch.bfloat16) * 0.2
    n = b * lq * h * d
    q = base_q[offset_elems:offset_elems + n].view(b, lq, h, d).transpose(1, 2)
    k = base_k[offset_elems:offset_elems + n].view(b, lq, h, d).transpose(1, 2)
    v = base_v[offset_elems:offset_elems + n].view(b, lq, h, d).transpose(1, 2)
    jt.sync_all(True)

    assert q.storage_offset() == offset_elems
    assert k.storage_offset() == offset_elems
    assert v.storage_offset() == offset_elems

    sm_eligible = _sm80_89_route_cache_eligible()
    orig_ic = attention._INFERENCE_CODE
    hits = []
    with torch.no_grad():
        out_cold = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if sm_eligible and orig_ic is not None:
            with mock.patch.object(
                attention, "_scaled_dot_product_attention_body",
                side_effect=AssertionError("warm offset SDPA must bypass body"),
            ), mock.patch.object(
                attention, "_INFERENCE_CODE",
                side_effect=lambda *a, **kw: (hits.append(a[0]), orig_ic(*a, **kw))[1],
            ):
                out_warm = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out_warm = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ref = _ref_sdpa_fp32(q, k, v, is_causal=True)
    jt.sync_all(True)
    if sm_eligible and orig_ic is not None:
        assert len(hits) >= 1, f"Expected fast launcher hit for storage offset {offset_elems}"
    np.testing.assert_allclose(out_cold.float().cpu().numpy(), out_warm.float().cpu().numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out_warm.float().cpu().numpy(), ref.cpu().numpy(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("tsv_flag", [1, 0])
def test_sdpa_bf16_cold_vs_warm_transpose_view_metadata(tsv_flag):
    b, h, lq, d = 2, 16, 256, 128
    torch.manual_seed(11)
    q = torch.randn((b, h, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn((b, h, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    v = torch.randn((b, h, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    jt.sync_all(True)

    sm_eligible = _sm80_89_route_cache_eligible()
    orig_ic = attention._INFERENCE_CODE
    hits = []
    prev = jt.flags.transpose_storage_view
    try:
        jt.flags.transpose_storage_view = tsv_flag
        with torch.no_grad():
            cold = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if sm_eligible and orig_ic is not None:
                with mock.patch.object(
                    attention, "_scaled_dot_product_attention_body",
                    side_effect=AssertionError("warm transpose-metadata SDPA must bypass body"),
                ), mock.patch.object(
                    attention, "_INFERENCE_CODE",
                    side_effect=lambda *a, **kw: (hits.append(a[0]), orig_ic(*a, **kw))[1],
                ):
                    warm = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                warm = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        jt.sync_all(True)
        if sm_eligible and orig_ic is not None:
            assert len(hits) >= 1, f"Expected fast launcher hit for transpose_storage_view={tsv_flag}"
        assert cold._has_view_provenance() == warm._has_view_provenance()
        assert (cold._base is None) == (warm._base is None)
        assert cold.is_contiguous() == warm.is_contiguous()
        np.testing.assert_allclose(cold.float().cpu().numpy(), warm.float().cpu().numpy(), rtol=0.0, atol=0.0)
    finally:
        jt.flags.transpose_storage_view = prev


def test_sdpa_fast_route_autograd_bf16_and_fp32_preserved():
    """P2-3: Exercise no-grad -> training cache separation and cached training replay gradients."""
    for dt, shape, tol in (
        (torch.bfloat16, (2, 16, 256, 128), 3e-2),
        (torch.float32, (2, 4, 64, 64), 1e-3),
    ):
        torch.manual_seed(9)
        q0 = torch.randn(shape, device="cuda", dtype=dt) * 0.1
        k0 = torch.randn(shape, device="cuda", dtype=dt) * 0.1
        v0 = torch.randn(shape, device="cuda", dtype=dt) * 0.1
        jt.sync_all(True)

        # Preceding no-grad invocation with identical geometry exercises training/inference separation
        with torch.no_grad():
            _ = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True)
            _ = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True)

        # First training call warms the training route; second replays it with fresh inputs
        q1 = q0.detach().clone().requires_grad_(True)
        k1 = k0.detach().clone().requires_grad_(True)
        v1 = v0.detach().clone().requires_grad_(True)
        out1 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True)
        assert out1.requires_grad
        out1.float().sum().backward()

        torch.manual_seed(10)
        q2 = (torch.randn(shape, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        k2 = (torch.randn(shape, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        v2 = (torch.randn(shape, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        out2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True)
        assert out2.requires_grad
        out2.float().sum().backward()

        qr = q2.detach().float().requires_grad_(True)
        kr = k2.detach().float().requires_grad_(True)
        vr = v2.detach().float().requires_grad_(True)
        ref_out = _ref_sdpa_fp32(qr, kr, vr, is_causal=True)
        ref_out.sum().backward()
        jt.sync_all(True)

        for g, gr in ((q2.grad, qr.grad), (k2.grad, kr.grad), (v2.grad, vr.grad)):
            assert g is not None
            assert torch.isfinite(g.float()).all().item()
            np.testing.assert_allclose(g.float().cpu().numpy(), gr.cpu().numpy(), rtol=tol, atol=tol)


def test_sdpa_fast_entry_handles_rank_mismatch_without_index_error():
    q = torch.randn((2, 4, 16, 32), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((16, 32), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((16, 32), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert out.shape == q.shape


def test_sdpa_fast_dt_str_does_not_cache_mutable_objects():
    """P2-2: Synthetic mutable dtype objects must not return stale cached names."""
    class MutableDType:
        def __init__(self, name):
            self.name = name

        def __hash__(self):
            return 12345

    md = MutableDType("float16")
    assert attention._fast_dt_str(md) == "float16"
    md.name = "bfloat16"
    assert attention._fast_dt_str(md) == "bfloat16"


def test_sdpa_fast_entry_respects_policy_hooks_and_pre_first_call_monkeypatches():
    b, h, lq, d = 2, 16, 256, 128
    torch.manual_seed(5)
    q = torch.randn((b, h, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn((b, h, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    v = torch.randn((b, h, lq, d), device="cuda", dtype=torch.bfloat16) * 0.2
    jt.sync_all(True)

    # Seed route cache first
    with torch.no_grad():
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # 1. sdpa_kernel(MATH) disables flash fast entry and must route through body without fast FA2 launcher
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        with mock.patch.object(
            attention, "_try_fast_bf16_mma_fa2",
            side_effect=AssertionError("MATH policy must not hit fast FA2 launcher"),
        ), mock.patch.object(
            attention, "_scaled_dot_product_attention_body",
            wraps=attention._scaled_dot_product_attention_body,
        ) as body_spy:
            out_math = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert body_spy.call_count == 1
    assert out_math.shape == q.shape

    # 2. loader.backend_cache_token returning None bypasses fast route
    loader = attention._flash_loader()
    with torch.no_grad(), mock.patch.object(loader, "backend_cache_token", return_value=None):
        with mock.patch.object(attention, "_try_fast_bf16_mma_fa2", side_effect=AssertionError("must not hit fast launcher")):
            out_tok = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert out_tok.shape == q.shape

    # 3. _REGISTRY_HOOKS.dispatch_context override bypasses fast route
    fake_ctx = lambda *a, **kw: SimpleNamespace(backend="cpu")
    with torch.no_grad(), mock.patch.object(attention._REGISTRY_HOOKS, "dispatch_context", fake_ctx):
        with mock.patch.object(attention, "_try_fast_bf16_mma_fa2", side_effect=AssertionError("must not hit fast launcher")):
            out_hook = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert out_hook.shape == q.shape

    # 4. override_kernel on nn.sdpa_decode invalidates fast decode entry
    qd = torch.randn((1, 4, 1, 64), device="cuda", dtype=torch.bfloat16)
    kd = torch.randn((1, 4, 64, 64), device="cuda", dtype=torch.bfloat16)
    vd = torch.randn((1, 4, 64, 64), device="cuda", dtype=torch.bfloat16)
    jt.sync_all(True)
    with torch.no_grad():
        _ = F.scaled_dot_product_attention(qd, kd, vd)
        called = [0]
        def custom_decode(*a, **kw):
            called[0] += 1
            return torch.zeros_like(qd)
        with override_kernel("nn.sdpa_decode", "cuda", custom_decode):
            out_ov = F.scaled_dot_product_attention(qd, kd, vd)
    assert called[0] == 1
    assert float(out_ov.float().abs().max().item()) == 0.0

    # 5. Ambient CPU placement is respected
    qf = torch.randn((1, 2, 1, 64), device="cuda", dtype=torch.float32)
    kf = torch.randn((1, 2, 32, 64), device="cuda", dtype=torch.float32)
    vf = torch.randn((1, 2, 32, 64), device="cuda", dtype=torch.float32)
    with torch.no_grad(), jt.flag_scope(use_cuda=0):
        out_cpu = F.scaled_dot_product_attention(qf, kf, vf)
    assert out_cpu.shape == qf.shape
