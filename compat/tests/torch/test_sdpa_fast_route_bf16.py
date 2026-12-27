"""Regression tests for unified single-path CUDA SDPA (backend_op('sdpa')) and route fast entry."""
import gc
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from jittor._runtime.dispatch import backend_op, override_kernel
from jittor.backends.cuda.kernels.nn import flash_attention_cuda, short_attention_cuda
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


def test_sdpa_duplicate_side_path_retired():
    """Round-3 single-path invariant: attention.py must not carry duplicate _try_fast_bf16_mma_fa2."""
    assert not hasattr(attention, "_try_fast_bf16_mma_fa2")
    assert not hasattr(attention, "_FA2_CODE_CACHE")
    assert not hasattr(attention, "_FA2_MOD_CACHE")
    assert not hasattr(attention, "_fast_dense_4d_layout")
    assert not hasattr(attention, "_INFERENCE_CODE")


@pytest.mark.parametrize(
    "shape,kv_heads,is_causal,scale,transposed",
    [
        # Unified single-path backend_op("sdpa") shapes (d=64 & d=128 non-SplitKV)
        ((2, 16, 256, 128), 16, True, None, False),
        ((2, 16, 256, 128), 16, False, None, False),
        ((2, 16, 256, 128), 16, True, 0.125, False),
        ((2, 16, 256, 128), 16, True, 0.0, False),
        ((2, 16, 256, 128), 16, False, -0.25, False),
        ((2, 16, 256, 128), 16, True, None, True),  # (B,L,H,D).transpose(1,2) layout
        ((2, 16, 256, 128), 4, True, None, False),  # GQA
        ((2, 16, 256, 64), 16, True, None, False),   # d=64
        ((8, 8, 128, 64), 8, False, None, False),    # OpInfo d=64 non-causal
        ((8, 8, 128, 64), 8, True, None, False),     # OpInfo d=64 causal
        # Legacy wide / Split-KV shapes retained on jt.code
        ((2, 16, 256, 256), 16, True, None, False),
        ((2, 12, 256, 512), 12, True, None, False),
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
    orig_sdpa = flash_attention_cuda._BACKEND_SDPA

    def spy_sdpa(*args, **kwargs):
        res = orig_sdpa(*args, **kwargs)
        if res is not None:
            hits.append(tuple(res.shape))
        return res

    expect_unified_sdpa = (d == 64) or (d == 128 and b * h * ((lq + 31) // 32) >= 96)
    sm_eligible = _sm80_89_route_cache_eligible()
    with torch.no_grad():
        _ = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
        )
        out1 = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
        )
        if sm_eligible:
            with mock.patch.object(
                attention, "_scaled_dot_product_attention_body",
                side_effect=AssertionError("warm fast entry must bypass body"),
            ), mock.patch.object(flash_attention_cuda, "_BACKEND_SDPA", side_effect=spy_sdpa):
                if expect_unified_sdpa:
                    with mock.patch.object(
                        jt, "code",
                        side_effect=AssertionError("unified SDPA must not invoke jt.code"),
                    ):
                        out2 = F.scaled_dot_product_attention(
                            q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
                        )
                else:
                    out2 = F.scaled_dot_product_attention(
                        q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
                    )
        else:
            out2 = F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
            )
        out2_finished_immediately = bool(out2.is_finished)
        ref = _ref_sdpa_fp32(q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    jt.sync_all(True)

    if sm_eligible:
        if expect_unified_sdpa:
            assert len(hits) == 1, f"Expected unified backend_op('sdpa') hit for {shape} kv={kv_heads}"
            assert out2_finished_immediately, "materialized inputs must direct-exec before sync"
        else:
            assert len(hits) == 0, f"Split-KV/wide shape {shape} must not hit unified D=64/128 launcher"
    np.testing.assert_allclose(out1.float().cpu().numpy(), out2.float().cpu().numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out2.float().cpu().numpy(), ref.cpu().numpy(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "dtype,shape,is_causal,scale,transposed,tol",
    [
        (torch.float16, (8, 8, 128, 64), False, None, False, 1e-2),
        (torch.float16, (8, 8, 128, 64), True, None, False, 1e-2),
        (torch.float16, (2, 8, 256, 64), True, None, True, 1e-2),
        (torch.float16, (2, 8, 128, 128), False, 0.1, False, 1e-2),
        (torch.float16, (2, 8, 128, 128), True, None, True, 1e-2),
        (torch.float32, (8, 8, 128, 64), False, None, False, 2e-4),
        (torch.float32, (8, 8, 128, 64), True, None, False, 2e-4),
        (torch.float32, (2, 4, 128, 128), True, None, True, 2e-4),
        (torch.float32, (2, 4, 128, 64), False, 0.0, False, 2e-4),
        (torch.float32, (2, 4, 128, 64), True, -0.25, False, 2e-4),
    ],
)
def test_sdpa_fp16_and_fp32_unified_single_path_parity(dtype, shape, is_causal, scale, transposed, tol):
    """FP16 and FP32 D in {64, 128} route through unified backend_op('sdpa') with zero jt.code."""
    b, h, lq, d = shape
    torch.manual_seed(99)
    if transposed:
        q = (torch.randn((b, lq, h, d), device="cuda", dtype=dtype) * 0.2).transpose(1, 2)
        k = (torch.randn((b, lq, h, d), device="cuda", dtype=dtype) * 0.2).transpose(1, 2)
        v = (torch.randn((b, lq, h, d), device="cuda", dtype=dtype) * 0.2).transpose(1, 2)
    else:
        q = torch.randn((b, h, lq, d), device="cuda", dtype=dtype) * 0.2
        k = torch.randn((b, h, lq, d), device="cuda", dtype=dtype) * 0.2
        v = torch.randn((b, h, lq, d), device="cuda", dtype=dtype) * 0.2
    jt.sync_all(True)

    sm_eligible = _sm80_89_route_cache_eligible()
    orig_sdpa = short_attention_cuda._BACKEND_SDPA
    hits = []

    def spy_sdpa(*args, **kwargs):
        res = orig_sdpa(*args, **kwargs)
        if res is not None:
            hits.append(tuple(res.shape))
        return res

    with torch.no_grad():
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale)
        if sm_eligible:
            with mock.patch.object(short_attention_cuda, "_BACKEND_SDPA", side_effect=spy_sdpa), \
                    mock.patch.object(jt, "code", side_effect=AssertionError("unified SDPA must not call jt.code")):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale)
        out_finished_immediately = bool(out.is_finished)
        ref = _ref_sdpa_fp32(q, k, v, is_causal=is_causal, scale=scale)
    jt.sync_all(True)
    if sm_eligible:
        assert len(hits) == 1
        assert out_finished_immediately, "materialized inputs must direct-exec before sync"
    np.testing.assert_allclose(out.float().cpu().numpy(), ref.cpu().numpy(), rtol=tol, atol=tol)


def _active_cuda_supports_sm80_16f():
    """Check active device compute capability independently from compiled arch list."""
    major, _ = torch.cuda.get_device_capability()
    archs = tuple(int(a) for a in (getattr(jt.flags, "cuda_archs", None) or ()))
    return major >= 8 and any(a >= 80 for a in archs)


@pytest.mark.parametrize("dtype,d,tol", [
    (torch.float32, 64, 2e-4),
    (torch.float32, 128, 2e-4),
    (torch.float16, 64, 1e-2),
    (torch.bfloat16, 128, 2e-2),
])
def test_sdpa_direct_exec_vs_fast_sdpa_graph_op_parity(dtype, d, tol):
    """Direct-exec on materialized tensors and FastSdpaOp graph node produce identical results."""
    sm80 = _active_cuda_supports_sm80_16f()
    b, h, lq, lk = 2, 4, 128, 128
    torch.manual_seed(55)
    q = torch.randn((b, h, lq, d), device="cuda", dtype=dtype) * 0.2
    k = torch.randn((b, h, lk, d), device="cuda", dtype=dtype) * 0.2
    v = torch.randn((b, h, lk, d), device="cuda", dtype=dtype) * 0.2
    jt.sync_all(True)

    sdpa_op = backend_op("sdpa")
    with torch.no_grad():
        out_direct = sdpa_op(q, k, v, True, True, None)
        if dtype in (torch.float16, torch.bfloat16) and not sm80:
            assert out_direct is None
            return
        assert out_direct is not None
        assert out_direct.is_finished
        assert out_direct.shape == (b, h, lq, d)
        assert out_direct.transpose(1, 2).is_contiguous()

        qp = q + 0.0
        assert not qp.is_finished
        out_graph = sdpa_op(qp, k, v, True, True, None)
        assert out_graph is not None
        assert out_graph._producer_op() == "fast_sdpa"
        ref = _ref_sdpa_fp32(q, k, v, is_causal=True)

        # Also verify explicit non-default scale + BSHD strided input on FastSdpaOp graph path
        q_bshd = q.transpose(1, 2).contiguous().transpose(1, 2)
        q_bshd.sync()
        kp = k + 0.0
        out_direct_sc = sdpa_op(q_bshd, k, v, True, False, 0.37)
        out_graph_sc = sdpa_op(q_bshd, kp, v, True, False, 0.37)
        assert out_direct_sc is not None and out_graph_sc is not None
        assert out_graph_sc._producer_op() == "fast_sdpa"
        ref_sc = _ref_sdpa_fp32(q, k, v, is_causal=True, scale=0.37)
    jt.sync_all(True)

    assert out_graph.transpose(1, 2).is_contiguous()
    np.testing.assert_allclose(
        out_direct.float().cpu().numpy(), out_graph.float().cpu().numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(out_direct.float().cpu().numpy(), ref.cpu().numpy(), rtol=tol, atol=tol)
    np.testing.assert_allclose(
        out_direct_sc.float().cpu().numpy(), out_graph_sc.float().cpu().numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(out_direct_sc.float().cpu().numpy(), ref_sc.cpu().numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("is_causal,scale", [(False, None), (True, None), (False, -0.125), (True, 0.0)])
def test_sdpa_large_finite_inputs_no_softmax_overflow(dtype, d, is_causal, scale):
    """P1-1: Large finite Q=K=12288 must not overflow FP16/BF16 softmax exp2 due to fmaf rounding."""
    if dtype in (torch.float16, torch.bfloat16) and not _active_cuda_supports_sm80_16f():
        pytest.skip("SM80+ required for 16-bit TensorCore SDPA")
    sdpa_op = backend_op("sdpa")
    q = torch.full((1, 2, 70, d), 12288.0, device="cuda", dtype=dtype)
    k = torch.full((1, 2, 70, d), 12288.0, device="cuda", dtype=dtype)
    v = torch.ones((1, 2, 70, d), device="cuda", dtype=dtype)
    jt.sync_all(True)
    with torch.no_grad():
        out = sdpa_op(q, k, v, is_causal, False, scale)
        assert out is not None and out.is_finished
    arr = out.float().cpu().numpy()
    assert np.all(np.isfinite(arr)), f"Non-finite output for {dtype} d={d} causal={is_causal} scale={scale}"
    np.testing.assert_allclose(arr, 1.0, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype,tol", [
    (torch.float32, 2e-4),
    (torch.float16, 1e-2),
    (torch.bfloat16, 2e-2),
])
def test_sdpa_rectangular_partial_tiles_misaligned_and_nonunit_stride(dtype, tol):
    """P2-2: Rectangular (65,129)/(129,65), misaligned offsets, and non-unit last stride."""
    if dtype in (torch.float16, torch.bfloat16) and not _active_cuda_supports_sm80_16f():
        pytest.skip("SM80+ required for 16-bit TensorCore SDPA")
    sdpa_op = backend_op("sdpa")
    torch.manual_seed(88)
    for lq, lk in ((65, 129), (129, 65)):
        for is_causal in (False, True):
            q = torch.randn((2, 4, lq, 64), device="cuda", dtype=dtype) * 0.2
            k = torch.randn((2, 2, lk, 64), device="cuda", dtype=dtype) * 0.2
            v = torch.randn((2, 2, lk, 64), device="cuda", dtype=dtype) * 0.2
            jt.sync_all(True)
            with torch.no_grad():
                out = sdpa_op(q, k, v, is_causal, False, None)
                assert out is not None and out.is_finished
                ref = _ref_sdpa_fp32(q, k, v, is_causal=is_causal, enable_gqa=True)
            np.testing.assert_allclose(out.float().cpu().numpy(), ref.cpu().numpy(), rtol=tol, atol=tol)

    # Misaligned storage offset (offset=3) for FP32/FP16/BF16
    b, h, lq, d = 1, 4, 70, 128
    n = b * h * lq * d
    off = 3
    q_s = (torch.randn((n + off + 8,), device="cuda", dtype=dtype) * 0.2)[off:off + n].view(b, h, lq, d)
    k_s = (torch.randn((n + off + 8,), device="cuda", dtype=dtype) * 0.2)[off:off + n].view(b, h, lq, d)
    v_s = (torch.randn((n + off + 8,), device="cuda", dtype=dtype) * 0.2)[off:off + n].view(b, h, lq, d)
    jt.sync_all(True)
    with torch.no_grad():
        out_off = sdpa_op(q_s, k_s, v_s, True, True, None)
        assert out_off is not None and out_off.is_finished
        ref_off = _ref_sdpa_fp32(q_s, k_s, v_s, is_causal=True)
    np.testing.assert_allclose(out_off.float().cpu().numpy(), ref_off.cpu().numpy(), rtol=tol, atol=tol)

    # Non-unit last stride falls back to FastSdpaOp contiguous materialization cleanly
    q_nu = (torch.randn((1, 2, 64, 64), device="cuda", dtype=dtype) * 0.2).transpose(-1, -2)
    k_nu = (torch.randn((1, 2, 64, 64), device="cuda", dtype=dtype) * 0.2).transpose(-1, -2)
    v_nu = (torch.randn((1, 2, 64, 64), device="cuda", dtype=dtype) * 0.2).transpose(-1, -2)
    jt.sync_all(True)
    assert q_nu._storage_strides()[-1] != 1
    with torch.no_grad():
        out_nu = sdpa_op(q_nu, k_nu, v_nu, False, False, None)
        assert out_nu is not None
        assert out_nu._producer_op() == "fast_sdpa"
        ref_nu = _ref_sdpa_fp32(q_nu, k_nu, v_nu, is_causal=False)
    np.testing.assert_allclose(out_nu.float().cpu().numpy(), ref_nu.cpu().numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-4), (torch.float16, 1e-2)])
def test_sdpa_amp_and_forced_decline_never_fall_into_d64_legacy(dtype, tol):
    """P0-1: AMP or forced _BACKEND_SDPA decline on D=128 / scale<=0 must never hit legacy D=64 kernels."""
    torch.manual_seed(61)
    q = torch.randn((2, 4, 128, 128), device="cuda", dtype=dtype) * 0.2
    k = torch.randn((2, 4, 128, 128), device="cuda", dtype=dtype) * 0.2
    v = torch.randn((2, 4, 128, 128), device="cuda", dtype=dtype) * 0.2
    jt.sync_all(True)
    with torch.no_grad():
        ref_pos = _ref_sdpa_fp32(q, k, v, is_causal=False, scale=None)
        ref_neg = _ref_sdpa_fp32(q, k, v, is_causal=False, scale=-0.1)

        # 1. Nonzero amp_reg causes backend_op('sdpa') to decline; fallback must remain accurate
        with jt.flag_scope(amp_reg=jt.amp_flags.keep_reduce):
            out_amp = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        np.testing.assert_allclose(out_amp.float().cpu().numpy(), ref_pos.cpu().numpy(), rtol=tol, atol=tol)

        # 2. Forced _BACKEND_SDPA -> None on D=128 and negative scale must return None from encoder kernel
        with mock.patch.object(short_attention_cuda, "_BACKEND_SDPA", return_value=None):
            assert short_attention_cuda._fast_encoder_attention_cuda(q, k, v, is_causal=False) is None
            assert short_attention_cuda._fast_encoder_attention_cuda(
                q[:, :, :, :64], k[:, :, :, :64], v[:, :, :, :64], is_causal=False, scale=-0.1
            ) is None
            out_dec = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=-0.1)
        np.testing.assert_allclose(out_dec.float().cpu().numpy(), ref_neg.cpu().numpy(), rtol=tol, atol=tol)


def test_sdpa_native_and_torch_stopped_input_stop_grad_parity():
    """P1-2: Direct-exec and FastSdpaOp agree on stop_grad under both native and Torch grad-enabled modes."""
    sdpa_op = backend_op("sdpa")
    # Native Jittor stopped inputs under grad-enabled mode (direct vs pending FastSdpaOp)
    with jt.flag_scope(use_cuda=1, no_grad=0):
        q_nat = jt.randn((1, 2, 64, 64), dtype="float32").stop_grad()
        k_nat = jt.randn((1, 2, 64, 64), dtype="float32").stop_grad()
        v_nat = jt.randn((1, 2, 64, 64), dtype="float32").stop_grad()
        jt.sync_all(True)
        out_dir = sdpa_op(q_nat, k_nat, v_nat, True, False, None)
        assert out_dir is not None and out_dir.is_stop_grad()
        qp_nat = (q_nat + 0.0).stop_grad()
        assert not qp_nat.is_finished
        out_gr = sdpa_op(qp_nat, k_nat, v_nat, True, False, None)
        assert out_gr is not None and out_gr._producer_op() == "fast_sdpa"
        assert out_gr.is_stop_grad()
        np.testing.assert_allclose(out_dir.numpy(), out_gr.numpy(), rtol=0.0, atol=0.0)

    # Torch grad-enabled stopped inputs (direct vs pending FastSdpaOp)
    qt = torch.randn((1, 2, 64, 64), device="cuda", dtype=torch.float32)
    kt = torch.randn((1, 2, 64, 64), device="cuda", dtype=torch.float32)
    vt = torch.randn((1, 2, 64, 64), device="cuda", dtype=torch.float32)
    jt.sync_all(True)
    out_td = sdpa_op(qt, kt, vt, True, False, None)
    assert out_td is not None and out_td.is_finished and not out_td.requires_grad
    out_tg = sdpa_op(qt + 0.0, kt, vt, True, False, None)
    assert out_tg is not None and out_tg._producer_op() == "fast_sdpa" and not out_tg.requires_grad
    np.testing.assert_allclose(out_td.cpu().numpy(), out_tg.cpu().numpy(), rtol=0.0, atol=0.0)


def test_sdpa_huge_expanded_lk_declines_without_overflow():
    """P1-4: Zero-stride expanded Lk near INT_MAX must decline cleanly without signed overflow."""
    sdpa_op = backend_op("sdpa")
    q = torch.randn((1, 1, 64, 64), device="cuda", dtype=torch.float32)
    k1 = torch.randn((1, 1, 1, 64), device="cuda", dtype=torch.float32)
    v1 = torch.randn((1, 1, 1, 64), device="cuda", dtype=torch.float32)
    huge_lk = (1 << 31) - 1
    k_big = k1.expand(1, 1, huge_lk, 64)
    v_big = v1.expand(1, 1, huge_lk, 64)
    jt.sync_all(True)
    with torch.no_grad():
        assert sdpa_op(q, k_big, v_big, False, False, None) is None


def test_sdpa_fp16_and_decode_fast_entry_bypass_body():
    """Verify FP16 cached fast entry, decode fast entry, and single-attempt declined decode."""
    sm_eligible = _sm80_89_route_cache_eligible()

    # 1. FP16 D=128 positive fast-entry bypass
    torch.manual_seed(31)
    q16 = torch.randn((2, 8, 128, 128), device="cuda", dtype=torch.float16) * 0.2
    k16 = torch.randn((2, 8, 128, 128), device="cuda", dtype=torch.float16) * 0.2
    v16 = torch.randn((2, 8, 128, 128), device="cuda", dtype=torch.float16) * 0.2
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

    # 3. Declined decode (causal Lq=1, Lk=64) attempts _FAST_SDPA_DECODE at most once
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
    """Cached D64 GQA route must preserve 5-input fused NeoX RoPE when Q is pending NeoX RoPE."""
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
    orig_sdpa = flash_attention_cuda._BACKEND_SDPA
    orig_code = jt.code

    def _make_pending_rope_q():
        q_rot = _neox_rope_rms_or_tag_cuda(q_raw, cos, sin)
        assert not q_rot.is_finished
        assert _lookup_neox_rope_bf16_src(q_rot) is not None
        return q_rot

    with torch.no_grad():
        q_rot_cold = _make_pending_rope_q()
        cold_out = F.scaled_dot_product_attention(q_rot_cold, k, v, is_causal=True, enable_gqa=True)
    jt.sync_all(True)

    with torch.no_grad():
        _ = F.scaled_dot_product_attention(q_fin, k, v, is_causal=True, enable_gqa=True)
        _ = F.scaled_dot_product_attention(q_fin, k, v, is_causal=True, enable_gqa=True)
        if sm_eligible:
            fin_hits = []
            with mock.patch.object(
                attention, "_scaled_dot_product_attention_body",
                side_effect=AssertionError("warm finished D64 GQA must bypass body"),
            ), mock.patch.object(
                flash_attention_cuda, "_BACKEND_SDPA",
                side_effect=lambda *a, **kw: (fin_hits.append(1), orig_sdpa(*a, **kw))[1],
            ):
                _ = F.scaled_dot_product_attention(q_fin, k, v, is_causal=True, enable_gqa=True)
            assert len(fin_hits) == 1

        sdpa_hits = []
        code_input_counts = []

        def spy_code(shape, dtype, inputs, *a, **kw):
            code_input_counts.append(len(inputs))
            return orig_code(shape, dtype, inputs, *a, **kw)

        q_rot_warm = _make_pending_rope_q()
        with mock.patch.object(
            flash_attention_cuda, "_BACKEND_SDPA",
            side_effect=lambda *a, **kw: (sdpa_hits.append(1), orig_sdpa(*a, **kw))[1],
        ), mock.patch.object(jt, "code", side_effect=spy_code):
            warm_out = F.scaled_dot_product_attention(q_rot_warm, k, v, is_causal=True, enable_gqa=True)
    jt.sync_all(True)

    if sm_eligible:
        assert len(sdpa_hits) == 0, "Pending NeoX RoPE D64 GQA must peel into 5-input fused kernel"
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
    orig_sdpa = flash_attention_cuda._BACKEND_SDPA
    hits = []
    with torch.no_grad():
        out_cold = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if sm_eligible:
            with mock.patch.object(
                attention, "_scaled_dot_product_attention_body",
                side_effect=AssertionError("warm offset SDPA must bypass body"),
            ), mock.patch.object(
                flash_attention_cuda, "_BACKEND_SDPA",
                side_effect=lambda *a, **kw: (hits.append(1), orig_sdpa(*a, **kw))[1],
            ):
                out_warm = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out_warm = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ref = _ref_sdpa_fp32(q, k, v, is_causal=True)
    jt.sync_all(True)
    if sm_eligible:
        assert len(hits) == 1, f"Expected unified SDPA hit for storage offset {offset_elems}"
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
    orig_sdpa = flash_attention_cuda._BACKEND_SDPA
    hits = []
    prev = jt.flags.transpose_storage_view
    try:
        jt.flags.transpose_storage_view = tsv_flag
        with torch.no_grad():
            cold = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if sm_eligible:
                with mock.patch.object(
                    attention, "_scaled_dot_product_attention_body",
                    side_effect=AssertionError("warm transpose-metadata SDPA must bypass body"),
                ), mock.patch.object(
                    flash_attention_cuda, "_BACKEND_SDPA",
                    side_effect=lambda *a, **kw: (hits.append(1), orig_sdpa(*a, **kw))[1],
                ):
                    warm = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                warm = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        jt.sync_all(True)
        if sm_eligible:
            assert len(hits) == 1, f"Expected unified SDPA hit for transpose_storage_view={tsv_flag}"
        assert cold._has_view_provenance() == warm._has_view_provenance()
        assert (cold._base is None) == (warm._base is None)
        assert cold.is_contiguous() == warm.is_contiguous()
        if sm_eligible and tsv_flag == 1:
            assert warm.transpose(1, 2).is_contiguous()
        if sm_eligible and tsv_flag == 0:
            assert warm.is_contiguous()
        np.testing.assert_allclose(cold.float().cpu().numpy(), warm.float().cpu().numpy(), rtol=0.0, atol=0.0)
    finally:
        jt.flags.transpose_storage_view = prev


def test_sdpa_fast_route_autograd_bf16_and_fp32_preserved():
    """Exercise no-grad -> training cache separation and cached training replay gradients."""
    for dt, shape, tol in (
        (torch.bfloat16, (2, 16, 256, 128), 3e-2),
        (torch.float32, (2, 4, 64, 64), 1e-3),
    ):
        torch.manual_seed(9)
        q0 = torch.randn(shape, device="cuda", dtype=dt) * 0.1
        k0 = torch.randn(shape, device="cuda", dtype=dt) * 0.1
        v0 = torch.randn(shape, device="cuda", dtype=dt) * 0.1
        jt.sync_all(True)

        with torch.no_grad():
            _ = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True)
            _ = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True)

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
    """Synthetic mutable dtype objects must not return stale cached names."""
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

    with torch.no_grad():
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # 1. sdpa_kernel(MATH) disables flash fast entry and routes through math without _BACKEND_SDPA
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        with mock.patch.object(
            flash_attention_cuda, "_BACKEND_SDPA",
            side_effect=AssertionError("MATH policy must not hit unified SDPA launcher"),
        ), mock.patch.object(
            attention, "_scaled_dot_product_attention_body",
            wraps=attention._scaled_dot_product_attention_body,
        ) as body_spy:
            out_math = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert body_spy.call_count == 1
    assert out_math.shape == q.shape

    # 2. loader.backend_cache_token returning None bypasses fast route (falls through to body)
    loader = attention._flash_loader()
    with torch.no_grad(), mock.patch.object(loader, "backend_cache_token", return_value=None):
        with mock.patch.object(
            attention, "_scaled_dot_product_attention_body",
            wraps=attention._scaled_dot_product_attention_body,
        ) as body_spy:
            out_tok = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert body_spy.call_count == 1
    assert out_tok.shape == q.shape

    # 3. _REGISTRY_HOOKS.dispatch_context override bypasses fast route (falls through to body)
    fake_ctx = lambda *a, **kw: SimpleNamespace(backend="cpu")
    with torch.no_grad(), mock.patch.object(attention._REGISTRY_HOOKS, "dispatch_context", fake_ctx):
        with mock.patch.object(
            attention, "_scaled_dot_product_attention_body",
            wraps=attention._scaled_dot_product_attention_body,
        ) as body_spy:
            out_hook = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert body_spy.call_count == 1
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


def test_sdpa_native_stopped_nonunit_last_stride_materialization():
    """P1-1 & P2-2: Native no_grad=0 with stopped non-unit-last-stride inputs on active device."""
    sdpa_op = backend_op("sdpa")
    rng = np.random.default_rng(123)
    dev_str = f"cuda:{torch.cuda.current_device()}"
    with jt.flag_scope(no_grad=0):
        # Build (1, 2, 64, 64) then transpose last two axes so last stride != 1
        q_raw = jt.array((rng.standard_normal((1, 2, 64, 64)) * 0.2).astype(np.float32)).to(dev_str).stop_grad()
        k_raw = jt.array((rng.standard_normal((1, 2, 64, 64)) * 0.2).astype(np.float32)).to(dev_str).stop_grad()
        v_raw = jt.array((rng.standard_normal((1, 2, 64, 64)) * 0.2).astype(np.float32)).to(dev_str).stop_grad()
        q_t = q_raw.transpose(0, 1, 3, 2).stop_grad()
        k_t = k_raw.transpose(0, 1, 3, 2).stop_grad()
        v_t = v_raw.transpose(0, 1, 3, 2).stop_grad()
        jt.sync_all(True)
        assert not jt.flags.no_grad
        assert q_t.is_stop_grad() and k_t.is_stop_grad() and v_t.is_stop_grad()
        assert q_t._storage_strides()[-1] != 1, "expected non-unit last stride to exercise contiguous materialization"
        out = sdpa_op(q_t, k_t, v_t, False, False, None)
        assert out is not None
        assert out.is_stop_grad()
    qt = torch.tensor(q_t.numpy(), device=dev_str, dtype=torch.float32)
    kt = torch.tensor(k_t.numpy(), device=dev_str, dtype=torch.float32)
    vt = torch.tensor(v_t.numpy(), device=dev_str, dtype=torch.float32)
    ref = _ref_sdpa_fp32(qt, kt, vt, is_causal=False)
    np.testing.assert_allclose(out.numpy(), ref.cpu().numpy(), rtol=2e-4, atol=2e-4)


def test_sdpa_fp32_splitkv_scale_zero_and_huge_lk_guards(monkeypatch):
    """P1-1, P1-3 & P2-1: Zero-scale routes to _BACKEND_SDPA (not Split-KV); huge Lk declined everywhere."""
    from jittor.backends.cuda.kernels.nn import flash_attention_cuda as fac
    from jittor.backends.cuda.kernels.nn import short_attention_cuda as sac

    torch.manual_seed(321)
    q = torch.randn((1, 1, 32, 64), device="cuda", dtype=torch.float32) * 0.2
    k = torch.randn((1, 1, 512, 64), device="cuda", dtype=torch.float32) * 0.2
    v = torch.randn((1, 1, 512, 64), device="cuda", dtype=torch.float32) * 0.2
    jt.sync_all(True)

    # Prove scale=0.0 routes through _BACKEND_SDPA and NEVER invokes legacy Split-KV
    def _forbid_splitkv(*args, **kwargs):
        raise AssertionError("legacy FP32 Split-KV must not be invoked for scale=0.0")

    hits = []
    orig_sdpa = sac._BACKEND_SDPA

    def _spy_sdpa(*args):
        res = orig_sdpa(*args)
        hits.append(res is not None and res.is_finished)
        return res

    monkeypatch.setattr(sac, "_fp32_splitkv_header", _forbid_splitkv)
    monkeypatch.setattr(sac, "_BACKEND_SDPA", _spy_sdpa)
    with torch.no_grad():
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=0.0)
        ref = v.mean(dim=2, keepdim=True).expand_as(q)
    assert hits == [True], f"expected _BACKEND_SDPA direct-exec for scale=0.0, got {hits}"
    np.testing.assert_allclose(out.cpu().numpy(), ref.cpu().numpy(), rtol=1e-4, atol=1e-4)

    # Expanded Lk = 2^25 (FP32 accumulation cliff) & Lk = INT_MAX must be rejected across
    # backend_op("sdpa"), short_attention_cuda (FP32), and flash_attention_cuda (BF16 D=64 & D=128)
    sdpa_op = backend_op("sdpa")
    for huge_lk in ((1 << 20) + 1, 1 << 25, (1 << 31) - 1):
        k1 = torch.zeros((1, 1, 1, 64), device="cuda", dtype=torch.float32)
        v1 = torch.ones((1, 1, 1, 64), device="cuda", dtype=torch.float32)
        k_huge = k1.expand(1, 1, huge_lk, 64)
        v_huge = v1.expand(1, 1, huge_lk, 64)
        with torch.no_grad():
            assert sdpa_op(q, k_huge, v_huge, False, False, None) is None
            assert not sac._fast_encoder_attention_supports(q, k_huge, v_huge, is_causal=False)
        for d_bf in (64, 128):
            qb = torch.zeros((1, 1, 128, d_bf), device="cuda", dtype=torch.bfloat16)
            kb = torch.zeros((1, 1, 1, d_bf), device="cuda", dtype=torch.bfloat16).expand(1, 1, huge_lk, d_bf)
            vb = torch.ones((1, 1, 1, d_bf), device="cuda", dtype=torch.bfloat16).expand(1, 1, huge_lk, d_bf)
            with torch.no_grad():
                assert sdpa_op(qb, kb, vb, False, False, None) is None
                assert not fac._bf16_mma_fa2_supports(qb, kb, vb, is_causal=False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_sdpa_natural_logit_large_scale_no_log2e_overflow(dtype):
    """P1-2: Natural logits up to ~3e38 stay finite without overflowing scale*log2(e)."""
    if dtype in (torch.float16, torch.bfloat16) and not _active_cuda_supports_sm80_16f():
        pytest.skip("SM80+ required for 16-bit TensorCore SDPA")
    sdpa_op = backend_op("sdpa")
    # Q=0.125, K=0.375, D=64 -> Q.K = 3.0 -> natural score 3e38 (finite),
    # whereas 3e38 * log2(e) = 4.328e38 would overflow FP32 if multiplied before centering.
    q = torch.full((1, 1, 128, 64), 0.125, device="cuda", dtype=dtype)
    k = torch.full((1, 1, 128, 64), 0.375, device="cuda", dtype=dtype)
    v = torch.ones((1, 1, 128, 64), device="cuda", dtype=dtype)
    jt.sync_all(True)
    with torch.no_grad():
        out_dir = sdpa_op(q, k, v, False, False, 1e38)
        assert out_dir is not None and out_dir.is_finished
        out_fe = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=1e38)
    for arr in (out_dir.float().cpu().numpy(), out_fe.float().cpu().numpy()):
        assert np.all(np.isfinite(arr))
        np.testing.assert_allclose(arr, 1.0, rtol=1e-2, atol=1e-2)

    # Also verify Q=K=0.125, scale=3e38 (natural score 3e38) on both backend_op("sdpa") and public frontend
    k_eq = torch.full((1, 1, 128, 64), 0.125, device="cuda", dtype=dtype)
    jt.sync_all(True)
    with torch.no_grad():
        out_3e38 = sdpa_op(q, k_eq, v, False, False, 3e38)
        assert out_3e38 is not None and out_3e38.is_finished
        out_3e38_fe = F.scaled_dot_product_attention(q, k_eq, v, is_causal=False, scale=3e38)
    for arr2 in (out_3e38.float().cpu().numpy(), out_3e38_fe.float().cpu().numpy()):
        assert np.all(np.isfinite(arr2))
        np.testing.assert_allclose(arr2, 1.0, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("d", [64, 128])
def test_sdpa_fp32_long_lk_nonuniform_logits_tile_accumulation(d):
    """P1-3: Tile-local FP32 numerator accum preserves tiny 2^-20 tail weights across long Lk."""
    sdpa_op = backend_op("sdpa")
    lq, lk = 64, 131072
    q_np = np.zeros((1, 1, lq, d), dtype=np.float32)
    q_np[..., 0] = 1.0
    k_np = np.zeros((1, 1, lk, d), dtype=np.float32)
    k_np[:, :, 32:, 0] = np.float32(-20.0 * np.log(2.0))
    q = torch.tensor(q_np, device="cuda", dtype=torch.float32)
    k = torch.tensor(k_np, device="cuda", dtype=torch.float32)
    v = torch.ones((1, 1, lk, d), device="cuda", dtype=torch.float32)
    jt.sync_all(True)
    with torch.no_grad():
        out = sdpa_op(q, k, v, False, False, 1.0)
        assert out is not None and out.is_finished
    arr = out.cpu().numpy()
    assert np.all(np.isfinite(arr))
    np.testing.assert_allclose(arr, 1.0, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("prefix,scale", [(32, 1e38), (64, 3e38)])
def test_sdpa_negative_overflow_prefix(dtype, d, is_causal, prefix, scale):
    """An initial tile of -inf logits contributes zero mass to later finite rows."""
    if dtype in (torch.float16, torch.bfloat16) and not _active_cuda_supports_sm80_16f():
        pytest.skip("SM80+ required for 16-bit TensorCore SDPA")
    sdpa_op = backend_op("sdpa")
    shape = (1, 1, 128, d)
    q_np = np.zeros(shape, dtype=np.float32)
    q_np[..., 0] = 1.0
    if is_causal:
        # Early queries cannot see any later keys. Give those rows finite scores.
        q_np[:, :, :prefix, 0] = 0.0
    k_np = np.zeros(shape, dtype=np.float32)
    k_np[:, :, :prefix, 0] = -4.0
    q = torch.tensor(q_np, device="cuda", dtype=dtype)
    k = torch.tensor(k_np, device="cuda", dtype=dtype)
    v = torch.ones(shape, device="cuda", dtype=dtype)
    jt.sync_all(True)
    with torch.no_grad():
        out = sdpa_op(q, k, v, is_causal, False, scale)
        assert out is not None and out.is_finished
    np.testing.assert_allclose(out.float().cpu().numpy(), 1.0, rtol=1e-6, atol=1e-6)
