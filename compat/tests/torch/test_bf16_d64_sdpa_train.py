"""Torch-mode warm-route & compile regression for native BF16 D=64 SDPA training (P2-1 / P2-3)."""

import gc
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import jittor as jt
from _helpers.capability import require_accelerator
from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as cudnn_attn
from jittor.compat.torch.installers.nn import attention as torch_attn
from jittor.compat import diagnostics


@pytest.fixture
def isolated_d64_route_env(monkeypatch):
    require_accelerator("cuda")
    monkeypatch.setattr(torch_attn, "_ROUTES", {})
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
    prior_stats = diagnostics.sdpa_flash_stats(torch_attn.jt)
    prior_fused = torch_attn._NATIVE_LAST_FUSED[0]
    prior_grouped = torch_attn._NATIVE_LAST_GROUPED[0]
    prior_miss = torch_attn._LAST_MISS[0]
    diagnostics.set_sdpa_flash_stats(
        {"hits": 0, "misses": {}, "casts": {}, "backend": None}, owner=torch_attn.jt
    )
    try:
        with jt.flag_scope(use_cuda=1, amp_reg=0):
            yield
    finally:
        torch_attn._NATIVE_LAST_FUSED[0] = prior_fused
        torch_attn._NATIVE_LAST_GROUPED[0] = prior_grouped
        torch_attn._LAST_MISS[0] = prior_miss
        diagnostics.set_sdpa_flash_stats(prior_stats, owner=torch_attn.jt)
        gc.collect()


def test_torch_warm_verified_route_hits_fast_d64(monkeypatch, isolated_d64_route_env):
    if not cudnn_attn._fa2_sm80_available():
        pytest.skip("Requires CUDA SM80+")
    monkeypatch.setattr(cudnn_attn, "_library", lambda: None)
    monkeypatch.setitem(cudnn_attn._state, "library", None)

    seen_fast_d64 = {"count": 0}
    orig_grad = cudnn_attn._CudnnAttention.grad

    def _spy_grad(self, grad_out):
        if getattr(self, "_bwd_fast_d64", None) is not None:
            seen_fast_d64["count"] += 1
        return orig_grad(self, grad_out)

    monkeypatch.setattr(cudnn_attn._CudnnAttention, "grad", _spy_grad)

    q0 = torch.randn((4, 512, 16, 64), device="cuda", dtype=torch.bfloat16)
    k0 = torch.randn((4, 512, 16, 64), device="cuda", dtype=torch.bfloat16)
    v0 = torch.randn((4, 512, 16, 64), device="cuda", dtype=torch.bfloat16)
    q = k = v = y = None
    orig_det = jt.core.backend_deterministic_algorithms_enabled()
    try:
        for _ in range(4):
            q = q0.detach().requires_grad_(True)
            k = k0.detach().requires_grad_(True)
            v = v0.detach().requires_grad_(True)
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            )
            y.sum().backward()
            jt.sync_all(True)
            assert np.isfinite(q.grad.float().cpu().numpy()).all()
        assert any(
            v_entry[2] is cudnn_attn._cudnn_fused_attention_auto
            for v_entry in torch_attn._ROUTES.values()
        ), f"Expected warm direct cuDNN/native route in _ROUTES, got {torch_attn._ROUTES!r}"
        warm_hits = seen_fast_d64["count"]
        assert warm_hits >= 2, (
            f"Expected warm steps to hit _bwd_fast_d64, got {warm_hits}"
        )
        # Turning deterministic mode on after the warm route is cached must bypass fast_d64.
        jt.core.backend_set_deterministic_algorithms(True)
        q = q0.detach().requires_grad_(True)
        k = k0.detach().requires_grad_(True)
        v = v0.detach().requires_grad_(True)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        y.sum().backward()
        jt.sync_all(True)
        assert seen_fast_d64["count"] == warm_hits
        assert np.isfinite(q.grad.float().cpu().numpy()).all()
    finally:
        jt.core.backend_set_deterministic_algorithms(orig_det)
        del q0, k0, v0, q, k, v, y
        jt.gc()
