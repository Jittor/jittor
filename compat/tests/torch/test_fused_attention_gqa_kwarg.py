"""Regression tests for FP32 CUDA GQA scaled_dot_product_attention forwarding."""

import math
import pytest
import torch
import torch.nn.functional as F


def _ref_sdpa_gqa(q, k, v, is_causal=False):
    reps = q.shape[1] // k.shape[1]
    k_rep = k.repeat_interleave(reps, dim=1)
    v_rep = v.repeat_interleave(reps, dim=1)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if is_causal:
        seq = q.shape[-2]
        mask = torch.triu(torch.ones((seq, seq), dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), v_rep)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp32_sdpa_enable_gqa_kwarg_no_duplicate_error():
    """Passing enable_gqa=True in FP32 must not fail with duplicate kwarg TypeError."""
    torch.manual_seed(0)
    q = torch.randn(1, 16, 64, 64, device="cuda", dtype=torch.float32)
    k = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)
    v = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)

    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    ref = _ref_sdpa_gqa(q, k, v, is_causal=True)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)
