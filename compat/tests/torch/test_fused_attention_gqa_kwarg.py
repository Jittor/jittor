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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("causal", [False, True])
def test_cached_fp32_gqa_with_changing_inputs(causal):
    """Repeat the same dispatch shape with fresh inputs on each call."""
    import numpy as np
    from jittor._runtime.fallback import forbid_backend_fallbacks
    from _device_assertions import require_residency

    rng = np.random.default_rng(42)
    with torch.no_grad(), forbid_backend_fallbacks():
        for _ in range(3):
            q, k, v = [rng.normal(size=(1, heads, 16, 8)).astype(np.float32)
                       for heads in (4, 2, 2)]
            inputs = [torch.tensor(x, device="cuda") for x in (q, k, v)]
            out = F.scaled_dot_product_attention(*inputs, is_causal=causal, enable_gqa=True)
            require_residency(out, "cuda")

            # Independent reference avoids exercising the cached route twice.
            scores = q @ np.repeat(k, 2, axis=1).swapaxes(-1, -2) / math.sqrt(8)
            if causal:
                scores = np.where(np.tri(16, dtype=bool), scores, -np.inf)
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            expected = (weights / weights.sum(axis=-1, keepdims=True)) @ np.repeat(v, 2, axis=1)
            np.testing.assert_allclose(out.cpu().numpy(), expected, atol=1e-5, rtol=1e-5)
