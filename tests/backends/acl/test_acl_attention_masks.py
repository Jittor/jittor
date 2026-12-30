"""Compare ACL FlashAttention forward and backward to independent masked SDPA."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops import flashattention_op as attention


@pytest.mark.parametrize("heads,boolean", [(1, True), (4, True), (1, False), (4, False)])
def test_rank_three_training_mask(heads, boolean):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    rng = np.random.RandomState(132)
    shape = (2, 4, 32, 64)
    arrays = [rng.uniform(-0.3, 0.3, shape).astype(np.float16) for _ in range(4)]
    q, k, v, dy = [x.astype(np.float64) for x in arrays]
    mask = rng.rand(heads, 32, 32) > 0.4
    mask[..., 0] = True
    if not boolean:
        mask = np.where(mask, 0, -4).astype(np.float16)
    scores = q @ k.swapaxes(-1, -2) / 8
    scores = np.where(mask, scores, -np.inf) if boolean else scores + mask
    prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    dp = dy @ v.swapaxes(-1, -2)
    ds = prob * (dp - (prob * dp).sum(axis=-1, keepdims=True)) / 8
    expected = [prob @ v, ds @ k, ds.swapaxes(-1, -2) @ q, prob.swapaxes(-1, -2) @ dy]

    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        if not attention.kernel_available("FlashAttention"):
            pytest.skip("FlashAttentionScore required")
        tensors = [jt.array(x).start_grad() for x in arrays[:3]]
        out = attention.scaled_dot_product_attention_acl(
            *tensors, attn_mask=jt.array(mask).stop_grad())
        assert out is not None
        assert attention.scaled_dot_product_attention_acl.backend_name == "acl_flash_attention_score_v2"
        grads = jt.grad((out * jt.array(arrays[3])).sum(), tensors)
        for actual, ref in zip([out, *grads], expected):
            np.testing.assert_allclose(actual.float32().numpy(), ref, rtol=0.02, atol=0.002)

def test_fp32_rank_three_additive_mask_preserves_precision_against_fp64():
    """P1-3: FP32 additive masks on FP16 Q/K/V must preserve 4096 vs 4097 without FP16 rounding collapse."""
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    # Zero QK scores + equal key groups with values 0 and 1 + FP32 offsets 4096.0 and 4097.0
    # Exact FP64 attention output is sigmoid(1) = 1 / (1 + exp(-1)) ~= 0.73105858 (NOT 0.5000!).
    q_np = np.zeros((1, 2, 4, 32), dtype=np.float16)
    k_np = np.zeros((1, 2, 4, 32), dtype=np.float16)
    v_np = np.zeros((1, 2, 4, 32), dtype=np.float16)
    v_np[:, :, 2:, :] = 1.0
    mask_np = np.empty((2, 4, 4), dtype=np.float32)
    mask_np[:, :, :2] = 4096.0
    mask_np[:, :, 2:] = 4097.0
    expected = float(1.0 / (1.0 + np.exp(-1.0)))  # 0.7310585786...

    with jt.runtime.scope(use_cuda=1):
        q = jt.array(q_np).start_grad()
        k = jt.array(k_np).start_grad()
        v = jt.array(v_np).start_grad()
        m = jt.array(mask_np).stop_grad()
        # ACL fast path must decline mixed-precision FP32 additive mask on FP16 Q/K/V
        assert attention.scaled_dot_product_attention_acl(q, k, v, attn_mask=m) is None
        # Public SDPA must compute the accurate FP32-bias result (~0.7311, not 0.5)
        out = jt.nn.scaled_dot_product_attention(q, k, v, attn_mask=m)
        np.testing.assert_allclose(out.float32().numpy(), np.full((1, 2, 4, 32), expected), rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("boolean", [True, False])
def test_fully_masked_rows_broadcast_gqa_and_inference(boolean):
    """P2-2: Cover fully-masked rows (zero output & finite zero grad), [H,1,S] broadcast, GQA, and inference."""
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    rng = np.random.RandomState(2027)
    # GQA: 4 query heads, 2 KV heads, [H, 1, S] broadcast + row 0 fully masked!
    q_np = rng.uniform(-0.3, 0.3, (2, 4, 16, 64)).astype(np.float16)
    k_np = rng.uniform(-0.3, 0.3, (2, 2, 16, 64)).astype(np.float16)
    v_np = rng.uniform(-0.3, 0.3, (2, 2, 16, 64)).astype(np.float16)
    dy_np = rng.uniform(-0.3, 0.3, (2, 4, 16, 64)).astype(np.float16)

    # Mask with row 0 completely masked out, rows 1..15 partially visible
    mask_bool = rng.rand(4, 16, 16) > 0.35
    mask_bool[:, 1:, 0] = True
    mask_bool[:, 0, :] = False  # fully masked row!
    mask_arr = mask_bool if boolean else np.where(mask_bool, 0.0, -np.inf).astype(np.float16)

    # Independent FP64 reference (repeating KV for GQA)
    q64 = q_np.astype(np.float64)
    k64 = np.repeat(k_np.astype(np.float64), 2, axis=1)
    v64 = np.repeat(v_np.astype(np.float64), 2, axis=1)
    dy64 = dy_np.astype(np.float64)
    scores = q64 @ k64.swapaxes(-1, -2) / 8.0
    scores = np.where(mask_bool[None], scores, -np.inf) if boolean else scores + mask_arr.astype(np.float64)[None]
    live = np.any(np.isfinite(scores), axis=-1, keepdims=True)
    safe_scores = np.where(live, scores, 0.0)
    prob = np.exp(safe_scores - safe_scores.max(axis=-1, keepdims=True))
    prob = np.where(live, prob / prob.sum(axis=-1, keepdims=True), 0.0)
    ref_out = prob @ v64
    dp = dy64 @ v64.swapaxes(-1, -2)
    ds = prob * (dp - (prob * dp).sum(axis=-1, keepdims=True)) / 8.0
    ref_dq = ds @ k64

    with jt.runtime.scope(use_cuda=1):
        # 1) Training with fully-masked row & GQA
        q = jt.array(q_np).start_grad()
        k = jt.array(k_np).start_grad()
        v = jt.array(v_np).start_grad()
        out = jt.nn.scaled_dot_product_attention(q, k, v, attn_mask=jt.array(mask_arr).stop_grad(), enable_gqa=True)
        out_np = out.float32().numpy()
        assert np.isfinite(out_np).all()
        np.testing.assert_allclose(out_np[:, :, 0, :], 0.0, atol=1e-4)
        np.testing.assert_allclose(out_np, ref_out, rtol=0.02, atol=0.005)
        dq, dk, dv = jt.grad((out * jt.array(dy_np)).sum(), [q, k, v])
        for g in (dq, dk, dv):
            assert np.isfinite(g.float32().numpy()).all()
        np.testing.assert_allclose(dq.float32().numpy()[:, :, 0, :], 0.0, atol=1e-4)
        np.testing.assert_allclose(dq.float32().numpy(), ref_dq, rtol=0.03, atol=0.005)

        # 2) Broadcast [H, 1, S] mask in inference (no_grad) with GQA
        bmask_bool = rng.rand(4, 1, 16) > 0.3
        bmask_bool[:, :, 0] = True
        bmask_arr = bmask_bool if boolean else np.where(bmask_bool, 0.0, -3.0).astype(np.float16)
        bscores = q64 @ k64.swapaxes(-1, -2) / 8.0
        bscores = np.where(bmask_bool[None], bscores, -np.inf) if boolean else bscores + bmask_arr.astype(np.float64)[None]
        bprob = np.exp(bscores - bscores.max(axis=-1, keepdims=True))
        bprob /= bprob.sum(axis=-1, keepdims=True)
        bref_out = bprob @ v64
        with jt.no_grad():
            bout = jt.nn.scaled_dot_product_attention(
                jt.array(q_np), jt.array(k_np), jt.array(v_np),
                attn_mask=jt.array(bmask_arr), enable_gqa=True,
            )
            np.testing.assert_allclose(bout.float32().numpy(), bref_out, rtol=0.02, atol=0.005)
