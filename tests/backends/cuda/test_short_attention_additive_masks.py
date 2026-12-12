"""Finite additive mask extremes stay finite through short attention softmax."""

from _helpers import capability
import numpy as np
import pytest
import jittor as jt


@pytest.mark.skipif(
    not capability.check_accelerator("cuda", backend=jt).enabled,
    reason="no usable CUDA in this build",
)
@pytest.mark.parametrize(
    "lq,lk,kernel_name",
    [
        (4, 4, "forward_short_ilp4"),
        (17, 32, "forward_short_tile"),
    ],
)
@pytest.mark.parametrize("layout", ["contiguous", "sequence_major_view"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "mask_kind", ["negative_max", "positive_max", "negative_inf", "mixed", "ordinary"]
)
def test_short_attention_preserves_additive_mask_semantics(
    lq, lk, kernel_name, layout, causal, mask_kind
):
    from jittor.backends.cuda.kernels.nn import fused_attention_f32_cuda as kernel

    rng = np.random.RandomState(317)
    q = rng.randn(1, 2, lq, 64).astype("float32")
    k, v = [rng.randn(1, 2, lk, 64).astype("float32") for _ in range(2)]
    mask = rng.normal(0, 0.2, (1, 1, lq, lk)).astype("float32")
    maximum = np.finfo(np.float32).max
    if mask_kind == "negative_max":
        mask.fill(-maximum)
    elif mask_kind == "positive_max":
        mask.fill(maximum)
    elif mask_kind == "negative_inf":
        mask.fill(-np.inf)
    elif mask_kind == "mixed":
        mask[0, 0, 0, :] = -maximum
        mask[0, 0, 1, :3] = [maximum, -maximum, -np.inf]
        mask[0, 0, 2, :] = -np.inf
        mask[0, 0, 3, :] = maximum
    originals = [a.copy() for a in (q, k, v, mask)]
    scores = q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2) / np.sqrt(64)
    if causal:
        scores = np.where(np.triu(np.ones((lq, lk), bool), 1), -np.inf, scores)
    scores = scores + mask
    top = scores.max(-1, keepdims=True)
    weights = np.exp(scores - np.where(np.isneginf(top), 0, top))
    total = weights.sum(-1, keepdims=True)
    probability = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
    expected = probability @ v.astype(np.float64)

    assert kernel_name in kernel._short_forward_kernel(64, lq, lk, causal, 2)[0]
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), jt.no_grad():
        if layout == "contiguous":
            inputs = [jt.array(a).stop_grad() for a in (q, k, v)]
        else:
            inputs = [
                jt.array(np.ascontiguousarray(a.transpose(0, 2, 1, 3)))
                .stop_grad()
                .transpose(0, 2, 1, 3)
                for a in (q, k, v)
            ]
        tensor_mask = jt.array(mask).stop_grad()
        result = kernel._fused_attention_f32(*inputs, attn_mask=tensor_mask, is_causal=causal)
        assert result is not None
        result.sync()
        assert result.location() == "device"
        assert result.device_id >= 0
        np.testing.assert_allclose(result.numpy(), expected, rtol=1e-4, atol=1e-5)
        for actual, original in zip([*inputs, tensor_mask], originals):
            np.testing.assert_array_equal(actual.numpy(), original)
        for actual, original in zip((q, k, v, mask), originals):
            np.testing.assert_array_equal(actual, original)
    assert jt.core.backend_fallback_count() == before
