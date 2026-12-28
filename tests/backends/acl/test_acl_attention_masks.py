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
