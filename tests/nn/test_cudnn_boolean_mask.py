"""cuDNN bias construction should never read a boolean mask on the host."""

from unittest.mock import patch

import numpy as np
import pytest
import jittor as jt
from jittor._runtime import step_capture
from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as sdpa


@pytest.fixture(autouse=True)
def clean_bias():
    sdpa._MASK_TERMS.clear()
    yield
    sdpa._MASK_TERMS.clear()


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_boolean_bias_handles_empty_rows_without_a_host_predicate(causal, replace, training):
    data = np.array([[False, True, True], [False, False, False], [True, False, True]])
    mask = jt.array(data)
    with patch.object(jt.Var, "item", side_effect=AssertionError("host read")), \
            patch.object(step_capture, "guarded_predicate", side_effect=AssertionError("guard")):
        bias, live = sdpa._mask_terms(
            mask, (1, 2, 3, 32), (1, 2, 3, 32), "float16", causal,
            check_absorbed=training, replace_infinity=replace)
    allowed = np.tril(data) if causal else data
    alive = allowed.any(axis=-1, keepdims=True)
    ref = np.where(data | ~alive, 0.0, -1e9 if replace else -np.inf)
    np.testing.assert_array_equal(live.numpy(), alive[None, None])
    np.testing.assert_array_equal(bias.numpy(), ref[None, None])


@pytest.mark.parametrize("data,training", [
    ([-1e16, -1e16], True),
    ([-1e12, -np.inf], False),
])
def test_additive_masks_still_decline_unsafe_offsets(data, training):
    mask = jt.array(np.array(data, dtype="float32"))
    bias, live = sdpa._mask_terms(
        mask, (1, 2, 1, 32), (1, 2, 2, 32), "float16",
        check_absorbed=training, replace_infinity=True)
    assert bias is None and live is None


def test_a_broadcast_key_mask_keeps_per_query_causality():
    mask = jt.array(np.array([False, True, False, True]))
    bias, live = sdpa._mask_terms(mask, (2, 3, 4, 32), (2, 3, 4, 32), "bfloat16", True)
    assert tuple(bias.shape) == (1, 1, 4, 4)
    np.testing.assert_array_equal(live.numpy().reshape(-1), [False, True, True, True])

def test_boolean_mask_extreme_finite_logits_never_let_masked_key_win(monkeypatch):
    """P1-5: With D=64 and Q=K=16384 (score ~2.147e9 > 1e9), masked keys must contribute zero output & grad."""
    # 1) When replace_infinity=True (io_bias=False), _cudnn_fused_attention must decline extreme logits
    monkeypatch.setattr(sdpa, "_library", lambda: object())
    monkeypatch.setattr(sdpa, "_backward_capture_alignment", lambda lib: 1)
    monkeypatch.setattr(sdpa, "_bias_uses_io_dtype", lambda lib: False)
    monkeypatch.setattr(sdpa, "_supported", lambda *a, **kw: True)
    monkeypatch.setattr(sdpa, "_guard_training_determinism", lambda: None)

    q_big = jt.full((1, 1, 1, 64), 16384.0, dtype="bfloat16")
    k_big = jt.zeros((1, 1, 2, 64), dtype="bfloat16")
    k_big[0, 0, 1, :] = 16384.0  # masked key with dot product ~2.147e9
    v_big = jt.zeros((1, 1, 2, 64), dtype="bfloat16")
    v_big[0, 0, 0, :] = 1.0      # valid key value
    v_big[0, 0, 1, :] = 100.0    # masked key value
    mask = jt.array(np.array([[[[True, False]]]], dtype=bool))
    assert sdpa._cudnn_fused_attention(q_big, k_big, v_big, attn_mask=mask) is None

    # 2) End-to-end scaled_dot_product_attention (both forward and backward) must strictly exclude masked key
    monkeypatch.undo()
    q = jt.full((1, 1, 1, 64), 16384.0, dtype="bfloat16").start_grad()
    k = jt.array(k_big.float32().numpy()).cast("bfloat16").start_grad()
    v = jt.array(v_big.float32().numpy()).cast("bfloat16").start_grad()
    out = jt.nn.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    np.testing.assert_allclose(out.float32().numpy(), np.ones((1, 1, 1, 64), dtype=np.float32), atol=1e-2)
    dq, dk, dv = jt.grad(out.sum(), [q, k, v])
    assert np.isfinite(dq.float32().numpy()).all()
    assert np.isfinite(dk.float32().numpy()).all()
    assert np.isfinite(dv.float32().numpy()).all()
    np.testing.assert_allclose(dk.float32().numpy()[0, 0, 1, :], 0.0, atol=0.0)
    np.testing.assert_allclose(dv.float32().numpy()[0, 0, 1, :], 0.0, atol=0.0)


def test_additive_neg_inf_mask_extreme_finite_logits_never_let_masked_key_win(monkeypatch):
    """R2-P1-2: Additive [0, -inf] mask with D=64, Q=K=16384 must decline replace_infinity=True and exclude masked key."""
    monkeypatch.setattr(sdpa, "_library", lambda: object())
    monkeypatch.setattr(sdpa, "_backward_capture_alignment", lambda lib: 1)
    monkeypatch.setattr(sdpa, "_bias_uses_io_dtype", lambda lib: False)
    monkeypatch.setattr(sdpa, "_supported", lambda *a, **kw: True)
    monkeypatch.setattr(sdpa, "_guard_training_determinism", lambda: None)

    q_big = jt.full((1, 1, 1, 64), 16384.0, dtype="bfloat16")
    k_big = jt.zeros((1, 1, 2, 64), dtype="bfloat16")
    k_big[0, 0, 1, :] = 16384.0
    v_big = jt.zeros((1, 1, 2, 64), dtype="bfloat16")
    v_big[0, 0, 0, :] = 1.0
    v_big[0, 0, 1, :] = 100.0
    add_mask = jt.array(np.array([[[[0.0, -np.inf]]]], dtype=np.float32)).stop_grad()
    assert sdpa._cudnn_fused_attention(q_big, k_big, v_big, attn_mask=add_mask) is None

    # End-to-end scaled_dot_product_attention (forward + backward) strictly excludes masked key
    monkeypatch.undo()
    q = jt.full((1, 1, 1, 64), 16384.0, dtype="bfloat16").start_grad()
    k = jt.array(k_big.float32().numpy()).cast("bfloat16").start_grad()
    v = jt.array(v_big.float32().numpy()).cast("bfloat16").start_grad()
    out = jt.nn.scaled_dot_product_attention(q, k, v, attn_mask=add_mask)
    np.testing.assert_allclose(out.float32().numpy(), np.ones((1, 1, 1, 64), dtype=np.float32), atol=1e-2)
    dq, dk, dv = jt.grad(out.sum(), [q, k, v])
    assert np.isfinite(dq.float32().numpy()).all()
    assert np.isfinite(dk.float32().numpy()).all()
    assert np.isfinite(dv.float32().numpy()).all()
    np.testing.assert_allclose(dk.float32().numpy()[0, 0, 1, :], 0.0, atol=0.0)
    np.testing.assert_allclose(dv.float32().numpy()[0, 0, 1, :], 0.0, atol=0.0)
