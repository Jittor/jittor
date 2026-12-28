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
