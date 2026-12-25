"""CPU Tier-0 must decode binary16 subnormals exactly in every load path."""

import numpy as np
import pytest

import jittor as jt


def _run_cpu(tier, values, op):
    # Give auto a distinct JIT key so a cached Tier-1 kernel cannot bypass Tier-0.
    options = {"test_fp16_subnormals": 1} if tier == "auto" else {}
    with jt.flag_scope(use_cuda=0, jit_tier=tier, compile_options=options):
        x = jt.array(values)
        x.sync()
        before = jt.core._jit_tier_stats()
        result = op(x).numpy()
        after = jt.core._jit_tier_stats()
        # Count both standalone and fused executions, excluding input creation.
        if tier in ("0", "auto"):
            assert sum(after[1:3]) > sum(before[1:3]), (before, after)
        else:
            assert after[1:3] == before[1:3], (before, after)
        return result


@pytest.mark.parametrize("tier", ["0", "1", "auto"])
def test_cpu_fp16_to_fp32_all_bits(tier):
    values = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
    expected = values.astype(np.float32)
    actual = _run_cpu(tier, values, lambda x: x.float32())

    assert actual.dtype == np.float32
    # Compare both signed zeros and infinities bitwise. NaN payloads may differ.
    nan = np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(actual), nan)
    np.testing.assert_array_equal(actual.view(np.uint32)[~nan], expected.view(np.uint32)[~nan])


@pytest.mark.parametrize("tier", ["0", "1", "auto"])
@pytest.mark.parametrize(
    "op, reference",
    [
        pytest.param(jt.abs, np.abs, id="abs"),
        pytest.param(lambda x: -x, np.negative, id="negative"),
        pytest.param(lambda x: x + x, lambda x: x + x, id="add"),
        pytest.param(lambda x: x.sum(dim=0), lambda x: x.sum(axis=0), id="sum"),
    ],
)
def test_cpu_fp16_subnormal_ops(tier, op, reference):
    positive = np.arange(1, 1024, dtype=np.uint16).view(np.float16)
    # Reverse the negative row so all but the middle column have nonzero sums.
    values = np.stack((positive, -positive[::-1]))
    np.testing.assert_array_equal(_run_cpu(tier, values, op), reference(values))
