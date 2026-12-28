"""Uniform binary64 uses the ACL counter stream and all 53 significant bits."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture
def device():
    capability.require_accelerator("acl")
    with jt.flag_scope(use_acl=1, use_cuda=1), forbid_backend_fallbacks():
        index = jt.core.current_device()
        saved = jt.core.rng_state("acl", index)
        try:
            yield index
        finally:
            jt.core.set_rng_state("acl", saved, index)


def _uniform(shape):
    x = jt.random(shape, dtype="float64")
    x.sync()
    assert x.location() == "device"
    assert str(x.dtype) == "float64"
    values = x.numpy().copy()
    assert values.dtype == np.float64
    return values


def test_acl_uniform64_precision_and_distribution(device):
    jt.core.rng_manual_seed("acl", 31337, device)
    values = _uniform((32771,))
    assert np.all((values >= 0) & (values < 1))
    units = np.ldexp(values, 53)
    np.testing.assert_array_equal(units, np.floor(units))
    low_bits = units.astype(np.uint64) & 1
    assert np.any(low_bits)
    assert 0.48 < low_bits[values >= 0.5].mean() < 0.52
    # Independent integer reference for the first five counters of seed 31337.
    np.testing.assert_array_equal(units[:5], [
        7470688119894032, 2644452218246493, 6652226648130776,
        8438384309553642, 5587711431990743,
    ])
    assert abs(values.mean() - 0.5) < 0.02
    assert abs(values.var() - 1 / 12) < 0.01


def test_acl_uniform64_reserves_and_replays_exactly(device):
    jt.core.rng_manual_seed("acl", 20260910, device)
    before = jt.core.rng_state("acl", device)
    whole = _uniform((4099,))
    after = jt.core.rng_state("acl", device)
    assert before != after
    jt.core.set_rng_state("acl", before, device)
    parts = np.concatenate([_uniform((4, 2, 3)).ravel(), _uniform((4075,))])
    np.testing.assert_array_equal(parts, whole)
    assert jt.core.rng_state("acl", device) == after
    jt.core.set_rng_state("acl", before, device)
    jt.core.ops.random((4099,), "float32", "uniform").sync()
    assert jt.core.rng_state("acl", device) == after
    jt.core.rng_manual_seed("acl", 20260911, device)
    assert not np.array_equal(_uniform((4099,)), whole)
    jt.core.rng_manual_seed("acl", 20260910 + (1 << 40), device)
    assert not np.array_equal(_uniform((4099,)), whole)
