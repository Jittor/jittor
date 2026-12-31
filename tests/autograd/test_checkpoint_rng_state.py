"""Activation replay observes exactly the draws preceding its RNG snapshot."""

import numpy as np
import pytest

import jittor as jt


@pytest.fixture(autouse=True)
def preserve_cpu_rng():
    previous = jt.core.rng_state("cpu")
    with jt.flag_scope(use_cuda=0, lazy_execution=1):
        try:
            yield
        finally:
            jt.core.set_rng_state("cpu", previous)


def test_snapshot_and_unchanged_restore_do_not_flush_unrelated_work():
    jt.core.rng_state("cpu")
    value = jt.ones((12,)) * 7
    assert not value.is_finished
    state = jt.core._checkpoint_cpu_rng_state()
    assert not value.is_finished
    jt.core._set_checkpoint_cpu_rng_state(state)
    assert not value.is_finished
    np.testing.assert_array_equal(value.numpy(), np.full(12, 7))


def test_draw_boundaries_are_shared_with_public_cpu_generator():
    start = jt.core.rng_state("cpu")
    first = jt.rand((23,))
    after_first = jt.core._checkpoint_cpu_rng_state()
    assert after_first == jt.core.rng_state("cpu") != start
    second = jt.rand((23,))
    jt.core._set_checkpoint_cpu_rng_state(start)
    np.testing.assert_array_equal(first.numpy(), jt.rand((23,)).numpy())
    assert jt.core.rng_state("cpu") == after_first
    np.testing.assert_array_equal(second.numpy(), jt.rand((23,)).numpy())


def test_malformed_restore_cannot_change_the_stream():
    state = jt.core._checkpoint_cpu_rng_state()
    with pytest.raises((ValueError, RuntimeError)):
        jt.core._set_checkpoint_cpu_rng_state("malformed")
    assert jt.core.rng_state("cpu") == state
