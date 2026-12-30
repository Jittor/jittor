"""A build without CUDA reduction kernels still honors runtime overrides."""

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.dispatch import override_kernel
from jittor.backends.cuda.kernels.nn import full_reduce_cuda as reduction


@pytest.mark.parametrize("backend", ["cpu", "*"])
def test_cpu_reduction_respects_late_registration_and_removal(backend):
    with jt.flag_scope(use_cuda=0):
        x = jt.ones((16,))
        assert x.sum().item() == 16
        calls = []

        def custom(value, divisor=None):
            calls.append(divisor)
            return jt.array(9.0)

        with override_kernel("nn.full_reduce", backend, custom):
            for reduce in (jt.sum, jt.Var.sum, jt.mean, jt.Var.mean):
                assert reduce(x).item() == 9.0
        assert calls == [None, None, 16, 16]
        assert x.sum().item() == 16
        assert jt.mean(x).item() == 1


def test_cpu_only_build_skips_accelerator_metadata(monkeypatch):
    if jt.compiler.is_cuda or jt.compiler.has_rocm or jt.compiler.has_corex:
        pytest.skip("requires a build without CUDA-style reductions")

    def unexpected(*args, **kwargs):
        raise AssertionError("entered accelerator dispatch without a kernel")

    monkeypatch.setattr(reduction, "_is_full_reduction", unexpected)
    with jt.flag_scope(use_cuda=0):
        x = jt.array(np.arange(12, dtype=np.float32).reshape(3, 4))
        assert jt.sum(x).item() == x.sum().item() == 66
        assert jt.mean(x).item() == x.mean().item() == 5.5
        np.testing.assert_array_equal(x.sum(1).numpy(), [6, 22, 38])


def test_automatic_placement_does_not_hide_late_acl_or_wildcard_candidates():
    for backend in ("acl", "*"):
        for op in ("nn.full_reduce", "nn.axis_reduce", "nn.spatial_mean"):
            def candidate(*args, **kwargs):
                raise AssertionError("the registry query must not execute a candidate")

            with override_kernel(op, backend, candidate):
                generation = reduction._dispatch.generation
                assert reduction._has_reduction_candidate(generation, True, False)
                if backend == "*":
                    assert reduction._has_reduction_candidate(generation, True, True)
            assert reduction._dispatch.generation != generation
