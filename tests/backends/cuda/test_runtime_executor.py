"""Runtime-owned executor access from Python-generated CUDA code."""

from _helpers import capability as _test_capability

import numpy as np
import pytest


def test_unique_generated_cuda_uses_runtime_executor_allocator():
    import jittor as jt

    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    data = np.array([4, 1, 4, 2, 1, 3], dtype=np.int32)
    reference, inverse, counts = np.unique(data, return_inverse=True, return_counts=True)
    with jt.flag_scope(use_cuda=1):
        values, actual_inverse, actual_counts = jt.unique(
            jt.array(data), return_inverse=True, return_counts=True
        )
        values.sync()
        assert values.device_id == 0
        assert values.location() == "device"
        np.testing.assert_array_equal(values.numpy(), reference)
        np.testing.assert_array_equal(actual_inverse.numpy(), inverse)
        np.testing.assert_array_equal(actual_counts.numpy(), counts)


def test_scatter_add_on_deferred_dynamic_shape_cuda():
    import jittor as jt

    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    with jt.flag_scope(use_cuda=1, lazy_execution=1):
        mask = jt.array([1, 0, 1, 1, 0, 1], dtype="bool")
        dyn_idx = jt.where(mask)[0]
        assert any(s < 0 for s in dyn_idx.uncertain_shape)
        counts = dyn_idx * 0
        indices = jt.array([0, 2, 1, 2, 3, 0], dtype="int32")
        ones = jt.ones((6,), dtype=counts.dtype)
        # Out-of-place and in-place scatter_add onto a deferred dynamic-shape target
        out = jt.scatter(counts, 0, indices, ones, reduce="add")
        jt.scatter_(counts, 0, indices, ones, reduce="add")
        expected = np.array([2, 1, 2, 1], dtype=np.int32)
        np.testing.assert_array_equal(out.numpy(), expected)
        np.testing.assert_array_equal(counts.numpy(), expected)
