"""Changing NPU KV positions must be checked before each captured write."""
import numpy as np
import pytest
import torch

import jittor as jt
from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.npu
@pytest.mark.parametrize("dtype,bad", [(torch.int32, -5), (torch.int64, 2**32)])
def test_captured_acl_store_checks_staged_positions(dtype, bad):
    require_accelerator("acl")
    with jt.flag_scope(use_cuda=1), torch.no_grad(), forbid_backend_fallbacks():
        expected = np.zeros((2, 4, 3), dtype=np.float32)
        cache = torch.tensor(expected.copy(), device="npu")
        cache.sync()
        assert cache.placement_backend == 2 and cache.location() == "device"

        def store(index, values):
            cache[:, index, :] = values
            return values.sum()

        step = jt.capture_step(store, record=False)
        try:
            for iteration, raw in enumerate(([-1, 0], [1, -2], [0, 1], [2, -4]), 1):
                values = torch.full((2, 2, 3), float(iteration), device="npu")
                step(torch.tensor(raw, dtype=dtype, device="npu"), values)
                expected[:, raw, :] = iteration
                np.testing.assert_array_equal(cache.clone().cpu().numpy(), expected)
            assert step.refused is None and step.stats["replayed"] > 0
            values = torch.full((2, 2, 3), 90., device="npu")
            with pytest.raises(IndexError, match="Index out of range"):
                step(torch.tensor(np.array([1, bad], dtype=np.int64),
                                  dtype=dtype, device="npu"), values)
            np.testing.assert_array_equal(cache.clone().cpu().numpy(), expected)
            step(torch.tensor([0, 3], dtype=dtype, device="npu"), values)
            expected[:, [0, 3], :] = 90.
            np.testing.assert_array_equal(cache.clone().cpu().numpy(), expected)
        finally:
            step.invalidate()
