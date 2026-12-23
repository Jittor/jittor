"""Integer tensors must enter scalar arithmetic in Torch's promoted dtype."""

import numpy as np
import pytest
import torch
import jittor as jt

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("operation", ["add", "sub", "mul"])
def test_integer_wrapped_float_promotes_before_arithmetic(device, operation):
    if device == "npu" and not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    before = jt.core.backend_fallback_count()
    values = np.array([0, 14, 2**24 + 1, 2**24 + 3, -(2**24 + 1)], np.int64)
    with jt.runtime.scope(use_cuda=int(device == "npu"), use_acl=int(device == "npu")), forbid_backend_fallbacks():
        x = torch.tensor(values, device=device, dtype=torch.int64)
        result = getattr(x, "__" + operation + "__")(1.5)
        expected = getattr(values.astype(np.float32), "__" + operation + "__")(np.float32(1.5))
        jt.sync_all(True)
        assert result.dtype == torch.float32 and not result.requires_grad
        assert result.device.type == device
        assert result.location() == ("device" if device == "npu" else "cpu")
        assert result.placement_backend == (2 if device == "npu" else 0)
        np.testing.assert_array_equal(result.detach().cpu().numpy(), expected)
    assert jt.core.backend_fallback_count() == before


def test_wrapped_float_respects_default_float64_on_cpu():
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with jt.runtime.scope(use_cuda=0, use_acl=0), forbid_backend_fallbacks():
            result = torch.tensor([2**24 + 1], dtype=torch.int64, device="cpu") * 1.5
            assert result.dtype == torch.float64 and not result.requires_grad
            np.testing.assert_array_equal(result.numpy(), [25165825.5])
    finally:
        torch.set_default_dtype(original)
