"""Check transpose-convolution admission against a single simulated SoC."""
import pytest
import torch
import jittor as jt
from jittor.backends.acl.kernels import _soc, neural


@pytest.mark.parametrize("soc,dtype,allowed,expected", [
    ("Ascend310P3", torch.float32, False, False),
    ("Ascend310P3", torch.float32, True, True),
    ("Ascend310P3", torch.float16, False, True),
    ("Ascend310P3", torch.float16, True, True),
    ("Ascend310P3", torch.bfloat16, True, False),
    ("Ascend910B3", torch.float32, False, True),
    ("Ascend910B3", torch.bfloat16, False, True),
    ("unknown", torch.float16, True, False),
])
def test_frontend_dtype_obeys_transpose_convolution_precision_guard(monkeypatch, soc, dtype, allowed, expected):
    # Both neural.soc_name and the cube/BF16 queries read the same cache.
    monkeypatch.setattr(_soc, "_soc_name_cache", soc)
    monkeypatch.setattr(neural, 'allow_reduced_precision', lambda: allowed)
    with jt.runtime.scope(use_cuda=0, use_acl=0), torch.no_grad():
        source = torch.ones((1, 2, 3, 4), dtype=dtype)
        weight = torch.ones((2, 3, 2, 2), dtype=dtype)
        assert str(source.dtype).startswith('torch.')
        assert neural.conv_transpose2d_supported(
            source, weight, None, (2, 2), (0, 0), (0, 0), (1, 1), 1) is expected
