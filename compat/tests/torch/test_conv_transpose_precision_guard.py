"""Torch dtype spellings must obey the 310P FP32 cube opt-in guard."""
import pytest
import torch
import jittor as jt
from jittor.backends.acl.kernels import _soc, neural


@pytest.mark.parametrize('dtype,allowed,expected', [
    (torch.float32, False, False), (torch.float32, True, True),
    (torch.float16, False, True), (torch.float16, True, True),
])
def test_frontend_dtype_obeys_transpose_convolution_precision_guard(monkeypatch, dtype, allowed, expected):
    # The route reads the imported alias. The FP32 cube capability reads
    # its own module global, which must describe the same emulated SoC.
    monkeypatch.setattr(_soc, 'soc_name', lambda: 'Ascend310P3')
    monkeypatch.setattr(neural, 'soc_name', _soc.soc_name)
    assert not _soc.supports_fp32_cube()
    monkeypatch.setattr(neural, 'allow_reduced_precision', lambda: allowed)
    with jt.runtime.scope(use_cuda=0, use_acl=0), torch.no_grad():
        source = torch.ones((1, 2, 3, 4), dtype=dtype)
        weight = torch.ones((2, 3, 2, 2), dtype=dtype)
        assert str(source.dtype).startswith('torch.')
        assert neural.conv_transpose2d_supported(
            source, weight, None, (2, 2), (0, 0), (0, 0), (1, 1), 1) is expected


def test_fp32_cube_dtype_guard_does_not_require_reduced_precision_on_910b(monkeypatch):
    monkeypatch.setattr(_soc, 'soc_name', lambda: 'Ascend910B3')
    monkeypatch.setattr(neural, 'soc_name', _soc.soc_name)
    monkeypatch.setattr(neural, 'allow_reduced_precision', lambda: False)
    assert _soc.supports_fp32_cube()
    with jt.runtime.scope(use_cuda=0, use_acl=0), torch.no_grad():
        source = torch.ones((1, 2, 3, 4), dtype=torch.float32)
        weight = torch.ones((2, 3, 2, 2), dtype=torch.float32)
        assert neural.conv_transpose2d_supported(
            source, weight, None, (2, 2), (0, 0), (0, 0), (1, 1), 1)
