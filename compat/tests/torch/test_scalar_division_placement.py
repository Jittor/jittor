"""Regression tests for scalar division preserving operand tensor placement."""

import math

import pytest
import torch
import torch.nn as nn

from _device_assertions import ACCELERATORS, require_physical_device, require_residency


@pytest.fixture(params=ACCELERATORS)
def physical_accelerator(request):
    return require_physical_device(request.param)


class _CpuIndexInsideModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, x):
        # Mirrors WavLM's compute_bias(): CPU arange arithmetic inside a
        # module forward whose ambient placement is an accelerator.
        pos = torch.arange(8, dtype=torch.long)
        scaled = torch.log(pos.float().clamp(min=1.0) / 4) / math.log(8.0 / 4.0)
        return self.proj(x) + scaled.to(x.device).mean()


def test_cpu_tensor_float_truediv_inside_module(physical_accelerator):
    device = physical_accelerator
    base = _CpuIndexInsideModule()
    mod = (base.cuda() if device == "cuda" else base.to(device)).eval()
    x = torch.randn(2, 4, device=device, dtype=torch.float32)
    out = mod(x)
    require_residency(out, device)
    assert out.shape == (2, 4)
    assert torch.isfinite(out).all()


def test_cpu_tensor_float_truediv_while_accelerator_active(physical_accelerator):
    active = torch.ones(1, device=physical_accelerator)
    require_residency(active, physical_accelerator)
    t = torch.arange(1, 5, dtype=torch.float32, device="cpu")
    y = t / 2.5
    require_residency(y, "cpu")
    assert torch.allclose(y, torch.tensor([0.4, 0.8, 1.2, 1.6], dtype=torch.float32))
