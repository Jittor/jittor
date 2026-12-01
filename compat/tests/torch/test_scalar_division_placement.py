"""Regression tests for scalar division preserving operand tensor placement."""

import math
import pytest
import torch
import torch.nn as nn


class _CpuIndexInsideCudaModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, x):
        # Mirrors WavLM's compute_bias(): CPU arange arithmetic inside a CUDA
        # module forward whose ambient placement is CUDA.
        pos = torch.arange(8, dtype=torch.long)
        scaled = torch.log(pos.float().clamp(min=1.0) / 4) / math.log(8.0 / 4.0)
        return self.proj(x) + scaled.to(x.device).mean()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cpu_tensor_float_truediv_inside_cuda_module():
    mod = _CpuIndexInsideCudaModule().cuda().eval()
    x = torch.randn(2, 4, device="cuda", dtype=torch.float32)
    out = mod(x)
    assert out.device.type == "cuda"
    assert out.shape == (2, 4)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cpu_tensor_float_truediv_while_cuda_active():
    # Ensure CUDA is initialized and active while dividing a CPU tensor by a Python float.
    _ = torch.ones(1, device="cuda")
    t = torch.arange(1, 5, dtype=torch.float32, device="cpu")
    y = t / 2.5
    assert y.device.type == "cpu"
    assert torch.allclose(y, torch.tensor([0.4, 0.8, 1.2, 1.6], dtype=torch.float32))
