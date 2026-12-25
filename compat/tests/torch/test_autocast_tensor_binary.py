"""Torch autocast elementwise fast path and promotion boundaries."""

import pytest
import torch
import jittor as jt


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_autocast_preserves_arithmetic_and_reduction_flags(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    x = torch.tensor([1.125, 2.5], device=device, requires_grad=True)
    y = torch.tensor([3.0, 4.0], device=device)
    saved = jt.flags.amp_reg
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        active = jt.flags.amp_reg
        for code, expected in enumerate(([4.125, 6.5], [4.125, 6.5], [-1.875, -1.5],
                                         [1.875, 1.5], [3.375, 10.], [3.375, 10.])):
            z = jt.core._autocast_tensor_binary(x, y, code)
            assert z.dtype == torch.float32
            assert z.tolist() == expected
            assert jt.flags.amp_reg == active
        assert jt.core._autocast_tensor_binary(x, y.to(torch.bfloat16), 0) is None
        assert jt.core._autocast_tensor_binary(x, 1., 4) is None
        assert jt.core._autocast_tensor_binary(x, y[0], 0) is None
        with jt.flag_scope(amp_reg=active | 4):
            assert jt.core._autocast_tensor_binary(x, y, 4).dtype == jt.core._fast_binary(x, y, 4).dtype
            assert jt.flags.amp_reg == active | 4
        out = ((x + y) * y - x).sum()
    assert jt.flags.amp_reg == saved
    out.backward()
    assert x.grad.tolist() == [2., 3.]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_scalar_product_preserves_fp32_coefficient(dtype):
    x = torch.tensor([1.25, -3.75, 0.1], device="cuda", dtype=dtype, requires_grad=True)
    scale = 1.0 / 0.95
    with torch.autocast(device_type="cuda", dtype=dtype):
        saved = jt.flags.amp_reg
        y = jt.core._cuda_half_scalar_product(x, scale)
        assert y.dtype == dtype
        assert jt.flags.amp_reg == saved
        expected = (x.float() * scale).to(dtype)
    assert y.tolist() == expected.tolist()
    y.float().sum().backward()
    assert x.grad.tolist() == torch.full_like(x, scale).tolist()
