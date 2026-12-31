"""Wrapped complex numbers follow the operand and default precision."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("operand", ["int64", "float32", "float64", "complex64"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_real_tensor_and_complex_number(precision, operand, rank, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if device == "cuda" and hasattr(torch, "accelerator"):
        if torch.accelerator.current_accelerator().type != device:
            pytest.skip("requires physical CUDA")
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(getattr(torch, precision))
        wide = operand == "float64" or (operand == "int64" and precision == "float64")
        expected = torch.complex128 if wide else torch.complex64
        values = [2**24 + 1, -2] if rank else 3
        x = torch.tensor(values, dtype=getattr(torch, operand), device=device)
        dtype = np.complex128 if wide else np.complex64
        want = np.asarray(values, dtype=dtype) + dtype(0.1j)
        assert torch.result_type(x, 0.1j) == expected
        assert torch.result_type(0.1j, x) == expected
        for result in (torch.add(x, 0.1j), x + 0.1j, 0.1j + x, x.sub(-0.1j)):
            assert result.device == x.device and result.dtype == expected
            assert result.shape == x.shape and not result.requires_grad
            np.testing.assert_array_equal(result.cpu().numpy(), want)
    finally:
        torch.set_default_dtype(original)
