"""The common dtype is chosen before applying the add/sub scale."""
import pytest
import torch


@pytest.mark.parametrize("device", ["cpu", "cuda", "npu"])
@pytest.mark.parametrize("op,sign", [("add", 1), ("sub", -1)])
@pytest.mark.parametrize("integral", [False, True])
def test_mixed_tensor_alpha_does_not_wrap_narrow_operand(op, sign, integral, device):
    if device != "cpu":
        backend = getattr(torch, device, None)
        if backend is None or not backend.is_available():
            pytest.skip(f"requires {device}")
        if hasattr(torch, "accelerator") and torch.accelerator.current_accelerator().type != device:
            pytest.skip(f"requires active {device}")
    dtype = torch.int32 if integral else torch.float32
    start = 3 if integral else 1.25
    left = torch.tensor([[start], [start + 1]], dtype=dtype, device=device)
    right = torch.tensor([120, -120], dtype=torch.int8, device=device)
    want = [[v + sign * 240, v - sign * 240] for v in (start, start + 1)]
    out = torch.zeros((2, 2), dtype=dtype, device=device)
    for result in (getattr(torch, op)(left, right, alpha=2),
                   getattr(left, op)(right, alpha=2),
                   getattr(torch, op)(left, right, alpha=2, out=out)):
        assert result.device == left.device and result.dtype == dtype
        assert result.tolist() == want
    assert out.tolist() == want
    assert left.tolist() == [[start], [start + 1]]
    assert right.tolist() == [120, -120]
