"""Basic indexed updates on a connected tensor retain the old and new edges."""

import pytest
import torch


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rank_matched_update_with_cloned_readers(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    x = torch.arange(6, dtype=torch.float32, device=device).reshape(1, 2, 3)
    x.requires_grad_(True)
    y = x * 2
    old = y[..., 1, :2].clone()
    sub = y[..., :2, :2].clone()
    y[..., 1, :2] = old + (old.unsqueeze(-1) * sub).sum(-2)
    assert y.tolist() == [[[0., 2., 4.], [54., 84., 10.]]]
    y.sum().backward()
    assert x.grad.tolist() == [[[14., 14., 2.], [22., 46., 2.]]]
    with pytest.raises(RuntimeError, match="leaf"):
        x[..., 0, :2] = old
