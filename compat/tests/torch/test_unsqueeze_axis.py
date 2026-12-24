"""Dimension alias and conflict behavior for both Torch entry points."""
import pytest
import torch


@pytest.mark.parametrize("method", [False, True])
@pytest.mark.parametrize("axis", [1, -2])
def test_unsqueeze_axis(method, axis):
    x = torch.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
    y = x.unsqueeze(axis=axis) if method else torch.unsqueeze(input=x, axis=axis)
    assert tuple(y.shape) == (2, 1, 3)
    assert y.device == x.device and y.dtype == x.dtype
    torch.testing.assert_close(y, torch.unsqueeze(x, dim=1))
    (y * 2).sum().backward()
    assert x.grad.tolist() == [[2., 2., 2.], [2., 2., 2.]]
    with pytest.raises(TypeError):
        if method:
            x.unsqueeze(dim=1, axis=axis)
        else:
            torch.unsqueeze(x, dim=1, axis=axis)
