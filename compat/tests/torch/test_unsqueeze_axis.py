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


def test_unsqueeze_duplicate_arguments():
    x = torch.tensor([1., 2.])
    with pytest.raises(TypeError):
        x.unsqueeze(1, axis=0)
    with pytest.raises(TypeError):
        torch.unsqueeze(x, 1, axis=0)
    with pytest.raises(TypeError):
        torch.unsqueeze(x, input=x, axis=0)


@pytest.mark.parametrize("method", [False, True])
def test_axis_preserves_noncontiguous_view(method):
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    x = base.transpose(0, 1)
    assert not x.is_contiguous()
    y = x.unsqueeze(axis=-2) if method else torch.unsqueeze(x, axis=-2)
    assert tuple(y.shape) == (4, 1, 3)
    assert y.stride() == x.unsqueeze(1).stride()
    assert y.data_ptr() == x.data_ptr()
    y[1, 0, 2] = -7.
    assert x[1, 2].item() == base[2, 1].item() == -7.
