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


def test_unsqueeze_axis_positional_and_input_conflicts():
    x = torch.zeros(2, 3)
    with pytest.raises(TypeError, match="dim more than once"):
        x.unsqueeze(1, axis=0)
    with pytest.raises(TypeError, match="dim more than once"):
        torch.unsqueeze(x, 1, axis=0)
    with pytest.raises(TypeError, match="input more than once"):
        torch.unsqueeze(x, input=x, axis=0)
    with pytest.raises(TypeError, match="input more than once"):
        x.unsqueeze(input=x, axis=0)


@pytest.mark.parametrize("method", [False, True])
def test_unsqueeze_axis_noncontiguous_shares_storage(method):
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    nc = base.transpose(0, 1)[:, ::2]
    assert not nc.is_contiguous()
    y = nc.unsqueeze(axis=1) if method else torch.unsqueeze(nc, axis=1)
    ref = nc.unsqueeze(1)
    assert tuple(y.shape) == tuple(ref.shape) == (4, 1, 2)
    assert tuple(y.stride()) == tuple(ref.stride())
    torch.testing.assert_close(y, ref)
    assert y.untyped_storage().data_ptr() == nc.untyped_storage().data_ptr()
    y.add_(100.0)
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(y.squeeze(1), nc)
    assert float(base[0, 0].item()) == 100.0
    assert float(base[2, 3].item()) == 111.0
