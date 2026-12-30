"""Contraction order, adjoints and output handling on the Torch frontend."""

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("axes", [
    ((1, 2), (0, 1)),
    ((-2, -1), (-2, -1)),
    ((2, 1), (0, 1)),
    ((1, 2), (2, 1)),
])
def test_repeated_extents_do_not_hide_axis_order(device, axes):
    # Both contracted axes have length three. Sorting them would pass any
    # shape-only check but change both the result and the weighted gradients.
    ia, ib = axes
    left = np.arange(18, dtype=np.float32).reshape(2, 3, 3) - 7
    right = np.arange(45, dtype=np.float32).reshape(5, 3, 3) - 19
    weight = np.arange(10, dtype=np.float32).reshape(2, 5) - 3
    a = torch.tensor(np.moveaxis(left, (1, 2), ia).copy(), device=device, requires_grad=True)
    b = torch.tensor(np.moveaxis(right, (1, 2), ib).copy(), device=device, requires_grad=True)
    actual = torch.tensordot(a, b, dims=axes)
    (actual * torch.tensor(weight, device=device)).sum().backward()

    np.testing.assert_array_equal(actual.detach().cpu().numpy(), np.einsum("mij,nij->mn", left, right))
    da = np.einsum("mn,nij->mij", weight, right)
    db = np.einsum("mn,mij->nij", weight, left)
    np.testing.assert_array_equal(a.grad.cpu().numpy(), np.moveaxis(da, (1, 2), ia))
    np.testing.assert_array_equal(b.grad.cpu().numpy(), np.moveaxis(db, (1, 2), ib))


def test_complete_contraction_preserves_scalar_shape_and_out_identity():
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    x = torch.tensor(values)
    expected = float(np.sum(values * values))
    for dims in (2, ((-2, -1), (0, 1))):
        actual = torch.tensordot(x, x, dims=dims)
        assert tuple(actual.shape) == ()
        assert actual.item() == expected
        out = torch.empty((), dtype=x.dtype)
        assert torch.tensordot(x, x, dims=dims, out=out) is out
        assert out.item() == expected
