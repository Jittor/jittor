"""Masked updates must preserve the distinction between literals and graph inputs."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("kind", ["numpy", "list", "tensor"])
@pytest.mark.parametrize("shape", [(4,), (4, 3)])
def test_masked_literals_stay_frozen_across_writes(kind, shape):
    dst = torch.zeros(shape)
    for mask, value in (([True, False, True, False], 2.0),
                        ([False, True, False, True], 5)):
        if kind == "tensor":
            mask = torch.tensor(mask, dtype=torch.bool)
        elif kind == "numpy":
            mask = np.array(mask)
        dst[mask] = value
        assert not dst.requires_grad
        assert dst.is_leaf
        dst.cpu().numpy()  # materialize before a second in-place update
    expected = np.array([2., 5., 2., 5.]).reshape(4, -1)
    np.testing.assert_array_equal(dst.cpu().numpy().reshape(4, -1),
                                  np.repeat(expected, dst.numel() // 4, axis=1))


@pytest.mark.parametrize("chosen", [True, False])
def test_masked_scalar_tensor_keeps_its_gradient(chosen):
    dst = torch.zeros(2, 3)
    source = torch.tensor(2., requires_grad=True)
    dst[torch.tensor([chosen, False])] = source
    assert dst.requires_grad
    assert not dst.is_leaf
    dst.sum().backward()
    assert source.grad.item() == (3. if chosen else 0.)


def test_masked_literal_cuts_only_the_overwritten_edges():
    source = torch.ones(3, 2, requires_grad=True)
    target = source * 2
    target[torch.tensor([True, False, True])] = 7.
    target.sum().backward()
    np.testing.assert_array_equal(source.grad.cpu().numpy(), [[0., 0.], [2., 2.], [0., 0.]])
