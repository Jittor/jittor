"""Regression tests for torch.tensor() copy-constructing from existing tensors."""

import numpy as np
import pytest
import torch

from _helpers.capability import require_accelerator


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_tensor_copy_constructs_multi_element_and_empty_tensors(device):
    if device == "cuda":
        require_accelerator("cuda")

    src = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    src.requires_grad_(True)
    copied = torch.tensor(src)
    assert tuple(copied.shape) == (2, 3)
    assert copied.dtype == torch.float32
    assert copied.device.type == device
    assert copied.requires_grad is False
    assert copied.grad_fn is None
    np.testing.assert_array_equal(copied.cpu().numpy(), src.detach().cpu().numpy())

    # Copy must be independent storage.
    copied[0, 0] = 99.0
    assert float(src[0, 0].detach().cpu().item()) == 0.0

    # Integer, boolean, empty, dtype-cast, and requires_grad=True variants.
    int_src = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=device)
    int_copy = torch.tensor(int_src)
    assert tuple(int_copy.shape) == (2, 2)
    assert int_copy.dtype == torch.int32
    np.testing.assert_array_equal(int_copy.cpu().numpy(), [[1, 2], [3, 4]])

    cast_copy = torch.tensor(int_src, dtype=torch.float32, requires_grad=True)
    assert cast_copy.dtype == torch.float32
    assert cast_copy.requires_grad is True
    assert cast_copy.is_leaf is True

    bool_src = torch.tensor([[True, False], [False, True]], device=device)
    bool_copy = torch.tensor(bool_src)
    assert bool_copy.dtype == torch.bool
    np.testing.assert_array_equal(bool_copy.cpu().numpy(), [[True, False], [False, True]])

    empty_src = torch.empty((0, 3), dtype=torch.float32, device=device)
    empty_copy = torch.tensor(empty_src)
    assert tuple(empty_copy.shape) == (0, 3)
    assert empty_copy.dtype == torch.float32

    # Non-contiguous view copy-construction.
    transposed = src.detach().t()
    t_copy = torch.tensor(transposed)
    assert tuple(t_copy.shape) == (3, 2)
    np.testing.assert_array_equal(t_copy.cpu().numpy(), transposed.cpu().numpy())


def test_tensor_still_rejects_nested_multi_element_tensors():
    with pytest.raises(ValueError, match="only one element tensors"):
        torch.tensor([torch.tensor([1.0, 2.0])])
    with pytest.raises(ValueError, match="only one element tensors"):
        torch.tensor([torch.empty((0,), dtype=torch.float32)])
    with pytest.raises(TypeError, match="only integer tensors of a single element"):
        torch.tensor([torch.tensor([1, 2], dtype=torch.int64)])
    with pytest.raises(TypeError, match="only integer tensors of a single element"):
        torch.tensor([torch.tensor([True, False])])
