"""torch.Size reaches the native view entry without changing view semantics."""

import numpy as np
import pytest
import torch
import jittor as jt

from _rng_init_support import _array


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("shape", [torch.Size([2, 3]), torch.Size([3, -1])])
def test_size_shape_reaches_native_view(device, shape):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    source = torch.arange(6, dtype=torch.float32, device=device)
    result = jt.core._fast_view(source, (shape,))
    assert result is not None, "torch.Size was rejected by the native view entry"
    expected_shape = (3, 2) if -1 in shape else tuple(shape)
    np.testing.assert_array_equal(_array(result), np.arange(6).reshape(expected_shape))
    result.add_(2)
    np.testing.assert_array_equal(_array(source), np.arange(6) + 2)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_size_view_preserves_gradients_and_shape_errors(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    source = torch.arange(6, dtype=torch.float32, device=device).requires_grad_()
    result = source.view(torch.Size([2, 3]))
    (result * result).sum().backward()
    np.testing.assert_array_equal(_array(source.grad), 2 * np.arange(6))
    with pytest.raises(RuntimeError):
        source.view(torch.Size([4, 2]))


def test_custom_tuple_iterator_keeps_fallback_contract():
    class Shape(tuple):
        def __iter__(self):
            return iter((3, 2))

    source = torch.arange(6, dtype=torch.float32)
    shape = Shape((2, 3))
    assert jt.core._fast_view(source, (shape,)) is None
    assert tuple(source.view(shape).shape) == (3, 2)


def test_size_fastpath_indexing_slicing_arithmetic_and_validation():
    s = torch.Size((2, 3, 4, 5))
    assert torch.Size(s) is s
    assert s[0] == 2 and type(s[0]) is int
    assert s[-1] == 5 and type(s[-1]) is int
    sliced = s[1:3]
    assert type(sliced) is torch.Size and sliced == (3, 4)
    assert s.numel() == 120

    # bool and numpy integer elements must still normalize to plain int.
    from_bool = torch.Size((True, False, np.int64(7)))
    assert from_bool == (1, 0, 7)
    assert all(type(d) is int for d in from_bool)

    # Size + Size, Size + tuple, tuple + Size, and multiplication.
    added_same = s[:2] + s[2:]
    assert type(added_same) is torch.Size and added_same == s
    added_tuple = torch.Size((2,)) + (np.int64(3),)
    assert type(added_tuple) is torch.Size and added_tuple == (2, 3)
    assert all(type(d) is int for d in added_tuple)
    radded = (1,) + torch.Size((4,))
    assert type(radded) is torch.Size and radded == (1, 4)
    mul = torch.Size((2, 3)) * 2
    assert type(mul) is torch.Size and mul == (2, 3, 2, 3)
    rmul = 2 * torch.Size((2, 3))
    assert type(rmul) is torch.Size and rmul == (2, 3, 2, 3)

    # Invalid element in tuple addition must still raise TypeError.
    with pytest.raises(TypeError):
        _ = torch.Size((2,)) + ("bad",)
