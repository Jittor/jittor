"""Native Torch alias identities and annotation consumption, without device compute."""
from typing import List, Tuple, Union, get_args, get_origin, get_type_hints
import torch
from torch.types import _device, _dtype, _size


def test_device_and_dtype_alias_identity():
    assert _device is torch.device
    assert _dtype is torch.dtype
    assert isinstance(torch.device("cpu"), _device)
    assert isinstance(torch.float32, _dtype)


def test_size_union_preserves_real_size_list_and_tuple_types():
    assert get_origin(_size) in (Union, __import__("types").UnionType)
    args = get_args(_size)
    assert torch.Size in args
    assert len(args) == 3
    assert any(get_origin(x) is list and get_args(x) == (int,) for x in args)
    assert any(get_origin(x) is tuple and get_args(x) == (int, Ellipsis) for x in args)


def test_private_aliases_stay_out_of_native_public_star_exports():
    assert not {"_device", "_dtype", "_size"}.intersection(torch.types.__all__)


def test_real_annotation_resolution_uses_owned_classes():
    class Metadata:
        device: _device
        dtype: _dtype
        shape: _size
    hints = get_type_hints(Metadata)
    assert hints == {"device": torch.device, "dtype": torch.dtype, "shape": _size}


def test_parameterized_size_union_is_not_a_runtime_validator():
    import pytest
    with pytest.raises(TypeError):
        isinstance(object(), _size)


def test_actual_tensor_device_dtype_match_exported_aliases():
    value = torch.tensor([[1, 2]], device="cpu")
    assert isinstance(value.device, _device)
    assert isinstance(value.dtype, _dtype)
    assert tuple(value.shape) == (1, 2)


def test_real_size_constructor_remains_available():
    size = torch.Size([1, 2])
    assert isinstance(size, torch.Size)
    assert size.numel() == 2
