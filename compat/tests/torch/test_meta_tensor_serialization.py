"""Copying a meta Tensor preserves metadata and still cannot read values."""
import copy
import pickle

import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("parameter", [False, True])
@pytest.mark.parametrize("shape", [(2, 3), (), (2, 0, 3)])
def test_meta_tensor_copy_preserves_state_without_storage(dtype, parameter, shape):
    value = torch.empty(shape, device="meta", dtype=dtype, requires_grad=True)
    if parameter:
        value = torch.nn.Parameter(value)
    value.label = "retired"
    for pair in (copy.deepcopy([value, value]), pickle.loads(pickle.dumps([value, value]))):
        restored = pair[0]
        assert restored is pair[1]
        assert restored is not value and type(restored) is type(value)
        assert restored.is_meta and restored.device.type == "meta"
        assert tuple(restored.shape) == shape and restored.dtype == dtype
        assert restored.requires_grad and restored.is_leaf
        assert restored.data_ptr() == 0 and restored.stride() == value.stride()
        # Native Torch Parameter.deepcopy intentionally drops custom attributes.
        if not parameter:
            assert restored.label == "retired"
        with pytest.raises((RuntimeError, NotImplementedError, TypeError)):
            restored.cpu()
        with pytest.raises((RuntimeError, NotImplementedError, TypeError)):
            restored.numpy()
    assert value.is_meta and value.data_ptr() == 0
    assert torch.empty(1).device.type == "cpu"


@pytest.mark.parametrize("parameter", [False, True])
def test_meta_dense_permutation_preserves_strides(parameter):
    value = torch.empty((2, 3), device="meta").transpose(0, 1)
    if parameter:
        value = torch.nn.Parameter(value)
    assert value.stride() == (1, 3)
    for restored in (copy.deepcopy(value), pickle.loads(pickle.dumps(value))):
        assert type(restored) is type(value)
        assert restored.is_meta and restored.data_ptr() == 0
        assert tuple(restored.shape) == (3, 2) and restored.stride() == (1, 3)
        assert restored.requires_grad == value.requires_grad and restored.is_leaf


def test_meta_non_dense_layout_is_explicitly_refused():
    # The public expand view has genuine zero-stride metadata. Native Torch
    # supports serializing it; this frontend currently cannot reconstruct it.
    value = torch.empty((1, 3), device="meta").expand(2, 3)
    assert value.stride() == (0, 1)
    for action in (copy.deepcopy, lambda item: pickle.loads(pickle.dumps(item))):
        with pytest.raises(NotImplementedError, match="non-dense stride"):
            action(value)
    assert value.is_meta and value.data_ptr() == 0
