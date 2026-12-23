"""Module meta conversion preserves metadata until explicit materialization."""
import numpy as np
import pytest

import jittor as jt
import torch


@pytest.mark.parametrize("target_device", ["meta", "meta:0", torch.device("meta", 0)])
def test_module_meta_dtype_preserves_parameter_buffer_and_gradient_metadata(target_device):
    with jt.flag_scope(use_cuda=0):
        module = torch.nn.Linear(2, 2, bias=False)
        module.register_buffer("scale", torch.tensor([2., 3.]))
        module.register_buffer("ids", torch.tensor([1, 2], dtype=torch.int64))
        module.register_buffer("temporary", torch.ones(2), persistent=False)
        module.weight._torch_grad = torch.ones_like(module.weight)
        module.to(target_device)
        module.to(dtype=torch.float64)
        for value in (module.weight, module.scale, module.ids, module.temporary,
                      module.weight._torch_grad):
            assert value.is_meta and value.device.type == "meta"
        assert module.weight.requires_grad
        assert tuple(module.weight.shape) == (2, 2)
        assert tuple(module.scale.shape) == (2,)
        assert module.weight.dtype == module.scale.dtype == torch.float64
        assert module.weight._torch_grad.dtype == torch.float64
        assert module.temporary.dtype == torch.float64
        assert module.ids.dtype == torch.int64
        # Metadata-only placeholder contents cannot establish restored values.


def test_module_to_cpu_rejects_meta_without_saved_values():
    with jt.flag_scope(use_cuda=0):
        module = torch.nn.Linear(2, 2, bias=False).to("meta")
        with pytest.raises(NotImplementedError, match="meta tensor"):
            module.to("cpu")
        assert module.weight.is_meta


def test_module_to_empty_explicitly_materializes_meta():
    with jt.flag_scope(use_cuda=0):
        module = torch.nn.Linear(2, 2, bias=False)
        module.register_buffer("scale", torch.ones(2))
        module.to("meta").to_empty(device="cpu")
        for value in (module.weight, module.scale):
            assert not value.is_meta and value.device.type == "cpu"


def test_torch_parent_converts_native_child_without_native_to_meta():
    with jt.flag_scope(use_cuda=0):
        parent = torch.nn.Module()
        parent.native_child = jt.Module()
        parent.native_child.weight = jt.array([[1., 2.], [3., 4.]])
        original = parent.native_child.weight
        parent.to("meta")
        assert parent.native_child.weight is original and original._is_meta
        value = parent.native_child.weight
        assert getattr(value, "_jittor_torch_meta", False)
        assert tuple(value.shape) == (2, 2)
        assert not value.is_stop_grad()
        with pytest.raises(NotImplementedError, match="meta tensor"):
            parent.to("cpu")
        parent.to_empty(device="cpu")
        assert not getattr(parent.native_child.weight, "_jittor_torch_meta", False)
        assert parent.native_child.weight is original and not original._is_meta
        assert not original.is_stop_grad()
        parent.native_child.weight.sync()
        assert parent.native_child.weight.location() == "cpu"


def test_module_assign_restores_saved_values_after_meta_offload():
    with jt.flag_scope(use_cuda=0):
        module = torch.nn.Linear(2, 2, bias=False)
        module.weight.data = torch.tensor([[1., 2.], [3., 4.]])
        module.register_buffer("scale", torch.tensor([5., 6.]))
        saved = {key: value.detach().clone() for key, value in module.state_dict().items()}
        module.to("meta")
        assert module.weight.is_meta and module.scale.is_meta
        module.load_state_dict(saved, assign=True)
        module.to("cpu")
        assert not module.weight.is_meta and not module.scale.is_meta
        assert module.weight.requires_grad
        for key, value in module.state_dict().items():
            np.testing.assert_array_equal(value.numpy(), saved[key].numpy())
