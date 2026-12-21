"""Genuine storage-free meta semantics across frontend, module, and conversion APIs."""
import numpy as np
import pytest
import torch


def test_explicit_real_placement_restores_nested_meta_scope():
    with torch.device("meta"):
        assert torch.ones(2).is_meta
        assert torch.ones(2, device="cpu").tolist() == [1.0, 1.0]
        with pytest.raises((RuntimeError, ValueError)):
            torch.empty(2, device="unsupported_test_device")
        assert torch.ones(2).is_meta
    assert torch.ones(2).device.type == "cpu"


def test_meta_conversion_keeps_numpy_shape_and_dtype_without_storage():
    source = np.arange(30.0, dtype=np.float64).reshape(5, 6)[:, ::2]
    meta = torch.tensor(source, device="meta")
    assert tuple(meta.shape) == (5, 3)
    assert meta.dtype == torch.float64
    assert meta.is_meta and meta.data_ptr() == 0
    np.testing.assert_array_equal(source, np.arange(30.0).reshape(5, 6)[:, ::2])


def test_real_module_dtype_conversion_preserves_parameter_leaf_and_identity():
    module = torch.nn.Linear(3, 2, bias=False, dtype=torch.float32)
    weight = module.weight
    with torch.no_grad():
        weight.fill_(3)
    module.to(dtype=torch.float64)
    assert module.weight is weight and module.weight.is_leaf
    assert module.weight.requires_grad and module.weight.dtype == torch.float64
    torch.testing.assert_close(
        module.weight, torch.full((2, 3), 3.0, dtype=torch.float64), rtol=0, atol=0
    )


def test_meta_parameter_materialization_replaces_holder_not_missing_storage():
    with torch.device("meta"):
        module = torch.nn.Linear(3, 2, bias=False)
    old = module.weight
    module.to_empty(device="cpu")
    assert module.weight is not old and old.is_meta
    assert module.weight.device.type == "cpu" and module.weight.is_leaf
    with torch.no_grad():
        module.weight.fill_(2)
    torch.testing.assert_close(
        module(torch.ones(1, 3)), torch.full((1, 2), 6.0), rtol=0, atol=0
    )


def test_tensor_to_meta_string_uses_normalized_device_semantics():
    real = torch.ones((2, 3), dtype=torch.float64)
    meta = real.to("meta")
    assert meta.is_meta and meta.dtype == real.dtype and tuple(meta.shape) == (2, 3)
    assert meta.data_ptr() == 0
    assert real.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    with pytest.raises((RuntimeError, NotImplementedError)):
        meta.to("cpu")


def test_module_to_meta_replaces_parameters_and_rejects_copy_back():
    module = torch.nn.Linear(3, 2, bias=True, dtype=torch.float32)
    old_weight = module.weight
    module.to("meta")
    assert module.weight is not old_weight
    assert module.weight.is_meta and module.bias.is_meta
    assert module.weight.data_ptr() == 0 and module.bias.data_ptr() == 0
    assert not old_weight.is_meta
    with pytest.raises((RuntimeError, NotImplementedError)):
        module.to("cpu")


def test_linear_construction_on_explicit_meta_and_reset_hook():
    layer = torch.nn.Linear(3, 2, device="meta", dtype=torch.float32)
    assert layer.weight.is_meta and layer.bias.is_meta
    assert layer.weight.data_ptr() == 0 and layer.bias.data_ptr() == 0
    assert tuple(layer.weight.shape) == (2, 3)
    assert set(dict(layer.named_parameters())) == {"weight", "bias"}


def test_meta_views_arithmetic_and_binary_device_checks():
    value = torch.empty((2, 3), device="meta", dtype=torch.float32)
    for result in (value.detach(), value.reshape(3, 2), value + value, value * 2.0):
        assert result.is_meta and result.device.type == "meta"
        assert result.numel() == 6 and result.dtype == torch.float32
        assert result.data_ptr() == 0
    # Real 0-d CPU scalar mixes with meta; non-scalar real tensor is rejected.
    scalar_mixed = value + torch.tensor(3.0)
    assert scalar_mixed.is_meta and scalar_mixed.data_ptr() == 0
    with pytest.raises(RuntimeError, match="expected device meta"):
        _ = value + torch.ones((2, 3), device="cpu")
    with pytest.raises(RuntimeError, match="expected device meta"):
        _ = torch.ones((2, 3), device="cpu") + value


def test_pretrained_embedding_retains_real_storage_dtype_and_freeze():
    weight = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    module = torch.nn.Embedding.from_pretrained(weight, freeze=False)
    assert module.weight.dtype == torch.float64
    assert module.weight.data_ptr() == weight.data_ptr()
    assert module.weight.requires_grad
    with torch.no_grad():
        weight[1, 2] = 91
    assert module(torch.tensor([1]))[0, 2].item() == 91
    with torch.no_grad():
        module.weight[2, 0] = -7
    assert weight[2, 0].item() == -7
    frozen = torch.nn.Embedding.from_pretrained(weight, freeze=True)
    assert not frozen.weight.requires_grad
    assert frozen.weight.data_ptr() == weight.data_ptr()


def test_embedding_in_explicit_meta_scope_stays_storage_free():
    with torch.device("meta"):
        module = torch.nn.Embedding(4, 3, dtype=torch.float64)
    assert module.weight.device.type == "meta"
    assert module.weight.dtype == torch.float64
    assert module.weight.data_ptr() == 0
    assert tuple(module.weight.shape) == (4, 3)
    with pytest.raises((RuntimeError, TypeError, NotImplementedError)):
        module.weight.cpu()


def test_module_to_meta_then_load_state_dict_assign_cpu_and_cuda():
    devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    for dev in devices:
        src = torch.nn.Sequential(
            torch.nn.Linear(4, 3),
            torch.nn.BatchNorm1d(3),
        ).to(dev)
        src.eval()
        inputs = torch.randn(2, 4, device=dev)
        with torch.no_grad():
            expected = src(inputs)
        state = src.state_dict()
        checkpoint_ptrs = {key: val.data_ptr() for key, val in state.items()}
        assert all(ptr != 0 for ptr in checkpoint_ptrs.values())

        target = torch.nn.Sequential(
            torch.nn.Linear(4, 3),
            torch.nn.BatchNorm1d(3),
        )
        target[0].bias.requires_grad_(False)
        target.to("meta")
        assert target[0].weight.is_meta and target[0].weight.data_ptr() == 0
        assert target[0].weight.is_leaf and target[0].weight.grad_fn is None
        assert target[0].weight.requires_grad
        assert target[0].bias.is_meta and not target[0].bias.requires_grad
        assert target[1].running_mean.is_meta and target[1].running_mean.data_ptr() == 0

        target.load_state_dict(state, assign=True)
        target.eval()
        assert not target[0].weight.is_meta and target[0].weight.device.type == dev
        assert target[0].weight.data_ptr() == checkpoint_ptrs["0.weight"]
        assert target[0].weight.requires_grad
        assert not target[0].bias.is_meta and target[0].bias.device.type == dev
        assert target[0].bias.data_ptr() == checkpoint_ptrs["0.bias"]
        assert not target[0].bias.requires_grad
        assert not target[1].running_mean.is_meta
        assert target[1].running_mean.device.type == dev
        assert target[1].running_mean.data_ptr() == checkpoint_ptrs["1.running_mean"]
        assert target[1].running_var.data_ptr() == checkpoint_ptrs["1.running_var"]
        with torch.no_grad():
            actual = target(inputs)
        assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
