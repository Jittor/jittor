"""Real Module transfers to metadata-only storage, matched against Native Torch."""
import pytest
import torch


@pytest.mark.parametrize("spelling", ["str", "device", "kw_str", "kw_device", "tensor"])
def test_module_to_meta_moves_registered_values_and_gradients(spelling):
    layer = torch.nn.Linear(3, 2)
    layer.weight.grad = torch.ones_like(layer.weight)
    layer.register_buffer("counter", torch.tensor(7, dtype=torch.int64))
    layer.register_buffer("floating", torch.ones(3))
    original = layer.weight
    old_grad = original.grad
    if spelling == "str":
        result = layer.to("meta", dtype=torch.float64)
    elif spelling == "device":
        result = layer.to(torch.device("meta"), dtype=torch.float64)
    elif spelling == "kw_str":
        result = layer.to(device="meta", dtype=torch.float64)
    elif spelling == "kw_device":
        result = layer.to(device=torch.device("meta"), dtype=torch.float64)
    else:
        result = layer.to(torch.empty((), device="meta", dtype=torch.float64))
    assert result is layer and layer.weight is not original
    assert not original.is_meta and original.dtype == torch.float32
    assert not old_grad.is_meta and original.grad is old_grad
    for value in (layer.weight, layer.bias, layer.floating, layer.weight.grad):
        assert value.is_meta and value.device.type == "meta"
        assert value.dtype == torch.float64 and value.data_ptr() == 0
    assert layer.counter.is_meta and layer.counter.dtype == torch.int64
    assert layer.weight.requires_grad and layer.weight.is_leaf
    assert tuple(layer.weight.shape) == (2, 3)
    with pytest.raises((RuntimeError, NotImplementedError)):
        layer.weight.cpu()


@pytest.mark.parametrize("shape", [(), (2, 3), (2, 0, 3)])
def test_module_to_meta_shapes_and_state_dict(shape):
    layer = torch.nn.Module()
    layer.register_parameter("weight", torch.nn.Parameter(torch.ones(shape)))
    layer.register_buffer("buffer", torch.ones(shape), persistent=False)
    layer.to("meta")
    assert tuple(layer.weight.shape) == shape and tuple(layer.buffer.shape) == shape
    assert layer.weight.is_meta and layer.buffer.is_meta
    assert set(layer.state_dict()) == {"weight"}
    assert layer.weight.data_ptr() == layer.buffer.data_ptr() == 0


@pytest.mark.parametrize("view", ["transpose", "slice"])
def test_module_to_meta_layout_preserves_dense_views_and_compacts_strided_slices(view):
    layer = torch.nn.Module()
    value = torch.ones(4, 3).t() if view == "transpose" else torch.ones(4, 3)[::2]
    layer.register_buffer("buffer", value)
    expected = value.stride() if view == "transpose" else (3, 1)
    layer.to("meta")
    assert layer.buffer.is_meta and layer.buffer.stride() == expected
    assert tuple(layer.buffer.shape) == tuple(value.shape)
    assert layer.buffer.data_ptr() == 0 and not value.is_meta


@pytest.mark.parametrize("spelling", ["str", "kw"])
def test_module_meta_cannot_copy_out_but_to_empty_can_materialize(spelling):
    layer = torch.nn.Linear(3, 2, device="meta")
    before = layer.weight
    with pytest.raises((RuntimeError, NotImplementedError)):
        layer.to("cpu") if spelling == "str" else layer.to(device="cpu")
    assert layer.weight is before and layer.weight.is_meta
    layer.to_empty(device="cpu")
    assert not layer.weight.is_meta and layer.weight.device.type == "cpu"
    state = {"weight": torch.full((2, 3), 2.0), "bias": torch.full((2,), 1.0)}
    layer.load_state_dict(state)
    output = layer(torch.ones(1, 3))
    torch.testing.assert_close(output, torch.full((1, 2), 7.0), rtol=0, atol=0)


def test_module_to_meta_recurses_only_registered_children_and_keeps_dtype_cast_on_meta():
    root = torch.nn.Module()
    root.live = torch.nn.Linear(3, 2)
    hidden = torch.nn.Linear(3, 2)
    root.__dict__["hidden"] = hidden
    root.to("meta")
    assert root.live.weight.is_meta and not hidden.weight.is_meta
    previous = root.live.weight
    root.to(dtype=torch.float64)
    assert root.live.weight is previous and root.live.weight.is_meta
    assert root.live.weight.dtype == torch.float64
    assert not hidden.weight.is_meta


def test_module_to_cpu_still_preserves_real_values_and_parameter_identity():
    layer = torch.nn.Linear(3, 2)
    layer.load_state_dict({"weight": torch.full((2, 3), 2.0), "bias": torch.full((2,), 1.0)})
    previous = layer.weight
    assert layer.to(device="cpu", dtype=torch.float64) is layer
    assert layer.weight is previous and not layer.weight.is_meta
    actual = layer(torch.ones(1, 3, dtype=torch.float64))
    torch.testing.assert_close(actual, torch.full((1, 2), 7.0, dtype=torch.float64), rtol=0, atol=0)
