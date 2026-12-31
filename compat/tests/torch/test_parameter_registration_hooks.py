"""Registration overrides must observe the actual parameter once and can replace it."""

import pytest
import torch
from torch import nn


@pytest.mark.parametrize("ctor,names", [
    (lambda: nn.Linear(3, 4), ["weight", "bias"]),
    (lambda: nn.Linear(3, 4, bias=False), ["weight", "bias"]),
    (lambda: nn.Embedding(11, 4), ["weight"]),
    (lambda: nn.Embedding.from_pretrained(torch.ones(11, 4)), ["weight"]),
    (lambda: nn.LayerNorm(4), ["weight", "bias"]),
    (lambda: nn.Conv2d(2, 3, 3), ["weight", "bias"]),
    (lambda: nn.BatchNorm1d(4), ["weight", "bias"]),
])
def test_constructor_publishes_once_to_module_registration(monkeypatch, ctor, names):
    calls = []
    register = nn.Module.register_parameter

    def record(module, name, value):
        register(module, name, value)
        calls.append((module, name, value))

    monkeypatch.setattr(nn.Module, "register_parameter", record)
    layer = ctor()
    own = [(name, value) for module, name, value in calls if module is layer]
    assert [name for name, _ in own] == names
    for name, value in own:
        assert value is getattr(layer, name)
        assert value is None or isinstance(value, nn.Parameter)
    assert list(dict(layer.named_parameters())) == [n for n, v in own if v is not None]


def test_subclass_override_may_replace_a_parameter_without_registering_plain_tensors():
    calls = []

    class Layer(nn.Module):
        def register_parameter(self, name, parameter):
            calls.append(name)
            replacement = nn.Parameter(parameter.detach() + 1, requires_grad=False)
            super().register_parameter(name, replacement)

    layer = Layer()
    layer.scratch = torch.zeros(2)
    layer.register_buffer("state", torch.ones(2), persistent=False)
    layer.weight = nn.Parameter(torch.ones(2))
    layer.weight = nn.Parameter(torch.full((2,), 3.))
    assert calls == ["weight", "weight"]
    assert list(dict(layer.named_parameters())) == ["weight"]
    assert list(dict(layer.named_buffers())) == ["state"]
    assert layer._parameters["weight"] is layer.weight
    assert layer.weight.tolist() == [4., 4.] and not layer.weight.requires_grad


def test_parameter_mapping_write_through_does_not_reenter_registration(monkeypatch):
    calls = []
    register = nn.Module.register_parameter

    def replace(module, name, value):
        register(module, name, value)
        calls.append(name)
        if value is not None:
            p = module._parameters[name]
            module._parameters[name] = nn.Parameter(p.detach().clone(), requires_grad=False)

    monkeypatch.setattr(nn.Module, "register_parameter", replace)
    layer = nn.Linear(3, 2)
    assert calls == ["weight", "bias"]
    assert not layer.weight.requires_grad and not layer.bias.requires_grad
    assert layer.weight is layer._parameters["weight"]


def test_failed_override_leaves_no_registration_and_does_not_suppress_next_parameter():
    seen = []

    class Layer(nn.Module):
        def register_parameter(self, name, value):
            seen.append(name)
            if name == "bad":
                raise RuntimeError("registration rejected")
            super().register_parameter(name, value)

    layer = Layer()
    with pytest.raises(RuntimeError, match="registration rejected"):
        layer.bad = nn.Parameter(torch.ones(1))
    assert not hasattr(layer, "bad") and "bad" not in layer._parameters
    layer.good = nn.Parameter(torch.ones(1))
    assert seen == ["bad", "good"]
    assert list(layer._parameters) == ["good"]


@pytest.mark.parametrize("constructor", [
    lambda: nn.LayerNorm(4, dtype=torch.float64),
    lambda: nn.Conv2d(2, 3, 3, dtype=torch.float64),
    lambda: nn.BatchNorm1d(4, dtype=torch.float64),
])
def test_registration_sees_final_constructor_dtype(monkeypatch, constructor):
    seen = []
    register = nn.Module.register_parameter

    def observe(module, name, value):
        seen.append((name, value.dtype))
        return register(module, name, value)

    monkeypatch.setattr(nn.Module, "register_parameter", observe)
    layer = constructor()
    assert seen == [(name, p.dtype) for name, p in layer.named_parameters()]
    assert seen == [("weight", torch.float64), ("bias", torch.float64)]


def test_explicit_private_parameter_and_deregistration_reach_override():
    seen = []

    class Layer(nn.Module):
        def register_parameter(self, name, value):
            seen.append((name, value is None))
            return super().register_parameter(name, value)

    layer = Layer()
    layer._scale = nn.Parameter(torch.ones(1))
    assert list(dict(layer.named_parameters())) == ["_scale"]
    layer._scale = None
    assert list(layer.named_parameters()) == []
    assert seen == [("_scale", False), ("_scale", True)]


def test_registration_may_replace_storage_before_initialization(monkeypatch):
    register = nn.Module.register_parameter

    def relocate(module, name, value):
        register(module, name, value)
        if value is not None:
            module._parameters[name] = nn.Parameter(
                value.to(device="meta"), requires_grad=value.requires_grad)

    monkeypatch.setattr(nn.Module, "register_parameter", relocate)
    for layer in (nn.Linear(3, 4), nn.Embedding(7, 4, padding_idx=0), nn.LayerNorm(4)):
        assert list(layer.parameters())
        assert all(p.is_meta for p in layer.parameters())


def test_registered_placeholders_keep_order_but_are_not_tensors():
    layer = nn.Linear(3, 4, bias=False)
    assert list(layer._parameters) == ["weight", "bias"]
    assert layer._parameters["bias"] is None
    weight = layer.weight
    layer.weight = None
    assert list(layer._parameters.items()) == [("weight", None), ("bias", None)]
    assert list(layer.named_parameters()) == [] and not layer.state_dict()
    layer.weight = weight
    assert list(layer._parameters) == ["weight", "bias"]
    assert layer._parameters["weight"] is weight
    assert list(layer.state_dict()) == ["weight"]
    assert list(dict(layer.named_parameters())) == ["weight"]


@pytest.mark.parametrize("decision", ["reject", "decline", "replace", "raise_after_write"])
def test_adopted_constructor_parameters_publish_only_through_override(decision):
    seen = []

    class Layer(nn.LayerNorm):
        def register_parameter(self, name, value):
            seen.append((self, name, hasattr(self, name), name in self._parameters, value.dtype))
            if name != "weight":
                return super().register_parameter(name, value)
            if decision == "decline":
                return
            if decision == "reject":
                raise RuntimeError("not accepted")
            super().register_parameter(name, nn.Parameter(value.detach() + 2))
            if decision == "raise_after_write":
                raise RuntimeError("not accepted")

    if decision in ("reject", "raise_after_write"):
        with pytest.raises(RuntimeError, match="not accepted"):
            Layer(3, dtype=torch.float64)
        layer = seen[0][0]
        assert "bias" not in layer._parameters
    else:
        layer = Layer(3, dtype=torch.float64)
    assert seen and all(not attr and not slot and dtype == torch.float64
                        for _, _, attr, slot, dtype in seen)
    if decision == "replace":
        assert layer._parameters["weight"] is layer.weight
        assert layer.weight.tolist() == [3., 3., 3.]
    else:
        assert not hasattr(layer, "weight") and "weight" not in layer._parameters
        assert "weight" not in vars(layer).get("_parameter_names", ())


def test_native_constructor_alias_uses_accepted_replacement():
    owner = nn.Module._nn_frontend_owner

    class Native(owner.native_module):
        def __init__(self):
            self.weight = torch.ones(2)
            self.alias = [(self.weight,)]

    class Layer(owner.adapt_class(Native)):
        def register_parameter(self, name, value):
            super().register_parameter(name, nn.Parameter(value.detach() + 1))

    try:
        layer = Layer()
        assert layer.alias[0][0] is layer.weight
        assert layer.weight.tolist() == [2., 2.]
    finally:
        owner.adapters.pop(Native, None)
