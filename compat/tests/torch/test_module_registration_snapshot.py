"""Reconstruct standalone mappings without breaking owner-bound registration."""
from collections import OrderedDict
import copy
import pickle

import torch


def make_model():
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.ones(2)))
    model.register_buffer("scale", torch.ones(2))
    model.add_module("sub", torch.nn.Linear(2, 1))
    return model


def test_registration_snapshots_preserve_values_without_owning_live_state():
    model = make_model()
    for key, name in [("_parameters", "weight"), ("_buffers", "scale"), ("_modules", "sub")]:
        view = getattr(model, key)
        snapshot = type(view)(OrderedDict(view.items()))
        assert list(snapshot) == [name]
        assert snapshot[name] is getattr(model, name)
        del snapshot[name]
        assert name in view
        assert getattr(model, key) is view
    weight = torch.nn.Parameter(torch.zeros(2))
    model._parameters["weight"] = weight
    assert model.weight is weight
    model.scale = torch.zeros(2)
    assert model._buffers["scale"] is model.scale


def test_mapping_update_and_module_copy_rebind_owner():
    model = make_model()
    rebuilt = {key: type(view)(OrderedDict(view.items())) for key, view in
               vars(model).items() if key in ("_modules", "_parameters", "_buffers")}
    model.__dict__.update(rebuilt)
    for view, name in [("_modules", "sub"), ("_parameters", "weight"), ("_buffers", "scale")]:
        assert getattr(model, view)[name] is getattr(model, name)
    for clone in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        for key, name in [("_modules", "sub"), ("_parameters", "weight"), ("_buffers", "scale")]:
            assert getattr(clone, key)[name] is getattr(clone, name)
            assert getattr(clone, name) is not getattr(model, name)
    assert set(model.state_dict()) == {"weight", "scale", "sub.weight", "sub.bias"}


def test_generic_registration_constructors_return_detached_snapshots():
    from types import MappingProxyType

    model = make_model()
    for view, key in ((model._modules, "sub"), (model._parameters, "weight"),
                      (model._buffers, "scale")):
        value = view[key]
        assert type(view)() == {}
        assert type(view)(flag=True) == {"flag": True}
        for entries in (MappingProxyType({key: value}), [(key, value)], iter([(key, value)])):
            result = type(view)(entries)
            assert isinstance(result, dict) and result[key] is value
            del result[key]
            assert view[key] is value
