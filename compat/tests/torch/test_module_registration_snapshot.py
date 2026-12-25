"""Reconstruct standalone mappings without breaking owner-bound registration."""
from collections import OrderedDict
import copy
import pickle
from types import MappingProxyType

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


def test_registration_reconstruction_accepts_generic_mappings_empty_and_iterables():
    model = make_model()
    for key, name in [("_parameters", "weight"), ("_buffers", "scale"), ("_modules", "sub")]:
        view = getattr(model, key)
        cls = type(view)
        assert cls() == {}
        assert type(cls()) is dict
        assert cls(()) == {}
        assert type(cls(())) is dict
        proxy = cls(MappingProxyType(dict(view.items())))
        assert type(proxy) is dict and proxy[name] is getattr(model, name)
        pairs = cls(view.items())
        assert type(pairs) is dict and pairs[name] is getattr(model, name)
        gen = cls((k, v) for k, v in view.items())
        assert type(gen) is dict and gen[name] is getattr(model, name)
        assert type(copy.copy(view)) is dict
        assert type(copy.deepcopy(view)) is dict
        assert type(pickle.loads(pickle.dumps(view))) is dict


def test_module_owner_guard_keeps_live_views_for_iterable_and_mapping_modules():
    seq = torch.nn.Sequential(torch.nn.Linear(2, 1))
    md = torch.nn.ModuleDict({"lin": torch.nn.Linear(2, 1)})
    for container, child_name in ((seq, "0"), (md, "lin")):
        children_cls = type(container._modules)
        live_children = children_cls(container)
        assert isinstance(live_children, children_cls)
        assert live_children[child_name] is getattr(container, child_name)
        vars_cls = type(container._parameters)
        live_params = vars_cls(container, "parameters")
        assert isinstance(live_params, vars_cls)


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
