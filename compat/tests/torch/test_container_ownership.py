"""Container arguments are borrowed, even when supplied by a one-shot iterator."""
from collections import OrderedDict

import pytest
import torch
from torch import nn


@pytest.mark.parametrize("kind", ["ordered", "list", "generator", "dict", "pairs"])
def test_container_does_not_reinitialize_external_children(kind):
    layer = nn.Linear(3, 2, dtype=torch.float64)
    weight = layer.weight
    with torch.no_grad():
        weight.fill_(1 + 2**-40)
    entries = OrderedDict([("start", layer), ("act", nn.ReLU()), ("end", layer)])
    if kind == "ordered":
        group = nn.Sequential(entries)
    elif kind == "list":
        group = nn.ModuleList(list(entries.values()))
    elif kind == "generator":
        group = nn.ModuleList(item for item in entries.values())
    elif kind == "dict":
        group = nn.ModuleDict(entries)
    else:
        group = nn.ModuleDict(modules=(pair for pair in entries.items()))

    children = list(group._modules.values())
    assert len(children) == 3
    assert children[0] is children[-1] is layer
    assert children[1] is entries["act"]
    assert list(group.parameters())[0] is layer.weight is weight
    assert weight.dtype == torch.float64
    assert weight[0, 0].item() == 1 + 2**-40
    assert layer.bias.dtype == torch.float64
    assert not list(group.named_parameters(recurse=False))
    assert not list(group.named_buffers(recurse=False))


@pytest.mark.parametrize("container", [nn.ModuleList, nn.ModuleDict])
def test_container_consumes_iterable_once_and_preserves_exceptions(container):
    layer = nn.Linear(2, 2, dtype=torch.float64)
    calls = []

    def items():
        calls.append(1)
        yield layer if container is nn.ModuleList else ("child", layer)
        raise ValueError("iterator failed")

    with pytest.raises(ValueError, match="iterator failed"):
        container(items())
    assert calls == [1]
    assert layer.weight.dtype == torch.float64
    assert nn.Linear(2, 2).weight.dtype == torch.float32


def test_module_dict_registers_iterable_children_without_inspecting_truthiness():
    first = nn.Linear(2, 2, dtype=torch.float64)
    last = nn.Linear(2, 1, dtype=torch.float64)
    seen = []

    class Entries:
        def __bool__(self):
            raise AssertionError("ModuleDict should iterate the input directly")

        def __iter__(self):
            yield "layer", first
            yield "layer", last

    class Block(nn.ModuleDict):
        def add_module(self, name, child):
            seen.append((name, child))
            super().add_module(name, child)

    group = Block(Entries())
    assert seen == [("layer", first), ("layer", last)]
    assert list(group.items()) == [("layer", last)]
    assert group["layer"].weight.dtype == first.weight.dtype == torch.float64
    assert list(group.state_dict()) == ["layer.weight", "layer.bias"]
