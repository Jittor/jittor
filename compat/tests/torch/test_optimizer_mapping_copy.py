"""Exercises generic state transforms without requiring a trainer."""
from collections import OrderedDict
import copy
import pickle
from types import MappingProxyType

import pytest
import torch


@pytest.mark.parametrize("name", ["Adam", "AdamW", "SGD"])
def test_rebuilding_an_entry_does_not_write_through_until_assignment(name):
    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    kwargs = {"momentum": .9} if name == "SGD" else {}
    optimizer = getattr(torch.optim, name)([p], lr=.01, **kwargs)
    (p * p).sum().backward()
    optimizer.step()
    key = "momentum_buffer" if name == "SGD" else "exp_avg"
    live = optimizer.state[p]
    expected = live[key].tolist()
    assert any(expected)
    copied = type(live)(OrderedDict(live.items()))
    assert list(copied) == list(live)
    assert copied[key] is live[key]
    copied[key] = torch.zeros_like(p)
    assert optimizer.state[p][key].tolist() == expected
    optimizer.state[p] = copied
    assert optimizer.state[p][key].tolist() == [0., 0.]
    optimizer.state[p][key] = torch.ones_like(p)
    assert optimizer.state[p][key].tolist() == [1., 1.]
    optimizer.zero_grad()
    (p * p).sum().backward()
    optimizer.step()
    assert optimizer.state[p][key].tolist() != [1., 1.]
    assert torch.isfinite(p).all().item()
    if name != "SGD":
        assert float(optimizer.state[p]["step"]) == 2.


@pytest.mark.parametrize("name", ["Adam", "AdamW", "SGD"])
def test_param_state_copy_deepcopy_pickle_and_generic_rebuilds_are_detached(name):
    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    kwargs = {"momentum": .9} if name == "SGD" else {}
    optimizer = getattr(torch.optim, name)([p], lr=.01, **kwargs)
    (p * p).sum().backward()
    optimizer.step()
    key = "momentum_buffer" if name == "SGD" else "exp_avg"
    live = optimizer.state[p]
    expected = live[key].tolist()

    assert type(live)() == {}
    assert type(type(live)()) is dict
    assert type(live)(()) == {}
    assert type(live)(MappingProxyType(dict(live.items())))[key] is live[key]
    assert type(live)(live.items())[key] is live[key]

    shallow = copy.copy(live)
    assert type(shallow) is dict
    assert shallow[key] is live[key]
    shallow[key] = torch.zeros_like(p)
    assert optimizer.state[p][key].tolist() == expected

    deep = copy.deepcopy(live)
    assert type(deep) is dict
    assert deep[key] is not live[key]
    assert deep[key].tolist() == expected
    deep[key].zero_()
    assert optimizer.state[p][key].tolist() == expected

    unpickled = pickle.loads(pickle.dumps(live))
    assert type(unpickled) is dict
    assert unpickled[key].tolist() == expected
    unpickled[key] = torch.zeros_like(p)
    assert optimizer.state[p][key].tolist() == expected


@pytest.mark.parametrize("name", ["Adam", "AdamW", "SGD"])
def test_fused_optimizer_param_state_snapshots(name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and name != "SGD":
        pytest.skip("fused Adam/AdamW requires CUDA")
    p = torch.nn.Parameter(torch.tensor([1., 2.], device=device))
    kwargs = {"momentum": .9, "fused": True} if name == "SGD" else {"fused": True}
    optimizer = getattr(torch.optim, name)([p], lr=.01, **kwargs)
    (p * p).sum().backward()
    optimizer.step()
    key = "momentum_buffer" if name == "SGD" else "exp_avg"
    live = optimizer.state[p]
    expected = live[key].cpu().tolist()
    assert any(expected)
    for snap in (
        type(live)(MappingProxyType(dict(live.items()))),
        type(live)(live.items()),
        copy.copy(live),
        copy.deepcopy(live),
        pickle.loads(pickle.dumps(live)),
    ):
        assert type(snap) is dict
        assert snap[key].cpu().tolist() == expected
    rebuilt = copy.deepcopy(live)
    rebuilt[key] = torch.zeros_like(p)
    assert optimizer.state[p][key].cpu().tolist() == expected
    optimizer.state[p] = rebuilt
    assert optimizer.state[p][key].cpu().tolist() == [0., 0.]
