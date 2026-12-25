"""Exercises generic state transforms without requiring a trainer."""
from collections import OrderedDict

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
