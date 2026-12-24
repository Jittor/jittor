"""Recurrent state inputs and live weight groups."""
import pytest
import torch
from torch import nn


@pytest.mark.parametrize("kind", [nn.RNN, nn.GRU, nn.LSTM])
@pytest.mark.parametrize("bias", [True, False])
def test_all_weights_groups_are_live_parameters(kind, bias):
    opts = {"proj_size": 2} if kind is nn.LSTM else {}
    layer = kind(3, 5, num_layers=2, bidirectional=True, bias=bias, **opts)
    names = ["weight_ih", "weight_hh"]
    if bias:
        names.extend(["bias_ih", "bias_hh"])
    if opts:
        names.append("weight_hr")
    groups = layer.all_weights
    assert len(groups) == 4
    for group, suffix in zip(groups, ("l0", "l0_reverse", "l1", "l1_reverse")):
        assert len(group) == len(names)
        for param, name in zip(group, names):
            assert param is getattr(layer, f"{name}_{suffix}")
    replacement = nn.Parameter(torch.ones_like(layer.weight_ih_l0))
    layer.weight_ih_l0 = replacement
    assert layer.all_weights[0][0] is replacement


def test_all_weights_follow_an_optimizer_update():
    layer = nn.LSTM(3, 4, batch_first=True)
    opt = torch.optim.SGD(layer.parameters(), lr=0.1)
    weight = layer.all_weights[0][0]
    before = weight.detach().clone().tolist()
    output, _ = layer(torch.ones(2, 3, 3))
    output.sum().backward()
    assert weight.grad is not None and torch.isfinite(weight.grad).all().item()
    opt.step()
    assert weight is layer.weight_ih_l0
    assert layer.all_weights[0][0].tolist() != before


@pytest.mark.parametrize("batched", [False, True])
def test_lstm_list_and_tuple_states(batched):
    layer = nn.LSTM(3, 4, batch_first=True)
    shape = (1, 2, 4) if batched else (1, 4)
    x = torch.ones((2, 3, 3) if batched else (3, 3))
    h = torch.zeros(shape, requires_grad=True)
    c = torch.ones(shape, requires_grad=True)
    states = [h, c]
    expected, reference = layer(x, (h, c))
    actual, hidden = layer(x, states)
    assert states[0] is h and states[1] is c
    assert isinstance(hidden, tuple) and len(hidden) == 2
    torch.testing.assert_close(actual, expected)
    for result, ref in zip(hidden, reference):
        torch.testing.assert_close(result, ref)
    actual.sum().backward()
    for value in (h, c, layer.weight_ih_l0):
        assert value.grad is not None and torch.isfinite(value.grad).all().item()
