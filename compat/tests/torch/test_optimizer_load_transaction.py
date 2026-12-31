"""Optimizer loading must leave a live optimizer usable after a late cast fails."""
import copy

import numpy as np
import pytest
import torch


def _train(optimizer, params):
    optimizer.zero_grad(set_to_none=True)
    x, y = params
    ((x * x).sum() + (y * y).sum()).backward()
    optimizer.step()


def _make(kind, device):
    params = [torch.nn.Parameter(torch.tensor([x, -2.], device=device)) for x in (1., .5)]
    groups = [{"params": [params[0]], "lr": .03125},
              {"params": [params[1]], "lr": .0625}]
    if kind == "sgd":
        opt = torch.optim.SGD(groups, momentum=.75, lr=.125)
        key = "momentum_buffer"
    elif kind == "adagrad":
        opt = torch.optim.Adagrad(groups, lr=.125)
        key = "sum"
    elif kind == "rmsprop":
        opt = torch.optim.RMSprop(groups, lr=.125, centered=True, momentum=.5)
        key = "square_avg"
    else:
        opt = torch.optim.AdamW(groups, lr=.125, betas=(.5, .75), weight_decay=0.)
        key = "exp_avg"
    _train(opt, params)
    return opt, params, key


def _snapshot(optimizer):
    saved = optimizer.state_dict()
    rates = [group["lr"] for group in saved["param_groups"]]
    values = {(i, key): value.detach().cpu().numpy().copy()
              for i, state in saved["state"].items() for key, value in state.items()}
    return rates, values


def _assert_snapshot(optimizer, expected):
    rates, values = _snapshot(optimizer)
    expected_rates, expected_values = expected
    assert rates == expected_rates
    assert values.keys() == expected_values.keys()
    for field, value in expected_values.items():
        np.testing.assert_array_equal(values[field], value)


def _compare_next_step(opt, params, control, other):
    _train(opt, params)
    _train(control, other)
    _assert_snapshot(opt, _snapshot(control))
    for actual, expected in zip(params, other):
        np.testing.assert_array_equal(actual.detach().cpu().numpy(), expected.detach().cpu().numpy())


@pytest.fixture(params=["cpu", "accelerator"])
def device(request):
    if request.param == "cpu":
        return "cpu"
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    pytest.skip("requires an accelerator")


@pytest.mark.parametrize("kind", ["adamw", "sgd", "adagrad", "rmsprop"])
def test_failed_conversion_in_last_group_is_non_mutating(kind, device, monkeypatch):
    opt, params, key = _make(kind, device)
    control, other, _ = _make(kind, device)
    before = _snapshot(opt)
    view = opt.state
    live = [view[p] for p in params]
    buffers = [entry[key] for entry in live]
    # state_dict may expose the original per-parameter mappings.
    saved = opt.state_dict()
    bad = {"state": {i: dict(state) for i, state in saved["state"].items()},
           "param_groups": [dict(group) for group in saved["param_groups"]]}
    for group in bad["param_groups"]:
        group["lr"] = .875
    bad["state"][0][key] = torch.tensor([8., 9.])
    failing = torch.tensor([1., 1.])
    bad["state"][1][key] = failing
    _assert_snapshot(opt, before)
    convert = torch.Tensor.to

    def fail_last(value, *args, **kwargs):
        if value is failing:
            raise RuntimeError("late parameter cast")
        return convert(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "to", fail_last)
        with pytest.raises(RuntimeError, match="late parameter cast"):
            opt.load_state_dict(bad)
    _assert_snapshot(opt, before)
    assert opt.state is view
    for param, original, buffer in zip(params, live, buffers):
        assert view[param] is original and original[key] is buffer
    _compare_next_step(opt, params, control, other)


@pytest.mark.parametrize("kind", ["adamw", "sgd", "adagrad", "rmsprop"])
def test_valid_load_replaces_both_groups_and_can_resume(kind, device):
    opt, params, _ = _make(kind, device)
    control, other, _ = _make(kind, device)
    _train(control, other)
    with torch.no_grad():
        for parameter, ref in zip(params, other):
            parameter.copy_(ref)
    opt.param_groups[0]["lr"] = .875
    opt.param_groups[1]["lr"] = .125
    opt.load_state_dict(copy.deepcopy(control.state_dict()))
    _assert_snapshot(opt, _snapshot(control))
    _compare_next_step(opt, params, control, other)
