"""Torch 2.11 optimizer constructor, checkpoint and live state contracts."""
from collections.abc import MutableMapping

import pytest
import torch

from _device_assertions import require_physical_device, require_residency


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def p(request):
    device = require_physical_device(request.param)
    return torch.nn.Parameter(torch.tensor([1., -2.], device=device))


def _step(opt, p, values=(.3, -.4)):
    p.grad = torch.tensor(list(values), device=p.device)
    opt.step()
    require_residency(p, p.device.type)


def _values(tensor):
    return tensor.detach().cpu().tolist()


@pytest.mark.parametrize("cls,decay", [(torch.optim.Adam, 0.), (torch.optim.AdamW, .01)])
def test_adam_positional_amsgrad(p, cls, decay):
    args = ([p], .1, (.9, .999), 1e-8, decay)
    group = cls(*args, False).param_groups[0]
    assert group["amsgrad"] is False and group["weight_decay"] == decay
    assert {"betas", "eps", "capturable", "decoupled_weight_decay", "differentiable",
            "foreach", "fused", "maximize"} <= group.keys()
    group = cls([p], .1, (.8, .9), 1e-6, .02).param_groups[0]
    assert (group["betas"], group["eps"], group["weight_decay"]) == ((.8, .9), 1e-6, .02)
    with pytest.raises(TypeError, match="amsgrad"):
        cls(*args, False, amsgrad=False)
    with pytest.raises(TypeError):
        cls(*args, False, False)
    amsgrad_group = cls(*args, True).param_groups[0]
    assert amsgrad_group["amsgrad"] is True


def test_sgd_live_options_and_group_override(p):
    defaults = dict(lr=.1, momentum=0, dampening=0, weight_decay=0, nesterov=False,
                    differentiable=False, maximize=False, foreach=None, fused=None)
    group = torch.optim.SGD([p], lr=.1).param_groups[0]
    assert {k: group[k] for k in defaults} == defaults
    options = dict(momentum=.9, dampening=.25, weight_decay=.5, nesterov=False)
    opt = torch.optim.SGD([p], lr=.1, **options)
    group = opt.param_groups[0]
    assert {k: group[k] for k in options} == options
    group["weight_decay"] = 0.
    _step(opt, p)
    assert _values(p) == pytest.approx([.97, -1.96])
    group = torch.optim.SGD([{"params": [p], "momentum": .3}], **options).param_groups[0]
    assert group["momentum"] == .3


@pytest.mark.parametrize("cls", [torch.optim.SGD, torch.optim.Adam])
def test_parameter_validation_before_buffer_allocation(p, cls):
    opt = cls({p}, lr=.1)
    assert opt.param_groups[0]["params"][0] is p
    q = torch.nn.Parameter(torch.ones_like(p))
    nonleaf = q * 2
    for params, error, message in (
        ({q}, TypeError, "ordered collections"),
        ([1.], TypeError, "optimizer can only optimize Tensors.*float"),
        ([nonleaf], ValueError, "can't optimize a non-leaf Tensor"),
    ):
        with pytest.raises(error, match=message):
            cls([{"params": params}], lr=.1)
        with pytest.raises(error, match=message):
            opt.add_param_group({"params": params})
        assert len(opt.param_groups) == 1
    with pytest.raises(TypeError, match="float"):
        cls([p, 1.], lr=.1)
    with pytest.raises(ValueError, match="non-leaf"):
        cls([nonleaf], lr=.1)
    nonleaf.retain_grad()
    assert cls([nonleaf], lr=.1).param_groups[0]["params"][0] is nonleaf
    opt.add_param_group({"params": [nonleaf]})
    assert len(opt.param_groups) == 2


@pytest.mark.parametrize("cls,keys", [
    (torch.optim.Adam, {"step", "exp_avg", "exp_avg_sq"}),
    (torch.optim.AdamW, {"step", "exp_avg", "exp_avg_sq"}),
    (torch.optim.SGD, {"momentum_buffer"}),
    (torch.optim.RMSprop, {"step", "square_avg"}),
])
def test_checkpoint_preserves_custom_fields_and_unknown_ids(p, cls, keys):
    options = {"momentum": .9} if cls is torch.optim.SGD else {}
    opt = cls([p], lr=.1, **options)
    _step(opt, p)
    sd = opt.state_dict()
    sd["state"][0].update(custom_field=torch.tensor([7.]), custom_scalar=5,
                          nested={"data": [torch.ones(2)]})
    sd["state"][7] = {"foo": 3}
    restored = cls([p], lr=.01)
    restored.load_state_dict(sd)
    saved = restored.state_dict()["state"]
    assert set(saved) == {0, 7} and saved[7] == {"foo": 3}
    for entry in (restored.state[p], saved[0]):
        assert set(entry) == keys | {"custom_field", "custom_scalar", "nested"}
        assert entry["custom_scalar"] == 5
        assert _values(entry["custom_field"]) == [7.]
        assert entry["nested"]["data"][0].device.type == p.device.type
    _step(restored, p)
    assert restored.state_dict()["state"][0]["custom_scalar"] == 5


@pytest.mark.parametrize("cls", [torch.optim.Adam, torch.optim.AdamW])
def test_checkpoint_missing_keys_and_malformed_state_are_atomic(p, cls):
    opt = cls([p], lr=.1)
    _step(opt, p)
    before = opt.state[p]["exp_avg"]
    for key in ("state", "param_groups", "params", "step"):
        sd = opt.state_dict()
        if key == "step":
            del sd["state"][0][key]
        elif key == "params":
            del sd["param_groups"][0][key]
        else:
            del sd[key]
        with pytest.raises(KeyError) as error:
            opt.load_state_dict(sd)
        assert error.value.args == (key,)
    for state, error in [(None, TypeError), ({0: []}, TypeError),
                         ({0: {"step": "bad"}}, ValueError)]:
        sd = opt.state_dict()
        sd["state"] = state
        with pytest.raises(error):
            opt.load_state_dict(sd)
    assert opt.state[p]["exp_avg"] is before
    assert float(opt.state[p]["step"]) == 1.
    sd = opt.state_dict()
    sd["state"][0] = {}
    opt.load_state_dict(sd)
    assert not opt.state[p]


def test_load_replaces_current_group_and_restores_legacy_defaults(p):
    opt = torch.optim.Adam([{"params": [p], "obsolete": True}], lr=.1, maximize=True,
                           foreach=True, decoupled_weight_decay=True)
    sd = {"state": {0: {"step": torch.tensor(2.), "exp_avg": torch.tensor([.3, -.4]),
                        "exp_avg_sq": torch.tensor([.09, .16])}},
          "param_groups": [{"params": [0], "lr": .1, "eps": 1e-8,
                            "betas": (.9, .999), "weight_decay": 0.}]}
    opt.load_state_dict(sd)
    group = opt.param_groups[0]
    assert "obsolete" not in group and "maximize" not in sd["param_groups"][0]
    for key in ("maximize", "amsgrad", "capturable", "differentiable", "decoupled_weight_decay"):
        assert group[key] is False
    assert group["foreach"] is group["fused"] is None
    _step(opt, p)
    assert _values(p) == pytest.approx([.979799, -1.979799], abs=2e-6)


def test_top_level_mapping_writes_and_pop_detach(p):
    opt = torch.optim.SGD([p], lr=.1, momentum=.9)
    state = opt.state
    assert isinstance(state, dict) and isinstance(state, MutableMapping)
    assert state is opt.state
    assert state.pop(p, 3) == 3
    with pytest.raises(KeyError):
        state.pop(p)
    _step(opt, p)
    assert set(state) == {p} and len(state) == 1
    copy = state.copy()
    assert copy[p] is state[p]
    old = state.pop(p)
    assert p not in state and _values(old["momentum_buffer"]) == pytest.approx([.3, -.4])
    buf = torch.ones_like(p)
    state.update({p: {"momentum_buffer": buf}})
    old.clear()
    assert state[p]["momentum_buffer"] is buf
    _step(opt, p, (.5, -.6))
    assert _values(p) == pytest.approx([.83, -1.99])
    state.clear()
    assert not state and not opt.state_dict()["state"]
    state[p] = {"momentum_buffer": torch.zeros_like(p)}
    key, value = state.popitem()
    assert key is p and _values(value["momentum_buffer"]) == [0., 0.]
    with pytest.raises(KeyError):
        state.popitem()
    state[p] = {"momentum_buffer": torch.ones_like(p)}
    del state[p]
    assert p not in state


@pytest.mark.parametrize("operation", ["pop", "del", "clear", "popitem"])
def test_nested_sgd_reset_reseeds_momentum(p, operation):
    opt = torch.optim.SGD([p], lr=.1, momentum=.9)
    _step(opt, p)
    entry = opt.state[p]
    if operation == "del":
        del entry["momentum_buffer"]
    elif operation == "pop":
        entry.pop("momentum_buffer")
    elif operation == "popitem":
        assert entry.popitem()[0] == "momentum_buffer"
    else:
        entry.clear()
    assert "momentum_buffer" not in opt.state[p]
    assert entry.pop("missing", 5) == 5
    with pytest.raises(KeyError):
        entry.pop("missing")
    _step(opt, p, (.5, -.6))
    assert _values(p) == pytest.approx([.92, -1.9])


@pytest.mark.parametrize("cls", [torch.optim.Adam, torch.optim.AdamW])
def test_adam_partial_state_fails_before_update_and_clear_restarts(p, cls):
    opt = cls([p], lr=.1, weight_decay=0., fused=p.is_cuda)
    _step(opt, p)
    entry = opt.state[p]
    assert _values(entry.pop("exp_avg")) == pytest.approx([.03, -.04])
    assert "exp_avg" not in opt.state[p]
    assert "exp_avg" not in opt.state_dict()["state"][0]
    with pytest.raises(KeyError, match="exp_avg"):
        _step(opt, p, (.9, -.2))
    assert float(entry["step"]) == 1.
    entry.clear()
    assert not opt.state[p]
    _step(opt, p, (.9, -.2))
    assert _values(p) == pytest.approx([.8, -1.8])
    assert float(opt.state[p]["step"]) == 1.


def test_nested_setdefault_update_and_delete(p):
    opt = torch.optim.Adam([p], lr=.1)
    _step(opt, p)
    entry = opt.state[p]
    custom = torch.tensor([7.])
    assert entry.setdefault("custom_k", custom) is custom
    assert entry.setdefault("custom_k", 8) is custom
    assert opt.state[p]["custom_k"] is custom
    assert opt.state_dict()["state"][0]["custom_k"] is custom
    del entry["custom_k"]
    assert "custom_k" not in opt.state_dict()["state"][0]
    buf = torch.zeros_like(p)
    entry.update(exp_avg=buf, tag=9)
    assert opt.state[p]["exp_avg"] is buf
    assert opt.state_dict()["state"][0]["tag"] == 9
    _step(opt, p)
    assert _values(buf) == pytest.approx([.03, -.04])


@pytest.mark.parametrize("cls", [torch.optim.SGD, torch.optim.AdamW, torch.optim.RMSprop])
def test_retained_entry_observes_first_step_and_later_reset(p, cls):
    options = {"momentum": .9} if cls is torch.optim.SGD else {}
    opt = cls([p], lr=.1, **options)
    live = opt.state[p]
    assert not live
    _step(opt, p)
    assert live and live is opt.state[p]
    key = next(iter(live))
    assert key in live.copy()
    live.clear()
    assert not live
    _step(opt, p)
    assert key in live


@pytest.mark.parametrize("cls,field", [(torch.optim.RMSprop, "square_avg"),
                                       (torch.optim.Adagrad, "sum")])
def test_deleted_native_fields_are_not_republished(p, cls, field):
    opt = cls([p], lr=.1)
    _step(opt, p)
    del opt.state[p][field]
    assert field not in opt.state[p]
    with pytest.raises(KeyError, match=field):
        _step(opt, p)
    opt.state.clear()
    assert opt.state == {} and not opt.state_dict()["state"]


def test_partial_adam_repair_and_inactive_parameter(p):
    other = torch.nn.Parameter(torch.ones_like(p))
    opt = torch.optim.AdamW([p, other], lr=.1)
    _step(opt, p)
    moment = opt.state[p].pop("exp_avg")
    p.grad = None
    _step(opt, other)
    opt.state[p]["exp_avg"] = moment
    _step(opt, p)
    assert float(opt.state[p]["step"]) == 2.
    assert opt.state[p]["exp_avg"] is moment


def test_adam_moments_before_first_step_and_explicit_counter_deletion(p):
    opt = torch.optim.AdamW([p], lr=.1, weight_decay=0.)
    live = opt.state[p]
    live.update(exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
    _step(opt, p)
    assert float(opt.state[p]["step"]) == 1
    del live["step"]
    assert "step" not in opt.state[p]
    with pytest.raises(KeyError, match="step"):
        _step(opt, p)
