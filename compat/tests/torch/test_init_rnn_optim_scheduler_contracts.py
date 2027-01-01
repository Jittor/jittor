"""CPU contracts checked against PyTorch 2.11 for #19280 and #19283–19285."""
import copy
import warnings

import pytest
import torch
from torch.nn import init
from torch.nn.utils import rnn
from torch.optim import lr_scheduler as sched


@pytest.mark.parametrize("shape", [(), (3,)])
def test_rank_validation(shape):
    t = torch.empty(shape)
    with pytest.raises(ValueError, match="fewer than 2 dimensions"):
        init._calculate_fan_in_and_fan_out(t)
    with pytest.raises(ValueError, match="fewer than 2 dimensions"):
        init._calculate_correct_fan(t, "fan_in")
    with pytest.raises(ValueError, match="2 or more dimensions"):
        init.orthogonal_(t)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_orthogonal_requires_cpu_qr_support(dtype):
    with pytest.raises(NotImplementedError, match="geqrf_cpu"):
        init.orthogonal_(torch.empty(3, 4, dtype=dtype, device="cpu"))


def test_fan_modes_and_gain_validation():
    t = torch.empty(4, 5, 2, 3)
    assert init._calculate_fan_in_and_fan_out(t) == (30, 24)
    assert init._calculate_correct_fan(t, "FAN_OUT") == 24
    with pytest.raises(AttributeError, match="lower"):
        init._calculate_correct_fan(t, None)
    with pytest.raises(TypeError, match="not str"):
        init.orthogonal_(t, "x")
    with pytest.raises(ValueError, match="negative_slope x"):
        init.kaiming_uniform_(t, a="x")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.bool])
@pytest.mark.parametrize("name", [
    "uniform_", "normal_", "trunc_normal_", "orthogonal_", "sparse_",
    "kaiming_uniform_", "kaiming_normal_", "xavier_uniform_", "xavier_normal_",
])
def test_random_init_rejects_integral_targets(name, dtype):
    t = torch.ones(4, 5, dtype=dtype)
    kwargs = {"sparsity": 0.5} if name == "sparse_" else {}
    kernel = ("check_uniform_bounds" if "uniform" in name or name == "trunc_normal_"
              else "normal_kernel_cpu")
    with pytest.raises(NotImplementedError, match=kernel):
        getattr(init, name)(t, **kwargs)
    assert t.tolist() == [[1] * 5] * 4
    assert init.zeros_(t) is t
    assert t.tolist() == [[0] * 5] * 4


@pytest.mark.parametrize("name,kwargs,error", [
    ("xavier_uniform_", {"gain": float("nan")}, "from is out of bounds"),
    ("xavier_uniform_", {"gain": -1.}, "uniform_ expects"),
    ("xavier_normal_", {"gain": -1.}, "normal expects"),
    ("trunc_normal_", {"a": 2., "b": -2.}, "uniform_ expects"),
    ("trunc_normal_", {"std": -1.}, "uniform_ expects"),
    ("trunc_normal_", {"std": float("nan")}, "from is out of bounds"),
    ("trunc_normal_", {"b": float("nan")}, "to is out of bounds"),
    ("sparse_", {"sparsity": .5, "std": -1.}, "normal expects"),
    ("sparse_", {"sparsity": .5, "std": float("nan")}, "normal expects"),
])
def test_random_init_invalid_distribution(name, kwargs, error):
    t = torch.ones(4, 5)
    with pytest.raises(RuntimeError, match=error):
        getattr(init, name)(t, **kwargs)
    assert t.tolist() == [[1.] * 5] * 4


def test_sparse_keeps_destination_and_expanded_initializers_write_through():
    base = torch.ones(4, 6)
    t = base[:, 1:5]
    device = t.device
    assert init.sparse_(t, .5) is t
    assert t.device == device and not (t != t).any().item()
    assert (base[:, 1:5] == 0).sum(dim=0).tolist() == [2] * 4
    base = torch.zeros(1, 4)
    expanded = base.expand(3, 4)
    assert init.constant_(expanded, 2.) is expanded
    assert base.tolist() == [[2.] * 4]
    assert init.zeros_(expanded) is expanded
    assert base.tolist() == [[0.] * 4]
    for fn in (init.uniform_, init.normal_):
        with pytest.raises(RuntimeError, match="single memory location"):
            fn(expanded)


@pytest.mark.parametrize("lengths,sorted_input,error", [
    ([2, 4], True, "sorted in decreasing order"),
    ([2, 0], True, "greater than 0"),
    ([2, -1], True, "greater than 0"),
    ([-1, 2], False, "greater than 0"),
    ([2, 1, 1, 1], True, "batch_size=2"),
    ([2], True, "batch_size=2"),
    ([], True, "batch_size=2"),
    ([], False, "empty tensors"),
])
@pytest.mark.parametrize("batch_first", [True, False])
def test_pack_invalid_lengths(lengths, sorted_input, error, batch_first):
    t = torch.zeros((2, 4) if batch_first else (4, 2))
    with pytest.raises(RuntimeError, match=error):
        rnn.pack_padded_sequence(t, lengths, batch_first, enforce_sorted=sorted_input)


@pytest.mark.parametrize("batch_first", [True, False])
def test_unsorted_pack_uses_permutation_as_batch_indices(batch_first):
    t = torch.ones((2, 4) if batch_first else (4, 2))
    with pytest.raises(IndexError if batch_first else RuntimeError,
                       match="out of range" if batch_first else "out of DATA bounds"):
        rnn.pack_padded_sequence(t, [2, 1, 1, 1], batch_first, enforce_sorted=False)
    packed = rnn.pack_padded_sequence(t, [2], batch_first, enforce_sorted=False)
    assert packed.batch_sizes.tolist() == [1, 1]
    assert packed.data.shape[0] == 2


def test_empty_and_invalid_sequences():
    with pytest.raises(RuntimeError, match="Cannot pack empty tensors"):
        rnn.pack_padded_sequence(torch.empty(0, 2), [])
    with pytest.raises(IndexError, match="Dimension out of range"):
        rnn.pack_padded_sequence(torch.ones(3), [1])
    with pytest.raises(RuntimeError, match="1D CPU"):
        rnn.pack_padded_sequence(torch.ones(3, 2), torch.ones(2, 1))
    for value in (torch.zeros(3, 2), None):
        with pytest.raises(AttributeError, match="batch_sizes"):
            rnn.pad_packed_sequence(value)
    with pytest.raises(RuntimeError, match="empty list of sequences"):
        rnn.pad_sequence([])


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_pad_sequence_first_dtype(dtype):
    out = rnn.pad_sequence([torch.zeros(2, 2, dtype=dtype),
                            torch.ones(1, 2, dtype=torch.float64)], padding_value=-1)
    assert out.dtype == dtype
    assert out.tolist() == [[[0, 0], [1, 1]], [[0, 0], [-1, -1]]]


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("lengths", [[3, 2, 1], [1, 3, 2]])
def test_pack_round_trip(lengths, batch_first):
    x = torch.arange(9).reshape(3, 3)
    ordered = lengths[0] == 3
    packed = rnn.pack_padded_sequence(x if batch_first else x.transpose(0, 1),
                                      lengths, batch_first, enforce_sorted=ordered)
    assert packed.batch_sizes.tolist() == [3, 2, 1]
    assert packed.batch_sizes.sum().item() == packed.data.shape[0]
    if not ordered:
        assert packed.sorted_indices.tolist() == [1, 2, 0]
        assert packed.unsorted_indices.tolist() == [2, 0, 1]
    with pytest.raises(ValueError, match="total_length"):
        rnn.pad_packed_sequence(packed, total_length=2)
    out, actual = rnn.pad_packed_sequence(packed, batch_first, padding_value=-1, total_length=4)
    assert actual.tolist() == lengths and actual.device.type == "cpu"
    assert out.dtype == x.dtype
    rows = out if batch_first else out.transpose(0, 1)
    assert rows.tolist() == [row[:n] + [-1] * (4 - n) for row, n in zip(x.tolist(), lengths)]


def _param():
    return torch.nn.Parameter(torch.tensor([1., -2.]))


@pytest.mark.parametrize("cls", [torch.optim.SGD, torch.optim.RMSprop, torch.optim.Adagrad,
                                 torch.optim.Adam, torch.optim.AdamW])
def test_named_parameters_and_group_checkpoint(cls):
    module = torch.nn.Linear(2, 1)
    opt = cls(module.named_parameters(), lr=.1)
    assert opt.param_groups[0]["params"][0] is module.weight
    opt.add_param_group({"params": ((name, _param()) for name in ("q", "q"))})
    state = opt.state_dict()
    names = [["weight", "bias"], ["q", "q"]]
    assert [group["param_names"] for group in state["param_groups"]] == names
    restored = cls([{"params": list(torch.nn.Linear(2, 1).parameters())},
                    {"params": [_param(), _param()]}], lr=.2)
    assert "param_names" not in restored.param_groups[0]
    restored.load_state_dict(state)
    assert [group["param_names"] for group in restored.param_groups] == names


def test_named_parameters_consistency_and_step():
    p, q = _param(), _param()
    with pytest.raises(ValueError, match="Some param names are missing"):
        torch.optim.SGD([("w", p), q], lr=.1)
    with pytest.raises(ValueError, match="param groups"):
        torch.optim.SGD([{"params": [p]}, {"params": [("q", q)]}], lr=.1)
    opt = torch.optim.SGD([("w", p)], lr=.1)
    with pytest.raises(ValueError, match="param groups"):
        opt.add_param_group({"params": [q]})
    opt.add_param_group({"params": [("w2", q)]})
    assert opt.state_dict()["param_groups"][1]["param_names"] == ["w2"]
    p.grad = q.grad = torch.ones(2)
    opt.step()
    for t in (p, q):
        assert t.tolist() == pytest.approx([.9, -2.1])


@pytest.mark.parametrize("cls,option,expected", [
    (torch.optim.RMSprop, {"maximize": True}, [2., -3.]),
    (torch.optim.RMSprop, {"foreach": True}, [2.9802e-7, -1.]),
    (torch.optim.RMSprop, {"foreach": False}, [2.9802e-7, -1.]),
    (torch.optim.Adagrad, {"foreach": True}, [.9, -1.9]),
    (torch.optim.Adagrad, {"fused": True}, [.9, -1.9]),
])
def test_optimizer_execution_options(cls, option, expected):
    p = _param()
    opt = cls([p], lr=.1, **option)
    p.grad = torch.tensor([.3, -.4])
    opt.step()
    assert p.tolist() == pytest.approx(expected, abs=1e-6)
    for key, value in option.items():
        assert opt.defaults[key] is value
        assert opt.state_dict()["param_groups"][0][key] is value


@pytest.mark.parametrize("cls", [torch.optim.SGD, torch.optim.RMSprop, torch.optim.Adagrad])
def test_differentiable_constructor_and_leaf_guard(cls):
    p = _param()
    opt = cls([p], differentiable=True)
    assert opt.defaults["differentiable"] and opt.param_groups[0]["differentiable"]
    p.grad = torch.ones(2)
    with pytest.raises(RuntimeError, match="leaf Variable"):
        opt.step()


def test_rmsprop_capturable_cpu_guard():
    p = _param()
    opt = torch.optim.RMSprop([p], capturable=True)
    assert opt.defaults["capturable"] and opt.param_groups[0]["capturable"]
    p.grad = torch.ones(2)
    with pytest.raises(AssertionError, match="capturable=True"):
        opt.step()


@pytest.mark.parametrize("cls", [torch.optim.Adam, torch.optim.AdamW,
                                 torch.optim.SGD, torch.optim.Adagrad])
def test_fused_foreach_conflict(cls):
    with pytest.raises(RuntimeError, match="fused.*foreach.*cannot be"):
        cls([_param()], foreach=True, fused=True)

    # Only the top-level options conflict. Group dictionaries are preserved.
    p = _param()
    opt = cls([{"params": [p], "foreach": True, "fused": True}], lr=.1)
    opt.load_state_dict(opt.state_dict())
    assert opt.param_groups[0]["foreach"] and opt.param_groups[0]["fused"]
    p.grad = torch.ones(2)
    opt.step()
    assert p.tolist()[0] < 1.


def _sgd():
    return torch.optim.SGD([_param()], lr=.1)


@pytest.mark.parametrize("cls,kwargs,rates", [
    (sched.PolynomialLR, {"total_iters": 5}, [.04, .02, 0., 0.]),
    (sched.LinearLR, {"start_factor": .5, "total_iters": 4}, [.0875, .1, .1, .1]),
    (sched.ExponentialLR, {"gamma": .5}, [.0125, .00625, .003125, .0015625]),
])
def test_constructor_resume_uses_checkpoint_lr(cls, kwargs, rates):
    opt = _sgd()
    source = cls(opt, **kwargs)
    for _ in range(3):
        opt.step()
        source.step()
    target = _sgd()
    target.load_state_dict(opt.state_dict())
    restored = cls(target, last_epoch=source.last_epoch - 1, **kwargs)
    for rate in rates:
        for optimizer, scheduler in ((opt, source), (target, restored)):
            assert scheduler.get_last_lr() == pytest.approx([rate])
            assert optimizer.param_groups[0]["lr"] == pytest.approx(rate)
            optimizer.step()
            scheduler.step()


@pytest.mark.parametrize("cls", [torch.optim.Adam, torch.optim.SGD])
@pytest.mark.parametrize("three_phase", [False, True])
def test_onecycle_phase_checkpoint_and_multi_group_resume(cls, three_phase):
    def build(strategy, three):
        opt = cls([{"params": [_param()]}, {"params": [_param()]}], lr=.1)
        cycle = sched.OneCycleLR(opt, max_lr=[.1, .2], total_steps=8,
                                 three_phase=three, anneal_strategy=strategy)
        return opt, cycle

    opt, cycle = build("cos", three_phase)
    for _ in range(3):
        opt.step()
        cycle.step()
    state = copy.deepcopy(cycle.state_dict())
    assert set(state) == {"total_steps", "_schedule_phases", "_anneal_func_type",
                          "cycle_momentum", "use_beta1", "base_lrs", "last_epoch",
                          "_step_count", "_is_initial", "_get_lr_called_within_step", "_last_lr"}
    assert state["use_beta1"] is (cls is torch.optim.Adam)
    assert state["_anneal_func_type"] == "cos"
    phases = state["_schedule_phases"]
    assert phases[0] == dict(end_step=1.4, start_lr="initial_lr", end_lr="max_lr",
                             start_momentum="max_momentum", end_momentum="base_momentum")
    assert len(phases) == (3 if three_phase else 2)
    assert phases[-1]["end_lr"] == "min_lr" and phases[-1]["end_step"] == 7
    target, restored = build("linear", not three_phase)
    target.load_state_dict(opt.state_dict())
    restored.load_state_dict(state)
    for _ in range(5):
        opt.step()
        cycle.step()
        target.step()
        restored.step()
        assert cycle.get_last_lr() == pytest.approx(restored.get_last_lr())
        assert cycle.get_last_lr()[1] == pytest.approx(2 * cycle.get_last_lr()[0])
        key = "betas" if state["use_beta1"] else "momentum"
        for left, right in zip(opt.param_groups, target.param_groups):
            assert left[key] == pytest.approx(right[key])


def test_onecycle_requires_momentum_support():
    opt = torch.optim.Adagrad([_param()])
    with pytest.raises(ValueError, match="optimizer must support momentum or beta1"):
        sched.OneCycleLR(opt, max_lr=.1, total_steps=8)
    cycle = sched.OneCycleLR(opt, max_lr=.1, total_steps=8, cycle_momentum=False)
    assert "use_beta1" not in cycle.state_dict()


@pytest.mark.parametrize("sequential", [True, False])
def test_composite_structure_validation_and_resume(sequential):
    def compose(opt, children):
        if sequential:
            return sched.SequentialLR(opt, children, milestones=[2])
        return sched.ChainedScheduler(children, optimizer=opt)

    def build():
        opt = _sgd()
        children = [sched.ConstantLR(opt, factor=.1, total_iters=2),
                    sched.ExponentialLR(opt, gamma=.9)]
        return opt, compose(opt, children)

    opt, scheduler = build()
    assert isinstance(scheduler, sched.LRScheduler)
    assert not hasattr(scheduler, "_scheds")
    assert scheduler._last_lr == pytest.approx([.01])
    assert [s._step_count for s in scheduler._schedulers] == [1, 1]
    if sequential:
        with pytest.raises(TypeError, match="epoch"):
            scheduler.step(epoch=1)
    else:
        assert set(scheduler.state_dict()) == {"_last_lr", "_schedulers"}
    for _ in range(2):
        opt.step()
        scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([.1 if sequential else .081])
    target, restored = build()
    target.load_state_dict(opt.state_dict())
    restored.load_state_dict(copy.deepcopy(scheduler.state_dict()))
    assert restored.get_last_lr() == scheduler.get_last_lr()
    for _ in range(3):
        opt.step()
        scheduler.step()
        target.step()
        restored.step()
        assert restored.get_last_lr() == scheduler.get_last_lr()
    first = scheduler._schedulers[0]
    with pytest.raises(ValueError, match="same optimizer"):
        compose(opt, [first, sched.ExponentialLR(_sgd(), gamma=.9)])
    with pytest.raises(ValueError, match="does not support.*ReduceLROnPlateau"):
        compose(opt, [first, sched.ReduceLROnPlateau(opt)])


def test_scheduler_optimizer_validation_step_tracking_and_warnings():
    with pytest.raises(TypeError, match="object is not an Optimizer"):
        sched.StepLR(object(), 1)
    opt = _sgd()
    step = sched.StepLR(opt, step_size=2, gamma=.5)
    assert opt.step._wrapped_by_lr_sched
    with pytest.warns(UserWarning, match="before .*optimizer.step") as caught:
        step.step()
    assert len(caught) == 1 and not hasattr(opt, "_opt_called")
    opt.step()
    assert opt._opt_called
    with pytest.warns(UserWarning, match="epoch parameter"):
        step.step(epoch=3)
    assert step.get_last_lr() == pytest.approx([.05])
    restarts = sched.CosineAnnealingWarmRestarts(opt, T_0=3)
    for scheduler in (step, restarts):
        with pytest.warns(UserWarning, match="get_last_lr"):
            scheduler.get_lr()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            opt.step()
            scheduler.step()
