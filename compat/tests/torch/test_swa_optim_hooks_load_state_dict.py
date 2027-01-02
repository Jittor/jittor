"""PyTorch 2.11 contracts for averaging, optimizer hooks and checkpoint loading."""

from collections import OrderedDict
import io
import pickle
import struct
import zipfile

import pytest
import torch
from torch.optim import swa_utils as swa
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)
from torch.utils.hooks import RemovableHandle


def _optimizer(name="SGD"):
    p = torch.nn.Parameter(torch.tensor([1., -2.]))
    return p, getattr(torch.optim, name)([p], lr=0.1)


def test_averaging_factories():
    a = torch.tensor([1.], requires_grad=True)
    b = torch.tensor([3.], requires_grad=True)
    for fn, expected in [(swa.get_swa_avg_fn(), 2.), (swa.get_ema_avg_fn(0.9), 1.2),
                         (swa.get_ema_avg_fn(0.), 3.), (swa.get_ema_avg_fn(1.), 1.)]:
        result = fn(a, b, 1)
        assert result.item() == pytest.approx(expected)
        assert not result.requires_grad and result.grad_fn is None
    for decay in (-0.1, 1.5):
        with pytest.raises(ValueError, match="Invalid decay value"):
            swa.get_ema_avg_fn(decay)
    with pytest.raises(AssertionError, match="Only one of avg_fn and multi_avg_fn"):
        swa.AveragedModel(torch.nn.Linear(1, 1), avg_fn=swa.get_swa_avg_fn(),
                          multi_avg_fn=lambda *args: None)


@pytest.mark.parametrize("use_buffers", [False, True])
def test_averaged_model_snapshot_buffers_and_resume(use_buffers):
    model = torch.nn.Linear(2, 2, bias=False)
    model.register_buffer("buf", torch.zeros(2))
    avg = swa.AveragedModel(model, device="cpu", use_buffers=use_buffers)
    assert swa.AveragedModel.__module__ == "jittor.compat.torch.lr_scheduler"
    assert isinstance(avg, torch.nn.Module)
    assert dict(avg.named_buffers())["n_averaged"] is avg.n_averaged
    for count in (avg.n_averaged, avg.state_dict()["n_averaged"]):
        assert isinstance(count, torch.Tensor)
        assert count.shape == () and count.dtype == torch.int64 and count.item() == 0
    with torch.no_grad():
        model.weight.fill_(1)
        model.buf.fill_(1)
    avg.update_parameters(model)
    with torch.no_grad():
        model.weight.fill_(3)
        model.buf.fill_(3)
    assert avg.module.weight.tolist() == [[1., 1.], [1., 1.]]
    assert avg.module.buf.tolist() == [1., 1.]
    avg.update_parameters(model)
    assert avg.n_averaged.item() == 2
    assert avg.module.weight.tolist() == [[2., 2.], [2., 2.]]
    assert avg.module.buf.tolist() == ([2., 2.] if use_buffers else [3., 3.])
    assert avg.module.weight.requires_grad and avg.module.weight.grad_fn is None
    restored = swa.AveragedModel(model, use_buffers=use_buffers)
    restored.load_state_dict(avg.state_dict())
    assert restored.n_averaged.item() == 2
    restored.update_parameters(model)
    assert restored.module.weight[0, 0].item() == pytest.approx(7 / 3)


@pytest.mark.parametrize("multi", [False, True])
def test_custom_average_receives_detached_inputs_and_tensor_count(multi):
    calls = []

    def average(dest, src, n):
        assert isinstance(n, torch.Tensor) and n.dtype == torch.long and n.shape == ()
        assert not dest.requires_grad and not src.requires_grad
        calls.append(n.item())
        return src

    def multiple(dests, sources, n):
        for dest, src in zip(dests, sources):
            dest.copy_(average(dest, src, n))

    model = torch.nn.Linear(1, 1, bias=False)
    avg = swa.AveragedModel(model, **({"multi_avg_fn": multiple} if multi else {"avg_fn": average}))
    avg.update_parameters(model)
    assert not calls
    with torch.no_grad():
        model.weight.fill_(3)
    avg.update_parameters(model)
    assert calls == [1] and avg.module.weight.item() == 3


def test_update_bn_resets_counter_and_restores_mode():
    bn = torch.nn.BatchNorm1d(2, momentum=0.3)
    x = torch.tensor([[1., 2.], [3., 4.], [5., 6.], [7., 8.]])
    bn(x)
    bn.eval()
    swa.update_bn([(x, None), [x + 2]], bn, device=torch.device("cpu"))
    assert bn.num_batches_tracked.item() == 2
    assert bn.running_mean.tolist() == pytest.approx([5., 6.])
    assert bn.running_var.tolist() == pytest.approx([20 / 3, 20 / 3])
    assert not bn.training and bn.momentum == 0.3

    class Other(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("running_mean", torch.tensor([5., 6.]))
            self.register_buffer("running_var", torch.tensor([7., 8.]))

        def forward(self, x):
            pytest.fail("No BatchNorm means no forward pass")

    other = Other()
    swa.update_bn([x], other)
    assert other.running_mean.tolist() == [5., 6.]
    assert other.running_var.tolist() == [7., 8.]


@pytest.mark.parametrize("options, message", [
    ({"anneal_strategy": "invalid"}, "anneal_strategy"),
    ({"anneal_epochs": -1}, "anneal_epochs"),
    ({"anneal_epochs": 1.5}, "anneal_epochs"),
    ({"swa_lr": [0.02, 0.03]}, "same length"),
])
def test_swalr_validation(options, message):
    _, opt = _optimizer()
    with pytest.raises(ValueError, match=message):
        swa.SWALR(opt, **{"swa_lr": 0.02, **options})


def test_swalr_restores_strategy_and_uses_live_group_rate():
    _, opt = _optimizer()
    scheduler = swa.SWALR(opt, swa_lr=0.02, anneal_epochs=4)
    assert opt.param_groups[0]["swa_lr"] == 0.02
    assert not hasattr(scheduler, "swa_lr") and not hasattr(scheduler, "swa_lrs")
    assert scheduler.anneal_func(0.5) == pytest.approx(0.5)
    state = dict(anneal_epochs=4, _anneal_strategy="linear", base_lrs=[0.1],
                 last_epoch=2, _step_count=3, _is_initial=False,
                 _get_lr_called_within_step=False, _last_lr=[0.06])
    assert set(scheduler.state_dict()) == set(state)
    scheduler.load_state_dict(state)
    assert scheduler._anneal_strategy == "linear" and scheduler.anneal_func(0.25) == 0.25
    for expected in (0.06, 0.02, 0.02):
        opt.step()
        scheduler.step()
        assert scheduler.get_last_lr() == pytest.approx([expected])


@pytest.mark.parametrize("epochs", [0, 2])
def test_swalr_multiple_groups(epochs):
    params = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
    opt = torch.optim.SGD([{"params": [p]} for p in params], lr=0.1)
    scheduler = swa.SWALR(opt, [0.02, 0.04], anneal_epochs=epochs)
    assert scheduler.get_last_lr() == pytest.approx([0.1, 0.1] if epochs else [0.02, 0.04])
    opt.step()
    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([0.06, 0.07] if epochs else [0.02, 0.04])


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad"])
def test_optimizer_hook_api_and_order(name):
    p, opt = _optimizer(name)
    for action in ("step", "state_dict", "load_state_dict"):
        for phase in ("pre", "post"):
            assert hasattr(torch.optim.Optimizer, f"register_{action}_{phase}_hook")
            assert isinstance(getattr(opt, f"_optimizer_{action}_{phase}_hooks"), OrderedDict)
    events = []

    def record(label):
        def hook(owner, args, kwargs):
            assert owner is opt and args == (opt,) and kwargs == {}
            events.append(label)
        return hook

    opt._optimizer_step_code = lambda: events.append("code")
    handle = opt.register_step_pre_hook(record("first"))
    assert isinstance(handle, RemovableHandle)
    assert handle.hooks_dict_ref() is opt._optimizer_step_pre_hooks
    opt.register_step_pre_hook(record("second"))
    opt.register_step_post_hook(record("post"))
    with register_optimizer_step_pre_hook(record("global pre")), \
            register_optimizer_step_post_hook(record("global post")):
        p.grad = torch.tensor([0.3, -0.4])
        opt.step()
    assert events == ["global pre", "first", "second", "code", "post", "global post"]
    handle.remove()
    events.clear()
    opt.step()
    assert events == ["second", "code", "post"]
    if name == "SGD":
        assert p.tolist() == pytest.approx([0.94, -1.92])


def test_step_pre_changes_lr_and_rejects_invalid_return():
    p, opt = _optimizer()
    p.grad = torch.tensor([0.3, -0.4])
    with opt.register_step_pre_hook(lambda *args: 123):
        with pytest.raises(RuntimeError, match="must return None or a tuple"):
            opt.step()
    assert p.tolist() == [1., -2.]
    removed = opt.register_step_pre_hook(lambda *args: 123)
    removed.remove()
    opt.register_step_pre_hook(lambda owner, a, k: owner.param_groups[0].update(lr=0.5))
    removed.remove()
    opt.step()
    assert p.tolist() == pytest.approx([0.85, -1.8])


@pytest.mark.parametrize("inject", [True, False])
def test_step_closure_replacement_and_result(inject):
    p, opt = _optimizer()
    events = []

    def closure():
        events.append("closure")
        opt.zero_grad()
        loss = (p * p).sum()
        loss.backward()
        return loss

    def pre(owner, args, kwargs):
        assert args == (opt,) and owner is opt
        if inject:
            assert not kwargs
            return args, {"closure": closure}
        assert kwargs["closure"] is closure

    def post(owner, args, kwargs):
        assert kwargs["closure"] is closure
        events.append("post")
        return 999

    opt.register_step_pre_hook(pre)
    opt.register_step_post_hook(post)
    result = opt.step() if inject else opt.step(closure=closure)
    assert result.item() == 5 and events == ["closure", "post"]
    assert p.tolist() == pytest.approx([0.8, -1.6])
    assert p.grad.tolist() == [2., -4.]


def test_custom_optimizer_step_wrapped_once():
    class Custom(torch.optim.Optimizer):
        def step(self, value):
            return value * 2

    opt = Custom([torch.nn.Parameter(torch.ones(1))], {"lr": 0.1})
    calls = []
    opt.register_step_post_hook(lambda owner, a, k: calls.append(a[1]))
    assert opt.step(3) == 6
    wrapped = torch.optim.Optimizer.profile_hook_step(lambda owner, value: value + 1)
    assert wrapped(opt, 4) == 5 and calls == [3, 4]


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad"])
@pytest.mark.parametrize("replace", [False, True])
def test_optimizer_checkpoint_hooks(name, replace):
    _, opt = _optimizer(name)
    events = []
    def pre(owner):
        events.append("pre")
        owner.param_groups[0]["marker"] = 42

    opt.register_state_dict_pre_hook(pre)
    opt.register_state_dict_pre_hook(lambda owner: events.append("first"), prepend=True)
    opt.register_state_dict_post_hook(lambda owner, sd: dict(sd, extra=1))
    opt.register_state_dict_post_hook(lambda owner, sd: events.append(sorted(sd)), prepend=True)
    saved = opt.state_dict()
    assert saved["param_groups"][0]["marker"] == 42
    assert saved["extra"] == 1 and events == ["first", "pre", ["param_groups", "state"]]

    def edit(owner, state):
        assert state is not saved and state["param_groups"] is saved["param_groups"]
        if replace:
            return dict(state, param_groups=[dict(state["param_groups"][0], lr=0.25)])
        state["param_groups"][0]["lr"] = 0.25

    _, target = _optimizer(name)
    events.clear()
    target.register_load_state_dict_pre_hook(lambda o, sd: events.append(sd["param_groups"][0]["lr"]))
    target.register_load_state_dict_pre_hook(edit, prepend=True)
    target.register_load_state_dict_post_hook(lambda o: events.append(o.param_groups[0]["lr"]))
    target.register_load_state_dict_post_hook(lambda o: events.append("loaded"), prepend=True)
    target.load_state_dict(state_dict=saved)
    assert events == [0.25, "loaded", 0.25]
    assert saved["param_groups"][0]["lr"] == (0.1 if replace else 0.25)


@pytest.mark.parametrize("prefix", ["", "p."])
def test_metadata_export_respects_destination(prefix):
    layer = torch.nn.Linear(2, 2)
    key = prefix[:-1]
    assert layer.state_dict(prefix=prefix)._metadata == {key: {"version": 1}}
    for dest in (OrderedDict(), {}):
        assert layer.state_dict(destination=dest, prefix=prefix) is dest
        assert list(dest) == [prefix + "weight", prefix + "bias"]
        assert not hasattr(dest, "_metadata")
    dest = OrderedDict()
    dest._metadata = {"other": {"version": 3}}
    layer.state_dict(destination=dest, prefix=prefix)
    assert dest._metadata == {"other": {"version": 3}, key: {"version": 1}}


def test_metadata_load_missing_and_explicit_versions():
    layer = torch.nn.Linear(2, 2)
    seen = []
    layer.register_load_state_dict_pre_hook(
        lambda m, state, prefix, meta, *args: seen.append(dict(meta)))
    result = layer.load_state_dict({"weight": torch.ones(2, 2)}, strict=False)
    assert result.missing_keys == ["bias"] and seen == [{}]
    state = layer.state_dict()
    state._metadata[""] = {"version": 7}
    layer.load_state_dict(state)
    state._metadata.clear()
    layer.load_state_dict(state)
    assert seen == [{}, {"version": 7}, {}]


@pytest.mark.parametrize("option", ["foo", "assign", "weight_only"])
@pytest.mark.parametrize("unsafe", [True, False])
def test_load_rejects_extra_keywords(option, unsafe):
    stream = io.BytesIO()
    torch.save({"x": torch.ones(2)}, stream)
    stream.seek(0)
    kwargs = {"weights_only": False} if unsafe else {}
    with pytest.raises(TypeError, match=option):
        torch.load(stream, **kwargs, **{option: True})


def test_load_supported_options(tmp_path):
    path = tmp_path / "weights.pt"
    torch.save(torch.tensor([1., 2.]), path)
    for options in ({}, {"pickle_module": pickle}, {"mmap": True}, {"encoding": "latin1"},
                    {"weights_only": False, "errors": "ignore", "fix_imports": True}):
        assert torch.load(path, **options).tolist() == [1., 2.]
    with pytest.raises(TypeError, match="errors"):
        torch.load(path, errors="ignore")


@pytest.mark.parametrize("shared", [False, True])
def test_map_location_storage_validation(shared):
    tensor = torch.tensor([1., 2., 3.])
    stream = io.BytesIO()
    torch.save([tensor, tensor[1:]] if shared else [tensor], stream)

    def load(location):
        stream.seek(0)
        return torch.load(stream, map_location=location, weights_only=False)

    for invalid in ("cpu", 123, torch.ones(1)):
        with pytest.raises(TypeError, match="TypedStorage"):
            load(lambda storage, loc: invalid)
    for invalid in ("bogus", "cpu:bad", "meta:bad", {"cpu": "bogus"}):
        with pytest.raises(RuntimeError, match="don't know how to restore data location"):
            load(invalid)
    for valid in ("cpu", torch.device("cpu"), {"cpu": "cpu"}, {"cuda:0": "cpu"},
                  lambda storage, loc: None, lambda storage, loc: storage.cpu()):
        assert load(valid)[0].tolist() == [1., 2., 3.]
    assert load("meta")[0].device.type == "meta"
    seen = []

    def identity(storage, loc):
        assert isinstance(storage, torch.UntypedStorage)
        seen.append(loc)
        return storage

    result = load(identity)
    assert seen == ["cpu"]
    if shared:
        assert result[1].tolist() == [2., 3.]
        assert result[0].untyped_storage().data_ptr() == result[1].untyped_storage().data_ptr()


def test_cuda_tagged_archive_validates_before_device_restore():
    # Minimal protocol-2 _rebuild_tensor_v2 record with a CUDA-tagged float
    # storage. Reading the archive must not require an accelerator.
    stream = io.BytesIO()
    data = (b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\n("
            b"(X\x07\0\0\0storagectorch\nFloatStorage\nX\x01\0\0\x000"
            b"X\x06\0\0\0cuda:0K\x02tQK\x00K\x02\x85K\x01\x85\x89NtR.")
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("fixture/version", "3\n")
        archive.writestr("fixture/data.pkl", data)
        archive.writestr("fixture/data/0", struct.pack("<ff", 1., 2.))
    for invalid in ("cpu", 123):
        stream.seek(0)
        with pytest.raises(TypeError, match="TypedStorage"):
            torch.load(stream, map_location=lambda storage, loc: invalid, weights_only=False)
    stream.seek(0)
    seen = []

    def identity(storage, loc):
        seen.append(loc)
        return storage

    tensor = torch.load(stream, map_location=identity, weights_only=False)
    assert seen == ["cuda:0"] and tensor.device.type == "cpu"
    assert tensor.tolist() == [1., 2.]
