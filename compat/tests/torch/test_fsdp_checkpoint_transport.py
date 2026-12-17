"""Checkpoint payloads and forward lifetime across FSDP reshards."""

import os

import jittor as jt
import numpy as np
import pytest
import torch

from jittor.compat.torch import checkpoint_state
from torch.distributed.checkpoint.state_dict import StateDictOptions
from torch.distributed.fsdp import fully_shard


two_ranks = pytest.mark.skipif(os.getenv("JT_NCCL_WORLD_SIZE") != "2",
                                reason="requires two NCCL ranks")


def test_manifest_preserves_order_and_declines_nested_state():
    tensor = torch.ones((2, 3), device="cpu")
    manifest = checkpoint_state._tensor_manifest
    assert manifest({"b": tensor, "a": tensor}) == [
        ("b", (2, 3), "float32"), ("a", (2, 3), "float32")]
    assert manifest({"a": tensor, "b": [tensor]}) is None
    assert manifest({0: tensor}) is None
    assert manifest({}) == []
    assert manifest({"signed": tensor.to(torch.int8)}) is None


@two_ranks
def test_tensor_broadcast_only_pickles_metadata(monkeypatch):
    dist = torch.distributed
    original = dist.broadcast_object_list
    calls = []

    def metadata(payload, **kwargs):
        original(payload, **kwargs)
        calls.append(payload[0])

    monkeypatch.setattr(dist, "broadcast_object_list", metadata)
    state = {}
    if jt.rank == 0:
        state = {"weight": torch.arange(6, device="cuda", dtype=torch.float16).reshape(2, 3).t(),
                 "counter": torch.tensor(13, dtype=torch.int64, device="cpu"),
                 "mask": torch.tensor([True, False], device="cpu"),
                 "empty": torch.empty((0, 2), device="cuda")}
    values = checkpoint_state._broadcast_state(
        state, StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))
    assert calls == [[("weight", (3, 2), "float16"), ("counter", (), "int64"),
                      ("mask", (2,), "bool"), ("empty", (0, 2), "float32")]]
    assert all(value.device.type == "cpu" for value in values.values())
    np.testing.assert_array_equal(values["weight"].numpy(), np.arange(6).reshape(2, 3).T)
    assert values["counter"].item() == 13
    np.testing.assert_array_equal(values["mask"].numpy(), [True, False])
    assert tuple(values["empty"].shape) == (0, 2)


@two_ranks
def test_reshard_submits_without_host_wait(monkeypatch):
    model = torch.nn.Linear(4, 4, bias=False).cuda()
    model.weight.data.fill_(1.)
    fully_shard(model)
    submitted = []
    original = jt.submit_pending

    def submit(*roots, device_sync=False):
        submitted.append(device_sync)
        return original(*roots, device_sync=device_sync)

    monkeypatch.setattr(jt, "submit_pending", submit)
    with torch.no_grad():
        outputs = [model(torch.full((1, 4), float(i), device="cuda")) for i in range(4)]
    assert submitted and not any(submitted)
    assert model._fsdp_state.true_fsdp_params[0].full_param is None
    for i, value in reversed(list(enumerate(outputs))):
        np.testing.assert_array_equal(value.numpy(), 4. * i)


def test_checkpoint_replay_materializes_each_used_gradient_before_publication(monkeypatch):
    from jittor.compat.fsdp2 import common, shard

    entries = [common.StateRecord(requires_grad=train) for train in (True, False, True, True)]
    gather = shard._CheckpointGather()
    gather.state = common.StateRecord(true_fsdp_params=entries)
    grad = torch.tensor([2., -3.])
    synced = []
    sync = type(grad).sync

    def record(value, *args, **kwargs):
        result = sync(value, *args, **kwargs)
        synced.append(id(value))
        return result

    monkeypatch.setattr(type(grad), "sync", record)
    for _ in range(2):
        synced.clear()
        assert gather.grad(grad, grad, None, -grad) == (None,) * 4
        assert synced == [id(entries[i].backward_contribution) for i in (0, 3)]
    assert not hasattr(entries[1], "backward_contribution")
    assert not hasattr(entries[2], "backward_contribution")
    for index, expected in [(0, [4., -6.]), (3, [-4., 6.])]:
        result = entries[index].backward_contribution
        assert result.device.type == "cpu"
        np.testing.assert_array_equal(result.numpy(), expected)


@pytest.mark.cuda
@pytest.mark.parametrize("flat", [False, True])
def test_replicated_cpu_checkpoint_only_transfers_local_slice(monkeypatch, flat):
    from _helpers import capability
    from jittor.compat.fsdp2 import _state_dict, common, shard

    capability.require_accelerator("cuda")
    module = torch.nn.Module()
    target = torch.zeros(3, dtype=torch.float32, device="cuda")
    entry = common.StateRecord(owner=module, attr="weight", name="weight", shape=(5,),
                               numel=5, padded_numel=6, shard_numel=3, flat_offset=0,
                               shard=target)
    state = common.StateRecord(true_fsdp_rank=1, true_fsdp_world_size=2, true_fsdp_flat=flat,
                               true_fsdp_initialized=True, true_fsdp_params=[entry],
                               true_fsdp_flat_shard_numel=3, true_fsdp_flat_shard=target,
                               true_fsdp_module=module, mesh=object())
    module._is_fsdp_module = True
    module._fsdp_state = state
    module.weight = shard._mark_fsdp_param_var(target, state, entry, "shard")
    monkeypatch.setattr(module, "state_dict", lambda: {"weight": target})
    transferred = []
    convert = _state_dict._checkpoint_tensor

    def record(value, reference):
        transferred.append(value.numel())
        return convert(value, reference)

    monkeypatch.setattr(_state_dict, "_checkpoint_tensor", record)
    source = torch.arange(5, dtype=torch.float16, device="cpu")
    _state_dict._load_full_state_dict(module, {"weight": source}, already_replicated=True)
    assert transferred == [2 if flat else 3]
    np.testing.assert_array_equal(target.cpu().numpy(), [3., 4., 0.])
    np.testing.assert_array_equal(source.numpy(), np.arange(5))


@two_ranks
def test_signed_bytes_use_object_broadcast():
    state = {"signed": torch.tensor([-128, 0, 127], dtype=torch.int8, device="cpu")} if jt.rank == 0 else {}
    result = checkpoint_state._broadcast_state(
        state, StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))
    assert result["signed"].dtype == torch.int8
    np.testing.assert_array_equal(result["signed"].numpy(), [-128, 0, 127])


@jt.flag_scope(use_cuda=0)
@pytest.mark.parametrize("offload", [True, False])
def test_frozen_reshard_preserves_host_cache_for_cuda_offload(monkeypatch, offload):
    from types import SimpleNamespace
    from jittor.compat.fsdp2 import shard

    model = torch.nn.Linear(2, 1, bias=False)
    model.weight.requires_grad_(False)
    model.weight.data.fill_(2.)
    model._fsdp_state = SimpleNamespace(
        true_fsdp_initialized=True, reshard_after_forward=True,
        mesh=SimpleNamespace(device_type="cuda"), offload_params=offload,
        true_fsdp_params=(SimpleNamespace(requires_grad=False),))
    events = []
    monkeypatch.setattr(shard, "_unshard_module_params", lambda module: None)
    monkeypatch.setattr(shard, "_reshard_module_params", lambda module: events.append("reshard"))
    monkeypatch.setattr(jt, "current_device", lambda: 0)
    monkeypatch.setattr(jt, "gc", lambda: events.append("global"))
    monkeypatch.setattr(jt.core, "_empty_device_cache", lambda: events.append("device"))
    # Exercise the cache policy independently of transport. No input tensor
    # crosses the simulated device boundary.
    result = shard._execute_with_true_fsdp(model, lambda: model.weight * 3.)
    assert events == ["reshard", "device" if offload else "global"]
    assert result.is_stop_grad()
    np.testing.assert_array_equal(result.numpy(), [[6., 6.]])
