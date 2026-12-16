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
