"""FSDP placement, streaming assignment and descendant dispatch on two NCCL ranks."""

import os
import weakref

import jittor as jt
import numpy as np
import pytest
import torch
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

from jittor.compat.fsdp2 import dtensor


two_ranks = pytest.mark.skipif(os.getenv("JT_NCCL_WORLD_SIZE") != "2",
                                reason="requires two NCCL ranks")


def test_cpu_offload_defaults_to_parameters():
    model = fully_shard(torch.nn.Linear(2, 2), offload_policy=CPUOffloadPolicy())
    assert model._get_fsdp_state().offload_params


@two_ranks
@pytest.mark.parametrize("flat", ["0", "1"])
def test_cpu_shards_gradients_and_adam_state(monkeypatch, flat):
    monkeypatch.setenv("JITTOR_FSDP2_FLAT", flat)
    model = torch.nn.Linear(4, 4, bias=False)
    model.weight.data.fill_(1.)
    fully_shard(model, offload_policy=CPUOffloadPolicy())
    assert model.weight.device.type == "cpu"
    opt = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.)
    for step in range(2):
        opt.zero_grad()
        x = torch.full((1, 4), float(jt.rank + 1), device="cuda")
        y = model(x)
        assert y.device.type == "cuda"
        np.testing.assert_allclose(y.numpy(), (4 - step * .4) * (jt.rank + 1), atol=1e-5)
        y.sum().backward()
        assert model.weight.grad.device.type == "cpu"
        np.testing.assert_allclose(model.weight.grad.numpy(), 1.5)
        opt.step()
        assert model.weight.device.type == "cpu"
        for key in ("values", "m"):
            assert opt.param_groups[0][key][0].device.type == "cpu"


@two_ranks
def test_no_grad_releases_all_gathers():
    model = fully_shard(torch.nn.Linear(8, 8))
    with torch.no_grad():
        for _ in range(2):
            model(torch.ones((2, 8), device="cuda")).sync()
    state = model._fsdp_state
    assert getattr(state, "true_fsdp_flat_full_param", None) is None
    for entry in state.true_fsdp_params:
        assert entry.full_param is None
        assert not getattr(entry, "pending_full_params", ())


@two_ranks
def test_assign_dtensors_consumes_one_gather_at_a_time(monkeypatch):
    import jittor.distributed as dist

    model = fully_shard(torch.nn.Sequential(*[
        torch.nn.Linear(4, 4, bias=False) for _ in range(4)]))
    mesh = model._fsdp_state.mesh
    state = {name: dtensor.DTensor.from_local(
        torch.full((2, 4), float(i + 1), device="cuda"), mesh, [dtensor.Shard(0)],
        shape=(4, 4)) for i, name in enumerate(model.state_dict())}
    original = dist.all_gather
    alive = weakref.WeakSet()

    class Token:
        pass

    def gather(*args, **kwargs):
        assert not alive
        result = original(*args, **kwargs)
        result.token = Token()
        alive.add(result.token)
        return result

    monkeypatch.setattr(dist, "all_gather", gather)
    model.load_state_dict(state, assign=True)
    assert all(v.location() != "device" for v in state.values())
    for i, parameter in enumerate(model.parameters()):
        np.testing.assert_array_equal(parameter.full_tensor().detach().numpy(), i + 1)


@two_ranks
def test_direct_descendant_conv3d_and_functional_weight():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Conv3d(1, 2, 2, bias=False)
            self.proj.weight.data.fill_(1.)

        def forward(self, x):
            return torch.nn.functional.conv3d(x, self.proj.weight)

    block = Block()
    fully_shard(torch.nn.Sequential(block))
    x = torch.ones((1, 1, 2, 2, 2), device="cuda")
    with torch.no_grad():
        for call in (block, block.proj, block.forward):
            np.testing.assert_array_equal(call(x).numpy(), np.full((1, 2, 1, 1, 1), 8.))
            assert tuple(block.proj.weight.shape) == (2, 1, 2, 2, 2)
            assert tuple(block.proj.weight.to_local().shape) == (1, 1, 2, 2, 2)


@two_ranks
def test_broadcast_stages_tensor_payload_on_cpu(monkeypatch):
    from jittor.compat.torch import checkpoint_state
    from jittor.compat.torch.installers import distributed
    monkeypatch.setattr(checkpoint_state, "_STATE_BATCH_BYTES", 8)
    monkeypatch.setattr(distributed, "_OBJECT_COLLECTIVE_CHUNK_BYTES", 31)
    from jittor.compat.torch.checkpoint_state import _broadcast_state
    from torch.distributed.checkpoint.state_dict import StateDictOptions

    state = {"first": torch.arange(5, device="cuda"),
             "a": [torch.ones(2, device="cuda"), 7]} if jt.rank == 0 else {}
    values = _broadcast_state(state, StateDictOptions(
        full_state_dict=True, broadcast_from_rank0=True))
    assert values["first"].device.type == "cpu"
    np.testing.assert_array_equal(values["first"].numpy(), np.arange(5))
    assert values["a"][0].device.type == "cpu"
    np.testing.assert_array_equal(values["a"][0].numpy(), 1.)
    assert values["a"][1] == 7


@two_ranks
@pytest.mark.parametrize("offload", [True, False])
def test_checkpoint_replay_reduces_into_shards(offload):
    from torch.utils.checkpoint import checkpoint

    model = torch.nn.Linear(4, 4, bias=False)
    model.weight.data.fill_(1.)
    fully_shard(model.cuda(), offload_policy=CPUOffloadPolicy() if offload else None)
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    opt.zero_grad()
    x = torch.full((1, 4), float(jt.rank + 1), device="cuda", requires_grad=True)
    loss = checkpoint(model, x, use_reentrant=False).sum()
    entry, = model._fsdp_state.true_fsdp_params
    assert entry.full_param is None and not entry.pending_full_params
    loss.backward()
    assert entry.full_param is None and not entry.pending_full_params
    assert model.weight.grad.device.type == ("cpu" if offload else "cuda")
    assert model.weight.grad is not None
    np.testing.assert_allclose(model.weight.grad.numpy(), 1.5)
    np.testing.assert_allclose(x.grad.numpy(), 4.)


@two_ranks
def test_cpu_offload_moves_subtree_inputs_to_compute_device():
    child = torch.nn.Linear(4, 4, bias=False)
    child.weight.data.fill_(1.)
    fully_shard(torch.nn.Sequential(child), offload_policy=CPUOffloadPolicy())
    with torch.no_grad():
        output = child(torch.ones((1, 4), device="cpu"))
        assert output.device.type == "cuda"
        np.testing.assert_allclose(output.numpy(), 4.)


@two_ranks
def test_checkpoint_with_uneven_flat_shard_ownership(monkeypatch):
    from torch.utils.checkpoint import checkpoint
    from jittor.compat.fsdp2 import grad_sync

    monkeypatch.setenv("JITTOR_FSDP2_FLAT", "1")
    model = torch.nn.Linear(4, 4)
    model.weight.data.fill_(1.)
    model.bias.data.fill_(0.)
    fully_shard(model, offload_policy=CPUOffloadPolicy())
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    opt.zero_grad()
    x = torch.full((1, 4), float(jt.rank + 1), device="cuda", requires_grad=True)
    original = grad_sync._globally_used_grads

    def check_order(*args, **kwargs):
        from jittor.autograd.checkpoint import _rematerializing
        assert not _rematerializing.get()
        return original(*args, **kwargs)

    monkeypatch.setattr(grad_sync, "_globally_used_grads", check_order)
    checkpoint(model, x, use_reentrant=False).sum().backward()
    np.testing.assert_allclose(model.weight.grad.numpy(), 1.5)
    np.testing.assert_allclose(model.bias.grad.numpy(), 1.)


def test_public_norm_and_clip_helpers():
    fully_shard(torch.nn.Linear(2, 2), offload_policy=CPUOffloadPolicy())
    param = torch.nn.Parameter(torch.ones(2))
    param.grad = torch.tensor([3., 4.])
    total = torch.nn.utils.get_total_norm([param.grad])
    assert total.item() == pytest.approx(5.)
    torch.nn.utils.clip_grads_with_norm_([param], 1., total)
    np.testing.assert_allclose(param.grad.numpy(), [.6, .8], atol=1e-6)


@two_ranks
def test_offloaded_foreach_norm_uses_all_ranks():
    model = fully_shard(torch.nn.Linear(4, 4, bias=False),
                        offload_policy=CPUOffloadPolicy())
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    opt.zero_grad()
    model(torch.tensor([[1., 2., 3., 4.]], device="cuda")).sum().backward()
    norms = torch._foreach_norm([model.weight.grad], 2.)
    np.testing.assert_allclose(norms[0].item(), np.sqrt(120), rtol=1e-5)


@two_ranks
def test_reduce_scatter_offloads_before_master_dtype_conversion(monkeypatch):
    from jittor.compat.fsdp2 import grad_sync
    from torch.distributed.fsdp import MixedPrecisionPolicy

    model = fully_shard(torch.nn.Linear(4, 4, bias=False),
                        offload_policy=CPUOffloadPolicy(),
                        mp_policy=MixedPrecisionPolicy(reduce_dtype=torch.bfloat16))
    state = model._fsdp_state
    source = torch.ones((4, 4), dtype=torch.bfloat16, device="cuda")
    original = type(source).cpu
    transfers = []

    def record(self, *args, **kwargs):
        transfers.append(self.dtype)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(source), "cpu", record)
    grad, = grad_sync._sync_sharded_grads_from_full_grads(state, [source])
    assert transfers == [torch.bfloat16]
    assert grad.dtype == torch.float32 and grad.device.type == "cpu"
    np.testing.assert_allclose(grad.numpy(), 1.)


@two_ranks
def test_clip_cpu_shards_before_adamw_uses_global_norm():
    model = fully_shard(torch.nn.Linear(4, 4, bias=False),
                        offload_policy=CPUOffloadPolicy())
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    opt.zero_grad()
    x = torch.tensor([[1., 2., 3., 4.]], device="cuda")
    # Different row weights make the local norms different across ranks.
    weights = torch.tensor([[1., 1., 2., 2.]], device="cuda")
    (model(x) * weights).sum().backward()
    total = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()
    np.testing.assert_allclose(total.item(), np.sqrt(300), rtol=1e-5)
    expected = np.tile([1., 2., 3., 4.], 2) * (1 + jt.rank) / (np.sqrt(300) + 1e-6)
    np.testing.assert_allclose(model.weight.grad.numpy().reshape(-1), expected, rtol=1e-5)
    assert model.weight.grad.device.type == "cpu"


@two_ranks
@pytest.mark.parametrize("offload", [True, False])
def test_checkpoint_inside_resharded_unit_evicts_completed_replay(monkeypatch, offload):
    from jittor.autograd.checkpoint import _replay_accumulator
    from jittor.compat.fsdp2 import grad_sync
    from torch.utils.checkpoint import checkpoint

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 4, bias=False)
            self.projection.weight.data.fill_(1.)

        def forward(self, x):
            return checkpoint(self.projection, x, use_reentrant=True)

    model = fully_shard(Block().cuda(), offload_policy=CPUOffloadPolicy() if offload else None)
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    original = grad_sync._OffloadReplay.__call__
    completed = []

    def record(self, values, leaves, gradients):
        for value, grad in zip(values, gradients):
            if getattr(value, "_jittor_fsdp2_role", None) == "full":
                completed.append(grad is not None and grad.is_finished)
        original(self, values, leaves, gradients)

    monkeypatch.setattr(grad_sync._OffloadReplay, "__call__", record)
    opt.zero_grad()
    x = torch.full((1, 4), float(jt.rank + 1), device="cuda", requires_grad=True)
    model(x).sum().backward()
    assert completed == [True]
    assert _replay_accumulator.get() is None
    np.testing.assert_allclose(model.projection.weight.grad.numpy(), 1.5)
    np.testing.assert_allclose(x.grad.numpy(), 4.)


def test_globally_used_grads_respects_state_mesh_and_group_all_reduce(monkeypatch):
    from types import SimpleNamespace
    from jittor.compat.fsdp2 import grad_sync

    monkeypatch.setattr(grad_sync.common, "_world_size", lambda: 2)
    local_only = SimpleNamespace(true_fsdp_world_size=1, shard_group=None, replicate_group=None)
    assert grad_sync._globally_used_grads([True, False], local_only) == [True, False]

    calls = []

    class _FakeGroup:
        def size(self):
            return 2

        def _get_backend_name(self):
            return "gloo"

        def _all_reduce(self, tensor, op):
            calls.append(op)
            return tensor + jt.array(np.asarray([0, 1], dtype=np.int32))

    grouped = SimpleNamespace(true_fsdp_world_size=2, shard_group=_FakeGroup(), replicate_group=None)
    assert grad_sync._globally_used_grads([True, False], grouped) == [True, True]
    assert calls == ["sum"]


@two_ranks
@pytest.mark.parametrize("flat", ["0", "1"])
@pytest.mark.parametrize("defer", [True, False])
def test_checkpoint_accumulation_restores_only_reduced_device_gradients(monkeypatch, flat, defer):
    from torch.utils.checkpoint import checkpoint

    monkeypatch.setenv("JITTOR_FSDP2_FLAT", flat)
    model = torch.nn.Linear(4, 4, bias=False).cuda()
    model.weight.data.fill_(1.)
    fully_shard(model)
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    state = model._fsdp_state
    opt.zero_grad()
    for step in range(2):
        model.set_requires_gradient_sync(not defer or step == 1)
        x = torch.full((1, 4), float(jt.rank + 1 + step), device="cuda", requires_grad=True)
        checkpoint(model, x, use_reentrant=False).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), 4.)
        if defer and not step:
            assert state.true_fsdp_pending_full_grads[0].placement_backend == 0
    np.testing.assert_array_equal(model.weight.grad.numpy(), 4.)
    assert model.weight.grad.device.type == "cuda"
    opt.zero_grad(set_to_none=True)
    assert model.weight.grad is None
    assert state.true_fsdp_last_grads == [None]
    assert getattr(state, "true_fsdp_last_flat_grad", None) is None


@two_ranks
@pytest.mark.parametrize("flat", ["0", "1"])
def test_meta_fully_shard_assign_load_and_step_matches_eager(monkeypatch, flat):
    from torch.distributed.tensor import Shard, distribute_tensor

    monkeypatch.setenv("JITTOR_FSDP2_FLAT", flat)

    class MetaModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(6, 4)
            self.block = torch.nn.Linear(4, 4, bias=True)
            self.odd = torch.nn.Linear(4, 3, bias=False)
            self.head = torch.nn.Linear(4, 6, bias=False)
            self.head.weight = self.embed.weight
            self.register_buffer("scale", torch.full((4,), 1.5))

        def forward(self, idx):
            h = self.block(self.embed(idx) * self.scale)
            return self.head(h).sum() + self.odd(h).sum()

    torch.manual_seed(17)
    eager = MetaModel()
    full_sd = {k: v.detach().clone() for k, v in eager.state_dict().items()}

    meta_model = MetaModel().to(torch.device("meta"))
    meta_model.head.weight = meta_model.embed.weight

    fully_shard(eager.block)
    fully_shard(eager)
    fully_shard(meta_model.block)
    fully_shard(meta_model)

    assert meta_model.embed.weight is meta_model.head.weight
    assert meta_model.scale._is_meta
    meta_sd = meta_model.state_dict()
    assert meta_sd["embed.weight"] is meta_sd["head.weight"]
    sharded_sd = {}
    for key, target in meta_sd.items():
        assert target._is_meta
        if key == "scale":
            sharded_sd[key] = full_sd[key].cuda()
            continue
        assert target.device_mesh is not None
        assert tuple(target.placements) == (Shard(0),)
        sharded_sd[key] = distribute_tensor(
            full_sd[key].cuda(), target.device_mesh, target.placements
        )
    meta_model.load_state_dict(sharded_sd, assign=True)

    assert meta_model.embed.weight is meta_model.head.weight
    assert not meta_model.scale._is_meta
    assert meta_model.scale.device.type == "cuda"
    for param in meta_model.parameters():
        assert not param.is_meta
        assert not param._is_meta
        assert param.device.type == "cuda"
        assert param.requires_grad

    opt_eager = torch.optim.AdamW(eager.parameters(), lr=0.05, weight_decay=0.0)
    opt_meta = torch.optim.AdamW(meta_model.parameters(), lr=0.05, weight_decay=0.0)
    for step in range(2):
        idx = torch.tensor(
            [[(jt.rank + step) % 6, (jt.rank + step + 2) % 6]],
            dtype=torch.long,
            device="cuda",
        )
        opt_eager.zero_grad()
        opt_meta.zero_grad()
        loss_eager = eager(idx)
        loss_meta = meta_model(idx)
        np.testing.assert_allclose(
            loss_meta.detach().cpu().numpy(),
            loss_eager.detach().cpu().numpy(),
            atol=1e-6,
            rtol=1e-5,
        )
        loss_eager.backward()
        loss_meta.backward()
        opt_eager.step()
        opt_meta.step()

    for (name_e, p_e), (name_m, p_m) in zip(
        eager.named_parameters(), meta_model.named_parameters()
    ):
        assert name_e == name_m
        np.testing.assert_allclose(
            p_m.full_tensor().detach().cpu().numpy(),
            p_e.full_tensor().detach().cpu().numpy(),
            atol=1e-6,
            rtol=1e-5,
        )


@two_ranks
def test_meta_fully_shard_with_cpu_offload_loads_to_cpu():
    from torch.distributed.tensor import Shard, distribute_tensor

    class OffloadMetaModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, bias=False)
            self.ignored = torch.nn.Parameter(torch.ones((4,), dtype=torch.float32))
            self.register_buffer("scale", torch.full((4,), 2.0))

        def forward(self, x):
            return self.linear(x * self.scale) + self.ignored

    model = OffloadMetaModel()
    full_w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    full_ignored = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    full_scale = torch.full((4,), 2.0, dtype=torch.float32)
    model = model.to(torch.device("meta"))
    fully_shard(
        model,
        offload_policy=CPUOffloadPolicy(),
        ignored_params={model.ignored},
    )
    assert model.linear.weight._is_meta
    assert model.ignored._is_meta
    assert model.scale._is_meta
    # CPU-backed DTensor with divisible dim-0 (4 % 2 == 0) must still stage for NCCL gather.
    cpu_local_w = full_w[jt.rank * 2 : (jt.rank + 1) * 2].cpu()
    sharded_w = dtensor.DTensor.from_local(
        cpu_local_w,
        model.linear.weight.device_mesh,
        (Shard(0),),
        shape=(4, 4),
    )
    model.load_state_dict(
        {
            "linear.weight": sharded_w,
            "ignored": full_ignored.cpu(),
            "scale": full_scale.cpu(),
        },
        assign=True,
    )
    assert not model.linear.weight._is_meta
    assert model.linear.weight.device.type == "cpu"
    assert model.linear.weight.requires_grad
    assert isinstance(model.ignored, torch.nn.Parameter)
    assert not model.ignored._is_meta
    assert model.ignored.device.type == "cuda"
    assert model.ignored.requires_grad
    assert not model.scale._is_meta
    assert model.scale.device.type == "cuda"
    full = model.linear.weight.full_tensor()
    assert full.device.type == "cpu"
    np.testing.assert_array_equal(full.detach().numpy(), full_w.numpy())
    x = torch.ones((1, 4), device="cuda")
    out = model(x)
    expected = (torch.ones((1, 4)) * 2.0) @ full_w.T + full_ignored
    np.testing.assert_allclose(out.detach().cpu().numpy(), expected.numpy(), atol=1e-5)


@two_ranks
def test_meta_fully_shard_broadcast_distribute_loop_no_collective_reorder():
    import torch.distributed as dist
    from torch.distributed.tensor import Shard, distribute_tensor

    model = torch.nn.Sequential(*[torch.nn.Linear(8, 8, bias=True) for _ in range(8)])
    full_sd = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    model = model.to(torch.device("meta"))
    for layer in model:
        fully_shard(layer)
    fully_shard(model)

    meta_sd = model.state_dict()
    sharded_sd = {}
    if jt.rank == 0:
        for (name, full_param), target in zip(full_sd.items(), meta_sd.values()):
            mesh = target.device_mesh
            buf = full_param.detach().to(mesh.device_type)
            dist.broadcast(buf, src=0, group=mesh.get_group())
            sharded_sd[name] = distribute_tensor(buf, mesh, target.placements)
    else:
        for name, target in meta_sd.items():
            mesh = target.device_mesh
            buf = torch.empty(target.size(), device=mesh.device_type, dtype=target.dtype)
            dist.broadcast(buf, src=0, group=mesh.get_group())
            sharded_sd[name] = distribute_tensor(buf, mesh, target.placements)

    model.load_state_dict(sharded_sd, assign=True)
    for name, param in model.named_parameters():
        np.testing.assert_allclose(
            param.full_tensor().detach().cpu().numpy(), full_sd[name].numpy(), atol=1e-6
        )
