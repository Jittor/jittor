"""Enabling CPU offload must leave unrelated modules and imported aliases intact."""
import importlib

import numpy as np
import pytest
import torch


def _public_functions():
    utils = torch.nn.utils
    return (utils.get_total_norm, utils.clip_grads_with_norm_, utils.clip_grad_norm_,
            torch._foreach_norm)


@pytest.mark.parametrize("order,op,neutral", [(float("inf"), "max", 0.),
                                                (-float("inf"), "min", float("inf")),
                                                (-2., "sum", 0.)])
def test_empty_local_shard_participates_in_the_norm(order, op, neutral, monkeypatch):
    from types import SimpleNamespace

    import jittor.compat.fsdp2.grad_sync as grad_sync
    import jittor.compat.torch.grad as grad

    calls = []

    class Mesh:
        ranks = None

        def size(self):
            return 2

        def _get_backend_name(self):
            return "gloo"

        def _all_reduce(self, value, operation):
            calls.append(operation)
            assert value.item() == neutral
            return torch.full_like(value, 12. ** order if operation == "sum" else 12.)

    mesh = Mesh()
    monkeypatch.setattr(grad._collectives, "_reduce_scalar", mesh._all_reduce)
    piece = torch.empty(0)
    entry = SimpleNamespace(numel=1, shard_numel=0)
    object.__setattr__(piece, "_fsdp_norm_group", mesh)
    object.__setattr__(piece, "_jittor_fsdp2_entry", entry)
    assert torch.nn.utils.get_total_norm([piece], order).item() == pytest.approx(12.)
    assert grad._get_total_norm_device([piece], order, shard_reduce=True).item() == pytest.approx(12.)
    copied = torch.empty(0)
    grad_sync._mark_norm_group(copied, SimpleNamespace(shard_group=mesh), entry)
    assert torch._foreach_norm([copied], order)[0].item() == pytest.approx(12.)
    assert calls == [op, op, op]

    entry.numel = 0
    for empty in (piece, torch.empty(0)):
        with pytest.raises(RuntimeError, match="empty tensor"):
            torch._foreach_norm([empty], order)
        if order < 0:
            with pytest.raises(RuntimeError, match="empty tensor"):
                grad._get_total_norm_device([empty], order, shard_reduce=True)
    assert calls == [op, op, op]


def test_offloading_one_model_does_not_replace_global_norm_functions():
    from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

    before = _public_functions()
    helpers = importlib.import_module("torch.nn.utils.clip_grad")
    model = fully_shard(torch.nn.Linear(2, 2), offload_policy=CPUOffloadPolicy())
    assert model is not None
    assert before == _public_functions()
    assert before[0] is helpers._get_total_norm
    assert before[1] is helpers._clip_grads_with_norm_
    assert before[2] is helpers.clip_grad_norm_
    param = torch.nn.Parameter(torch.ones(2))
    param.grad = torch.tensor([3., 4.])
    assert before[2]([param], 1.).item() == pytest.approx(5.)
    np.testing.assert_allclose(param.grad.numpy(), [.6, .8], atol=1e-6)


@pytest.mark.parametrize("order,op,want", [(0., "sum", 3.), (1., "sum", 19.),
                                          (2., "sum", 13.), (float("inf"), "max", 12.),
                                          (-float("inf"), "min", 3.)])
def test_foreach_reduces_only_tagged_shards(order, op, want):
    import jittor.compat.fsdp2  # Register the optional provider.

    calls = []

    class Mesh:
        def size(self):
            return 2

        def _get_backend_name(self):
            return "gloo"

        def _all_reduce(self, values, how):
            calls.append((how, tuple(values.shape)))
            if how == "min":
                return values
            if how == "max":
                return torch.full_like(values, 12.)
            return values + (1. if order == 0 else 12. ** order)

    shard = torch.tensor([3., 4.])
    plain = torch.tensor([7.])
    object.__setattr__(shard, "_fsdp_norm_group", Mesh())
    norms = torch._foreach_norm([shard, plain], order)
    assert len(norms) == 2
    assert norms[0].item() == pytest.approx(want)
    assert norms[1].item() == pytest.approx(1. if order == 0. else 7.)
    assert calls == [(op, (1,))]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_public_total_norm_combines_tagged_and_replicated_gradients(device):
    import jittor.compat.fsdp2  # Register the optional provider.

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    calls = []

    class Mesh:
        def size(self):
            return 2

        def _get_backend_name(self):
            return "gloo"

        def _all_reduce(self, values, how):
            calls.append((how, tuple(values.shape)))
            return values + 12. ** 2

    shard = torch.tensor([3., 4.], device=device)
    replica = torch.tensor([7.], device=device)
    object.__setattr__(shard, "_fsdp_norm_group", Mesh())
    total = torch.nn.utils.get_total_norm([shard, replica], 2.)
    assert total.device == shard.device
    assert total.item() == pytest.approx((5. ** 2 + 12. ** 2 + 7. ** 2) ** .5)
    assert calls == [("sum", (1,))]


@pytest.mark.parametrize("replicated", [False, True])
def test_mesh_aggregation_preserves_finite_half_norms(replicated):
    from jittor.compat.torch.grad import _get_total_norm_device

    class Singleton:
        def size(self):
            return 1

    mesh = Singleton()
    grads = [torch.tensor([v], dtype=torch.float16) for v in (300., 400.)]
    object.__setattr__(grads[0], "_fsdp_norm_group", mesh)
    if not replicated:
        object.__setattr__(grads[1], "_fsdp_norm_group", mesh)
    total = _get_total_norm_device(grads, 2., error_if_nonfinite=True, shard_reduce=True)
    assert total.dtype == torch.float16
    assert total.item() == 500.


def test_mesh_zero_norm_adds_tensor_counts_across_groups():
    from jittor.compat.torch.grad import _get_total_norm_device

    class Singleton:
        def size(self):
            return 1

    mesh = Singleton()
    grads = [torch.tensor([v]) for v in (3., 4., 0., 7.)]
    for grad in grads[:3]:
        object.__setattr__(grad, "_fsdp_norm_group", mesh)
    assert _get_total_norm_device(grads, 0., shard_reduce=True).item() == 3.


def test_precomputed_norm_respects_custom_optimizer_gradient_lookup(monkeypatch):
    p = torch.nn.Parameter(torch.ones(1))
    q = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.SGD([p, q], lr=.1)
    p.grad = torch.tensor([8.])
    q.grad = torch.tensor([9.])
    custom = {id(p): torch.tensor([3.]), id(q): torch.tensor([4.])}

    monkeypatch.setattr(opt, "find_grad", lambda param: custom[id(param)])
    total = torch.nn.utils.get_total_norm(custom.values())
    torch.nn.utils.clip_grads_with_norm_([p, q], 2.5, total)
    assert custom[id(p)].item() == pytest.approx(1.5)
    assert custom[id(q)].item() == pytest.approx(2.)
    assert p.grad.item() == 8. and q.grad.item() == 9.


def test_finite_half_shard_norm_does_not_overflow_during_reduction():
    from jittor.compat.fsdp2.grad_sync import _reduce_foreach_norms

    class Mesh:
        def size(self):
            return 2

        def _get_backend_name(self):
            return "gloo"

        def _all_reduce(self, values, how):
            assert how == "sum"
            assert values.dtype == torch.float32
            assert values.item() == 300. ** 2
            return values + 400. ** 2

    shard = torch.tensor([300.], dtype=torch.float16)
    object.__setattr__(shard, "_fsdp_norm_group", Mesh())
    norms = [torch.tensor(300., dtype=shard.dtype)]
    _reduce_foreach_norms([shard], norms, 2.)
    assert norms[0].dtype == shard.dtype
    assert norms[0].item() == 500.
