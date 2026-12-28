"""Enabling CPU offload must leave unrelated modules and imported aliases intact."""
import importlib

import numpy as np
import pytest
import torch


def _public_functions():
    utils = torch.nn.utils
    return (utils.get_total_norm, utils.clip_grads_with_norm_, utils.clip_grad_norm_,
            torch._foreach_norm)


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
