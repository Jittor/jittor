"""Checkpoint replay must track changing input, mask, weight and cotangent values."""

import os

import numpy as np
import pytest
import torch

import jittor as jt
from jittor._runtime import checkpoint_replay as replay
from jittor._runtime.fallback import forbid_backend_fallbacks
from torch.utils.checkpoint import checkpoint


@pytest.fixture
def device(monkeypatch):
    monkeypatch.setenv("JITTOR_CHECKPOINT_REPLAY", "1")
    name = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    with jt.flag_scope(use_cuda=int(name == "cuda")), forbid_backend_fallbacks():
        yield name
        jt.sync_all(True)


class LowRank(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.a = torch.nn.Linear(64, 8, bias=False)
        self.b = torch.nn.Linear(8, 64, bias=False)
        self.dropout = torch.nn.Dropout(p)

    def forward(self, x):
        return x + self.b(self.a(self.dropout(x))).sin()


@pytest.mark.parametrize("depth,probability", [(1, 0.0), (2, 0.0), (2, 0.1)])
def test_adamw_parity(monkeypatch, device, depth, probability):
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    def train(enabled):
        monkeypatch.setenv("JITTOR_CHECKPOINT_REPLAY", str(int(enabled)))
        torch.manual_seed(821)
        layers = [LowRank(probability).to(device=device, dtype=dtype) for _ in range(depth)]
        params = [p for layer in layers for p in layer.parameters()]
        optim = torch.optim.AdamW(params, lr=0.01)
        stats = []
        for step in range(5):
            optim.zero_grad(set_to_none=True)
            x = torch.randn(32, 64, device=device, dtype=dtype, requires_grad=True)
            ys = [x]
            for layer in layers:
                ys.append(checkpoint(layer, ys[-1], use_reentrant=True))
            ys[-1].float().square().mean().backward()
            yield [
                v.detach().float().cpu().numpy().copy()
                for v in [*ys, x.grad, *[p.grad for p in params], *params]
            ]
            optim.step()
            if enabled and device == "cuda" and step:
                plans = [
                    replay._sites[layer].plans[backward]
                    for layer in layers
                    for backward in (False, True)
                ]
                assert all(plan.replays == step for plan in plans)
                assert len({plan.arena for plan in plans}) == 1
                stats.append(jt.core._graph_pool_stats(plans[0].arena.pool.handle))
            elif device == "cpu":
                assert all(layer not in replay._sites for layer in layers)
        assert not stats or all(s == stats[0] for s in stats)

    reference = list(train(False))
    for step, values in enumerate(train(True)):
        for actual, expected in zip(values, reference[step]):
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=0, equal_nan=False)


def test_shape_mode_and_managed_parameters(device):
    layer = LowRank(0.0).to(device=device)

    def run(rows=32):
        x = torch.ones(rows, 64, device=device, requires_grad=True)
        y = checkpoint(layer, x, use_reentrant=True)
        assert tuple(y.shape) == (rows, 64)
        y.sum().backward()
        assert x.grad is not None

    run()
    run()
    site = replay._sites.get(layer)
    if device == "cuda":
        assert site.plans[False].replays == 1
    layer.eval()
    run()
    layer.train()
    layer.a.weight.ds_id = 1
    run()
    del layer.a.weight.ds_id
    layer.a._is_fsdp_module = True
    run()
    del layer.a._is_fsdp_module
    calls = []
    hook = layer.a.register_forward_hook(lambda *args: calls.append(True))
    run()
    hook.remove()
    assert calls
    run(7)
    if site is not None:
        assert site.plans[False].replays == 1
        assert not replay._sites[layer].plans
