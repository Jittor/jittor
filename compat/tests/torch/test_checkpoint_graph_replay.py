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
    monkeypatch.delenv("JITTOR_CHECKPOINT_REPLAY", raising=False)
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


class MultiDropout(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(17))
        self.first = torch.nn.Dropout(0.25)
        self.second = torch.nn.Dropout(0.5)

    def forward(self, x):
        return self.first(x) * self.weight, self.second(x)


def test_mask_stream_and_replay_guards(monkeypatch, device):
    def run(enabled):
        monkeypatch.setenv("JITTOR_CHECKPOINT_REPLAY", str(int(enabled)))
        layer = MultiDropout().to(device=device)
        torch.manual_seed(782)
        for step in range(6):
            if step == 3:
                layer.first.p = 0.0
            x = torch.ones(7, 17, device=device, requires_grad=True)
            a, b = checkpoint(layer, x, use_reentrant=True)
            (a.sum() + b.sum()).backward()
            np.testing.assert_array_equal(x.grad.cpu().numpy(), (a + b).detach().cpu().numpy())
            tail = torch.rand(19, device=device)
            yield [v.detach().cpu().numpy().copy() for v in (a, b, tail)]
            if enabled and device == "cuda" and step in (2, 5):
                plans = replay._sites[layer].plans
                for backward in (False, True):
                    plan = plans[backward]
                    assert plan.replays == 2
                    assert len(plan.draws) == (2 if step == 2 else 1)
                    assert (plan.batch is not None) == (step == 2)

    expected = list(run(False))
    for step, actual in enumerate(run(True)):
        for value, reference in zip(actual, expected[step]):
            np.testing.assert_array_equal(value, reference)


def test_compile_respects_replay_switch(device, monkeypatch):
    monkeypatch.setenv("JITTOR_CHECKPOINT_REPLAY", "1")
    layer = LowRank(0.0).to(device=device)
    assert torch.compile(layer) is layer
    with jt.flag_scope(auto_graph_replay=0):
        for _ in range(3):
            x = torch.ones(8, 64, device=device, requires_grad=True)
            checkpoint(layer, x, use_reentrant=True).sum().backward()
            assert x.grad is not None
    assert layer not in replay._sites


def test_amp_dropout_matches_seeded_eager(monkeypatch, device):
    def run(enabled):
        monkeypatch.setenv("JITTOR_CHECKPOINT_REPLAY", str(int(enabled)))
        layer = MultiDropout().to(device)
        torch.manual_seed(782)
        with jt.flag_scope(auto_mixed_precision_level=5):
            for _ in range(3):
                x = torch.ones(4096, 17, device=device, requires_grad=True)
                a, b = checkpoint(layer, x, use_reentrant=True)
                (a.float().sum() + b.float().sum()).backward()
                yield [v.detach().float().cpu().numpy().copy() for v in (a, b, x.grad)]

    expected = list(run(False))
    for step, actual in enumerate(run(True)):
        for value, reference in zip(actual, expected[step]):
            np.testing.assert_array_equal(value, reference)


class Scale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(8))

    def forward(self, x):
        return x * self.weight


def _warm_scale(device):
    layer = Scale().to(device)
    x = torch.ones(4, 8, device=device, requires_grad=True)
    for _ in range(2):
        checkpoint(layer, x, use_reentrant=True).sum().backward()
    if device == "cuda":
        assert replay._sites[layer].plans[True].replays == 1
    return layer, x


def test_default_replay_and_opt_outs(device, monkeypatch):
    layer = Scale().to(device)
    assert torch.compile(layer) is layer

    def step(expected_replays):
        x = torch.ones(4, 8, device=device, requires_grad=True)
        checkpoint(layer, x, use_reentrant=True).sum().backward()
        np.testing.assert_array_equal(x.grad.cpu().numpy(), 1.)
        if device == "cuda":
            plans = replay._sites[layer].plans
            if not expected_replays:
                assert not plans
                return
            assert [plans[b].replays for b in (False, True)] == [expected_replays] * 2
        else:
            assert layer not in replay._sites

    step(0)  # First call only registers the signature.
    step(1)
    monkeypatch.setenv("JITTOR_CHECKPOINT_REPLAY", "0")
    step(1)
    monkeypatch.delenv("JITTOR_CHECKPOINT_REPLAY")
    with jt.flag_scope(auto_graph_replay=0):
        step(1)
    step(2)


def test_changed_scalar_invalidates_replay(device):
    class Scaled(Scale):
        def forward(self, x):
            return super().forward(x) * self.factor

    layer = Scaled().to(device)
    for factor in (1., 1., 2., 2., 3.):
        layer.factor = factor
        x = torch.ones(4, 8, device=device, requires_grad=True)
        y = checkpoint(layer, x, use_reentrant=True)
        y.sum().backward()
        np.testing.assert_array_equal(y.detach().cpu().numpy(), factor)
        np.testing.assert_array_equal(x.grad.cpu().numpy(), factor)


def test_mutable_checkpoint_argument_bypasses_replay(device):
    class Scaled(Scale):
        def forward(self, x, options):
            return super().forward(x) * float(options[0])

    layer = Scaled().to(device)
    options = np.ones(2)
    for factor in (1., 1., 3.):
        options[0] = factor
        x = torch.ones(4, 8, device=device, requires_grad=True)
        y = checkpoint(layer, x, options, use_reentrant=True)
        y.sum().backward()
        np.testing.assert_array_equal(y.detach().cpu().numpy(), factor)
        np.testing.assert_array_equal(x.grad.cpu().numpy(), factor)
    assert layer not in replay._sites


def test_global_hook_after_warmup(device):
    layer, x = _warm_scale(device)
    hook = torch.nn.modules.module.register_module_forward_hook(
        lambda module, args, out: out * 2 if module is layer else None)
    try:
        y = checkpoint(layer, x, use_reentrant=True)
        np.testing.assert_array_equal(y.detach().cpu().numpy(), 2.)
    finally:
        hook.remove()


def test_transposed_checkpoint_preserves_strides(device):
    class Transposed(Scale):
        def forward(self, x):
            return super().forward(x).transpose(0, 1)

    layer = Transposed().to(device)
    with jt.flag_scope(transpose_storage_view=1):
        for _ in range(3):
            x = torch.ones(4, 8, device=device, requires_grad=True)
            y = checkpoint(layer, x, use_reentrant=True)
            assert tuple(y.stride()) == (1, 8)
            y.sum().backward()


@pytest.mark.parametrize("guard", ["graph_capture_active", "_state_capture_active", "device"])
def test_backward_rechecks_capture_context(device, monkeypatch, guard):
    if device != "cuda" or (guard == "device" and torch.cuda.device_count() < 2):
        pytest.skip("requires CUDA and a second device for the device switch")
    layer, x = _warm_scale(device)
    loss = checkpoint(layer, x, use_reentrant=True).sum()
    plan = replay._sites[layer].plans[True]
    if guard == "device":
        with torch.cuda.device(1):
            loss.backward()
    else:
        monkeypatch.setattr(jt.core, guard, lambda: True)
        loss.backward()
    assert plan.replays == 1
    np.testing.assert_array_equal(x.grad.cpu().numpy(), 3.)


def test_shared_pool_preserves_array_constants(device):
    if device != "cuda" or torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices to exercise a pool outside the dual allocator")

    def record(root):
        plan = replay._Plan([])
        plan.draws = []
        plan.record([root])
        assert plan.handle
        return plan

    with torch.cuda.device(1), jt.no_grad(), jt.flag_scope(use_cuda_host_allocator=0):
        x = torch.full((4096,), 2., device="cuda:1")
        x.sync()
        with jt.flag_scope(keep_graph=2, auto_flush_ops=0, async_flush_ops=0):
            first = record(x * x)
            constant = jt.array(np.full(4096, 7., dtype=np.float32))
            second = record(x + constant)
        assert first.arena.pool is second.arena.pool
        for _ in range(2):
            first.launch()
            np.testing.assert_array_equal(second.launch()[0].cpu().numpy(), 9.)


class BufferedScale(Scale):
    def __init__(self, *, persistent=True):
        super().__init__()
        self.register_buffer("factor", torch.full((8,), 2.), persistent=persistent)

    def forward(self, x):
        return super().forward(x) * self.factor


@pytest.mark.parametrize("persistent", [True, False])
def test_buffered_replay_invalidates_on_change(device, persistent):
    layer = BufferedScale(persistent=persistent).to(device)

    def run(factor, before_backward=None):
        x = torch.ones(4, 8, device=device, requires_grad=True)
        y = checkpoint(layer, x, use_reentrant=True)
        if before_backward:
            before_backward()
        y.sum().backward()
        np.testing.assert_array_equal(y.detach().cpu().numpy(), factor)
        np.testing.assert_array_equal(x.grad.cpu().numpy(), factor)

    for _ in range(3):
        run(2.)
    if device == "cuda":
        original = replay._sites[layer]
        assert [original.plans[b].replays for b in (False, True)] == [2, 2]
    run(2., lambda: layer.factor.fill_(3.))
    if device == "cuda":
        assert original.plans[True].replays == 2
    run(3.)
    if device == "cuda":
        assert replay._sites[layer] is not original
        assert not replay._sites[layer].plans
    run(3.)
    layer.factor = torch.full_like(layer.factor, 4.)
    run(4.)
    if device == "cuda":
        assert not replay._sites[layer].plans
    run(4.)
    run(4.)
    if device == "cuda":
        assert all(replay._sites[layer].plans[b].replays for b in (False, True))


def test_buffer_write_during_forward_remains_eager(device):
    class Counter(BufferedScale):
        def forward(self, x):
            self.factor.add_(1)
            return super().forward(x)

    layer = Counter().to(device)
    for step in range(4):
        x = torch.ones(4, 8, device=device, requires_grad=True)
        y = checkpoint(layer, x, use_reentrant=True)
        y.sum().backward()
        np.testing.assert_array_equal(y.detach().cpu().numpy(), step + 3.)
        np.testing.assert_array_equal(x.grad.cpu().numpy(), step + 3.)
        np.testing.assert_array_equal(layer.factor.cpu().numpy(), step + 3.)
    if device == "cuda":
        assert not any(replay._sites[layer].plans.values())


def test_buffer_replay_rejects_a_retained_data_alias(device):
    layer = BufferedScale().to(device)
    donor = torch.full_like(layer.factor, 2.)
    donor.sync()
    assert donor._step_guarded_storage_version()
    layer.factor.data = donor
    layer.factor.sync()
    for step in range(4):
        if step == 3:
            donor.fill_(5.)
        expected = 5. if step == 3 else 2.
        x = torch.ones(4, 8, device=device, requires_grad=True)
        output = checkpoint(layer, x, use_reentrant=True)
        output.sum().backward()
        np.testing.assert_array_equal(output.detach().cpu().numpy(), expected)
        np.testing.assert_array_equal(x.grad.cpu().numpy(), expected)
    assert not layer.factor._step_guarded_storage_version()
    assert not donor._step_guarded_storage_version()
    if device == "cuda":
        site = replay._sites.get(layer)
        assert site is None or not site.plans


def test_buffer_guard_rejects_untrackable_storage():
    class Buffer:
        requires_grad = False
        placement_backend = 1
        device_id = 0
        shape = (2,)
        dtype = "float32"
        version = (15, 42, 2)

        def numel(self):
            return 2

        def _step_guarded_storage_version(self):
            return self.version

        def _storage_strides(self):
            return (1,)

    class Owner:
        pass

    owner = Owner()
    buf = owner.buf = Buffer()
    slots = [(owner, "buf", 15, buf)]
    sig = replay._buffer_signature(slots, 0)
    assert sig and replay._buffer_signature(slots, 1) is None
    buf.version = (15, 42, 3)
    assert replay._buffer_signature(slots, 0) != sig
    for buf.version in [(), (16, 42, 2)]:
        assert replay._buffer_signature(slots, 0) is None
    buf.version = (15, 42, 3)
    buf.requires_grad = True
    assert replay._buffer_signature(slots, 0) is None
    buf.requires_grad = False
    owner.buf = Buffer()
    assert replay._buffer_signature(slots, 0) is None
    del owner.buf
    assert replay._buffer_signature(slots, 0) is None
