"""Large CPU Adam states must retain the scalar update's rounding."""

import jittor as jt
import numpy as np
import pytest
import torch

from jittor.optim.algorithms import adam


@jt.flag_scope(use_cuda=0, backend_fallback="error")
def test_cpu_adamw_rounds_decay_before_subtracting_update():
    # Native FP32 AdamW rounds the in-place decay before addcdiv_.
    # Contracting the two operations gives 0.7981010675430298 at step two.
    param = torch.nn.Parameter(torch.ones(1, device="cpu", dtype=torch.float32))
    optimizer = torch.optim.AdamW([param], lr=0.1, weight_decay=0.01)
    for expected in (0.8990000486373901, 0.798101007938385,
                     0.6973029375076294, 0.5966055989265442):
        param.grad = torch.full_like(param, 399360.)
        optimizer.step()
        assert param.item() == expected


@jt.flag_scope(use_cuda=0)
def test_dense_cpu_adamw_matches_unfused_state(monkeypatch):
    rng = np.random.default_rng(43)
    inputs = [rng.standard_normal(262147).astype("float32") for _ in range(4)]
    inputs[2] = np.abs(inputs[2])
    original = adam._dense_cpu_moments
    calls = []

    def checked(*args):
        used = original(*args)
        calls.append(used)
        return used

    def run():
        p, grad, v, m = [torch.tensor(x.copy(), device="cpu") for x in inputs]
        for step, lr in enumerate((1e-3, 1e-4, 0.), start=1):
            p = adam.adam_update(
                p, grad, v, m, lr=lr, eps=1e-8, weight_decay=0.01,
                betas=(0.9, 0.999), step=step, decoupled_weight_decay=True,
                torch_math=True).stop_grad()
        return [x.numpy().copy() for x in (p, v, m)]

    monkeypatch.setattr(adam, "_dense_cpu_moments", checked)
    actual = run()
    assert calls == [True] * 3
    monkeypatch.setattr(adam, "_dense_cpu_moments", lambda *args: False)
    for value, expected in zip(actual, run()):
        np.testing.assert_array_equal(value, expected)


@pytest.mark.parametrize("shape,dtype", [((2,), torch.float32), ((512, 512), torch.float32),
                                          ((262144,), torch.float64)])
def test_other_moment_layouts_keep_generic_path(shape, dtype):
    x = torch.ones(shape, dtype=dtype, device="cpu")
    assert not adam._dense_cpu_moments(x, x, x, 0.9, 0.999)


@jt.flag_scope(use_cuda=0)
@pytest.mark.parametrize("numel", [17, 262143, 262147])
def test_fsdp_adamw_shard_matches_cpu_state(monkeypatch, numel):
    from jittor.compat.fsdp2 import optimizer
    from jittor.compat.torch.optimizer_adam import _AdamStep

    rng = np.random.default_rng(71)
    inputs = [rng.standard_normal(numel).astype("float32") for _ in range(4)]
    inputs[2] = np.abs(inputs[2])
    fused = optimizer._cpu_adamw_shard
    calls = []

    def checked(*args):
        calls.append(float(args[-1]))
        return fused(*args)

    monkeypatch.setattr(optimizer, "_cpu_adamw_shard", checked)
    p, g, v, m = [torch.tensor(x.copy(), device="cpu") for x in inputs]
    ref, grad, var, mean = [torch.tensor(x.copy(), device="cpu") for x in inputs]
    for step, (lr, decay) in enumerate(((1e-4, 0.01), (1e-5, 0.), (0., 0.01)), 1):
        group = dict(lr=lr, eps=1e-8, weight_decay=decay, betas=(0.9, 0.95))
        p, v, m = optimizer._adam_update_for_param(
            None, group, p, g, v, m, decoupled_weight_decay=True, n_step=_AdamStep(step))
        ref = adam.adam_update(ref, grad, var, mean, **group, step=step,
                               decoupled_weight_decay=True, torch_math=True).stop_grad()
        for actual, expected in ((p, ref), (v, var), (m, mean)):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
    assert calls == [1, 2, 3]


@jt.flag_scope(use_cuda=0)
def test_fsdp_adamw_shared_moments_follow_generic_update_order():
    from jittor.compat.fsdp2 import optimizer

    p, g, state, ref = [torch.ones(262144, device="cpu") * x for x in (1., 2., 0., 0.)]
    group = dict(lr=0.01, eps=1e-8, weight_decay=0., betas=(0.9, 0.999))
    actual, _, _ = optimizer._adam_update_for_param(
        None, group, p, g, state, state, decoupled_weight_decay=True, n_step=1)
    expected = adam.adam_update(p, g, ref, ref, **group, step=1,
                                decoupled_weight_decay=True, torch_math=True)
    np.testing.assert_array_equal(state.numpy(), ref.numpy())
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())
