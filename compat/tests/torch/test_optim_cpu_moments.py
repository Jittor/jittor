"""Large CPU Adam states must retain the scalar update's rounding."""

import jittor as jt
import numpy as np
import pytest
import torch

from jittor.optim.algorithms import adam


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
