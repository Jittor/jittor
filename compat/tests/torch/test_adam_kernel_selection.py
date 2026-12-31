"""Only an explicit decline may send an in-place Adam step to the whole graph."""

import numpy as np
import pytest
import torch

from jittor._runtime.dispatch import override_kernel
from jittor.optim.algorithms import adam


@pytest.mark.parametrize("result", [False, True, None, "exception"])
def test_adam_kernel_may_decline_only_before_writing(monkeypatch, result):
    p, g, v, m = (torch.tensor([x], device="cpu") for x in (3., 2., 0., 0.))
    calls = []

    def attempt(param, grad, value, momentum, **options):
        assert param is p and grad is g and value is v and momentum is m
        assert options["torch_math"] and options["step"] == 1
        calls.append("kernel")
        if result is not False:
            momentum.fill_(17.)
        if result == "exception":
            raise RuntimeError("write failed")
        return result

    original = adam.adam_update

    def whole(*args, **kwargs):
        calls.append("whole")
        return original(*args, **kwargs)

    monkeypatch.setattr(adam, "adam_update", whole)
    options = dict(lr=.25, eps=1e-8, weight_decay=0., betas=(.5, .5), step=1, torch_math=True)
    with override_kernel("optim.adam_update_", "cpu", attempt):
        if result is None:
            with pytest.raises(TypeError, match="True or False"):
                adam.apply_adam_update(p, g, v, m, **options)
        elif result == "exception":
            with pytest.raises(RuntimeError, match="write failed"):
                adam.apply_adam_update(p, g, v, m, **options)
        else:
            adam.apply_adam_update(p, g, v, m, **options)

    assert calls == (["kernel", "whole"] if result is False else ["kernel"])
    np.testing.assert_array_equal(m.numpy(), [1. if result is False else 17.])


def test_native_epsilon_policy_bypasses_torch_kernel():
    p, g, v, m = (torch.tensor([x], device="cpu") for x in (3., 2., 0., 0.))

    def never(*args, **kwargs):
        raise AssertionError("Torch kernel selected for native Adam")

    with override_kernel("optim.adam_update_", "cpu", never):
        adam.apply_adam_update(p, g, v, m, lr=.25, eps=.5, weight_decay=0., betas=(.5, .5), step=1)
    # With eps before scaling, the denominator is sqrt(2) + .5.
    expected = 3. - .25 * np.sqrt(.5) / .5 / (np.sqrt(2.) + .5)
    np.testing.assert_allclose(p.numpy(), [expected], atol=1e-6, rtol=0)


def test_public_bf16_adamw_decline_keeps_scalar_and_custom_writer_semantics(monkeypatch):
    p = torch.nn.Parameter(torch.ones(8, device="cpu", dtype=torch.bfloat16))
    opt = torch.optim.AdamW([p], fused=False, foreach=False, weight_decay=.1)
    p.grad = torch.full_like(p, .125)
    selected = []

    def decline(param, grad, value, momentum, **options):
        selected.append((param is p, options["decoupled_weight_decay"]))
        return False

    with override_kernel("optim.adam_update_", "cpu", decline):
        before = p._version
        opt.step()
        assert selected == [(True, True)]
        assert p._version == before + 2
        assert opt.state[p]["exp_avg_sq"]._version == 2

        # A frontend writer override must receive the complete update.
        original = type(p)._optimizer_update
        writes = []

        def record(target, value):
            writes.append((target is p, tuple(value.shape)))
            return original(target, value)

        monkeypatch.setattr(type(p), "_optimizer_update", record)
        selected.clear()
        opt.step()
        assert selected == []
        assert writes == [(True, (8,))]
        assert p._version == before + 4
