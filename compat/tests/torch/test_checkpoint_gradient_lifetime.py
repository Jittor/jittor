"""Checkpoint replay storage and hook-managed leaf layouts."""

import os

import pytest
import torch
import jittor as jt


def test_replay_releases_wide_intermediates_between_layers():
    if "cuda" not in os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(","):
        pytest.skip("CUDA allocator regression")
    samples = []
    weight = torch.ones((1, 1024), device="cuda")

    class Saved(jt.Function):
        def execute(self, x):
            self.x = x
            return x * x + x

        def grad(self, g):
            return g * (2 * self.x + 1)

    def block(x, scale):
        samples.append(torch.cuda.memory_allocated())
        wide = (x @ weight).tanh()
        wide.sync()
        return (Saved()(wide) * scale).mean(dim=1, keepdim=True)

    x = torch.zeros((1024, 1), requires_grad=True, device="cuda")
    y = x
    scales = [torch.nn.Parameter(torch.ones(1, device="cuda")) for _ in range(8)]
    for scale in scales:
        y = torch.utils.checkpoint.checkpoint(block, y, scale, use_reentrant=True)
    y.sum().backward()
    assert x.grad.sum().item() == 1024
    assert len(samples) == 16
    # Boundaries are 4 KiB each. Retaining even one 4 MiB activation per
    # replay would exceed the allowance for a single block's workspace.
    assert samples[-1] - samples[8] < 2 * 1024 * 1024 * 4, samples


@pytest.mark.parametrize("checkpointed,prefetched", [(False, False), (True, False), (True, True)])
def test_hook_managed_parameter_keeps_full_gradient(checkpointed, prefetched):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(0))

        def forward(self, x):
            return x + self.weight

    block = Block()
    p = block.weight
    published = []

    def gather(module, args):
        p.data = torch.full((2, 3), 2.)

    def release(module, args, output):
        p.data = torch.empty(0)

    block.register_forward_pre_hook(gather)
    block.register_forward_hook(release)
    p.register_post_accumulate_grad_hook(lambda leaf: published.append(tuple(leaf.grad.shape)))
    x = torch.ones((2, 3), requires_grad=True)
    if prefetched:
        p.data = torch.ones((2, 3))
    if checkpointed:
        y = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=True)
    else:
        y = block(x)
    assert tuple(p.shape) == (0,)
    seen_by_upstream = []
    x.register_hook(lambda grad: seen_by_upstream.append(list(published)))
    y.sum().backward()
    if checkpointed:
        assert seen_by_upstream == [[(2, 3)]]

    assert published == [(2, 3)]
    assert p.grad.sum().item() == 6
    assert x.grad.sum().item() == 6
