"""A checkpointed super().__call__ must tape its receiver's trainable leaves."""

import functools
import os

import numpy as np
import pytest
import torch

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture
def device():
    name = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    with jt.flag_scope(use_cuda=int(name == "cuda")), forbid_backend_fallbacks():
        yield name
        jt.sync_all(True)


class Block(torch.nn.Module):
    def __init__(self, device, p=0.0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(64, device=device))
        self.dropout = torch.nn.Dropout(p)

    def forward(self, x, scale):
        return self.dropout(x) * self.weight * scale

    def checkpoint(self, x, scale):
        call = functools.partial(super().__call__, scale=scale)
        return torch.utils.checkpoint.checkpoint(call, x, use_reentrant=True)


@pytest.mark.parametrize("input_grad", [False, True])
def test_bound_module_receives_parameter_gradients(device, input_grad):
    layer = Block(device)
    for step in range(1, 5):
        layer.weight.grad = None
        x = torch.full((4, 64), float(step), device=device, requires_grad=input_grad)
        scale = torch.full((64,), 2.0, device=device)
        y = layer.checkpoint(x, scale)
        y.sum().backward()
        np.testing.assert_allclose(layer.weight.grad.cpu().numpy(), 8 * step)
        if input_grad:
            np.testing.assert_allclose(x.grad.cpu().numpy(), 2)


def test_bound_module_dropout_and_mode_changes(device):
    torch.manual_seed(1729)
    layer = Block(device, 0.5)
    previous = None
    for training, rows in ((True, 4), (True, 4), (True, 4), (False, 7), (True, 3)):
        layer.train(training)
        layer.weight.grad = None
        x = torch.ones((rows, 64), device=device, requires_grad=True)
        scale = torch.ones(64, device=device)
        y = layer.checkpoint(x, scale)
        y.sum().backward()
        mask = y.detach().cpu().numpy().copy()
        np.testing.assert_array_equal(x.grad.cpu().numpy(), mask)
        np.testing.assert_array_equal(layer.weight.grad.cpu().numpy(), mask.sum(0))
        if not training:
            np.testing.assert_array_equal(mask, 1)
        elif previous is not None and previous.shape == mask.shape:
            assert not np.array_equal(previous, mask)
        previous = mask
        with torch.no_grad():
            assert not layer.checkpoint(x, scale).requires_grad
