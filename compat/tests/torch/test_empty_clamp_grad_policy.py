"""An empty clamp must retain the same differentiable inputs as a nonempty one."""
import os

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("source_grad, bound_grad", [
    (False, False), (False, True), (True, False), (True, True),
])
def test_empty_clamp_uses_the_public_gradient_policy(training, source_grad, bound_grad):
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    x = torch.empty((0, 1), device=device, requires_grad=source_grad)
    lo = torch.ones((1, 3), device=device, requires_grad=bound_grad)
    with torch.set_grad_enabled(training):
        scalar = x.clamp(min=0.5)
        y = torch.clamp(x, min=lo)
    assert scalar is not x and scalar.requires_grad == (training and source_grad)
    assert y is not x and y.requires_grad == (training and (source_grad or bound_grad))
    assert x.requires_grad == source_grad and lo.requires_grad == bound_grad
    assert tuple(y.shape) == (0, 3) and y.device == x.device
    if not y.requires_grad:
        return
    inputs = [v for v in (x, lo) if v.requires_grad]
    for grad, v in zip(torch.autograd.grad(y.sum(), inputs), inputs):
        assert grad.device == v.device and grad.shape == v.shape
        np.testing.assert_array_equal(grad.cpu().numpy(), np.zeros(tuple(v.shape)))
