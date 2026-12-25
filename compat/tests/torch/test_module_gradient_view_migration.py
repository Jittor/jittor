"""Module conversion must not write converted gradients through old views."""

import jittor as jt
import numpy as np
import pytest
import torch

from _device_assertions import require_residency
from _helpers.capability import require_accelerator


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_convert_parameter_with_gradient_view(device):
    if device == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(device == "cuda"), backend_fallback="error"):
        base = torch.arange(6, dtype=torch.float32, device="cpu")
        grad_base = torch.tensor([0., .25, .5, .75, 1., 0.], device="cpu")
        module = torch.nn.Module()
        module.weight = torch.nn.Parameter(base[1:5].reshape(2, 2))
        module.tied = module.weight
        parameter = module.weight
        parameter.grad = grad_base[1:5].reshape(2, 2)
        gradient = parameter.grad
        alias = gradient.detach()
        optimizer = torch.optim.SGD(module.parameters(), lr=.1)

        module.to(device=device, dtype=torch.float64)
        assert module.tied is module.weight is parameter
        assert optimizer.param_groups[0]["params"][0] is parameter
        assert parameter.grad is gradient
        assert parameter.dtype == gradient.dtype == torch.float64
        require_residency(parameter, device)
        require_residency(gradient, device)
        np.testing.assert_array_equal(gradient.cpu().numpy(), [[.25, .5], [.75, 1.]])
        optimizer.step()
        np.testing.assert_allclose(parameter.detach().cpu().numpy(),
                                   [[.975, 1.95], [2.925, 3.9]], rtol=1e-6)
        optimizer.zero_grad(set_to_none=False)
        require_residency(alias, "cpu")
        assert alias.dtype == torch.float32
        np.testing.assert_array_equal(alias.numpy(), [[.25, .5], [.75, 1.]])
        np.testing.assert_array_equal(grad_base.numpy(), [0., .25, .5, .75, 1., 0.])
        np.testing.assert_array_equal(base.numpy(), np.arange(6))
