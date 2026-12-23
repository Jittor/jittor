"""NPU cross entropy preserves the native output and gradient dtype policy."""
import math

import numpy as np
import pytest
import jittor as jt
import torch

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.npu
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("with_ignored_row", [False, True])
def test_npu_cross_entropy_reduction_and_gradients(dtype, enabled, with_ignored_row):
    require_accelerator("acl")
    assert torch is not jt and torch.Tensor._frontend_backend is jt
    logits = [[0.25, -0.75]]
    labels = [1]
    if with_ignored_row:
        logits.append([-2.0, 2.0])
        labels = [0, -100]

    with jt.flag_scope(use_acl=1, use_cuda=1), forbid_backend_fallbacks():
        x = torch.tensor(logits, dtype=getattr(torch, dtype), device="npu", requires_grad=True)
        y = torch.tensor(labels, dtype=torch.long, device="npu")
        before = jt.flags.amp_reg
        with torch.autocast("npu", dtype=torch.bfloat16, enabled=enabled):
            active = jt.flags.amp_reg
            loss = torch.nn.CrossEntropyLoss()(x.view(-1, 2), y.view(-1))
            assert jt.flags.amp_reg == active
        assert jt.flags.amp_reg == before
        loss.backward()
        assert loss.dtype == (torch.float32 if enabled else x.dtype)
        assert x.grad.dtype == x.dtype
        for value in (x, loss, x.grad):
            value.sync()
            assert value.location() == "device" and value.placement_backend == 2
        actual = loss.item()
        gradients = x.grad.detach().float().cpu().numpy()
        np.testing.assert_array_equal(x.detach().float().cpu().numpy(), logits)

    expected = math.log1p(math.exp(-1 if with_ignored_row else 1))
    grad = 1 / (1 + math.exp(-1)) - int(with_ignored_row)
    tol = 0.004 if dtype == "bfloat16" else 1e-5
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)
    np.testing.assert_allclose(gradients[0], [grad, -grad], atol=tol, rtol=0)
    if with_ignored_row:
        np.testing.assert_array_equal(gradients[1], [0.0, 0.0])
