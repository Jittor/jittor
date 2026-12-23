"""Internal class coordinates and arithmetic operands follow the reference."""
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from jittor._runtime.dispatch import dispatch_context
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_weak_scalars_and_zero_dim_arrays(dtype):
    x = torch.tensor(2., dtype=dtype, device="cpu", requires_grad=True)
    for result in (-3. - x, torch.tensor(-3., device="cpu") - x, x + np.array(-7., dtype=np.float32)):
        assert result.device.type == "cpu" and result.dtype == dtype
        assert tuple(result.shape) == () and result.item() == -5.
    (8. / x).backward()
    assert x.grad.item() == -2. and x.grad.dtype == dtype


@pytest.mark.skipif(os.environ.get("JITTOR_TEST_DEVICES") != "npu", reason="requires a real NPU pair")
def test_reference_ordinal_overrides_ambient_device_and_restores_it():
    if torch.npu.device_count() < 2:
        pytest.skip("requires two visible Ascend devices")

    def check(t, expected):
        t.sync()
        ctx = dispatch_context(t)
        assert t.device == torch.device("npu:1")
        assert ctx.backend == "acl" and ctx.device_id == 1
        if t.numel():
            assert t.location() == "device"
        np.testing.assert_allclose(t.detach().float().cpu().numpy(), expected, rtol=3e-5, atol=1e-6)
        assert torch.npu.current_device() == 0

    with forbid_backend_fallbacks(), torch.npu.device(0):
        labels = torch.tensor([2, 0], dtype=torch.long, device="npu:1")
        x = torch.tensor([1., 2.], device=labels.device)
        scalar = torch.tensor(2., device="cpu")
        check(F.one_hot(labels, 3), [[0, 0, 1], [1, 0, 0]])
        check(F.one_hot(labels[:0], 3), np.empty((0, 3)))
        check(-3. - x, [-4., -5.])
        check(2. ** x, [2., 4.])
        check(scalar ** x, [2., 4.])
        check(x / scalar, [.5, 1.])
        check(scalar / x, [2., 1.])
        check(x + np.array([1., -2.], np.float32), [2., 0.])
        assert scalar.device.type == "cpu"
        explicit = torch.ones_like(x, device="cpu")
        assert explicit.device.type == "cpu" and explicit.tolist() == [1., 1.]
        logits = torch.tensor([[1., 2., 3.], [3., 2., 1.]], device=labels.device, requires_grad=True)
        loss = F.cross_entropy(logits, labels)
        check(loss, np.log(1 + np.exp(-1) + np.exp(-2)))
        loss.backward()
        prob = np.exp(np.array([-2., -1., 0.]))
        grad = (prob / prob.sum() - [0., 0., 1.]) / 2
        check(logits.grad, np.stack([grad, grad[::-1]]))
