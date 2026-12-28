"""Stock and recognized RMSNorm callers share an ACL device-local unit."""
import warnings

import numpy as np
import pytest
import torch
import jittor as jt

from _helpers import capability as _test_capability
from jittor._runtime.fallback import forbid_backend_fallbacks


def test_cpu_norm_without_deprecated_device_alias():
    with jt.runtime.scope(use_cuda=0), warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("error", DeprecationWarning)
        x = torch.ones((2, 16))
        for affine in (True, False):
            module = torch.nn.RMSNorm(16, eps=1e-6, elementwise_affine=affine)
            y = module(x)
            z = torch.nn.functional.rms_norm(x, (16,), module.weight, eps=1e-6)
            np.testing.assert_allclose(y.numpy(), np.ones((2, 16)), rtol=1e-6)
            np.testing.assert_array_equal(z.numpy(), y.numpy())


@pytest.mark.parametrize("training", [False, True])
def test_weightless_acl_rms_reuses_a_constant_across_callers(training):
    if not _test_capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    from jittor.backends.acl.kernels import normalization
    from jittor.compat.torch.installers.nn.module_methods import _acl_weightless_rms_norm

    source = np.arange(-32, 32, dtype=np.float32).reshape(2, 32) / 23
    eps = 1e-5
    scale = 1 / np.sqrt((source ** 2).mean(-1, keepdims=True) + eps)
    with jt.runtime.scope(use_cuda=1, auto_graph_replay=0), torch.set_grad_enabled(training), forbid_backend_fallbacks():
        x = torch.tensor(source, device="cuda", requires_grad=training)
        y = torch.nn.functional.rms_norm(x, (32,), None, eps)
        y.sync(device_sync=True, weak_sync=False)
        assert y.location() == "device"
        key = (int(y.device_id), 32, "float32")
        unit = normalization._RMS_UNITS[key]
        assert unit.location() == "device" and unit.is_stop_grad()
        other = _acl_weightless_rms_norm(x, eps)
        assert other is not None
        assert normalization._RMS_UNITS[key] is unit
        np.testing.assert_allclose(y.detach().cpu().numpy(), source * scale, rtol=2e-5, atol=2e-6)
        np.testing.assert_array_equal(other.detach().cpu().numpy(), y.detach().cpu().numpy())
        if training:
            (dx,) = torch.autograd.grad(y.sum(), (x,))
            expected = scale - source * source.mean(-1, keepdims=True) * scale ** 3
            dx.sync(device_sync=True, weak_sync=False)
            assert dx.location() == "device"
            np.testing.assert_allclose(dx.cpu().numpy(), expected, rtol=2e-5, atol=2e-6)
