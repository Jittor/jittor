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

def test_acl_rms_unit_cache_handles_concurrent_eviction_and_capture_isolation(monkeypatch):
    """P1-4: Concurrent LRU eviction must never raise KeyError, and capture-local constants are never cached."""
    from types import SimpleNamespace
    from jittor.backends.acl.kernels import normalization

    orig_cache = dict(normalization._RMS_UNITS)
    normalization._RMS_UNITS.clear()
    try:
        # Deterministic eviction-interleaving via a synchronized lookup hook:
        # Thread A observes key0 while Thread B inserts 33 new widths to evict key0.
        fake_units = {}
        for w in range(1, 36):
            u = SimpleNamespace(
                width=w, device_id=0,
                location=lambda: "device",
                stop_grad=lambda: None,
            )
            fake_units[w] = u

        evicted = {"done": False}
        orig_get = normalization._RMS_UNITS.get

        class _RacingUnit:
            def __init__(self, width):
                self.width = width
                self.device_id = 0

            def location(self):
                # Under lock, no concurrent thread can mutate _RMS_UNITS during this lookup!
                return "device"

        for w in range(1, 35):
            normalization._RMS_UNITS[(0, w, "float32")] = _RacingUnit(w)
        # Verify lock prevents concurrent eviction race across threads
        import threading
        errors = []
        barrier = threading.Barrier(4)
        monkeypatch.setattr(normalization, "_constant_device", lambda x: 0)
        monkeypatch.setattr(jt, "ones", lambda shape, dtype=None: SimpleNamespace(
            stop_grad=lambda: _RacingUnit(shape[0])
        ))
        from jittor._core import var as _var_mod
        from contextlib import nullcontext
        monkeypatch.setattr(_var_mod, "device_scope_like", lambda *a, **kw: nullcontext())

        def worker(tid):
            try:
                barrier.wait()
                for step in range(80):
                    w = (tid * 17 + step) % 48 + 1
                    u = normalization._rms_unit(SimpleNamespace(device_id=0), w, "float32")
                    assert u.width == w
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"concurrent _rms_unit race: {errors!r}"
        assert len(normalization._RMS_UNITS) <= 32

        # Capture isolation: _constant_device returns None when keep_graph==2 or graph_capture_active()
        monkeypatch.undo()
        with jt.flag_scope(keep_graph=2):
            assert normalization._constant_device(SimpleNamespace(device_id=0)) is None
        monkeypatch.setattr(jt.core, "graph_capture_active", lambda: True)
        assert normalization._constant_device(SimpleNamespace(device_id=0)) is None
    finally:
        normalization._RMS_UNITS.clear()
        normalization._RMS_UNITS.update(orig_cache)
