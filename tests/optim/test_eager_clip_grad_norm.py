"""Direct multi-tensor clipping must reject unsafe batches before the first write."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


def _grad(*values):
    grad = jt.array(np.array(values, dtype=np.float32)).stop_grad()
    grad.sync(device_sync=True, weak_sync=False)
    return grad


def _versions(grads):
    return [tuple(g._saved_storage_version()) for g in grads]


def _accelerated_clip():
    for name in ("cuda", "acl"):
        if capability.check_accelerator(name, backend=jt).enabled:
            return getattr(jt.core, "_try_" + name + "_eager_clip_grad_norm")
    pytest.skip("requires CUDA or ACL")


def test_cpu_buffers_are_never_updated_by_an_accelerator_binding():
    with jt.runtime.scope(use_cuda=0), jt.no_grad(), forbid_backend_fallbacks():
        grads = [_grad(3), _grad(4)]
        before = _versions(grads)
        for clip in (jt.core._try_cuda_eager_clip_grad_norm, jt.core._try_acl_eager_clip_grad_norm):
            assert clip(grads, 2.5, 1e-6, jt.Var) is None
            assert _versions(grads) == before
            np.testing.assert_array_equal([g.item() for g in grads], [3, 4])


def test_late_view_declines_the_entire_batch_without_version_changes():
    clip = _accelerated_clip()
    with jt.runtime.scope(use_cuda=1, transpose_storage_view=1), jt.no_grad(), forbid_backend_fallbacks():
        first, parent = _grad(3), _grad([11, 4], [7, 5])
        tail = parent.transpose(1, 0)
        tail.sync(device_sync=True, weak_sync=False)
        assert not tail._storage_is_contiguous()
        before = _versions([first, parent, tail])
        assert clip([first, tail], 2.5, 1e-6, jt.Var) is None
        assert _versions([first, parent, tail]) == before
        assert first.item() == 3.
        np.testing.assert_array_equal(parent.numpy(), [[11, 4], [7, 5]])


def test_late_inference_gradient_declines_the_entire_batch():
    clip = _accelerated_clip()
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        first = _grad(3)
        previous = jt.core._set_inference_mode_enabled(True)
        try:
            tail = _grad(4)
        finally:
            jt.core._set_inference_mode_enabled(previous)
        assert tail._is_inference()
        grads = [first, tail]
        before = _versions(grads)
        assert clip(grads, 2.5, 1e-6, jt.Var) is None
        assert _versions(grads) == before
        np.testing.assert_array_equal([g.item() for g in grads], [3., 4.])


def test_success_updates_each_gradient_once_and_returns_the_unscaled_norm():
    clip = _accelerated_clip()
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        grads = [_grad(3), _grad(4)]
        before = _versions(grads)
        norm, kind = clip(grads, 2.5, 1e-6, jt.Var)
        assert kind == 0 and isinstance(norm, jt.Var)
        jt.sync_all(True)
        assert norm.location() == "device"
        assert all(g.location() == "device" for g in grads)
        for old, new in zip(before, _versions(grads)):
            assert old[:-1] == new[:-1] and new[-1] == old[-1] + 1
        assert norm.item() == pytest.approx(5.)
        np.testing.assert_allclose([g.item() for g in grads], [1.5, 2.], rtol=1e-6)


@pytest.mark.parametrize("order, expected", [(1., 7.), (2., 5.), (float("inf"), 4.)])
def test_cuda_read_only_norm_preserves_values_and_versions(order, expected):
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        grads = [_grad(3), _grad(4)]
        before = _versions(grads)
        # eps=-2 requests a read-only reduction with a float64 accumulator.
        norm, kind = jt.core._try_cuda_eager_clip_grad_norm(grads, 0., -2., jt.Var, order)
        assert kind == 0 and str(norm.dtype) == "float64"
        assert norm.item() == pytest.approx(expected)
        assert _versions(grads) == before
        np.testing.assert_array_equal([g.item() for g in grads], [3., 4.])


def test_acl_overlapping_imports_scale_in_parameter_order():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires ACL")
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        owner = _grad(*([1.] * 12))
        grads = [jt.from_dlpack(owner._strided_view((8,), (1,), i).dlpack(), copy=False)
                 for i in (0, 4)]
        assert [g._storage_address for g in grads] == [
            owner._storage_address, owner._storage_address + 4 * 4]
        # No pending readers. Require the eager binding itself to handle
        # the overlap instead of exercising a public API fallback.
        before = _versions(grads)
        norm, kind = jt.core._try_acl_eager_clip_grad_norm(grads, 2., 1e-6, jt.Var)
        assert kind == 0 and norm.item() == pytest.approx(4.)
        for old, new in zip(before, _versions(grads)):
            assert old[:-1] == new[:-1] and new[-1] == old[-1] + 1
        expected = np.ones(12, dtype=np.float32)
        for start in (0, 4):
            expected[start:start + 8] *= 2. / (4. + 1e-6)
        np.testing.assert_allclose(owner.numpy(), expected, rtol=1e-6)
