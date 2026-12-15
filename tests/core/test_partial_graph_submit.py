import numpy as np
import pytest

import jittor as jt
from _helpers import capability as _test_capability
from _helpers.backend_probe import _backend_probe


@pytest.fixture(params=["cpu", "cuda"])
def sync_device(request):
    device = request.param
    if device == "cuda" and not _test_capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    with jt.flag_scope(use_cuda=int(device == "cuda"), lazy_execution=1,
                       auto_flush_ops=0, async_flush_ops=0, keep_graph=0):
        yield device


def test_submit_pending_only_selected_roots_and_returns_identity():
    first = jt.array(np.array([1., 2.], dtype="float32")) + 1
    second = jt.array(np.array([3., 4.], dtype="float32")) * 2
    result = jt.submit_pending(first)
    assert result is first
    # The unrelated graph remains lazy until explicitly submitted.
    assert second.location() == "none"
    jt.submit_pending(second, device_sync=True)
    assert np.allclose(first.numpy(), [2., 3.])
    assert np.allclose(second.numpy(), [6., 8.])


def test_submit_pending_rejects_empty_and_non_var_roots():
    with pytest.raises(ValueError, match="at least one"):
        jt.submit_pending()
    with pytest.raises(TypeError, match="Var"):
        jt.submit_pending(object())


def test_ready_strong_sync_does_not_submit_empty_batches_or_siblings(sync_device):
    ready = jt.array(np.array([1., 2.], dtype="float32")) + 1
    ready.sync(False, False)
    sibling = jt.array(np.array([3., 4.], dtype="float32")) * 2
    before = jt.runtime.exec_called
    for _ in range(8):
        ready.sync(False, False)
    assert jt.runtime.exec_called == before
    assert sibling.location() == "none"
    assert ready.location() == ("device" if sync_device == "cuda" else "cpu")
    sibling.sync(False, False)
    assert jt.runtime.exec_called > before
    np.testing.assert_array_equal(ready.numpy(), [2., 3.])
    np.testing.assert_array_equal(sibling.numpy(), [6., 8.])


def test_ready_root_preserves_explicit_device_sync_boundary(sync_device):
    probe = _backend_probe(jt)
    ready = jt.array(np.array([1., 2.], dtype="float32")) + 1
    ready.sync(False, False)
    expected_location = "device" if sync_device == "cuda" else "cpu"
    assert ready.location() == expected_location
    probe.native_backend_probe_install(int(sync_device == "cuda"))
    try:
        before = probe.native_backend_probe_counts()[3]
        ready.sync(False, False)
        assert probe.native_backend_probe_counts()[3] == before
        ready.sync(True, False)
        assert probe.native_backend_probe_counts()[3] > before
        assert ready.location() == expected_location
        before = probe.native_backend_probe_counts()[3]
        # With no pending roots this weak call need not enter the Executor,
        # and its device_sync=False must not introduce a backend device wait.
        ready.sync(False, True)
        assert probe.native_backend_probe_counts()[3] == before
        assert ready.location() == expected_location
    finally:
        probe.native_backend_probe_restore()
    np.testing.assert_array_equal(ready.numpy(), [2., 3.])


def test_weak_sync_with_ready_and_pending_root_submits_older_sibling(sync_device):
    # top_weak_sync's cutoff comes from unfinished requested roots. A finished
    # ready root alone gives max_id=0 and does not promise to submit siblings.
    # use_threading=0 is the existing documented weak-sweep mode (as in
    # test_hold_vars_sync_ptr.py), not a fallback or altered numeric path.
    with jt.flag_scope(use_threading=0):
        ready = jt.array(np.array([1., 2.], dtype="float32")) + 1
        ready.sync(False, False)
        older = jt.array(np.array([3., 4.], dtype="float32")) * 2
        requested = jt.array(np.array([5., 6.], dtype="float32")) + 3
        newer = jt.array(np.array([7., 8.], dtype="float32")) * 4
        assert older.location() == requested.location() == newer.location() == "none"
        before = jt.runtime.exec_called
        jt.sync([ready, requested], False, True)
        assert jt.runtime.exec_called > before
        expected_location = "device" if sync_device == "cuda" else "cpu"
        assert ready.location() == older.location() == requested.location() == expected_location
        assert newer.location() == "none"
        np.testing.assert_array_equal(ready.numpy(), [2., 3.])
        np.testing.assert_array_equal(older.numpy(), [6., 8.])
        np.testing.assert_array_equal(requested.numpy(), [8., 9.])
        newer.sync(False, False)
        np.testing.assert_array_equal(newer.numpy(), [28., 32.])


@pytest.mark.parametrize("include_ready_and_duplicate", [False, True])
def test_batch_holds_survive_planning_and_release(sync_device, include_ready_and_duplicate):
    source = jt.array(np.arange(6, dtype="float32"))
    source.sync(False, False)
    expected_location = "device" if sync_device == "cuda" else "cpu"
    for step in range(3):
        temp = source + step
        first, second = temp * 2, temp + 5
        del temp
        roots = (source, first, first, second) if include_ready_and_duplicate else (first, second)
        jt.submit_pending(*roots, device_sync=True)
        assert first.location() == second.location() == expected_location
        np.testing.assert_array_equal(first.numpy(), (np.arange(6) + step) * 2)
        np.testing.assert_array_equal(second.numpy(), np.arange(6) + step + 5)


def test_ready_kept_root_still_executes_after_scope_exit(sync_device):
    with jt.flag_scope(keep_graph=1):
        ready = jt.array(np.array([1., 2.], dtype="float32")) + 1
        ready.sync(False, False)
    before = jt.runtime.exec_called
    ready.sync(False, False)
    assert jt.runtime.exec_called > before
    np.testing.assert_array_equal(ready.numpy(), [2., 3.])
