import numpy as np
import pytest

import jittor as jt
from _helpers import capability as _test_capability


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


def test_ready_root_preserves_explicit_device_and_weak_syncs(sync_device):
    ready = jt.array(np.array([1., 2.], dtype="float32")) + 1
    ready.sync(False, False)
    sibling = jt.array(np.array([3., 4.], dtype="float32")) * 2
    expected_loc = "device" if sync_device == "cuda" else "cpu"
    for device_sync, weak_sync in [(True, False), (False, True)]:
        ready.sync(device_sync, weak_sync)
        assert ready.location() == expected_loc
        assert sibling.location() == "none"
    np.testing.assert_array_equal(ready.numpy(), [2., 3.])
    np.testing.assert_array_equal(sibling.numpy(), [6., 8.])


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


@pytest.mark.parametrize("device_sync, weak_sync", [(True, False), (False, True)])
def test_explicit_sync_submits_pending_root_without_later_sibling(
        sync_device, device_sync, weak_sync):
    source = jt.array(np.array([1., 2.], dtype="float32"))
    requested = source + 1
    later = source + 4
    assert requested.location() == later.location() == "none"
    before = jt.runtime.exec_called
    requested.sync(device_sync, weak_sync)
    assert jt.runtime.exec_called > before
    assert requested.location() == ("device" if sync_device == "cuda" else "cpu")
    assert later.location() == "none"
    np.testing.assert_array_equal(requested.numpy(), [2., 3.])
    np.testing.assert_array_equal(later.numpy(), [5., 6.])
