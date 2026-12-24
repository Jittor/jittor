"""Regression tests for SFRL stream-block retirement on fast sync_all/sync paths
and compute-stream handoff in `VarHolder::storage_address()`.

Verifies that:
- When no pending graph work exists (so `sync_all(True)` and `sync([v], True, ...)`
  take their fast device-synchronization paths in `src/core/var_holder.cc`), a
  verified device-wide sync retires tracked owned-stream, quarantined
  external-stream (`kStreamMulti`), and `record_stream` pending-event blocks
  through the captured epoch.
- `device_sync=False` and `_storage_address` leave stream isolation intact
  without forcing a device-wide synchronize.
- `_storage_address` on an async-worker-produced tensor acquires the worker's
  compute stream onto the caller thread's PTDS before returning the pointer.
"""

import contextlib
import ctypes
import gc
import pytest

import jittor as jt
from _helpers.child_process import run_python_child


pytestmark = pytest.mark.cuda

_K_STREAM_MULTI = (1 << 64) - 1


@pytest.fixture(autouse=True)
def _require_cuda_stream_runtime():
    if not getattr(jt.compiler, "has_cuda", False):
        pytest.skip("CUDA backend required")
    required = (
        "_cuda_user_stream_create",
        "_cuda_user_stream_destroy",
        "_cuda_user_stream_set_current",
        "_cuda_user_stream_get_current",
        "_cuda_user_stream_owned_tag",
        "_sfrl_cached_block_owner_tag",
        "_has_pending_graph",
    )
    for name in required:
        if not hasattr(jt.core, name):
            pytest.skip(f"missing jt.core.{name}")


@contextlib.contextmanager
def _managed_user_stream(dev):
    stream = int(jt.core._cuda_user_stream_create(dev))
    assert stream != 0
    try:
        yield stream
    finally:
        jt.core._cuda_user_stream_destroy(dev, stream)


@contextlib.contextmanager
def _user_stream_scope(dev, stream_handle):
    prev = int(jt.core._cuda_user_stream_get_current(dev))
    jt.core._cuda_user_stream_set_current(dev, int(stream_handle))
    try:
        yield
    finally:
        jt.core._cuda_user_stream_set_current(dev, prev)


@contextlib.contextmanager
def _external_cuda_stream():
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        pytest.skip(f"libcuda.so.1 unavailable: {exc}")
    driver.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    driver.cuStreamCreate.restype = ctypes.c_int
    driver.cuStreamDestroy_v2.argtypes = [ctypes.c_void_p]
    driver.cuStreamDestroy_v2.restype = ctypes.c_int
    raw = ctypes.c_void_p()
    rc = driver.cuStreamCreate(ctypes.byref(raw), 1)  # CU_STREAM_NON_BLOCKING
    assert rc == 0 and raw.value, f"cuStreamCreate failed with rc={rc}"
    try:
        yield int(raw.value)
    finally:
        rc_destroy = driver.cuStreamDestroy_v2(raw)
        assert rc_destroy == 0, f"cuStreamDestroy_v2 failed with rc={rc_destroy}"


def _alloc_and_free_on_stream(dev, stream_handle, numel, fill_val):
    with _user_stream_scope(dev, stream_handle):
        t = jt.empty((numel,), dtype="float32")
        t.fill_(fill_val)
        t.sync(False, False)
        ptr = int(t._mem_ptr_now)
        assert ptr != 0
        del t
    return ptr


def _drain_pending_graph():
    jt.sync_all(True)
    assert not jt.core._has_pending_graph()


def test_empty_graph_sync_all_true_retires_owned_streams_and_reuses_vram():
    """Fast `sync_all(True)` with an empty graph retires owned-stream blocks."""
    with jt.flag_scope(use_cuda=1):
        dev = jt.current_device()
        _drain_pending_graph()
        with contextlib.ExitStack() as stack:
            s1 = stack.enter_context(_managed_user_stream(dev))
            s2 = stack.enter_context(_managed_user_stream(dev))
            tag1 = int(jt.core._cuda_user_stream_owned_tag(dev, s1))
            assert tag1 not in (0, _K_STREAM_MULTI)

            numel = 1024 * 1024  # 4 MiB
            p1 = _alloc_and_free_on_stream(dev, s1, numel, 1.0)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p1)) == tag1

            # Non-blocking sync_all(False) must preserve stream isolation.
            assert not jt.core._has_pending_graph()
            jt.sync_all(False)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p1)) == tag1

            # Fast-path device sync with empty graph must retire the block to kStreamAny (0).
            assert not jt.core._has_pending_graph()
            jt.sync_all(True)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p1)) == 0

            # Stream s2 can now immediately reuse the retired block.
            with _user_stream_scope(dev, s2):
                reused = jt.empty((numel,), dtype="float32")
                reused.fill_(2.0)
                reused.sync(False, False)
                assert int(reused._mem_ptr_now) == p1
                del reused
            jt.sync_all(True)


def test_materialized_var_sync_true_retires_owned_stream_blocks():
    """Fast `sync([v], True, False)` on a materialized var retires owned-stream blocks."""
    with jt.flag_scope(use_cuda=1):
        dev = jt.current_device()
        sentinel = jt.ones((64,), dtype="float32")
        sentinel.sync(True, False)
        _drain_pending_graph()

        with _managed_user_stream(dev) as s1:
            tag1 = int(jt.core._cuda_user_stream_owned_tag(dev, s1))
            numel = 512 * 1024  # 2 MiB
            for weak_sync in (False, True):
                p_own = _alloc_and_free_on_stream(dev, s1, numel, 3.0)
                assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_own)) == tag1

                # Non-blocking sync on materialized sentinel must not retire stream blocks.
                assert not jt.core._has_pending_graph()
                jt.sync([sentinel], False, weak_sync)
                assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_own)) == tag1

                # Fast-path device sync on already-materialized sentinel retires owned block.
                assert not jt.core._has_pending_graph()
                jt.sync([sentinel], True, weak_sync)
                assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_own)) == 0
            del sentinel
            jt.sync_all(True)


def test_external_stream_quarantine_retired_by_fast_sync_all_and_var_sync():
    """Fast `sync_all(True)` and materialized `v.sync(True, False)` retire `kStreamMulti` blocks."""
    with jt.flag_scope(use_cuda=1):
        dev = jt.current_device()
        sentinel = jt.ones((64,), dtype="float32")
        sentinel.sync(True, False)
        _drain_pending_graph()

        with _external_cuda_stream() as ext_handle:
            numel = 512 * 1024  # 2 MiB

            p_ext1 = _alloc_and_free_on_stream(dev, ext_handle, numel, 4.0)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_ext1)) == _K_STREAM_MULTI
            assert not jt.core._has_pending_graph()
            jt.sync_all(False)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_ext1)) == _K_STREAM_MULTI
            assert not jt.core._has_pending_graph()
            jt.sync_all(True)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_ext1)) == 0

            p_ext2 = _alloc_and_free_on_stream(dev, ext_handle, numel, 5.0)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_ext2)) == _K_STREAM_MULTI
            assert not jt.core._has_pending_graph()
            sentinel.sync(False, False)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_ext2)) == _K_STREAM_MULTI
            assert not jt.core._has_pending_graph()
            sentinel.sync(True, False)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_ext2)) == 0

            del sentinel
            jt.sync_all(True)


def test_empty_graph_sync_all_true_retires_record_stream_pending_event_blocks():
    """Fast `sync_all(True)` retires blocks held in pending-event lists via `record_stream`."""
    if not hasattr(jt.core, "_cuda_record_var_stream"):
        pytest.skip("missing jt.core._cuda_record_var_stream")
    with jt.flag_scope(use_cuda=1):
        dev = jt.current_device()
        _drain_pending_graph()
        with contextlib.ExitStack() as stack:
            s1 = stack.enter_context(_managed_user_stream(dev))
            s2 = stack.enter_context(_managed_user_stream(dev))
            numel = 512 * 1024  # 2 MiB
            with _user_stream_scope(dev, s1):
                t = jt.empty((numel,), dtype="float32")
                t.fill_(5.0)
                t.sync(False, False)
                ptr = int(t._mem_ptr_now)
                assert ptr != 0
                jt.core._cuda_record_var_stream(t, s2)
                del t

            # Multi-stream recorded block must be held under kStreamMulti until retired.
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, ptr)) == _K_STREAM_MULTI
            assert not jt.core._has_pending_graph()
            jt.sync_all(True)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, ptr)) == 0


def test_fast_sync_preserves_post_sync_stream_tags_and_bounds_reserved_vram():
    """Post-sync frees keep their stream tag, and repeated stream switches bound reserved VRAM."""
    with jt.flag_scope(use_cuda=1):
        dev = jt.current_device()
        _drain_pending_graph()
        with contextlib.ExitStack() as stack:
            s1 = stack.enter_context(_managed_user_stream(dev))
            s2 = stack.enter_context(_managed_user_stream(dev))
            tag1 = int(jt.core._cuda_user_stream_owned_tag(dev, s1))
            tag2 = int(jt.core._cuda_user_stream_owned_tag(dev, s2))
            numel = 1024 * 1024  # 4 MiB

            # Allocate live tensor on s2, prune finished holders without retiring stream tags,
            # free tensor on s1, run fast sync_all(True), then free s2 tensor.
            with _user_stream_scope(dev, s2):
                live_s2 = jt.empty((numel,), dtype="float32")
                live_s2.fill_(2.0)
                live_s2.sync(False, False)
                p_live = int(live_s2._mem_ptr_now)
            jt.sync_all(False)

            p_pre = _alloc_and_free_on_stream(dev, s1, numel, 1.0)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_pre)) == tag1

            assert not jt.core._has_pending_graph()
            jt.sync_all(True)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_pre)) == 0

            # Freeing live_s2 AFTER sync_all(True) must carry tag2, not be prematurely cleared.
            with _user_stream_scope(dev, s2):
                del live_s2
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_live)) == tag2
            assert not jt.core._has_pending_graph()
            jt.sync_all(True)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_live)) == 0

            # Repeated alternating-stream allocate/free + empty-graph sync_all(True) must reuse VRAM.
            baseline_reserved = int(jt.core.device_memory_reserved(dev))
            for i in range(12):
                st = s1 if (i % 2 == 0) else s2
                p = _alloc_and_free_on_stream(dev, st, numel, float(i))
                assert not jt.core._has_pending_graph()
                jt.sync_all(True)
                assert int(jt.core._sfrl_cached_block_owner_tag(dev, p)) == 0
            after_reserved = int(jt.core.device_memory_reserved(dev))
            assert after_reserved <= baseline_reserved + (8 << 20), (
                f"Reserved VRAM grew across empty-graph sync_all(True) cycles: "
                f"before={baseline_reserved}, after={after_reserved}"
            )
            gc.collect()


def test_storage_address_does_not_device_sync_or_retire_stream_blocks():
    """Reading `_storage_address` materializes on stream without a device-wide sync."""
    with jt.flag_scope(use_cuda=1):
        dev = jt.current_device()
        warm = jt.ones((32,), dtype="float32")
        warm.sync(True, False)
        del warm
        _drain_pending_graph()

        with _managed_user_stream(dev) as s1:
            tag1 = int(jt.core._cuda_user_stream_owned_tag(dev, s1))
            numel = 512 * 1024  # 2 MiB
            p_own = _alloc_and_free_on_stream(dev, s1, numel, 3.0)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_own)) == tag1

            # Querying `_storage_address` on both a finished and a genuinely pending tensor
            # must return valid device addresses without retiring unsynced stream blocks.
            fin = jt.ones((64,), dtype="float32")
            fin.sync(False, False)
            assert fin.is_finished
            assert int(fin._storage_address) == int(fin._mem_ptr_now)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_own)) == tag1

            pend = fin + 1.0
            assert not pend.is_finished, "expected lazy pending tensor before _storage_address"
            addr = int(pend._storage_address)
            assert addr != 0 and addr == int(pend._mem_ptr_now)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_own)) == tag1

            # Explicit device sync retires the block cleanly.
            jt.sync_all(True)
            assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_own)) == 0
            del fin, pend
            jt.sync_all(True)


_ASYNC_STORAGE_ADDR_HANDOFF = r"""
import ctypes
import sys
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1
driver = ctypes.CDLL("libcuda.so.1")
driver.cuMemcpyDtoDAsync_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
driver.cuMemcpyDtoDAsync_v2.restype = ctypes.c_int
driver.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
driver.cuStreamSynchronize.restype = ctypes.c_int
CU_STREAM_PER_THREAD = ctypes.c_void_p(2)

shape = (1024, 1024)
device = jt.current_device()
dst = jt.zeros((shape[0],), dtype="float32")
dst.sync(True, False)
dst_ptr = int(dst._storage_address)
nbytes = shape[0] * 4
jt.sync_all(True)

with jt.flag_scope(async_execution=1, auto_flush_ops=1, auto_flush_bytes=0,
                   async_min_caller_us=0, auto_graph_replay=0,
                   backend_fallback="error"), jt.no_grad():
    buf = jt.core._cuda_fast_empty(shape, "float32", jt.Var, device)
    assert buf is not None
    host = np.full(shape, 1.0, dtype=np.float32)
    buf._write_inplace(host)

    worker_batches = 0
    for i in range(1, 17):
        host.fill(float(i))
        buf._write_inplace(host)
        before = jt.core.async_exec_batches()
        # Triggers auto_flush_ops=1 -> submitted on the async worker's PTDS.
        out = buf.sum(1)
        # Immediately observe pointer via `_storage_address` WITHOUT `sync_all(True)`.
        # This exercises `VarHolder::storage_address()` -> `sync(false, false)` and
        # must acquire the worker's compute stream onto the caller's PTDS.
        src_ptr = int(out._storage_address)
        assert src_ptr != 0
        if jt.core.async_exec_batches() > before:
            worker_batches += 1
        # Consume `src_ptr` immediately on the caller thread's PTDS.
        rc = driver.cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, nbytes, CU_STREAM_PER_THREAD)
        assert rc == 0, f"cuMemcpyDtoDAsync_v2 failed: {rc}"
        rc = driver.cuStreamSynchronize(CU_STREAM_PER_THREAD)
        assert rc == 0, f"cuStreamSynchronize failed: {rc}"
        np.testing.assert_array_equal(dst.numpy(), np.full((shape[0],), float(i * shape[1]), dtype=np.float32))

    if worker_batches == 0:
        print("NO_WORKER")
        sys.exit(0)
print(f"ASYNC_STORAGE_ADDR_HANDOFF_OK batches={worker_batches}")
"""


def test_storage_address_acquires_async_worker_compute_stream():
    """`_storage_address` on an async-worker-produced tensor must order reads on caller PTDS."""
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        pytest.skip(f"libcuda.so.1 unavailable: {exc}")
    proc = run_python_child(["-c", _ASYNC_STORAGE_ADDR_HANDOFF], without_torch_mode=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    if "NO_WORKER" in proc.stdout:
        pytest.skip("no core available to place the async worker on")
    assert "ASYNC_STORAGE_ADDR_HANDOFF_OK" in proc.stdout
