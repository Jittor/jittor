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


_ASYNC_PTDS_HANDOFF_REUSE = r"""
import sys
import jittor as jt

jt.flags.use_cuda = 1
dev = jt.current_device()
jt.sync_all(True)

s1 = int(jt.core._cuda_user_stream_create(dev))
tag1 = int(jt.core._cuda_user_stream_owned_tag(dev, s1))
try:
    with jt.no_grad():
        # 1. Warm up compilation, cuBLAS handle, and `handoff_multi_thread` using
        #    ONLY a small shape (64 KiB, small pool only) BEFORE creating `p_u`
        #    or reserving any 24 MiB large segment.
        small = jt.ones((128, 128), dtype="float32")
        small_w = jt.ones((128, 4), dtype="float32")
        small.sync(False, False)
        small_w.sync(False, False)
        warm_worker_batches = 0
        for _ in range(4):
            with jt.flag_scope(async_execution=1, auto_flush_ops=4, auto_flush_bytes=0,
                               async_min_caller_us=0, auto_graph_replay=0,
                               backend_fallback="error"):
                b0 = jt.core.async_exec_batches()
                wa = small.sum(1, keepdims=True)
                wb = wa + small
                del wa
                wc = jt.matmul(wb, small_w)
                del wb
                wd = wc.sum()
                del wc
                wd.sync(False, False)
                if jt.core.async_exec_batches() > b0:
                    warm_worker_batches += 1
                del wd
            with jt.flag_scope(async_execution=0, auto_graph_replay=0,
                               backend_fallback="error"):
                wm = jt.matmul(small.sum(1, keepdims=True) + small, small_w).sum()
                wm.sync(False, False)
                del wm
        jt.sync_all(True)
        if warm_worker_batches == 0:
            print("NO_WORKER")
            sys.exit(0)

        # 2. Hold an unsynced owned user-stream block `p_u` on `s1` throughout.
        prev_s = int(jt.core._cuda_user_stream_get_current(dev))
        jt.core._cuda_user_stream_set_current(dev, s1)
        with jt.flag_scope(async_execution=0, auto_graph_replay=0, backend_fallback="error"):
            u = jt.empty((64 * 1024,), dtype="float32")  # 256 KiB (small pool)
            u.fill_(7.0)
            u.sync(False, False)
            p_u = int(u._mem_ptr_now)
            del u
        jt.core._cuda_user_stream_set_current(dev, prev_s)
        assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_u)) == tag1

        # 3. Allocate a live 24 MiB input (> sfrl_large_block_size_device / 2 so
        #    every 24 MiB request reserves an exact 24 MiB segment!) and record
        #    reserved VRAM BEFORE the first worker-to-main transition at 24 MiB.
        big_shape = (3072, 2048)  # 24 MiB float32
        big_in = jt.ones(big_shape, dtype="float32")
        w_proj = jt.ones((2048, 4), dtype="float32")
        big_in.sync(False, False)
        w_proj.sync(False, False)
        reserved_before_worker = int(jt.core.device_memory_reserved(dev))
        assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_u)) == tag1

        # 4. Run a 4-op batch on the async worker (`auto_flush_ops=4`): `b` is a
        #    24 MiB unfusable intermediate (`matmul` input) with 0 Python refs when
        #    op 4 flushes, so `b` is BOTH allocated and freed ON THE WORKER PTDS
        #    before `backend_compute_stream_release()`.
        with jt.flag_scope(async_execution=1, auto_flush_ops=4, auto_flush_bytes=0,
                           async_min_caller_us=0, auto_graph_replay=0,
                           backend_fallback="error"):
            b0 = jt.core.async_exec_batches()
            a = big_in.sum(1, keepdims=True)
            b = a + big_in
            del a
            c = jt.matmul(b, w_proj)
            del b
            out_scalar = c.sum()
            del c
            out_scalar.sync(False, False)
            assert jt.core.async_exec_batches() > b0, "expected async worker batch for 24 MiB op"
            del out_scalar
        reserved_after_worker = int(jt.core.device_memory_reserved(dev))
        assert reserved_after_worker >= reserved_before_worker + (24 << 20), (
            f"Expected worker to reserve 24 MiB segment: before={reserved_before_worker}, "
            f"after_worker={reserved_after_worker}"
        )
        assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_u)) == tag1

        # 5. Immediately allocate a 24 MiB buffer on main PTDS (WITHOUT `sync_all(True)`).
        #    With verified PTDS handoff transfer, main PTDS reuses the worker's
        #    24 MiB segment with ZERO additional reservation (on unfixed 26f03b4d08,
        #    main PTDS cannot reuse worker's tagged 24 MiB block and reserves +24 MiB!).
        with jt.flag_scope(async_execution=0, auto_graph_replay=0, backend_fallback="error"):
            z = big_in + 1.0
            z.sync(False, False)
            reserved_after_main = int(jt.core.device_memory_reserved(dev))
            del z
        assert reserved_after_main == reserved_after_worker, (
            f"Main PTDS duplicated 24 MiB segment instead of reusing worker PTDS block: "
            f"after_worker={reserved_after_worker}, after_main={reserved_after_main}"
        )
        assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_u)) == tag1

        # Explicit device sync retires `p_u` cleanly.
        jt.sync_all(True)
        assert int(jt.core._sfrl_cached_block_owner_tag(dev, p_u)) == 0
        print(
            f"ASYNC_PTDS_HANDOFF_REUSE_OK before={reserved_before_worker} "
            f"after_worker={reserved_after_worker} after_main={reserved_after_main}"
        )
finally:
    jt.core._cuda_user_stream_destroy(dev, s1)
"""
def test_async_worker_ptds_handoff_reuses_blocks_and_isolates_user_stream():
    """First worker->main PTDS handoff at a fresh 24 MiB size reuses the worker segment without duplication or breaking user-stream isolation."""
    proc = run_python_child(["-c", _ASYNC_PTDS_HANDOFF_REUSE], without_torch_mode=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    if "NO_WORKER" in proc.stdout:
        pytest.skip("no core available to place the async worker on")
    assert "ASYNC_PTDS_HANDOFF_REUSE_OK" in proc.stdout


_ASYNC_STORAGE_ADDR_AFTER_USER_STREAM = r"""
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

shape = (2048, 2048)
dev = jt.current_device()
dst = jt.zeros((shape[0],), dtype="float32")
dst.sync(True, False)
dst_ptr = int(dst._storage_address)
nbytes = shape[0] * 4

s1 = int(jt.core._cuda_user_stream_create(dev))
try:
    jt.sync_all(True)
    with jt.no_grad():
        buf = jt.core._cuda_fast_empty(shape, "float32", jt.Var, dev)
        assert buf is not None
        host = np.full(shape, 1.0, dtype=np.float32)
        buf._write_inplace(host)
        side_in = jt.ones((256, 256), dtype="float32")
        side_in.sync(True, False)

        # Warm up both threads so `handoff_multi_thread` is initialized.
        with jt.flag_scope(async_execution=1, auto_flush_ops=1, auto_flush_bytes=0,
                           async_min_caller_us=0, auto_graph_replay=0,
                           backend_fallback="error"):
            w0 = (buf * 1.0 + 0.0).sum(1)
            w0.sync(False, False)
            del w0
        with jt.flag_scope(async_execution=0, auto_graph_replay=0, backend_fallback="error"):
            m0 = side_in.sum(1)
            m0.sync(False, False)
            del m0
        jt.sync_all(True)

        worker_batches = 0
        for i in range(1, 17):
            host.fill(float(i))
            buf._write_inplace(host)

            # 1. Submit `out` to the async worker via `auto_flush_ops=1` WITHOUT
            #    calling `out.sync(False, False)` on main PTDS, so main PTDS has NOT
            #    acquired the worker's PTDS event yet.
            before = jt.core.async_exec_batches()
            with jt.flag_scope(async_execution=1, auto_flush_ops=1, auto_flush_bytes=0,
                               async_min_caller_us=0, auto_graph_replay=0,
                               backend_fallback="error"):
                out = buf.sum(1)

            # 2. Immediately switch to owned user stream `s1` BEFORE any main-PTDS
            #    acquisition: running `side_out` on `s1` drains the worker's host
            #    submission and acquires+releases on `s1` (leaving main PTDS still
            #    unacquired against the worker's PTDS event!).
            prev_s = int(jt.core._cuda_user_stream_get_current(dev))
            jt.core._cuda_user_stream_set_current(dev, s1)
            with jt.flag_scope(async_execution=0, auto_graph_replay=0, backend_fallback="error"):
                side_out = side_in.sum(1)
                side_out.sync(False, False)
                del side_out
            jt.core._cuda_user_stream_set_current(dev, prev_s)
            if jt.core.async_exec_batches() > before:
                worker_batches += 1

            # 3. `_storage_address` is the VERY FIRST main-PTDS operation after `out`
            #    was produced on the worker and `s1` released on main thread: it MUST
            #    still wait on the worker's PTDS event!
            src_ptr = int(out._storage_address)
            assert src_ptr != 0
            rc = driver.cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, nbytes, CU_STREAM_PER_THREAD)
            assert rc == 0, f"cuMemcpyDtoDAsync_v2 failed: {rc}"
            rc = driver.cuStreamSynchronize(CU_STREAM_PER_THREAD)
            assert rc == 0, f"cuStreamSynchronize failed: {rc}"
            np.testing.assert_array_equal(
                dst.numpy(), np.full((shape[0],), float(i * shape[1]), dtype=np.float32)
            )
            del out

        if worker_batches == 0:
            print("NO_WORKER")
            sys.exit(0)
        print(f"ASYNC_STORAGE_ADDR_AFTER_USER_STREAM_OK batches={worker_batches}")
finally:
    jt.core._cuda_user_stream_destroy(dev, s1)
"""


def test_storage_address_after_intervening_user_stream_on_main_thread():
    """`_storage_address` on main PTDS still waits on worker PTDS after an intervening main-thread user-stream release."""
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        pytest.skip(f"libcuda.so.1 unavailable: {exc}")
    proc = run_python_child(["-c", _ASYNC_STORAGE_ADDR_AFTER_USER_STREAM], without_torch_mode=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    if "NO_WORKER" in proc.stdout:
        pytest.skip("no core available to place the async worker on")
    assert "ASYNC_STORAGE_ADDR_AFTER_USER_STREAM_OK" in proc.stdout


_ASYNC_WORKER_TO_CAPTURE_PEAK_VRAM = r"""
import sys
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1
dev = jt.current_device()
jt.sync_all(True)

with jt.no_grad():
    # Initialize `handoff_multi_thread` and cuBLAS on a small shape first.
    small = jt.ones((128, 128), dtype="float32")
    small_w = jt.ones((128, 4), dtype="float32")
    small.sync(False, False)
    small_w.sync(False, False)
    warm_batches = 0
    for _ in range(4):
        with jt.flag_scope(async_execution=1, auto_flush_ops=4, auto_flush_bytes=0,
                           async_min_caller_us=0, auto_graph_replay=0,
                           backend_fallback="error"):
            b0 = jt.core.async_exec_batches()
            wa = small.sum(1, keepdims=True)
            wb = wa + small
            del wa
            wc = jt.matmul(wb, small_w)
            del wb
            wd = wc.sum()
            del wc
            wd.sync(False, False)
            if jt.core.async_exec_batches() > b0:
                warm_batches += 1
            del wd
        with jt.flag_scope(async_execution=0, auto_graph_replay=0, backend_fallback="error"):
            m = jt.matmul(small.sum(1, keepdims=True) + small, small_w).sum()
            m.sync(False, False)
            del m
    jt.sync_all(True)
    if warm_batches == 0:
        print("NO_WORKER")
        sys.exit(0)

    # Step 0: async worker PTDS runs a real 24 MiB unfusable intermediate freed ON
    # THE WORKER before release (`auto_flush_ops=4`), mirroring `point_transformer_infer`.
    x = jt.ones((3072, 2048), dtype="float32")  # 24 MiB
    w_proj = jt.ones((2048, 4), dtype="float32")
    x.sync(False, False)
    w_proj.sync(False, False)
    res_base = int(jt.core.device_memory_reserved(dev))

    with jt.flag_scope(async_execution=1, auto_flush_ops=4, auto_flush_bytes=0,
                       async_min_caller_us=0, auto_graph_replay=0,
                       backend_fallback="error"):
        b0 = jt.core.async_exec_batches()
        a = x.sum(1, keepdims=True)
        b = a + x
        del a
        c = jt.matmul(b, w_proj)
        del b
        s0 = c.sum()
        del c
        s0.sync(False, False)
        assert jt.core.async_exec_batches() > b0
        expected_val = float(s0.item())
        del s0
    res_step0 = int(jt.core.device_memory_reserved(dev))
    assert res_step0 >= res_base + (24 << 20), (
        f"Expected step 0 to reserve 24 MiB intermediate: base={res_base}, step0={res_step0}"
    )

    # Step 1: main PTDS runs the same workload WITHOUT device sync -> reuses worker's 24 MiB segment.
    with jt.flag_scope(async_execution=0, auto_graph_replay=0, backend_fallback="error"):
        s1 = jt.matmul(x.sum(1, keepdims=True) + x, w_proj).sum()
        s1.sync(False, False)
        del s1
    res_step1 = int(jt.core.device_memory_reserved(dev))
    assert res_step1 == res_step0, (
        f"Step 1 duplicated worker segments before capture: step0={res_step0}, step1={res_step1}"
    )

    # Step 2: real explicit CUDA graph capture + replay launch on main PTDS,
    # verifying actual graph creation/launch, exact numerical output, and bounded
    # peak reserved & peak allocated VRAM across capture+replay.
    jt.sync_all(True)
    jt.core.reset_device_memory_peak(dev)
    launches_before = int(jt.core.graph_launch_count())
    with jt.flag_scope(async_execution=0, auto_flush_ops=0, auto_graph_replay=0,
                       backend_fallback="error"):
        s2 = jt.matmul(x.sum(1, keepdims=True) + x, w_proj).sum()
        assert jt.core.graph_capture_begin(), "expected CUDA graph capture to begin"
        try:
            jt.sync([s2], False, False)
        finally:
            graph = jt.core.graph_capture_end()
    assert graph, "expected non-null captured CUDA graph"
    try:
        jt.core.graph_launch(graph)
        jt.sync_all(True)
        got_val = float(s2.item())
        assert np.isclose(got_val, expected_val, rtol=1e-4, atol=1e-2), (
            f"Captured graph output mismatch: got={got_val}, expected={expected_val}"
        )
        launches_after = int(jt.core.graph_launch_count())
        assert launches_after > launches_before, (
            f"Expected graph launch count to increase: before={launches_before}, after={launches_after}"
        )
        peak_reserved = int(jt.core.device_memory_reserved_peak(dev))
        peak_allocated = int(jt.core.device_memory_peak(dev))
        # Live working set during capture is x (24 MiB) + intermediate b (24 MiB) + small tensors (~2 MiB).
        assert peak_reserved <= res_step0 + (4 << 20), (
            f"Capture peak reserved VRAM grew beyond step0: step0={res_step0}, peak_reserved={peak_reserved}"
        )
        assert peak_allocated <= res_step0 + (4 << 20), (
            f"Capture peak allocated VRAM exceeded expected working set: step0={res_step0}, peak_allocated={peak_allocated}"
        )
    finally:
        jt.core.graph_release(graph)
        del s2
    print(
        f"ASYNC_WORKER_TO_CAPTURE_OK step0={res_step0} step1={res_step1} "
        f"peak_res={peak_reserved} peak_alloc={peak_allocated} launches={launches_after - launches_before}"
    )
"""


def test_async_worker_handoff_before_cuda_graph_capture_bounds_peak_vram():
    """Worker->main PTDS handoff followed by explicit CUDA graph capture+replay bounds peak reserved and allocated VRAM."""
    if not jt.graph_capture_supported():
        pytest.skip("CUDA graph capture unsupported")
    proc = run_python_child(["-c", _ASYNC_WORKER_TO_CAPTURE_PEAK_VRAM], without_torch_mode=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    if "NO_WORKER" in proc.stdout:
        pytest.skip("no core available to place the async worker on")
    assert "ASYNC_WORKER_TO_CAPTURE_OK" in proc.stdout


_ASYNC_STORAGE_ADDR_LAZY_VIEW = r"""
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
dev = jt.current_device()
dst = jt.zeros((shape[0],), dtype="float32")
dst.sync(True, False)
dst_ptr = int(dst._storage_address)
nbytes = shape[0] * 4
jt.sync_all(True)

with jt.flag_scope(async_execution=1, auto_flush_ops=1, auto_flush_bytes=0,
                   async_min_caller_us=0, auto_graph_replay=0,
                   eager_storage_views=0, backend_fallback="error"), jt.no_grad():
    buf = jt.core._cuda_fast_empty(shape, "float32", jt.Var, dev)
    assert buf is not None
    host = np.full(shape, 1.0, dtype=np.float32)
    buf._write_inplace(host)

    worker_batches = 0
    for i in range(1, 17):
        host.fill(float(i))
        buf._write_inplace(host)
        before = jt.core.async_exec_batches()
        # Produced on the async worker PTDS; NEVER independently synced on main PTDS.
        x = buf.sum(1)
        # Disable auto-flush around reshape construction so `y` is guaranteed to
        # remain a pending lazy StorageView (`not y.is_finished`) before
        # `y._storage_address` resolves it via `FastMode::StorageView`.
        with jt.flag_scope(auto_flush_ops=0):
            # Use `jt.origin_reshape` (direct `ReshapeOp`, bypassing `_fast_view`)
            # so `y` is a genuine pending lazy StorageView under `eager_storage_views=0`.
            y = jt.origin_reshape(x, (shape[0], 1))
        assert not y.is_finished, "expected reshape view to remain pending before _storage_address"
        src_ptr = int(y._storage_address)
        assert src_ptr != 0
        if jt.core.async_exec_batches() > before:
            worker_batches += 1
        rc = driver.cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, nbytes, CU_STREAM_PER_THREAD)
        assert rc == 0, f"cuMemcpyDtoDAsync_v2 failed: {rc}"
        rc = driver.cuStreamSynchronize(CU_STREAM_PER_THREAD)
        assert rc == 0, f"cuStreamSynchronize failed: {rc}"
        np.testing.assert_array_equal(
            dst.numpy(), np.full((shape[0],), float(i * shape[1]), dtype=np.float32)
        )
        del y, x

    if worker_batches == 0:
        print("NO_WORKER")
        sys.exit(0)
    print(f"ASYNC_STORAGE_ADDR_LAZY_VIEW_OK batches={worker_batches}")
"""


def test_storage_address_lazy_storage_view_acquires_worker_stream():
    """`_storage_address` on a pending lazy StorageView (`eager_storage_views=0`) must acquire the worker compute stream."""
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        pytest.skip(f"libcuda.so.1 unavailable: {exc}")
    proc = run_python_child(["-c", _ASYNC_STORAGE_ADDR_LAZY_VIEW], without_torch_mode=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    if "NO_WORKER" in proc.stdout:
        pytest.skip("no core available to place the async worker on")
    assert "ASYNC_STORAGE_ADDR_LAZY_VIEW_OK" in proc.stdout



_RECORD_STREAM_FIFO_MULTI_STREAM_SAFETY = r"""
import numpy as np
import jittor as jt
import torch

jt.flags.use_cuda = 1
dev = torch.device("cuda:0")

# 1. Multi-stream record_stream safety: establish explicit producer->consumer
#    stream waits so s1 and s2 safely read `src`, record BOTH streams on `src`,
#    drop `src`, and aggressively clobber same-sized allocations on default stream
#    while s2 is still queued.
s1 = torch.cuda.Stream(device=dev)
s2 = torch.cuda.Stream(device=dev)
big_a = torch.randn((1536, 1536), device=dev)
big_b = torch.randn((1536, 1536), device=dev)
torch.cuda.synchronize()

for step in range(4):
    src = torch.full((256, 256), float(step + 1), device=dev)
    ready_ev = torch.cuda.Event()
    ready_ev.record(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s1):
        s1.wait_event(ready_ev)
        out1 = src + 1.0
        src.record_stream(s1)
    with torch.cuda.stream(s2):
        s2.wait_event(ready_ev)
        tmp = torch.matmul(big_a, big_b)
        tmp = torch.matmul(tmp, big_b)
        out2 = src + 2.0 + tmp[:256, :256] * 0.0
        src.record_stream(s2)
    del src
    clobbers = [torch.full((256, 256), -999.0, device=dev) for _ in range(8)]
    torch.cuda.synchronize()
    np.testing.assert_allclose(out1.cpu().numpy(), np.full((256, 256), float(step + 2), dtype=np.float32))
    np.testing.assert_allclose(out2.cpu().numpy(), np.full((256, 256), float(step + 3), dtype=np.float32))
    del clobbers, out1, out2, tmp

# 2. Genuine cross-stream FIFO stress: allocate tensors on default stream
#    (owner_stream != s2), synchronize producer->s2, consume + record_stream(s2),
#    drop them so all 150 enter pending_event_queues, then churn default stream
#    across 3 batches and verify tight bounded reserved VRAM (no leaked batches).
jt.sync_all(True)
jt.gc()
res_baseline = None
for batch in range(3):
    tensors = [torch.full((4096,), float(batch + 1), device=dev) for _ in range(150)]
    prod_ev = torch.cuda.Event()
    prod_ev.record(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s2):
        s2.wait_event(prod_ev)
        busy = torch.matmul(big_a, big_b)
        busy = torch.matmul(busy, big_b)
        acc = torch.zeros((4096,), device=dev)
        for t in tensors:
            acc = acc + t
            t.record_stream(s2)
    del t, tensors
    for _ in range(150):
        x = torch.empty((8192,), device=dev)
        del x
    torch.cuda.synchronize()
    np.testing.assert_allclose(acc.cpu().numpy(), np.full((4096,), float((batch + 1) * 150), dtype=np.float32))
    del acc, busy
    jt.sync_all(True)
    jt.gc()
    cur_res = torch.cuda.memory_reserved()
    if res_baseline is None:
        res_baseline = cur_res
    else:
        assert cur_res <= res_baseline + (4 << 20), (
            f"VRAM grew across FIFO batches (batch={batch}): baseline={res_baseline}, cur={cur_res}"
        )
print(f"RECORD_STREAM_FIFO_OK res_baseline={res_baseline} cur_res={cur_res}")
"""


def test_record_stream_fifo_event_draining_and_multi_stream_correctness():
    """Per-stream FIFO pending-event draining preserves multi-stream record_stream safety and bounds VRAM."""
    proc = run_python_child(
        ["-c", _RECORD_STREAM_FIFO_MULTI_STREAM_SAFETY],
        env={"JITTOR_TORCH_SHIM": "1", "REAL_TORCH_SITE": ""},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "RECORD_STREAM_FIFO_OK" in proc.stdout
