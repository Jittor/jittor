"""Regression tests for CUDA fast step replay CoW stream ordering and RAII snapshot release."""

import threading

import numpy as np
import pytest
import torch

import jittor as jt
import jittor_utils
from _helpers.child_process import run_child_script


_HAS_NVIDIA_CUDA = (
    torch.cuda.is_available()
    and bool(getattr(jt.compiler, "is_cuda", False))
)

_SHAPE = (256, 256)
_SPIN_CYCLES = 180_000_000
_PROBE_MOD = None


def _probe():
    global _PROBE_MOD
    if _PROBE_MOD is None:
        _PROBE_MOD = jittor_utils.compile_module(
            r"""
#include "core/var.h"
#include "core/var_holder.h"
#include "runtime/backend_streams.h"
namespace jittor {
EXTERN_LIB void test_arm_cuda_step_snapshot_copy_fail_once(int armed);
// @pyjt(raw_mem_ptr)
int64 raw_mem_ptr(VarHolder* h) {
    return (h && h->var) ? reinterpret_cast<int64>(h->var->mem_ptr) : 0;
}
// @pyjt(compute_stream_owned_here)
bool compute_stream_owned_here() {
    return backend_compute_stream_owned_here();
}
// @pyjt(arm_snapshot_copy_fail_once)
void arm_snapshot_copy_fail_once(int armed) {
    test_arm_cuda_step_snapshot_copy_fail_once(armed);
}
}
""",
            jt.compiler.cc_flags + " " + jt.compiler.opt_flags,
        )
    return _PROBE_MOD


def _gpu_delay_copy(x):
    """Single-block GPU spin kernel (~60-120ms) that copies x -> dst on active stream."""
    return jt.code(
        x.shape,
        x.dtype,
        [x],
        cuda_header=f"""
        __global__ void jt_step_replay_spin_copy(const float* __restrict__ src,
                                                  float* __restrict__ dst,
                                                  int n) {{
            if (blockIdx.x == 0 && threadIdx.x == 0) {{
                unsigned long long start = clock64();
                while (clock64() - start < {_SPIN_CYCLES}ULL) {{}}
            }}
            __syncthreads();
            for (int i = threadIdx.x; i < n; i += blockDim.x) {{
                dst[i] = src[i];
            }}
        }}
        """,
        cuda_src="jt_step_replay_spin_copy<<<1, 256>>>(in0_p, out_p, (int)out->num);",
    )


def _warmup_fast_runner(runner, *, disable_pool):
    last_tx = None
    for val in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        tx = torch.full(_SHAPE, val, device="cuda", dtype=torch.float32)
        tx.sync()
        torch.compiler.cudagraph_mark_step_begin()
        out = runner(tx)
        out.sync()
        del out
        last_tx = tx
    torch.cuda.synchronize()
    assert runner._fast_replay is not None, "expected fast CUDA step replay capsule after warmup"
    if disable_pool:
        saved_pool = runner._pool
        try:
            runner._pool = None
            runner._build_fast_replay(runner._capture, (last_tx,), {})
        finally:
            runner._pool = saved_pool
        assert runner._fast_replay is not None, "expected rebuilt unpooled fast replay capsule"
    del last_tx


def _ensure_multi_thread_handoff_active():
    """Ensure process-wide compute stream handoff has already entered multi-thread mode."""
    errors = []

    def _touch():
        try:
            torch.cuda.set_device(0)
            torch.cuda.synchronize()
            tmp = torch.full((4, 4), 1.0, device="cuda", dtype=torch.float32)
            tmp.sync()
            torch.cuda.synchronize()
        except BaseException as exc:
            errors.append(exc)

    th = threading.Thread(target=_touch)
    th.start()
    th.join(timeout=30.0)
    assert not th.is_alive(), "handoff warmup thread hung"
    if errors:
        raise errors[0]


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="NVIDIA CUDA required")
def test_fast_step_replay_user_stream_cow_order():
    # Case A: replay with pool_handle=0 while a non-default user stream is active.
    # CoW detachment must execute inside StreamScope + LegacyPerThreadStreamRelayScope
    # on PTDS so it waits for the preceding delayed PTDS graph replay to finish.
    probe = _probe()
    t0 = torch.full(_SHAPE, 100.0, device="cuda", dtype=torch.float32)
    t1 = torch.full(_SHAPE, 200.0, device="cuda", dtype=torch.float32)
    t2 = torch.full(_SHAPE, 300.0, device="cuda", dtype=torch.float32)
    jt.sync([t0, t1, t2], True)

    user_stream = torch.cuda.Stream()
    runner = torch.compile(_gpu_delay_copy, mode="reduce-overhead")
    try:
        with torch.no_grad():
            _warmup_fast_runner(runner, disable_pool=True)
            torch.compiler.cudagraph_mark_step_begin()
            y0 = runner(t0)
            torch.cuda.synchronize()
            ptr_graph = probe.raw_mem_ptr(y0)
            assert ptr_graph != 0
            del y0

            # Launch delayed PTDS replay writing 200.0 into the fixed graph output.
            torch.compiler.cudagraph_mark_step_begin()
            y1 = runner(t1)
            assert probe.raw_mem_ptr(y1) == ptr_graph

            # Immediately replay on a non-default user stream while PTDS is still running.
            with torch.cuda.stream(user_stream):
                torch.compiler.cudagraph_mark_step_begin()
                y2 = runner(t2)
            assert probe.raw_mem_ptr(y1) != ptr_graph
            torch.cuda.synchronize()

            np.testing.assert_allclose(y1.cpu().numpy(), 200.0, rtol=1e-5)
            np.testing.assert_allclose(y2.cpu().numpy(), 300.0, rtol=1e-5)
    finally:
        runner.invalidate()


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="NVIDIA CUDA required")
def test_fast_step_replay_cross_thread_cow_order():
    # Case B: another host thread replays while the creating thread's delayed PTDS
    # graph replay is still in flight. CoW detachment must occur after StreamScope
    # acquires the cross-thread compute stream handoff.
    t0 = torch.full(_SHAPE, 100.0, device="cuda", dtype=torch.float32)
    t1 = torch.full(_SHAPE, 200.0, device="cuda", dtype=torch.float32)
    t2 = torch.full(_SHAPE, 300.0, device="cuda", dtype=torch.float32)
    jt.sync([t0, t1, t2], True)

    runner = torch.compile(_gpu_delay_copy, mode="reduce-overhead")
    go = threading.Event()
    done = threading.Event()
    holder = {}

    def _worker():
        try:
            torch.cuda.set_device(0)
            assert go.wait(timeout=30.0), "worker timed out waiting for start signal"
            with torch.no_grad():
                torch.compiler.cudagraph_mark_step_begin()
                holder["y2"] = runner(t2)
                torch.cuda.synchronize()
        except BaseException as exc:
            holder["err"] = exc
        finally:
            done.set()

    th = threading.Thread(target=_worker)
    th.start()
    try:
        with torch.no_grad():
            _warmup_fast_runner(runner, disable_pool=True)
            torch.compiler.cudagraph_mark_step_begin()
            y0 = runner(t0)
            torch.cuda.synchronize()
            del y0

            torch.compiler.cudagraph_mark_step_begin()
            y1 = runner(t1)
            go.set()
            assert done.wait(timeout=60.0), "worker timed out finishing cross-thread replay"
            th.join(timeout=30.0)
            assert not th.is_alive(), "worker thread failed to exit"
            if "err" in holder:
                raise holder["err"]
            torch.cuda.synchronize()

            np.testing.assert_allclose(y1.cpu().numpy(), 200.0, rtol=1e-5)
            np.testing.assert_allclose(holder["y2"].cpu().numpy(), 300.0, rtol=1e-5)
    finally:
        go.set()
        th.join(timeout=30.0)
        runner.invalidate()


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="NVIDIA CUDA required")
@pytest.mark.parametrize("mode", ["replay_unpooled", "invalidate_default_pool"])
def test_fast_step_replay_cross_thread_intervening_user_stream_cow_order(mode):
    # Regression for intervening user-stream handoff overwrite across BOTH:
    # 1) A -> B first cross-thread transition with pending lazy reader `z` and live direct output `y1`;
    # 2) B -> A repeated unpooled cross-thread replay (after `multi_thread` is already true)
    #    where B issues an unrelated user-stream snapshot without syncing before A replays.
    _ensure_multi_thread_handoff_active()

    t0 = torch.full(_SHAPE, 100.0, device="cuda", dtype=torch.float32)
    t1 = torch.full(_SHAPE, 200.0, device="cuda", dtype=torch.float32)
    t2 = torch.full(_SHAPE, 300.0, device="cuda", dtype=torch.float32)
    t3 = torch.full(_SHAPE, 400.0, device="cuda", dtype=torch.float32)
    dummy = torch.full((16, 16), 7.0, device="cuda", dtype=torch.float32)
    jt.sync([t0, t1, t2, t3, dummy], True)

    unrelated_stream_a = torch.cuda.Stream()
    unrelated_stream_b = torch.cuda.Stream()
    disable_pool = (mode == "replay_unpooled")
    runner = torch.compile(_gpu_delay_copy, mode="reduce-overhead")
    go = threading.Event()
    done = threading.Event()
    holder = {}

    def _worker():
        try:
            torch.cuda.set_device(0)
            assert go.wait(timeout=30.0), "worker timed out waiting for start signal"
            with torch.no_grad():
                if mode == "replay_unpooled":
                    torch.compiler.cudagraph_mark_step_begin()
                    holder["y2"] = runner(t2)
                    # Do NOT synchronize before handing back to Thread A: overwrite
                    # the global per-device handoff event on an unrelated user stream
                    # while Thread B's delayed PTDS graph is still running.
                    with torch.cuda.stream(unrelated_stream_b):
                        snap_b = jt.core._try_snapshot_cuda_step_output(dummy, False, False)
                        assert snap_b is not None
                        del snap_b
                else:
                    runner.invalidate()
                    torch.cuda.synchronize()
        except BaseException as exc:
            holder["err"] = exc
        finally:
            done.set()

    th = threading.Thread(target=_worker)
    th.start()
    try:
        with torch.no_grad():
            _warmup_fast_runner(runner, disable_pool=disable_pool)
            torch.compiler.cudagraph_mark_step_begin()
            y0 = runner(t0)
            torch.cuda.synchronize()
            del y0

            # Step 1 (Thread A): launch delayed PTDS graph producing direct alias `y1` (200.0).
            torch.compiler.cudagraph_mark_step_begin()
            y1 = runner(t1)

            # Overwrite the single per-device handoff event with a fast unrelated
            # snapshot copy on a nonblocking user stream.
            with torch.cuda.stream(unrelated_stream_a):
                snap = jt.core._try_snapshot_cuda_step_output(dummy, False, False)
                assert snap is not None
                del snap

            # Build a pending lazy consumer of `y1`; cross-thread sync must happen
            # before materialize_cuda_step_output_readers executes `z`.
            z = jt.ops.add(y1, 100.0)

            # Step 2 (Thread B): cross-thread unpooled replay (or invalidate).
            go.set()
            assert done.wait(timeout=60.0), "worker timed out during cross-thread detach"
            th.join(timeout=30.0)
            assert not th.is_alive(), "worker thread failed to exit"
            if "err" in holder:
                raise holder["err"]

            # Step 3 (Thread A, unpooled only): immediately replay A -> B -> A with
            # no host sync after B's intervening user-stream snapshot. Dedicated
            # last_launch_event must prevent A from overwriting inputs while B runs.
            y3 = None
            if mode == "replay_unpooled":
                torch.compiler.cudagraph_mark_step_begin()
                y3 = runner(t3)

            torch.cuda.synchronize()

            np.testing.assert_allclose(y1.cpu().numpy(), 200.0, rtol=1e-5)
            np.testing.assert_allclose(z.numpy(), 300.0, rtol=1e-5)
            if mode == "replay_unpooled":
                np.testing.assert_allclose(holder["y2"].cpu().numpy(), 300.0, rtol=1e-5)
                np.testing.assert_allclose(y3.cpu().numpy(), 400.0, rtol=1e-5)
    finally:
        go.set()
        th.join(timeout=30.0)
        runner.invalidate()


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="NVIDIA CUDA required")
def test_invalidate_on_user_stream_cow_order():
    # Case C: default graph pool, runner.invalidate() called while a user stream is
    # active (detach_and_bump_cuda_step_direct_outputs with stream_acquired=false).
    probe = _probe()
    t0 = torch.full(_SHAPE, 100.0, device="cuda", dtype=torch.float32)
    t1 = torch.full(_SHAPE, 200.0, device="cuda", dtype=torch.float32)
    jt.sync([t0, t1], True)

    user_stream = torch.cuda.Stream()
    runner = torch.compile(_gpu_delay_copy, mode="reduce-overhead")
    try:
        with torch.no_grad():
            _warmup_fast_runner(runner, disable_pool=False)
            torch.compiler.cudagraph_mark_step_begin()
            y0 = runner(t0)
            torch.cuda.synchronize()
            ptr_graph = probe.raw_mem_ptr(y0)
            assert ptr_graph != 0
            del y0

            torch.compiler.cudagraph_mark_step_begin()
            y1 = runner(t1)
            assert probe.raw_mem_ptr(y1) == ptr_graph

            with torch.cuda.stream(user_stream):
                runner.invalidate()
            assert probe.raw_mem_ptr(y1) != ptr_graph
            torch.cuda.synchronize()

            np.testing.assert_allclose(y1.cpu().numpy(), 200.0, rtol=1e-5)
    finally:
        runner.invalidate()


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="NVIDIA CUDA required")
def test_sequential_owner_thread_exit_detaches_live_direct_output():
    # Regression for P1-3: if the owner thread exits after returning a live direct
    # output alias, a newly spawned thread (which may recycle the exited thread's
    # std::thread::id) must still be recognized as a distinct PTDS owner via
    # current_thread_ptds_tag(), detach the live direct output, and avoid aliasing.
    probe = _probe()
    t0 = torch.full(_SHAPE, 100.0, device="cuda", dtype=torch.float32)
    t1 = torch.full(_SHAPE, 200.0, device="cuda", dtype=torch.float32)
    t2 = torch.full(_SHAPE, 300.0, device="cuda", dtype=torch.float32)
    jt.sync([t0, t1, t2], True)

    for _ in range(6):
        state = {}

        def _owner():
            try:
                torch.cuda.set_device(0)
                torch.cuda.synchronize()
                runner = torch.compile(_gpu_delay_copy, mode="reduce-overhead")
                state["runner"] = runner
                with torch.no_grad():
                    _warmup_fast_runner(runner, disable_pool=True)
                    torch.compiler.cudagraph_mark_step_begin()
                    y0 = runner(t0)
                    torch.cuda.synchronize()
                    state["ptr_graph"] = probe.raw_mem_ptr(y0)
                    del y0
                    torch.compiler.cudagraph_mark_step_begin()
                    y1 = runner(t1)
                    assert probe.raw_mem_ptr(y1) == state["ptr_graph"]
                    state["y1"] = y1
            except BaseException as exc:
                state["owner_err"] = exc

        th1 = threading.Thread(target=_owner)
        th1.start()
        th1.join(timeout=60.0)
        assert not th1.is_alive(), "owner thread hung"
        runner = state.get("runner")
        try:
            if "owner_err" in state:
                raise state["owner_err"]
            y1 = state["y1"]
            ptr_graph = state["ptr_graph"]

            # Spawn a fresh replacement thread immediately after `th1` exits.
            def _successor():
                try:
                    torch.cuda.set_device(0)
                    with torch.no_grad():
                        torch.compiler.cudagraph_mark_step_begin()
                        state["y2"] = runner(t2)
                        torch.cuda.synchronize()
                except BaseException as exc:
                    state["succ_err"] = exc

            th2 = threading.Thread(target=_successor)
            th2.start()
            th2.join(timeout=60.0)
            assert not th2.is_alive(), "successor thread hung"
            if "succ_err" in state:
                raise state["succ_err"]

            assert probe.raw_mem_ptr(y1) != ptr_graph
            assert probe.raw_mem_ptr(state["y2"]) != ptr_graph
            np.testing.assert_allclose(y1.cpu().numpy(), 200.0, rtol=1e-5)
            np.testing.assert_allclose(state["y2"].cpu().numpy(), 300.0, rtol=1e-5)
        finally:
            if runner is not None:
                runner.invalidate()


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="NVIDIA CUDA required")
def test_user_stream_detached_direct_output_not_recycled_while_ptds_reads_it():
    # Regression for P0-1 / P2-1: SFRL tags allocations inside
    # LegacyPerThreadStreamRelayScope with the active user stream. After user-stream
    # CoW detachment, deleting `y1` while a delayed PTDS kernel is reading `y1` must
    # NOT let the user stream recycle and overwrite `y1`'s detached block before the
    # PTDS consumer completes.
    probe = _probe()
    t0 = torch.full(_SHAPE, 100.0, device="cuda", dtype=torch.float32)
    t1 = torch.full(_SHAPE, 200.0, device="cuda", dtype=torch.float32)
    jt.sync([t0, t1], True)

    user_stream = torch.cuda.Stream()
    for _ in range(3):
        runner = torch.compile(_gpu_delay_copy, mode="reduce-overhead")
        try:
            with torch.no_grad():
                _warmup_fast_runner(runner, disable_pool=False)
                torch.compiler.cudagraph_mark_step_begin()
                y0 = runner(t0)
                torch.cuda.synchronize()
                ptr_graph = probe.raw_mem_ptr(y0)
                assert ptr_graph != 0
                del y0

                # Drain SFRL free blocks so `y1`'s detached storage is the primary
                # same-size reuse candidate on `user_stream` once deleted.
                jt.gc()

                torch.compiler.cudagraph_mark_step_begin()
                y1 = runner(t1)
                assert probe.raw_mem_ptr(y1) == ptr_graph, "expected direct alias before invalidate"

                with torch.cuda.stream(user_stream):
                    runner.invalidate()
                detached_ptr = probe.raw_mem_ptr(y1)
                assert detached_ptr != 0 and detached_ptr != ptr_graph, (
                    "expected invalidate() to CoW-detach y1 onto fresh storage"
                )
                torch.cuda.synchronize()

                # Enqueue a delayed PTDS consumer reading `y1`, record a PTDS
                # completion event, then immediately drop `y1` so SFRL frees the
                # detached buffer while PTDS is still reading it.
                ptds_done = torch.cuda.Event()
                consumed = _gpu_delay_copy(y1)
                consumed.sync(False, False)
                ptds_done.record()
                del y1

                # Immediately allocate and overwrite same-sized tensors on `user_stream`.
                with torch.cuda.stream(user_stream):
                    clobbers = [
                        torch.full(_SHAPE, 321.0, device="cuda", dtype=torch.float32)
                        for _ in range(8)
                    ]
                    jt.sync(clobbers, False)
                    clobber_ptrs = {probe.raw_mem_ptr(c) for c in clobbers}
                if not ptds_done.query():
                    assert detached_ptr not in clobber_ptrs, (
                        "SFRL recycled detached direct-output block onto user_stream "
                        "while PTDS consumer was still reading it"
                    )
                torch.cuda.synchronize()
                del clobbers

                np.testing.assert_allclose(consumed.cpu().numpy(), 200.0, rtol=1e-5)
        finally:
            runner.invalidate()


_SNAPSHOT_UNWIND_PROGRAM = r"""
import threading
import numpy as np
import torch
import jittor as jt
import jittor_utils

assert torch.cuda.is_available() and bool(getattr(jt.compiler, "is_cuda", False))
probe = jittor_utils.compile_module(r'''
#include "runtime/backend_streams.h"
namespace jittor {
EXTERN_LIB void test_arm_cuda_step_snapshot_copy_fail_once(int armed);
// @pyjt(compute_stream_owned_here)
bool compute_stream_owned_here() {
    return backend_compute_stream_owned_here();
}
// @pyjt(arm_snapshot_copy_fail_once)
void arm_snapshot_copy_fail_once(int armed) {
    test_arm_cuda_step_snapshot_copy_fail_once(armed);
}
}
''', jt.compiler.cc_flags + " " + jt.compiler.opt_flags)

# Main thread owns the compute stream after producing `src`.
src = torch.full((16, 16), 42.0, device="cuda", dtype=torch.float32)
src.sync()
torch.cuda.synchronize()
assert probe.compute_stream_owned_here() is True

errors = []
observed = {}

def _worker():
    try:
        with torch.no_grad():
            assert probe.compute_stream_owned_here() is False
            # Arm deterministic failure at the copy boundary inside
            # try_snapshot_cuda_step_output after SnapshotStreamScope acquires
            # the compute stream.
            probe.arm_snapshot_copy_fail_once(1)
            caught = None
            try:
                jt.core._try_snapshot_cuda_step_output(src, False, False)
            except RuntimeError as exc:
                caught = str(exc)
            finally:
                probe.arm_snapshot_copy_fail_once(0)
            assert caught is not None and "test_injected_step_snapshot_copy_failure" in caught, (
                f"unexpected exception: {caught!r}"
            )
            # RAII SnapshotStreamScope destructor must have called
            # backend_compute_stream_release(), transferring ownership here.
            observed["owned_after_unwind"] = probe.compute_stream_owned_here()
            # Subsequent clean snapshot on this thread must succeed.
            snap = jt.core._try_snapshot_cuda_step_output(src, False, False)
            torch.cuda.synchronize()
            observed["snap"] = snap.cpu().numpy()
    except BaseException as exc:
        errors.append(exc)

th = threading.Thread(target=_worker)
th.start()
th.join(timeout=30.0)
assert not th.is_alive(), "worker hung"
if errors:
    raise errors[0]
assert observed["owned_after_unwind"] is True, "stream release did not run on unwind"
np.testing.assert_allclose(observed["snap"], 42.0, rtol=1e-6)
print("SNAPSHOT_UNWIND_OK")
"""


@pytest.mark.skipif(not _HAS_NVIDIA_CUDA, reason="NVIDIA CUDA required")
def test_try_snapshot_cuda_step_output_releases_stream_on_error_and_succeeds():
    completed = run_child_script(
        _SNAPSHOT_UNWIND_PROGRAM,
        crash_isolated=True,
        text=True,
        merge_stderr=True,
        name="snapshot_stream_unwind",
    )
    assert completed.returncode == 0, completed.stdout[-3000:]
    assert "SNAPSHOT_UNWIND_OK" in completed.stdout
