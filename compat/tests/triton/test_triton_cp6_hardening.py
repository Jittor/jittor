"""CP-6 hardening tests for compat/triton/backend.py:
error propagation (CUDA & ROCm), stream-ordered bounce/launch, thread-local
guard pools, deterministic event destruction, ROCm busy-event safety,
context re-establishment after compile, try-finally quarantine & cleanup,
and weak-keyed launch metadata caching.
"""

import ctypes
import gc
import inspect
import threading
import types
import weakref
from contextlib import ExitStack
from unittest import mock

import pytest


def test_ensure_ctx_propagates_cuda_and_rocm_errors():
    from jittor.compat.triton import backend

    drv = object.__new__(backend._Driver)
    drv.is_rocm = False
    drv.ordinal = 0
    drv.ctx = ctypes.c_void_p(0x1234)
    drv.lib = types.SimpleNamespace(cuCtxSetCurrent=lambda ctx: 700)
    drv.rt = types.SimpleNamespace(cudaSetDevice=lambda dev: 0)
    with pytest.raises(backend.JittorTritonError, match="cuCtxSetCurrent"):
        drv.ensure_ctx()

    drv.lib = types.SimpleNamespace(cuCtxSetCurrent=lambda ctx: 0)
    drv.rt = types.SimpleNamespace(cudaSetDevice=lambda dev: 101)
    with pytest.raises(backend.JittorTritonError, match="cudaSetDevice"):
        drv.ensure_ctx()

    rdrv = object.__new__(backend._Driver)
    rdrv.is_rocm = True
    rdrv.ordinal = 0
    rdrv.lib = types.SimpleNamespace(
        hipGetDevice=lambda cur_ptr: 99,
        hipSetDevice=lambda dev: 0,
    )
    with pytest.raises(backend.JittorTritonError, match="hipGetDevice"):
        rdrv.ensure_ctx()

    def _get_dev_other(cur_ptr):
        cur_ptr._obj.value = 1
        return 0

    rdrv.lib = types.SimpleNamespace(
        hipGetDevice=_get_dev_other,
        hipSetDevice=lambda dev: 101,
    )
    with pytest.raises(backend.JittorTritonError, match="hipSetDevice"):
        rdrv.ensure_ctx()


def test_guard_acquire_async_memset_leak_recovery_and_thread_isolation():
    from jittor.compat.triton import backend

    calls = []
    freed = []
    fail_memset = [False]

    class FakeDrv(backend._Driver):
        def __init__(self):
            self.alloc_calls = 0

        def alloc(self, nbytes):
            self.alloc_calls += 1
            return 0x100000 + self.alloc_calls * 0x10000

        def free(self, ptr):
            freed.append(ptr)

        def memset0_async(self, ptr, nbytes, stream=None):
            if fail_memset[0]:
                raise backend.JittorTritonError("memset_fail")
            calls.append(("memset0_async", ptr, nbytes, stream))

        def memset0(self, ptr, nbytes):
            calls.append(("memset0_sync", ptr, nbytes))

    drv = FakeDrv()
    base, cap = drv.guard_acquire(64, 16, stream=0x555)
    assert cap == 4096
    assert calls == [("memset0_async", base + 64, 4096 - 64, 0x555)]

    drv.guard_release(base, cap)
    other_bases = []

    def worker():
        b_other, c_other = drv.guard_acquire(64, 16, stream=0x888)
        other_bases.append((b_other, c_other))
        drv.guard_release(b_other, c_other)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    gc.collect()
    assert other_bases[0][0] != base
    assert other_bases[0][0] in freed

    base2, cap2 = drv.guard_acquire(64, 16, stream=0x777)
    assert base2 == base and cap2 == cap
    assert calls[-1] == ("memset0_async", base + 64, 4096 - 64, 0x777)

    fail_memset[0] = True
    with pytest.raises(backend.JittorTritonError, match="memset_fail"):
        drv.guard_acquire(64, 16, stream=0x999)
    fail_memset[0] = False
    allocs_before = drv.alloc_calls
    recovered, _ = drv.guard_acquire(64, 16, stream=0x999)
    assert drv.alloc_calls == allocs_before
    assert recovered != base2


def test_order_stream_after_event_lifecycle_rocm_busy_and_fallback():
    from jittor.compat.triton import backend

    events = []
    next_ev = [0xE000]

    class FakeRt:
        _has_cuda_events = True
        _has_stream_wait_event = True

        def cudaEventCreateWithFlags(self, out_ptr, flags):
            next_ev[0] += 1
            out_ptr._obj.value = next_ev[0]
            events.append(("create", next_ev[0], flags.value))
            return 0

        def cudaEventRecord(self, ev, stream):
            events.append(("record", ev.value, stream.value))
            return 0

        def cudaStreamWaitEvent(self, stream, ev, flags):
            events.append(("wait", stream.value, ev.value, flags.value))
            return 0

        def cudaEventDestroy(self, ev):
            events.append(("destroy", ev.value))
            return 0

    drv = object.__new__(backend._Driver)
    drv.is_rocm = False
    drv.ordinal = 0
    drv.rt = FakeRt()
    drv.lib = types.SimpleNamespace()

    drv.order_stream_after(0x10, 0x10)
    drv.order_stream_after(0, 0)
    assert events == []

    def worker():
        drv.order_stream_after(0x20, 0x10)
        drv.order_stream_after(0x10, 0x20)

    for _ in range(3):
        t = threading.Thread(target=worker)
        t.start()
        t.join()
    gc.collect()
    creates = [e for e in events if e[0] == "create"]
    destroys = [e for e in events if e[0] == "destroy"]
    assert len(creates) == 3 and len(destroys) == 3
    assert all(c[2] == 2 for c in creates)

    # ROCm: busy (pending) event MUST NOT be re-recorded; allocates second event
    rocm_events = []
    busy_set = set()
    rocm_next = [0xF000]

    class FakeHipRt:
        _has_cuda_events = True
        _has_stream_wait_event = True

        def cudaEventCreateWithFlags(self, out_ptr, flags):
            rocm_next[0] += 1
            out_ptr._obj.value = rocm_next[0]
            rocm_events.append(("create", rocm_next[0]))
            return 0

        def cudaEventQuery(self, ev):
            return 600 if ev.value in busy_set else 0  # hipErrorNotReady = 600

        def cudaEventRecord(self, ev, stream):
            assert ev.value not in busy_set, f"re-recorded busy HIP event {ev.value}"
            busy_set.add(ev.value)
            rocm_events.append(("record", ev.value, stream.value))
            return 0

        def cudaStreamWaitEvent(self, stream, ev, flags):
            rocm_events.append(("wait", stream.value, ev.value))
            return 0

        def cudaEventDestroy(self, ev):
            rocm_events.append(("destroy", ev.value))
            return 0

    rdrv = object.__new__(backend._Driver)
    rdrv.is_rocm = True
    rdrv.ordinal = 0
    rdrv.rt = FakeHipRt()
    rdrv.lib = types.SimpleNamespace()

    def rocm_worker():
        rdrv.order_stream_after(0x200, 0x2)
        rdrv.order_stream_after(0x2, 0x200)  # first event still busy -> allocates 2nd event
        busy_set.clear()
        rdrv.order_stream_after(0x200, 0x2)  # now idle -> reuses 1st event

    rt_thread = threading.Thread(target=rocm_worker)
    rt_thread.start()
    rt_thread.join()
    gc.collect()
    r_creates = [e for e in rocm_events if e[0] == "create"]
    r_destroys = [e for e in rocm_events if e[0] == "destroy"]
    assert len(r_creates) == 2 and len(r_destroys) == 2

    # Fallback when cudaStreamWaitEvent is unavailable -> cuStreamSynchronize / hipStreamSynchronize
    sync_calls = []
    drv2 = object.__new__(backend._Driver)
    drv2.is_rocm = False
    drv2.ordinal = 0
    drv2.rt = types.SimpleNamespace(_has_cuda_events=False, _has_stream_wait_event=False)
    drv2.lib = types.SimpleNamespace(cuStreamSynchronize=lambda s: (sync_calls.append(("cu", s.value)), 0)[1])
    drv2.order_stream_after(0x20, 0x10)

    drv3 = object.__new__(backend._Driver)
    drv3.is_rocm = True
    drv3.ordinal = 0
    drv3.rt = types.SimpleNamespace(_has_cuda_events=False, _has_stream_wait_event=False)
    drv3.lib = types.SimpleNamespace(hipStreamSynchronize=lambda s: (sync_calls.append(("hip", s.value)), 0)[1])
    drv3.order_stream_after(0x30, 0x15)
    assert sync_calls == [("cu", 0x10), ("hip", 0x15)]


@pytest.mark.parametrize(
    "fail_stage",
    [
        "ensure_shared",
        "launch",
        "copy_back",
        "copy_back_and_sync_fail",
        "no_guard_reverse_order_fail",
        "compile_switches_device",
        "default_stream_5arg_mock",
    ],
)
def test_run_try_finally_cleanup_quarantine_and_mock_compat(fail_stage):
    from jittor.compat.triton import backend

    events = []
    cur_dev = [0]

    class FakeVar:
        is_cuda = True
        is_finished = True
        placement_backend = 1
        device_id = 0
        dtype = "float32"
        shape = (16,)
        _mem_ptr_now = 0x20000
        device_ptr_ready = 0x20000

        def numel(self):
            return 16

        def data_ptr(self):
            return 0x20000

        def is_contiguous(self):
            return True

    use_scratch = fail_stage in ("ensure_shared", "launch")
    use_cross = fail_stage not in ("default_stream_5arg_mock", "compile_switches_device")
    use_guard = fail_stage != "no_guard_reverse_order_fail"

    class FakeDriver:
        arch = 89
        is_rocm = False
        warp_size = 32

        def ensure_ctx(self):
            cur_dev[0] = 0
            events.append("ensure_ctx")

        def check_shared_memory(self, shared):
            pass

        def get_function(self, cubin, name):
            return ctypes.c_void_p(0x9000)

        def ensure_dynamic_shared(self, func, shared):
            if fail_stage == "ensure_shared":
                raise backend.JittorTritonError("shared_fail")

        def guard_acquire(self, nbytes, slack, stream=None):
            assert cur_dev[0] == 0, f"guard_acquire ran on wrong device {cur_dev[0]}"
            events.append(("guard_acquire", nbytes, stream))
            return 0x30000, 4096

        def guard_release(self, base, cap, stream=None):
            events.append(("guard_release", base, cap))

        def alloc(self, nbytes):
            events.append(("alloc", nbytes))
            return 0x40000

        def free(self, ptr):
            events.append(("free", ptr))

        def copy_dtod_async(self, dst, src, nbytes, stream=None):
            events.append(("copy", dst, src, stream))
            if fail_stage.startswith("copy_back") and dst == 0x20000:
                raise backend.JittorTritonError("copy_back_fail")

        def order_stream_after(self, dst_stream, src_stream):
            events.append(("order", dst_stream, src_stream))
            if fail_stage in ("copy_back_and_sync_fail", "no_guard_reverse_order_fail") and dst_stream == 0x2:
                raise backend.JittorTritonError("order_back_fail")

        def synchronize(self):
            events.append("sync")
            if fail_stage == "copy_back_and_sync_fail":
                raise backend.JittorTritonError("sync_fail")

    if fail_stage in ("default_stream_5arg_mock", "compile_switches_device"):
        def _launch_5arg(self, func, g, block, shared, params):
            assert cur_dev[0] == 0, f"launch ran on wrong device {cur_dev[0]}"
            events.append(("launch_5arg",))
        FakeDriver.launch = _launch_5arg
    else:
        def _launch_stream(self, func, g, block, shared, params, stream=None):
            assert cur_dev[0] == 0, f"launch ran on wrong device {cur_dev[0]}"
            events.append(("launch", stream))
            if fail_stage == "launch":
                raise backend.JittorTritonError("launch_fail")
        FakeDriver.launch = _launch_stream

    def k(x_ptr):
        pass

    jitfn = types.SimpleNamespace(fn=k, signature=inspect.signature(k), params=None)
    info = {
        "cubin": b"abc",
        "name": "k",
        "num_warps": 4,
        "shared": 0,
        "scratch": 256 if use_scratch else 0,
        "profile_scratch": 0,
        "has_scratch": use_scratch,
        "has_profile_scratch": False,
        "n_ptx_params": 2 if use_scratch else 1,
        "ttir": "tt.func public @k(%x: !tt.ptr<f32>) { tt.store %x, %v : !tt.ptr<f32> tt.return }",
    }

    def fake_compile(*a, **kw):
        if fail_stage == "compile_switches_device":
            cur_dev[0] = 1  # Simulate compilation changing active device
        return info

    fake_jt = types.SimpleNamespace(
        Var=FakeVar,
        current_device=lambda: 0,
        sync=lambda *a, **k: None,
        sync_all=lambda *a, **k: None,
        flags=types.SimpleNamespace(use_cuda=1),
        core=types.SimpleNamespace(_preserve_step_readers=lambda *a, **k: None),
    )

    drv = FakeDriver()
    kw = {"stream": 0x200} if use_cross else {}
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(backend, "_get_jt", return_value=fake_jt))
        stack.enter_context(mock.patch.object(backend._Driver, "get", return_value=drv))
        stack.enter_context(mock.patch.object(backend, "_compile", side_effect=fake_compile))
        stack.enter_context(mock.patch.object(backend, "_is_var", lambda v: isinstance(v, FakeVar)))
        stack.enter_context(mock.patch.object(backend, "_guard_enabled", return_value=use_guard))
        stack.enter_context(mock.patch.object(backend, "_guard_bytes", return_value=64 if use_guard else 0))
        stack.enter_context(mock.patch.object(backend, "_guard_max_payload", return_value=1 << 20))
        stack.enter_context(mock.patch.object(backend, "_fast_launcher", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_written_param_indices", return_value={0}))
        stack.enter_context(mock.patch.object(backend, "_copy_bounced_inputs_back", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_sync_after_launch_enabled", return_value=False))
        stack.enter_context(mock.patch.object(backend, "_launch_stream", return_value=0x2))
        if fail_stage in ("default_stream_5arg_mock", "compile_switches_device"):
            backend._run(jitfn, (FakeVar(),), kw, (1,))
            assert ("launch_5arg",) in events
            assert ("guard_release", 0x30000, 4096) in events
            if fail_stage == "compile_switches_device":
                assert events.count("ensure_ctx") >= 2
            return

        expected_match = (
            "shared_fail" if fail_stage == "ensure_shared"
            else ("launch_fail" if fail_stage == "launch"
                  else ("order_back_fail" if fail_stage == "no_guard_reverse_order_fail" else "copy_back_fail"))
        )
        with pytest.raises(backend.JittorTritonError, match=expected_match):
            backend._run(jitfn, (FakeVar(),), kw, (1,))

    if fail_stage == "copy_back_and_sync_fail":
        assert ("guard_release", 0x30000, 4096) not in events
    elif fail_stage == "no_guard_reverse_order_fail":
        # Even without bounce guards, cross-stream reverse-order failure MUST fall back to drv.synchronize()
        assert "sync" in events
    else:
        assert ("guard_release", 0x30000, 4096) in events
        if use_scratch:
            assert ("free", 0x40000) in events
        if fail_stage == "copy_back":
            order_idx = events.index(("order", 0x2, 0x200))
            rel_idx = events.index(("guard_release", 0x30000, 4096))
            assert order_idx < rel_idx


def test_run_param_meta_weak_cache_hit_invalidation_and_fallback():
    from jittor.compat.triton import backend

    def sample_kernel(a, b, BLOCK: "constexpr" = 16):
        pass

    class DummyJit:
        def __init__(self, fn):
            self.fn = fn
            self.signature = inspect.signature(fn)
            self.params = [
                types.SimpleNamespace(name="a", is_constexpr=False, annotation_type="fp32"),
                types.SimpleNamespace(name="b", is_constexpr=False, annotation_type=None),
                types.SimpleNamespace(name="BLOCK", is_constexpr=True, annotation_type=None),
            ]

    jitfn = DummyJit(sample_kernel)
    wr = weakref.ref(jitfn)
    m1 = backend._get_run_param_meta(jitfn)
    m2 = backend._get_run_param_meta(jitfn)
    assert jitfn in backend._RUN_META_CACHE
    assert m1[3] is m2[3]  # exact cached param_annotations object reused
    assert "BLOCK" in m1[2] and m1[3] == {"a": "fp32"}

    # Param metadata mutation invalidates cached entry
    jitfn.params[0].annotation_type = "fp16"
    m3 = backend._get_run_param_meta(jitfn)
    assert m3[3] is not m1[3] and m3[3] == {"a": "fp16"}

    # Signature replacement invalidates cached entry
    def sample_kernel2(a, b, c, TILE: "constexpr" = 32):
        pass
    jitfn.signature = inspect.signature(sample_kernel2)
    jitfn.params = None
    m4 = backend._get_run_param_meta(jitfn)
    assert "TILE" in m4[2] and "BLOCK" not in m4[2]

    # Non-weakrefable object falls back cleanly without error
    class NoWeak:
        __slots__ = ("fn", "signature", "params")
        def __init__(self, fn):
            self.fn = fn
            self.signature = inspect.signature(fn)
            self.params = None

    nw = NoWeak(sample_kernel)
    mnw = backend._get_run_param_meta(nw)
    assert "BLOCK" in mnw[2]

    # WeakKeyDictionary does not retain discarded JIT objects
    del jitfn
    gc.collect()
    assert wr() is None


def test_rocm_order_stream_after_propagates_hip_event_query_error():
    from jittor.compat.triton import backend
    class FakeErrHipRt:
        _has_stream_wait_event = True
        _has_cuda_events = True

        def __init__(self):
            self.created = 0
            self.query_rc = 0

        def cudaEventCreateWithFlags(self, out_ptr, flags):
            self.created += 1
            out_ptr._obj.value = 0x5000 + self.created
            return 0

        def cudaEventQuery(self, ev):
            return self.query_rc

        def cudaEventRecord(self, ev, stream):
            return 0

        def cudaStreamWaitEvent(self, stream, ev, flags):
            return 0

        def cudaEventDestroy(self, ev):
            return 0

    rt = FakeErrHipRt()
    drv = backend._Driver.__new__(backend._Driver)
    drv.is_rocm = True
    drv.rt = rt
    # First call populates the ROCm event pool
    drv.order_stream_after(0x20, 0x10)
    assert rt.created == 1
    # hipErrorNotReady (600) allocates a fresh event cleanly
    rt.query_rc = backend._HIP_ERROR_NOT_READY
    drv.order_stream_after(0x20, 0x10)
    assert rt.created == 2
    # Any other nonzero hipEventQuery code (e.g. 700) must propagate JittorTritonError
    rt.query_rc = 700
    with pytest.raises(backend.JittorTritonError, match="hipEventQuery.*700"):
        drv.order_stream_after(0x20, 0x10)
    assert rt.created == 2


def test_guard_pool_orders_cross_stream_buffer_reuse():
    from jittor.compat.triton import backend
    calls = []

    class StreamAwareDrv(backend._Driver):
        def __init__(self):
            self.next_ptr = 0x90000

        def alloc(self, nbytes):
            p = self.next_ptr
            self.next_ptr += nbytes
            calls.append(("alloc", p, nbytes))
            return p

        def free(self, ptr):
            calls.append(("free", ptr))

        def memset0_async(self, ptr, nbytes, stream=None):
            calls.append(("memset0_async", ptr, nbytes, stream))

        def order_stream_after(self, dst_stream, src_stream):
            calls.append(("order", dst_stream, src_stream))

    drv = StreamAwareDrv()
    b1, c1 = drv.guard_acquire(64, 16, stream=0x100)
    drv.guard_release(b1, c1, stream=0x100)

    # Same-stream reuse requires no cross-stream event ordering
    calls.clear()
    b2, c2 = drv.guard_acquire(64, 16, stream=0x100)
    assert b2 == b1 and c2 == c1
    assert not any(c[0] == "order" for c in calls)
    drv.guard_release(b2, c2, stream=0x100)

    # Cross-stream reuse orders new stream after previous stream BEFORE zeroing
    calls.clear()
    b3, c3 = drv.guard_acquire(64, 16, stream=0x200)
    assert b3 == b1 and c3 == c1
    assert calls[0] == ("order", 0x200, 0x100)
    assert calls[1][0] == "memset0_async" and calls[1][3] == 0x200
    drv.guard_release(b3, c3, stream=0x200)


@pytest.mark.parametrize(
    "active_user_stream,requested_stream,graph_capturing,expected_launch,expected_orders",
    [
        # Active user stream 0x100, distinct requested stream 0x200, PTDS is 0x2
        (0x100, 0x200, False, 0x200, [("order", 0x200, 0x100), ("order", 0x100, 0x200)]),
        # Active user stream 0x100, explicit PTDS 0x2 requested
        (0x100, 0x2, False, 0x2, [("order", 0x2, 0x100), ("order", 0x100, 0x2)]),
        # Active user stream 0x100, no explicit stream -> direct launch on 0x100
        (0x100, None, False, 0x100, []),
        # Active user stream 0x100, same stream 0x100 requested -> direct launch on 0x100
        (0x100, 0x100, False, 0x100, []),
        # Active user stream 0x100 during CUDA graph capture -> compute stream is PTDS 0x2
        (0x100, 0x200, True, 0x200, [("order", 0x200, 0x2), ("order", 0x2, 0x200)]),
    ],
)
def test_run_active_user_stream_vs_requested_and_ptds_ordering(
    active_user_stream, requested_stream, graph_capturing, expected_launch, expected_orders
):
    from jittor.compat.triton import backend
    events = []

    class FakeVar:
        dtype = "float32"
        device = "cuda:0"
        numel = lambda self: 16
        shape = (16,)
        device_ptr_ready = 0x10000
        nbytes = 64
        def is_contiguous(self):
            return True

    class FakeParam:
        def __init__(self, name):
            self.name = name
            self.is_constexpr = False
            self.default = inspect.Parameter.empty

    class FakeJit:
        __name__ = "k_stream"
        params = [FakeParam("x")]
        def fn(self, x):
            pass

    class FakeDrv:
        is_rocm = False
        warp_size = 32
        def ensure_ctx(self):
            pass
        def order_stream_after(self, dst, src):
            events.append(("order", dst, src))
        def get_function(self, cubin, name):
            return ctypes.c_void_p(0xBEEF)
        def check_shared_memory(self, shared):
            pass
        def ensure_dynamic_shared(self, func, shared):
            pass
        def launch(self, func, grid, block, shared, params, stream=None):
            events.append(("launch", stream))
        def synchronize(self):
            events.append(("sync",))

    def fake_compile(*a, **k):
        return {
            "cubin": b"x",
            "name": "k_stream",
            "num_warps": 1,
            "shared": 0,
            "n_ptx_params": 1,
            "signature": {0: "*fp32"},
            "constants": {},
            "has_scratch": False,
            "scratch": 0,
            "has_profile_scratch": False,
            "profile_scratch": 0,
        }

    fake_jt = types.SimpleNamespace(
        sync=lambda *a, **k: None,
        sync_all=lambda *a, **k: None,
        flags=types.SimpleNamespace(use_cuda=1),
        core=types.SimpleNamespace(
            _preserve_step_readers=lambda *a, **k: None,
            _cuda_user_stream_get_current=lambda dev: active_user_stream,
            graph_capture_active=lambda: graph_capturing,
        ),
    )
    drv = FakeDrv()
    kw = {} if requested_stream is None else {"stream": requested_stream}
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(backend, "_get_jt", return_value=fake_jt))
        stack.enter_context(mock.patch.object(backend, "_Driver", types.SimpleNamespace(get=lambda dev=0: drv)))
        stack.enter_context(mock.patch.object(backend, "_compile", side_effect=fake_compile))
        stack.enter_context(mock.patch.object(backend, "_is_var", lambda v: isinstance(v, FakeVar)))
        stack.enter_context(mock.patch.object(backend, "_guard_enabled", return_value=False))
        stack.enter_context(mock.patch.object(backend, "_fast_launcher", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_written_param_indices", return_value={0}))
        stack.enter_context(mock.patch.object(backend, "_copy_bounced_inputs_back", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_sync_after_launch_enabled", return_value=False))
        stack.enter_context(mock.patch.object(backend, "_launch_stream", return_value=0x2))
        backend._run(FakeJit(), (FakeVar(),), kw, (1,))

    orders = [e for e in events if e[0] == "order"]
    launches = [e for e in events if e[0] == "launch"]
    assert orders == expected_orders
    assert launches == [("launch", expected_launch)]


def test_rocm_guard_reuse_stream_order_error_propagates_without_launching():
    """P1.1: Two-launch regression asserting stream-ordering failure never launches unguarded."""
    from jittor.compat.triton import backend

    launches = []

    class FakeHipRt:
        _has_stream_wait_event = True
        _has_cuda_events = True

        def __init__(self):
            self.next_ev = 0x7000
            self.query_rc = 0
            self.query_fail_on_call = 0
            self.query_calls = 0

        def cudaEventCreateWithFlags(self, out_ptr, flags):
            self.next_ev += 1
            out_ptr._obj.value = self.next_ev
            return 0

        def cudaEventQuery(self, ev):
            self.query_calls += 1
            if self.query_fail_on_call and self.query_calls >= self.query_fail_on_call:
                return 700
            return self.query_rc

        def cudaEventRecord(self, ev, stream):
            return 0

        def cudaStreamWaitEvent(self, stream, ev, flags):
            return 0

        def cudaEventDestroy(self, ev):
            return 0

        def cudaMemsetAsync(self, ptr, val, nbytes, stream):
            return 0

        def cudaMemcpyAsync(self, dst, src, nbytes, kind, stream):
            return 0

    class RealPoolMockDrv(backend._Driver):
        def __init__(self):
            self.is_rocm = True
            self.warp_size = 64
            self.rt = FakeHipRt()
            self.lib = None
            self.next_ptr = 0x80000

        def ensure_ctx(self):
            pass

        def alloc(self, nbytes):
            p = self.next_ptr
            self.next_ptr += nbytes
            return p

        def free(self, ptr):
            pass

        def check_shared_memory(self, shared):
            pass

        def get_function(self, cubin, name):
            return ctypes.c_void_p(0xBEEF)

        def ensure_dynamic_shared(self, func, shared):
            pass

        def launch(self, func, grid, block, shared, params, stream=None):
            launches.append(stream)

        def synchronize(self):
            pass

    class FakeVar:
        dtype = "float32"
        device = "cuda:0"
        numel = lambda self: 16
        shape = (16,)
        device_ptr_ready = 0x10000
        nbytes = 64
        def is_contiguous(self):
            return True

    class FakeParam:
        def __init__(self, name):
            self.name = name
            self.is_constexpr = False
            self.default = inspect.Parameter.empty

    class FakeJit:
        __name__ = "k_hip_err"
        params = [FakeParam("x")]
        def fn(self, x):
            pass

    def fake_compile(*a, **k):
        return {
            "cubin": b"x", "name": "k_hip_err", "num_warps": 1, "shared": 0,
            "n_ptx_params": 1, "signature": {0: "*fp32"}, "constants": {},
            "has_scratch": False, "scratch": 0,
            "has_profile_scratch": False, "profile_scratch": 0,
        }

    fake_jt = types.SimpleNamespace(
        sync=lambda *a, **k: None,
        sync_all=lambda *a, **k: None,
        flags=types.SimpleNamespace(use_cuda=1),
        core=types.SimpleNamespace(_preserve_step_readers=lambda *a, **k: None),
    )
    drv = RealPoolMockDrv()
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(backend, "_get_jt", return_value=fake_jt))
        stack.enter_context(mock.patch.object(backend._Driver, "get", return_value=drv))
        stack.enter_context(mock.patch.object(backend, "_compile", side_effect=fake_compile))
        stack.enter_context(mock.patch.object(backend, "_is_var", lambda v: isinstance(v, FakeVar)))
        stack.enter_context(mock.patch.object(backend, "_guard_enabled", return_value=True))
        stack.enter_context(mock.patch.object(backend, "_guard_bytes", return_value=64))
        stack.enter_context(mock.patch.object(backend, "_guard_max_payload", return_value=1 << 20))
        stack.enter_context(mock.patch.object(backend, "_fast_launcher", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_written_param_indices", return_value={0}))
        stack.enter_context(mock.patch.object(backend, "_copy_bounced_inputs_back", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_sync_after_launch_enabled", return_value=False))
        stack.enter_context(mock.patch.object(backend, "_launch_stream", return_value=0x2))
        backend._run(FakeJit(), (FakeVar(),), {"stream": 0x200}, (1,))
        backend._run(FakeJit(), (FakeVar(),), {}, (1,))
        assert len(launches) == 2
        # Allow forward cross-stream order_stream_after() query (call 1) to succeed,
        # then inject hipEventQuery=700 specifically inside guard_acquire() reuse (call 2).
        drv.rt.query_calls = 0
        drv.rt.query_fail_on_call = 2
        with pytest.raises(backend.JittorTritonError, match="hipEventQuery.*700"):
            backend._run(FakeJit(), (FakeVar(),), {"stream": 0x300}, (1,))
    assert len(launches) == 2
    assert drv.rt.query_calls == 2
    # P1.1: Failed guard_acquire ordering must retain buffer in pool (no allocation leak)
    assert len(drv._guard_pool().get(4096, [])) == 1


def test_guard_pool_survives_temporary_stream_destruction():
    """P1.2: Completion event recorded on release stays valid after temporary stream is destroyed."""
    from jittor.compat.triton import backend

    alive_streams = {0x2, 0x300}
    ops = []

    class LifecycleRt:
        _has_stream_wait_event = True
        _has_cuda_events = True

        def __init__(self):
            self.next_ev = 0x9000

        def cudaEventCreateWithFlags(self, out_ptr, flags):
            self.next_ev += 1
            out_ptr._obj.value = self.next_ev
            return 0

        def cudaEventRecord(self, ev, stream):
            ops.append(("record", ev.value, stream.value))
            if stream.value not in alive_streams:
                return 400
            return 0

        def cudaStreamWaitEvent(self, stream, ev, flags):
            ops.append(("wait", stream.value, ev.value))
            return 0

        def cudaEventDestroy(self, ev):
            ops.append(("destroy", ev.value))
            return 0

        def cudaMemsetAsync(self, ptr, val, nbytes, stream):
            ops.append(("memset", ptr.value, stream.value))
            return 0

    class PoolDrv(backend._Driver):
        def __init__(self):
            self.is_rocm = False
            self.rt = LifecycleRt()
            self.next_ptr = 0x50000

        def alloc(self, nbytes):
            p = self.next_ptr
            self.next_ptr += nbytes
            return p

        def free(self, ptr):
            pass

    drv = PoolDrv()
    b1, c1 = drv.guard_acquire(64, 16, stream=0x300)
    drv.guard_release(b1, c1, stream=0x300)
    assert any(o[0] == "record" and o[2] == 0x300 for o in ops)

    alive_streams.remove(0x300)
    ops.clear()
    b2, c2 = drv.guard_acquire(64, 16, stream=0x2)
    assert b2 == b1 and c2 == c1
    assert not any(o[0] == "record" for o in ops)
    assert ops[0][0] == "wait" and ops[0][1] == 0x2
    assert ops[1][0] == "memset" and ops[1][2] == 0x2


@pytest.mark.parametrize("use_guard", [True, False])
def test_legacy_stream_mode_normalizes_none_to_zero_for_guarded_and_fast_launch(use_guard):
    """P1.3: JITTOR_TRITON_LEGACY_STREAM=1 (stream=None) must normalize to 0 in D2D copy and fast.launch."""
    from jittor.compat.triton import backend

    calls = []

    class LegacyRt:
        _has_stream_wait_event = False
        _has_cuda_events = False

        def cudaMemsetAsync(self, ptr, val, nbytes, stream):
            calls.append(("memset", stream.value))
            return 0

        def cudaMemcpyAsync(self, dst, src, nbytes, kind, stream):
            calls.append(("dtod", dst.value, src.value, stream.value))
            return 0

    class LegacyDrv(backend._Driver):
        def __init__(self):
            self.is_rocm = False
            self.warp_size = 32
            self.rt = LegacyRt()
            self.next_ptr = 0x60000

        def ensure_ctx(self):
            pass

        def alloc(self, nbytes):
            p = self.next_ptr
            self.next_ptr += nbytes
            return p

        def free(self, ptr):
            pass

        def check_shared_memory(self, shared):
            pass

        def get_function(self, cubin, name):
            return ctypes.c_void_p(0xBEEF)

        def ensure_dynamic_shared(self, func, shared):
            pass

        def launch(self, func, grid, block, shared, params, stream=None):
            calls.append(("launch", stream))

        def synchronize(self):
            pass

    class FakeFast:
        def launch(self, func_v, gx, gy, gz, bx, by, bz, shared, stream_int, vals):
            assert isinstance(stream_int, int) and stream_int == 0
            calls.append(("fast_launch", stream_int, list(vals)))
            return 0

    class FakeVar:
        dtype = "float32"
        device = "cuda:0"
        numel = lambda self: 16
        shape = (16,)
        device_ptr_ready = 0x10000
        nbytes = 64
        def is_contiguous(self):
            return True

    class FakeParam:
        def __init__(self, name):
            self.name = name
            self.is_constexpr = False
            self.default = inspect.Parameter.empty

    class FakeJit:
        __name__ = "k_legacy"
        params = [FakeParam("x")]
        def fn(self, x):
            pass

    def fake_compile(*a, **k):
        return {
            "cubin": b"x", "name": "k_legacy", "num_warps": 1, "shared": 0,
            "n_ptx_params": 1, "signature": {0: "*fp32"}, "constants": {},
            "has_scratch": False, "scratch": 0,
            "has_profile_scratch": False, "profile_scratch": 0,
        }

    fake_jt = types.SimpleNamespace(
        sync=lambda *a, **k: None,
        sync_all=lambda *a, **k: None,
        flags=types.SimpleNamespace(use_cuda=1),
        core=types.SimpleNamespace(
            _preserve_step_readers=lambda *a, **k: None,
            _cuda_user_stream_get_current=lambda dev: 0,
        ),
    )
    drv = LegacyDrv()
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(backend, "_get_jt", return_value=fake_jt))
        stack.enter_context(mock.patch.object(backend._Driver, "get", return_value=drv))
        stack.enter_context(mock.patch.object(backend, "_compile", side_effect=fake_compile))
        stack.enter_context(mock.patch.object(backend, "_is_var", lambda v: isinstance(v, FakeVar)))
        stack.enter_context(mock.patch.object(backend, "_guard_enabled", return_value=use_guard))
        stack.enter_context(mock.patch.object(backend, "_guard_bytes", return_value=64 if use_guard else 0))
        stack.enter_context(mock.patch.object(backend, "_guard_max_payload", return_value=1 << 20))
        stack.enter_context(mock.patch.object(backend, "_fast_launcher", return_value=None if use_guard else FakeFast()))
        stack.enter_context(mock.patch.object(backend, "_written_param_indices", return_value={0}))
        stack.enter_context(mock.patch.object(backend, "_copy_bounced_inputs_back", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_sync_after_launch_enabled", return_value=False))
        stack.enter_context(mock.patch.object(backend, "_launch_stream", return_value=None))
        backend._run(FakeJit(), (FakeVar(),), {}, (1,))

    if use_guard:
        dtods = [c for c in calls if c[0] == "dtod"]
        assert len(dtods) == 2
        assert all((c[3] or 0) == 0 for c in dtods)
    else:
        assert any(c[0] == "fast_launch" and c[1] == 0 for c in calls)


def test_make_do_bench_times_and_flushes_on_active_compute_stream():
    """P1.4: Autotuner do_bench records timing events and L2 flush on the active user stream."""
    from jittor.compat.triton import backend

    events = []

    class BenchRt:
        _has_cuda_events = True

        def __init__(self):
            self.next_ev = 0x100

        def cudaEventCreate(self, out_ptr):
            self.next_ev += 1
            out_ptr._obj.value = self.next_ev
            return 0

        def cudaEventRecord(self, ev, stream):
            events.append(("record", stream.value))
            return 0

        def cudaEventSynchronize(self, ev):
            return 0

        def cudaEventElapsedTime(self, out_ms, s, e):
            out_ms._obj.value = 0.5
            return 0

        def cudaEventDestroy(self, ev):
            return 0

        def cudaMemsetAsync(self, ptr, val, nbytes, stream):
            events.append(("l2_flush", stream.value))
            return 0

    class BenchDrv(backend._Driver):
        def __init__(self):
            self.is_rocm = False
            self.rt = BenchRt()
            self._l2_buf = 0xA0000
            self._l2_buf_bytes = 4096

        def ensure_ctx(self):
            pass

        def synchronize(self):
            pass

    fake_jt = types.SimpleNamespace(
        core=types.SimpleNamespace(
            _cuda_user_stream_get_current=lambda dev: 0x100,
            graph_capture_active=lambda: False,
        )
    )
    drv = BenchDrv()
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(backend, "_get_jt", return_value=fake_jt))
        stack.enter_context(mock.patch.object(backend, "_ambient_runtime", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_current_device", return_value=0))
        stack.enter_context(mock.patch.object(backend, "_Driver", types.SimpleNamespace(get=lambda dev=0: drv)))
        stack.enter_context(mock.patch.object(backend, "_launch_stream", return_value=0x2))
        do_bench = backend.make_do_bench()
        ms = do_bench(lambda: events.append(("fn", 0x100)), warmup=1, rep=2)
    assert abs(ms - 0.5) < 1e-6
    l2_streams = [e[1] for e in events if e[0] == "l2_flush"]
    rec_streams = [e[1] for e in events if e[0] == "record"]
    assert l2_streams == [0x100, 0x100]
    assert rec_streams == [0x100, 0x100, 0x100, 0x100]


def test_guard_acquire_retains_allocation_on_wait_event_failure():
    """P1.1: Retry after cudaStreamWaitEvent failure reuses the original allocation."""
    from jittor.compat.triton import backend

    allocs = []
    wait_events = []

    class FlakyWaitRt:
        _has_stream_wait_event = True
        _has_cuda_events = True

        def __init__(self):
            self.next_ev = 0x3000
            self.fail_wait = False

        def cudaEventCreateWithFlags(self, out_ptr, flags):
            self.next_ev += 1
            out_ptr._obj.value = self.next_ev
            return 0

        def cudaEventRecord(self, ev, stream):
            return 0

        def cudaStreamWaitEvent(self, stream, ev, flags):
            wait_events.append(ev.value)
            return 400 if self.fail_wait else 0

        def cudaEventDestroy(self, ev):
            return 0

        def cudaMemsetAsync(self, ptr, val, nbytes, stream):
            return 0

    class PoolDrv(backend._Driver):
        def __init__(self):
            self.is_rocm = False
            self.rt = FlakyWaitRt()
            self.next_ptr = 0x40000

        def alloc(self, nbytes):
            p = self.next_ptr
            self.next_ptr += nbytes
            allocs.append(p)
            return p

        def free(self, ptr):
            pass

    drv = PoolDrv()
    b1, c1 = drv.guard_acquire(64, 16, stream=0x300)
    drv.guard_release(b1, c1, stream=0x300)
    assert allocs == [0x40000]

    drv.rt.fail_wait = True
    with pytest.raises(backend.JittorTritonError, match="cudaStreamWaitEvent"):
        drv.guard_acquire(64, 16, stream=0x2)
    assert len(drv._guard_pool()[c1]) == 1

    # Retry succeeds and reuses the EXACT same allocation (no second alloc!)
    drv.rt.fail_wait = False
    b2, c2 = drv.guard_acquire(64, 16, stream=0x2)
    assert b2 == b1 and c2 == c1 and allocs == [0x40000]
    assert len(wait_events) == 2 and wait_events[0] == wait_events[1]


@pytest.mark.parametrize("sync_succeeds", [True, False])
def test_multi_guard_cleanup_completes_when_completion_event_record_fails(sync_succeeds):
    """P1.2: Completion-event record failure on buffer 1 still cleans up buffer 2 and preserves ownership."""
    from jittor.compat.triton import backend

    sync_calls = []

    class FailRecRt:
        _has_stream_wait_event = True
        _has_cuda_events = True

        def __init__(self):
            self.next_ev = 0x5000

        def cudaEventCreateWithFlags(self, out_ptr, flags):
            self.next_ev += 1
            out_ptr._obj.value = self.next_ev
            return 0

        def cudaEventRecord(self, ev, stream):
            # Fail guard completion-event record on user stream 0x300
            if stream.value == 0x300:
                return 400
            return 0

        def cudaStreamWaitEvent(self, stream, ev, flags):
            return 0

        def cudaEventDestroy(self, ev):
            return 0

        def cudaMemsetAsync(self, ptr, val, nbytes, stream):
            return 0

        def cudaMemcpyAsync(self, dst, src, nbytes, kind, stream):
            return 0

    class MultiDrv(backend._Driver):
        def __init__(self):
            self.is_rocm = False
            self.warp_size = 32
            self.rt = FailRecRt()
            self.next_ptr = 0x70000

        def ensure_ctx(self):
            pass

        def alloc(self, nbytes):
            p = self.next_ptr
            self.next_ptr += nbytes
            return p

        def free(self, ptr):
            pass

        def check_shared_memory(self, shared):
            pass

        def get_function(self, cubin, name):
            return ctypes.c_void_p(0xBEEF)

        def ensure_dynamic_shared(self, func, shared):
            pass

        def launch(self, func, grid, block, shared, params, stream=None):
            pass

        def synchronize(self):
            sync_calls.append(1)
            if not sync_succeeds:
                raise backend.JittorTritonError("sync_also_failed")

    class FakeVar:
        def __init__(self, ptr):
            self.dtype = "float32"
            self.device = "cuda:0"
            self.shape = (16,)
            self.device_ptr_ready = ptr
            self.nbytes = 64
        def numel(self):
            return 16
        def is_contiguous(self):
            return True

    class FakeParam:
        def __init__(self, name):
            self.name = name
            self.is_constexpr = False
            self.default = inspect.Parameter.empty

    class FakeJit:
        __name__ = "k_two_buf"
        params = [FakeParam("a"), FakeParam("b")]
        def fn(self, a, b):
            pass

    def fake_compile(*a, **k):
        return {
            "cubin": b"x", "name": "k_two_buf", "num_warps": 1, "shared": 0,
            "n_ptx_params": 2, "signature": {0: "*fp32", 1: "*fp32"}, "constants": {},
            "has_scratch": False, "scratch": 0,
            "has_profile_scratch": False, "profile_scratch": 0,
        }

    fake_jt = types.SimpleNamespace(
        sync=lambda *a, **k: None,
        sync_all=lambda *a, **k: None,
        flags=types.SimpleNamespace(use_cuda=1),
        core=types.SimpleNamespace(
            _preserve_step_readers=lambda *a, **k: None,
            _cuda_user_stream_get_current=lambda dev: 0x300,
            graph_capture_active=lambda: False,
        ),
    )
    drv = MultiDrv()
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(backend, "_get_jt", return_value=fake_jt))
        stack.enter_context(mock.patch.object(backend._Driver, "get", return_value=drv))
        stack.enter_context(mock.patch.object(backend, "_compile", side_effect=fake_compile))
        stack.enter_context(mock.patch.object(backend, "_is_var", lambda v: isinstance(v, FakeVar)))
        stack.enter_context(mock.patch.object(backend, "_guard_enabled", return_value=True))
        stack.enter_context(mock.patch.object(backend, "_guard_bytes", return_value=64))
        stack.enter_context(mock.patch.object(backend, "_guard_max_payload", return_value=1 << 20))
        stack.enter_context(mock.patch.object(backend, "_fast_launcher", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_written_param_indices", return_value=set()))
        stack.enter_context(mock.patch.object(backend, "_copy_bounced_inputs_back", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_sync_after_launch_enabled", return_value=False))
        stack.enter_context(mock.patch.object(backend, "_launch_stream", return_value=0x2))
        with pytest.raises(backend.JittorTritonError, match="cudaEventRecord.*400"):
            backend._run(FakeJit(), (FakeVar(0x10000), FakeVar(0x20000)), {}, (1,))

    assert len(sync_calls) == 1
    if sync_succeeds:
        # Both allocations recovered into the pool safely after host synchronize()
        assert len(drv._guard_pool().get(4096, [])) == 2
        assert len(drv._guard_pool_holder().quarantine) == 0
    else:
        # Both allocations retained in explicit quarantine (zero ownership loss)
        assert len(drv._guard_pool().get(4096, [])) == 0
        assert len(drv._guard_pool_holder().quarantine) == 2


def test_scratch_allocations_quarantined_on_sync_failure_and_reclaimed_on_recovery():
    """P1.1: Failed sync quarantines scratch pointers separately and reclaims them after next confirmed sync."""
    from jittor.compat.triton import backend

    freed = []
    fail_sync = [True]

    class ScratchDrv(backend._Driver):
        def __init__(self):
            self.is_rocm = False
            self.warp_size = 32
            self.rt = None
            self.next_ptr = 0x41000

        def ensure_ctx(self):
            pass

        def alloc(self, nbytes):
            p = self.next_ptr
            self.next_ptr += 0x1000
            return p

        def free(self, ptr):
            freed.append(ptr)

        def check_shared_memory(self, shared):
            pass

        def get_function(self, cubin, name):
            return ctypes.c_void_p(0xBEEF)

        def ensure_dynamic_shared(self, func, shared):
            pass

        def launch(self, func, grid, block, shared, params, stream=None):
            pass

        def synchronize(self):
            if fail_sync[0]:
                raise backend.JittorTritonError("sync_fail")

    class FakeVar:
        dtype = "float32"
        device = "cuda:0"
        numel = lambda self: 16
        shape = (16,)
        device_ptr_ready = 0x10000
        nbytes = 64
        def is_contiguous(self):
            return True

    class FakeParam:
        def __init__(self, name):
            self.name = name
            self.is_constexpr = False
            self.default = inspect.Parameter.empty

    class FakeJit:
        __name__ = "k_scratch"
        params = [FakeParam("x")]
        def fn(self, x):
            pass

    def fake_compile(*a, **k):
        return {
            "cubin": b"x", "name": "k_scratch", "num_warps": 1, "shared": 0,
            "n_ptx_params": 3, "signature": {0: "*fp32"}, "constants": {},
            "has_scratch": True, "scratch": 256,
            "has_profile_scratch": True, "profile_scratch": 128,
        }

    fake_jt = types.SimpleNamespace(
        sync=lambda *a, **k: None,
        sync_all=lambda *a, **k: None,
        flags=types.SimpleNamespace(use_cuda=1),
        core=types.SimpleNamespace(_preserve_step_readers=lambda *a, **k: None),
    )
    drv = ScratchDrv()
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(backend, "_get_jt", return_value=fake_jt))
        stack.enter_context(mock.patch.object(backend._Driver, "get", return_value=drv))
        stack.enter_context(mock.patch.object(backend, "_compile", side_effect=fake_compile))
        stack.enter_context(mock.patch.object(backend, "_is_var", lambda v: isinstance(v, FakeVar)))
        stack.enter_context(mock.patch.object(backend, "_guard_enabled", return_value=False))
        stack.enter_context(mock.patch.object(backend, "_fast_launcher", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_sync_after_launch_enabled", return_value=False))
        stack.enter_context(mock.patch.object(backend, "_launch_stream", return_value=0x2))

        # Launch 1: sync fails in try and finally -> both scratch pointers quarantined (not freed, not leaked)
        with pytest.raises(backend.JittorTritonError, match="sync_fail"):
            backend._run(FakeJit(), (FakeVar(),), {}, (1,))
        assert freed == []
        assert drv._guard_pool_holder().scratch_quarantine == [0x41000, 0x42000]
        assert drv._guard_pool_holder().quarantine == []

        # Launch 2: sync succeeds -> current scratch freed AND previously quarantined scratch reclaimed
        fail_sync[0] = False
        backend._run(FakeJit(), (FakeVar(),), {}, (1,))
        assert sorted(freed) == [0x41000, 0x42000, 0x43000, 0x44000]
        assert drv._guard_pool_holder().scratch_quarantine == []


def test_interrupted_copy_in_preserves_guard_ownership_and_reverse_ordering():
    """P1.2: BaseException (KeyboardInterrupt) during copy_dtod_async still orders back and releases guard."""
    from jittor.compat.triton import backend

    orders = []

    class InterruptDrv(backend._Driver):
        def __init__(self):
            self.is_rocm = False
            self.warp_size = 32
            self.rt = None
            self.next_ptr = 0x51000

        def ensure_ctx(self):
            pass

        def alloc(self, nbytes):
            p = self.next_ptr
            self.next_ptr += nbytes
            return p

        def free(self, ptr):
            pass

        def memset0_async(self, ptr, nbytes, stream=None):
            pass

        def copy_dtod_async(self, dst, src, nbytes, stream=None):
            raise KeyboardInterrupt("user interrupt")

        def order_stream_after(self, dst, src):
            orders.append((dst, src))

        def check_shared_memory(self, shared):
            pass

        def synchronize(self):
            pass

    class FakeVar:
        dtype = "float32"
        device = "cuda:0"
        numel = lambda self: 16
        shape = (16,)
        device_ptr_ready = 0x10000
        nbytes = 64
        def is_contiguous(self):
            return True

    class FakeParam:
        def __init__(self, name):
            self.name = name
            self.is_constexpr = False
            self.default = inspect.Parameter.empty

    class FakeJit:
        __name__ = "k_ki"
        params = [FakeParam("x")]
        def fn(self, x):
            pass

    def fake_compile(*a, **k):
        return {
            "cubin": b"x", "name": "k_ki", "num_warps": 1, "shared": 0,
            "n_ptx_params": 1, "signature": {0: "*fp32"}, "constants": {},
            "has_scratch": False, "scratch": 0,
            "has_profile_scratch": False, "profile_scratch": 0,
        }

    fake_jt = types.SimpleNamespace(
        sync=lambda *a, **k: None,
        sync_all=lambda *a, **k: None,
        flags=types.SimpleNamespace(use_cuda=1),
        core=types.SimpleNamespace(
            _preserve_step_readers=lambda *a, **k: None,
            _cuda_user_stream_get_current=lambda dev: 0,
        ),
    )
    drv = InterruptDrv()
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(backend, "_get_jt", return_value=fake_jt))
        stack.enter_context(mock.patch.object(backend._Driver, "get", return_value=drv))
        stack.enter_context(mock.patch.object(backend, "_compile", side_effect=fake_compile))
        stack.enter_context(mock.patch.object(backend, "_is_var", lambda v: isinstance(v, FakeVar)))
        stack.enter_context(mock.patch.object(backend, "_guard_enabled", return_value=True))
        stack.enter_context(mock.patch.object(backend, "_guard_bytes", return_value=64))
        stack.enter_context(mock.patch.object(backend, "_guard_max_payload", return_value=1 << 20))
        stack.enter_context(mock.patch.object(backend, "_fast_launcher", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_written_param_indices", return_value={0}))
        stack.enter_context(mock.patch.object(backend, "_copy_bounced_inputs_back", return_value=None))
        stack.enter_context(mock.patch.object(backend, "_sync_after_launch_enabled", return_value=False))
        stack.enter_context(mock.patch.object(backend, "_launch_stream", return_value=0x2))
        with pytest.raises(KeyboardInterrupt, match="user interrupt"):
            backend._run(FakeJit(), (FakeVar(),), {"stream": 0x300}, (1,))

    # Forward AND reverse stream ordering ran, and the guard allocation was returned to the pool
    assert (0x300, 0x2) in orders
    assert (0x2, 0x300) in orders
    assert len(drv._guard_pool().get(4096, [])) == 1


def test_production_compile_distinguishes_namedtuple_constexpr_types_and_floats(monkeypatch):
    """P1.1: Production _compile / _const_key_fast must distinguish namedtuple fields of int/float/bool/signed-zero."""
    from jittor.compat.triton import backend
    from collections import namedtuple
    import sys
    import types

    T = namedtuple("T", "item")
    compiled = []

    def fake_compile(source, **kw):
        compiled.append(source)
        return types.SimpleNamespace(
            metadata=types.SimpleNamespace(name=f"nt_k{len(compiled)}", num_warps=4),
            asm={"cubin": f"cubin_{len(compiled)}".encode(), "ptx": ""},
        )

    fake_triton = types.SimpleNamespace(compile=fake_compile)
    fake_compiler = types.ModuleType("triton.compiler")
    fake_compiler.ASTSource = object
    fake_backends = types.ModuleType("triton.backends.compiler")
    fake_backends.GPUTarget = lambda *a: a
    fake_drv = types.SimpleNamespace(arch=89, is_rocm=False)

    class _DummyKernel:
        __name__ = "nt_kernel"

    k = _DummyKernel()
    monkeypatch.setattr(backend, "_COMPILE_CACHE", {})
    monkeypatch.setattr(backend, "real_triton", lambda: fake_triton)
    monkeypatch.setattr(backend._Driver, "get", classmethod(lambda cls, d: fake_drv))
    monkeypatch.setattr(backend._Driver, "_insts", {0: fake_drv})
    monkeypatch.setattr(backend, "_make_ast_source", lambda cls, fn, sig, consts, aligned: (fn, dict(consts)))
    monkeypatch.setattr(backend, "_ptx_param_count", lambda *a: 0)
    monkeypatch.setitem(sys.modules, "triton.compiler", fake_compiler)
    monkeypatch.setitem(sys.modules, "triton.backends.compiler", fake_backends)

    names = []
    for val in (T(1), T(1.0), T(True), T(0.0), T(-0.0)):
        info = backend._compile(k, {"x": "*fp32", "C": "constexpr"}, {"C": val}, device=0)
        names.append(info["name"])
    assert len(set(names)) == 5, f"namedtuple constexpr collisions: {names}"


def test_warm_cache_run_restores_context_after_grid_index_device_switch(monkeypatch):
    """P1.2: Warm compile-cache hit with real _compile must still restore device context after grid.__index__ switches device."""
    from jittor.compat.triton import backend
    import inspect
    import types

    def kern_fn(x):
        pass

    jitfn = types.SimpleNamespace(__name__="warm_ctx_kern", fn=kern_fn, signature=inspect.signature(kern_fn))
    current_dev = [0]
    launch_devs = []

    class _MockDrv:
        arch = 89
        is_rocm = False
        _insts = {}

        def ensure_ctx(self):
            current_dev[0] = 0

        def get_function(self, cubin, name):
            return types.SimpleNamespace(value=1234)

        def check_shared_memory(self, shared):
            pass

        def ensure_dynamic_shared(self, func, shared):
            pass

        def launch(self, func, grid, block, shared, params, stream=None):
            launch_devs.append(current_dev[0])

    drv = _MockDrv()
    drv._insts[0] = drv

    class _SwitchingDim:
        def __index__(self):
            current_dev[0] = 1
            return 1

    class _ReadyTensor:
        device_id = 0
        is_finished = True

    fake_jt = types.SimpleNamespace(
        sync=lambda *a, **kw: None,
        sync_all=lambda *a, **kw: None,
        core=types.SimpleNamespace(_preserve_step_readers=lambda vs: None),
    )
    key = (id(jitfn), (("x", "*fp32"),), frozenset(), (), 89, ())
    cache = {key: {
        "cubin": b"c", "ptx": "", "name": "warm_ctx_kern", "num_warps": 4,
        "shared": 0, "scratch": 0, "has_scratch": False,
        "profile_scratch": 0, "has_profile_scratch": False,
        "has_tensordesc": False, "n_params": 1, "n_ptx_params": 1,
        "scratch_align": 1, "profile_scratch_align": 1, "kernel": jitfn,
    }}

    monkeypatch.setattr(backend, "_COMPILE_CACHE", cache)
    monkeypatch.setattr(backend._Driver, "get", classmethod(lambda cls, d: drv))
    monkeypatch.setattr(backend, "_get_jt", lambda: fake_jt)
    monkeypatch.setattr(backend, "_is_tensor", lambda v: isinstance(v, _ReadyTensor))
    monkeypatch.setattr(backend, "_is_var", lambda v: isinstance(v, _ReadyTensor))
    monkeypatch.setattr(backend, "_tensor_is_cuda", lambda v: True)
    monkeypatch.setattr(backend, "_ptr_sig", lambda v: "*fp32")
    monkeypatch.setattr(backend, "_tensor_ptr", lambda v: 0x2000)
    monkeypatch.setattr(backend, "_stats_on", lambda: False)
    monkeypatch.setattr(backend, "_fast_sync_enabled", lambda: True)
    monkeypatch.setattr(backend, "_sync_before_launch_enabled", lambda fs: False)
    monkeypatch.setattr(backend, "_sync_after_launch_enabled", lambda fs: False)
    monkeypatch.setattr(backend, "_guard_enabled", lambda: False)
    monkeypatch.setattr(backend, "_fast_launcher", lambda: None)

    backend._run(jitfn, (_ReadyTensor(),), {}, (_SwitchingDim(),))
    assert launch_devs == [0], f"Expected device 0 restored before launch, saw {launch_devs}"


def test_guard_acquire_waits_on_completion_event_even_on_recycled_handle_and_handles_interrupted_memset():
    """P1.3 & P1.5: Recycled user stream handle must wait on recorded event; interrupted memset must not restore stale metadata."""
    from jittor.compat.triton import backend
    import types

    events = []
    waits = []
    next_ev = [500]

    class _FakeRt:
        _has_cuda_events = True
        _has_stream_wait_event = True

        def cudaEventCreateWithFlags(self, out_p, flags):
            next_ev[0] += 1
            out_p._obj.value = next_ev[0]
            return 0

        def cudaEventRecord(self, ev, stream):
            events.append(("record", ev.value, stream.value))
            return 0

        def cudaStreamWaitEvent(self, stream, ev, flags):
            waits.append((stream.value, ev.value))
            return 0

        def cudaEventDestroy(self, ev):
            return 0

        def cudaFree(self, ptr):
            return 0

    drv = object.__new__(backend._Driver)
    drv.is_rocm = False
    drv.rt = _FakeRt()
    drv.lib = None
    drv.alloc = lambda cap: 0x10000
    fail_memset = [False]
    memsets = []

    def fake_memset(ptr, nbytes, stream=None):
        memsets.append((ptr, stream))
        if fail_memset[0]:
            raise KeyboardInterrupt("interrupted after submit")

    drv.memset0_async = fake_memset

    # 1. P1.5: Acquire on user stream 42, release (records completion event), then re-acquire on recycled handle 42.
    base, cap = drv.guard_acquire(64, 64, stream=42)
    drv.guard_release(base, cap, stream=42)
    assert len(events) == 1
    ev_id = events[0][1]
    base2, cap2 = drv.guard_acquire(64, 64, stream=42)
    assert base2 == base and cap2 == cap
    assert waits == [(42, ev_id)], f"Expected wait on completion event {ev_id} for recycled handle 42, got {waits}"

    # 2. P1.3: Interrupted memset0_async on stream 55 must record ownership on stream 55, not restore stale stream 42.
    drv.guard_release(base2, cap2, stream=42)
    waits.clear()
    events.clear()
    fail_memset[0] = True
    with pytest.raises(KeyboardInterrupt):
        drv.guard_acquire(64, 64, stream=55)
    # Must have recorded completion event on stream 55!
    assert any(st == 55 for _op, _ev, st in events), f"Interrupted memset did not bind stream 55: {events}"
    fail_memset[0] = False
    base3, _ = drv.guard_acquire(64, 64, stream=66)
    assert base3 == base
    assert any(st == 66 for st, _ev in waits), f"Stream 66 did not wait on stream 55's event: {waits}"


def test_quarantined_guards_reclaimed_and_checked_free_retains_failed_scratch():
    """P1.4: Confirmed sync reclaims quarantined guards; nonzero cudaFree retains scratch in quarantine."""
    from jittor.compat.triton import backend
    free_rc = [123]
    freed = []

    class _FakeRt:
        def cudaFree(self, ptr):
            freed.append(ptr.value)
            return free_rc[0]

    drv = object.__new__(backend._Driver)
    drv.is_rocm = False
    drv.rt = _FakeRt()
    drv.lib = None

    # 1. Quarantine a guard buffer, then reclaim after sync -> moves back to reusable pool.
    drv._quarantine_guard(0x20000, 4096)
    holder = drv._guard_pool_holder()
    assert holder.quarantine == [(0x20000, 4096)]
    drv._reclaim_quarantined_guards()
    assert holder.quarantine == []
    assert holder.pool[4096] == [(0x20000, backend._UNBOUND_GUARD_STREAM, None)]

    # 2. Quarantine scratch; when cudaFree returns nonzero error 123, scratch stays quarantined!
    drv._quarantine_scratch(0x30000)
    drv._reclaim_quarantined_scratch()
    assert holder.scratch_quarantine == [0x30000], "Nonzero cudaFree must retain scratch in quarantine"
    # Once cudaFree succeeds (rc=0), reclamation clears scratch quarantine.
    free_rc[0] = 0
    drv._reclaim_quarantined_scratch()
    assert holder.scratch_quarantine == []


def test_env_flag_and_nonempty_name_caches_are_bounded():
    """P2.1: Fast byte-dict env-name caches must stay bounded under unbounded distinct names."""
    from jittor.compat.triton import backend
    for i in range(600):
        name = f"JT_TRITON_BOUND_TEST_VAR_{i}"
        assert backend._env_flag(name, True) is False
        assert backend._env_nonempty(name) is False
    for fn in (backend._env_flag, backend._env_nonempty):
        name_cache = next(d for d in fn.__defaults__ if isinstance(d, dict))
        assert len(name_cache) <= 256, f"{fn.__name__} cache unbounded: {len(name_cache)}"


def test_mutable_unhashable_constexpr_bypasses_cache_and_mixed_dict_keys_work(monkeypatch):
    """P1.6 & P2.3: Mutating an unhashable constexpr dataclass must not reuse stale cubin; mixed dict keys must not raise TypeError."""
    from dataclasses import dataclass
    import sys
    import types
    from jittor.compat.triton import backend

    @dataclass
    class _Cfg:
        block: int

    compiled_blocks = []

    def fake_compile(source, **kw):
        _, consts = source
        val = consts["C"]
        compiled_blocks.append(getattr(val, "block", val))
        return types.SimpleNamespace(
            metadata=types.SimpleNamespace(name=f"cfg_k{len(compiled_blocks)}", num_warps=4),
            asm={"cubin": f"cubin_{len(compiled_blocks)}".encode(), "ptx": ""},
        )

    fake_triton = types.SimpleNamespace(compile=fake_compile)
    fake_compiler = types.ModuleType("triton.compiler")
    fake_compiler.ASTSource = object
    fake_backends = types.ModuleType("triton.backends.compiler")
    fake_backends.GPUTarget = lambda *a: a
    fake_drv = types.SimpleNamespace(arch=89, is_rocm=False)

    class _DummyKernel:
        __name__ = "cfg_kernel"

    k = _DummyKernel()
    cache = {}
    monkeypatch.setattr(backend, "_COMPILE_CACHE", cache)
    monkeypatch.setattr(backend, "real_triton", lambda: fake_triton)
    monkeypatch.setattr(backend._Driver, "get", classmethod(lambda cls, d: fake_drv))
    monkeypatch.setattr(backend, "_make_ast_source", lambda cls, fn, sig, consts, aligned: (fn, dict(consts)))
    monkeypatch.setattr(backend, "_ptx_param_count", lambda *a: 0)
    monkeypatch.setitem(sys.modules, "triton.compiler", fake_compiler)
    monkeypatch.setitem(sys.modules, "triton.backends.compiler", fake_backends)

    # P1.6: Same mutable dataclass instance mutated in place must recompile (never reuse k1) and not pollute cache
    cfg = _Cfg(block=16)
    i1 = backend._compile(k, {"x": "*fp32", "C": "constexpr"}, {"C": cfg}, device=0)
    cfg.block = 128
    i2 = backend._compile(k, {"x": "*fp32", "C": "constexpr"}, {"C": cfg}, device=0)
    assert i1["name"] != i2["name"]
    assert compiled_blocks == [16, 128]
    assert len(cache) == 0

    # P2.3: Heterogeneous dict keys {0: 16, "k": 1} must encode cleanly without TypeError
    i3 = backend._compile(k, {"x": "*fp32", "C": "constexpr"}, {"C": {0: 16, "k": 1}}, device=0)
    i4 = backend._compile(k, {"x": "*fp32", "C": "constexpr"}, {"C": {"k": 1, 0: 16}}, device=0)
    assert i3["name"] == i4["name"]
    assert len(cache) == 1


def test_compound_memset_and_order_error_propagates_without_raw_pointer_launch(monkeypatch):
    """P1.7: _TritonStreamOrderError during memset recovery must quarantine guard and abort launch."""
    import inspect
    import types
    from jittor.compat.triton import backend

    def kern_fn(x):
        pass

    jitfn = types.SimpleNamespace(__name__="compound_fail_kern", fn=kern_fn, signature=inspect.signature(kern_fn))
    launched = []

    class _FakeRt:
        _has_cuda_events = True
        _has_stream_wait_event = True

        def cudaEventCreateWithFlags(self, out_p, flags):
            out_p._obj.value = 777
            return 0

        def cudaEventRecord(self, ev, stream):
            return 400  # Force _TritonStreamOrderError during recovery guard_release

        def cudaEventDestroy(self, ev):
            return 0

        def cudaFree(self, ptr):
            return 0

    drv = object.__new__(backend._Driver)
    drv.arch = 89
    drv.is_rocm = False
    drv.rt = _FakeRt()
    drv.lib = None
    drv.ensure_ctx = lambda: None
    drv.check_shared_memory = lambda s: None
    drv.ensure_dynamic_shared = lambda f, s: None
    drv.get_function = lambda c, n: types.SimpleNamespace(value=1)
    drv.alloc = lambda cap: 0x40000
    drv.memset0_async = lambda ptr, n, stream=None: (_ for _ in ()).throw(backend.JittorTritonError("cudaMemsetAsync -> error 1"))
    drv.launch = lambda *a, **kw: launched.append(True)

    class _Var:
        device_id = 0
        is_finished = True

    fake_jt = types.SimpleNamespace(
        sync=lambda *a, **kw: None,
        sync_all=lambda *a, **kw: None,
        core=types.SimpleNamespace(_preserve_step_readers=lambda vs: None),
    )
    key = (id(jitfn), (("x", "*fp32"),), frozenset(), (), 89, ())
    cache = {key: {
        "cubin": b"c", "ptx": "", "name": "compound_fail_kern", "num_warps": 4,
        "shared": 0, "scratch": 0, "has_scratch": False,
        "profile_scratch": 0, "has_profile_scratch": False,
        "has_tensordesc": False, "n_params": 1, "n_ptx_params": 1,
        "scratch_align": 1, "profile_scratch_align": 1, "kernel": jitfn,
    }}
    monkeypatch.setattr(backend, "_COMPILE_CACHE", cache)
    monkeypatch.setattr(backend._Driver, "get", classmethod(lambda cls, d: drv))
    monkeypatch.setattr(backend._Driver, "_insts", {0: drv})
    monkeypatch.setattr(backend, "_launch_stream", lambda: 42)
    monkeypatch.setattr(backend, "_get_jt", lambda: fake_jt)
    monkeypatch.setattr(backend, "_is_tensor", lambda v: isinstance(v, _Var))
    monkeypatch.setattr(backend, "_is_var", lambda v: isinstance(v, _Var))
    monkeypatch.setattr(backend, "_tensor_is_cuda", lambda v: True)
    monkeypatch.setattr(backend, "_ptr_sig", lambda v: "*fp32")
    monkeypatch.setattr(backend, "_tensor_ptr", lambda v: 0x2000)
    monkeypatch.setattr(backend, "_tensor_nbytes", lambda v, s: 64)
    monkeypatch.setattr(backend, "_tensor_is_contiguous", lambda v: True)
    monkeypatch.setattr(backend, "_tensor_byte_range", lambda v, p, s: (p, p + 64))
    monkeypatch.setattr(backend, "_stats_on", lambda: False)
    monkeypatch.setattr(backend, "_fast_sync_enabled", lambda: True)
    monkeypatch.setattr(backend, "_sync_before_launch_enabled", lambda fs: False)
    monkeypatch.setattr(backend, "_sync_after_launch_enabled", lambda fs: False)
    monkeypatch.setattr(backend, "_guard_enabled", lambda: True)
    monkeypatch.setattr(backend, "_guard_bytes", lambda: 64)
    monkeypatch.setattr(backend, "_guard_max_payload", lambda: 1024)
    monkeypatch.setattr(backend, "_fast_launcher", lambda: None)

    with pytest.raises(backend._TritonStreamOrderError) as exc_info:
        backend._run(jitfn, (_Var(),), {"stream": 42}, (1,))
    assert isinstance(exc_info.value.__cause__, backend.JittorTritonError)
    assert launched == [], "Kernel must NOT launch on raw pointer after compound memset + order failure"
    assert (0x40000, 4096) in drv._guard_pool_holder().quarantine


def test_uncacheable_constexpr_repeated_launches_deduplicate_driver_modules(monkeypatch):
    """P1.8: Repeated launches with uncacheable constexpr must deduplicate identical binaries in _Driver."""
    import dataclasses
    import inspect
    import sys
    import types
    from jittor.compat.triton import backend

    @dataclasses.dataclass
    class _Cfg:
        block: int

    def kern_fn(x, C):
        pass

    class _Param:
        def __init__(self, name, is_ce):
            self.name = name
            self.is_constexpr = is_ce
            self.default = inspect.Parameter.empty

    jitfn = types.SimpleNamespace(
        __name__="dedup_mod_kern",
        fn=kern_fn,
        signature=inspect.signature(kern_fn),
        params=[_Param("x", False), _Param("C", True)],
    )

    load_calls = []
    get_fn_calls = []
    next_handle = [100]

    class _FakeLib:
        def cuModuleLoadData(self, out_mod, img):
            next_handle[0] += 1
            out_mod._obj.value = next_handle[0]
            load_calls.append(next_handle[0])
            return 0

        def cuModuleGetFunction(self, out_fn, mod, name_b):
            next_handle[0] += 1
            out_fn._obj.value = next_handle[0]
            get_fn_calls.append((mod.value, name_b))
            return 0

    drv = object.__new__(backend._Driver)
    drv.arch = 89
    drv.is_rocm = False
    drv.lib = _FakeLib()
    drv.rt = None
    drv._modules = {}
    drv._modules_by_hash = {}
    drv._funcs = {}
    drv.check = lambda r, msg="": None
    drv.ensure_ctx = lambda: None
    drv.check_shared_memory = lambda s: None
    drv.ensure_dynamic_shared = lambda f, s: None
    drv.launch = lambda *a, **kw: None

    def _fake_compile(src, target=None, options=None):
        block = src[1]["C"].block
        # Return a brand-new bytes object on every call (like upstream Triton disk-cache reload)
        fresh_cubin = bytearray(f"CUBIN_BLOCK_{block}".encode())
        return types.SimpleNamespace(
            metadata=types.SimpleNamespace(name="dedup_mod_kern", num_warps=4, shared=0),
            asm={"cubin": bytes(fresh_cubin), "ptx": "", "ttir": ""},
        )

    fake_triton = types.SimpleNamespace(compile=_fake_compile, knobs=types.SimpleNamespace(runtime=None))
    fake_compiler = types.SimpleNamespace(ASTSource=object)
    fake_backends = types.SimpleNamespace(GPUTarget=lambda *a, **kw: a)

    class _Var:
        device_id = 0
        is_finished = True

    fake_jt = types.SimpleNamespace(
        sync=lambda *a, **kw: None,
        sync_all=lambda *a, **kw: None,
        core=types.SimpleNamespace(_preserve_step_readers=lambda vs: None),
    )

    cache = {}
    monkeypatch.setattr(backend, "_COMPILE_CACHE", cache)
    monkeypatch.setattr(backend, "real_triton", lambda: fake_triton)
    monkeypatch.setattr(backend._Driver, "get", classmethod(lambda cls, d: drv))
    monkeypatch.setattr(backend._Driver, "_insts", {0: drv})
    monkeypatch.setattr(backend, "_make_ast_source", lambda cls, fn, sig, consts, aligned: (fn, dict(consts)))
    monkeypatch.setattr(backend, "_ptx_param_count", lambda *a: 1)
    monkeypatch.setattr(backend, "_get_jt", lambda: fake_jt)
    monkeypatch.setattr(backend, "_is_tensor", lambda v: isinstance(v, _Var))
    monkeypatch.setattr(backend, "_is_var", lambda v: isinstance(v, _Var))
    monkeypatch.setattr(backend, "_tensor_is_cuda", lambda v: True)
    monkeypatch.setattr(backend, "_ptr_sig", lambda v: "*fp32")
    monkeypatch.setattr(backend, "_tensor_ptr", lambda v: 0x2000)
    monkeypatch.setattr(backend, "_stats_on", lambda: False)
    monkeypatch.setattr(backend, "_fast_sync_enabled", lambda: True)
    monkeypatch.setattr(backend, "_sync_before_launch_enabled", lambda fs: False)
    monkeypatch.setattr(backend, "_sync_after_launch_enabled", lambda fs: False)
    monkeypatch.setattr(backend, "_guard_enabled", lambda: False)
    monkeypatch.setattr(backend, "_fast_launcher", lambda: None)
    monkeypatch.setitem(sys.modules, "triton.compiler", fake_compiler)
    monkeypatch.setitem(sys.modules, "triton.backends.compiler", fake_backends)

    cfg = _Cfg(block=16)
    for _ in range(52):
        backend._run(jitfn, (_Var(), cfg), {}, (1,))
    assert len(cache) == 0
    assert len(load_calls) == 1
    assert len(drv._modules) == 1
    assert len(drv._funcs) == 1

    # Mutating cfg to emit distinct binary content loads a new module once and deduplicates repeats
    cfg.block = 32
    for _ in range(5):
        backend._run(jitfn, (_Var(), cfg), {}, (1,))
    assert len(cache) == 0
    assert len(load_calls) == 2
    assert len(drv._modules) == 2
    assert len(drv._funcs) == 2


def test_rocm_fast_launch_rejects_uncacheable_launch_options(monkeypatch):
    """P1.9: ROCm fast cache must decline uncacheable launch options (e.g. unhashable int subclass)."""
    import inspect
    import sys
    import types
    from jittor.compat.triton import backend

    class _UnhashableInt(int):
        __hash__ = None

    def kern_fn(x):
        pass

    class _Param:
        def __init__(self, name, is_ce=False):
            self.name = name
            self.is_constexpr = is_ce
            self.default = inspect.Parameter.empty

    jitfn = types.SimpleNamespace(
        __name__="rocm_opt_kern",
        fn=kern_fn,
        signature=inspect.signature(kern_fn),
        params=[_Param("x", False)],
    )

    class _FakeVar:
        is_cuda = True
        device_id = 0
        is_finished = True
        device_ptr_ready = 0x2000

        def numel(self):
            return 16

    launched_blocks = []

    drv = object.__new__(backend._Driver)
    drv.arch = "gfx928"
    drv.is_rocm = True
    drv.warp_size = 64
    drv.lib = None
    drv.rt = None
    drv.ensure_ctx = lambda: None
    drv.check_shared_memory = lambda s: None
    drv.ensure_dynamic_shared = lambda f, s: None
    drv.get_function = lambda cubin, name: types.SimpleNamespace(value=1)
    drv.launch = lambda func, grid, block, shared, params, stream=None: launched_blocks.append(block[0])
    drv.launch_rocm_fast = lambda func, gx, gy, gz, bx, by, bz, shared, stream, vals: launched_blocks.append(bx)

    def _fake_compile(src, target=None, options=None):
        nw = int((options or {}).get("num_warps", 4))
        return types.SimpleNamespace(
            metadata=types.SimpleNamespace(name=f"rocm_opt_w{nw}", num_warps=nw, shared=0),
            asm={"hsaco": f"HSACO_{nw}".encode(), "ptx": "", "ttir": ""},
        )

    fake_triton = types.SimpleNamespace(compile=_fake_compile, knobs=types.SimpleNamespace(runtime=None))
    fake_compiler = types.SimpleNamespace(ASTSource=object)
    fake_backends = types.SimpleNamespace(GPUTarget=lambda *a, **kw: a)
    fake_jt = types.SimpleNamespace(
        Var=_FakeVar,
        current_device=lambda: 0,
        sync=lambda *a, **kw: None,
        sync_all=lambda *a, **kw: None,
        core=types.SimpleNamespace(
            _preserve_step_readers=lambda vs: None,
            graph_capture_active=lambda: False,
            _state_capture_active=lambda: False,
        ),
        compiler=types.SimpleNamespace(has_rocm=True),
    )

    fast_cache = {}
    compile_cache = {}
    monkeypatch.setattr(backend, "_FAST_COMPILE_CACHE", fast_cache)
    monkeypatch.setattr(backend, "_COMPILE_CACHE", compile_cache)
    monkeypatch.setattr(backend, "_JT_MOD", fake_jt)
    monkeypatch.setattr(backend, "_JT_VAR_TYPE", _FakeVar)
    monkeypatch.setattr(backend, "_IS_ROCM_BACKEND", True)
    monkeypatch.setattr(backend, "_CAPTURE_STATE", types.SimpleNamespace(stack=[]))
    monkeypatch.setattr(backend, "_JT_GRAPH_CAPTURE_ACTIVE", lambda: False)
    monkeypatch.setattr(backend, "_JT_STATE_CAPTURE_ACTIVE", lambda: False)
    monkeypatch.setattr(backend, "_rocm_fast_env_allowed", lambda: True)
    monkeypatch.setattr(backend, "_get_jt", lambda: fake_jt)
    monkeypatch.setattr(backend, "real_triton", lambda: fake_triton)
    monkeypatch.setattr(backend._Driver, "get", classmethod(lambda cls, d: drv))
    monkeypatch.setattr(backend._Driver, "_insts", {0: drv})
    monkeypatch.setattr(backend, "_make_ast_source", lambda cls, fn, sig, consts, aligned: (fn, dict(consts)))
    monkeypatch.setattr(backend, "_ptx_param_count", lambda *a: 0)
    monkeypatch.setattr(backend, "_is_tensor", lambda v: isinstance(v, _FakeVar))
    monkeypatch.setattr(backend, "_is_var", lambda v: isinstance(v, _FakeVar))
    monkeypatch.setattr(backend, "_tensor_is_cuda", lambda v: True)
    monkeypatch.setattr(backend, "_ptr_sig", lambda v: "*fp32")
    monkeypatch.setattr(backend, "_tensor_ptr", lambda v: 0x2000)
    monkeypatch.setattr(backend, "_stats_on", lambda: False)
    monkeypatch.setattr(backend, "_fast_sync_enabled", lambda: True)
    monkeypatch.setattr(backend, "_sync_before_launch_enabled", lambda fs: False)
    monkeypatch.setattr(backend, "_sync_after_launch_enabled", lambda fs: False)
    monkeypatch.setattr(backend, "_guard_enabled", lambda: False)
    monkeypatch.setattr(backend, "_fast_launcher", lambda: None)
    monkeypatch.setattr(backend, "_ambient_runtime", lambda: None)
    monkeypatch.setattr(backend, "_launch_stream", lambda: 0)
    monkeypatch.setitem(sys.modules, "triton.compiler", fake_compiler)
    monkeypatch.setitem(sys.modules, "triton.backends.compiler", fake_backends)

    # Sanity check: regular int options DO take the ROCm fast path
    assert backend._try_rocm_fast_run(jitfn, (_FakeVar(),), {"num_warps": 4}, (1,)) is True
    assert launched_blocks == [256]
    assert len(fast_cache) == 1
    fast_cache.clear()
    compile_cache.clear()
    launched_blocks.clear()

    # All 3 option-count branches must decline uncacheable options without polluting _FAST_COMPILE_CACHE
    assert backend._try_rocm_fast_run(jitfn, (_FakeVar(),), {"num_warps": _UnhashableInt(4)}, (1,)) is False
    assert backend._try_rocm_fast_run(jitfn, (_FakeVar(),), {"num_warps": _UnhashableInt(4), "num_stages": 2}, (1,)) is False
    assert backend._try_rocm_fast_run(jitfn, (_FakeVar(),), {"num_warps": _UnhashableInt(4), "num_stages": 2, "maxnreg": 64}, (1,)) is False
    assert len(fast_cache) == 0

    # End-to-end _run must fall back cleanly and launch with distinct block sizes 256 then 512
    backend._run(jitfn, (_FakeVar(),), {"num_warps": _UnhashableInt(4)}, (1,))
    backend._run(jitfn, (_FakeVar(),), {"num_warps": _UnhashableInt(8)}, (1,))
    assert launched_blocks == [256, 512], f"Expected [256, 512], got {launched_blocks}"
    assert len(fast_cache) == 0
    assert len(compile_cache) == 0
