"""Regression tests for DLPack READ_ONLY CUDA DMA lifetime, copy=False, and async device query."""

import ctypes
import functools
import gc
import importlib.util
from pathlib import Path
import threading
import numpy as np
import pytest
import jittor as jt

from _helpers import capability


@functools.lru_cache(maxsize=1)
def _dlpack_capi():
    """Lazily load DLPack ctypes structs and PyCapsule wrappers from test_dlpack_lifetime.py."""
    path = Path(__file__).with_name("test_dlpack_lifetime.py")
    spec = importlib.util.spec_from_file_location("_dlpack_lifetime_capi", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ReadOnlyProducer:
    """Owns all ctypes structs and callbacks for the full lifetime of a test."""

    def __init__(self, data_ptr, shape, strides, device_type, device_id=0, on_delete=None):
        capi = _dlpack_capi()
        self._capi = capi
        self.shape = (ctypes.c_int64 * len(shape))(*shape)
        self.strides = None if strides is None else (ctypes.c_int64 * len(strides))(*strides)
        self.deleter_calls = 0
        self.callback_errors = []
        self._on_delete = on_delete

        def _release(_ptr):
            self.deleter_calls += 1
            if self._on_delete is not None:
                try:
                    self._on_delete()
                except Exception as exc:
                    self.callback_errors.append(exc)

        self._deleter = capi._VersionedDeleter(_release)
        self.managed = capi._DLManagedTensorVersioned()
        self.managed.version = capi._DLPackVersion(1, 0)
        self.managed.manager_ctx = None
        self.managed.deleter = self._deleter
        self.managed.flags = 1  # DLPACK_FLAG_BITMASK_READ_ONLY
        self.managed.dl_tensor = capi._DLTensor(
            data_ptr,
            capi._DLDevice(device_type, device_id),
            len(shape),
            capi._DLDataType(2, 32, 1),  # float32
            self.shape,
            self.strides,
            0,
        )

        valid = capi._capsule_is_valid
        get_ptr = capi._capsule_get_pointer

        def _cap_dtor(cap_ptr):
            if valid(cap_ptr, b"dltensor_versioned"):
                ptr = get_ptr(cap_ptr, b"dltensor_versioned")
                if ptr:
                    _release(ptr)

        self._cap_dtor = capi._CapsuleDestructor(_cap_dtor)

    def capsule(self):
        return self._capi._capsule_new(
            ctypes.byref(self.managed), b"dltensor_versioned", self._cap_dtor
        )

    def is_live(self, cap):
        return bool(self._capi._capsule_is_valid(id(cap), b"dltensor_versioned"))


def _classic_capsule_data_ptr(cap) -> int:
    """Read DLTensor.data directly from a live classic capsule without syncing or importing."""
    capi = _dlpack_capi()
    assert capi._capsule_is_valid(id(cap), b"dltensor")
    raw = capi._capsule_get_pointer(id(cap), b"dltensor")
    assert raw
    managed = ctypes.cast(raw, ctypes.POINTER(capi._DLManagedTensor)).contents
    return int(managed.dl_tensor.data) + int(managed.dl_tensor.byte_offset)


def _load_cudart():
    for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _require_cuda():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("NVIDIA CUDA backend required")


def _cleanup():
    gc.collect()
    jt.gc()


def test_from_dlpack_copy_false_rejects_readonly_before_consuming():
    with jt.flag_scope(use_cuda=0):
        src = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        producer = _ReadOnlyProducer(src.ctypes.data, (4,), None, device_type=1, device_id=0)
        cap = producer.capsule()
        assert len(jt.core.dlpack_peek(cap)) == 3
        shape, strides, aliasable, read_only = jt.core.dlpack_peek(cap, True)
        assert tuple(shape) == (4,) and strides is None and aliasable and read_only

        with pytest.raises(BufferError, match="read-only"):
            jt.from_dlpack(cap, copy=False)
        assert producer.is_live(cap)
        assert producer.deleter_calls == 0

        imported = jt.from_dlpack(cap)
        assert producer.deleter_calls == 1
        np.testing.assert_array_equal(imported.numpy(), src)
        imported[0] = 77.0
        imported.sync()
        np.testing.assert_array_equal(src, [1.0, 2.0, 3.0, 4.0])
        del imported, cap
        _cleanup()
        assert producer.deleter_calls == 1
        assert not producer.callback_errors


def test_from_dlpack_copy_true_materializes_dense_zero_stride_readonly():
    with jt.flag_scope(use_cuda=0):
        scalar_buf = np.array([3.5], dtype=np.float32)
        producer = _ReadOnlyProducer(
            scalar_buf.ctypes.data, (4,), (0,), device_type=1, device_id=0
        )
        cap = producer.capsule()
        copied = jt.from_dlpack(cap, copy=True)
        assert producer.deleter_calls == 1
        assert copied._storage_is_contiguous()
        np.testing.assert_array_equal(copied.numpy(), [3.5, 3.5, 3.5, 3.5])
        copied[1] = 9.0
        copied.sync()
        np.testing.assert_array_equal(copied.numpy(), [3.5, 9.0, 3.5, 3.5])
        np.testing.assert_array_equal(scalar_buf, [3.5])
        del copied, cap
        _cleanup()
        assert not producer.callback_errors


def test_from_dlpack_negative_stride_cpu_under_use_cuda():
    _require_cuda()
    with jt.flag_scope(use_cuda=1):
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        rev = arr[::-1, :]
        y = jt.from_dlpack(rev)
        assert y.location() == "cpu"
        np.testing.assert_array_equal(y.numpy(), rev)
        del y
    _cleanup()


def test_readonly_cuda_dlpack_import_waits_for_d2d_copy_before_release_producer():
    _require_cuda()
    cudart = _load_cudart()
    if cudart is None:
        pytest.skip("libcudart unavailable")

    cudart.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    cudart.cudaStreamCreateWithFlags.restype = ctypes.c_int
    cudart.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamDestroy.restype = ctypes.c_int
    cudart.cudaMemsetAsync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
    cudart.cudaMemsetAsync.restype = ctypes.c_int
    cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamSynchronize.restype = ctypes.c_int

    other_stream = ctypes.c_void_p()
    assert cudart.cudaStreamCreateWithFlags(ctypes.byref(other_stream), 1) == 0
    poison_rcs = []
    try:
        with jt.flag_scope(use_cuda=1):
            n = 1 << 22  # 16 MB
            src = jt.full((n,), 42.0, dtype="float32")
            src.sync(device_sync=True, weak_sync=False)
            src_ptr = src._storage_address
            nbytes = n * 4

            m = jt.ones((2048, 2048), dtype="float32")
            m.sync(device_sync=True, weak_sync=False)
            busy = m
            for _ in range(16):
                busy = jt.matmul(busy, m)
            busy.sync(device_sync=False, weak_sync=False)

            def _poison_source_immediately():
                rc1 = cudart.cudaMemsetAsync(ctypes.c_void_p(src_ptr), 0, nbytes, other_stream)
                rc2 = cudart.cudaStreamSynchronize(other_stream)
                poison_rcs.append((rc1, rc2))

            producer = _ReadOnlyProducer(
                src_ptr, (n,), None, device_type=2, device_id=0,
                on_delete=_poison_source_immediately,
            )
            cap = producer.capsule()
            imported = jt.core.from_dlpack_capsule(cap, None, 0, True)
            assert producer.deleter_calls == 1
            assert not producer.callback_errors
            assert poison_rcs == [(0, 0)], poison_rcs
            src_after = src.numpy()
            assert float(src_after.min()) == 0.0 and float(src_after.max()) == 0.0
            got = imported.numpy()
            assert float(got.min()) == 42.0 and float(got.max()) == 42.0, (
                f"READ_ONLY GPU copy raced with deleter: min={got.min()}, max={got.max()}"
            )
            del busy, m, src, imported, cap
            jt.sync_all(True)
    finally:
        cudart.cudaStreamDestroy(other_stream)
        _cleanup()


def test_readonly_cuda_dlpack_import_rejected_during_graph_capture():
    _require_cuda()
    if not jt.core.graph_capture_supported():
        pytest.skip("CUDA graph capture unsupported")
    with jt.flag_scope(use_cuda=1):
        src = jt.ones((8,), dtype="float32")
        src.sync(device_sync=True, weak_sync=False)
        producer = _ReadOnlyProducer(src._storage_address, (8,), None, device_type=2, device_id=0)
        cap = producer.capsule()
        assert jt.core.graph_capture_begin()
        try:
            with pytest.raises(RuntimeError, match="graph capture"):
                jt.from_dlpack(cap)
        finally:
            handle = jt.core.graph_capture_end()
            if handle:
                jt.core.graph_release(handle)
        assert producer.is_live(cap)
        assert producer.deleter_calls == 0
        imported = jt.from_dlpack(cap)
        assert producer.deleter_calls == 1
        np.testing.assert_array_equal(imported.numpy(), np.ones(8, dtype=np.float32))
        del imported, src, cap
        jt.sync_all(True)
    _cleanup()


def test_dlpack_device_and_stream_minus_one_record_zero_device_waits():
    _require_cuda()
    cudart = _load_cudart()
    if cudart is None:
        pytest.skip("libcudart unavailable")

    cudart.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    cudart.cudaStreamCreateWithFlags.restype = ctypes.c_int
    cudart.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamDestroy.restype = ctypes.c_int
    cudart.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
    ]
    cudart.cudaMemcpyAsync.restype = ctypes.c_int
    cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamSynchronize.restype = ctypes.c_int

    consumer_stream = ctypes.c_void_p()
    assert cudart.cudaStreamCreateWithFlags(ctypes.byref(consumer_stream), 1) == 0
    user_stream = jt.core._cuda_user_stream_create(0)
    try:
        with jt.flag_scope(use_cuda=1):
            # Note: step_trace_waits() deterministically checks instrumented
            # DeviceWaitScope entries (the path VarHolder::sync(true) takes).
            # 1. Explicit-placed pending Var: __dlpack_device__() neither
            # materializes the tensor nor calls DeviceWaitScope.
            base = jt.ones((8,), dtype="float32").to_device(0)
            pending_explicit = base * 2.0
            jt.core.step_trace_start(1)
            try:
                assert pending_explicit.location() == "none"
                assert pending_explicit.__dlpack_device__() == (2, 0)
                assert pending_explicit.location() == "none"
            finally:
                jt.core.step_trace_stop()
            assert len(jt.core.step_trace_waits()) == 0
            jt.core.step_trace_clear()

            # 2. Implicit pending Vars on default stream: __dlpack_device__() and
            # __dlpack__(stream=-1, dl_device=(2, 0)) must record zero device waits.
            seed = jt.array(np.arange(16, dtype=np.float32))
            seed.sync(device_sync=True, weak_sync=False)
            x = seed * 3.0
            y = seed * 5.0
            jt.core.step_trace_start(1)
            try:
                assert x.__dlpack_device__() == (2, 0)
                cap_nosync = y.__dlpack__(stream=-1, dl_device=(2, 0))
            finally:
                jt.core.step_trace_stop()
            assert len(jt.core.step_trace_waits()) == 0
            jt.core.step_trace_clear()

            # 3. Implicit pending Var on a non-default user stream: device discovery
            # and stream=-1 export still record zero device waits, and switching back
            # to the default stream before __dlpack__(stream=consumer_stream) orders
            # consumer_stream after the user-stream producer via GPU event wait.
            a = jt.ones((1024, 1024), dtype="float32")
            a.sync(device_sync=True, weak_sync=False)
            jt.core._cuda_user_stream_set_current(0, user_stream)
            try:
                prod_u = jt.matmul(a, a)
                for _ in range(3):
                    prod_u = jt.matmul(prod_u, a)
                u_nosync = seed * 7.0
                jt.core.step_trace_start(1)
                try:
                    assert prod_u.__dlpack_device__() == (2, 0)
                    cap_u_nosync = u_nosync.__dlpack__(stream=-1, dl_device=(2, 0))
                finally:
                    jt.core.step_trace_stop()
                assert len(jt.core.step_trace_waits()) == 0
                jt.core.step_trace_clear()
            finally:
                jt.core._cuda_user_stream_set_current(0, 0)

            # Now on default stream: export prod_u onto consumer_stream with zero host waits.
            jt.core.step_trace_start(1)
            try:
                cap_u = prod_u.__dlpack__(stream=int(consumer_stream.value))
            finally:
                jt.core.step_trace_stop()
            assert len(jt.core.step_trace_waits()) == 0
            jt.core.step_trace_clear()

            data_ptr = _classic_capsule_data_ptr(cap_u)
            host_buf = np.zeros((1024, 1024), dtype=np.float32)
            rc = cudart.cudaMemcpyAsync(
                ctypes.c_void_p(host_buf.ctypes.data),
                ctypes.c_void_p(data_ptr),
                host_buf.nbytes,
                2,  # cudaMemcpyDeviceToHost
                consumer_stream,
            )
            assert rc == 0
            assert cudart.cudaStreamSynchronize(consumer_stream) == 0
            expected_u = float(1024 ** 4)
            np.testing.assert_allclose(host_buf[0, 0], expected_u, rtol=1e-4)
            np.testing.assert_allclose(host_buf[-1, -1], expected_u, rtol=1e-4)

            # 4. Contrast: stream=None MUST still perform a device wait.
            z = seed * 11.0
            jt.core.step_trace_start(1)
            try:
                cap_sync = z.__dlpack__(stream=None, dl_device=(2, 0))
            finally:
                jt.core.step_trace_stop()
            assert len(jt.core.step_trace_waits()) > 0
            jt.core.step_trace_clear()

            jt.sync_all(True)
            np.testing.assert_array_equal(
                jt.from_dlpack(cap_nosync).numpy(), np.arange(16, dtype=np.float32) * 5.0
            )
            np.testing.assert_array_equal(
                jt.from_dlpack(cap_u_nosync).numpy(), np.arange(16, dtype=np.float32) * 7.0
            )
            np.testing.assert_array_equal(
                jt.from_dlpack(cap_sync).numpy(), np.arange(16, dtype=np.float32) * 11.0
            )
            del cap_nosync, cap_u_nosync, cap_u, cap_sync, prod_u, u_nosync, x, y, z, a, seed, pending_explicit, base
            jt.sync_all(True)
    finally:
        jt.core._cuda_user_stream_set_current(0, 0)
        jt.core._cuda_user_stream_destroy(0, user_stream)
        cudart.cudaStreamDestroy(consumer_stream)
        jt.core.step_trace_clear()
        _cleanup()


def test_cross_thread_dlpack_device_then_stream_export_orders_producer():
    _require_cuda()
    cudart = _load_cudart()
    if cudart is None:
        pytest.skip("libcudart unavailable")

    cudart.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    cudart.cudaStreamCreateWithFlags.restype = ctypes.c_int
    cudart.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamDestroy.restype = ctypes.c_int
    cudart.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
    ]
    cudart.cudaMemcpyAsync.restype = ctypes.c_int
    cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamSynchronize.restype = ctypes.c_int

    consumer_stream = ctypes.c_void_p()
    assert cudart.cudaStreamCreateWithFlags(ctypes.byref(consumer_stream), 1) == 0
    errors = []
    try:
        with jt.flag_scope(use_cuda=1):
            a = jt.ones((1024, 1024), dtype="float32")
            a.sync(device_sync=True, weak_sync=False)
            product = jt.matmul(a, a)
            for _ in range(4):
                product = jt.matmul(product, a)

            def _produce_on_thread1():
                try:
                    with jt.flag_scope(use_cuda=1):
                        dev = product.__dlpack_device__()
                        assert dev == (2, 0), dev
                except Exception as exc:
                    errors.append(exc)

            th = threading.Thread(target=_produce_on_thread1)
            th.start()
            th.join(timeout=30.0)
            assert not th.is_alive(), "producer thread did not finish in time"
            assert not errors, errors

            # Export on main thread targeting consumer_stream and read DLTensor.data
            # directly from the live capsule (no from_dlpack / _storage_address sync).
            cap = product.__dlpack__(stream=int(consumer_stream.value))
            data_ptr = _classic_capsule_data_ptr(cap)
            host_buf = np.zeros((1024, 1024), dtype=np.float32)
            rc = cudart.cudaMemcpyAsync(
                ctypes.c_void_p(host_buf.ctypes.data),
                ctypes.c_void_p(data_ptr),
                host_buf.nbytes,
                2,  # cudaMemcpyDeviceToHost
                consumer_stream,
            )
            assert rc == 0
            assert cudart.cudaStreamSynchronize(consumer_stream) == 0
            expected_val = float(1024 ** 5)
            np.testing.assert_allclose(host_buf[0, 0], expected_val, rtol=1e-4)
            np.testing.assert_allclose(host_buf[-1, -1], expected_val, rtol=1e-4)
            del cap, product, a
            jt.sync_all(True)
    finally:
        cudart.cudaStreamDestroy(consumer_stream)
        _cleanup()


def test_reverse_stream_switch_and_strided_copy_export_order():
    _require_cuda()
    cudart = _load_cudart()
    if cudart is None:
        pytest.skip("libcudart unavailable")

    cudart.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    cudart.cudaStreamCreateWithFlags.restype = ctypes.c_int
    cudart.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamDestroy.restype = ctypes.c_int
    cudart.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
    ]
    cudart.cudaMemcpyAsync.restype = ctypes.c_int
    cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamSynchronize.restype = ctypes.c_int

    consumer_stream = ctypes.c_void_p()
    assert cudart.cudaStreamCreateWithFlags(ctypes.byref(consumer_stream), 1) == 0
    user_stream = jt.core._cuda_user_stream_create(0)
    try:
        with jt.flag_scope(use_cuda=1):
            a = jt.ones((1024, 1024), dtype="float32")
            a.sync(device_sync=True, weak_sync=False)

            # 1. Reverse transition: implicit discovery on default stream, then
            # switch to a non-default user stream and export to consumer_stream.
            prod_def = jt.matmul(a, a)
            for _ in range(3):
                prod_def = jt.matmul(prod_def, a)
            assert prod_def.__dlpack_device__() == (2, 0)

            jt.core._cuda_user_stream_set_current(0, user_stream)
            try:
                cap_rev = prod_def.__dlpack__(stream=int(consumer_stream.value))
            finally:
                jt.core._cuda_user_stream_set_current(0, 0)

            ptr_rev = _classic_capsule_data_ptr(cap_rev)
            host_rev = np.zeros((1024, 1024), dtype=np.float32)
            assert cudart.cudaMemcpyAsync(
                ctypes.c_void_p(host_rev.ctypes.data),
                ctypes.c_void_p(ptr_rev),
                host_rev.nbytes,
                2,
                consumer_stream,
            ) == 0
            assert cudart.cudaStreamSynchronize(consumer_stream) == 0
            expected = float(1024 ** 4)
            np.testing.assert_allclose(host_rev[0, 0], expected, rtol=1e-4)
            np.testing.assert_allclose(host_rev[-1, -1], expected, rtol=1e-4)

            # 2. Strided copy=True export across a stream switch: materialize on
            # user_stream via __dlpack_device__(), switch back to default stream,
            # and export a non-contiguous slice with copy=True & stream=consumer_stream.
            jt.core._cuda_user_stream_set_current(0, user_stream)
            try:
                prod_u = jt.matmul(a, a)
                for _ in range(3):
                    prod_u = jt.matmul(prod_u, a)
                assert prod_u.__dlpack_device__() == (2, 0)
            finally:
                jt.core._cuda_user_stream_set_current(0, 0)

            strided_view = prod_u[:, ::2]
            assert not strided_view._storage_is_contiguous()
            cap_strided = strided_view.__dlpack__(
                stream=int(consumer_stream.value), copy=True
            )
            ptr_strided = _classic_capsule_data_ptr(cap_strided)
            host_strided = np.zeros((1024, 512), dtype=np.float32)
            assert cudart.cudaMemcpyAsync(
                ctypes.c_void_p(host_strided.ctypes.data),
                ctypes.c_void_p(ptr_strided),
                host_strided.nbytes,
                2,
                consumer_stream,
            ) == 0
            assert cudart.cudaStreamSynchronize(consumer_stream) == 0
            np.testing.assert_allclose(host_strided[0, 0], expected, rtol=1e-4)
            np.testing.assert_allclose(host_strided[-1, -1], expected, rtol=1e-4)

            del cap_rev, cap_strided, strided_view, prod_def, prod_u, a
            jt.sync_all(True)
    finally:
        jt.core._cuda_user_stream_set_current(0, 0)
        jt.core._cuda_user_stream_destroy(0, user_stream)
        cudart.cudaStreamDestroy(consumer_stream)
        _cleanup()
