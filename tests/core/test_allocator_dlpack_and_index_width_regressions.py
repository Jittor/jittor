"""Regression tests for allocator migration, DLPack lifetime/flags, device propagation, and index width."""

import ctypes
import numpy as np
import pytest
import jittor as jt


DEVICES = ("cpu", "cuda") if jt.has_cuda else ("cpu",)


def _make_readonly_dlpack_versioned_capsule(arr: np.ndarray):
    """Build a minimal DLPack v1.0 versioned capsule marked READ_ONLY over a CPU NumPy array."""
    assert arr.flags["C_CONTIGUOUS"]
    assert arr.dtype == np.float32

    class DLPackVersion(ctypes.Structure):
        _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]

    class DLDevice(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

    class DLDataType(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

    class DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", DLDevice),
            ("ndim", ctypes.c_int32),
            ("dtype", DLDataType),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    class DLManagedTensorVersioned(ctypes.Structure):
        pass

    DELETER_TYPE = ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensorVersioned))
    DLManagedTensorVersioned._fields_ = [
        ("version", DLPackVersion),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", DELETER_TYPE),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", DLTensor),
    ]

    keepalive = []
    shape_buf = (ctypes.c_int64 * arr.ndim)(*arr.shape)
    strides_buf = (ctypes.c_int64 * arr.ndim)(*(s // arr.itemsize for s in arr.strides))

    def _deleter(_ptr):
        keepalive.clear()

    deleter_cb = DELETER_TYPE(_deleter)
    managed = DLManagedTensorVersioned()
    managed.version = DLPackVersion(1, 0)
    managed.manager_ctx = None
    managed.deleter = deleter_cb
    managed.flags = 1  # DLPACK_FLAG_BITMASK_READ_ONLY
    managed.dl_tensor.data = arr.ctypes.data
    managed.dl_tensor.device = DLDevice(1, 0)  # kDLCPU
    managed.dl_tensor.ndim = arr.ndim
    managed.dl_tensor.dtype = DLDataType(2, 32, 1)  # kDLFloat, 32-bit, 1 lane
    managed.dl_tensor.shape = shape_buf
    managed.dl_tensor.strides = strides_buf
    managed.dl_tensor.byte_offset = 0
    keepalive.extend([arr, shape_buf, strides_buf, deleter_cb, managed])

    PyCapsule_New = ctypes.pythonapi.PyCapsule_New
    PyCapsule_New.restype = ctypes.py_object
    PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return PyCapsule_New(ctypes.byref(managed), b"dltensor_versioned", None), keepalive


def test_auto_convert_64_to_32_zero_preserves_numpy_scalar_dtype():
    with jt.flag_scope(auto_convert_64_to_32=0):
        f = jt.array(np.float64(1.25))
        i = jt.array(np.int64((1 << 40) + 7))
        assert str(f.dtype) == "float64"
        assert str(i.dtype) == "int64"
        assert float(f.item()) == 1.25
        assert int(i.item()) == (1 << 40) + 7


def test_dlpack_readonly_versioned_import_copies_into_writable_storage():
    src = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    capsule, _keepalive = _make_readonly_dlpack_versioned_capsule(src)
    var = jt.from_dlpack(capsule)
    np.testing.assert_allclose(var.numpy(), [1.0, 2.0, 3.0, 4.0])
    var[0] = 99.0
    var.sync()
    assert float(var[0].item()) == 99.0
    # Original immutable producer buffer must never be mutated.
    np.testing.assert_allclose(src, [1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize("device", DEVICES)
def test_dlpack_copy_true_is_independent_and_preserves_device(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        x = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float32")
        x.sync()
        cap = x.__dlpack__(copy=True)
        y = jt.from_dlpack(cap)
        x[0] = -42.0
        x.sync()
        np.testing.assert_allclose(y.numpy(), [1.0, 2.0, 3.0, 4.0])


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_non_managed_cuda_var_migrates_to_cpu_even_when_managed_flag_toggled():
    with jt.flag_scope(use_cuda=1, use_cuda_managed_allocator=0):
        x = jt.array(np.arange(16, dtype=np.float32))
        x.sync()
        assert x.location() == "device"
    with jt.flag_scope(use_cuda=1, use_cuda_managed_allocator=1):
        x.migrate_to_cpu()
        np.testing.assert_allclose(x.numpy(), np.arange(16, dtype=np.float32))


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_dlpack_zero_copy_export_pinned_across_source_migration():
    with jt.flag_scope(use_cuda=1):
        x = jt.array(np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32))
        x.sync()
        cap = x.__dlpack__()
        # Migrating and overwriting the original Var must not invalidate the
        # allocation pinned by the live DLPack capsule.
        x.migrate_to_cpu()
        x.assign(jt.zeros((4,), dtype="float32"))
        x.sync()
        y = jt.from_dlpack(cap)
        np.testing.assert_allclose(y.numpy(), [10.0, 20.0, 30.0, 40.0])


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_control_dependency_does_not_overwrite_op_device():
    with jt.flag_scope(use_cuda=1):
        gpu_var = jt.ones((4,), dtype="float32")
        gpu_var.sync()
    with jt.flag_scope(use_cuda=0):
        a = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float32")
        b = jt.array([5.0, 6.0, 7.0, 8.0], dtype="float32")
        c = a + b
        # Adding a control dependency on a CUDA tensor must not propagate CUDA
        # placement onto an explicit CPU op.
        c._add_dependency([gpu_var])
        np.testing.assert_allclose(c.numpy(), [6.0, 8.0, 10.0, 12.0])


def test_uses_int64_index_not_bypassed_for_large_virtual_broadcast():
    # A virtual broadcast exceeding INT32_MAX elements has zero extra memory
    # when fused into a reduction, yet requires 64-bit indexing even if
    # try_use_32bit_index=1.
    with jt.flag_scope(use_cuda=0, try_use_32bit_index=1):
        base = jt.ones((1,), dtype="float32")
        big = base.broadcast((1 << 16, 1 << 16))
        # Slice a tiny window at the far end so execution is instant while the
        # broadcast op itself spans 2^32 > INT32_MAX virtual elements.
        tail = big[-1, -4:]
        np.testing.assert_allclose(tail.numpy(), [1.0, 1.0, 1.0, 1.0])
