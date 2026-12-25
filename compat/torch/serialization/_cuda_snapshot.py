"""Opt-in staging for large contiguous CUDA tensors in portable checkpoints."""
import ctypes
from functools import lru_cache
import threading
import weakref

import numpy as np


class _Staging:
    """Recycle pinned storage only after the last exported buffer disappears."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.used = 0
        self.lock = threading.Lock()
        self.free = {}

    def _release(self, size, storage):
        with self.lock:
            self.free.setdefault(size, []).append(storage)

    def take(self, torch, shape, size):
        with self.lock:
            pool = self.free.get(size)
            if pool:
                host = pool.pop()
            else:
                if self.used + size > self.capacity:
                    return None
                host = torch.empty((size,), dtype=torch.uint8, device="cpu", pin_memory=True)
                if not host.is_pinned() or host.numel() != size:
                    raise RuntimeError("expected pinned host storage for checkpoint")
                self.used += size
        address = int(host.data_ptr())
        if not address:
            raise RuntimeError("missing pinned checkpoint buffer")
        owner = (ctypes.c_ubyte * size).from_address(address)
        # np.frombuffer keeps the exporting ctypes object alive through slicing
        # and PickleBuffer. Never tie the lease to just the outer ndarray.
        weakref.finalize(owner, self._release, size, host).atexit = False
        return np.frombuffer(owner, dtype=np.float16).reshape(shape)


_POOL = _Staging(2 << 30)


@lru_cache(maxsize=1)
def _driver():
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    lib.cuPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    return lib


def capture(torch, operands):
    """Return index-to-array for eligible operands after caller synchronization."""
    selected = {}
    current = None
    for index, tensor in enumerate(operands):
        # A shared physical storage root can also be a native Var.
        if (getattr(getattr(tensor, "device", None), "type", None) != "cuda"
                or not callable(getattr(tensor, "untyped_storage", None))
                or not callable(getattr(tensor, "storage_offset", None))
                or tensor.dtype != torch.float16
                or tensor.numel() < (1 << 19) or not tensor._storage_is_contiguous()
                or tensor.storage_offset() != 0):
            continue
        if current is None:
            current = torch.cuda.current_device()
        if tensor.device.index not in (None, current):
            continue
        size = int(tensor.numel()) * 2
        if int(tensor.untyped_storage().nbytes()) != size:
            continue
        addr = int(tensor._mem_ptr_now)
        if not addr or addr != int(tensor.data_ptr()):
            continue
        shape = tuple(int(i) for i in tensor.shape)
        if int(np.prod(shape, dtype=np.int64)) * 2 != size:
            continue
        driver = _driver()
        for attr, expected in ((2, 2), (9, current)):
            actual = ctypes.c_int()
            rc = driver.cuPointerGetAttribute(ctypes.byref(actual), attr, addr)
            if rc or actual.value != expected:
                raise RuntimeError(f"CUDA checkpoint pointer attribute {attr} mismatch ({rc})")
        array = _POOL.take(torch, shape, size)
        if array is None:
            # Keep the pinned-memory cap even when another file still owns a
            # lease. A synchronous DtoH copy also accepts private pageable
            # memory and does not require an intermediate fetch tensor.
            array = np.empty(shape, dtype=np.float16)
        if addr != int(tensor._mem_ptr_now):
            raise RuntimeError("CUDA tensor moved before checkpoint copy")
        rc = driver.cuMemcpyDtoH_v2(array.ctypes.data, addr, size)
        if rc:
            raise RuntimeError(f"CUDA checkpoint transfer failed ({rc})")
        selected[index] = array
    return selected
