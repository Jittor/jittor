"""SafeTensor codecs, readers and transactional optional frontend bindings."""
import errno
import json
import os
import struct
import sys
import threading
from types import MappingProxyType
import mmap as _mmap

import numpy as np
import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from ..context import get_install_context, registry_for
from ..fidelity import Fidelity, register_api_bindings
from ..types import dtype as _dtype
from ...diagnostics import EXPECTED, swallowed
from ...transaction import runtime_hook, set_attr, _MISSING

_TENSOR_CREATE_LOCK = threading.Lock()

_ST = {
    "F64": (np.float64, 8), "F32": (np.float32, 4), "F16": (np.float16, 2),
    "BF16": (None, 2), "I64": (np.int64, 8), "I32": (np.int32, 4),
    "I16": (np.int16, 2), "I8": (np.int8, 1), "U8": (np.uint8, 1),
    "U16": (np.uint16, 2), "U32": (np.uint32, 4), "U64": (np.uint64, 8),
    "BOOL": (np.bool_, 1), "C64": (np.dtype("<c8"), 8), "C128": (np.dtype("<c16"), 16),
    "F8_E4M3": (None, 1), "F8_E5M2": (None, 1),
}


_NP_TO_ST = {
    "float64": "F64", "float32": "F32", "float16": "F16",
    "int64": "I64", "int32": "I32", "int16": "I16", "int8": "I8",
    "uint8": "U8", "uint16": "U16", "uint32": "U32", "uint64": "U64",
    "bool": "BOOL", "bfloat16": "BF16",
}

# C64 is a tensor format here. Bare complex arrays use safetensors.numpy.
# C128 remains read-only for legacy checkpoints.
_TENSOR_TO_ST = {**_NP_TO_ST, "complex64": "C64"}


def _bytes_to_np(raw, st_dtype, shape):
    if st_dtype.startswith("F8_"):
        raise NotImplementedError(
            "safetensors dtype %s has no supported Jittor decoder" % _jittor_dtype_name(st_dtype))
    npd, _itemsize = _ST[st_dtype]
    shape = tuple(shape)
    if _jittor_dtype_name(st_dtype) == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(shape)
    arr = np.frombuffer(raw, dtype=npd).reshape(shape)
    return arr.astype(arr.dtype.newbyteorder("="), copy=False)


def _is_cpu_target(target_device):
    if target_device is None:
        return True
    label = target_device if isinstance(target_device, str) else str(target_device)
    return label == "cpu" or label.startswith("cpu:")


def _to_tensor(array, st_dtype, device):
    g = get_install_context(jt).target_namespace
    array = np.asarray(array)
    if not array.flags.c_contiguous or not array.flags.writeable:
        array = np.array(array, copy=True, order="C")
    dtype = _dtype("bfloat16" if _jittor_dtype_name(st_dtype) == "BF16" else array.dtype.name)
    with _TENSOR_CREATE_LOCK:
        tensor = g.tensor(array, dtype=dtype, device="cpu", requires_grad=False)
    target_device = "cpu" if device is None else device
    if isinstance(target_device, (int, np.integer)) and not isinstance(target_device, bool):
        target_device = "cuda:%d" % int(target_device)
    if _is_cpu_target(target_device):
        return tensor
    return tensor.to(device=target_device)


def _read_fd_into(fh, fh_lock, absolute, dest_view):
    length = len(dest_view)
    if length == 0:
        return 0
    if hasattr(os, "preadv"):
        fd = fh.fileno()
        got = 0
        while got < length:
            n = os.preadv(fd, [dest_view[got:]], absolute + got)
            if not n:
                break
            got += n
        return got
    if hasattr(os, "pread"):
        fd = fh.fileno()
        got = 0
        while got < length:
            chunk = os.pread(fd, length - got, absolute + got)
            if not chunk:
                break
            dest_view[got:got + len(chunk)] = chunk
            got += len(chunk)
        return got
    lock = fh_lock if fh_lock is not None else _TENSOR_CREATE_LOCK
    with lock:
        fh.seek(absolute)
        got = 0
        while got < length:
            n = fh.readinto(dest_view[got:])
            if not n:
                break
            got += n
    return got


def _read_into_view(owner, filename, absolute, length, dest_view, key=None):
    if length == 0:
        return
    fh = None if owner is None else owner._owned_fh
    got = None
    if fh is not None:
        try:
            got = _read_fd_into(fh, owner._fh_lock, absolute, dest_view)
        except ValueError:
            got = None
        except OSError as exc:
            if exc.errno == errno.EBADF:
                got = None
            else:
                raise
    if got is None:
        with open(filename, "rb", buffering=0) as local_fh:
            got = _read_fd_into(local_fh, None, absolute, dest_view)
    if got != length:
        if key is not None:
            raise EOFError("short safetensors payload for %r: expected %d bytes, got %d"
                           % (key, length, got))
        raise EOFError("short safetensors payload: expected %d bytes, got %d"
                       % (length, got))


def _alloc_owned_array(st_dtype, shape):
    if st_dtype.startswith("F8_"):
        raise NotImplementedError(
            "safetensors dtype %s has no supported Jittor decoder" % _jittor_dtype_name(st_dtype))
    shape = tuple(shape)
    if _jittor_dtype_name(st_dtype) == "BF16":
        return np.empty(shape, dtype=np.uint16)
    npd = np.dtype(_ST[st_dtype][0]).newbyteorder("=")
    return np.empty(shape, dtype=npd)


def _owned_np_to_tensor(array, st_dtype, device):
    """Wrap an exclusively-owned C-contiguous ndarray into a Tensor with zero host copy."""
    if sys.byteorder != "little" and array.dtype.itemsize > 1:
        array.byteswap(inplace=True)
    is_bf16 = _jittor_dtype_name(st_dtype) == "BF16"
    g = get_install_context(jt).target_namespace
    if array.size == 0 or array.ndim == 0:
        if is_bf16:
            with _TENSOR_CREATE_LOCK:
                tensor = g.tensor(array, dtype=_dtype("uint16"), device="cpu", requires_grad=False)
                tensor = tensor.reinterpret_view(tuple(array.shape), "bfloat16")
        else:
            return _to_tensor(array, st_dtype, device)
    else:
        with _TENSOR_CREATE_LOCK:
            tensor = g.from_numpy(array)
            if is_bf16:
                tensor = tensor.reinterpret_view(tuple(array.shape), "bfloat16")
                tensor.__dict__["_numpy_base_ref"] = array
    target_device = "cpu" if device is None else device
    if isinstance(target_device, (int, np.integer)) and not isinstance(target_device, bool):
        target_device = "cuda:%d" % int(target_device)
    if _is_cpu_target(target_device):
        return tensor
    return tensor.to(device=target_device)


def _read_range(filename, offset, length):
    buf = bytearray(length)
    with open(filename, "rb", buffering=0) as fh:
        got = _read_fd_into(fh, None, offset, memoryview(buf))
    if got != length:
        raise EOFError("short safetensors payload: expected %d bytes, got %d"
                       % (length, got))
    return buf


_DEFAULT_READ_RANGE = _read_range


def _contiguous_span(shape, idx):
    """Return (start element, element count, result shape) or None.

    ``None`` means the selection cannot be served by one contiguous byte
    range, so the caller must decode the whole tensor and let NumPy index it.
    """
    shape = tuple(int(value) for value in shape)
    if not shape:
        return None
    if idx is Ellipsis:
        return 0, int(np.prod(shape)), shape
    if not isinstance(idx, tuple):
        idx = (idx,)
    if Ellipsis in idx:
        position = idx.index(Ellipsis)
        fill = len(shape) - (len(idx) - 1)
        idx = idx[:position] + (slice(None),) * fill + idx[position + 1:]
    idx = idx + (slice(None),) * (len(shape) - len(idx))
    if any(item != slice(None) for item in idx[1:]):
        return None
    rows = shape[0]
    row = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    first = idx[0]
    if isinstance(first, slice):
        if first.step not in (None, 1):
            return None
        start, stop, _ = first.indices(rows)
        if stop < start:
            return None
        return start * row, (stop - start) * row, (stop - start,) + shape[1:]
    if isinstance(first, (int, np.integer)) and not isinstance(first, bool):
        index = int(first)
        if index < 0:
            index += rows
        if not 0 <= index < rows:
            return None
        return index * row, row, shape[1:]
    return None


def _raw_to_tensor(raw, st_dtype, shape, device):
    """Build a tensor from file bytes; BF16 keeps its 16-bit payload."""
    if _jittor_dtype_name(st_dtype) != "BF16":
        return _to_tensor(_bytes_to_np(raw, st_dtype, shape), st_dtype, device)
    g = get_install_context(jt).target_namespace
    # Materialize/copy non-writeable mmap slices outside the Jittor lock so
    # multi-threaded shard loaders never contend on Jittor runtime locks.
    array = np.frombuffer(raw, dtype=np.uint16).reshape(tuple(shape))
    if not array.flags.writeable:
        array = array.copy()
    with _TENSOR_CREATE_LOCK:
        tensor = g.tensor(array, dtype=_dtype("uint16"), device="cpu", requires_grad=False)
        tensor = tensor.reinterpret_view(tuple(shape), "bfloat16")
    target_device = "cpu" if device is None else device
    if isinstance(target_device, (int, np.integer)) and not isinstance(target_device, bool):
        target_device = "cuda:%d" % int(target_device)
    if _is_cpu_target(target_device):
        return tensor
    return tensor.to(device=target_device)


class _PySafeSlice:
    def __init__(self, raw, st_dtype, shape, device="cpu", source=None, owner=None):
        self._raw = raw
        self._dtype = st_dtype
        self._shape = shape
        self._device = device
        # ``source`` is (filename, byte offset, byte length). Bytes stay on
        # disk until a selection needs them, matching the native reader.
        self._source = source
        self._owner = owner

    def get_shape(self):
        return list(self._shape)

    def get_dtype(self):
        return self._dtype

    def _read_all(self):
        if self._raw is None:
            filename, offset, length = self._source
            if _read_range is _DEFAULT_READ_RANGE:
                buf = bytearray(length)
                _read_into_view(self._owner, filename, offset, length, memoryview(buf))
                self._raw = buf
            else:
                self._raw = _read_range(filename, offset, length)
        return self._raw

    def __getitem__(self, idx):
        span = None if self._raw is not None else _contiguous_span(self._shape, idx)
        if span is not None:
            start, count, out_shape = span
            itemsize = _ST[self._dtype][1]
            filename, offset, _length = self._source
            byte_offset = offset + start * itemsize
            byte_length = count * itemsize
            if _read_range is _DEFAULT_READ_RANGE and not self._dtype.startswith("F8_"):
                arr = _alloc_owned_array(self._dtype, out_shape)
                if byte_length > 0:
                    _read_into_view(
                        self._owner, filename, byte_offset, byte_length,
                        memoryview(arr.reshape(-1)).cast("B"),
                    )
                return _owned_np_to_tensor(arr, self._dtype, self._device)
            raw = _read_range(filename, byte_offset, byte_length)
            return _raw_to_tensor(raw, self._dtype, out_shape, self._device)
        raw = self._read_all()
        if idx is Ellipsis:
            return _raw_to_tensor(raw, self._dtype, self._shape, self._device)
        if self._dtype == "BF16":
            words = np.frombuffer(raw, dtype=np.uint16).reshape(tuple(self._shape))[idx]
            return _raw_to_tensor(words.tobytes(), self._dtype, words.shape, self._device)
        arr = _bytes_to_np(raw, self._dtype, self._shape)[idx]
        return _to_tensor(arr, self._dtype, self._device)


def _header_error(message):
    """The error safetensors' own reader raises for an unusable header."""
    try:
        from safetensors import SafetensorError as error_type
    except ImportError:
        error_type = ValueError
    return error_type("Error while deserializing header: " + message)


def _parse_header(prefix, read_header, total_size):
    """Decode and validate a header the way ``safe_open`` does before any read.

    A truncated or corrupt file used to surface as a ``struct.error``,
    ``UnicodeDecodeError``, ``JSONDecodeError`` or -- for a short payload -- a
    reshape error inside whichever tensor happened to be read first. Every one
    of those is reported up front now, as safetensors' ``SafetensorError``.
    Returns ``(header, header_length)``.
    """
    if len(prefix) != 8:
        raise _header_error("header too small")
    n = struct.unpack("<Q", prefix)[0]
    if n > total_size - 8:
        raise _header_error("header too large")
    try:
        header = json.loads(read_header(n).decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise _header_error("invalid UTF-8 in header: %s" % exc) from None
    except json.JSONDecodeError as exc:
        raise _header_error("invalid JSON in header: %s" % exc) from None
    if not isinstance(header, dict):
        raise _header_error("invalid JSON in header: expected an object, got %s"
                            % type(header).__name__)
    data_size = total_size - 8 - n
    ranges = []
    for key, entry in header.items():
        if key == "__metadata__":
            continue
        offsets = entry.get("data_offsets") if isinstance(entry, dict) else None
        if (not isinstance(offsets, list) or len(offsets) != 2
                or not all(type(value) is int for value in offsets)
                or not 0 <= offsets[0] <= offsets[1]):
            raise _header_error("invalid tensor info for %r" % (key,))
        if offsets[1] > data_size:
            raise _header_error("incomplete metadata, file not fully covered")
        st_dtype = entry.get("dtype")
        shape = entry.get("shape")
        if (not isinstance(st_dtype, str)
                or not isinstance(shape, list)
                or not all(type(dim) is int and dim >= 0 for dim in shape)):
            raise _header_error("invalid tensor info for %r" % (key,))
        if st_dtype in _ST:
            expected_elems = 1
            for dim in shape:
                expected_elems *= dim
            expected_bytes = expected_elems * _ST[st_dtype][1]
            if offsets[1] - offsets[0] != expected_bytes:
                raise _header_error(
                    "invalid tensor size for %r: offsets span %d bytes, shape %r needs %d"
                    % (key, offsets[1] - offsets[0], shape, expected_bytes))
        ranges.append((offsets[0], offsets[1], key))
    ranges.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, key in ranges:
        if start != cursor:
            raise _header_error("invalid offset for tensor %r" % (key,))
        cursor = end
    if cursor != data_size:
        raise _header_error("incomplete metadata, file not fully covered")
    return header, n


class _PySafeOpen:
    def __init__(self, filename, framework="pt", device="cpu", backend="mmap", mmap_handle=None):
        self._filename = filename
        self._device = device
        self._mmap = mmap_handle
        self._backend = backend
        self._owned_fh = None
        self._fh_lock = threading.Lock()
        with open(filename, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            self._header, n = _parse_header(fh.read(8), fh.read, size)
        # Tensors are read on demand, as safetensors' mmap reader does: holding
        # the whole payload doubled peak host memory while a checkpoint loaded.
        self._data_offset = 8 + n
        # Absence differs from an explicitly empty metadata dictionary.
        # Accelerate uses None to recognize an archive without a format tag.
        self._meta = self._header.pop("__metadata__", None)

    def keys(self):
        return list(self._header.keys())

    def metadata(self):
        return self._meta

    def _read_range(self, fh, absolute, length):
        if length == 0:
            return bytearray()
        buf = bytearray(length)
        got = _read_fd_into(fh, self._fh_lock, absolute, memoryview(buf))
        return buf if got == length else buf[:got]

    def _entry(self, key):
        entry = self._header[key]
        start, end = entry["data_offsets"]
        absolute = self._data_offset + start
        length = end - start
        if self._mmap is not None:
            raw = memoryview(self._mmap)[absolute:absolute + length]
        elif self._owned_fh is not None:
            raw = self._read_range(self._owned_fh, absolute, length)
        else:
            with open(self._filename, "rb") as fh:
                raw = self._read_range(fh, absolute, length)
        if len(raw) != length:
            # The header was checked against the file at open; it shrank since.
            raise EOFError("short safetensors payload for %r: expected %d bytes, got %d"
                           % (key, length, len(raw)))
        return entry["dtype"], entry["shape"], raw

    def get_slice(self, key):
        entry = self._header[key]
        start, end = entry["data_offsets"]
        return _PySafeSlice(None, entry["dtype"], entry["shape"], self._device,
                            source=(self._filename, self._data_offset + start, end - start),
                            owner=self)

    def get_tensor(self, key):
        if self._mmap is None:
            entry = self._header[key]
            st_dtype = entry["dtype"]
            if not st_dtype.startswith("F8_"):
                shape = entry["shape"]
                start, end = entry["data_offsets"]
                arr = _alloc_owned_array(st_dtype, shape)
                if end > start:
                    _read_into_view(
                        self, self._filename, self._data_offset + start,
                        end - start, memoryview(arr.reshape(-1)).cast("B"), key=key,
                    )
                return _owned_np_to_tensor(arr, st_dtype, self._device)
        st_dtype, shape, raw = self._entry(key)
        return _raw_to_tensor(raw, st_dtype, shape, self._device)

    def get_dtype(self, key):
        return self._header[key]["dtype"]

    def __enter__(self):
        if self._mmap is None and self._owned_fh is None:
            self._owned_fh = open(self._filename, "rb", buffering=0)
        return self

    def __exit__(self, *args):
        if self._owned_fh is not None:
            self._owned_fh.close()
            self._owned_fh = None
        return False


def _load_bytes(data):
    header, n = _parse_header(data[:8], lambda length: data[8:8 + length], len(data))
    header.pop("__metadata__", None)
    base = 8 + n
    out = {}
    for key, entry in header.items():
        start, end = entry["data_offsets"]
        out[key] = _raw_to_tensor(data[base + start:base + end], entry["dtype"], entry["shape"], "cpu")
    return out


def _load_file(filename, device="cpu", *, backend="mmap"):
    # ``safetensors.torch.load_model`` calls ``load_file`` with ``backend=``;
    # accepting only ``device`` raised TypeError before any weight loaded.
    # Read sequentially via a single kept-open file handle into writeable
    # bytearrays rather than mmap: on network filesystems (NFSv4/FUSE),
    # multi-threaded mmap page-faults stall at ~40 MB/s whereas sequential
    # readinto() sustains full link bandwidth (>1.5 GB/s) without extra copies.
    with _PySafeOpen(filename, device=device, backend=backend) as safe:
        ordered = sorted(safe._header.keys(), key=lambda k: safe._header[k]["data_offsets"][0])
        return {key: safe.get_tensor(key) for key in ordered}


def _view_byte_range(shape, strides, offset, itemsize):
    """Return the half-open byte span of a view with element strides."""
    if len(shape) != len(strides) or any(dim < 0 for dim in shape):
        raise RuntimeError("invalid shape/stride in safetensors snapshot")
    if 0 in shape:
        return offset, offset
    low, high = offset, offset + itemsize
    for dim, stride in zip(shape, strides):
        delta = (dim - 1) * stride * itemsize
        low += min(0, delta)
        high += max(0, delta)
    return low, high


def _reject_shared_storage(tensors):
    """Refuse tensors that share storage, as ``safetensors.torch`` does.

    The format has no aliasing: two names for one storage would be written as
    two copies and come back as two independent tensors, silently untying
    weights. safetensors raises instead and points at ``save_model``, and
    Transformers/PEFT remove the aliases before saving for exactly that reason.
    Storage identity is the frontend's ``untyped_storage().data_ptr()``, the
    same key those libraries deduplicate on.
    """
    from .portable import _snapshot_storage, _snapshot_storage_offset, _snapshot_stride, _STORAGE_DTYPE_BYTES

    allocations = {}
    for key, value in tensors.items():
        if isinstance(value, jt.Var):
            if getattr(value, "is_meta", False):
                raise NotImplementedError("Cannot copy out of meta tensor; no data!")
            if not value.numel():
                continue
            storage = _snapshot_storage(value)
            pointer = storage.data_ptr()
            dtype = _jittor_dtype_name(value.dtype)
            if dtype not in _STORAGE_DTYPE_BYTES:
                raise NotImplementedError("safetensors cannot save dtype %s" % dtype)
            size = _STORAGE_DTYPE_BYTES[dtype]
            # nbytes() describes the whole allocation, even for a narrow shard.
            # Only the span addressed by this view can overlap another shard.
            shape = tuple(int(dim) for dim in value.shape)
            low, high = _view_byte_range(
                shape, _snapshot_stride(value), _snapshot_storage_offset(value) * size, size)
            start, end = pointer + low, pointer + high
            device = tuple(jt.core.dispatch_context([value]))
        elif callable(getattr(value, "untyped_storage", None)) and value.numel():
            pointer = value.untyped_storage().data_ptr()
            start = value.data_ptr()
            end = start + value.numel() * value.element_size()
            device = str(value.device)
        else:
            continue
        allocations.setdefault((device, pointer), []).append((start, end, key))
    shared = []
    for ranges in allocations.values():
        group, last_end = [], 0
        for start, end, key in sorted(ranges):
            if group and start >= last_end:
                if len(group) > 1:
                    shared.append(group)
                group = []
            group.append(key)
            last_end = max(last_end, end)
        if len(group) > 1:
            shared.append(group)
    if shared:
        raise RuntimeError(
            "Some tensors share memory, this will lead to duplicate memory on disk "
            "and potential differences when loading them again: %s.\n"
            "A potential way to correctly save your model is to use `save_model`.\n"
            "More information at https://huggingface.co/docs/safetensors/torch_shared_tensors"
            % [set(group) for group in shared])


def _snapshot_array(value, snapshots, shared_storages, tensor_groups):
    """Return one tensor's logical values from a portable snapshot.

    Portable snapshots keep views as a shared flat storage plus per-tensor
    shape/stride/offset metadata. Safetensors stores each accepted tensor as
    its own contiguous payload, so materialize that logical view here rather
    than serializing the backing allocation.
    """
    from .portable import _snapshot_storage_offset, _snapshot_stride

    oid = id(value)
    if oid in snapshots:
        return snapshots[oid]
    group = tensor_groups.get(oid)
    storage = shared_storages.get(group)
    if storage is None:
        raise RuntimeError("safetensors snapshot is missing tensor values/storage")
    dtype_name = _jittor_dtype_name(value.dtype)
    st_dtype = _TENSOR_TO_ST.get(dtype_name)
    if st_dtype is None:
        raise NotImplementedError("safetensors cannot snapshot dtype %s" % dtype_name)
    np_dtype, itemsize = _ST[st_dtype]
    if st_dtype == "BF16":
        np_dtype = np.uint16
    elif np_dtype is None:
        raise NotImplementedError("safetensors cannot materialize dtype %s" % dtype_name)

    storage_data = np.asarray(storage["data"])
    storage_dtype = storage.get("dtype")
    if storage_dtype == "bfloat16":
        # A BF16 storage fetch may be exposed by Jittor as exactly representable
        # float32 values. Recover each original 16-bit BF16 word before indexing
        # any view (bfloat16, uint16, int16, uint8, ...); never expose those
        # float32 bytes as the backing storage.
        if storage_data.dtype == np.dtype("uint16"):
            backing = np.ascontiguousarray(storage_data).reshape(-1)
        elif storage_data.dtype == np.dtype("float32"):
            words = np.ascontiguousarray(storage_data).reshape(-1).view(np.uint32)
            backing = (words >> 16).astype(np.uint16)
        else:
            raise RuntimeError("unsupported BF16 snapshot storage representation")
    else:
        backing = np.ascontiguousarray(storage_data).reshape(-1)
    raw = backing.view(np.uint8).reshape(-1)
    shape = tuple(int(dim) for dim in value.shape)
    strides = _snapshot_stride(value)
    offset = _snapshot_storage_offset(value) * itemsize
    if offset < 0 or offset % itemsize:
        raise RuntimeError("invalid storage offset in safetensors snapshot")
    low, high = _view_byte_range(shape, strides, offset, itemsize)
    if low < 0 or high > raw.nbytes:
        if 0 in shape:
            raise RuntimeError("empty tensor offset exceeds snapshot storage")
        raise RuntimeError("strided tensor exceeds snapshot storage bounds")
    return np.ndarray(shape=shape, dtype=np_dtype, buffer=raw, offset=offset,
                      strides=tuple(stride * itemsize for stride in strides))


def _writable_dtype(value):
    dtype = _jittor_dtype_name(value.dtype)
    if dtype == "complex128":
        raise ValueError("SafeTensors has no standard C128 dtype. Convert to complex64 before saving.")
    return dtype


def _snapshot_values(tensors):
    """Group by actual placement. Each fetch stays on one backend and ordinal."""
    from jittor._runtime.dispatch import dispatch_context
    from jittor._core.var import device_scope_like
    from .portable import _snapshot_is_contiguous, _snapshot_storages, _snapshot_tensors

    batches = {}
    values = {}
    for key, value in tensors.items():
        if not isinstance(value, jt.Var):
            values[key] = np.asarray(value._jt_host_numpy() if hasattr(value, "_jt_host_numpy") else (value.numpy() if hasattr(value, "numpy") else value))
            continue
        ctx = dispatch_context(value)
        if _writable_dtype(value) == "bfloat16":
            # Fetch the words themselves, including signed zeros and NaN payloads.
            if not _snapshot_is_contiguous(value):
                value = value.contiguous()
            value = jt.reinterpret_view(value, value.shape, "uint16")
        batches.setdefault((ctx.backend, ctx.device_id), {})[key] = value
    for (backend, _), batch in batches.items():
        with device_scope_like(next(iter(batch.values())), prefer_reference=True):
            if backend == "acl":
                snapshot = _snapshot_storages(batch)
                for key, value in batch.items():
                    values[key] = _snapshot_array(value, *snapshot)
            else:
                snapshot = _snapshot_tensors(batch)
                for key, value in batch.items():
                    values[key] = snapshot[id(value)]
    return values


def _encode_array(value, array):
    """Return the file dtype and contiguous payload, preserving the original rank."""
    is_tensor = isinstance(value, jt.Var)
    dtype = _writable_dtype(value if is_tensor else array)
    codes = _TENSOR_TO_ST if is_tensor else _NP_TO_ST
    if dtype not in codes:
        raise NotImplementedError("safetensors cannot save dtype %s" % dtype)
    code = codes[dtype]
    if code == "BF16":
        if array.dtype != np.dtype("uint16"):
            # Native BF16 arrays may expose the values as float32.
            bits = array.astype(np.float32, copy=False).view(np.uint32)
            array = (bits >> 16).astype(np.uint16)
        return code, np.ascontiguousarray(array)
    return code, np.ascontiguousarray(array, dtype=_ST[code][0])


def _serialize_parts(tensors, metadata=None):
    _reject_shared_storage(tensors)
    arrays = _snapshot_values(tensors)
    header = {}
    parts = []
    offset = 0
    for key, value in tensors.items():
        array = arrays[key]
        code, part = _encode_array(value, array)
        header[key] = {
            "dtype": code,
            "shape": list(array.shape),
            "data_offsets": [offset, offset + int(part.nbytes)],
        }
        parts.append(part)
        offset += int(part.nbytes)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # The format aligns the data buffer to eight bytes with JSON whitespace.
    raw_header += b" " * (-len(raw_header) % 8)
    return struct.pack("<Q", len(raw_header)) + raw_header, parts


def _save_dict(tensors, metadata=None):
    prefix, parts = _serialize_parts(tensors, metadata)
    return prefix + b"".join(memoryview(part) for part in parts)


def _save_file(tensors, filename, metadata=None):
    prefix, parts = _serialize_parts(tensors, metadata)
    with open(filename, "wb") as fh:
        fh.write(prefix)
        for part in parts:
            fh.write(memoryview(part))


def _safe_open(filename, framework="pt", device="cpu", backend="mmap"):
    if framework in ("pt", "pytorch"):
        return _PySafeOpen(filename, framework, device, backend)
    # NumPy and other frameworks keep their original loader and return
    # types. In particular, do not route safetensors.numpy through Tensor.
    return get_install_context(jt).state["safetensors_native_api"]["safe_open"](filename, framework=framework, device=device)


def _install_safetensors_shim(registry=None):
    """Bind optional SafeTensor APIs in one reversible runtime hook."""
    registry = registry_for(jt, registry)
    context = get_install_context(registry.target_namespace)
    try:
        import safetensors as safetensors_module
        import safetensors.torch as torch_module
    except EXPECTED as exc:
        swallowed("torch/serialization.py _install_safetensors_shim: import safetensors.torch", exc)
        return
    if getattr(safetensors_module, "_jittor_torch_compat", False):
        return
    with runtime_hook("torch.serialization.safetensors") as transaction:
        captured = MappingProxyType({"safe_open": safetensors_module.safe_open})
        transaction.record(context.state, "safetensors_native_api",
                           context.state.get("safetensors_native_api", _MISSING), captured)
        context.state["safetensors_native_api"] = captured
        set_attr(safetensors_module, "safe_open", _safe_open, context=context)
        set_attr(safetensors_module, "_jittor_torch_compat", True, context=context)
        published = registry.module_map.get("safetensors", safetensors_module)
        if published is not safetensors_module:
            set_attr(published, "safe_open", _safe_open, context=context)
        for name, implementation in (
            ("safe_open", _safe_open), ("load", _load_bytes),
            ("load_file", _load_file), ("save", _save_dict), ("save_file", _save_file),
        ):
            set_attr(torch_module, name, implementation, context=context)
        register_api_bindings(torch_module, "safetensors.torch",
            ("safe_open", "load", "load_file", "save", "save_file"),
            Fidelity.APPROXIMATE, "Supported dense dtype codecs preserve wide integers, "
            "BF16 and requested device; float8 is explicitly unsupported")
        register_api_bindings(safetensors_module, "safetensors", ("safe_open",),
            Fidelity.APPROXIMATE, "Torch reader uses the active frontend; other frameworks "
            "delegate to the original SafeTensor reader")
