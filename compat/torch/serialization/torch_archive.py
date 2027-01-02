"""Torch zip storage reconstruction with per-reader ownership."""
import io as _io
import pickle as _pickle
import zipfile as _zipfile
import numpy as _np_pt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import jittor as jt
from ..context import get_install_context
from ..types import dtype as _dtype
from .security import _resolve_global

_TORCH_STORAGE_DTYPE = {
    "DoubleStorage": "float64", "FloatStorage": "float32", "HalfStorage": "float16",
    "BFloat16Storage": "bfloat16", "LongStorage": "int64", "IntStorage": "int32",
    "ShortStorage": "int16", "CharStorage": "int8", "ByteStorage": "uint8",
    "BoolStorage": "bool",
    "ComplexFloatStorage": "complex64", "ComplexDoubleStorage": "complex128",
}


class _StorageMarker:
    def __init__(self, dtype_str): self.dtype_str = dtype_str


def _np_from_storage(raw, dtype_str, numel, byteorder):
    # Normalize the storage exactly once, before widening bf16 or creating views.
    is_bf16 = _jittor_dtype_name(dtype_str) == "bfloat16"
    dtype = _np_pt.dtype("uint16" if is_bf16 else dtype_str)
    data = _np_pt.frombuffer(raw, dtype=dtype.newbyteorder(byteorder), count=numel)
    if is_bf16:
        return (data.astype(_np_pt.uint32) << 16).view(_np_pt.float32)
    return data.astype(dtype, copy=False)


def _contiguous_stride(size):
    """The stride torch gives a freshly allocated tensor of this size."""
    stride = [1] * len(size)
    for i in range(len(size) - 2, -1, -1):
        stride[i] = stride[i + 1] * max(size[i + 1], 1)
    return tuple(stride)


def _checked_layout(offset, size, stride, storage_size, key):
    """Validate the indices addressed by a checkpoint's storage view."""
    numel = 1
    for s in size:
        numel *= s
    if stride is None:
        stride = _contiguous_stride(size)
    if len(stride) != len(size):
        raise _pickle.UnpicklingError(
            "checkpoint storage %s describes a tensor of shape %s with "
            "%d strides; the two must agree."
            % (key, size, len(stride)))
    if numel == 0:
        return numel, stride
    # Every element the description reaches must exist in the storage.
    last = offset
    for extent, step in zip(size, stride):
        if step < 0:
            raise _pickle.UnpicklingError(
                "checkpoint storage %s describes shape %s with negative "
                "stride %s; torch does not produce negative strides, so "
                "this file is not a tensor this loader can reconstruct."
                % (key, size, tuple(stride)))
        last += (extent - 1) * step
    if offset < 0 or last >= storage_size:
        raise _pickle.UnpicklingError(
            "checkpoint storage %s holds %d elements, but the tensor "
            "saved from it (shape %s, stride %s, offset %d) reaches "
            "element %d. The file is truncated or does not match this "
            "reader; loading it would silently produce wrong weights."
            % (key, storage_size, size, tuple(stride), offset, last))
    return numel, stride


def _get_layout(name):
    # This is callable from restricted pickles. Never resolve arbitrary
    # torch attributes specified by checkpoint contents.
    for attr in ("strided", "sparse_coo", "sparse_csr", "sparse_csc",
                 "sparse_bsr", "sparse_bsc", "jagged"):
        if name == "torch." + attr:
            return getattr(get_install_context(jt).target_namespace, attr)
    raise _pickle.UnpicklingError("unknown checkpoint layout: %r" % (name,))


def _rebuild_meta_tensor_no_storage(dtype, size, stride, requires_grad=False):
    if not isinstance(dtype, _dtype) or dtype.name not in _dtype._supported:
        raise _pickle.UnpicklingError("unsupported meta tensor dtype")
    if len(size) != len(stride) or any(d < 0 for d in (*size, *stride)):
        raise _pickle.UnpicklingError("invalid meta tensor size or stride")
    return _meta_tensor(size, dtype, stride, 0, bool(requires_grad))


def _meta_tensor(size, dtype, stride, offset, requires_grad):
    g = get_install_context(jt).target_namespace
    dtype_obj = _dtype(dtype) if isinstance(dtype, str) else dtype
    value = g.empty(size, dtype=dtype_obj, device="meta", requires_grad=requires_grad)
    value._jittor_torch_meta_layout = (tuple(stride), int(offset))
    return value


def _load_parameter(data, requires_grad):
    g = get_install_context(jt).target_namespace
    value = g.nn.Parameter(data, requires_grad=requires_grad)
    if data.is_meta:
        value._jittor_torch_meta_layout = (data.stride(), data.storage_offset())
    return value


class _ArchiveUnpickler(_pickle.Unpickler):
    def __init__(self, stream, archive, data_dir, weights_only, source_devices,
                 map_location=None, view_specs=None, byteorder="<", restore_location=None,
                 pickle_load_args=None):
        super().__init__(stream, **(pickle_load_args or {}))
        self.archive = archive
        self.data_dir = data_dir
        self.byteorder = byteorder
        self.weights_only = bool(weights_only)
        self.source_devices = source_devices
        self.map_location = map_location
        self.restore_location = restore_location
        self.view_specs = view_specs
        self.storage_cache = {}
        self.base_tensors = {}

    def persistent_load(self, pid):
        assert pid[0] == "storage", pid
        marker, key, numel = pid[1], str(pid[2]), int(pid[4])
        if key not in self.storage_cache:
            source = str(pid[3])
            target = self.map_location
            if isinstance(target, dict):
                target = target.get(source, source)
            entry = self.data_dir + key
            if str(target) == "meta":
                self.archive.getinfo(entry)
                raw = None
            else:
                raw = self.archive.read(entry)
            self.storage_cache[key] = (raw, marker.dtype_str, numel, key, source)
        return self.storage_cache[key]

    def _rebuild_tensor_v3(self, storage, storage_offset, size, stride,
                           requires_grad, backward_hooks, dtype, metadata=None):
        # UntypedStorage counts bytes. Layout offsets and strides count elements.
        raw, marker, nbytes, key, source = storage
        if (marker is not None or not isinstance(dtype, _dtype)
                or dtype.name not in ("uint16", "uint32", "uint64")):
            raise _pickle.UnpicklingError("unsupported v3 checkpoint storage or dtype")
        itemsize = _np_pt.dtype(dtype.name).itemsize
        if nbytes < 0 or nbytes % itemsize or (raw is not None and len(raw) != nbytes):
            raise _pickle.UnpicklingError(f"invalid checkpoint storage byte count for {key}")
        typed = (raw, dtype.name, nbytes // itemsize, key, source)
        return self._rebuild_tensor_v2(typed, storage_offset, size, stride,
                                       requires_grad, backward_hooks, metadata)

    def _rebuild_tensor_v2(self, storage, storage_offset, size, stride,
                           requires_grad=False, backward_hooks=None, metadata=None):
        g = get_install_context(jt).target_namespace
        raw, dtype_str, numel, key, source_device = storage
        if dtype_str is None:
            raise _pickle.UnpicklingError("untyped storage requires a v3 tensor dtype")
        size = tuple(int(s) for s in size)
        stride = None if stride is None else tuple(int(s) for s in stride)
        offset = int(storage_offset)
        if raw is None:
            _, stride = _checked_layout(offset, size, stride, numel, key)
            value = _meta_tensor(size, dtype_str, stride, offset, bool(requires_grad))
        else:
            _, stride = _checked_layout(offset, size, stride, numel, key)
            base = self.base_tensors.get(key)
            if base is not None and _jittor_dtype_name(base.dtype) != dtype_str:
                raise _pickle.UnpicklingError(f"inconsistent checkpoint dtype for storage {key}")
            if base is None:
                arr = _np_from_storage(raw, dtype_str, numel, self.byteorder)
                base = g.tensor(arr, dtype=_dtype(dtype_str), device="cpu", requires_grad=False).reshape((-1,))
                self.base_tensors[key] = base
                if self.source_devices is not None:
                    self.source_devices[id(base)] = source_device
            value = base.as_strided(size, stride, offset)
            if requires_grad:
                value.start_grad()
            if self.view_specs is not None:
                self.view_specs[id(value)] = (key, base, size, stride, offset, bool(requires_grad), False)
        if self.source_devices is not None:
            self.source_devices[id(value)] = source_device
        return value

    def _rebuild_parameter(self, data, requires_grad=True, backward_hooks=None, *a, **k):
        parameter = _load_parameter(data, requires_grad)
        if self.source_devices is not None:
            self.source_devices[id(parameter)] = self.source_devices.get(id(data), "cpu")
        if self.view_specs is not None and id(data) in self.view_specs:
            spec = self.view_specs[id(data)]
            self.view_specs[id(parameter)] = (
                spec[0], spec[1], spec[2], spec[3], spec[4], bool(requires_grad), True
            )
        if a:
            if not isinstance(a[0], dict):
                raise _pickle.UnpicklingError("parameter state must be a dictionary")
            parameter.__dict__.update(a[0])
        return parameter

    def _rebuild_sparse_tensor(self, layout, data):
        g = get_install_context(jt).target_namespace
        # The components are ordinary storage views. Restore them through the
        # same per-archive memo as dense tensors before wrapping them.
        if self.restore_location is not None:
            data = self.restore_location(data)
        if layout is g.sparse_coo and len(data) in (3, 4):
            indices, values, size = data[:3]
            coalesced = data[3] if len(data) == 4 else None
            return g.sparse_coo_tensor(indices, values, size, is_coalesced=coalesced,
                                       check_invariants=True)
        if layout is g.sparse_csr and len(data) == 4:
            return g.sparse_csr_tensor(*data, check_invariants=False)
        raise _pickle.UnpicklingError("unsupported sparse checkpoint layout or data: %r" % (layout,))

    def find_class(self, module, name):
        if not self.weights_only and module == "__builtin__" and name == "list":
            return list  # protocol 2 defaultdict(list) factory
        if module == "torch.storage" and name == "UntypedStorage":
            return _StorageMarker(None)
        if module == "torch._utils" and name == "_rebuild_tensor_v3":
            return self._rebuild_tensor_v3
        if module == "torch._utils" and name == "_rebuild_meta_tensor_no_storage":
            return _rebuild_meta_tensor_no_storage
        if module == "torch._utils" and name == "_rebuild_sparse_tensor":
            return self._rebuild_sparse_tensor
        if module == "torch._utils" and name == "_get_layout":
            return _get_layout
        if module == "torch" and name in _dtype._supported:
            return _dtype(name)
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return self._rebuild_tensor_v2
        if module == "torch._utils" and name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
            return self._rebuild_parameter
        if name.endswith("Storage") and module.startswith("torch"):
            if name not in _TORCH_STORAGE_DTYPE:
                raise _pickle.UnpicklingError("unsupported checkpoint storage dtype: %s" % name)
            return _StorageMarker(_TORCH_STORAGE_DTYPE[name])
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict
            return OrderedDict
        return _resolve_global(module, name, self.weights_only)


def _load_torch_pt(path_or_file, weights_only=True, source_devices=None,
                   map_location=None, view_specs=None, restore_location=None,
                   pickle_load_args=None):
    with _zipfile.ZipFile(path_or_file, "r") as archive:
        pkl_name = next(name for name in archive.namelist() if name.endswith("data.pkl"))
        prefix = pkl_name[:-len("data.pkl")]
        # PyTorch defaults older archives without a byteorder record to little endian.
        record = prefix + "byteorder"
        mark = archive.read(record) if record in archive.namelist() else b"little"
        if mark not in (b"little", b"big"):
            raise ValueError("Unknown endianness type: " + mark.decode(errors="replace"))
        stream = _io.BytesIO(archive.read(pkl_name))
        return _ArchiveUnpickler(stream, archive, prefix + "data/", weights_only,
                                 source_devices, map_location, view_specs=view_specs,
                                 restore_location=restore_location, pickle_load_args=pickle_load_args,
                                 byteorder="<" if mark == b"little" else ">").load()
