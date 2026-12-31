"""PyTorch-compatible ``torch.distributed.checkpoint`` metadata, codecs, and planners."""

import collections
from dataclasses import dataclass, field
from enum import Enum
import io
import os
from pathlib import Path
import pickle
import sys
from typing import Any
import uuid
import zipfile

import numpy as np
import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from .context import get_install_context


def _torch():
    return get_install_context(jt).target_namespace


class CheckpointException(BaseException):
    """Exception raised when failure is detected as part of a checkpoint load or save."""

    def __init__(self, msg: str, failures: dict):
        super().__init__(msg, failures)
        self._failures = dict(failures)

    @property
    def failures(self) -> dict:
        return self._failures

    def __str__(self) -> str:
        lines = [str(self.args[0]) if self.args else "CheckpointException"]
        for rank, pair in sorted(self._failures.items()):
            exc = pair[0] if isinstance(pair, tuple) and pair else pair
            lines.append(f"Rank {rank}: {type(exc).__name__}: {exc}")
        return "\n".join(lines)


CheckpointException.__module__ = "torch.distributed.checkpoint.api"


class _MEM_FORMAT_ENCODING(Enum):
    TORCH_CONTIGUOUS_FORMAT = 0
    TORCH_CHANNELS_LAST = 1
    TORCH_PRESERVE_FORMAT = 2


_MEM_FORMAT_ENCODING.__module__ = "torch.distributed.checkpoint.metadata"


@dataclass
class ChunkStorageMetadata:
    offsets: Any
    sizes: Any


ChunkStorageMetadata.__module__ = "torch.distributed.checkpoint.metadata"


@dataclass
class TensorProperties:
    dtype: Any = None
    layout: Any = None
    requires_grad: bool = False
    memory_format: Any = None
    pin_memory: bool = False

    def __post_init__(self):
        t = _torch()
        if self.dtype is None:
            self.dtype = t.get_default_dtype()
        if self.layout is None:
            self.layout = getattr(t, "strided", "torch.strided")
        if self.memory_format is None:
            self.memory_format = getattr(t, "contiguous_format", "contiguous_format")

    def __getstate__(self):
        t = _torch()
        mf = self.memory_format
        if mf == getattr(t, "channels_last", object()):
            enc = _MEM_FORMAT_ENCODING.TORCH_CHANNELS_LAST
        elif mf == getattr(t, "preserve_format", object()):
            enc = _MEM_FORMAT_ENCODING.TORCH_PRESERVE_FORMAT
        else:
            enc = _MEM_FORMAT_ENCODING.TORCH_CONTIGUOUS_FORMAT
        return (self.dtype, self.layout, bool(self.requires_grad), enc, bool(self.pin_memory))

    def __setstate__(self, state):
        dtype_val, layout_val, rg_val, enc, pin_val = state
        t = _torch()
        code = getattr(enc, "value", enc)
        if code == 1:
            mf = getattr(t, "channels_last", "channels_last")
        elif code == 2:
            mf = getattr(t, "preserve_format", "preserve_format")
        else:
            mf = getattr(t, "contiguous_format", "contiguous_format")
        self.dtype = dtype_val
        self.layout = layout_val
        self.requires_grad = bool(rg_val)
        self.memory_format = mf
        self.pin_memory = bool(pin_val)

    @staticmethod
    def create_from_tensor(tensor) -> "TensorProperties":
        t = _torch()
        dt = getattr(tensor, "dtype", None)
        if isinstance(dt, str) or not hasattr(dt, "name"):
            short = _jittor_dtype_name(dt).split(".")[-1]
            dt = getattr(t, short, t.float32)
        is_pinned = getattr(tensor, "is_pinned", None)
        pinned = bool(is_pinned()) if callable(is_pinned) else False
        return TensorProperties(
            dtype=dt,
            layout=getattr(tensor, "layout", None) or getattr(t, "strided", "torch.strided"),
            requires_grad=bool(getattr(tensor, "requires_grad", False)),
            memory_format=getattr(t, "contiguous_format", "contiguous_format"),
            pin_memory=pinned,
        )


TensorProperties.__module__ = "torch.distributed.checkpoint.metadata"


@dataclass
class TensorStorageMetadata:
    properties: TensorProperties
    size: Any
    chunks: list


TensorStorageMetadata.__module__ = "torch.distributed.checkpoint.metadata"


@dataclass
class BytesStorageMetadata:
    pass


BytesStorageMetadata.__module__ = "torch.distributed.checkpoint.metadata"


@dataclass
class StorageMeta:
    checkpoint_id: Any = None
    save_id: Any = None
    load_id: Any = None
    modules: list = field(default_factory=list)


StorageMeta.__module__ = "torch.distributed.checkpoint.metadata"


@dataclass
class Metadata:
    state_dict_metadata: dict
    planner_data: Any = None
    storage_data: Any = None
    storage_meta: Any = None
    version: Any = "1.0.0"


Metadata.__module__ = "torch.distributed.checkpoint.metadata"


@dataclass(frozen=True)
class MetadataIndex:
    fqn: str
    offset: Any = None
    index: Any = field(hash=False, compare=False, default=None)

    def __init__(self, fqn: str, offset=None, index=None):
        object.__setattr__(self, "fqn", fqn)
        object.__setattr__(self, "index", index)
        if offset is not None:
            t = _torch()
            sz_cls = getattr(t, "Size", tuple)
            object.__setattr__(self, "offset", sz_cls(tuple(int(v) for v in offset)))
        else:
            object.__setattr__(self, "offset", None)


MetadataIndex.__module__ = "torch.distributed.checkpoint.metadata"


@dataclass
class _StorageInfo:
    relative_path: str
    offset: int
    length: int
    transform_descriptors: Any = None

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


_StorageInfo.__module__ = "torch.distributed.checkpoint.filesystem"


class FileSystemReader:
    def __init__(self, path, *args, **kwargs):
        self.path = Path(os.fspath(path))
        self.storage_data = {}

    def reset(self, checkpoint_id=None) -> None:
        if checkpoint_id is not None:
            self.path = Path(os.fspath(checkpoint_id))
        self.storage_data = {}

    def read_metadata(self) -> Metadata:
        meta_path = self.path / ".metadata"
        with open(meta_path, "rb") as handle:
            return pickle.load(handle)

    @property
    def checkpoint_id(self):
        return self.path


class FileSystemWriter:
    def __init__(self, path, single_file_per_rank=True, sync_files=True,
                 thread_count=1, per_thread_copy_ahead=10_000_000,
                 overwrite=True, *args, **kwargs):
        self.path = Path(os.fspath(path))
        self.single_file_per_rank = bool(single_file_per_rank)
        self.sync_files = bool(sync_files)
        self.thread_count = int(thread_count)
        self.per_thread_copy_ahead = int(per_thread_copy_ahead)
        self.overwrite = bool(overwrite)
        self.save_id = str(uuid.uuid4())

    def reset(self, checkpoint_id=None) -> None:
        if checkpoint_id is not None:
            self.path = Path(os.fspath(checkpoint_id))
        self.save_id = str(uuid.uuid4())

    @property
    def checkpoint_id(self):
        return self.path

    def storage_meta(self) -> StorageMeta:
        return StorageMeta(checkpoint_id=self.checkpoint_id, save_id=self.save_id)


class DefaultSavePlanner:
    def __init__(self, flatten_state_dict=True, flatten_sharded_tensors=True,
                 dedup_replicated_tensors=None, dedup_save_to_lowest_rank=False,
                 enable_plan_caching=False):
        self.flatten_state_dict = bool(flatten_state_dict)
        self.flatten_sharded_tensors = bool(flatten_sharded_tensors)
        self.dedup_replicated_tensors = dedup_replicated_tensors
        self.dedup_save_to_lowest_rank = bool(dedup_save_to_lowest_rank)
        self.enable_plan_caching = bool(enable_plan_caching)


class DefaultLoadPlanner:
    def __init__(self, flatten_state_dict=True, flatten_sharded_tensors=True,
                 allow_partial_load=False):
        self.flatten_state_dict = bool(flatten_state_dict)
        self.flatten_sharded_tensors = bool(flatten_sharded_tensors)
        self.allow_partial_load = bool(allow_partial_load)


# ---------------------------------------------------------------------------
# Torch-compatible wire serializers (zero jittor.* module references on disk)
# ---------------------------------------------------------------------------

_DTYPE_TO_STORAGE = {
    "float32": ("FloatStorage", np.float32),
    "float": ("FloatStorage", np.float32),
    "float64": ("DoubleStorage", np.float64),
    "double": ("DoubleStorage", np.float64),
    "float16": ("HalfStorage", np.float16),
    "half": ("HalfStorage", np.float16),
    "bfloat16": ("BFloat16Storage", np.uint16),
    "int64": ("LongStorage", np.int64),
    "long": ("LongStorage", np.int64),
    "int32": ("IntStorage", np.int32),
    "int": ("IntStorage", np.int32),
    "int16": ("ShortStorage", np.int16),
    "short": ("ShortStorage", np.int16),
    "int8": ("CharStorage", np.int8),
    "uint8": ("ByteStorage", np.uint8),
    "bool": ("BoolStorage", np.bool_),
    "complex64": ("ComplexFloatStorage", np.complex64),
    "complex128": ("ComplexDoubleStorage", np.complex128),
}


class _GlobalSym:
    def __init__(self, mod: str, name: str):
        self.mod = mod
        self.name = name

    def __call__(self, *args, **kwargs):
        return None


_REBUILD_TENSOR_V2 = _GlobalSym("torch._utils", "_rebuild_tensor_v2")
_TORCH_SIZE_SYM = _GlobalSym("torch", "Size")
_GET_LAYOUT_SYM = _GlobalSym("torch.serialization", "_get_layout")


class _SizeProxy:
    def __init__(self, dims):
        self.dims = tuple(int(d) for d in dims)

    def __reduce__(self):
        return (_TORCH_SIZE_SYM, (self.dims,))


class _LayoutProxy:
    def __init__(self, layout_str: str):
        self.layout_str = layout_str

    def __reduce__(self):
        return (_GET_LAYOUT_SYM, (self.layout_str,))


class _StorageRef:
    def __init__(self, storage_name: str, key: str, loc: str, numel: int):
        self.pid = ("storage", _GlobalSym("torch", storage_name), key, loc, int(numel))


class _TensorRecord:
    def __init__(self, storage_name: str, numel: int, shape, stride):
        self.args = (
            _StorageRef(storage_name, "0", "cpu", numel),
            0,
            tuple(int(d) for d in shape),
            tuple(int(s) for s in stride),
            False,
            collections.OrderedDict(),
        )

    def __reduce__(self):
        return (_REBUILD_TENSOR_V2, self.args)


def _contiguous_stride(shape):
    if not shape:
        return ()
    stride = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        stride[i] = acc
        acc *= max(int(shape[i]), 1)
    return tuple(stride)


class _TorchWirePickler(pickle._Pickler):
    dispatch = pickle._Pickler.dispatch.copy()

    def persistent_id(self, obj):
        if isinstance(obj, _StorageRef):
            return obj.pid
        return None

    def _save_sym(self, obj):
        self.write(pickle.GLOBAL + f"{obj.mod}\n{obj.name}\n".encode("utf-8"))
        self.memoize(obj)

    dispatch[_GlobalSym] = _save_sym

    def save(self, obj, save_persistent_id=True):
        tp = type(obj)
        tmod = getattr(tp, "__module__", "")
        tname = getattr(tp, "__name__", "")
        if tname in ("Size", "_TorchSize", "NanoVector"):
            return super().save(_SizeProxy(tuple(int(x) for x in obj)), save_persistent_id=save_persistent_id)
        if tmod == "jittor.compat.torch.types" and hasattr(obj, "name"):
            return super().save(_GlobalSym("torch", obj.name), save_persistent_id=save_persistent_id)
        if tname == "layout":
            s = str(obj)
            lname = s if s.startswith("torch.") else f"torch.{s}"
            return super().save(_LayoutProxy(lname), save_persistent_id=save_persistent_id)
        return super().save(obj, save_persistent_id=save_persistent_id)


def serialize_tensor_to_torch_zip(tensor) -> bytes:
    """Serialize a local Var/Tensor to a PyTorch zip archive loadable with weights_only=True."""
    det = tensor.detach() if hasattr(tensor, "detach") else tensor
    if hasattr(det, "cpu"):
        det = det.cpu()
    dtype_str = _jittor_dtype_name(det.dtype).split(".")[-1]
    storage_name, np_dt = _DTYPE_TO_STORAGE.get(dtype_str, ("FloatStorage", np.float32))
    shape = tuple(int(d) for d in det.shape)
    stride = _contiguous_stride(shape)
    numel = int(np.prod(shape, dtype=np.int64)) if shape else 1
    arr = np.ascontiguousarray(det.numpy())
    if dtype_str == "bfloat16":
        raw_bytes = (arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
    else:
        raw_bytes = arr.astype(np_dt, copy=False).tobytes()
    pbuf = io.BytesIO()
    _TorchWirePickler(pbuf, protocol=2).dump(_TensorRecord(storage_name, numel, shape, stride))
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/version", b"3\n")
        zf.writestr("archive/byteorder", sys.byteorder.encode("ascii"))
        zf.writestr("archive/data.pkl", pbuf.getvalue())
        zf.writestr("archive/data/0", raw_bytes)
    return zbuf.getvalue()


def serialize_bytes_to_torch_zip(value) -> bytes:
    """Serialize a non-tensor Python object into a PyTorch zip archive."""
    pbuf = io.BytesIO()
    _TorchWirePickler(pbuf, protocol=2).dump(value)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/version", b"3\n")
        zf.writestr("archive/byteorder", sys.byteorder.encode("ascii"))
        zf.writestr("archive/data.pkl", pbuf.getvalue())
    return zbuf.getvalue()


def dump_torch_metadata(metadata: Metadata, path) -> None:
    tmp_path = f"{os.fspath(path)}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as handle:
        _TorchWirePickler(handle, protocol=2).dump(metadata)
    os.replace(tmp_path, os.fspath(path))
