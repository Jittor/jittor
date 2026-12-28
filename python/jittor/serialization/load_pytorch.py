"""PyTorch checkpoint reader owned by the tensor runtime."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor.serialization._torch_layout import checked_layout as _checked_layout, expected_stride

import pickle
import os
import io
from contextlib import nullcontext as _nullcontext
from functools import partial as _partial
from zipfile import ZipFile
import jittor as jt
import numpy as np
from typing import Union

# Compatibility state for callers of the original low-level callbacks.
# File loads always bind a private storage table to each unpickler.
loaded_storages = {}
deserialized_objects = {}
contents = None
prefix = ""


def _maybe_decode_ascii(bytes_str: Union[bytes, str]) -> str:
    if isinstance(bytes_str, bytes):
        return bytes_str.decode("ascii")
    return bytes_str


def _read_tensor(archive, folder, dtype, key):
    if dtype == np.uint16:
        dtype = "bfloat16"
    return archive.read_var(f"{folder}data/{key}", dtype)


def load_tensor(contents, dtype, numel, key, location):
    loaded_storages[key] = _read_tensor(contents, prefix, dtype, key)


def get_dtype_size(dtype):
    return jt.NanoString(dtype).dsize()


def _zip_storage(archive, folder, storages, saved_id):
    if not isinstance(saved_id, tuple):
        raise TypeError("persistent_load: saved id must be a tuple")
    typename = _maybe_decode_ascii(saved_id[0])
    if typename != "storage":
        raise ValueError(f"Expected storage for persistent_load, got {typename!r}")
    storage_type, key, _location, _numel = saved_id[1:]
    if key not in storages:
        storages[key] = _read_tensor(archive, folder, storage_type.dtype, key)
    return storages[key]


def persistent_load(saved_id):
    return _zip_storage(contents, prefix, loaded_storages, saved_id)


def _dtype_to_storage_type_map():
    return {
        np.float16: 'HalfStorage',
        # just fake np.uint16 as bfloat16
        np.uint16: 'BFloat16Storage',
        np.float32: 'FloatStorage',
        np.float64: 'DoubleStorage',
        np.int64: 'LongStorage',
        np.int32: 'IntStorage',
        np.int16: 'ShortStorage',
        np.int8: 'CharStorage',
        np.bool_: 'BoolStorage'
    }

def _storage_type_to_dtype_map():
    dtype_map = {
        val: key for key, val in _dtype_to_storage_type_map().items()}
    return dtype_map

def _get_dtype_from_pickle_storage_type(pickle_storage_type: str):
    try:
        return _storage_type_to_dtype_map()[pickle_storage_type]
    except KeyError:
        raise KeyError(
            f'pickle storage type "{pickle_storage_type}" is not recognized')

class StorageType():
    def __init__(self, name):
        self.dtype = _get_dtype_from_pickle_storage_type(name)

    def __str__(self):
        return f'StorageType(dtype={_jittor_dtype_name(self.dtype)})'

def rebuild_strided(storage, storage_offset, size, stride):
    """Read one tensor out of its storage exactly as torch described it.

    torch.save writes the whole *storage* and records, per tensor,
    (storage_offset, size, stride).  A tensor that is a view -- a transpose, a
    slice, one head of a fused QKV weight -- is therefore a non-contiguous
    description of a larger buffer.

    This used to narrow the storage to ``[offset : offset + prod(size)]``
    *first* and then reindex the narrowed slice with the original strides.
    Those strides index the full storage, so every element the view reaches
    beyond the narrowed window fell outside the source: ``reindex`` fills
    out-of-range reads with 0.  A checkpoint saved from a non-contiguous view
    therefore loaded with the right shape, no warning, and zeros (or plain
    wrong values) in place of most of its weights.
    """
    total = int(storage.numel()) if isinstance(storage, jt.Var) else int(storage.size)
    storage_offset, size, stride, numel = _checked_layout(total, storage_offset, size, stride)
    if len(size) == 0:
        return jt.array(storage[storage_offset:storage_offset + 1]).reshape(())
    if stride == expected_stride(size):
        return jt.array(
            storage[storage_offset:storage_offset + numel]).reshape(size)
    evals = " + ".join(f"@e0({idx}) * i{idx}" for idx in range(len(size)))
    if storage_offset:
        evals = f"{storage_offset} + " + evals
    source = storage if isinstance(storage, jt.Var) else jt.array(storage)
    return source.reindex(list(size), [evals], extras=[jt.array(stride)])


def jittor_rebuild(storage, storage_offset, size, stride, requires_grad, backward_hooks):
    return rebuild_strided(storage, storage_offset, size, stride)

def jittor_rebuild_var(data, requires_grad, backward_hooks):
    v = jt.array(data)
    v.requires_grad = requires_grad
    return v

class UnpicklerWrapper(pickle.Unpickler):  # type: ignore[name-defined]
    def find_class(self, mod_name, name):
        if mod_name.startswith("transformers"):
            return super().find_class("collections", "OrderedDict")
        if type(name) is str and 'Storage' in name:
            try:
                return StorageType(name)
            except KeyError:
                pass
        if type(name) is str and '_rebuild_tensor_v2' in name:
            return jittor_rebuild
        if type(name) is str and '_rebuild_parameter' in name:
            return jittor_rebuild_var

        return super().find_class(mod_name, name)

class ArrayWrapper:
    """A tensor whose storage is not filled in yet.

    The legacy (non-zip) format unpickles the object graph first and writes the
    storage bytes afterwards, so a tensor cannot be materialized at rebuild
    time. Everything needed to materialize it later is kept here --
    ``storage_offset`` included: dropping it used to hand every view of a
    shared storage the *start* of that storage.
    """

    def __init__(self, storage, stride=None, size=None, requires_grad=None,
                 storage_offset=0):
        self.requires_grad = requires_grad
        self.size = size
        self.storage = storage
        self.stride = stride
        self.storage_offset = storage_offset

    def __str__(self):
        return self.storage.__str__()

def jittor_rebuild_direct(storage, storage_offset, size, stride, requires_grad, backward_hooks):
    return ArrayWrapper(storage, stride=stride, size=size,
                        storage_offset=storage_offset)

def jittor_rebuild_var_direct(data, requires_grad, backward_hooks):
    # A Parameter wraps a tensor that jittor_rebuild_direct has already
    # described; keep that description and only record requires_grad. This
    # used to read a global named `storage` that does not exist, so every
    # legacy checkpoint holding a Parameter raised NameError here.
    if isinstance(data, ArrayWrapper):
        data.requires_grad = requires_grad
        return data
    return ArrayWrapper(data, requires_grad=requires_grad)

def jittor_rebuild_direct_v0(storage, storage_offset, size, stride):
    return ArrayWrapper(storage, stride=stride, size=size,
                        storage_offset=storage_offset)

class DirectUnpicklerWrapper(pickle.Unpickler):  # type: ignore[name-defined]
    def find_class(self, mod_name, name):
        if mod_name.startswith("transformers"):
            return super().find_class("collections", "OrderedDict")

        if type(name) is str and 'Storage' in name:
            try:
                return StorageType(name)
            except KeyError:
                pass
        if type(name) is str and '_rebuild_tensor_v2' in name:
            return jittor_rebuild_direct
        elif type(name) is str and '_rebuild_tensor' in name:
            return jittor_rebuild_direct_v0
        elif type(name) is str and '_rebuild_parameter' in name:
            return jittor_rebuild_var_direct
        return super().find_class(mod_name, name)

def extract_zip(input_zip):
    with ZipFile(input_zip) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _direct_storage(storages, saved_id):
    if not isinstance(saved_id, tuple):
        raise TypeError("persistent_load_direct: saved id must be a tuple")
    typename = _maybe_decode_ascii(saved_id[0])
    if typename == "module":
        return saved_id[1]
    if typename != "storage":
        raise RuntimeError(f"Unknown saved id type: {saved_id[0]}")
    dtype, root_key, _location, size, view = saved_id[1:]
    if root_key not in storages:
        storages[root_key] = np.zeros(size, dtype=dtype)
    storage = storages[root_key]
    if view is None:
        return storage
    view_key, offset, view_size = view
    if view_key not in storages:
        storages[view_key] = storage[offset:offset + view_size]
    return storages[view_key]


def persistent_load_direct(saved_id):
    return _direct_storage(deserialized_objects, saved_id)


def clean_globals():
    global contents, deserialized_objects, loaded_storages, prefix
    loaded_storages = {}
    deserialized_objects = {}
    contents = None
    prefix = ""

def materialize_wrappers(result):
    """Turn every deferred ArrayWrapper into a Var, recursing into sub-dicts.

    Runs after the legacy format's storage bytes have been read, which is the
    earliest moment a tensor can be built.
    """
    if not isinstance(result, dict):
        return result
    for key, params in result.items():
        if isinstance(params, dict): # recursive
            result[key] = materialize_wrappers(params)
        elif isinstance(params, ArrayWrapper): # process data
            requires_grad = params.requires_grad
            if params.size is None:
                result[key] = jt.array(params.storage)
            else:
                # Same reconstruction as the zip path: honour offset and
                # stride, or say why the description cannot be honoured.
                result[key] = rebuild_strided(
                    params.storage, params.storage_offset,
                    params.size, params.stride)
            if requires_grad is not None:
                result[key].requires_grad = requires_grad
    return result


def _load_zip(archive, fn_name):
    for name in archive.list():
        if name == "data.pkl" or name.endswith("/data.pkl"):
            prefix = name[:-8]
            break
    else:
        raise RuntimeError(f"zipfile <{fn_name}> format error, data.pkl not found")

    data = archive.read_var(prefix + "data.pkl")
    raw = data.numpy() if _jittor_dtype_name(data.dtype) == "uint8" else data.data
    unpickler = UnpicklerWrapper(io.BytesIO(raw.tobytes()), encoding="utf-8")
    unpickler.persistent_load = _partial(_zip_storage, archive, prefix, {})
    return materialize_wrappers(unpickler.load())


def _load_direct(f):
    if pickle.load(f) != 0x1950a86a20f9469cfc6c:
        raise RuntimeError("Invalid magic number; corrupt file?")
    if pickle.load(f) != 1001:
        raise RuntimeError("Invalid protocol version.")
    pickle.load(f, encoding="utf-8")  # system info
    unpickler = DirectUnpicklerWrapper(f, encoding="utf-8")
    storages = {}
    unpickler.persistent_load = _partial(_direct_storage, storages)
    result = unpickler.load()
    for key in pickle.load(f, encoding="utf-8"):
        storage = storages[key]
        count = f.read(8)
        if len(count) != 8 or int.from_bytes(count, "little") != storage.size:
            raise RuntimeError(f"Invalid checkpoint storage length for {key!r}")
        data = f.read(storage.nbytes)
        if len(data) != storage.nbytes:
            raise RuntimeError(f"Truncated checkpoint storage {key!r}")
        storage[:] = np.frombuffer(data, storage.dtype)
    return materialize_wrappers(result)


def _load_pytorch(fn_name, *, zip_on_cpu):
    fn_name = os.fsdecode(os.fspath(fn_name))
    if not fn_name.endswith((".pth", ".pt", ".bin")):
        print("This function is designed to load pytorch pth format files.")
        return None
    archive = jt.ZipFile(fn_name)
    if archive.valid():
        with jt.flag_scope(use_cuda=0) if zip_on_cpu else _nullcontext():
            return _load_zip(archive, fn_name)
    with open(fn_name, "rb") as f:
        return _load_direct(f)


def load_pytorch(fn_name):
    return _load_pytorch(fn_name, zip_on_cpu=False)
