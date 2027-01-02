"""Public Torch save/load and portable tensor payload conversion."""
import os as _os_pickle
import io as _io
import sys as _sys_pickle
import pickle as _pickle
from collections import deque
from copy import copy
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType, MemberDescriptorType
from functools import partial
from threading import Event as _Event
import numpy as np
import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from ..context import get_install_context
from ..types import _make_cpu_resident, _make_cuda_resident, _move_to_cuda_index, dtype as _dtype
from ...diagnostics import EXPECTED, swallowed
from .security import _portable_pickle_load
from .torch_archive import _load_parameter, _load_torch_pt, _meta_tensor
from ..wrapper_subclass import is_wrapper_subclass

_VAR_TAG = "__jt_var__"


def _zip_rebuild_tensor(*args):
    raise RuntimeError("archive rebuild helper is only a pickle symbol")


def _zip_rebuild_parameter(*args):
    raise RuntimeError("archive rebuild helper is only a pickle symbol")


def _zip_rebuild_meta(*args):
    raise RuntimeError("archive rebuild helper is only a pickle symbol")


def _zip_rebuild_sparse(*args):
    raise RuntimeError("archive rebuild helper is only a pickle symbol")


class _ZipStorageRef:
    def __init__(self, dtype, key, device, numel):
        self.dtype = dtype
        self.key = str(key)
        self.device = device
        self.numel = int(numel)


class _ZipTensor:
    def __init__(self, storage, dtype, shape, stride, offset, requires_grad=False,
                 parameter=False):
        self.storage = storage
        self.dtype = dtype
        self.shape = tuple(int(v) for v in shape)
        self.stride = tuple(int(v) for v in stride)
        self.offset = int(offset)
        self.requires_grad = bool(requires_grad)
        self.parameter = bool(parameter)

    def __reduce__(self):
        import importlib
        if self.storage is None:
            return (_zip_rebuild_meta, (getattr(importlib.import_module("torch"), self.dtype),
                                        self.shape, self.stride, self.requires_grad))
        rebuilt = _zip_rebuild_tensor
        args = (self.storage, self.offset, self.shape, self.stride,
                self.requires_grad, None, None)
        return (rebuilt, args)


def _zip_get_layout(name):
    raise RuntimeError("archive layout helper is only a pickle symbol")


class _ZipLayout:
    def __init__(self, name):
        self.name = name

    def __reduce__(self):
        return (_zip_get_layout, (self.name,))


class _ZipParameter:
    def __init__(self, tensor, requires_grad):
        self.tensor = tensor
        self.requires_grad = bool(requires_grad)

    def __reduce__(self):
        return (_zip_rebuild_parameter, (self.tensor, self.requires_grad, None))


_ZIP_GLOBAL_REWRITES = {
    _zip_rebuild_tensor: ("torch._utils", "_rebuild_tensor_v2"),
    _zip_rebuild_parameter: ("torch._utils", "_rebuild_parameter"),
    _zip_rebuild_meta: ("torch._utils", "_rebuild_meta_tensor_no_storage"),
    _zip_rebuild_sparse: ("torch._utils", "_rebuild_sparse_tensor"),
    _zip_get_layout: ("torch.serialization", "_get_layout"),
}


class _ZipPickler(_pickle._Pickler):
    def _emit_external_global(self, obj, module_name, attr_name):
        if self.proto >= 4:
            self.save(module_name)
            self.save(attr_name)
            self.write(_pickle.STACK_GLOBAL)
        else:
            self.write(
                _pickle.GLOBAL
                + module_name.encode("utf-8")
                + b"\n"
                + attr_name.encode("utf-8")
                + b"\n"
            )
        self.memoize(obj)

    def _external_global_target(self, obj):
        if obj in _ZIP_GLOBAL_REWRITES:
            return _ZIP_GLOBAL_REWRITES[obj]
        if (type(obj).__name__ == "dtype"
                and type(obj).__module__ == "jittor.compat.torch.types"):
            return ("torch", _jittor_dtype_name(obj))
        if (isinstance(obj, type)
                and getattr(obj, "__name__", "").endswith("Storage")
                and getattr(obj, "__module__", "") == "jittor.compat.torch.installers.core"):
            return ("torch", obj.__name__)
        return None

    def save(self, obj, save_persistent_id=True):
        if isinstance(obj, (FunctionType, type)) or type(obj).__name__ == "dtype":
            target = self._external_global_target(obj)
            if target is not None:
                x = self.memo.get(id(obj))
                if x is not None:
                    self.write(self.get(x[0]))
                    return
                self._emit_external_global(obj, target[0], target[1])
                return
        return super().save(obj, save_persistent_id=save_persistent_id)

    def persistent_id(self, obj):
        if isinstance(obj, _ZipStorageRef):
            import importlib
            torch = importlib.import_module("torch")
            storage_cls = getattr(torch, {
                "float16": "HalfStorage", "float32": "FloatStorage",
                "float64": "DoubleStorage", "bfloat16": "BFloat16Storage", "int64": "LongStorage",
                "int32": "IntStorage", "int16": "ShortStorage",
                "int8": "CharStorage", "uint8": "ByteStorage", "bool": "BoolStorage",
                "complex64": "ComplexFloatStorage", "complex128": "ComplexDoubleStorage",
            }.get(obj.dtype, "ByteStorage"))
            return ("storage", storage_cls, obj.key, obj.device, obj.numel)
        return None


class _LegacyPickler(_ZipPickler):
    def persistent_id(self, obj):
        value = super().persistent_id(obj)
        return value + (None,) if value is not None else None


def _zip_tensor_view(obj, snapshots, shared_storages, tensor_groups):
    if not isinstance(obj, jt.Var):
        return None
    gkey = tensor_groups.get(id(obj))
    if gkey in shared_storages:
        item = shared_storages[gkey]
        data = item["data"]
        dtype = item["dtype"]
        key = "0" if gkey not in tensor_groups.values() else str(abs(hash(gkey)) % (1 << 31))
        # Keep keys deterministic within one save traversal.
        return _ZipTensor(_ZipStorageRef(dtype, key, item["device"], int(np.asarray(data).size)),
                          _jittor_dtype_name(obj.dtype), obj.shape, _snapshot_stride(obj),
                          _snapshot_storage_offset(obj), obj.requires_grad,
                          isinstance(obj, get_install_context(jt).target_namespace.nn.Parameter))
    data = snapshots[id(obj)]
    dtype = _jittor_dtype_name(obj.dtype)
    key = str(id(obj))
    return _ZipTensor(_ZipStorageRef(dtype, key, str(getattr(obj, "device", "cpu")), int(np.asarray(data).size)),
                      dtype, obj.shape, _snapshot_stride(obj), _snapshot_storage_offset(obj),
                      obj.requires_grad, isinstance(obj, get_install_context(jt).target_namespace.nn.Parameter))
_WRAPPER_TAG = "__jt_wrapper_subclass__"


def _wrapper_inner_dict(obj):
    if hasattr(obj, "__tensor_flatten__"):
        names, ctx = obj.__tensor_flatten__()
        return {name: getattr(obj, name) for name in names}, ctx, True
    inner = {
        k: v for k, v in getattr(obj, "__dict__", {}).items()
        if k not in ("_torch_wrapper_meta", "_is_param")
    }
    return inner, None, False


_STORAGE_DTYPE_BYTES = {
    "bool": 1, "uint8": 1, "int8": 1, "int16": 2, "uint16": 2,
    "float16": 2, "bfloat16": 2, "int32": 4, "uint32": 4, "float32": 4,
    "int64": 8, "uint64": 8, "float64": 8, "complex64": 8, "complex128": 16,
}


def _storage_root(tensor):
    cur = tensor
    seen = set()
    while isinstance(cur, jt.Var):
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        phys_fn = getattr(cur, "_storage_view_is_physical", None)
        if callable(phys_fn) and not bool(phys_fn()):
            break
        base_fn = getattr(cur, "_storage_view_base_object", None) or getattr(cur, "_view_base_object", None)
        base = base_fn() if callable(base_fn) else None
        if base is None or base is cur:
            break
        cur = base
    return cur


def _state_items(obj):
    """Fields that can hold tensors outside ordinary container entries."""
    if isinstance(obj, (type, ModuleType, FunctionType, BuiltinFunctionType, MethodType)):
        return
    yield from getattr(obj, "__dict__", {}).items()
    for cls in type(obj).__mro__:
        if "__slots__" in vars(cls):
            for name, field in vars(cls).items():
                if isinstance(field, MemberDescriptorType) and hasattr(obj, name):
                    yield name, getattr(obj, name)


def _map_children(obj, visit, memo, *, saving=False):
    """Keep container state and shared references through all three passes."""
    oid = id(obj)
    if oid in memo:
        return memo[oid]
    if isinstance(obj, tuple):
        items = [visit(v) for v in obj]
        if hasattr(obj, "_fields"):
            out = type(obj)(*items)
        else:
            out = tuple(items) if saving or type(obj) is tuple else type(obj)(items)
        memo[oid] = out
        return out
    fields = tuple(_state_items(obj))
    if not fields and not isinstance(obj, (dict, list, deque)):
        return obj
    # Shallow copies retain defaultdict factories, deque bounds and custom
    # constructors. Never mutate the caller's object during save.
    if saving and isinstance(obj, list) and "<locals>" in type(obj).__qualname__:
        out = list(obj)  # local optimizer parameter lists are not picklable
        fields = ()
    else:
        out = copy(obj) if saving else obj
    memo[oid] = out
    if isinstance(obj, dict):
        for key, value in obj.items():
            out[key] = visit(value)
    elif isinstance(obj, deque):
        items = [visit(item) for item in obj]
        out.clear()
        out.extend(items)
    elif isinstance(obj, list):
        for index, item in enumerate(obj):
            out[index] = visit(item)
    for name, item in fields:
        mapped = visit(item)
        if mapped is not item:
            object.__setattr__(out, name, mapped)
    return out


def _to_portable(obj, snapshots, shared_storages=None, _obj_memo=None, _tensor_groups=None):
    g = get_install_context(jt).target_namespace
    if shared_storages is None:
        shared_storages = {}
    if _obj_memo is None:
        _obj_memo = {}
    # Tensor.shape is backed by jittor_core.NanoVector. PyTorch exposes the
    # equivalent value as the picklable torch.Size tuple subclass.
    if (type(obj).__name__ == "NanoVector"
            and type(obj).__module__ == "jittor_core"):
        return g.Size(tuple(int(value) for value in obj))
    if is_wrapper_subclass(obj):
        oid = id(obj)
        if oid in _obj_memo:
            return _obj_memo[oid]
        inner, ctx, has_flatten = _wrapper_inner_dict(obj)
        meta = obj._torch_wrapper_meta
        entry = {
            _WRAPPER_TAG: True,
            "cls": type(obj),
            "has_flatten": has_flatten,
            "inner": {k: _to_portable(v, snapshots, shared_storages, _obj_memo, _tensor_groups) for k, v in inner.items()},
            "ctx": _to_portable(ctx, snapshots, shared_storages, _obj_memo, _tensor_groups),
            "outer_size": tuple(int(d) for d in obj.shape),
            "outer_stride": tuple(int(s) for s in obj.stride()),
            "dtype": _jittor_dtype_name(meta.dtype),
            "parameter": bool(getattr(obj, "_is_param", False)),
            "requires_grad": bool(obj.requires_grad),
            "device": str(getattr(obj, "device", "cpu")),
        }
        _obj_memo[oid] = entry
        return entry
    if isinstance(obj, jt.Var):
        oid = id(obj)
        if oid in _obj_memo:
            return _obj_memo[oid]
        # Batched fetch supplies a host copy without moving live tensors.
        # Persist the native name, not the frontend object's torch-prefixed
        # display string or an importable Python dtype class reference.
        gkey = _tensor_groups.get(oid) if _tensor_groups is not None else id(_storage_root(obj))
        if gkey in shared_storages:
            entry = {
                _VAR_TAG: True,
                "storage": shared_storages[gkey],
                "shape": tuple(int(d) for d in obj.shape),
                "stride": _snapshot_stride(obj),
                "storage_offset": _snapshot_storage_offset(obj),
                "dtype": _jittor_dtype_name(obj.dtype),
                "requires_grad": bool(obj.requires_grad),
                "parameter": isinstance(obj, g.nn.Parameter),
                "device": str(getattr(obj, "device", "cpu")),
            }
        else:
            entry = {_VAR_TAG: True, "data": snapshots[id(obj)],
                     "dtype": _jittor_dtype_name(obj.dtype),
                     "requires_grad": bool(obj.requires_grad),
                     "parameter": isinstance(obj, g.nn.Parameter),
                     "device": str(getattr(obj, "device", "cpu"))}
        _obj_memo[oid] = entry
        return entry
    if isinstance(obj, (FunctionType, MethodType, BuiltinFunctionType)):
        qualname = getattr(obj, "__qualname__", "")
        if "<locals>" in qualname or "<lambda>" in qualname:
            raise _pickle.PicklingError("cannot pickle local callable %s" % qualname)
        return obj
    return _map_children(
        obj, lambda v: _to_portable(v, snapshots, shared_storages, _obj_memo, _tensor_groups),
        _obj_memo, saving=True)


def _from_portable(obj, source_devices, _storage_memo=None, _view_specs=None, _obj_memo=None):
    g = get_install_context(jt).target_namespace
    if _storage_memo is None:
        _storage_memo = {}
    if _view_specs is None:
        _view_specs = {}
    if _obj_memo is None:
        _obj_memo = {}
    if isinstance(obj, dict):
        if obj.get(_WRAPPER_TAG):
            oid = id(obj)
            if oid in _obj_memo:
                return _obj_memo[oid]
            cls = obj["cls"]
            inner = {k: _from_portable(v, source_devices, _storage_memo, _view_specs, _obj_memo) for k, v in obj["inner"].items()}
            ctx = _from_portable(obj.get("ctx"), source_devices, _storage_memo, _view_specs, _obj_memo)
            outer_size = g.Size(tuple(int(d) for d in obj["outer_size"]))
            outer_stride = tuple(int(s) for s in obj["outer_stride"])
            if obj.get("has_flatten", False) and hasattr(cls, "__tensor_unflatten__"):
                value = cls.__tensor_unflatten__(
                    inner, ctx, outer_size, outer_stride,
                )
            else:
                req_dtype = getattr(g, str(obj.get("dtype", "float32")), g.float32)
                value = g.Tensor._make_wrapper_subclass(
                    cls, outer_size, strides=outer_stride, dtype=req_dtype,
                    device="cpu", requires_grad=bool(obj.get("requires_grad", False)),
                )
                for k, v in inner.items():
                    setattr(value, k, v)
            if obj.get("parameter", False):
                value = g.nn.Parameter(value, requires_grad=bool(obj.get("requires_grad", False)))
            source_devices[id(value)] = obj.get("device", "cpu")
            _obj_memo[oid] = value
            return value
        if obj.get(_VAR_TAG):
            oid = id(obj)
            if oid in _obj_memo:
                return _obj_memo[oid]
            if "storage" in obj:
                st = obj["storage"]
                sid = id(st)
                base = _storage_memo.get(sid)
                if base is None:
                    st_dtype = st.get("dtype")
                    if isinstance(st_dtype, str):
                        st_dtype = _dtype(st_dtype)
                    base = g.tensor(st["data"], dtype=st_dtype,
                                    device="cpu", requires_grad=False).reshape((-1,))
                    _storage_memo[sid] = base
                    source_devices[id(base)] = st.get("device", "cpu")
                shape = tuple(int(d) for d in obj["shape"])
                stride = tuple(int(s) for s in obj["stride"])
                offset = int(obj.get("storage_offset", 0))
                req_grad = bool(obj.get("requires_grad", False))
                is_param = bool(obj.get("parameter", False))
                view_dtype = obj.get("dtype") or st.get("dtype")
                value = _rebuild_from_storage(
                    base, view_dtype, shape, stride, offset, req_grad, is_param, g)
                source_devices[id(value)] = obj.get("device", "cpu")
                _view_specs[id(value)] = (sid, base, shape, stride, offset, req_grad, is_param)
                _obj_memo[oid] = value
                return value
            # from_numpy preserves wide dtypes (float64/int64); jt.array narrows
            # them to float32/int32 -> torch.save/load silently downcast checkpoints.
            obj_dtype = obj.get("dtype")
            if isinstance(obj_dtype, str):
                obj_dtype = _dtype(obj_dtype)
            value = g.tensor(obj["data"], dtype=obj_dtype,
                             device="cpu",
                             requires_grad=bool(obj.get("requires_grad", False)))
            if obj.get("parameter", False):
                value = g.nn.Parameter(value, requires_grad=value.requires_grad)
            source_devices[id(value)] = obj.get("device", "cpu")
            _obj_memo[oid] = value
            return value
    return _map_children(
        obj, lambda v: _from_portable(v, source_devices, _storage_memo, _view_specs, _obj_memo),
        _obj_memo)


class _TensorSnapshots:
    def __init__(self):
        self.tensors = []
        self.seen = set()
        self.roots = {}

    def capture(self, *arrays):
        """Copy on the caller thread so encoding errors never poison a fetch."""
        return {id(t): np.array(a, copy=True) for t, a in zip(self.tensors, arrays)}

    def collect(self, value):
        if id(value) in self.seen:
            return
        self.seen.add(id(value))
        if getattr(type(value), "is_sparse_csr", False) is True:
            self.collect(value.crow_indices())
            self.collect(value.col_indices())
            self.collect(value.values())
        elif getattr(type(value), "is_sparse", False) is True:
            if hasattr(value, "is_coalesced") and not value.is_coalesced():
                value = value.coalesce()
            self.collect(value.indices())
            self.collect(value.values())
        elif is_wrapper_subclass(value):
            inner, ctx, _ = _wrapper_inner_dict(value)
            for item in inner.values():
                self.collect(item)
            self.collect(ctx)
        elif isinstance(value, jt.Var):
            self.tensors.append(value)
            self.roots[id(value)] = _storage_root(value)
        else:
            if isinstance(value, dict):
                for item in value.values():
                    self.collect(item)
            elif isinstance(value, (list, tuple, deque)):
                for item in value:
                    self.collect(item)
            for _, item in _state_items(value):
                self.collect(item)


def _snapshot_storage_offset(value):
    method = getattr(value, "storage_offset", None)
    return int(method() if callable(method) else value._storage_offset())


def _snapshot_stride(value):
    method = getattr(value, "stride", None)
    return tuple(int(s) for s in (method() if callable(method) else value._storage_strides()))


def _snapshot_is_contiguous(value):
    method = getattr(value, "is_contiguous", None)
    return bool(method() if callable(method) else value._storage_is_contiguous())


def _snapshot_storage(value):
    """Use the same storage semantics for frontend tensors and native Vars."""
    storage = getattr(value, "untyped_storage", None)
    if callable(storage):
        return storage()
    # Checkpoint state may contain a native Var produced below the frontend.
    # Import lazily after installation, and reuse the frontend's pointer,
    # offset and reachable-span rules rather than copying that arithmetic.
    from ..installers.tensor.method_api import _Storage
    return _Storage(value)


def _is_nonzero_acl_device(tensor):
    """Return True when ``tensor`` resides on an ACL/NPU device other than rank 0."""
    device = getattr(tensor, "device", None)
    if isinstance(device, str):
        if device == "cpu" or device.startswith("cpu:"):
            return False
        if device.startswith("npu:"):
            suffix = device.split(":", 1)[1]
            if suffix.isdigit():
                return int(suffix) != 0
            return False
        elif device != "npu":
            return False
    elif device is not None:
        dev_type = getattr(device, "type", None)
        if dev_type == "cpu":
            return False
        if dev_type == "npu":
            index = getattr(device, "index", None)
            if index is not None:
                return int(index) != 0
        elif dev_type is not None:
            return False

    pb = getattr(tensor, "placement_backend", None)
    if pb == 0:
        return False
    if pb == 2:
        dev_id = getattr(tensor, "device_id", -1)
        if isinstance(dev_id, int) and dev_id >= 0:
            return dev_id != 0
        cur_fn = getattr(jt.core, "current_device", None)
        return int(cur_fn()) != 0 if callable(cur_fn) else False
    return False


def _fetch_arrays(tensors):
    """Submit a single fetch after materializing contiguous inputs, then await publication."""
    if not tensors:
        return ()
    from jittor._core.var import device_scope_like
    operands = []
    for t in tensors:
        if _snapshot_is_contiguous(t):
            operands.append(t)
        else:
            with device_scope_like(t, prefer_reference=True):
                operands.append(t.contiguous())
    jt.sync(operands, device_sync=False, weak_sync=False)
    # FetchOp stages through an ACL copy stream pinned to rank 0, which cannot
    # wait on events recorded on a different NPU rank.
    if (getattr(getattr(jt.compiler, "build_config", None), "backend", None) == "acl"
            and any(_is_nonzero_acl_device(t) for t in operands)):
        return tuple(jt.fetch_sync(operands))
    done = _Event()
    captured = None

    def publish(*arrays):
        nonlocal captured
        captured = arrays
        done.set()

    from jittor._core.var import core
    fetch = core.ops.fetch(operands, publish)
    core.submit_pending_fetches()
    jt.sync([fetch], device_sync=True, weak_sync=False)
    done.wait()
    if captured is None or len(captured) != len(operands):
        raise RuntimeError("checkpoint tensor fetch did not complete")
    return captured


def _snapshot_tensors(obj):
    """Fetch one logical value per tensor for codecs that do not preserve aliases."""
    snapshot = _TensorSnapshots()
    snapshot.collect(obj)
    return snapshot.capture(*_fetch_arrays(snapshot.tensors))


def _snapshot_storages(obj):
    """Fetch physical storage once, retaining the view metadata for reconstruction."""
    snapshot = _TensorSnapshots()
    snapshot.collect(obj)
    if not snapshot.tensors:
        return {}, {}, {}
    # Materialize only the tensors being saved (and their live storage roots)
    # so we can group shared physical allocations without a global sync.
    to_sync = []
    sync_seen = set()
    for t in snapshot.tensors:
        for cand in (t, snapshot.roots[id(t)]):
            if id(cand) not in sync_seen and not getattr(cand, "is_meta", False):
                sync_seen.add(id(cand))
                to_sync.append(cand)
    if to_sync:
        jt.sync(to_sync, device_sync=False, weak_sync=False)
    tensor_groups = {}
    group_members = {}
    view_groups = set()
    for v in snapshot.tensors:
        root = _storage_root(v)
        v_ptr = 0 if getattr(v, "is_meta", False) else int(_snapshot_storage(v).data_ptr())
        r_ptr = 0 if getattr(root, "is_meta", False) else int(_snapshot_storage(root).data_ptr())
        if root is not v:
            phys = bool(getattr(v, "_storage_view_is_physical", lambda: False)())
            same_dev = str(getattr(root, "device", "cpu")) == str(getattr(v, "device", "cpu"))
            if not phys or not same_dev or (v_ptr != 0 and v_ptr != r_ptr):
                root = v
                r_ptr = v_ptr
        ptr = v_ptr if v_ptr != 0 else r_ptr
        gkey = ("ptr", str(getattr(v, "device", "cpu")), ptr) if ptr != 0 else ("id", id(root))
        tensor_groups[id(v)] = gkey
        group_members.setdefault(gkey, []).append((v, root))
        if (root is not v
                or _snapshot_storage_offset(v) != 0
                or getattr(v, "_jittor_torch_meta_layout", None) is not None
                or not _snapshot_is_contiguous(v)):
            view_groups.add(gkey)
    shared_groups = ({gk for gk, members in group_members.items()
                      if len(members) > 1 and any(not getattr(v, "is_meta", False) for v, _ in members)}
                     | {gk for gk in view_groups
                        if any(not getattr(v, "is_meta", False) for v, _ in group_members[gk])})
    fetch_keys = []
    fetch_vars = []
    storage_meta = {}
    for gkey in shared_groups:
        cands = []
        cand_seen = set()
        for v, root in group_members[gkey]:
            for cand in (root, v):
                if id(cand) not in cand_seen:
                    cand_seen.add(id(cand))
                    cands.append(cand)
        best = max(
            cands,
            key=lambda t: (
                int(_snapshot_storage(t).nbytes()),
                _snapshot_storage_offset(t) == 0,
                _snapshot_is_contiguous(t),
            ),
        )
        flat_fn = getattr(best, "_storage_flat_view", None)
        flat_var = flat_fn() if callable(flat_fn) else best
        fetch_keys.append(("storage", gkey))
        fetch_vars.append(flat_var)
        storage_meta[gkey] = (
            _jittor_dtype_name(flat_var.dtype),
            str(getattr(best, "device", "cpu")),
        )
    for v in snapshot.tensors:
        if getattr(v, "is_meta", False):
            continue
        if tensor_groups[id(v)] not in shared_groups:
            fetch_keys.append(("tensor", id(v)))
            fetch_vars.append(v)
    values = {}
    shared_storages = {}
    arrays = _fetch_arrays(fetch_vars)
    for (kind, key), array in zip(fetch_keys, arrays):
        copied = np.array(array, copy=True)
        if kind == "storage" and storage_meta[key][0] == "bfloat16" and copied.dtype == np.float32:
            copied = (copied.view(np.uint32) >> 16).astype(np.uint16)
        if kind == "tensor" and _jittor_dtype_name(next(v for v in snapshot.tensors if id(v) == key).dtype) == "bfloat16" and copied.dtype == np.float32:
            copied = (copied.view(np.uint32) >> 16).astype(np.uint16)
        if kind == "storage":
            dt_name, dev_name = storage_meta[key]
            shared_storages[key] = {"data": copied, "dtype": dt_name, "device": dev_name}
        else:
            values[key] = copied
    return values, shared_storages, tensor_groups



def _to_zip(obj, snapshots, shared_storages, tensor_groups, storage_keys, memo=None):
    if memo is None:
        memo = {}
    oid = id(obj)
    if type(obj).__name__ == "NanoVector" and type(obj).__module__ == "jittor_core":
        return get_install_context(jt).target_namespace.Size(tuple(int(v) for v in obj))
    if oid in memo:
        return memo[oid]
    if isinstance(obj, jt.Var):
        if getattr(obj, "is_meta", False):
            value = _ZipTensor(None, _jittor_dtype_name(obj.dtype), obj.shape,
                               _snapshot_stride(obj), _snapshot_storage_offset(obj),
                               obj.requires_grad,
                               isinstance(obj, get_install_context(jt).target_namespace.nn.Parameter))
            if value.parameter:
                value = _ZipParameter(value, value.requires_grad)
            memo[oid] = value
            return value
        gkey = tensor_groups.get(id(obj))
        if gkey in shared_storages:
            item = shared_storages[gkey]
            key = storage_keys.setdefault(gkey, str(len(storage_keys)))
            dtype = item["dtype"]
            numel = int(np.asarray(item["data"]).size)
            device = item["device"]
        else:
            key = storage_keys.setdefault(("tensor", id(obj)), str(len(storage_keys)))
            data = snapshots[id(obj)]
            dtype = _jittor_dtype_name(obj.dtype)
            numel = int(np.asarray(data).size)
            device = str(getattr(obj, "device", "cpu"))
        value = _ZipTensor(_ZipStorageRef(dtype, key, device, numel),
                           _jittor_dtype_name(obj.dtype), obj.shape,
                           _snapshot_stride(obj), _snapshot_storage_offset(obj),
                           obj.requires_grad,
                           isinstance(obj, get_install_context(jt).target_namespace.nn.Parameter))
        if value.parameter:
            value = _ZipParameter(value, value.requires_grad)
        memo[oid] = value
        return value
    # Sparse tensors carry a non-picklable NanoVector in their shape. Encode
    # their public components through the same archive reconstruction hook.
    if getattr(type(obj), "is_sparse_csr", False) is True:
        layout = _ZipLayout("torch.sparse_csr")
        components = (obj.crow_indices(), obj.col_indices(), obj.values())
        missing = [item for item in components if id(item) not in snapshots]
        if missing:
            for item, array in zip(missing, _fetch_arrays(missing)):
                snapshots[id(item)] = np.array(array, copy=True)
        data = tuple(_to_zip(item, snapshots, shared_storages, tensor_groups, storage_keys, memo)
                     for item in components) + (tuple(int(v) for v in obj.shape),)
        class _ZipSparseCSR:
            def __reduce__(self_nonlocal):
                return (_zip_rebuild_sparse, (layout, data))
        value = _ZipSparseCSR()
        memo[oid] = value
        return value
    if getattr(type(obj), "is_sparse", False) is True:
        if hasattr(obj, "is_coalesced") and not obj.is_coalesced():
            obj = obj.coalesce()
        layout = _ZipLayout("torch.sparse_coo")
        components = (obj.indices(), obj.values())
        missing = [item for item in components if id(item) not in snapshots]
        if missing:
            for item, array in zip(missing, _fetch_arrays(missing)):
                snapshots[id(item)] = np.array(array, copy=True)
        indices = _to_zip(components[0], snapshots, shared_storages, tensor_groups, storage_keys, memo)
        values = _to_zip(components[1], snapshots, shared_storages, tensor_groups, storage_keys, memo)
        data = (indices, values, tuple(int(v) for v in obj.shape), bool(getattr(obj, "is_coalesced", lambda: False)()))
        class _ZipSparse:
            def __reduce__(self_nonlocal):
                return (_zip_rebuild_sparse, (layout, data))
        value = _ZipSparse()
        memo[oid] = value
        return value
    if isinstance(obj, tuple):
        value = tuple(_to_zip(v, snapshots, shared_storages, tensor_groups, storage_keys, memo) for v in obj)
        memo[oid] = value
        return value
    if isinstance(obj, list):
        value = [_to_zip(v, snapshots, shared_storages, tensor_groups, storage_keys, memo) for v in obj]
        memo[oid] = value
        return value
    if isinstance(obj, dict):
        value = {_to_zip(k, snapshots, shared_storages, tensor_groups, storage_keys, memo):
                 _to_zip(v, snapshots, shared_storages, tensor_groups, storage_keys, memo)
                 for k, v in obj.items()}
        memo[oid] = value
        return value
    if isinstance(obj, (FunctionType, MethodType, BuiltinFunctionType)):
        return obj
    return _map_children(obj, lambda v: _to_zip(v, snapshots, shared_storages, tensor_groups, storage_keys, memo), memo, saving=True)


def _resolve_pickle_protocol(pickle_protocol):
    return 2 if pickle_protocol is None else int(pickle_protocol)


def _write_torch_zip(obj, f, snapshots, shared_storages, tensor_groups, pickle_protocol):
    import zipfile
    root = "archive"
    proto = _resolve_pickle_protocol(pickle_protocol)
    storage_keys = {}
    portable = _to_zip(obj, snapshots, shared_storages, tensor_groups, storage_keys)
    stream = _io.BytesIO()
    _ZipPickler(stream, protocol=proto).dump(portable)
    payload = stream.getvalue()
    close = False
    if hasattr(f, "write"):
        target = f
    else:
        target = open(f, "wb")
        close = True
    try:
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr(root + "/data.pkl", payload)
            archive.writestr(root + "/.format_version", b"1")
            archive.writestr(root + "/.storage_alignment", b"64")
            archive.writestr(root + "/byteorder", b"little" if _sys_pickle.byteorder == "little" else b"big")
            archive.writestr(root + "/version", b"3\n")
            archive.writestr(root + "/.data/serialization_id", b"0")
            for group, key in storage_keys.items():
                if isinstance(group, tuple) and group in shared_storages:
                    data = shared_storages[group]["data"]
                else:
                    data = snapshots[group[1]]
                archive.writestr(root + "/data/" + key, np.ascontiguousarray(data).tobytes())
    finally:
        if close:
            target.close()


def _write_legacy(obj, f, snapshots, shared_storages, tensor_groups, pickle_protocol=None):
    import struct
    proto = _resolve_pickle_protocol(pickle_protocol)
    storage_keys = {}
    portable = _to_zip(obj, snapshots, shared_storages, tensor_groups, storage_keys)
    data_stream = _io.BytesIO()
    _LegacyPickler(data_stream, protocol=proto).dump(portable)
    payload = data_stream.getvalue()
    target = f if hasattr(f, "write") else open(f, "wb")
    close = not hasattr(f, "write")
    try:
        _pickle.dump(0x1950a86a20f9469cfc6c, target, protocol=proto)
        _pickle.dump(1001, target, protocol=proto)
        _pickle.dump({"protocol_version": 1001, "little_endian": True,
                      "type_sizes": {"short": 2, "int": 4, "long": 4}}, target, protocol=proto)
        target.write(payload)
        keys = [key for key in storage_keys.values()]
        _pickle.dump(keys, target, protocol=proto)
        for group, key in storage_keys.items():
            if isinstance(group, tuple) and group in shared_storages:
                data = shared_storages[group]["data"]
            else:
                data = snapshots[group[1]]
            raw = np.ascontiguousarray(data).tobytes()
            target.write(struct.pack("<Q", int(np.asarray(data).size)))
            target.write(raw)
    finally:
        if close:
            target.close()


def save(obj, f, pickle_module=_pickle, pickle_protocol=None, *a, **k):
    # The third positional argument is pickle_module, the fourth is the protocol.
    snapshots, shared_storages, tensor_groups = _snapshot_storages(obj)
    if k.get("_use_new_zipfile_serialization", True) is False:
        _write_legacy(obj, f, snapshots, shared_storages, tensor_groups, pickle_protocol)
        return
    _write_torch_zip(obj, f, snapshots, shared_storages, tensor_groups, pickle_protocol)


def _as_typed_storage_flat(backing, target_dtype, g):
    root = _storage_root(backing)
    if int(root.storage_offset()) != 0 or not bool(root.is_contiguous()):
        flat_fn = getattr(root, "_storage_flat_view", None)
        if callable(flat_fn):
            from ..frontend import tensor_frontend
            with tensor_frontend(type(root), like=root):
                root = flat_fn()
    target_dn = _jittor_dtype_name(target_dtype)
    back_dn = _jittor_dtype_name(root.dtype)
    flat = root if root.ndim == 1 else root.reshape((-1,))
    if back_dn == target_dn:
        return flat
    target_obj = getattr(g, target_dn, target_dtype)
    nbytes = int(flat.numel()) * int(flat.element_size())
    target_esize = _STORAGE_DTYPE_BYTES.get(target_dn)
    if target_esize is None:
        target_esize = int(np.dtype(target_dn).itemsize)
    aligned_bytes = (nbytes // target_esize) * target_esize if target_esize > 0 else nbytes
    from ..frontend import tensor_frontend
    source = flat
    if aligned_bytes < nbytes:
        raw_bytes = flat if back_dn == "uint8" else None
        if raw_bytes is None:
            try:
                with tensor_frontend(type(flat), like=flat):
                    raw_bytes = jt.reinterpret_view(flat, (nbytes,), "uint8")._set_dtype_view_of(flat)
            except EXPECTED as exc:
                swallowed(
                    "torch/serialization/portable.py _as_typed_storage_flat: raw_bytes reinterpret",
                    exc,
                )
        if raw_bytes is not None:
            source = raw_bytes[:aligned_bytes]
    try:
        if target_esize > 0 and aligned_bytes % target_esize == 0:
            with tensor_frontend(type(source), like=source):
                viewed = jt.reinterpret_view(source, (aligned_bytes // target_esize,), target_dn)
            return viewed._set_dtype_view_of(source)
    except EXPECTED as exc:
        swallowed(
            "torch/serialization/portable.py _as_typed_storage_flat: jt.reinterpret_view",
            exc,
        )
    raw = np.ascontiguousarray(flat._jt_host_numpy()).tobytes()[:aligned_bytes]
    arr = np.frombuffer(raw, dtype=np.dtype(target_dn)).copy()
    return g.tensor(arr, dtype=target_obj, device=flat.device, requires_grad=False)


def _rebuild_from_storage(backing, orig_dtype, shape, stride, offset, req_grad, is_param, g):
    typed_flat = _as_typed_storage_flat(backing, orig_dtype, g)
    rebuilt = typed_flat.as_strided(shape, stride, offset)
    if is_param:
        return g.nn.Parameter(rebuilt, requires_grad=req_grad)
    if req_grad:
        rebuilt.start_grad()
    return rebuilt


def _preserve_parameter(obj, moved, g):
    if moved is not obj and isinstance(obj, g.nn.Parameter):
        on_cpu = moved.placement_backend == 0 if moved.placement_backend >= 0 else moved.location() == "cpu"
        obj.assign(moved.detach())
        if on_cpu:
            return _make_cpu_resident(obj, inplace=True)
        return obj
    return moved


def _map_storage(callback, tensor, source, g):
    moved = callback(tensor.untyped_storage(), source)
    if moved is None:
        return None
    if not isinstance(moved, g.UntypedStorage):
        raise TypeError(
            "TypedStorage.__init__ received an invalid combination of arguments. "
            "map_location must return an UntypedStorage or None, "
            f"got {type(moved).__name__}"
        )
    return _as_typed_storage_flat(moved._var, tensor.dtype, g)


def _apply_map_location(obj, map_location, _depth=0, source_devices=None,
                        _view_specs=None, _moved_storages=None, _object_memo=None):
    """Move every loaded Var to the requested device.

    `map_location` was documented as "(ignored)": a checkpoint saved from
    CUDA loaded onto whatever device happened to be current, so
    `torch.load(p, map_location="cpu")` -- the standard way to read a GPU
    checkpoint on a CPU-only box -- did nothing.
    """
    g = get_install_context(jt).target_namespace
    if _moved_storages is None:
        _moved_storages = {}
    if _object_memo is None:
        _object_memo = {}
    if map_location is None and not source_devices:
        return obj
    if is_wrapper_subclass(obj):
        if id(obj) in _object_memo:
            return _object_memo[id(obj)]
        source = (source_devices or {}).get(id(obj), "cpu")
        target = map_location if map_location is not None else source
        if isinstance(target, dict):
            target = target.get(source, source)
        if not (callable(target) and not isinstance(target, (str, dict))):
            name = str(getattr(target, "type", None) or target).split(":")[0]
            if name == "gpu":
                target = "cuda" + str(target)[3:]
                name = "cuda"
            if name in ("cuda", "npu") and not jt.flags.use_cuda:
                if not jt.has_cuda and not getattr(jt.flags, "use_acl", False):
                    raise RuntimeError(
                        "torch.load(map_location=%r) asks for an accelerator, but "
                        "no CUDA/NPU device is available. Load with "
                        "map_location='cpu'." % (map_location,))
                jt.flags.use_cuda = 1
        inner, ctx, has_flatten = _wrapper_inner_dict(obj)
        moved_inner = {
            k: _apply_map_location(
                v, map_location, _depth + 1, source_devices,
                _view_specs, _moved_storages, _object_memo,
            )
            for k, v in inner.items()
        }
        moved_ctx = _apply_map_location(
            ctx, map_location, _depth + 1, source_devices,
            _view_specs, _moved_storages, _object_memo,
        )
        is_param = bool(getattr(obj, "_is_param", False))
        req_grad = bool(obj.requires_grad)
        if has_flatten and hasattr(type(obj), "__tensor_unflatten__"):
            rebuilt = type(obj).__tensor_unflatten__(
                moved_inner, moved_ctx,
                g.Size(tuple(int(d) for d in obj.shape)),
                tuple(int(s) for s in obj.stride()),
            )
        else:
            first_dev = next(
                (getattr(v, "device", None) for v in moved_inner.values() if isinstance(v, jt.Var)),
                None,
            )
            if first_dev is None and not (callable(target) and not isinstance(target, (str, dict))):
                tname = str(getattr(target, "type", None) or target).split(":")[0]
                first_dev = g.device(target) if tname in ("cpu", "cuda", "npu", "meta") else getattr(obj, "device", "cpu")
            rebuilt = g.Tensor._make_wrapper_subclass(
                type(obj), g.Size(tuple(int(d) for d in obj.shape)),
                strides=tuple(int(s) for s in obj.stride()),
                dtype=obj.dtype, device=first_dev or "cpu", requires_grad=req_grad,
            )
            for k, v in moved_inner.items():
                setattr(rebuilt, k, v)
        if is_param and not getattr(rebuilt, "_is_param", False):
            rebuilt = g.nn.Parameter(rebuilt, requires_grad=req_grad)
        _object_memo[id(obj)] = rebuilt
        return rebuilt
    if not isinstance(obj, jt.Var):
        # The archive reader already moved sparse components before wrapping
        # them. Their internal tensors are not new checkpoint entries.
        if getattr(type(obj), "is_sparse", False) is True or getattr(type(obj), "is_sparse_csr", False) is True:
            return obj
        return _map_children(
            obj, lambda v: _apply_map_location(v, map_location, _depth + 1, source_devices,
                                               _view_specs, _moved_storages, _object_memo),
            _object_memo)
    # Storage-less meta tensors have no location to remap. Storage-backed
    # tensors requested on meta were already constructed there by the reader.
    if getattr(obj, "_is_meta", False):
        return obj
    if id(obj) in _object_memo:
        return _object_memo[id(obj)]
    if _view_specs and id(obj) in _view_specs:
        sid, base, shape, stride, offset, req_grad, is_param = _view_specs[id(obj)]
        source = (source_devices or {}).get(id(base), (source_devices or {}).get(id(obj), "cpu"))
        target = map_location if map_location is not None else source
        if isinstance(target, dict):
            target = target.get(source, source)
        if not (callable(target) and not isinstance(target, (str, dict))):
            if str(target) == "meta":
                moved = _meta_tensor(shape, obj.dtype, stride, offset, req_grad)
                rebuilt = _load_parameter(moved, req_grad) if is_param else moved
                _object_memo[id(obj)] = rebuilt
                return rebuilt
        cache_key = (sid, str(target) if not callable(target) else id(target))
        moved_base = _moved_storages.get(cache_key)
        if moved_base is None:
            if callable(target) and not isinstance(target, (str, dict)):
                moved_base = _map_storage(target, base, source, g)
                if moved_base is None:
                    moved_base = _apply_map_location(
                        base, source, _depth + 1, source_devices, None, _moved_storages, _object_memo)
            else:
                moved_base = _apply_map_location(
                    base, map_location, _depth + 1, source_devices, None, _moved_storages, _object_memo)
            _moved_storages[cache_key] = moved_base
        if getattr(moved_base, "is_meta", False):
            moved = _meta_tensor(shape, obj.dtype, stride, offset, req_grad)
            rebuilt = _load_parameter(moved, req_grad) if is_param else moved
        else:
            rebuilt = _rebuild_from_storage(
                moved_base, obj.dtype, shape, stride, offset, req_grad, is_param, g)
        _object_memo[id(obj)] = rebuilt
        return rebuilt
    source = (source_devices or {}).get(id(obj), "cpu")
    target = map_location if map_location is not None else source
    if callable(target) and not isinstance(target, (str, dict)):
        sid = id(_storage_root(obj))
        cache_key = ("standalone", sid, id(target))
        moved_base = _moved_storages.get(cache_key)
        if moved_base is None:
            moved_base = _map_storage(target, obj, source, g)
            if moved_base is not None:
                _moved_storages[cache_key] = moved_base
        if moved_base is not None:
            rebuilt = _rebuild_from_storage(
                moved_base,
                obj.dtype,
                tuple(int(s) for s in obj.shape),
                tuple(int(s) for s in obj.stride()),
                int(obj.storage_offset()),
                bool(obj.requires_grad),
                isinstance(obj, g.nn.Parameter),
                g,
            )
            _object_memo[id(obj)] = rebuilt
            return rebuilt
        target = source
    if isinstance(target, dict):
        target = target.get(source, source)
    name = getattr(target, "type", None) or str(target)
    name = str(name).split(":")[0]
    if str(target) == "cpu":
        from ..frontend import tensor_frontend
        with tensor_frontend(g.Var):
            res = _preserve_parameter(obj, _make_cpu_resident(
                obj, inplace=isinstance(obj, g.nn.Parameter)), g)
        _object_memo[id(obj)] = res
        return res
    if str(target) == "meta":
        moved = _meta_tensor(tuple(obj.shape), obj.dtype, obj.stride(),
                             obj.storage_offset(), obj.requires_grad)
        res = _load_parameter(moved, obj.requires_grad) if isinstance(obj, g.nn.Parameter) else moved
        _object_memo[id(obj)] = res
        return res
    if name in ("cuda", "npu", "gpu"):
        # `placement_backend` is 0 for an *explicitly CPU-placed* Var and > 0 for
        # an accelerator one (`types.py` reads it the same way: `== 0` is CPU).
        # Testing it as `>= 0` sent a CPU-placed Var down the direct-move path,
        # so the diagnosis below never ran: `torch.load(p, map_location="cuda")`
        # on a build with no accelerator raised the raw
        # "Invalid cuda device index 0; visible device count is 0" instead of
        # naming `map_location`. Only a Var that is already on an accelerator
        # belongs on that path.
        if obj.placement_backend > 0:
            if name == "gpu":
                target = "cuda" + str(target)[3:]
            moved = _make_cuda_resident(obj, force=True,
                                       inplace=isinstance(obj, g.nn.Parameter), device=target)
            res = _preserve_parameter(obj, moved, g)
            _object_memo[id(obj)] = res
            return res
        if not jt.flags.use_cuda:
            if not jt.has_cuda and not getattr(jt.flags, "use_acl", False):
                raise RuntimeError(
                    "torch.load(map_location=%r) asks for an accelerator, but "
                    "no CUDA/NPU device is available. Load with "
                    "map_location='cpu'." % (map_location,))
            jt.flags.use_cuda = 1
        if name == "gpu":
            target = "cuda" + str(target)[3:]
        destination = g.device(target)
        from ..frontend import tensor_frontend
        with tensor_frontend(g.Var):
            if destination.index is not None:
                with jt.flag_scope(device_id=destination.index):
                    moved = _make_cuda_resident(obj, force=True,
                                                inplace=isinstance(obj, g.nn.Parameter))
                    moved = _move_to_cuda_index(moved, destination)
            else:
                moved = _make_cuda_resident(obj, force=True,
                                            inplace=isinstance(obj, g.nn.Parameter))
            res = _preserve_parameter(obj, moved, g)
        _object_memo[id(obj)] = res
        return res
    raise RuntimeError(
        "don't know how to restore data location of torch.storage.UntypedStorage "
        f"(tagged with {target})"
    )


def _is_zip(f):
    if hasattr(f, "read"):
        pos = f.tell()
        head = f.read(2)
        f.seek(pos)
        return head[:2] == b"PK"
    with open(f, "rb") as fh:
        return fh.read(2)[:2] == b"PK"


def _is_legacy_torch_pickle(path_or_file):
    # Detect the pre-zip magic by content for every supported input form.
    try:
        if hasattr(path_or_file, "read"):
            fh = path_or_file
            pos = fh.tell()
            magic = _portable_pickle_load(fh, weights_only=True)
            fh.seek(pos)
        else:
            with open(path_or_file, "rb") as fh:
                magic = _portable_pickle_load(fh, weights_only=True)
    except (_pickle.UnpicklingError,) + EXPECTED as exc:
        swallowed("torch/serialization.py _is_legacy_torch_pickle", exc)
        return False
    return magic == 0x1950a86a20f9469cfc6c


def load(f, map_location=None, pickle_module=None, *, weights_only=None,
         mmap=None, **pickle_load_args):
    # The restricted unpickler accepts only encoding. Validate before choosing
    # a reader so legacy and native fallbacks cannot swallow misspelled options.
    g = get_install_context(jt).target_namespace
    if weights_only is None:
        weights_only = True
    weights_only = bool(weights_only)
    for key in pickle_load_args:
        if key == "encoding":
            continue
        if weights_only:
            raise TypeError(f"Unpickler.__init__() got an unexpected keyword argument {key!r}")
        if key not in ("errors", "fix_imports", "buffers"):
            raise TypeError(f"{key!r} is an invalid keyword argument for Unpickler()")
    path = None
    if not hasattr(f, "read"):
        path = _os_pickle.fspath(f)
        native_load = get_install_context(g).state["core_native_api"]["load"]
        if native_load is not None and path.startswith(("jittorhub://", "http://", "https://")):
            if weights_only:
                raise _pickle.UnpicklingError(
                    "weights_only=True cannot use the native URL loader; load a local "
                    "supported checkpoint or explicitly choose weights_only=False for trusted input")
            from ..frontend import tensor_frontend
            with tensor_frontend(g.Var, device="cpu"):
                loaded_url = native_load(path)
            return _apply_map_location(loaded_url, map_location)
    _zip = False
    try:
        _zip = _is_zip(f)
    except EXPECTED as exc:
        swallowed("torch/serialization.py load: _zip = _is_zip(f)", exc)
        _zip = False
    if _zip:
        source_devices = {}
        view_specs = {}
        # Share storage moves across sparse components and the final object.
        # Each traversal needs its own id memo because temporary component
        # tuples can be released and their tensor ids reused during unpickling.
        restore = partial(_apply_map_location, map_location=map_location,
                          source_devices=source_devices, _view_specs=view_specs,
                          _moved_storages={})
        loaded = _load_torch_pt(f, weights_only=weights_only, source_devices=source_devices,
                                map_location=map_location, view_specs=view_specs,
                                restore_location=restore, pickle_load_args=pickle_load_args)
        return restore(loaded)
    legacy_source = f if hasattr(f, "read") else path
    if legacy_source is not None and _is_legacy_torch_pickle(legacy_source):
        from jittor.serialization.load_pytorch import load_pytorch as _load_pytorch
        from ..frontend import tensor_frontend
        with tensor_frontend(g.Var, device="cpu"):
            if path is not None:
                loaded = _load_pytorch(path, weights_only=weights_only)
            else:
                import tempfile as _tempfile
                pos = f.tell()
                f.seek(0)
                with _tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
                    tmp.write(f.read())
                    tmp.flush()
                    loaded = _load_pytorch(tmp.name, weights_only=weights_only)
                f.seek(pos)
        return _apply_map_location(loaded, map_location)
    try:
        if hasattr(f, "read"):
            obj = _portable_pickle_load(f, weights_only, **pickle_load_args)
        else:
            with open(f, "rb") as fh:
                obj = _portable_pickle_load(fh, weights_only, **pickle_load_args)
    except _pickle.UnpicklingError:
        raise
    except EXPECTED as exc:
        swallowed("torch/serialization.py load: if hasattr(f, 'read'):", exc)
        native_load = get_install_context(g).state["core_native_api"]["load"]
        if (not weights_only and native_load is not None and path is not None
                and path.lower().endswith(".pkl")):
            from ..frontend import tensor_frontend
            with tensor_frontend(g.Var, device="cpu"):
                loaded_native = native_load(path)
            return _apply_map_location(loaded_native, map_location)
        raise
    source_devices = {}
    view_specs = {}
    restored = _from_portable(obj, source_devices, _view_specs=view_specs)
    return _apply_map_location(
        restored, map_location, source_devices=source_devices, _view_specs=view_specs)
