"""Public Torch save/load and portable tensor payload conversion."""
import os as _os_pickle
import pickle as _pickle
from collections import OrderedDict as _OrderedDict
from functools import partial
from threading import Event as _Event
import numpy as np
import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from ..context import get_install_context
from ..types import _make_cpu_resident, _make_cuda_resident, _move_to_cuda_index
from ...diagnostics import EXPECTED, swallowed
from .functional_refs import PortablePickler, _functional_name
from .security import _portable_pickle_load
from .torch_archive import _load_parameter, _load_torch_pt, _meta_tensor
from ..wrapper_subclass import is_wrapper_subclass

_VAR_TAG = "__jt_var__"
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
    if _functional_name(obj) is not None:
        return obj
    # Drop non-picklable callables (e.g. an LR scheduler's local lr_lambda
    # closure in an extra/scheduler state_dict). torch's LambdaLR.state_dict
    # does the same -- the lambda is rebuilt on load, not restored.
    import types as _t
    if isinstance(obj, (_t.FunctionType, _t.LambdaType, _t.MethodType, _t.BuiltinFunctionType)):
        return None
    if isinstance(obj, dict):
        cls = _OrderedDict if isinstance(obj, _OrderedDict) else dict
        out = cls((k, _to_portable(v, snapshots, shared_storages, _obj_memo, _tensor_groups)) for k, v in obj.items())
        if isinstance(out, _OrderedDict) and hasattr(obj, "_metadata"):
            out._metadata = _to_portable(obj._metadata, snapshots, shared_storages, _obj_memo, _tensor_groups)
        return out
    if isinstance(obj, (list, tuple)):
        items = [_to_portable(v, snapshots, shared_storages, _obj_memo, _tensor_groups) for v in obj]
        # Coerce list/tuple SUBCLASSES (e.g. the shim's local _ParamList in
        # an optimizer state_dict) to plain list/tuple -- local classes are
        # not picklable. Preserve namedtuples.
        if isinstance(obj, tuple):
            if hasattr(obj, "_fields"):
                try:
                    return type(obj)(*items)
                except EXPECTED as exc:
                    swallowed("torch/serialization.py _to_portable: return type(obj)(*items)", exc)
                    return tuple(items)
            return tuple(items)
        return list(items)
    return obj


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
                    base = g.tensor(st["data"], dtype=st.get("dtype"),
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
            value = g.tensor(obj["data"], dtype=obj.get("dtype"),
                             device="cpu",
                             requires_grad=bool(obj.get("requires_grad", False)))
            if obj.get("parameter", False):
                value = g.nn.Parameter(value, requires_grad=value.requires_grad)
            source_devices[id(value)] = obj.get("device", "cpu")
            _obj_memo[oid] = value
            return value
        cls = _OrderedDict if isinstance(obj, _OrderedDict) else dict
        out = cls((k, _from_portable(v, source_devices, _storage_memo, _view_specs, _obj_memo)) for k, v in obj.items())
        if isinstance(out, _OrderedDict) and hasattr(obj, "_metadata"):
            out._metadata = _from_portable(obj._metadata, source_devices, _storage_memo, _view_specs, _obj_memo)
        return out
    if isinstance(obj, (list, tuple)):
        t = type(obj)
        values = [_from_portable(v, source_devices, _storage_memo, _view_specs, _obj_memo) for v in obj]
        return t(*values) if hasattr(obj, "_fields") else t(values)
    return obj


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
        if is_wrapper_subclass(value):
            inner, ctx, _ = _wrapper_inner_dict(value)
            for item in inner.values():
                self.collect(item)
            self.collect(ctx)
        elif isinstance(value, jt.Var):
            self.tensors.append(value)
            self.roots[id(value)] = _storage_root(value)
        elif isinstance(value, dict):
            for item in value.values():
                self.collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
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
    shared_groups = {gk for gk, members in group_members.items() if len(members) > 1} | view_groups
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
        if tensor_groups[id(v)] not in shared_groups:
            fetch_keys.append(("tensor", id(v)))
            fetch_vars.append(v)
    values = {}
    shared_storages = {}
    arrays = _fetch_arrays(fetch_vars)
    for (kind, key), array in zip(fetch_keys, arrays):
        copied = np.array(array, copy=True)
        if kind == "storage":
            dt_name, dev_name = storage_meta[key]
            shared_storages[key] = {"data": copied, "dtype": dt_name, "device": dev_name}
        else:
            values[key] = copied
    return values, shared_storages, tensor_groups


def save(obj, f, pickle_module=_pickle, pickle_protocol=None, *a, **k):
    # The third positional argument is pickle_module, the fourth is the protocol.
    snapshots, shared_storages, tensor_groups = _snapshot_storages(obj)
    portable = _to_portable(obj, snapshots, shared_storages, _tensor_groups=tensor_groups)
    if hasattr(f, "write"):
        PortablePickler(f, protocol=pickle_protocol).dump(portable)
        return
    with open(f, "wb") as fh:
        PortablePickler(fh, protocol=pickle_protocol).dump(portable)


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
    if isinstance(obj, dict):
        cls = _OrderedDict if isinstance(obj, _OrderedDict) else dict
        out = cls(
            (k, _apply_map_location(v, map_location, _depth + 1, source_devices,
                                    _view_specs, _moved_storages, _object_memo))
            for k, v in obj.items()
        )
        if isinstance(out, _OrderedDict) and hasattr(obj, "_metadata"):
            out._metadata = _apply_map_location(
                obj._metadata, map_location, _depth + 1, source_devices,
                _view_specs, _moved_storages, _object_memo,
            )
        return out
    if isinstance(obj, (list, tuple)):
        built = [_apply_map_location(v, map_location, _depth + 1, source_devices,
                                     _view_specs, _moved_storages, _object_memo) for v in obj]
        if isinstance(obj, tuple):
            if hasattr(obj, "_fields"):
                return type(obj)(*built)
            return tuple(built) if type(obj) is tuple else type(obj)(built)
        return type(obj)(built) if type(obj) is not list else built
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
    # Storage-less meta tensors have no location to remap. Storage-backed
    # tensors requested on meta were already constructed there by the reader.
    if not isinstance(obj, jt.Var) or getattr(obj, "_is_meta", False):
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


def _is_legacy_torch_pickle(path):
    # PyTorch's pre-zip serialization starts with three pickles:
    # MAGIC_NUMBER, PROTOCOL_VERSION and sys_info, then uses persistent
    # storage records. Plain torch-shim checkpoints are regular pickles and
    # must continue down the portable-pickle path.
    try:
        with open(path, "rb") as fh:
            magic = _portable_pickle_load(fh, weights_only=True)
    except (_pickle.UnpicklingError,) + EXPECTED as exc:
        swallowed("torch/serialization.py _is_legacy_torch_pickle: with open(path, 'rb') as fh:", exc)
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
            return _apply_map_location(native_load(path), map_location)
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
    if path is not None and path.lower().endswith((".pth", ".pt", ".bin")) and _is_legacy_torch_pickle(path):
        if weights_only:
            raise _pickle.UnpicklingError(
                "weights_only=True cannot safely load the legacy Torch format: the native "
                "reader has no restricted-Unpickler interface; use weights_only=False only "
                "for a trusted checkpoint")
        from jittor.serialization.load_pytorch import load_pytorch as _load_pytorch
        return _apply_map_location(_load_pytorch(path), map_location)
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
            return _apply_map_location(native_load(path), map_location)
        raise
    source_devices = {}
    view_specs = {}
    restored = _from_portable(obj, source_devices, _view_specs=view_specs)
    return _apply_map_location(
        restored, map_location, source_devices=source_devices, _view_specs=view_specs)
