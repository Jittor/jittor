"""Public Torch save/load and portable tensor payload conversion."""
import os as _os_pickle
import pickle as _pickle
from collections import OrderedDict as _OrderedDict
from threading import Event as _Event
import numpy as np
import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from ..context import get_install_context
from ..types import _make_cpu_resident, _make_cuda_resident, _move_to_cuda_index
from ...diagnostics import EXPECTED, swallowed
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


def _storage_root(tensor):
    cur = tensor
    seen = set()
    while isinstance(cur, jt.Var):
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        base_fn = getattr(cur, "_view_base_object", None)
        base = base_fn() if callable(base_fn) else None
        if base is None or base is cur:
            break
        cur = base
    return cur


def _to_portable(obj, snapshots, shared_storages=None):
    g = get_install_context(jt).target_namespace
    if shared_storages is None:
        shared_storages = {}
    # Tensor.shape is backed by jittor_core.NanoVector. PyTorch exposes the
    # equivalent value as the picklable torch.Size tuple subclass.
    if (type(obj).__name__ == "NanoVector"
            and type(obj).__module__ == "jittor_core"):
        return g.Size(tuple(int(value) for value in obj))
    if is_wrapper_subclass(obj):
        inner, ctx, has_flatten = _wrapper_inner_dict(obj)
        meta = obj._torch_wrapper_meta
        return {
            _WRAPPER_TAG: True,
            "cls": type(obj),
            "has_flatten": has_flatten,
            "inner": {k: _to_portable(v, snapshots, shared_storages) for k, v in inner.items()},
            "ctx": _to_portable(ctx, snapshots, shared_storages),
            "outer_size": tuple(int(d) for d in obj.shape),
            "outer_stride": tuple(int(s) for s in obj.stride()),
            "dtype": _jittor_dtype_name(meta.dtype),
            "parameter": bool(getattr(obj, "_is_param", False)),
            "requires_grad": bool(obj.requires_grad),
            "device": str(getattr(obj, "device", "cpu")),
        }
    if isinstance(obj, jt.Var):
        # Batched fetch supplies a host copy without moving live tensors.
        # Persist the native name, not the frontend object's torch-prefixed
        # display string or an importable Python dtype class reference.
        root = _storage_root(obj)
        root_id = id(root)
        if root_id in shared_storages:
            return {
                _VAR_TAG: True,
                "storage": shared_storages[root_id],
                "shape": tuple(int(d) for d in obj.shape),
                "stride": tuple(int(s) for s in obj.stride()),
                "storage_offset": int(obj.storage_offset()),
                "dtype": _jittor_dtype_name(obj.dtype),
                "requires_grad": bool(obj.requires_grad),
                "parameter": isinstance(obj, g.nn.Parameter),
                "device": str(getattr(obj, "device", "cpu")),
            }
        return {_VAR_TAG: True, "data": snapshots[id(obj)],
                "dtype": _jittor_dtype_name(obj.dtype),
                "requires_grad": bool(obj.requires_grad),
                "parameter": isinstance(obj, g.nn.Parameter),
                "device": str(getattr(obj, "device", "cpu"))}
    # Drop non-picklable callables (e.g. an LR scheduler's local lr_lambda
    # closure in an extra/scheduler state_dict). torch's LambdaLR.state_dict
    # does the same -- the lambda is rebuilt on load, not restored.
    import types as _t
    if isinstance(obj, (_t.FunctionType, _t.LambdaType, _t.MethodType, _t.BuiltinFunctionType)):
        return None
    if isinstance(obj, dict):
        cls = _OrderedDict if isinstance(obj, _OrderedDict) else dict
        out = cls((k, _to_portable(v, snapshots, shared_storages)) for k, v in obj.items())
        if isinstance(out, _OrderedDict) and hasattr(obj, "_metadata"):
            out._metadata = _to_portable(obj._metadata, snapshots, shared_storages)
        return out
    if isinstance(obj, (list, tuple)):
        items = [_to_portable(v, snapshots, shared_storages) for v in obj]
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


def _from_portable(obj, source_devices, _storage_memo=None, _view_specs=None):
    g = get_install_context(jt).target_namespace
    if _storage_memo is None:
        _storage_memo = {}
    if _view_specs is None:
        _view_specs = {}
    if isinstance(obj, dict):
        if obj.get(_WRAPPER_TAG):
            cls = obj["cls"]
            inner = {k: _from_portable(v, source_devices, _storage_memo, _view_specs) for k, v in obj["inner"].items()}
            ctx = _from_portable(obj.get("ctx"), source_devices, _storage_memo, _view_specs)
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
            return value
        if obj.get(_VAR_TAG):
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
                value = base.as_strided(shape, stride, offset)
                if is_param:
                    value = g.nn.Parameter(value, requires_grad=req_grad)
                elif req_grad:
                    value.start_grad()
                source_devices[id(value)] = obj.get("device", "cpu")
                _view_specs[id(value)] = (sid, base, shape, stride, offset, req_grad, is_param)
                return value
            # from_numpy preserves wide dtypes (float64/int64); jt.array narrows
            # them to float32/int32 -> torch.save/load silently downcast checkpoints.
            value = g.tensor(obj["data"], dtype=obj.get("dtype"),
                             device="cpu",
                             requires_grad=bool(obj.get("requires_grad", False)))
            if obj.get("parameter", False):
                value = g.nn.Parameter(value, requires_grad=value.requires_grad)
            source_devices[id(value)] = obj.get("device", "cpu")
            return value
        cls = _OrderedDict if isinstance(obj, _OrderedDict) else dict
        out = cls((k, _from_portable(v, source_devices, _storage_memo, _view_specs)) for k, v in obj.items())
        if isinstance(out, _OrderedDict) and hasattr(obj, "_metadata"):
            out._metadata = _from_portable(obj._metadata, source_devices, _storage_memo, _view_specs)
        return out
    if isinstance(obj, (list, tuple)):
        t = type(obj)
        values = [_from_portable(v, source_devices, _storage_memo, _view_specs) for v in obj]
        return t(*values) if hasattr(obj, "_fields") else t(values)
    return obj


class _TensorSnapshots:
    def __init__(self):
        self.tensors = []
        self.seen = set()
        self.values = {}
        self.root_refs = {}
        self.roots = {}

    def collect(self, value):
        if isinstance(value, jt.Var) and not is_wrapper_subclass(value):
            root = _storage_root(value)
            rid = id(root)
            self.root_refs[rid] = self.root_refs.get(rid, 0) + 1
            self.roots[rid] = root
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
        elif isinstance(value, dict):
            for item in value.values():
                self.collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self.collect(item)

    def shared_root_ids(self):
        return {rid for rid, count in self.root_refs.items() if count > 1}

    def capture(self, *arrays):
        self.values.update((id(value), np.array(array, copy=True))
                           for value, array in zip(self.tensors, arrays))


def _snapshot_tensors(obj):
    """Host values for codecs without changing source tensor residency."""
    snapshot = _TensorSnapshots()
    snapshot.collect(obj)
    shared_ids = snapshot.shared_root_ids()
    for rid in shared_ids:
        root = snapshot.roots[rid]
        if rid not in snapshot.seen:
            snapshot.seen.add(rid)
            snapshot.tensors.append(root)
    if snapshot.tensors:
        # Saving an object must not execute unrelated live graphs. Materialize
        # only its tensors before submitting the host copies; a global sync
        # would also retry unrelated failed providers, even for metadata saves.
        #
        # `contiguous()` forwards a contiguous tensor unchanged and gives a
        # non-contiguous one a copy this sync runs. Without it the fetch
        # binding substitutes a *lazy* contiguous copy for a non-contiguous
        # operand, and `submit_pending_fetches` only runs a fetch whose
        # operands are already materialized -- a transposed view stayed queued
        # until some later `sync_all`, leaving its capture slot empty.
        operands = [tensor.contiguous() for tensor in snapshot.tensors]
        jt.sync(operands, device_sync=False, weak_sync=False)
        # Fetch copies to host without moving the source sharing group.
        callback_done = _Event()
        captured_arrays = None

        def capture(*arrays):
            nonlocal captured_arrays
            # The native ArrayArgs converter creates owning NumPy arrays.
            # Keep them alive here; do fallible snapshot processing in the
            # calling thread so callback errors cannot poison a fetch node.
            captured_arrays = arrays
            callback_done.set()

        # Keep the fetch output as a sync root: an empty sync can return
        # before this fetch runs, even after its operands are materialized.
        from jittor._core.var import core as _core
        fetch_op = _core.ops.fetch(operands, capture)
        _core.submit_pending_fetches()
        # This root also waits for Copy0 when fetching another GPU's tensors.
        jt.sync([fetch_op], device_sync=True, weak_sync=False)
        # Device synchronization can finish before the Python callback has
        # published its host arrays.
        callback_done.wait()
        snapshot.capture(*captured_arrays)
    if len(snapshot.values) != len(snapshot.tensors):
        raise RuntimeError("checkpoint tensor fetch did not complete")
    shared_storages = {}
    for rid in shared_ids:
        root = snapshot.roots[rid]
        shared_storages[rid] = {
            "data": snapshot.values[rid],
            "dtype": _jittor_dtype_name(root.dtype),
            "device": str(getattr(root, "device", "cpu")),
        }
    return snapshot.values, shared_storages


def save(obj, f, *a, **k):
    snapshots, shared_storages = _snapshot_tensors(obj)
    portable = _to_portable(obj, snapshots, shared_storages)
    if hasattr(f, "write"):
        _pickle.dump(portable, f)
        return
    with open(f, "wb") as fh:
        _pickle.dump(portable, fh)


def _preserve_parameter(obj, moved, g):
    if moved is not obj and isinstance(obj, g.nn.Parameter):
        on_cpu = moved.placement_backend == 0 if moved.placement_backend >= 0 else moved.location() == "cpu"
        obj.assign(moved.detach())
        if on_cpu:
            return _make_cpu_resident(obj, inplace=True)
        return obj
    return moved


def _apply_map_location(obj, map_location, _depth=0, source_devices=None,
                        _view_specs=None, _moved_storages=None):
    """Move every loaded Var to the requested device.

    `map_location` was documented as "(ignored)": a checkpoint saved from
    CUDA loaded onto whatever device happened to be current, so
    `torch.load(p, map_location="cpu")` -- the standard way to read a GPU
    checkpoint on a CPU-only box -- did nothing.
    """
    g = get_install_context(jt).target_namespace
    if _moved_storages is None:
        _moved_storages = {}
    if map_location is None and not source_devices:
        return obj
    if isinstance(obj, dict):
        cls = _OrderedDict if isinstance(obj, _OrderedDict) else dict
        out = cls(
            (k, _apply_map_location(v, map_location, _depth + 1, source_devices,
                                    _view_specs, _moved_storages))
            for k, v in obj.items()
        )
        if isinstance(out, _OrderedDict) and hasattr(obj, "_metadata"):
            out._metadata = _apply_map_location(
                obj._metadata, map_location, _depth + 1, source_devices,
                _view_specs, _moved_storages,
            )
        return out
    if isinstance(obj, (list, tuple)):
        built = [_apply_map_location(v, map_location, _depth + 1, source_devices,
                                     _view_specs, _moved_storages) for v in obj]
        if isinstance(obj, tuple):
            if hasattr(obj, "_fields"):
                return type(obj)(*built)
            return tuple(built) if type(obj) is tuple else type(obj)(built)
        return type(obj)(built) if type(obj) is not list else built
    if is_wrapper_subclass(obj):
        source = (source_devices or {}).get(id(obj), "cpu")
        target = map_location if map_location is not None else source
        if callable(target) and not isinstance(target, (str, dict)):
            moved = target(obj, source)
            if isinstance(moved, jt.Var):
                return moved
            target = source
        if isinstance(target, dict):
            target = target.get(source, source)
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
        if name in ("cpu", "cuda", "npu", "meta"):
            target_device = g.device(target)
            if getattr(obj, "device", None) == target_device:
                return obj
            is_param = bool(getattr(obj, "_is_param", False))
            req_grad = bool(obj.requires_grad)
            moved = obj.to(device=target_device)
            if is_param and not getattr(moved, "_is_param", False):
                moved = g.nn.Parameter(moved, requires_grad=req_grad)
            return moved
        return obj
    if not isinstance(obj, jt.Var):
        return obj
    if _view_specs and id(obj) in _view_specs:
        sid, base, shape, stride, offset, req_grad, is_param = _view_specs[id(obj)]
        source = (source_devices or {}).get(id(obj), "cpu")
        target = map_location if map_location is not None else source
        if isinstance(target, dict):
            target = target.get(source, source)
        cache_key = (sid, str(target) if not callable(target) else id(target))
        moved_base = _moved_storages.get(cache_key)
        if moved_base is None:
            moved_base = _apply_map_location(
                base, map_location, _depth + 1, source_devices, None, _moved_storages)
            _moved_storages[cache_key] = moved_base
        view = moved_base.as_strided(shape, stride, offset)
        if is_param:
            return g.nn.Parameter(view, requires_grad=req_grad)
        if req_grad:
            view.start_grad()
        return view
    source = (source_devices or {}).get(id(obj), "cpu")
    target = map_location if map_location is not None else source
    if callable(target) and not isinstance(target, (str, dict)):
        moved = target(obj, source)
        if isinstance(moved, jt.Var):
            return _preserve_parameter(obj, moved, g)
        target = source
    if isinstance(target, dict):
        target = target.get(source, source)
    name = getattr(target, "type", None) or str(target)
    name = str(name).split(":")[0]
    if name == "cpu":
        from ..frontend import tensor_frontend
        with tensor_frontend(g.Var):
            return _preserve_parameter(obj, _make_cpu_resident(
                obj, inplace=isinstance(obj, g.nn.Parameter)), g)
    if name == "meta":
        if obj.is_meta:
            return obj
        moved = _meta_tensor(tuple(obj.shape), obj.dtype, obj.stride(),
                             obj.storage_offset(), obj.requires_grad)
        return _load_parameter(moved, obj.requires_grad) if isinstance(obj, g.nn.Parameter) else moved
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
            return _preserve_parameter(obj, moved, g)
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
            return _preserve_parameter(obj, moved, g)
    from ...stub_policy import unimplemented
    return unimplemented(
        "torch.load(map_location=%r)" % (name,),
        "leave the tensors on whichever device happens to be current "
        "instead of the requested one",
        "Supported map_location targets include 'cpu', 'cuda' and 'meta'.",
        stub_result=obj)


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
         mmap=None, **k):
    # torch >= 2.6 (this shim reports 2.11) defaults weights_only=True.
    # Both this and map_location used to be accepted and ignored.
    g = get_install_context(jt).target_namespace
    if weights_only is None:
        weights_only = True
    weights_only = bool(weights_only)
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
        return _apply_map_location(
            _load_torch_pt(f, weights_only=weights_only, source_devices=source_devices,
                           map_location=map_location, view_specs=view_specs),
            map_location, source_devices=source_devices, _view_specs=view_specs)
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
            obj = _portable_pickle_load(f, weights_only)
        else:
            with open(f, "rb") as fh:
                obj = _portable_pickle_load(fh, weights_only)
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
