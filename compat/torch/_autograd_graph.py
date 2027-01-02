"""Autograd graph Node contract (#19374) and saved_tensors_hooks (#19372)."""

import abc
from collections import OrderedDict
from contextvars import ContextVar
import itertools
import re
import threading
import weakref

import jittor as jt
from jittor._core.hooks import _RemovableHandle, _backward_grad_mode
from .tensor_state import get_tensor_state


class RemovableHandle(_RemovableHandle):
    """Public ``RemovableHandle`` class matching PyTorch's hook handle name."""


class Node(abc.ABC):
    """Abstract base class for autograd backward graph nodes."""

    @property
    @abc.abstractmethod
    def _input_metadata(self):
        raise NotImplementedError

    @abc.abstractmethod
    def _register_hook_dict(self, tensor):
        raise NotImplementedError

    @abc.abstractmethod
    def _sequence_nr(self):
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def metadata(self):
        raise NotImplementedError

    @abc.abstractmethod
    def name(self):
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def next_functions(self):
        raise NotImplementedError

    @abc.abstractmethod
    def register_hook(self, fn):
        raise NotImplementedError

    @abc.abstractmethod
    def register_prehook(self, fn):
        raise NotImplementedError


_SEQ_COUNTER = itertools.count()
_HOOK_ID_COUNTER = itertools.count()
_NODE_SUBCLASSES = {}
_LIVE_NODES = weakref.WeakValueDictionary()
_NODE_PREHOOKS = {}
_NODE_POSTHOOKS = {}
_unrestricted_backward = ContextVar("unrestricted_backward", default=False)
_CPP_CALLBACKS_INSTALLED = False
_POST_ACCUM_INSTALLER = None


def _set_post_accumulate_installer(fn):
    global _POST_ACCUM_INSTALLER
    _POST_ACCUM_INSTALLER = fn


_RAW_OP_NAME_MAP = {
    "binary.multiply": "MulBackward0",
    "fast_silu.multiply": "MulBackward0",
    "binary.add": "AddBackward0",
    "binary.subtract": "SubBackward0",
    "binary.divide": "DivBackward0",
    "binary.pow": "PowBackward0",
    "binary.pow_tensor": "PowBackward1",
    "binary.maximum": "MaximumBackward0",
    "binary.minimum": "MinimumBackward0",
    "binary.atan2": "Atan2Backward0",
    "unary.sin": "SinBackward0",
    "unary.cos": "CosBackward0",
    "unary.tan": "TanBackward0",
    "unary.asin": "AsinBackward0",
    "unary.acos": "AcosBackward0",
    "unary.atan": "AtanBackward0",
    "unary.sinh": "SinhBackward0",
    "unary.cosh": "CoshBackward0",
    "unary.tanh": "TanhBackward0",
    "unary.exp": "ExpBackward0",
    "unary.log": "LogBackward0",
    "unary.log1p": "Log1pBackward0",
    "unary.sqrt": "SqrtBackward0",
    "unary.rsqrt": "RsqrtBackward0",
    "unary.sigmoid": "SigmoidBackward0",
    "unary.relu": "ReluBackward0",
    "unary.abs": "AbsBackward0",
    "unary.negative": "NegBackward0",
    "unary.conj": "ConjPhysicalBackward0",
    "unary.real": "SelectBackward0",
    "unary.imag": "SelectBackward0",
    "unary.cast": "ToCopyBackward0",
    "unary.erf": "ErfBackward0",
    "unary.floor": "FloorBackward0",
    "unary.ceil": "CeilBackward0",
    "unary.round": "RoundBackward0",
    "unary.sign": "SignBackward0",
    "unary.trunc": "TruncBackward0",
    "clamp_scalar": "ClampBackward1",
    "clamp_min_scalar": "ClampMinBackward0",
    "clamp_max_scalar": "ClampMaxBackward0",
    "reduce.add": "SumBackward0",
    "reduce.mean": "MeanBackward0",
    "reduce.multiply": "ProdBackward0",
    "reduce.maximum": "AmaxBackward0",
    "reduce.minimum": "AminBackward0",
    "blas_matmul": "MmBackward0",
    "cublas_matmul": "MmBackward0",
    "matmul": "MmBackward0",
    "bmm": "BmmBackward0",
    "blas_batched_matmul": "BmmBackward0",
    "cublas_batched_matmul": "BmmBackward0",
    "broadcast_to": "ExpandBackward0",
    "reshape": "ViewBackward0",
    "transpose": "PermuteBackward0",
    "getitem": "SliceBackward0",
    "setitem": "CopySlices",
    "clone": "CloneBackward0",
    "concat": "CatBackward0",
    "where": "WhereBackward0",
    "ternary": "WhereBackward0",
    "ReleasedBackward0": "ReleasedBackward0",
}

_INTERNAL_FN_NAME_MAP = {
    "_TorchReLU": "ReluBackward0",
    "Relu": "ReluBackward0",
    "_ScalarCube": "PowBackward0",
    "_Frac": "FracBackward0",
    "_FracInplace": "FracBackward0",
    "_Sign": "SignBackward0",
    "_Trunc": "TruncBackward0",
    "_RoundDecimals": "RoundBackward1",
    "_I0Fn": "I0Backward0",
    "_ErfcFn": "ErfcBackward0",
    "Logit": "LogitBackward0",
    "_ClampScalar": "ClampBackward1", "_ClampScalarInplace": "ClampBackward1",
    "_ClampMinScalar": "ClampMinBackward0", "_ClampMinScalarInplace": "ClampMinBackward0",
    "_ClampMaxScalar": "ClampMaxBackward0", "_ClampMaxScalarInplace": "ClampMaxBackward0",
    "_ClampTensor": "ClampBackward0", "_ClampTensorInplace": "ClampBackward0",
    "_ClampMinTensor": "ClampMinBackward1", "_ClampMinTensorInplace": "ClampMinBackward1",
    "_ClampMaxTensor": "ClampMaxBackward1", "_ClampMaxTensorInplace": "ClampMaxBackward1",
}


def _torch_grad_fn_name(raw_name):
    if not raw_name:
        return "NodeBackward0"
    mapped = _RAW_OP_NAME_MAP.get(raw_name)
    if mapped is not None:
        return mapped
    if raw_name.startswith("fn:"):
        cls_name = raw_name[3:]
        special = _INTERNAL_FN_NAME_MAP.get(cls_name)
        if special is not None:
            return special
        return f"{cls_name}Backward"
    base = raw_name.split(".")[-1]
    if base.endswith("_cat_n") or base == "cat":
        return "CatBackward0"
    parts = [p.capitalize() for p in base.split("_") if p]
    stem = "".join(parts) or "Node"
    return stem if stem.endswith(("Backward", "Backward0")) else f"{stem}Backward0"


def _has_node_hook_cpp(node_id, forward_inputs=False):
    nid = int(node_id)
    if forward_inputs:
        return _unrestricted_backward.get() and bool(_NODE_POSTHOOKS.get(nid))
    return bool(_NODE_PREHOOKS.get(nid) or _NODE_POSTHOOKS.get(nid))


def _run_node_prehooks_cpp(node_id, grad_outputs):
    hooks = _NODE_PREHOOKS.get(int(node_id))
    if not hooks:
        return None
    cur = grad_outputs
    changed = False
    mode = _backward_grad_mode.get()
    scope = jt.enable_grad() if mode else jt.no_grad()
    with scope:
        for fn in list(hooks.values()):
            rep = fn(cur)
            if rep is not None:
                cur = rep if isinstance(rep, tuple) else (rep,)
                changed = True
    return cur if changed else None


def _run_node_posthooks_cpp(node_id, grad_inputs, grad_outputs):
    hooks = _NODE_POSTHOOKS.get(int(node_id))
    if not hooks:
        return None
    cur = grad_inputs
    changed = False
    mode = _backward_grad_mode.get()
    scope = jt.enable_grad() if mode else jt.no_grad()
    with scope:
        for fn in list(hooks.values()):
            rep = fn(cur, grad_outputs)
            if rep is not None:
                replacement = rep if isinstance(rep, tuple) else (rep,)
                if len(replacement) != len(cur):
                    raise RuntimeError("node hook must return a tuple matching grad_inputs length")
                # Validate each link in the chain, including slots cleared by
                # an earlier hook, before exposing the result to the next one.
                if any(old is None and new is not None for old, new in zip(cur, replacement)):
                    raise RuntimeError("can't replace a None gradient with a non-None value")
                cur = replacement
                changed = True
    return cur if changed else None


class _TorchGradNodeBase(Node):
    requires_grad = True

    def __init__(self, node_id, torch_name, next_fns=()):
        self.node_id = int(node_id)
        self._torch_name = str(torch_name)
        self._next_functions = tuple(next_fns)
        self._metadata = {}
        self._seq_nr = next(_SEQ_COUNTER)
        self._hook_dicts = []

    def name(self):
        return self._torch_name

    @property
    def next_functions(self):
        return self._next_functions

    @property
    def metadata(self):
        return self._metadata

    def _sequence_nr(self):
        return self._seq_nr

    @property
    def _input_metadata(self):
        return ()

    def _register_hook_dict(self, tensor):
        self._hook_dicts.append(weakref.ref(tensor))

    def register_hook(self, fn):
        if not callable(fn):
            raise TypeError("register_hook expects a callable")
        _ensure_cpp_callbacks()
        hid = next(_HOOK_ID_COUNTER)
        nid = self.node_id
        bucket = _NODE_POSTHOOKS.setdefault(nid, OrderedDict())
        bucket[hid] = fn
        jt.core._set_autograd_node_hooks_active(1)

        def _remove():
            b = _NODE_POSTHOOKS.get(nid)
            if b is not None and hid in b:
                del b[hid]
                if not b:
                    _NODE_POSTHOOKS.pop(nid, None)
                jt.core._set_autograd_node_hooks_active(-1)

        return RemovableHandle(_remove, hid)

    def register_prehook(self, fn):
        if not callable(fn):
            raise TypeError("register_prehook expects a callable")
        _ensure_cpp_callbacks()
        hid = next(_HOOK_ID_COUNTER)
        nid = self.node_id
        bucket = _NODE_PREHOOKS.setdefault(nid, OrderedDict())
        bucket[hid] = fn
        jt.core._set_autograd_node_hooks_active(1)

        def _remove():
            b = _NODE_PREHOOKS.get(nid)
            if b is not None and hid in b:
                del b[hid]
                if not b:
                    _NODE_PREHOOKS.pop(nid, None)
                jt.core._set_autograd_node_hooks_active(-1)

        return RemovableHandle(_remove, hid)

    def __repr__(self):
        return f"<{self._torch_name} object at 0x{id(self):x}>"

    def __eq__(self, other):
        return isinstance(other, _TorchGradNodeBase) and self.node_id == other.node_id

    def __hash__(self):
        return hash(self.node_id)


def _node_subclass(torch_name):
    cls = _NODE_SUBCLASSES.get(torch_name)
    if cls is None:
        cls = type(torch_name, (_TorchGradNodeBase,), {"__module__": "jittor.compat.torch.autograd"})
        _NODE_SUBCLASSES[torch_name] = cls
    return cls


class _SyntheticExpandBackward0(_TorchGradNodeBase):
    """Shape-preserving expand view node preserving DeepSpeed repr contract."""

    def __init__(self, source):
        super().__init__(-1000000 - next(_SEQ_COUNTER), "ExpandBackward0", ((get_grad_fn_or_grad_acc(source), 0),))
        self.source = source

    def __repr__(self):
        return "ExpandBackward0"


_SyntheticExpandBackward0.__name__ = "ExpandBackward0"
_SyntheticExpandBackward0.__qualname__ = "ExpandBackward0"


class AccumulateGrad(Node):
    """Leaf gradient accumulator node exposed via ``next_functions``."""

    requires_grad = True

    def __init__(self, variable):
        self.variable = variable
        self._metadata = {}
        self._seq_nr = next(_SEQ_COUNTER)
        self._prehooks = OrderedDict()

    def __repr__(self):
        return "AccumulateGrad"

    def name(self):
        return "torch::autograd::AccumulateGrad"

    @property
    def next_functions(self):
        return ()

    @property
    def metadata(self):
        return self._metadata

    def _sequence_nr(self):
        return self._seq_nr

    @property
    def _input_metadata(self):
        return ()

    def _register_hook_dict(self, tensor):
        return None

    def register_hook(self, hook):
        if not callable(hook):
            raise TypeError("gradient hook must be callable")
        if _POST_ACCUM_INSTALLER is None:
            raise RuntimeError("post-accumulate hook installer not initialized")
        variable = self.variable

        def fire(parameter):
            replacement = hook(parameter.grad)
            if replacement is not None:
                parameter.grad = replacement

        return _POST_ACCUM_INSTALLER(variable, fire)

    def register_prehook(self, fn):
        if not callable(fn):
            raise TypeError("register_prehook expects a callable")
        hid = next(_HOOK_ID_COUNTER)
        self._prehooks[hid] = fn
        return RemovableHandle(lambda: self._prehooks.pop(hid, None), hid)


def accumulate_grad_node(variable):
    state = getattr(variable, "__dict__", None)
    node = state.get("_torch_accumulate_grad_node") if state is not None else None
    if node is None:
        node = AccumulateGrad(variable)
        if state is not None:
            state["_torch_accumulate_grad_node"] = node
    return node


def _resolve_leaf_holder(py_cand, var_id):
    if isinstance(py_cand, jt.Var) and getattr(type(py_cand), "_frontend_backend", None) is not None:
        return py_cand
    reg = get_tensor_state(jt).leaf_params
    for _, leaf in reg.items():
        if isinstance(leaf, jt.Var) and int(leaf.id) == int(var_id):
            return leaf
    return py_cand


def _materialize_node_from_info(info):
    node_id, raw_name, raw_edges = info
    nid = int(node_id)
    cached = _LIVE_NODES.get(nid)
    if cached is not None:
        return cached
    next_fns = []
    for edge in raw_edges:
        if edge is None:
            next_fns.append((None, 0))
        elif edge[0] == "op":
            child_node = _materialize_node_from_info(edge[1])
            next_fns.append((child_node, int(edge[2])))
        else:
            leaf_tensor = _resolve_leaf_holder(edge[1], edge[2])
            next_fns.append((accumulate_grad_node(leaf_tensor), 0))
    tname = _torch_grad_fn_name(raw_name)
    cls = _node_subclass(tname)
    node = cls(nid, tname, tuple(next_fns))
    _LIVE_NODES[nid] = node
    return node


def attach_expand_grad_fn(source, result):
    if not isinstance(source, jt.Var) or not source.requires_grad:
        return result
    if int(result.grad_fn_node_id) != -1:
        return result
    state = getattr(result, "__dict__", None)
    if state is None:
        return result
    if state.get("_torch_synthetic_grad_fn") is None:
        state["_torch_synthetic_grad_fn"] = _SyntheticExpandBackward0(source)
    return result


def get_tensor_grad_fn(tensor):
    state = getattr(tensor, "__dict__", None)
    if state is not None:
        synthetic = state.get("_torch_synthetic_grad_fn")
        if synthetic is not None:
            return synthetic
    cur_nid = int(tensor.grad_fn_node_id)
    if cur_nid == -1:
        if state is not None:
            state.pop("_torch_cached_grad_fn", None)
        return None
    if state is not None:
        cached = state.get("_torch_cached_grad_fn")
        if cached is not None and cached.node_id == cur_nid:
            return cached
    existing = _LIVE_NODES.get(cur_nid)
    if existing is not None:
        if state is not None:
            state["_torch_cached_grad_fn"] = existing
        return existing
    info = jt.core._grad_fn_info(tensor)
    if info is None:
        return None
    if (info[1] == "fn:_DataAliasCopy"
            and state is not None
            and state.get("_torch_unwrap_alias_copy_id") == int(tensor.id)
            and len(info[2]) >= 2):
        src_edge = info[2][1]
        if src_edge is not None and src_edge[0] == "op":
            inner = src_edge[1]
            if inner[1] == "ReleasedBackward0":
                hint = state.get("_torch_released_grad_fn_name")
                if hint is not None and int(tensor.id) == hint[0]:
                    inner = (inner[0], hint[1], inner[2])
            info = inner
    if info[1] == "ReleasedBackward0" and state is not None:
        hint = state.get("_torch_released_grad_fn_name")
        if hint is not None and int(info[0]) == -2 - hint[0]:
            info = (info[0], hint[1], info[2])
    node = _materialize_node_from_info(info)
    if state is not None:
        state["_torch_cached_grad_fn"] = node
    return node


def get_grad_fn_or_grad_acc(tensor):
    if tensor.requires_grad and tensor.grad_fn is None:
        return accumulate_grad_node(tensor)
    node = tensor.grad_fn
    if node is None:
        raise AssertionError("Expected gradient function to be set")
    return node


# --- Saved Tensors Hooks (#19372) ---

_SAVED_HOOKS_TLS = threading.local()
_OP_PACKED_SAVES = {}


def _hooks_stack():
    stack = getattr(_SAVED_HOOKS_TLS, "stack", None)
    if stack is None:
        stack = _SAVED_HOOKS_TLS.stack = []
    return stack


def has_active_saved_tensors_hooks():
    return bool(getattr(_SAVED_HOOKS_TLS, "stack", None))


def _active_hook_pair():
    stack = getattr(_SAVED_HOOKS_TLS, "stack", None)
    if not stack:
        return None
    err_msg = getattr(_SAVED_HOOKS_TLS, "disabled_error_message", None)
    if err_msg is not None:
        raise RuntimeError(err_msg)
    return stack[-1]


def pack_single_tensor(tensor):
    pair = _active_hook_pair()
    if pair is None:
        return False, tensor
    pack_fn, unpack_fn = pair
    with jt.no_grad():
        packed = pack_fn(tensor)
    return True, (unpack_fn, packed)


def unpack_single_tensor(entry):
    unpack_fn, packed = entry
    with jt.no_grad():
        out = unpack_fn(packed)
    if not isinstance(out, jt.Var):
        raise TypeError(f"unpack_hook expected to return a Tensor, got {type(out).__name__}")
    return out


def pack_custom_saved(tensors):
    if not getattr(_SAVED_HOOKS_TLS, "stack", None):
        return None
    out = []
    for t in tensors:
        if isinstance(t, jt.Var):
            pack_fn, unpack_fn = _active_hook_pair()
            with jt.no_grad():
                packed = pack_fn(t)
            out.append((True, unpack_fn, packed))
        else:
            out.append((False, None, t))
    return tuple(out)


def unpack_custom_saved(entries):
    res = []
    for is_packed, unpack_fn, payload in entries:
        if is_packed:
            with jt.no_grad():
                val = unpack_fn(payload)
            if not isinstance(val, jt.Var):
                raise TypeError(f"unpack_hook expected to return a Tensor, got {type(val).__name__}")
            res.append(val)
        else:
            res.append(payload)
    return tuple(res)


def _cpp_pack_runner(op_id, kind, slot, tensor):
    pair = _active_hook_pair()
    if pair is None:
        return False
    pack_fn, unpack_fn = pair
    with jt.no_grad():
        packed = pack_fn(tensor)
    _OP_PACKED_SAVES.setdefault(int(op_id), {})[(str(kind), int(slot))] = (unpack_fn, packed)
    return True


def _cpp_unpack_runner(op_id, kind, slot):
    op_map = _OP_PACKED_SAVES.get(int(op_id))
    if not op_map:
        return None
    entry = op_map.get((str(kind), int(slot)))
    if entry is None:
        return None
    return unpack_single_tensor(entry)


def _cpp_cleanup_runner(op_id):
    _OP_PACKED_SAVES.pop(int(op_id), None)
    return None


def _ensure_cpp_callbacks():
    global _CPP_CALLBACKS_INSTALLED
    if not _CPP_CALLBACKS_INSTALLED:
        jt.core._set_saved_tensors_hook_callbacks(
            _cpp_pack_runner, _cpp_unpack_runner, _cpp_cleanup_runner
        )
        jt.core._set_autograd_node_hook_callbacks(
            _run_node_prehooks_cpp, _run_node_posthooks_cpp, _has_node_hook_cpp
        )
        _CPP_CALLBACKS_INSTALLED = True


_BAD_SAVED_HOOKS_ERR = (
    "_push_saved_tensors_default_hooks(): incompatible function arguments. "
    "The following argument types are supported:\n"
    "    1. (pack_hook: Callable, unpack_hook: Callable) -> None"
)


class saved_tensors_hooks:
    """Context manager installing a ``(pack_hook, unpack_hook)`` pair for saved tensors."""

    def __init__(self, pack_hook, unpack_hook):
        if not callable(pack_hook) or not callable(unpack_hook):
            raise TypeError(_BAD_SAVED_HOOKS_ERR)
        self.pack_hook = pack_hook
        self.unpack_hook = unpack_hook
        self._active = False

    def __enter__(self):
        if not callable(self.pack_hook) or not callable(self.unpack_hook):
            raise TypeError(_BAD_SAVED_HOOKS_ERR)
        err_msg = getattr(_SAVED_HOOKS_TLS, "disabled_error_message", None)
        if err_msg is not None:
            raise RuntimeError(err_msg)
        _ensure_cpp_callbacks()
        _hooks_stack().append((self.pack_hook, self.unpack_hook))
        jt.core._set_saved_tensors_hooks_active(1)
        self._active = True
        return None

    def __exit__(self, *args):
        if self._active:
            self._active = False
            stack = _hooks_stack()
            if stack:
                stack.pop()
            jt.core._set_saved_tensors_hooks_active(-1)
        return False


class disable_saved_tensors_hooks:
    """Context manager disabling saved_tensors_hooks within its scope."""

    def __init__(self, error_message):
        if not isinstance(error_message, str):
            raise TypeError("disable_saved_tensors_hooks expected a str error_message")
        self.error_message = error_message
        self._prev_message = None
        self._active = False

    def __enter__(self):
        self._prev_message = getattr(_SAVED_HOOKS_TLS, "disabled_error_message", None)
        _SAVED_HOOKS_TLS.disabled_error_message = self.error_message
        self._active = True
        return None

    def __exit__(self, *args):
        if self._active:
            self._active = False
            _SAVED_HOOKS_TLS.disabled_error_message = self._prev_message
        return False


class save_on_cpu(saved_tensors_hooks):
    """Context manager offloading tensors saved for backward onto CPU."""

    def __init__(self, pin_memory=False, device_type="cuda"):
        if not isinstance(pin_memory, bool):
            raise TypeError("save_on_cpu expected bool for pin_memory")
        if not isinstance(device_type, str):
            raise TypeError("save_on_cpu expected str for device_type")
        self.pin_memory = pin_memory
        self.device_type = device_type

        def _pack(tensor):
            dev = tensor.device
            if not pin_memory:
                return (dev, tensor.cpu())
            cpu_copy = tensor.detach().cpu()
            if getattr(dev, "type", None) == device_type and hasattr(cpu_copy, "pin_memory"):
                cpu_copy = cpu_copy.pin_memory()
            return (dev, cpu_copy)

        def _unpack(packed):
            orig_dev, data = packed
            return data.to(orig_dev, non_blocking=pin_memory) if pin_memory else data.to(orig_dev)

        super().__init__(_pack, _unpack)


_JITTOR_FILELINE_RE = re.compile(r"\s+\([^()\s]+:\d+\)\s*$")
_SAVED_VAR_ERR_RE = re.compile(r";\s*saved Var\s+(\d+)\s+read by\s+.*$")
_INPLACE_MUTATION_RECORDS = OrderedDict()
_INPLACE_MUTATION_LIMIT = 256
_INPLACE_HINT = (
    "Hint: enable anomaly detection to find the operation that failed to compute "
    "its gradient, with torch.autograd.set_detect_anomaly(True, check_nan=False)."
)
_TORCH_TENSOR_TYPE_NAMES = {
    "float32": "FloatTensor",
    "float64": "DoubleTensor",
    "float16": "HalfTensor",
    "int64": "LongTensor",
    "int32": "IntTensor",
    "int16": "ShortTensor",
    "int8": "CharTensor",
    "uint8": "ByteTensor",
    "bool": "BoolTensor",
    "complex64": "ComplexFloatTensor",
    "complex128": "ComplexDoubleTensor",
}


def strip_jittor_fileline(message):
    """Strip trailing ``(file.cc:line)`` diagnostics emitted by Jittor C++ checks."""
    return _JITTOR_FILELINE_RE.sub("", str(message)).strip()


def _torch_tensor_type_tag(dtype_name, device_type):
    if dtype_name == "bfloat16":
        return "CUDABFloat16Type" if device_type == "cuda" else "CPUBFloat16Type"
    suffix = _TORCH_TENSOR_TYPE_NAMES.get(dtype_name, "Tensor")
    prefix = "torch.cuda." if device_type == "cuda" else "torch."
    return f"{prefix}{suffix}"


def record_inplace_mutation(prev_var_id, tensor, expected_ver, grad_fn_name=None):
    """Record weak metadata for an in-place autograd write to format version errors."""
    from jittor._core.dtypes import dtype_name as _dtype_name
    dt = _dtype_name(tensor.dtype)
    dev = getattr(getattr(tensor, "device", None), "type", "cpu")
    type_tag = _torch_tensor_type_tag(dt, dev)
    shape = [int(d) for d in tensor.shape]
    gfn = getattr(tensor, "grad_fn", None)
    fn_name = gfn.name() if gfn is not None else (grad_fn_name or "Backward0")
    key = int(prev_var_id)
    _INPLACE_MUTATION_RECORDS[key] = (
        weakref.ref(tensor),
        int(expected_ver),
        type_tag,
        shape,
        fn_name,
    )
    _INPLACE_MUTATION_RECORDS.move_to_end(key)
    while len(_INPLACE_MUTATION_RECORDS) > _INPLACE_MUTATION_LIMIT:
        _INPLACE_MUTATION_RECORDS.popitem(last=False)


def format_inplace_version_error(exc_msg):
    """Normalize Jittor C++ saved-Var version mismatch errors to PyTorch phrasing."""
    clean = strip_jittor_fileline(exc_msg)
    match = _SAVED_VAR_ERR_RE.search(clean)
    if match is not None:
        rec = _INPLACE_MUTATION_RECORDS.get(int(match.group(1)))
        if rec is not None:
            ref, expected_ver, type_tag, shape, fn_name = rec
            target = ref()
            if target is not None:
                cur_ver = int(target._version)
                gfn = getattr(target, "grad_fn", None)
                if gfn is not None:
                    fn_name = gfn.name()
                shape = [int(d) for d in target.shape]
            else:
                cur_ver = expected_ver + 1
            return (
                "one of the variables needed for gradient computation has been "
                f"modified by an inplace operation: [{type_tag} {shape}], "
                f"which is output 0 of {fn_name}, is at version {cur_ver}; "
                f"expected version {expected_ver} instead. {_INPLACE_HINT}"
            )
        clean = _SAVED_VAR_ERR_RE.sub("", clean).strip()
    if clean.endswith("."):
        return f"{clean} {_INPLACE_HINT}"
    return f"{clean}. {_INPLACE_HINT}"


for _public_obj in (Node, saved_tensors_hooks, save_on_cpu, disable_saved_tensors_hooks):
    _public_obj.__module__ = "jittor.compat.torch.autograd"
