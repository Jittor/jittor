"""Python frontend types sharing the native VarHolder payload and graph."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor_core import ops as _native_ops

from functools import update_wrapper
import numbers as _numbers
import operator as _operator
from types import MethodType
import weakref
from typing import Any, Callable, Optional

from . import _cuda_state
from ._dispatch_mode import _active_threads
from .nested import _TensorIdentityMeta
from .tensor_state import get_requires_grad_raw, set_requires_grad_raw


def _is_size_argument(value):
    """An integer dimension as torch reads it: Python or NumPy integers, not bool or tensors."""
    return isinstance(value, _numbers.Integral) and not isinstance(value, bool)

#: Resolved on first use, then reused. These two helpers sit on the per-op path
#: (`torch.cat` alone re-imported them 91 times, ~110 us of its 340 us), and a
#: function-local `import` pays the import machinery on every call. The import
#: stays lazy so this module is still importable before the install context
#: exists.
_get_install_context: Optional[Callable[..., Any]] = None

# Resolve this helper once; an import in _placement_request otherwise runs for
# every factory and module scope. Its result must stay live: device contexts
# are thread-local and set_default_device can change between calls.
_active_device_context: Optional[Callable[..., Any]] = None

#: The two accumulation tiers, as the state object spells them.
_TIERS = {"highest": 0, "high": 1, "medium": 2}

#: The `cuda_runtime` state object per frontend type. Only the *lookup* is
#: memoized; the two tier names are read from it on every call, because they are
#: settable at runtime (`torch.backends.cuda.matmul.allow_tf32`, the H3 VAE's
#: determinism scope) and a cached tuple would answer with a stale policy.
#: The type is created by the installer, so a reinstallation makes a new type and
#: a new entry rather than reusing an old one. Weak: subclasses made at run time
#: (a Parameter subclass) ask too and must stay collectable.
_precision_state: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()


def _frontend_precision_policy(cls):
    """Read this frontend's two native accumulation tiers without flag writes."""
    global _get_install_context
    state = _precision_state.get(cls)
    if state is None:
        get_install_context = _get_install_context
        if get_install_context is None:
            from .context import get_install_context as _resolve
            get_install_context = _get_install_context = _resolve
        state = get_install_context(cls._frontend_backend).state.get("cuda_runtime")
        if state is None:
            # Type creation precedes CUDA facade publication during installation.
            return (0, 1)
        _precision_state[cls] = state
    return _TIERS[state.matmul_precision], _TIERS[state.cudnn_precision]


def _default_tensor_dtype(backend):
    from .tensor_state import compatibility_owner
    from .types import _dtype_to_str
    owner = compatibility_owner(backend)
    getter = getattr(owner, "get_default_dtype", None)
    # Types are created before core.extended publishes the default-dtype API.
    return _dtype_to_str(getter()) if getter is not None else "float32"


#: What `torch.set_default_device` was last told, or None meaning CPU.
#: Deliberately *not* jittor's `use_cuda`: that flag answers "is the
#: accelerator enabled", which torch treats as a different question from
#: "where does a tensor with no device go".
_DEFAULT_DEVICE = None


def default_device():
    """The device a factory with no `device=` should use."""
    return _DEFAULT_DEVICE or "cpu"


def set_default_device_spelling(device):
    """Record what `torch.set_default_device` chose; None clears it to CPU."""
    global _DEFAULT_DEVICE
    _DEFAULT_DEVICE = device


_BACKEND_IDS = {"cuda": 1, "acl": 2, "acl_legacy": 2, "rocm": 3, "corex": 4}
_PLACEMENT_CACHE = {}


def _backend_accel_info(core):
    key = (id(core), core.registered_backends)
    cached = _PLACEMENT_CACHE.get(key)
    if cached is not None:
        return cached
    registered = frozenset(core.registered_backends()) - {"cpu"}
    default_accel = next(iter(registered), "cuda")
    counts = {name: core.backend_device_count(name) for name in registered}
    info = (registered, default_accel, counts)
    if len(_PLACEMENT_CACHE) > 8:
        _PLACEMENT_CACHE.clear()
    _PLACEMENT_CACHE[key] = info
    return info


def _placement_request(backend, device, like=None, default_placement=True):
    """Resolve native placement without changing Runtime flags or materializing.

    ``default_placement=False`` is for a scope that *runs* ops rather than
    constructs tensors -- a module's forward. torch's default device answers
    "where does a new tensor with no ``device=`` go"; it does not relocate the
    buffers an op allocates for its result, which follow the op's inputs.
    Returning the default there put the whole forward under an ambient CPU
    placement: every native allocation inside it (the destination
    ``jt.concat`` fills) landed on the host while the inputs were on the GPU,
    and the first ``setitem`` died in dispatch_context. An explicit
    ``with torch.device(...)`` still applies.
    """
    if device is None:
        if like is not None and isinstance(like, backend.Var):
            pb = like.placement_backend
            if pb >= 0:
                if pb == 1 and _cuda_state.error:
                    raise RuntimeError(_cuda_state.error)
                did = like.device_id
                return int(pb), did if did > 0 else 0
        # `with torch.device(d):` -- torch builds new tensors on `d`. `like`
        # keeps priority above because `torch.empty_like(x)` inherits x's
        # device rather than the ambient context's.
        global _active_device_context
        active_device_context = _active_device_context
        if active_device_context is None:
            from .types import active_device_context
            _active_device_context = active_device_context
        device = active_device_context()
        if device is None:
            if not default_placement:
                return None
            # torch's default device is CPU, and stays CPU until somebody calls
            # `set_default_device`.
            device = default_device()
    dev_type = type(device)
    if dev_type is str:
        if device == "meta":
            return None
        if device == "cpu":
            return 0, 0
        if ":" in device:
            name, idx_str = device.split(":", 1)
            index = int(idx_str)
        else:
            name = device
            index = None
    elif dev_type is int:
        name = "cuda"
        index = device
    else:
        numeric_index = isinstance(device, int) and not isinstance(device, bool)
        if numeric_index:
            name = "cuda"
            index = int(device)
        elif isinstance(device, str):
            name = device.split(":", 1)[0]
            index = int(device.split(":", 1)[1]) if ":" in device else None
        else:
            name = getattr(device, "type", None)
            if name is not None:
                index = getattr(device, "index", None)
            else:
                s = str(device)
                if ":" in s:
                    name, idx_str = s.split(":", 1)
                    index = int(idx_str)
                else:
                    name = s
                    index = None
    # Metadata-only Vars have no allocator or physical backend.
    if name == "meta":
        return None
    if name == "cpu":
        return 0, 0
    if name not in ("cuda", "npu"):
        raise NotImplementedError("native Tensor placement does not support device %r" % str(device))
    if _cuda_state.error and name == "cuda":
        raise RuntimeError(_cuda_state.error)
    core = backend.core
    registered, default_accel, counts = _backend_accel_info(core)
    selected = "acl" if name == "npu" else default_accel
    if selected not in registered:
        raise RuntimeError("Tensor placement requires an available %s backend" % name)
    if index is None:
        cur = int(core.current_device())
        index = cur if cur > 0 else 0
    else:
        index = int(index)
    count = counts[selected]
    if not 0 <= index < count:
        raise RuntimeError("Invalid %s device index %s; visible device count is %s" %
                           (name, index, count))
    return _BACKEND_IDS[selected], index


_JT_VAR_TYPE = None


def check_meta_binary_devices(left, right):
    global _JT_VAR_TYPE
    var_type = _JT_VAR_TYPE
    if var_type is None:
        import jittor as jt
        var_type = jt.Var
        _JT_VAR_TYPE = var_type
    if (not isinstance(left, var_type) or not isinstance(right, var_type)
            or bool(left._is_meta) == bool(right._is_meta)):
        return
    real = right if left._is_meta else left
    # Native permits a real CPU scalar alongside a metadata-only operand,
    # but never silently relocates a real non-scalar Tensor to meta.
    if getattr(real.device, "type", str(real.device)).split(":")[0] != "cpu" or real.ndim != 0:
        raise RuntimeError("Tensor on device %s is not on the expected device meta!" % real.device)


class tensor_frontend:
    """Build/run under the frontend's tensor type, precision and placement.

    See `_placement_request` for ``default_placement``: construction scopes
    keep it, a scope that executes ops (a module's forward) turns it off.

    A class rather than a generator: every module call and every tensor
    factory enters one, and a `@contextmanager` generator plus the nested
    autograd `policy_scope` cost more than the native calls they wrap.
    """

    __slots__ = ("_type", "_device", "_like", "_default_placement", "_backend", "_token", "_meta_token")

    def __init__(self, tensor_type, *, device=None, like=None, default_placement=True):
        self._type = tensor_type
        self._device = device
        self._like = like
        self._default_placement = default_placement
        self._backend = None

    def __enter__(self):
        backend = getattr(self._type, "_frontend_backend", None)
        self._backend = backend
        if backend is None:
            return None
        # Preserve native precision/placement/autograd scope while selecting
        # genuine metadata construction separately from physical placement.
        requested = self._device
        meta = None
        if requested is not None:
            meta = (getattr(requested, "type", None) or str(requested).split(":", 1)[0]) == "meta"
        elif isinstance(self._like, backend.Var):
            meta = bool(self._like._is_meta)
        elif self._default_placement:
            global _active_device_context
            active_device_context = _active_device_context
            if active_device_context is None:
                from .types import active_device_context
                _active_device_context = active_device_context
            requested = active_device_context()
            if requested is None and str(default_device()).split(":", 1)[0] == "meta":
                requested = "meta"
            if requested is not None:
                meta = (getattr(requested, "type", None) or str(requested).split(":", 1)[0]) == "meta"
        self._meta_token = backend.core._set_meta_construction(meta) if meta is not None else None
        policy = backend.autograd.EXPLICIT_REQUIRES_GRAD
        try:
            self._token = backend.core._enter_tensor_frontend_scope(
                self._type, _placement_request,
                (backend, self._device, self._like, self._default_placement),
                policy.stop_outputs_when_inputs_stopped,
                policy.preserve_requires_grad_on_assignment)
        except BaseException:
            if self._meta_token is not None:
                backend.core._set_meta_construction(self._meta_token)
            raise
        return None

    def __exit__(self, *exc):
        if self._backend is not None:
            try:
                self._backend.core._leave_tensor_frontend_scope(self._token)
            finally:
                if self._meta_token is not None:
                    self._backend.core._set_meta_construction(self._meta_token)
        return False


class FrontendFactory:
    """Explicit callable/descriptor holding a native factory and frontend type."""

    def __init__(self, function, tensor_type):
        self.function = function
        self.tensor_type = tensor_type
        update_wrapper(self, function)

    def __call__(self, *args, **kwargs):
        with tensor_frontend(self.tensor_type, device=kwargs.get("device")):
            return self.function(*args, **kwargs)

    def __get__(self, instance, owner=None):
        return self if instance is None else MethodType(self, instance)


def frontend_factory(function, tensor_type):
    if "_frontend_backend" not in vars(tensor_type):
        return function
    return FrontendFactory(function, tensor_type)


def _construct_tensor_instance(cls, backend, args, kwargs):
    requested_dtype = kwargs.pop("dtype", None)
    device = kwargs.pop("device", None)
    requested_requires_grad = kwargs.pop("requires_grad", None)
    requires_grad = bool(requested_requires_grad)
    kwargs.pop("pin_memory", None)
    if kwargs:
        raise TypeError("Tensor constructor does not accept keyword arguments: %s" % ", ".join(sorted(kwargs)))
    from .nested import _TorchSize
    dtype = requested_dtype if requested_dtype is not None else _default_tensor_dtype(backend)
    source = args[0] if len(args) == 1 else None
    alias_device = backend.Var.device.__get__(source) if isinstance(source, backend.Var) else device
    with tensor_frontend(cls, like=source, device=alias_device):
        if not args:
            result = backend.empty((0,), dtype=dtype)
        elif all(_is_size_argument(arg) for arg in args):
            result = backend.empty(tuple(_operator.index(arg) for arg in args), dtype=dtype)
        elif len(args) != 1:
            raise TypeError("Tensor expects data or integer dimensions")
        elif isinstance(args[0], (backend.NanoVector, _TorchSize)):
            result = backend.empty(tuple(args[0]), dtype=dtype)
        elif isinstance(args[0], backend.Var):
            result = _native_ops.clone(args[0])
            result._set_view_of(args[0], Ellipsis, requested_requires_grad is None)
            if device is not None:
                result = result.to(device=device)
            if requested_dtype is not None:
                result = result.to(dtype=requested_dtype)
            if requested_requires_grad is not None:
                set_requires_grad_raw(backend, result, requires_grad)
            return result
        else:
            result = backend.array(args[0], dtype=dtype)
        set_requires_grad_raw(backend, result, requires_grad)
        return result


class _TensorMeta(_TensorIdentityMeta):
    def __new__(mcls, name, bases, namespace, **kwargs):
        cls = super().__new__(mcls, name, bases, namespace, **kwargs)
        if "_frontend_backend" not in namespace:
            from .installers.tensor.subclass_support import ensure_subclass_tf_protocol
            ensure_subclass_tf_protocol(cls)
        return cls

    def __call__(cls, *args, **kwargs):
        backend = vars(cls).get("_frontend_backend")
        if backend is None:
            from .installers.tensor.subclass_support import call_tensor_subclass
            return call_tensor_subclass(cls, super().__call__, _construct_tensor_instance, args, kwargs)
        return _construct_tensor_instance(cls, backend, args, kwargs)


def make_tensor_type(backend):
    """Create the installation's real type without writing to native Var."""
    from .installers.tensor.subclass_support import _tensor_torch_function
    from .nested import _TorchSize
    from .tensor_object_state import tensor_object_properties
    from .wrapper_subclass import tensor_make_wrapper_subclass
    tensor_type = _TensorMeta("Tensor", (backend.Var,), {
        "__module__": "torch",
        "__slots__": () if getattr(backend.Var, "__weakrefoffset__", 0) else ("__weakref__",),
        "__torch_function__": classmethod(_tensor_torch_function),
        "_frontend_backend": backend,
        "_frontend_autograd_policy": 3,
        "_frontend_view_base_ownership": True,
        "_frontend_precision_policy": classmethod(_frontend_precision_policy),
        "_make_subclass": staticmethod(tensor_make_subclass),
        "_make_wrapper_subclass": staticmethod(tensor_make_wrapper_subclass),
        "as_subclass": tensor_as_subclass,
        "clone": clone,
        **tensor_object_properties(),
    })
    tensor_type.shape = backend.core._make_tensor_shape_descriptor(tensor_type, _TorchSize)
    if backend.compiler.has_rocm:
        native_clone = backend.core._bind_rocm_clone(tensor_type, clone)
        if native_clone is not None:
            tensor_type.clone = native_clone
    return tensor_type


_CLONE_DEPS = None


def _get_clone_deps():
    global _CLONE_DEPS
    if _CLONE_DEPS is None:
        import jittor as backend
        from . import tensor_layout as tl
        from .tensor_state import compatibility_owner
        from .types import _var_is_cpu_resident
        _CLONE_DEPS = (backend, tl, compatibility_owner, _var_is_cpu_resident,
                       getattr(backend.core, "_cuda_eager_clone", None))
    return _CLONE_DEPS


def clone(input, *, memory_format=None):
    """Copy Tensor storage through the native copy op, preserving gradients."""
    backend, tl, compatibility_owner, _var_is_cpu_resident, eager_clone = _get_clone_deps()
    if _active_threads:
        from .wrapper_subclass import dispatch_public_op
        kw = {} if memory_format is None else {"memory_format": memory_format}
        handled, result = dispatch_public_op("clone", (input,), kw, clone)
        if handled:
            return result
    if (eager_clone is not None
            and memory_format in (None, tl.PRESERVE_FORMAT, tl.CONTIGUOUS_FORMAT)):
        target = compatibility_owner(backend)
        in_type = type(input)
        if in_type is target.Var or in_type is target.nn.Parameter:
            in_dict = input.__dict__
            if (not in_dict
                    or (len(in_dict) == 1 and "_jittor_torch_ext_mutable" in in_dict)):
                fast = eager_clone(input, target.Var)
                if fast is not None:
                    return fast
    if getattr(input, "_torch_wrapper_meta", None) is not None:
        from .wrapper_subclass import _w_clone
        return _w_clone(input, memory_format=memory_format)
    target = compatibility_owner(backend)
    core = backend.core
    if type(input) is target.Var and memory_format is None and not getattr(input, "_is_meta", False):
        if backend.compiler.has_rocm:
            result = core._try_eager_rocm_clone(input)
            if result is not None:
                return result
        if input.placement_backend >= 0 and core._current_tensor_placement() is None:
            return _copy_placed_tensor(backend, target.Var, input)
    if not isinstance(input, backend.Var):
        raise TypeError("clone expects a tensor")
    if memory_format not in (None, tl.PRESERVE_FORMAT, tl.CONTIGUOUS_FORMAT, tl.CHANNELS_LAST, tl.CHANNELS_LAST_3D):
        raise TypeError(f"clone(): argument 'memory_format' must be torch.memory_format, not {type(memory_format).__name__}")

    def copy_storage():
        if memory_format is tl.CHANNELS_LAST:
            return tl.copy_channels_last(input)
        if memory_format is tl.CHANNELS_LAST_3D:
            return tl.copy_channels_last_3d(input)
        return backend.Var.copy(input, memory_format is not tl.CONTIGUOUS_FORMAT)

    with tensor_frontend(target.Var, like=input):
        if input.placement_backend < 0 and backend.flags.use_cuda and _var_is_cpu_resident(input):
            with backend.flag_scope(use_cuda=0):
                result = copy_storage()
                result.sync()
                setattr(result, "_jittor_torch_force_cpu", True)
            return result
        return copy_storage()


def _copy_placed_tensor(backend, tensor_type, input):
    # The native copy binding already enters the Tensor autograd policy and
    # inherits the operand's device. Pin the public result type as before.
    token = backend.core._set_tensor_frontend_type(tensor_type)
    try:
        return backend.Var.copy(input, True)
    finally:
        backend.core._reset_tensor_frontend_type(token)


def tensor_make_subclass(cls, data, requires_grad=False):
    """Make an independent autograd leaf of ``cls`` over existing storage."""
    backend = getattr(cls, "_frontend_backend", None)
    if backend is None or not issubclass(cls, backend.Var):
        raise TypeError("_make_subclass expects a Torch Tensor subclass")
    if not isinstance(data, backend.Var):
        raise TypeError("_make_subclass expects Tensor data")
    with tensor_frontend(cls, like=data):
        value = backend.Var.detach(data)
    set_requires_grad_raw(backend, value, bool(requires_grad))
    return value


def tensor_as_subclass(self, cls):
    """Return a view of ``self`` as an instance of ``cls``, preserving autograd."""
    backend = getattr(cls, "_frontend_backend", None)
    if backend is None or not isinstance(cls, type) or not issubclass(cls, backend.Var):
        raise TypeError("as_subclass() argument 'cls' must be a Torch Tensor subclass")
    from .installers.tensor.subclass_support import ensure_subclass_tf_protocol
    ensure_subclass_tf_protocol(cls)
    raw_rg = bool(get_requires_grad_raw(backend, self))
    with tensor_frontend(cls, like=self):
        if raw_rg and not backend.flags.no_grad:
            value = backend.Var.view(self, backend.Var.shape.__get__(self))
        else:
            value = backend.Var.detach(self)
            set_requires_grad_raw(backend, value, raw_rg)
    return value


class _ParameterMeta(_TensorMeta):
    """Metaclass matching PyTorch's Parameter isinstance check for tensor subclasses."""

    def __instancecheck__(cls, instance):
        if cls.__dict__.get("_torch_is_base_parameter", False):
            tensor_type = cls.__dict__.get("_frontend_result_type")
            if (tensor_type is not None and isinstance(instance, tensor_type)
                    and getattr(instance, "_is_param", False)):
                return True
        return super().__instancecheck__(instance)


def parameter_new(cls, data=None, requires_grad=True):
    backend = cls._parameter_backend
    tensor_type = cls._frontend_result_type
    if (data is not None and isinstance(data, tensor_type)
            and type(data) not in (backend.Var, tensor_type, cls)):
        # Custom Tensor subclass (e.g. TorchAO Int8Tensor): preserve subclass
        # identity through detach().requires_grad_() and mark _is_param = True.
        t = data.detach()
        t.requires_grad_(bool(requires_grad))
        if type(t) is not type(data):
            raise RuntimeError(
                "Creating a Parameter from an instance of type %s requires that "
                "detach() returns an instance of the same type, got %s"
                % (type(data).__name__, type(t).__name__)
            )
        object.__setattr__(t, "_is_param", True)
        return t
    with tensor_frontend(cls, like=data):
        if data is None:
            value = backend.empty((0,), dtype=_default_tensor_dtype(backend))
        else:
            source = data if isinstance(data, backend.Var) else backend.array(data)
            value = backend.Var.detach(source)
    set_requires_grad_raw(backend, value, bool(requires_grad))
    return value


def parameter_init(self, *args, **kwargs):
    # The conversion boundary already initialized the native holder. Python
    # subclasses still receive their real __init__ through normal dispatch.
    # A subtype may consume more __new__ keywords than Parameter itself; its
    # inherited no-op initializer must accept those same constructor inputs.
    return None


def buffer_new(cls, data=None, *, persistent=True):
    backend = cls._parameter_backend
    with tensor_frontend(cls, like=data):
        if data is None:
            value = backend.empty((0,), dtype=_default_tensor_dtype(backend))
            set_requires_grad_raw(backend, value, False)
        else:
            source = data if isinstance(data, backend.Var) else backend.array(data)
            req_grad = bool(get_requires_grad_raw(backend, source))
            value = backend.Var.detach(source)
            set_requires_grad_raw(backend, value, req_grad)
    object.__setattr__(value, "persistent", bool(persistent))
    return value


def _parameter_repr(self):
    from .installers.tensor.printing import format_torch_tensor
    return "Parameter containing:\n" + format_torch_tensor(self)


def make_parameter_type(backend, tensor_type):
    """Bind the native backend and Tensor subtype to stable parameter methods."""
    from .installers.cuda.api import _api_c_mod__disabled_torch_function_impl
    return _ParameterMeta("Parameter", (tensor_type,), {
        "__module__": "torch.nn.parameter", "__slots__": (),
        "_parameter_backend": backend, "_frontend_result_type": tensor_type,
        "_torch_compat_type": True, "_torch_is_base_parameter": True,
        "__torch_function__": staticmethod(_api_c_mod__disabled_torch_function_impl),
        "__new__": parameter_new, "__init__": parameter_init,
        "__repr__": _parameter_repr,
    })


def make_buffer_type(backend, tensor_type):
    """Bind the native backend and Tensor subtype to stable buffer methods."""
    from .installers.cuda.api import _api_c_mod__disabled_torch_function_impl
    return type("Buffer", (tensor_type,), {
        "__module__": "torch.nn.parameter", "__slots__": (),
        "_parameter_backend": backend, "_frontend_result_type": tensor_type,
        "_torch_compat_type": True, "_torch_is_buffer": True,
        "__torch_function__": staticmethod(_api_c_mod__disabled_torch_function_impl),
        "__new__": buffer_new, "__init__": parameter_init,
    })


#: Attributes a runtime notes on a tensor -- the weight version a convolution
#: has seen, see `jittor/nn/backends/cudnn.py` -- which a pickle or a copy of
#: the tensor must not carry.
_RUNTIME_CACHES = ("_jittor_conv_filter",)

# A shared-memory tensor keeps the OS mapping alive on its Python holder.  The
# handle itself is deliberately not pickled; a spawned process reopens the
# mapping by name in rebuild_shared_tensor below.
_SHARED_MEMORY_HANDLE = "_torch_shared_memory_handle"
_SHARED_MEMORY_SPEC = "_torch_shared_memory_spec"


def _python_state(value):
    state = value.__dict__.copy()
    for name in _RUNTIME_CACHES:
        state.pop(name, None)
    state.pop(_SHARED_MEMORY_HANDLE, None)
    return state


def shared_memory_owner(value):
    """Find the mapping retained by a shared tensor or a derived view."""
    seen = set()
    while value is not None and id(value) not in seen:
        seen.add(id(value))
        if getattr(value, _SHARED_MEMORY_SPEC, None) is not None:
            return value
        owner = getattr(value, "_torch_shared_memory_view_owner", None)
        value = owner if owner is not None else value._view_base_object()
    return None


def reduce_tensor(value):
    shared = getattr(value, _SHARED_MEMORY_SPEC, None)
    if shared is not None:
        # .data aliases carry their parameter owner in Python state.  The
        # shared allocation already contains all information needed to rebuild
        # the alias, and serializing the owner would copy the whole parameter
        # graph into the optimizer process.
        state = _python_state(value)
        state.pop("_torch_data_owner", None)
        state.pop("_torch_data_path", None)
        return (
            rebuild_shared_tensor,
            (type(value), *shared, value.requires_grad),
            state,
        )
    if shared_memory_owner(value) is not None:
        raise NotImplementedError(
            "multiprocessing shared-memory views are not supported; "
            "send the shared base tensor and create the view in the child")
    is_meta = bool(getattr(value, "_is_meta", False))
    if not is_meta and (value._is_view() or not value.is_contiguous()
                        or value.storage_offset() or value.numel() != value._physical_storage_numel()):
        # A logical NumPy export drops the unused prefix/suffix of a slice
        # and materializes expanded axes. Serialize the allocation once.
        flat = value._storage_flat_view()
        return (rebuild_tensor, (
            type(value), flat.numpy(), _jittor_dtype_name(value.dtype),
            value.requires_grad, str(value.device), tuple(value.stride()),
            tuple(value.shape), value.storage_offset(),
        ), _python_state(value))
    return (rebuild_tensor, (
        type(value), tuple(int(d) for d in value.shape) if is_meta else value.numpy(),
        _jittor_dtype_name(value.dtype), value.requires_grad,
        "meta" if is_meta else str(value.device),
        tuple(int(s) for s in value.stride()) if is_meta else None,
    ), _python_state(value))


def _shared_numpy_dtype(dtype):
    import numpy as np
    return {
        "bool": np.bool_, "uint8": np.uint8, "int8": np.int8,
        "uint16": np.uint16, "int16": np.int16,
        "uint32": np.uint32, "int32": np.int32,
        "uint64": np.uint64, "int64": np.int64,
        "float16": np.float16, "float32": np.float32,
        "float64": np.float64, "complex64": np.complex64,
        "complex128": np.complex128,
    }.get(dtype)


def _tensor_from_shared_memory(tensor_type, name, shape, dtype):
    """Open name and make a CPU Var that aliases its bytes without a copy."""
    import numpy as np
    from multiprocessing import shared_memory

    backend = tensor_type._frontend_backend
    np_dtype = _shared_numpy_dtype(dtype)
    raw_dtype = np.uint16 if dtype == "bfloat16" else np_dtype
    if raw_dtype is None:
        raise TypeError("share_memory_ does not support dtype %s" % dtype)
    handle = shared_memory.SharedMemory(name=name)
    array = np.ndarray(tuple(shape), dtype=raw_dtype, buffer=handle.buf)
    # reuse_array makes ArrayOp retain the ndarray allocation instead of
    # copying it.  Disable the usual 64->32 narrowing and force host placement:
    # both are required for the reopened Var to address the exact shared bytes.
    with backend.flag_scope(use_cuda=0, reuse_array=1,
                            auto_convert_64_to_32=0):
        value = backend.array(array)
        if dtype == "bfloat16":
            value = backend.reinterpret_view(value, tuple(shape), "bfloat16")
    value = tensor_type(value).detach()
    setattr(value, _SHARED_MEMORY_HANDLE, handle)
    setattr(value, _SHARED_MEMORY_SPEC,
            (name, tuple(int(s) for s in shape), dtype))
    return value


def share_tensor_memory(value):
    """Share an independent CPU tensor before creating views or aliases.

    Shared base tensors and full detached aliases support spawn transport.
    Derived views must be recreated in the child from the shared base.
    """
    if getattr(value, _SHARED_MEMORY_SPEC, None) is not None:
        return value
    if bool(getattr(value, "is_cuda", False)):
        # Matches Torch's no-op for CUDA; this does not provide CUDA IPC.
        return value

    if value._is_view() or value._has_storage_aliases():
        raise NotImplementedError(
            "share_memory_ requires an independent CPU tensor; "
            "call it before creating views or detached aliases")

    import numpy as np
    from multiprocessing import shared_memory

    dtype = _jittor_dtype_name(value.dtype)
    np_dtype = _shared_numpy_dtype(dtype)
    raw_dtype = np.uint16 if dtype == "bfloat16" else np_dtype
    if raw_dtype is None:
        raise TypeError("share_memory_ does not support dtype %s" % dtype)
    shape = tuple(int(s) for s in value.shape)
    nbytes = int(value.numel()) * np.dtype(raw_dtype).itemsize
    # SharedMemory refuses size=0.  A one-byte mapping still correctly backs a
    # zero-element ndarray and has no observable tensor element.
    handle = shared_memory.SharedMemory(create=True, size=max(1, nbytes))
    shared_array = np.ndarray(shape, dtype=raw_dtype, buffer=handle.buf)
    source = np.asarray(value.numpy())
    if dtype == "bfloat16":
        # Jittor exports bfloat16 through float32.  Preserve the high 16 bits
        # that form the actual bfloat16 storage representation.
        shared_array[...] = (source.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    else:
        shared_array[...] = source.astype(raw_dtype, copy=False)

    shared = _tensor_from_shared_memory(type(value), handle.name, shape, dtype)
    # Keep the creating handle as the owner.  The temporary opener is no longer
    # needed once its ndarray-backed Var has retained the mapping.
    opener = getattr(shared, _SHARED_MEMORY_HANDLE)
    handles = (handle, opener)
    setattr(shared, _SHARED_MEMORY_HANDLE, handles)

    target = getattr(value, "_torch_data_owner", None)
    if target is None:
        target = value
    target._update(shared, logical_write=False)
    spec = (handle.name, shape, dtype)
    setattr(target, _SHARED_MEMORY_HANDLE, handles)
    setattr(target, _SHARED_MEMORY_SPEC, spec)
    setattr(value, _SHARED_MEMORY_HANDLE, handles)
    setattr(value, _SHARED_MEMORY_SPEC, spec)
    return value


def rebuild_shared_tensor(tensor_type, name, shape, dtype, requires_grad):
    value = _tensor_from_shared_memory(tensor_type, name, shape, dtype)
    if requires_grad:
        value.requires_grad_(True)
    return value


def rebuild_tensor(tensor_type, array, dtype, requires_grad, device=None, strides=None,
                   shape=None, storage_offset=0):
    # Rebuild the holder without rerunning an application subclass's __init__.
    backend = tensor_type._frontend_backend
    with tensor_frontend(tensor_type, device=device):
        value = (backend.core.meta_empty(list(array), dtype, list(strides))
                 if device == "meta" and strides is not None
                 else backend.array(array, dtype=dtype))
        if shape is not None:
            value = value.as_strided(shape, strides, storage_offset)
        # Cut any construction edge (e.g. bfloat16 cast) before restoring requires_grad.
        value = backend.Var.stop_grad(value)
        set_requires_grad_raw(backend, value, requires_grad)
    return value


def deepcopy_tensor(value, memo):
    if not value.is_leaf:
        raise RuntimeError("Only Tensors created explicitly by the user (graph leaves) support the deepcopy protocol at the moment")
    from copy import deepcopy
    from .tensor_object_state import TensorObjectState, get_tensor_object_state
    if value._is_meta:
        # PyTorch clones storage-free leaves with preserve_format. Keep dense
        # permutations, but pack gaps in sliced views instead of serializing them.
        from .tensor_layout import resolve_meta_strides
        data = tuple(value.shape)
        strides = resolve_meta_strides(data, value.stride())
        device = "meta"
    else:
        data, strides, device = value.numpy(), None, str(value.device)
    result = rebuild_tensor(
        type(value), data, _jittor_dtype_name(value.dtype),
        value.requires_grad, device, strides)
    memo[id(value)] = result
    state = _python_state(value)
    original_state = get_tensor_object_state(value)
    object_state = state.pop("_torch_object_state", None)
    result.__dict__.update(deepcopy(state, memo))
    if original_state is None:
        return result
    # The copy owns new storage; a `.data` alias must not point back to `value`.
    copied = TensorObjectState()
    self_owner = original_state.data_owner is value
    copied.data_owner = result if self_owner else None
    copied.data_path = (deepcopy(original_state.data_path, memo)
                        if self_owner else ())
    copied.grad = deepcopy(original_state.grad, memo)
    copied.scalar_marker = original_state.scalar_marker
    copied.force_cpu = original_state.force_cpu
    copied.force_cuda = original_state.force_cuda
    copied.retains_grad = original_state.retains_grad
    copied.rms_norm_unit_weight = (
        result if original_state.rms_norm_unit_weight is value
        else deepcopy(original_state.rms_norm_unit_weight, memo))
    result.__dict__["_torch_object_state"] = copied
    return result
