"""Ordinary torch.Tensor subclass construction, private-state filtering, and __torch_function__."""
import functools
import weakref

import jittor as jt
from ...tensor_state import compatibility_owner


_PRIVATE_HOLDER_KEYS = frozenset((
    "_torch_object_state",
    "_torch_0d",
    "_torch_data_owner",
    "_torch_data_path",
    "_torch_grad",
    "_torch_post_accumulate_hooks",
    "_torch_post_accumulate_next_id",
    "_torch_shared_memory_handle",
    "_torch_shared_memory_spec",
    "_torch_shared_memory_view_owner",
))

# Public torch.Tensor properties that participate in __torch_function__ (PyTorch 2.11).
# Internal Jittor runtime properties (id, var_ptr, device_id, placement_backend,
# is_finished, is_backward_leaf, flags, etc.) are deliberately excluded.
_TORCH_PUBLIC_PROPERTIES = frozenset((
    "T", "mH", "mT", "data", "device", "dtype", "grad", "grad_fn",
    "imag", "is_cpu", "is_cuda", "is_leaf", "is_meta", "is_mps",
    "is_nested", "is_quantized", "is_sparse", "is_xpu", "layout",
    "nbytes", "ndim", "real", "requires_grad", "retains_grad", "shape",
    "_grad", "_base",
))

# Public methods on Var/Tensor that belong to Jittor internals or Python/subclass
# plumbing rather than torch.Tensor __torch_function__ operators.
_EXCLUDED_PUBLIC_METHODS = frozenset((
    "as_subclass", "assign", "compile_options", "copy_from", "data_ptr_now",
    "debug_msg", "fetch_sync", "fuse_transpose", "getitem", "graph_replay",
    "mark_capture_dynamic", "name", "opt_grad", "release_kept", "setitem",
    "share_with", "start_grad", "stop_grad", "swap", "sync", "tape", "update",
))

# Dunder operators -> (public_name_for_torch_function, reflected, commutative)
_DUNDER_TF_MAP = {
    "__add__": ("add", False, False),
    "__radd__": ("add", True, True),
    "__iadd__": ("add_", False, False),
    "__sub__": ("sub", False, False),
    "__rsub__": ("sub", True, False),
    "__isub__": ("sub_", False, False),
    "__mul__": ("mul", False, False),
    "__rmul__": ("mul", True, True),
    "__imul__": ("mul_", False, False),
    "__truediv__": ("div", False, False),
    "__rtruediv__": ("div", True, False),
    "__itruediv__": ("div_", False, False),
    "__floordiv__": ("floor_divide", False, False),
    "__rfloordiv__": ("floor_divide", True, False),
    "__ifloordiv__": ("floor_divide_", False, False),
    "__mod__": ("remainder", False, False),
    "__rmod__": ("remainder", True, False),
    "__imod__": ("remainder_", False, False),
    "__pow__": ("pow", False, False),
    "__rpow__": ("pow", True, False),
    "__ipow__": ("pow_", False, False),
    "__matmul__": ("__matmul__", False, False),
    "__rmatmul__": ("matmul", True, False),
    "__neg__": ("neg", False, False),
    "__abs__": ("abs", False, False),
    "__invert__": ("bitwise_not", False, False),
    "__and__": ("bitwise_and", False, False),
    "__rand__": ("bitwise_and", True, True),
    "__iand__": ("bitwise_and_", False, False),
    "__or__": ("bitwise_or", False, False),
    "__ror__": ("bitwise_or", True, True),
    "__ior__": ("bitwise_or_", False, False),
    "__xor__": ("bitwise_xor", False, False),
    "__rxor__": ("bitwise_xor", True, True),
    "__ixor__": ("bitwise_xor_", False, False),
    "__eq__": ("eq", False, False),
    "__ne__": ("ne", False, False),
    "__lt__": ("lt", False, False),
    "__le__": ("le", False, False),
    "__gt__": ("gt", False, False),
    "__ge__": ("ge", False, False),
    "__getitem__": ("__getitem__", False, False),
    "__setitem__": ("__setitem__", False, False),
    "__len__": ("__len__", False, False),
    "__bool__": ("__bool__", False, False),
    "__int__": ("__int__", False, False),
    "__float__": ("__float__", False, False),
    "__complex__": ("__complex__", False, False),
    "__index__": ("__index__", False, False),
    "__contains__": ("__contains__", False, False),
    "__repr__": ("__repr__", False, False),
    "__format__": ("__format__", False, False),
    "__reversed__": ("__reversed__", False, False),
}

_PLAIN_SCALAR_TYPES = frozenset((int, float, bool, str, bytes, type(None)))


def _strip_private_holder_kwargs(kwargs):
    if not kwargs:
        return kwargs
    from ...tensor_object_state import TensorObjectState
    needs_copy = False
    for k, v in kwargs.items():
        if (k.startswith("_jittor_")
                or (k == "_torch_object_state" and isinstance(v, TensorObjectState))
                or k in _PRIVATE_HOLDER_KEYS):
            needs_copy = True
            break
    if not needs_copy:
        return kwargs
    cleaned = {}
    for k, v in kwargs.items():
        if k.startswith("_jittor_"):
            continue
        if k == "_torch_object_state" and isinstance(v, TensorObjectState):
            continue
        if k in _PRIVATE_HOLDER_KEYS:
            continue
        cleaned[k] = v
    return cleaned


def _lookup_raw_mro_attr(cls, name):
    """Look up an attribute across cls.__mro__ without invoking descriptors."""
    for base in cls.__mro__:
        if name in base.__dict__:
            return base.__dict__[name]
    return None


class _NamedTensorProperty(property):
    """C-backed property carrying ``__name__`` like PyTorch's C getset descriptors."""

    def __init__(self, fget=None, fset=None, fdel=None, doc=None, *, name=""):
        super().__init__(fget, fset, fdel, doc)
        self.__name__ = name


def _get_default_nowrap_functions(torch_mod):
    """Match PyTorch 2.11's get_default_nowrap_functions() (grad, _grad, _base)."""
    t = torch_mod.Tensor
    funcs = set()
    for name in ("grad", "_grad", "_base"):
        raw = _lookup_raw_mro_attr(t, name)
        if raw is not None and hasattr(raw, "__get__"):
            funcs.add(raw.__get__)
    return funcs


def _convert_subclass_result(ret, cls, tensor_type):
    if cls is tensor_type:
        return ret
    if isinstance(ret, tensor_type) and not isinstance(ret, cls):
        return ret.as_subclass(cls)
    if isinstance(ret, tuple):
        converted = [_convert_subclass_result(r, cls, tensor_type) for r in ret]
        if hasattr(ret, "_fields"):
            return type(ret)(*converted)
        return type(ret)(converted)
    if isinstance(ret, list):
        return type(ret)(_convert_subclass_result(r, cls, tensor_type) for r in ret)
    return ret


def _tensor_torch_function(cls, func, types, args=(), kwargs=None):
    """Base torch.Tensor.__torch_function__ matching PyTorch 2.11."""
    if kwargs is None:
        kwargs = {}
    if not all(issubclass(cls, t) for t in types):
        return NotImplemented
    from ..cuda.api import DisableTorchFunctionSubclass
    torch_mod = compatibility_owner(jt)
    with DisableTorchFunctionSubclass():
        ret = func(*args, **kwargs)
        if func in _get_default_nowrap_functions(torch_mod):
            return ret
        return _convert_subclass_result(ret, cls, torch_mod.Tensor)


# Public methods defined in Python on ``torch.Tensor`` (``torch/_tensor.py``)
# in PyTorch 2.11 rather than C ``torch._C.TensorBase`` method descriptors.
# Keeping them as Python functions preserves their real ``inspect.signature``
# and ``__torch_function__`` function identity (e.g. ``Tensor.backward``).
_TORCH_PYTHON_TENSOR_METHODS = frozenset((
    "align_to", "backward", "dim_order", "eig", "index", "is_shared",
    "istft", "lstsq", "lu", "module_load", "norm", "refine_names",
    "register_hook", "register_post_accumulate_grad_hook", "reinforce",
    "rename", "rename_", "resize", "resize_as", "share_memory_", "solve",
    "split", "stft", "storage", "storage_type", "symeig", "to_sparse_coo",
    "unflatten", "unique", "unique_consecutive",
))

class _TensorBaseMeta(type):
    """Metaclass for ``torch._C.TensorBase`` supporting ``isinstance``/``issubclass`` checks."""

    def __instancecheck__(cls, instance):
        if type.__instancecheck__(cls, instance):
            return True
        ref = cls._tensor_cls_ref
        tensor_cls = ref() if ref is not None else None
        return tensor_cls is not None and isinstance(instance, tensor_cls)

    def __subclasscheck__(cls, subclass):
        if type.__subclasscheck__(cls, subclass):
            return True
        ref = cls._tensor_cls_ref
        tensor_cls = ref() if ref is not None else None
        return (
            tensor_cls is not None
            and isinstance(subclass, type)
            and issubclass(subclass, tensor_cls)
        )


def _ensure_tensor_base(tensor_cls):
    torch_mod = compatibility_owner(jt)
    c_mod = getattr(torch_mod, "_C", None)
    existing = getattr(c_mod, "TensorBase", None) if c_mod is not None else None
    if isinstance(existing, type):
        return existing
    base_tensor = getattr(torch_mod, "Tensor", tensor_cls)
    tb = _TensorBaseMeta(
        "TensorBase",
        (),
        {"__module__": "torch._C", "_tensor_cls_ref": weakref.ref(base_tensor)},
    )
    if c_mod is not None:
        c_mod.TensorBase = tb
        if not hasattr(c_mod, "_TensorBase"):
            c_mod._TensorBase = tb
    return tb


class _MethodDescriptorMeta(type):
    """Metaclass so ``type(desc).__module__`` is ``'builtins'`` like CPython's C type."""

    @property
    def __module__(cls):
        return "builtins"


class _AbsentModuleDescriptor:
    """Make ``__module__`` absent on ``method_descriptor`` instances like CPython's C descriptor."""

    def __get__(self, instance, owner=None):
        if instance is None:
            return "builtins"
        raise AttributeError("'method_descriptor' object has no attribute '__module__'")


class _BoundTensorMethodDescriptor:
    __slots__ = ("_desc", "_instance")

    def __init__(self, desc, instance):
        self._desc = desc
        self._instance = instance

    def __call__(self, *args, **kwargs):
        return self._desc(self._instance, *args, **kwargs)


class method_descriptor(metaclass=_MethodDescriptorMeta):
    """Unbound ``torch.Tensor.<name>`` descriptor matching PyTorch's ``TensorBase.<name>``."""

    __slots__ = ("_cls_ref", "_raw_fn", "__name__", "__qualname__", "__objclass__", "_doc")
    __module__ = _AbsentModuleDescriptor()

    def __init__(self, tensor_cls, objclass, public_name, raw_fn, doc):
        self._cls_ref = weakref.ref(tensor_cls)
        self._raw_fn = raw_fn
        self.__name__ = public_name
        self.__qualname__ = "TensorBase." + public_name
        self.__objclass__ = objclass
        self._doc = doc

    @property
    def __doc__(self):
        return self._doc

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        return _BoundTensorMethodDescriptor(self, instance)

    def __call__(self, *args, **kwargs):
        if args:
            a0_tp = type(args[0])
            owner_cls = self._cls_ref()
            if owner_cls is not None and a0_tp is owner_cls and not kwargs:
                if len(args) == 1:
                    return self._raw_fn(*args)
                if len(args) == 2 and (type(args[1]) is owner_cls or type(args[1]) in _PLAIN_SCALAR_TYPES):
                    return self._raw_fn(*args)
            from ...wrapper_subclass import dispatch_torch_function
            handled, res = dispatch_torch_function(self, args, kwargs)
            if handled:
                return res
        return self._raw_fn(*args, **kwargs)

    def __repr__(self):
        return "<method %r of 'torch._C.TensorBase' objects>" % (self.__name__,)


def _make_unbound_python_method_wrapper(tensor_cls, public_name, raw_fn):
    cls_ref = weakref.ref(tensor_cls)

    @functools.wraps(raw_fn)
    def _unbound_method_wrapper(*args, **kwargs):
        if args:
            a0_tp = type(args[0])
            owner_cls = cls_ref()
            if owner_cls is not None and a0_tp is owner_cls and not kwargs:
                if len(args) == 1:
                    return raw_fn(*args)
                if len(args) == 2 and (type(args[1]) is owner_cls or type(args[1]) in _PLAIN_SCALAR_TYPES):
                    return raw_fn(*args)
            from ...wrapper_subclass import dispatch_torch_function
            handled, res = dispatch_torch_function(_unbound_method_wrapper, args, kwargs)
            if handled:
                return res
        return raw_fn(*args, **kwargs)

    _unbound_method_wrapper.__name__ = public_name
    return _unbound_method_wrapper


def _make_unbound_method_wrapper(tensor_cls, public_name, raw_fn):
    if public_name in _TORCH_PYTHON_TENSOR_METHODS:
        return _make_unbound_python_method_wrapper(tensor_cls, public_name, raw_fn)
    objclass = _ensure_tensor_base(tensor_cls)
    doc = getattr(raw_fn, "__doc__", None)
    if not doc and public_name != "relu":
        doc = "%s(...) -> Tensor\n\nSee :func:`torch.%s`." % (public_name, public_name)
    return method_descriptor(tensor_cls, objclass, public_name, raw_fn, doc)


def get_unbound_tensor_attr(cls, name, raw_val):
    """Return a stable unbound __torch_function__-aware wrapper for torch.Tensor.<method>."""
    if not cls.__dict__.get("_torch_unbound_tf_enabled", False):
        return raw_val
    if name.startswith("_") and not (name in _DUNDER_TF_MAP and _DUNDER_TF_MAP[name][0] == name):
        return raw_val
    if name in _EXCLUDED_PUBLIC_METHODS or name in _TORCH_PUBLIC_PROPERTIES:
        return raw_val
    if isinstance(raw_val, (property, type, staticmethod, classmethod)) or not callable(raw_val):
        return raw_val
    if type(raw_val).__name__ == "getset_descriptor":
        return raw_val
    cls_dict = type.__getattribute__(cls, "__dict__")
    cache = cls_dict.get("_torch_unbound_dispatch_cache")
    if cache is None:
        cache = {}
        type.__setattr__(cls, "_torch_unbound_dispatch_cache", cache)
    entry = cache.get(name)
    if entry is not None and entry[0] is raw_val:
        return entry[1]
    wrapped = _make_unbound_method_wrapper(cls, name, raw_val)
    cache[name] = (raw_val, wrapped)
    return wrapped


def enable_unbound_tensor_tf(tensor_cls):
    """Activate unbound torch.Tensor.<method> dispatch after install_torch finishes."""
    from ... import fidelity as _fidelity
    _ensure_tensor_base(tensor_cls)
    tensor_cls._torch_unbound_tf_enabled = True
    # Keep fidelity_of("torch.Tensor.<name>").implementation identical to
    # getattr(torch.Tensor, name) without mutating underlying functions.
    prefix = "torch.Tensor."
    for api, record in list(_fidelity._REGISTRY.items()):
        if not api.startswith(prefix):
            continue
        attr = api[len(prefix):]
        if "." in attr:
            continue
        raw = _lookup_raw_mro_attr(tensor_cls, attr)
        if raw is record.implementation:
            wrapped = get_unbound_tensor_attr(tensor_cls, attr, raw)
            if wrapped is not raw:
                _fidelity._REGISTRY[api] = _fidelity.FidelityRecord(
                    record.api, record.level, record.detail, wrapped
                )


class _SubclassTFMethod:
    """Method descriptor dispatching ordinary Tensor subclass calls through __torch_function__."""

    __slots__ = ("_method_name", "_public_name", "_reflected", "_commutative")

    def __init__(self, method_name, public_name=None, reflected=False, commutative=False):
        self._method_name = method_name
        self._public_name = public_name or method_name
        self._reflected = reflected
        self._commutative = commutative

    def _call_on(self, instance, args, kwargs):
        from ...wrapper_subclass import dispatch_torch_function
        torch_mod = compatibility_owner(jt)
        tensor_cls = torch_mod.Tensor
        if self._reflected:
            other = args[0]
            if isinstance(other, tensor_cls):
                public_fn = getattr(tensor_cls, self._public_name, None)
                call_args = (other, instance)
            elif self._commutative:
                public_fn = getattr(tensor_cls, self._public_name, None)
                call_args = (instance, other)
            else:
                public_fn = getattr(tensor_cls, self._method_name, None)
                call_args = (instance, other)
        else:
            public_fn = getattr(tensor_cls, self._public_name, None)
            call_args = (instance,) + args
        if public_fn is not None:
            handled, res = dispatch_torch_function(public_fn, call_args, kwargs)
            if handled:
                return res
        raw_base = _lookup_raw_mro_attr(tensor_cls, self._method_name)
        return raw_base(instance, *args, **kwargs)

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        return _BoundSubclassTFMethod(self, instance)

    def __call__(self, instance, *args, **kwargs):
        return self._call_on(instance, args, kwargs)


class _BoundSubclassTFMethod:
    __slots__ = ("_desc", "_instance")

    def __init__(self, desc, instance):
        self._desc = desc
        self._instance = instance

    def __call__(self, *args, **kwargs):
        return self._desc._call_on(self._instance, args, kwargs)


class _SubclassTFProperty:
    """Property descriptor dispatching Tensor property get/set through __torch_function__."""

    __slots__ = ("_name", "_raw_prop")

    def __init__(self, name, raw_prop):
        self._name = name
        self._raw_prop = raw_prop

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        from ...wrapper_subclass import dispatch_torch_function
        handled, res = dispatch_torch_function(self._raw_prop.__get__, (instance,), {})
        if handled:
            return res
        return self._raw_prop.__get__(instance, type(instance))

    def __set__(self, instance, value):
        setter = getattr(self._raw_prop, "__set__", None)
        if setter is None:
            raise AttributeError("attribute %r of %r objects is not writable" % (self._name, type(instance).__name__))
        from ...wrapper_subclass import dispatch_torch_function
        handled, _ = dispatch_torch_function(setter, (instance, value), {})
        if handled:
            return None
        setter(instance, value)


def _has_user_method_override(cls, name, base_tensor_type, var_type):
    for base in cls.__mro__:
        if base is base_tensor_type or base is var_type or base is object:
            break
        if name in base.__dict__:
            val = base.__dict__[name]
            if not isinstance(val, (_SubclassTFMethod, _SubclassTFProperty)):
                return True
    return False


def _collect_tensor_api(base_tensor_type, var_type):
    """Collect public methods, dunders, and Torch properties dynamically from Tensor's MRO."""
    methods = {}
    props = {}
    for dunder, spec in _DUNDER_TF_MAP.items():
        if _lookup_raw_mro_attr(base_tensor_type, dunder) is not None:
            methods[dunder] = spec
    seen = set()
    for base in base_tensor_type.__mro__:
        if base is object:
            break
        for name, raw in base.__dict__.items():
            if name in seen:
                continue
            if name in _TORCH_PUBLIC_PROPERTIES:
                seen.add(name)
                if isinstance(raw, property) or type(raw).__name__ == "getset_descriptor":
                    props[name] = raw
                continue
            if name.startswith("_"):
                continue
            seen.add(name)
            if name in _EXCLUDED_PUBLIC_METHODS:
                continue
            if isinstance(raw, (property, staticmethod, classmethod, type)):
                continue
            if type(raw).__name__ == "getset_descriptor":
                continue
            if callable(raw):
                methods[name] = (name, False, False)
    return methods, props


def ensure_subclass_tf_protocol(cls):
    """Install lightweight __torch_function__ method/property dispatchers on ordinary Tensor subclasses."""
    if "_frontend_backend" in cls.__dict__:
        return
    if cls.__dict__.get("_torch_compat_type", False):
        return
    if cls.__dict__.get("_torch_wrapper_protocol_installed", False):
        return
    if "__torch_dispatch__" in cls.__dict__:
        # PyTorch opts out only the inherited Tensor default, never a user
        # override. Inspect the raw classmethod without invoking descriptors.
        inherited = _lookup_raw_mro_attr(cls, "__torch_function__")
        if ("__torch_function__" not in cls.__dict__ and isinstance(inherited, classmethod)
                and inherited.__func__ is _tensor_torch_function):
            from ..cuda.api import _api_c_mod__disabled_torch_function_impl
            cls.__torch_function__ = staticmethod(_api_c_mod__disabled_torch_function_impl)
        return
    if "__tensor_flatten__" in cls.__dict__ or _lookup_raw_mro_attr(cls, "__torch_dispatch__") is not None:
        return
    backend = _lookup_raw_mro_attr(cls, "_frontend_backend")
    if backend is None or not issubclass(cls, backend.Var):
        return
    # Skip Parameter/Buffer subclasses whose __torch_function__ is the disabled sentinel,
    # and never invoke custom descriptors (e.g. one-shot __get__ switches) at class creation time.
    from ..cuda.api import _api_c_mod__disabled_torch_function_impl
    raw_tf = _lookup_raw_mro_attr(cls, "__torch_function__")
    if raw_tf is None or raw_tf is _api_c_mod__disabled_torch_function_impl:
        return
    if isinstance(raw_tf, staticmethod) and raw_tf.__func__ is _api_c_mod__disabled_torch_function_impl:
        return
    if (not isinstance(raw_tf, (classmethod, staticmethod))
            and not callable(raw_tf)
            and hasattr(raw_tf, "__get__")):
        return
    if cls.__dict__.get("_torch_subclass_tf_protocol_installed", False):
        return
    # If an ancestor already installed the subclass TF protocol, inherited methods/properties
    # already dispatch dynamically through type(self).__torch_function__.
    for ancestor in cls.__mro__[1:]:
        if ancestor.__dict__.get("_torch_subclass_tf_protocol_installed", False):
            cls._torch_subclass_tf_protocol_installed = True
            return
    torch_mod = compatibility_owner(backend)
    base_tensor_type = getattr(torch_mod, "Tensor", None)
    if base_tensor_type is None or cls is base_tensor_type:
        return
    var_type = backend.Var
    methods, props = _collect_tensor_api(base_tensor_type, var_type)
    for method_name, (public_name, reflected, commutative) in methods.items():
        if not _has_user_method_override(cls, method_name, base_tensor_type, var_type):
            setattr(cls, method_name, _SubclassTFMethod(
                method_name, public_name, reflected=reflected, commutative=commutative
            ))
    for prop_name, raw_prop in props.items():
        if not _has_user_method_override(cls, prop_name, base_tensor_type, var_type):
            setattr(cls, prop_name, _SubclassTFProperty(prop_name, raw_prop))
    cls._torch_subclass_tf_protocol_installed = True


def call_tensor_subclass(cls, super_call, construct_tensor, args, kwargs):
    """Construct a torch.Tensor subclass, filtering compat holder state and supporting Tensor.__new__."""
    cleaned_kwargs = _strip_private_holder_kwargs(kwargs)
    backend = _lookup_raw_mro_attr(cls, "_frontend_backend")
    if backend is not None and cls.__new__ is backend.Var.__new__:
        ensure_subclass_tf_protocol(cls)
        from ..cuda.api import DisableTorchFunctionSubclass
        with DisableTorchFunctionSubclass():
            result = construct_tensor(cls, backend, args, dict(cleaned_kwargs))
        if cls.__init__ is not backend.Var.__init__ and cls.__init__ is not object.__init__:
            cls.__init__(result, *args, **cleaned_kwargs)
        return result
    return super_call(*args, **cleaned_kwargs)
