"""Explicit native mathematical delegates for the independent Torch frontend.

Each exported operation is a stable module object. Its implementation remains
the native backend's function, executed under the frontend's result-type and
autograd policy. Native-only utilities are not exposed through missing reads.
"""
from typing import Any
from .api_delegates import bind_delegates
from .context import get_install_context
from .frontend import tensor_frontend
from . import frontend as _frontend
from .fidelity import Fidelity, register_fidelity
from .amp import _preserve_autocast_arithmetic, _cuda_autocast_fp32_input

_JITTOR_MOD: Any = None
_GATHER_FRONTEND = tensor_frontend
_GATHER_PLACEMENT = _frontend._placement_request
_GATHER_DEFAULT_DEVICE = _frontend.default_device
_GATHER_DEVICE_CONTEXT = None


def _ordinary_gather_context():
    """The no-explicit-device context for a native, operand-placed gather."""
    if (tensor_frontend is not _GATHER_FRONTEND
            or _frontend._placement_request is not _GATHER_PLACEMENT
            or _frontend.default_device is not _GATHER_DEFAULT_DEVICE
            or _frontend._DEFAULT_DEVICE is not None):
        return False
    global _GATHER_DEVICE_CONTEXT
    if _GATHER_DEVICE_CONTEXT is None:
        from .types import active_device_context
        _GATHER_DEVICE_CONTEXT = active_device_context
    active = _frontend._active_device_context
    return (active is None or active is _GATHER_DEVICE_CONTEXT) and _GATHER_DEVICE_CONTEXT() is None
_CUDA_EAGER_UNARY: Any = None
_CUDA_EAGER_BINARY: Any = None
_BACKEND_UNARY_EXT_OP: Any = None
_BACKEND_BINARY_EXT_OP: Any = None
_CUDA_EAGER_PROBED: bool = False

_FAST_UNARY_EXT_IDS = {
    "log2": 3, "exp2": 4, "expm1": 5, "rsqrt": 7, "reciprocal": 8,
    "trunc": 21, "sign": 22, "deg2rad": 23, "rad2deg": 24,
    "lgamma": 25, "digamma": 26,
}

_FAST_BINARY_EXT_IDS = {
    "atan2": 1, "arctan2": 1, "hypot": 8, "logaddexp": 9,
}

_EAGER_UNARY_OP_IDS = {
    "exp": 0, "log": 1, "log1p": 2, "log2": 3, "exp2": 4, "expm1": 5,
    "sqrt": 6, "rsqrt": 7, "reciprocal": 8, "abs": 9, "negative": 10,
    "neg": 10, "sin": 11, "cos": 12, "tan": 13, "tanh": 14, "sigmoid": 15,
    "relu": 16, "erf": 17, "floor": 18, "ceil": 19, "round": 20, "trunc": 21,
    "sign": 22, "deg2rad": 23, "rad2deg": 24, "lgamma": 25, "digamma": 26,
}

_EAGER_BINARY_OP_IDS = {
    "pow": 0, "atan2": 1, "arctan2": 1, "maximum": 6, "minimum": 7, "hypot": 8,
    "logaddexp": 9,
}


_NATIVE_NAMES = (
    "acos", "acosh", "arccos", "arccosh", "arcsin", "arcsinh", "arctan",
    "arctan2", "arctanh", "asin", "asinh", "atan", "atan2", "atanh",
    "atleast_1d", "atleast_2d", "atleast_3d", "baddbmm", "bitwise_and",
    "bitwise_not", "bitwise_or", "bitwise_xor", "block_diag", "bmm",
    "cartesian_prod", "ceil", "chunk", "cos", "cosh", "cross", "ctc_loss",
    "cummax", "cummin", "deg2rad", "detach", "diag", "digamma",
    "einsum", "erf", "erfinv", "exp", "expm1", "flatten", "flip",
    "floor", "floor_divide", "fmod", "gather", "greater", "greater_equal", "histc",
    "hypot", "igamma", "index_add", "index_fill", "isfinite", "isinf",
    "isnan", "isneginf", "isposinf", "kthvalue", "less", "less_equal",
    "lgamma", "log", "log2", "logical_and", "logical_not", "logical_or",
    "logical_xor", "matmul", "maximum", "mean", "meshgrid", "minimum",
    "mul", "multiply", "negative", "permute", "pow", "prod", "rad2deg",
    "reshape", "roll", "round", "rsqrt", "scatter", "scatter_add",
    "scatter_reduce", "searchsorted", "sigmoid", "sin", "sinc", "sinh", "split",
    "sqrt", "squeeze", "sub", "subtract", "t", "tan", "tanh", "transpose",
    "unbind", "unique", "unique_consecutive", "unsqueeze",
)

_NATIVE_MODULE_NAMES = {
    "fft": ("fft", "ifft", "fft2", "ifft2", "fftn", "ifftn", "rfft", "irfft",
            "fftshift", "ifftshift", "fftfreq", "rfftfreq"),
    "linalg": ("svd", "svdvals", "eig", "eigh", "eigvalsh", "inv", "inv_ex", "pinv",
               "matrix_power", "matrix_rank", "matrix_norm", "vector_norm", "norm",
               "cond", "det", "slogdet", "cholesky", "solve", "qr", "matrix_exp", "eigvals"),
}


class NativeOperation:
    """An installation-independent identity for one native mathematical API."""

    _SPECIAL_OPS = frozenset((
        "pow", "prod", "rsqrt", "sqrt", "mul", "multiply", "sub", "subtract",
        "bmm", "maximum", "minimum", "lgamma", "index_select",
        "linalg.svd", "fft.fftfreq", "fft.rfftfreq", "unique", "unique_consecutive", "histc",
    ))

    def __init__(self, name):
        self._operation_key = name
        self._is_plain = name not in self._SPECIAL_OPS
        self._eager_unary_id = _EAGER_UNARY_OP_IDS.get(name, -1)
        self._eager_binary_id = _EAGER_BINARY_OP_IDS.get(name, -1)
        self._fast_unary_ext_id = _FAST_UNARY_EXT_IDS.get(name, -1)
        self._fast_binary_ext_id = _FAST_BINARY_EXT_IDS.get(name, -1)
        self.__name__ = self.__qualname__ = name.replace(".", "_")
        self.__module__ = __name__
        self.__doc__ = "Native %s under the active Torch frontend policy." % name

    #: Where torch's default differs from the native one. ``linalg.svd``
    #: returns the full decomposition unless asked otherwise; jittor's returns
    #: the thin one. Forwarding without this, ``torch.linalg.svd(B)`` on a
    #: 5x3 input answered with a (5,3) ``U`` where torch and numpy both give
    #: (5,5) -- a quietly different answer, not an error.
    _TORCH_DEFAULTS = {"linalg.svd": {"full_matrices": True}}

    def __call__(self, *args, **kwargs):
        global _JITTOR_MOD, _CUDA_EAGER_UNARY, _CUDA_EAGER_BINARY, _BACKEND_UNARY_EXT_OP, _BACKEND_BINARY_EXT_OP, _CUDA_EAGER_PROBED
        out_target = None
        if self._operation_key in ("atan2", "arctan2", "hypot") and kwargs:
            kwargs = dict(kwargs)
            out_target = kwargs.pop("out", None)
            native_names = ("y", "x") if self._operation_key != "hypot" else ("a", "b")
            for position, (torch_name, native_name) in enumerate(zip(("input", "other"), native_names)):
                for kname in (torch_name, native_name):
                    if kname in kwargs:
                        if len(args) > position:
                            raise TypeError("%s received %s more than once" % (self._operation_key, kname))
                        if len(args) == position:
                            args += (kwargs.pop(kname),)
        if not kwargs:
            if not _CUDA_EAGER_PROBED:
                jittor_mod = _JITTOR_MOD
                if jittor_mod is None:
                    import jittor as jittor_mod
                    _JITTOR_MOD = jittor_mod
                from jittor._runtime.dispatch import backend_op
                _CUDA_EAGER_UNARY = getattr(jittor_mod.core, "_cuda_eager_unary", None)
                _CUDA_EAGER_BINARY = getattr(jittor_mod.core, "_cuda_eager_binary", None)
                _BACKEND_UNARY_EXT_OP = backend_op("unary_ext")
                _BACKEND_BINARY_EXT_OP = backend_op("binary_ext")
                _CUDA_EAGER_PROBED = True
            if self._operation_key in ("atan2", "arctan2", "hypot") and len(args) == 2:
                a0, a1 = args
                if (not getattr(a0, "_torch_wrapper_meta", None)
                        and not getattr(a1, "_torch_wrapper_meta", None)
                        and (hasattr(a0, "dtype") or hasattr(a1, "dtype"))):
                    from jittor._core.dtypes import dtype_name as _dt_name
                    d0 = _dt_name(a0.dtype) if hasattr(a0, "dtype") else None
                    d1 = _dt_name(a1.dtype) if hasattr(a1, "dtype") else None
                    if d0 != d1 or d0 not in ("float16", "bfloat16", "float32", "float64"):
                        from .installers.core import _promote_to_float_dtype
                        target_dn = _promote_to_float_dtype(a0, a1)
                        if d0 is not None and d0 != target_dn:
                            a0 = a0.cast(target_dn)
                        if d1 is not None and d1 != target_dn:
                            a1 = a1.cast(target_dn)
                        args = (a0, a1)
            if self._operation_key == "lgamma" and len(args) == 1:
                x0 = args[0]
                if hasattr(x0, "dtype"):
                    from jittor._core.dtypes import dtype_name as _dt_name
                    if not _dt_name(x0.dtype).startswith(("float", "bfloat", "complex")):
                        args = (x0.cast("float32"),)
            if out_target is None:
                if self._fast_unary_ext_id >= 0 and len(args) == 1 and _BACKEND_UNARY_EXT_OP is not None:
                    res = _BACKEND_UNARY_EXT_OP(args[0], self._fast_unary_ext_id, 0.0, 0.0, 0)
                    if res is not None:
                        return res
                elif self._fast_binary_ext_id >= 0 and len(args) == 2 and _BACKEND_BINARY_EXT_OP is not None:
                    res = _BACKEND_BINARY_EXT_OP(args[0], args[1], self._fast_binary_ext_id)
                    if res is not None:
                        return res
                if self._eager_unary_id >= 0 and len(args) == 1 and _CUDA_EAGER_UNARY is not None:
                    res = _CUDA_EAGER_UNARY(args[0], self._eager_unary_id)
                    if res is not None:
                        return res
                elif self._eager_binary_id >= 0 and len(args) == 2 and _CUDA_EAGER_BINARY is not None:
                    res = _CUDA_EAGER_BINARY(args[0], args[1], self._eager_binary_id)
                    if res is not None:
                        return res
        jittor_mod = _JITTOR_MOD
        if jittor_mod is None:
            import jittor as jittor_mod
            _JITTOR_MOD = jittor_mod
        context = get_install_context(jittor_mod)
        tensor_type = context.state["Var"]
        param_type = context.state.get("Parameter")
        plain_types = (tensor_type, param_type, jittor_mod.Var, int, float, bool, str, type(None))
        if (any(type(a) not in plain_types for a in args)
                or (kwargs and any(type(v) not in plain_types for v in kwargs.values()))):
            from .wrapper_subclass import dispatch_torch_function, dispatch_torch_dispatch
            handled, res = dispatch_torch_function(self, args, kwargs)
            if handled:
                return res
            if "." not in self._operation_key:
                aten_op = getattr(context.target_namespace.ops.aten, self._operation_key).default
                handled, res = dispatch_torch_dispatch(aten_op, args, kwargs)
                if handled:
                    return res
        implementation = context.state["native_torch_operations"][self._operation_key]
        if self._is_plain and not kwargs and out_target is None:
            if self._operation_key == "gather" and len(args) == 3:
                native = getattr(implementation, "_native_gather", None)
                if native is not None and _ordinary_gather_context():
                    result = native(*args, context.state["Var"])
                    if result is not NotImplemented:
                        return result
            if self._operation_key == "matmul" and len(args) == 2:
                direct = getattr(implementation, "_frontend_batched_matmul", None)
                if direct is not None:
                    value = direct(*args, context.state["Var"])
                    if value is not None:
                        return value
            with tensor_frontend(context.state["Var"]):
                if isinstance(implementation, type) and issubclass(implementation, context.native_backend.Function):
                    implementation = implementation()
                return implementation(*args)
        if self._operation_key in ("pow", "rsqrt", "sqrt") and kwargs:
            kwargs = dict(kwargs)
            out_target = kwargs.pop("out", None)
            if "input" in kwargs:
                if args or "x" in kwargs:
                    raise TypeError("%s received input more than once" % self._operation_key)
                args = (kwargs.pop("input"),)
        if self._operation_key == "pow" and "exponent" in kwargs:
            if len(args) > 1 or "y" in kwargs:
                raise TypeError("pow received exponent more than once")
            kwargs = dict(kwargs)
            if args:
                args += (kwargs.pop("exponent"),)
            else:
                kwargs["y"] = kwargs.pop("exponent")
        if self._operation_key in ("mul", "multiply"):
            kwargs = dict(kwargs)
            out_target = kwargs.pop("out", None)
            for position, name in enumerate(("input", "other")):
                if name in kwargs:
                    if len(args) > position:
                        raise TypeError("%s received %s more than once" % (self._operation_key, name))
                    if len(args) == position:
                        args += (kwargs.pop(name),)
            if len(args) == 2 and not kwargs:
                from .installers.tensor.method_api import _tensor_mul
                left, right = args
                res = None
                if isinstance(left, context.state["Var"]):
                    res = _tensor_mul(left, right)
                elif isinstance(right, context.state["Var"]):
                    res = _tensor_mul(right, left)
                if res is not None:
                    if out_target is not None:
                        if tuple(out_target.shape) != tuple(res.shape):
                            out_target.assign(res.cast(out_target.dtype))
                        else:
                            out_target.copy_(res)
                        return out_target
                    return res
        if "input" in kwargs and not args:
            # torch names the first operand ``input`` and accepts it by keyword
            # (``torch.prod(input=x, dim=0)``); the native
            # functions name it differently, so pass it positionally.
            kwargs = dict(kwargs)
            args = (kwargs.pop("input"),)
        if self._operation_key == "prod" and args and isinstance(args[0], context.state["Var"]):
            from .installers.tensor.shape_api import _method_prod
            with tensor_frontend(context.state["Var"]):
                return _method_prod(args[0], *args[1:], **kwargs)
        if self._operation_key == "gather" and kwargs:
            kwargs = dict(kwargs)
            out_target = kwargs.pop("out", None)
            kwargs.pop("sparse_grad", None)
        elif self._operation_key == "bmm" and kwargs:
            kwargs = dict(kwargs)
            out_target = kwargs.pop("out", None)
            for position, name in enumerate(("input", "mat2")):
                if name in kwargs:
                    if len(args) > position:
                        raise TypeError("bmm received %s more than once" % name)
                    if len(args) == position:
                        args += (kwargs.pop(name),)
        elif self._operation_key in ("maximum", "minimum") and kwargs:
            kwargs = dict(kwargs)
            out_target = kwargs.pop("out", None)
            for position, name in enumerate(("input", "other")):
                if name in kwargs:
                    if len(args) > position:
                        raise TypeError("%s received %s more than once" % (self._operation_key, name))
                    if len(args) == position:
                        args += (kwargs.pop(name),)
        elif self._operation_key == "lgamma":
            if kwargs:
                kwargs = dict(kwargs)
                out_target = kwargs.pop("out", None)
            if args and hasattr(args[0], "dtype"):
                from jittor._core.dtypes import dtype_name as _dt_name
                if not _dt_name(args[0].dtype).startswith(("float", "bfloat", "complex")):
                    args = (args[0].cast("float32"),) + args[1:]
        elif self._operation_key == "index_select":
            if kwargs:
                kwargs = dict(kwargs)
                out_target = kwargs.pop("out", None)
                if "index" in kwargs and "indices" not in kwargs:
                    kwargs["indices"] = kwargs.pop("index")
                for position, name in enumerate(("input", "dim", "indices")):
                    if name in kwargs and len(args) == position:
                        args += (kwargs.pop(name),)
            if len(args) >= 3 and hasattr(args[2], "ndim") and args[2].ndim == 0:
                args = (args[0], args[1], args[2].reshape((1,))) + args[3:]
        defaults = self._TORCH_DEFAULTS.get(self._operation_key)
        if defaults:
            kwargs = dict(kwargs)
            for name, value in defaults.items():
                kwargs.setdefault(name, value)
        device = None
        if self._operation_key in ("fft.fftfreq", "fft.rfftfreq"):
            kwargs = dict(kwargs)
            device = kwargs.pop("device", None)
        unique_operation = self._operation_key in ("unique", "unique_consecutive")
        histogram_operation = self._operation_key == "histc"
        source = (args[0] if args else kwargs.get("input")) if (unique_operation or histogram_operation) else None
        # Histc builds its count accumulator internally; it follows the input
        # device rather than the ambient factory default (CPU in Torch mode).
        with tensor_frontend(context.state["Var"], device=device, like=source):
            if isinstance(implementation, type) and issubclass(implementation, context.native_backend.Function):
                implementation = implementation()
            if self._operation_key in ("pow", "rsqrt", "sqrt", "mul", "multiply", "sub", "subtract") and _preserve_autocast_arithmetic():
                if self._operation_key in ("pow", "rsqrt"):
                    args = tuple(_cuda_autocast_fp32_input(value) for value in args)
                    kwargs = {name: _cuda_autocast_fp32_input(value) for name, value in kwargs.items()}
                with jittor_mod.flag_scope(amp_reg=jittor_mod.amp_flags.disabled):
                    result = implementation(*args, **kwargs)
                if out_target is not None:
                    if tuple(out_target.shape) != tuple(result.shape):
                        out_target.assign(result.cast(out_target.dtype))
                    else:
                        out_target.copy_(result)
                    return out_target
                return result
            if unique_operation:
                if self._operation_key == "unique_consecutive" and args:
                    # The native implementation builds its run mask with
                    # ``jt.concat``, which allocates through the *ambient*
                    # placement. Switch the frontend scope to the input's own
                    # device for this call and restore it afterwards.
                    first = args[0]
                    backend = int(first.placement_backend) if isinstance(first, context.state["Var"]) else -1
                    if backend >= 0:
                        token = jittor_mod.core._set_tensor_placement(
                            backend, max(int(first.device_id), 0))
                        try:
                            result = implementation(*args, **kwargs)
                        finally:
                            jittor_mod.core._reset_tensor_placement(token)
                    else:
                        result = implementation(*args, **kwargs)
                else:
                    result = implementation(*args, **kwargs)
                # Torch always represents inverse indices and counts as int64.
                if isinstance(result, tuple):
                    result = (result[0],) + tuple(value.int64() for value in result[1:])
                return result
            result = implementation(*args, **kwargs)
            if histogram_operation and isinstance(source, context.state["Var"]):
                # Torch histc uses the input dtype, unlike native jt.histc's
                # float count result. Preserve the old native contract.
                result = result.cast(source.dtype)
            if (self._operation_key == "linalg.svd" and isinstance(result, tuple)
                    and len(result) == 3 and hasattr(result[1], "dtype")):
                from jittor._core.dtypes import dtype_name as _dt_name
                if _dt_name(result[1].dtype).startswith("complex"):
                    result = type(result)(result[0], result[1].real, result[2])
            if out_target is not None:
                if self._operation_key in ("atan2", "arctan2", "hypot"):
                    from .installers.core import _write_tensor_out
                    return _write_tensor_out(out_target, result, self._operation_key, inputs=args)
                if tuple(out_target.shape) != tuple(result.shape):
                    out_target.assign(result.cast(out_target.dtype))
                else:
                    out_target.copy_(result)
                return out_target
            return result

    def __reduce__(self):
        return operation, (self._operation_key,)


def tensor_rsqrt(input):
    return operation("rsqrt")(input)


def tensor_unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None):
    return operation("unique")(
        input,
        sorted=sorted,
        return_inverse=return_inverse,
        return_counts=return_counts,
        dim=dim,
    )


_OPERATIONS = {name: NativeOperation(name) for name in _NATIVE_NAMES}
_OPERATIONS.update((module + "." + name, NativeOperation(module + "." + name))
                   for module, names in _NATIVE_MODULE_NAMES.items() for name in names)
globals().update((value.__name__, value) for value in _OPERATIONS.values())


def operation(name):
    return _OPERATIONS[name]


def install(context):
    """Fill declared native-backed APIs, then close the bootstrap-only fallback."""
    from .core_install_api import _TorchVersion
    from .namespace import TorchNamespace
    target = context.target_namespace
    if not isinstance(target, TorchNamespace):
        return
    delegates = dict(context.state.get("native_torch_operations", {}))
    for name in _NATIVE_NAMES:
        implementation = getattr(context.native_backend, name, None)
        if callable(implementation):
            delegates[name] = implementation
        if name in vars(target):
            continue
        if callable(implementation):
            api = _OPERATIONS[name]
            setattr(target, name, api)
            register_fidelity("torch." + name, api, Fidelity.APPROXIMATE,
                              "Native mathematics with frontend result types; native signatures, dtype and edge-case limitations apply")
    for module_name, names in _NATIVE_MODULE_NAMES.items():
        target_module = vars(target).get(module_name)
        native_module = getattr(context.native_backend, module_name, None)
        if target_module is None or native_module is None:
            continue
        if target_module is native_module:
            raise RuntimeError("independent Torch module aliases native " + module_name)
        for name in names:
            implementation = getattr(native_module, name, None)
            if not callable(implementation):
                continue
            key = module_name + "." + name
            api = _OPERATIONS[key]
            existing = vars(target_module).get(name)
            if existing is not None and existing is not implementation and existing is not api:
                continue
            delegates[key] = implementation
            setattr(target_module, name, api)
            register_fidelity("torch." + key, api, Fidelity.APPROXIMATE,
                              "Shared native implementation in an owned module and frontend scope; native dtype/backend limitations remain")
    bind_delegates(context, "native_torch_operations", delegates)
    # Version identity must not fall through to the backend after publication.
    reported_version = vars(target).get("__version__", getattr(target, "__jittor_version__", ""))
    target.__version__ = _TorchVersion(reported_version)
    target.__all__ = tuple(sorted(name for name in vars(target) if not name.startswith("_")))
    target._seal()


__all__ = [*_NATIVE_NAMES, "NativeOperation", "operation", "install"]
