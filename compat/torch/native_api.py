"""Explicit native mathematical delegates for the independent Torch frontend.

Each exported operation is a stable module object. Its implementation remains
the native backend's function, executed under the frontend's result-type and
autograd policy. Native-only utilities are not exposed through missing reads.
"""
import functools
from typing import Any
from ._dispatch_mode import _active_threads
from .api_delegates import bind_delegates
from .context import get_install_context
from .frontend import tensor_frontend, check_meta_binary_devices
from . import frontend as _frontend
from .fidelity import Fidelity, register_fidelity
from ..diagnostics import swallowed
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
    "asin": 41, "arcsin": 41, "acos": 42, "arccos": 42, "atan": 43, "arctan": 43,
    "sinh": 44, "cosh": 45, "asinh": 46, "arcsinh": 46, "acosh": 47, "arccosh": 47,
    "atanh": 48, "arctanh": 48, "erfinv": 49,
}

_EAGER_BINARY_OP_IDS = {
    "pow": 0, "atan2": 1, "arctan2": 1, "maximum": 6, "minimum": 7, "hypot": 8,
    "logaddexp": 9, "floor_divide": 10, "fmod": 11,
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
            "rfft2", "irfft2", "rfftn", "irfftn", "hfft", "ihfft", "hfft2", "ihfft2",
            "hfftn", "ihfftn", "fftshift", "ifftshift", "fftfreq", "rfftfreq"),
    "linalg": ("svd", "svdvals", "eig", "eigh", "eigvalsh", "inv", "inv_ex", "pinv",
               "matrix_power", "matrix_rank", "matrix_norm", "vector_norm", "norm",
               "cond", "det", "slogdet", "cholesky", "solve", "qr", "matrix_exp", "eigvals"),
}


_LINALG_OUT = frozenset({
    "linalg.inv", "linalg.eigvals", "linalg.matrix_power", "linalg.matrix_rank",
    "linalg.cond", "linalg.norm", "linalg.vector_norm", "linalg.matrix_norm",
    "linalg.svd", "linalg.svdvals",
})


_PLAIN_SCALAR_TYPES = frozenset((int, float, bool, str, type(None)))
def _is_plain_arg(value):
    return type(value) in (tuple, list) and len(value) <= 8 and all(type(e) in _PLAIN_SCALAR_TYPES for e in value)


def _first_tensor(values, var_type):
    for value in values:
        if isinstance(value, var_type):
            return value
        if isinstance(value, (tuple, list)):
            found = _first_tensor(value, var_type)
            if found is not None:
                return found
    return None


class NativeOperation:
    """An installation-independent identity for one native mathematical API."""

    _SPECIAL_OPS = frozenset((
        "pow", "prod", "rsqrt", "sqrt", "mul", "multiply", "sub", "subtract",
        "matmul", "bmm", "baddbmm", "squeeze", "maximum", "minimum", "lgamma", "index_select",
        "linalg.svd", "linalg.svdvals", "fft.fftfreq", "fft.rfftfreq", "unique", "unique_consecutive", "histc",
    ))

    _FAST_OP_KINDS = {
        "matmul": 1, "bmm": 2, "mul": 3, "multiply": 3,
        "sub": 4, "subtract": 4, "chunk": 5, "split": 6,
        "squeeze": 7, "unsqueeze": 8, "transpose": 9,
        "permute": 10, "reshape": 11, "gather": 12, "fft.rfft": 13, "fft.irfft": 14,
    }

    def __init__(self, name):
        self._operation_key = name
        self._is_plain = name not in self._SPECIAL_OPS
        self._eager_unary_id = _EAGER_UNARY_OP_IDS.get(name, -1)
        self._eager_binary_id = _EAGER_BINARY_OP_IDS.get(name, -1)
        self._fast_unary_ext_id = _FAST_UNARY_EXT_IDS.get(name, -1)
        self._fast_binary_ext_id = _FAST_BINARY_EXT_IDS.get(name, -1)
        kind = self._FAST_OP_KINDS.get(name, 0)
        if kind == 0:
            if self._eager_unary_id >= 0:
                kind = 100 + self._eager_unary_id
            elif self._eager_binary_id >= 0:
                kind = 200 + self._eager_binary_id
        self._fast_op_kind = kind
        self._is_atan2_hypot = name in ("atan2", "arctan2", "hypot")
        self._is_plain_kwargs = self._is_plain and name not in ("unsqueeze", "gather", "atan2", "arctan2", "hypot")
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
        if _active_threads and "." not in self._operation_key:
            from .wrapper_subclass import dispatch_public_op
            handled, res = dispatch_public_op(self._operation_key, args, kwargs, self)
            if handled:
                return res
        out_target = None
        if self._is_atan2_hypot and kwargs:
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
            if self._is_atan2_hypot and len(args) == 2:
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
        state = context.state
        tensor_type = state["Var"]
        plain_types = state.get("_plain_arg_types")
        if plain_types is None:
            plain_types = frozenset((tensor_type, state.get("Parameter"), jittor_mod.Var, int, float, bool, str, type(None)))
            state["_plain_arg_types"] = plain_types
        n_args = len(args)
        if ((type(args[0]) not in plain_types and not _is_plain_arg(args[0])) if (not kwargs and n_args == 1) else
                ((type(args[0]) not in plain_types and not _is_plain_arg(args[0])) or (type(args[1]) not in plain_types and not _is_plain_arg(args[1]))) if (not kwargs and n_args == 2) else
                (any(type(a) not in plain_types and not _is_plain_arg(a) for a in args) or (bool(kwargs) and any(type(v) not in plain_types and not _is_plain_arg(v) for v in kwargs.values())))):
            from .wrapper_subclass import dispatch_torch_function, dispatch_public_op
            handled, res = dispatch_torch_function(self, args, kwargs)
            if handled:
                return res
            if "." not in self._operation_key:
                handled, res = dispatch_public_op(self._operation_key, args, kwargs)
                if handled:
                    return res
        implementation = state["native_torch_operations"][self._operation_key]
        if self._fast_op_kind in (13, 14) and not getattr(self, "_fast_fft_bound", False):
            from .installers.numerical.signal import _bind_fast_fft_call
            _bind_fast_fft_call(self, jittor_mod, tensor_type, context, state, implementation)
        if self._is_plain and out_target is None and (
                not kwargs or (self._is_plain_kwargs and "input" not in kwargs and "out" not in kwargs)):
            if not kwargs:
                if self._operation_key == "gather" and n_args == 3:
                    native = getattr(implementation, "_native_gather", None)
                    if native is not None and _ordinary_gather_context():
                        result = native(*args, tensor_type)
                        if result is not NotImplemented:
                            return result
            nv = context.native_backend.Var
            source = (args[0] if (n_args and isinstance(args[0], nv)) else
                      args[1] if (n_args > 1 and isinstance(args[1], nv)) else
                      _first_tensor(args, nv))
            with tensor_frontend(tensor_type, like=source, default_placement=False):
                if isinstance(implementation, type) and issubclass(implementation, context.native_backend.Function):
                    implementation = implementation()
                return implementation(*args, **kwargs) if kwargs else implementation(*args)
        if kwargs and self._operation_key in ("unsqueeze", "pow", "rsqrt", "sqrt"):
            from .installers.tensor.method_api import _normalize_native_op_kwargs
            args, kwargs, out_target = _normalize_native_op_kwargs(
                self._operation_key, args, kwargs, out_target
            )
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
            with tensor_frontend(context.state["Var"], like=args[0], default_placement=False):
                return _method_prod(args[0], *args[1:], **kwargs)
        if self._operation_key == "kthvalue" and "out" in kwargs:
            out_target = kwargs.pop("out")
        elif self._operation_key == "gather" and kwargs:
            kwargs = dict(kwargs)
            out_target = kwargs.pop("out", None)
            kwargs.pop("sparse_grad", None)
        elif self._operation_key in ("matmul", "bmm", "baddbmm"):
            from .installers.tensor.method_api import _prepare_matmul_native_args
            args, kwargs, out_target, fast_val = _prepare_matmul_native_args(
                self._operation_key, args, kwargs, out_target, implementation, tensor_type)
            if fast_val is not None:
                return fast_val
        elif self._operation_key == "squeeze" and args and isinstance(args[0], context.state["Var"]):
            from .installers.tensor.method_api import _torch_squeeze
            return _torch_squeeze(*args, **kwargs)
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
        if kwargs and self._operation_key in _LINALG_OUT:
            out_target = kwargs.pop("out", None)
            if "input" in kwargs or "A" in kwargs:
                arg = "input" if "input" in kwargs else "A"
                if args or "x" in kwargs:
                    raise TypeError(f"{self._operation_key} received the input more than once")
                args = (kwargs.pop(arg),)
        if defaults and len(args) < 2:
            kwargs = dict(kwargs)
            for name, value in defaults.items():
                kwargs.setdefault(name, value)
        device = None
        frequency_factory = self._operation_key in ("fft.fftfreq", "fft.rfftfreq")
        if frequency_factory:
            device = kwargs.pop("device", None)
        if self._operation_key in ("sub", "subtract", "mul", "multiply") and len(args) >= 2:
            check_meta_binary_devices(args[0], args[1])
        unique_operation = self._operation_key in ("unique", "unique_consecutive")
        # A scalar tensor specifying the frequency count does not select the device.
        like = kwargs.get("out") if frequency_factory else _first_tensor(args, context.native_backend.Var)
        if like is None and isinstance(kwargs.get("input"), context.native_backend.Var):
            like = kwargs["input"]
        with tensor_frontend(context.state["Var"], device=device, like=like,
                             default_placement=(device is not None or frequency_factory)):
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
            if self._operation_key == "histc" and isinstance(like, context.state["Var"]):
                # Torch histc uses the input dtype, unlike native jt.histc's
                # float count result. Preserve the old native contract.
                result = result.cast(like.dtype)
            if (self._operation_key == "linalg.svd" and isinstance(result, tuple)
                    and len(result) == 3 and hasattr(result[1], "dtype")):
                from jittor._core.dtypes import dtype_name as _dt_name
                if _dt_name(result[1].dtype).startswith("complex"):
                    result = type(result)(result[0], result[1].real, result[2])
            if self._operation_key == "linalg.svdvals":
                from .installers.numerical.linalg import _real_spectrum
                result = _real_spectrum(result)
            if out_target is not None and self._operation_key in _LINALG_OUT:
                from .installers.numerical.linalg import _linalg_out
                return _linalg_out(self._operation_key.split(".")[1], out_target, result, like)
            if out_target is not None:
                if self._operation_key == "kthvalue":
                    from .installers.tensor.ordering import _write_ordering_out
                    if (not isinstance(out_target, (tuple, list)) or len(out_target) != 2
                            or not all(isinstance(t, jittor_mod.Var) for t in out_target)):
                        raise TypeError("kthvalue(): out must be a pair of tensors")
                    if not jittor_mod.flags.no_grad and any(t.requires_grad for t in (args[0], *out_target)):
                        raise RuntimeError("kthvalue(): out= does not support automatic differentiation")
                    return _write_ordering_out(
                        out_target, result.values, result.indices,
                        context.target_namespace.return_types.kthvalue_out, "kthvalue",
                    )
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
            if module_name != "fft" and not callable(implementation):
                continue
            key = module_name + "." + name
            api = _OPERATIONS[key]
            existing = vars(target_module).get(name)
            if existing is not None and existing is not implementation and existing is not api:
                continue
            if module_name == "fft":
                from .installers.numerical.fft import fft_delegate
                implementation = fft_delegate(name, native_module)
                if name not in target_module.__all__:
                    target_module.__all__ += (name,)
            delegates[key] = implementation
            setattr(target_module, name, api)
            register_fidelity("torch." + key, api, Fidelity.APPROXIMATE,
                              "Shared native implementation in an owned module and frontend scope; native dtype/backend limitations remain")
    # Keep NativeOperation's frontend scope and subclass dispatch while
    # validating Torch arguments before reaching the native shape kernels.
    from .installers.numerical.shape import flip, meshgrid, roll
    delegates.update(flip=flip, meshgrid=meshgrid, roll=roll)
    bind_delegates(context, "native_torch_operations", delegates)
    # Rebinding delegates on an already published namespace must not wrap
    # its C++ descriptors again. A view would call itself as its fallback.
    if not target._sealed:
        _install_cpp_fast_dispatch(context, target)
    # Version identity must not fall through to the backend after publication.
    reported_version = vars(target).get("__version__", getattr(target, "__jittor_version__", ""))
    target.__version__ = _TorchVersion(reported_version)
    target.__all__ = tuple(sorted(name for name in vars(target) if not name.startswith("_")))
    target._seal()


def _install_cpp_fast_dispatch(context, target):
    """Install C++ METH_FASTCALL dispatchers for hot Torch compat paths."""
    jt = context.native_backend
    core = getattr(jt, "core", None)
    if core is None:
        return
    tensor_type = context.state.get("Var")
    param_type = context.state.get("Parameter")
    if tensor_type is None:
        return
    from .amp import _autocast_state
    autocast_order = _autocast_state.order

    _plain_types = {tensor_type, jt.Var, int, float, bool, str, type(None)}
    if param_type is not None:
        _plain_types.add(param_type)

    def _has_non_plain(args, kwargs, _plain=_plain_types):
        for a in args:
            t = type(a)
            if t not in _plain:
                if t is tuple or t is list:
                    for e in a:
                        if type(e) not in _plain:
                            return True
                else:
                    return True
        if kwargs:
            for v in kwargs.values():
                t = type(v)
                if t not in _plain:
                    if t is tuple or t is list:
                        for e in v:
                            if type(e) not in _plain:
                                return True
                    else:
                        return True
        return False

    def _wrap_fallback(pub_ref, orig_fn, name=None):
        @functools.wraps(orig_fn)
        def _tf_fallback(*args, **kwargs):
            if _active_threads or _has_non_plain(args, kwargs):
                from .wrapper_subclass import dispatch_public_op, dispatch_torch_function
                if name is None:
                    # Functional adapters own the translation to ATen, e.g.
                    # embedding swaps the weight and indices arguments.
                    handled, res = dispatch_torch_function(pub_ref[0], args, kwargs)
                else:
                    handled, res = dispatch_public_op(name, args, kwargs, pub_ref[0])
                if handled:
                    return res
            return orig_fn(*args, **kwargs)
        return _tf_fallback

    def _sole_cuda_impl(op_name):
        try:
            from jittor._runtime import dispatch as _jt_dispatch
            entries = _jt_dispatch._kernels.get((op_name, "cuda"))
            if entries and len(entries) == 1:
                fn = getattr(entries[0], 'implementation', None)
                return getattr(fn, "__wrapped__", fn)
        except ImportError as exc:
            swallowed("torch/native_api.py _sole_cuda_impl", exc)
        return None

    # 1. Direct C++ METH_FASTCALL descriptors for Tensor view/shape methods
    install_views = getattr(core, "_install_fast_tensor_views", None)
    if install_views is not None:
        _view_pub_refs = {}
        for _vname in ("view", "reshape", "transpose", "permute", "unsqueeze", "squeeze", "contiguous", "expand"):
            _orig_v = getattr(tensor_type, _vname, None)
            if callable(_orig_v):
                _ref = [_orig_v]
                _view_pub_refs[_vname] = _ref
                setattr(tensor_type, _vname, _wrap_fallback(_ref, _orig_v, _vname))
        from jittor.ops.tensor_protocol import contiguous as native_contiguous
        install_views(tensor_type, param_type, vars(jt), native_contiguous)
        for _vname, _ref in _view_pub_refs.items():
            _ref[0] = getattr(tensor_type, _vname)

    # 2. Resolve cuBLAS / cuDNN / activation providers for registry-safe C++ checks
    cublas_mm = None
    cublas_bmm = None
    try:
        from jittor.nn.functional import matrix as _jt_matrix
        cublas_mm = getattr(_jt_matrix, "_cublas_matmul", None)
        cublas_bmm = getattr(_jt_matrix, "_cublas_batched_matmul", None)
    except ImportError as exc:
        swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)

    # 3. NativeOperation.__call__ C++ METH_FASTCALL dispatcher
    from .installers.numerical.signal import _prepare_fast_fft_ops
    _prepare_fast_fft_ops(_OPERATIONS, context, tensor_type)
    install_nop = getattr(core, "_install_fast_native_ops", None)
    if install_nop is not None:
        install_nop(NativeOperation, tensor_type, param_type, autocast_order,
                    cublas_mm, cublas_bmm, context.state)

    # 4. Tensor.__matmul__ C++ METH_FASTCALL descriptor
    make_tmm = getattr(core, "_make_fast_tensor_matmul", None)
    if make_tmm is not None and hasattr(tensor_type, "__matmul__"):
        from .installers.tensor.method_api import _wrap_matmul_fallback
        orig_tmm = _wrap_matmul_fallback(getattr(tensor_type, "__matmul__"))
        tmm_ref = [orig_tmm]
        tmm_fb = _wrap_fallback(tmm_ref, orig_tmm, "matmul")
        wrapped_tmm = make_tmm(
            tmm_fb, tensor_type, param_type, autocast_order, cublas_mm, cublas_bmm
        )
        tmm_ref[0] = wrapped_tmm
        tensor_type.__matmul__ = wrapped_tmm
        if hasattr(tensor_type, "matmul"):
            tensor_type.matmul = _wrap_matmul_fallback(tensor_type.matmul)

    # 5. Hot top-level torch.* C++ METH_FASTCALL wrappers
    # Note: torch.stack's Python fallback already dispatches __torch_function__.
    for attr_name, builder_name, need_tf in (
        ("add", "_make_fast_add", True),
        ("clamp", "_make_fast_clamp", True),
        ("where", "_make_fast_where", True),
        ("stack", "_make_fast_stack", True),
    ):
        builder = getattr(core, builder_name, None)
        orig = getattr(target, attr_name, None)
        if builder is not None and callable(orig):
            if need_tf:
                pub_ref = [orig]
                fb = _wrap_fallback(pub_ref, orig, attr_name)
                wrapped = builder(fb, tensor_type, param_type, autocast_order)
                pub_ref[0] = wrapped
            else:
                wrapped = builder(orig, tensor_type, param_type, autocast_order)
            setattr(target, attr_name, wrapped)
            if attr_name == "add" and "scan_torch_add" in context.state:
                context.state["scan_torch_add"] = wrapped
            if attr_name == "clamp" and hasattr(target, "clip"):
                setattr(target, "clip", wrapped)

    # 6. C++ grad-mode context managers (no_grad / enable_grad / inference_mode)
    make_gm = getattr(core, "_make_fast_grad_mode", None)
    if make_gm is not None:
        for attr_name, mode_id in (("no_grad", 0), ("enable_grad", 1), ("inference_mode", 2)):
            orig = getattr(target, attr_name, None)
            if callable(orig):
                fast_gm = make_gm(orig, mode_id)
                setattr(target, attr_name, fast_gm)
                if attr_name in ("no_grad", "enable_grad") and hasattr(target, "autograd"):
                    # The autograd installer publishes both aliases again on rebind.
                    setattr(target.autograd, attr_name, fast_gm)

    # 7. Direct C++ METH_FASTCALL Module.__call__ descriptor on torch.nn.Module
    nn_mod = getattr(target, "nn", None)
    nn_module_cls = getattr(nn_mod, "Module", None) if nn_mod is not None else None
    make_mc = getattr(core, "_make_fast_module_call", None)
    set_mc_bypass = getattr(core, "_set_module_call_bypass", None)
    if nn_module_cls is not None and make_mc is not None and set_mc_bypass is not None:
        from . import nn_frontend as _nn_frontend
        _nn_frontend._SET_MODULE_CALL_BYPASS = set_mc_bypass
        _nn_frontend._sync_module_call_bypass()
        nn_module_cls.__call__ = make_mc(nn_module_cls, _nn_frontend.module_call)

    # 8. Hot torch.nn.functional C++ METH_FASTCALL wrappers
    F = getattr(nn_mod, "functional", None) if nn_mod is not None else None
    if F is not None:
        # F.linear
        make_lin = getattr(core, "_make_fast_linear", None)
        orig_lin = getattr(F, "linear", None)
        if make_lin is not None and callable(orig_lin):
            lt_header = None
            lt_source = None
            try:
                from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as _lt_lin
                lt_header = getattr(_lt_lin, "_HEADER", None)
                lt_source = getattr(_lt_lin, "_source", None)
            except ImportError as exc:
                swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)
            F.linear = make_lin(orig_lin, tensor_type, param_type, autocast_order,
                                cublas_mm, lt_header, lt_source)
            if (getattr(jt.compiler, "has_rocm", False)
                    and hasattr(core, "_bind_rocm_decode_linear")
                    and getattr(nn_mod, "Linear", None) is not None):
                core._bind_rocm_decode_linear(F, F.linear, orig_lin, nn_mod.Linear)

        make_fn = getattr(core, "_make_fast_functional_dispatch", None)
        if make_fn is not None:
            res_offers = None
            try:
                from jittor.nn.functional import activation as _jt_act
                res_offers = getattr(_jt_act, "_RESIDUAL_OFFERS", None)
            except ImportError as exc:
                swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)
            gelu_train_impl = None
            try:
                from jittor.backends.cuda.kernels.nn import gelu_training_cuda as _gelu_tc
                fn_tc = getattr(_gelu_tc, "_gelu_training_cuda", None)
                gelu_train_impl = getattr(fn_tc, "__wrapped__", fn_tc)
            except ImportError as exc:
                swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)
            cudnn_conv2d_impl = None
            conv2d_allowed = ()
            conv1d_width_impl = None
            softmax_v1_impl = None
            rms_sr_extra = None
            try:
                from jittor.nn.backends import cudnn as _jt_cudnn
                fn_c2 = getattr(_jt_cudnn, "_try_cudnn_conv2d", None)
                cudnn_conv2d_impl = getattr(fn_c2, "__wrapped__", fn_c2)
            except ImportError as exc:
                swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)
            if cudnn_conv2d_impl is not None:
                allowed_list = [cudnn_conv2d_impl]
                for mod_path, attr in (
                    ("jittor.backends.cuda.kernels.nn.pointwise_pixel_cuda", "pointwise_pixel_cuda"),
                    ("jittor.nn.modules.depthwise", "_depthwise_nhwc"),
                    ("jittor.nn.modules.depthwise", "_depthwise_conv2d"),
                ):
                    try:
                        _m = __import__(mod_path, fromlist=[attr])
                        _fn = getattr(_m, attr, None)
                        _fn = getattr(_fn, "__wrapped__", _fn)
                        if _fn is not None:
                            allowed_list.append(_fn)
                    except ImportError as exc:
                        swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)
                conv2d_allowed = tuple(allowed_list)
            try:
                from jittor.nn.functional import convolution as _jt_conv_f
                _c1w = getattr(_jt_conv_f, "_conv1d_width", None)
                conv1d_width_impl = getattr(_c1w, "__wrapped__", _c1w)
            except ImportError as exc:
                swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)
            try:
                from jittor.backends.cuda.kernels.nn import softmax_cuda as _jt_sm_c
                _sm1 = getattr(_jt_sm_c, "_softmax_v1", None)
                softmax_v1_impl = getattr(_sm1, "__wrapped__", _sm1)
            except ImportError as exc:
                swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)
            try:
                from jittor.backends.cuda.kernels.nn import rms_norm_cuda as _jt_rms_c
                _rms_sr = getattr(_jt_rms_c, "_rms_norm_single_round_cuda", None)
                _rms_sr = getattr(_rms_sr, "__wrapped__", _rms_sr)
                _rms_src = getattr(_jt_rms_c, "_rms_norm_source", None)
                _rms_inf_fn = getattr(_jt_rms_c, "_rms_norm_cuda", None)
                _rms_inf = getattr(_rms_inf_fn, "__wrapped__", _rms_inf_fn)
                _rms_wl_fn = getattr(_jt_rms_c, "_rms_norm_weightless_cuda", None)
                _rms_wl = getattr(_rms_wl_fn, "__wrapped__", _rms_wl_fn)
                rms_sr_extra = (_rms_sr, _rms_src, _rms_inf, _rms_wl)
            except ImportError as exc:
                swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)
            gelu_inf_impl = _sole_cuda_impl("nn.gelu.inference")
            ln_inf_impl = None
            try:
                from jittor.backends.cuda.kernels.nn import layer_norm_cuda as _jt_ln_c
                _ln_ng = getattr(_jt_ln_c, "_layer_norm_no_grad_cuda", None)
                ln_inf_impl = getattr(_ln_ng, "__wrapped__", _ln_ng)
            except ImportError as exc:
                swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)
            if ln_inf_impl is None:
                ln_inf_impl = _sole_cuda_impl("nn.layer_norm.inference")
            silu_impl = None
            try:
                from jittor.backends.cuda.kernels.nn import silu_cuda as _jt_silu_c
                _sn = getattr(_jt_silu_c, "_silu_no_grad_cuda", None)
                silu_impl = getattr(_sn, "__wrapped__", _sn)
            except ImportError as exc:
                swallowed("torch/native_api.py _install_cpp_fast_dispatch", exc)
            cfg_conv = getattr(core, "_configure_compat_conv_fast", None)
            if cfg_conv is not None and cudnn_conv2d_impl is not None and conv2d_allowed:
                conv1d_cls = getattr(jt.nn, "Conv1d", None)
                conv1d_exec = getattr(conv1d_cls, "execute", None) if conv1d_cls is not None else None
                cfg_conv(conv1d_exec, conv2d_allowed, conv1d_width_impl)
            conv_extra = (cudnn_conv2d_impl, conv2d_allowed, conv1d_width_impl) if (cudnn_conv2d_impl and conv2d_allowed) else None

            extras = {
                "dropout": None, "relu": res_offers, "silu": (res_offers, silu_impl),
                "gelu": (res_offers, gelu_train_impl, gelu_inf_impl),
                "softmax": softmax_v1_impl, "log_softmax": softmax_v1_impl,
                "rms_norm": rms_sr_extra, "layer_norm": ln_inf_impl,
                "conv2d": conv_extra, "conv1d": conv_extra, "embedding": None,
            }
            for fname, extra in extras.items():
                orig_f = getattr(F, fname, None)
                if callable(orig_f):
                    f_ref = [orig_f]
                    f_fb = _wrap_fallback(f_ref, orig_f)
                    wrapped_f = make_fn(fname, f_fb, tensor_type, param_type,
                                        autocast_order, extra)
                    f_ref[0] = wrapped_f
                    if fname in ("conv1d", "conv2d"):
                        from .installers.nn import convolution
                        convolution._publish(target, fname, wrapped_f, replacing=orig_f)
                    else:
                        setattr(F, fname, wrapped_f)
    from .installers.tensor.subclass_support import enable_unbound_tensor_tf
    enable_unbound_tensor_tf(tensor_type)


__all__ = [*_NATIVE_NAMES, "NativeOperation", "operation", "install"]
