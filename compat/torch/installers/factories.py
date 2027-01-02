"""Torch-compatible tensor factories.

Jittor's constructors take a shape and a dtype; torch's take a shape and half a
dozen kwargs about where the result should live and whether it records a
gradient. This module wraps the former into the latter, and does the same for
the random samplers, whose torch signatures carry a ``generator=``.

Split out of the tensor installer, which it runs as part of.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core import var as _native_creation
from jittor.ops import random as _native_random, shape_ops as _native_shape_ops
from jittor._runtime.dispatch import backend_op

_BACKEND_SHAPE = backend_op("shape")

import functools
import inspect
import math
from .._dispatch_mode import _active_threads
from ..context import get_install_context, InstallContext
from ..tensor_state import _CONTEXT_CACHE
from ..api_delegates import bind_delegates

import jittor as jt
import numpy as np

from ..types import (
    _device_is_cpu, _device_is_cuda, _dtype_to_str,
    _make_cpu_resident, _make_cuda_resident, active_device_context,
    device as _Device, dtype as _Dtype, in_meta_device_context,
)
from ..nested import _TorchSize, _torch_register_leaf
from ..tensor_layout import (
    CHANNELS_LAST, CHANNELS_LAST_3D, CONTIGUOUS_FORMAT, PRESERVE_FORMAT,
    _is_contiguous_for_order, channels_last_3d_strides, channels_last_strides,
    empty_channels_last, empty_channels_last_3d,
)
from ..fidelity import Fidelity, register_fidelity
from ...diagnostics import EXPECTED, swallowed
from ...transaction import set_flag


def _set_use_cuda():
    """Turn CUDA on for a torch-requested device, reversibly during install."""
    set_flag(jt.flags, "use_cuda", 1)


#: Every factory published through `_invoke_factory`, which is what carries a
#: `device=` into the native placement scope. A name that `_wrap_constructors`
#: adapts but that is missing here reaches `_constructor_adapter` directly,
#: and that function *drops* `device` (it is in `_DROP`) on the assumption
#: that the placement is already established -- so the tensor would be built
#: on the ambient device with no error.
#:
#: `eye` is deliberately **not** here: its owner is
#: `installers.numerical.eye`, which `_bind_missing` publishes as the module
#: level `torch.eye` and which `test_torch_numerical_fidelity` pins by
#: identity. Routing it through this module would rebind `torch.eye` to a
#: wrapper and break that ownership, so `device=` is honoured in the owner
#: instead -- it enters its own `tensor_frontend(..., device=device)`.
_FACTORY_NAMES = (
    "arange", "bernoulli", "empty", "empty_like", "full", "full_like",
    "linspace", "logspace", "multinomial", "normal", "ones", "ones_like", "rand",
    "rand_like", "randint", "randn", "randn_like", "randperm", "tril",
    "triu", "zeros", "zeros_like",
)
_FACTORY_FIDELITY_DETAIL = (
    "supports Jittor-backed tensor construction but approximates or omits "
    "some Torch layout, pin-memory, out, or generator-state semantics"
)
_EMPTY_LIKE_FIDELITY_DETAIL = (
    "preserves shape, dtype, device, leaf-gradient options and dense storage order. "
    "It honors contiguous_format and channels_last_3d. Pin-memory options are approximate."
)


def _is_meta_device_request(value):
    """Whether a ``device=`` argument names the meta device.

    Metadata-only native Vars own shapes and dtypes without an allocation.
    They do not borrow CPU storage or report a physical backend.
    """
    if value is None:
        return False
    name = getattr(value, "type", None)
    if name is None:
        name = str(value).split(":", 1)[0]
    return name == "meta"


_TENSOR_FRONTEND = None


def _native_accepts_dtype(original):
    try:
        signature = inspect.signature(original)
        return ("dtype" in signature.parameters or any(
            p.kind == p.VAR_KEYWORD for p in signature.parameters.values()))
    except (ValueError, TypeError):
        return True


_STOCK_FACTORY_SPECS = {
    "arange": (_native_random.arange, _native_accepts_dtype(_native_random.arange)),
    "ones": (_native_creation.ones, _native_accepts_dtype(_native_creation.ones)),
    "full": (_native_creation.full, _native_accepts_dtype(_native_creation.full)),
    "empty": (_native_creation.empty, _native_accepts_dtype(_native_creation.empty)),
    "zeros": (_native_creation.zeros, _native_accepts_dtype(_native_creation.zeros)),
    "zeros_like": (_native_creation.zeros_like, _native_accepts_dtype(_native_creation.zeros_like)),
    "ones_like": (_native_creation.ones_like, _native_accepts_dtype(_native_creation.ones_like)),
    "full_like": (_native_creation.full_like, _native_accepts_dtype(_native_creation.full_like)),
    "tril": (_native_shape_ops.tril, _native_accepts_dtype(_native_shape_ops.tril)),
    "triu": (_native_shape_ops.triu, _native_accepts_dtype(_native_shape_ops.triu)),
}


def _is_stock_constructor_partial(name, implementation):
    spec = _STOCK_FACTORY_SPECS.get(name)
    if spec is None or type(implementation) is not functools.partial:
        return False
    native, accepts_dtype = spec
    pargs = implementation.args
    return (
        implementation.func is _constructor_adapter
        and len(pargs) == 3
        and type(pargs[0]) is str and pargs[0] == name
        and pargs[1] is native
        and pargs[2] is accepts_dtype
        and not implementation.keywords
    )


_SIZE_FACTORIES = frozenset(("ones", "zeros", "empty", "full"))
_FAST_SIZE_DTYPES = frozenset(("float16", "bfloat16", "float32", "float64",
                               "int64", "int32", "int16", "int8", "uint8", "bool"))


def _plain_dimensions(args):
    """Return exact integer sizes, deferring tensor and NumPy coercion to the adapter."""
    shape = args
    if len(args) == 1:
        first = args[0]
        if type(first) is tuple or type(first) is list or isinstance(first, jt.NanoVector):
            shape = first
    for dim in shape:
        if type(dim) is not int:
            return None
        if dim < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {dim}")
    return shape


def _plain_size_result(name, native, namespace, args, kwargs, full_dtype):
    """Construct a fresh stopped leaf inside the caller's placement scope."""
    if not args or kwargs.get("requires_grad", False) is not False:
        return None
    if name == "full":
        # full() already validated the scalar. Keep wide/complex values on
        # the adapter's precise ArrayOp path and all optional policies there.
        if (full_dtype is None or full_dtype == "float64" or kwargs["pin_memory"]
                or kwargs["layout"] is not None or type(kwargs["fill_value"]) not in (int, float, bool)):
            return None
    elif kwargs and not kwargs.keys() <= _EMPTY_FAST_KWARGS:
        return None
    shape = _plain_dimensions(args)
    if shape is None:
        return None
    dtype = full_dtype
    if dtype is None:
        requested = kwargs.get("dtype")
        if requested is None:
            requested = namespace.get_default_dtype()
        if type(requested) is _Dtype:
            dtype = requested.name
        elif type(requested) is str:
            dtype = requested
        else:
            return None
    if dtype not in _FAST_SIZE_DTYPES:
        return None
    if name == "full":
        out = native(shape, kwargs["fill_value"], dtype=dtype)
    else:
        out = native(*shape, dtype=dtype)
    # No input Var can alias this holder. Stopping the fresh result in
    # place avoids creating a second holder through detach().
    out._jittor_torch_ext_mutable = True
    if name == "empty":
        out.requires_grad_(False)
    else:
        out.stop_grad()
    return out


_EMPTY_OUT_ALLOWED_KWARGS = frozenset((
    "out", "dtype", "device", "layout", "requires_grad",
    "pin_memory", "memory_format", "size",
))


def _normalize_empty_out_shape(args, kwargs, is_meta):
    raw = args
    if not raw:
        if "size" not in kwargs:
            return ()
        sz = kwargs["size"]
        raw = sz if isinstance(sz, (tuple, list, jt.NanoVector)) else (sz,)
    elif len(raw) == 1 and isinstance(raw[0], (tuple, list, jt.NanoVector)):
        raw = raw[0]
    if is_meta:
        dims = tuple(_meta_int_dim(d) for d in raw)
    else:
        coerced = tuple(_shape_arg(d) for d in raw)
        dims = tuple(int(d) if isinstance(d, (bool, np.bool_)) else d for d in coerced)
    for d in dims:
        if type(d) is not int:
            raise TypeError(f"empty(): dimension must be an integer, not {type(d).__name__}")
        if d < 0:
            raise RuntimeError("Trying to create tensor with negative dimension")
    return dims


def _validate_empty_out_memory_format(out, shape, memory_format):
    if memory_format is CONTIGUOUS_FORMAT:
        order = tuple(range(len(shape) - 1, -1, -1))
    elif memory_format is CHANNELS_LAST:
        channels_last_strides(shape)
        order = (1, 3, 2, 0)
    elif memory_format is CHANNELS_LAST_3D:
        channels_last_3d_strides(shape)
        order = (1, 4, 3, 2, 0)
    else:
        raise NotImplementedError(f"empty(): unsupported memory_format={memory_format!r} with out=")
    if not _is_contiguous_for_order(shape, out.stride(), order):
        raise NotImplementedError(f"empty(): memory_format={memory_format!r} does not match out storage")


def _size_out(name, args, kwargs, context):
    out = kwargs["out"]
    namespace = context.target_namespace
    requires_grad = kwargs.get("requires_grad", False)
    if not isinstance(requires_grad, bool):
        raise TypeError(
            f"{name}(): argument 'requires_grad' must be bool, not {type(requires_grad).__name__}"
        )
    pin_memory = kwargs.get("pin_memory", False)
    if not isinstance(pin_memory, bool):
        raise TypeError(
            f"{name}(): argument 'pin_memory' must be bool, not {type(pin_memory).__name__}"
        )
    layout = kwargs.get("layout")
    if layout is not None and layout != namespace.strided:
        raise NotImplementedError(f"{name}(...) is not implemented for layout {layout}")
    _validate_factory_out(namespace, name, out, kwargs.get("dtype"), kwargs.get("device"))
    if name == "empty" and kwargs.keys() <= _EMPTY_OUT_ALLOWED_KWARGS:
        is_meta = getattr(out, "is_meta", False) or getattr(out, "_is_meta", False)
        if is_meta and pin_memory:
            raise RuntimeError("Cannot create pinned tensor on meta device")
        target_shape = _normalize_empty_out_shape(args, kwargs, is_meta)
        if tuple(out.shape) != target_shape:
            raise NotImplementedError(f"{name}(): resizing out storage is not supported")
        memory_format = kwargs.get("memory_format")
        if memory_format is not None:
            _validate_empty_out_memory_format(out, target_shape, memory_format)
        if requires_grad:
            _validate_size_grad(out)
        out.requires_grad_(requires_grad)
        return out
    options = dict(kwargs)
    options.pop("out")
    options.update(dtype=out.dtype, device=out.device, requires_grad=False)
    result = _invoke_factory(name, args, options, context=context)
    return _write_factory_out(name, out, result, requires_grad)


def _dispatch_factory(namespace, name, args, kwargs):
    from ..wrapper_subclass import dispatch_public_op

    # The dispatcher sees one IntList for sizes and no autograd-only flag.
    options = {k: v for k, v in kwargs.items() if v is not None}
    if name in ("empty", "rand", "randn") and isinstance(options.get("dtype"), str):
        raise TypeError(f"{name}() received an invalid combination of arguments - dtype must be torch.dtype")
    requires_grad = options.pop("requires_grad", False)
    sized = name in _SIZE_FACTORIES or name in ("rand", "randn")
    if sized:
        shape = options.pop("size", args)
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = shape[0]
        args = (list(shape),)
        if name == "full":
            args += (options.pop("fill_value"),)
    if "out" not in options and (sized or name.endswith("_like") or name == "arange"):
        if "device" in options:
            options["device"] = namespace.device(options["device"])
        elif not name.endswith("_like"):
            options["device"] = namespace.get_default_device()
        options.setdefault("pin_memory", False)
    handled, result = dispatch_public_op(name, args, options)
    if handled and requires_grad:
        result.requires_grad_(True)
    return handled, result



def _normalize_public_dtype(dtype, owner):
    if type(dtype) is type:
        scalar_dtypes = {
            bool: owner.bool, int: owner.int64, float: owner.float64,
            complex: owner.complex128,
        }
        dtype = scalar_dtypes.get(dtype, dtype)
    return dtype


def _validate_public_dtype(name, dtype, owner):
    dtype = _normalize_public_dtype(dtype, owner)
    if dtype is not None and not isinstance(dtype, getattr(owner, "dtype")):
        raise TypeError("%s() received an invalid dtype argument" % name)
    return dtype


def _validate_factory_contract(name, args, kwargs, owner):
    """Validate cheap public metadata before entering a native factory."""
    dtype = kwargs.get("dtype")
    dtype = _validate_public_dtype(name, dtype, owner)
    if dtype is not kwargs.get("dtype"):
        kwargs["dtype"] = dtype
    if name == "arange":
        if any(isinstance(value, float) and not math.isfinite(value)
               for value in args[:3]):
            start = args[0] if len(args) > 1 else 0
            end = args[1] if len(args) > 1 else (args[0] if args else kwargs.get("end"))
            raise RuntimeError("unsupported range: %s -> %s" % (start, end))
        _meta_parse_arange(args, kwargs, owner)
        return
    if name in ("linspace", "logspace"):
        _meta_parse_linspace(name, args, kwargs, owner)
        if dtype is not None and _dtype_to_str(dtype, require_compute=False) == "bool":
            raise NotImplementedError('"%s_cpu" not implemented for \'Bool\'' % name)
        return
    if name in _SIZE_FACTORIES:
        raw = (kwargs["size"] if "size" in kwargs else ()) if not args else (args[0] if len(args) == 1 else args)
        if name == "full" and ((not args and "size" not in kwargs) or not isinstance(raw, (tuple, list, jt.NanoVector))):
            raise TypeError("full(): argument 'size' (position 1) must be tuple of ints, not %s" % type(raw).__name__)
        for dim in (raw if isinstance(raw, (tuple, list, jt.NanoVector)) else (raw,)):
            if isinstance(dim, jt.Var):
                if dim.ndim != 0 or _jittor_dtype_name(dim.dtype) in _RANDOM_FLOAT_DTYPES:
                    raise TypeError("%s(): argument 'size' (position 1) must be tuple of ints, not Tensor" % name)
            elif not isinstance(dim, (int, np.integer, np.bool_)):
                raise TypeError("%s(): argument 'size' (position 1) must be tuple of ints, not %s" % (name, type(dim).__name__))
            elif int(dim) < 0:
                raise RuntimeError("Trying to create tensor with negative dimension %d" % int(dim))
        return
    if name == "randint":
        values = list(args)
        if "high" in kwargs:
            high = kwargs["high"]
            low = kwargs.get("low", 0)
            size = kwargs.get("size")
        else:
            if len(values) == 1:
                low, high, size = 0, values[0], kwargs.get("size")
            elif len(values) == 2 and "size" in kwargs:
                low, high, size = values[0], values[1], kwargs["size"]
            elif len(values) == 2:
                low, high, size = 0, values[0], values[1]
            elif len(values) == 3:
                low, high, size = values[0], values[1], values[2]
            else:
                raise TypeError("randint() missing required argument 'high'")
        if type(low) is not int or type(high) is not int:
            size_type = type(size).__name__
            raise TypeError("randint() received an invalid combination of arguments - got (%s, %s, %s)" % (type(low).__name__, type(high).__name__, size_type))
        if low < -(1 << 63) or high > (1 << 63) - 1:
            raise ValueError("Overflow when unpacking long long")
        if low >= high:
            raise RuntimeError("random_ expects 'from' to be less than 'to', but got from=%d >= to=%d" % (low, high))
        if not isinstance(size, (tuple, list, jt.NanoVector)):
            raise TypeError("randint() received an invalid combination of arguments")
        for dim in size:
            if isinstance(dim, jt.Var):
                if dim.ndim != 0:
                    raise TypeError("randint(): size dimensions must be integers")
                dim = int(dim.item())
            elif type(dim) is not int:
                raise TypeError("randint(): size dimensions must be integers")
            if dim < 0:
                raise RuntimeError("Trying to create tensor with negative dimension %d" % dim)
        eff_dt = dtype if dtype is not None else (kwargs["out"].dtype if isinstance(kwargs.get("out"), jt.Var) else None)
        ds = _dtype_to_str(eff_dt, require_compute=False) if eff_dt is not None else "int64"
        if ds.startswith("complex"):
            raise RuntimeError("check_random_bounds handles only integral, floating-point and boolean types")
        bounds = {"bool": (0, 1), "int8": (-128, 127), "uint8": (0, 255), "int16": (-32768, 32767), "uint16": (0, 65535),
                  "int32": (-(1 << 31), (1 << 31) - 1), "uint32": (0, (1 << 32) - 1), "int64": (-(1 << 63), (1 << 63) - 1), "uint64": (0, (1 << 64) - 1)}
        if ds in bounds:
            lo, hi = bounds[ds]
            if low < lo: raise RuntimeError("from is out of bounds for %s" % ds)
            if high - 1 > hi: raise RuntimeError("to - 1 is out of bounds for %s" % ds)

def _invoke_factory(name, args, kwargs, *, context=None, full_dtype=None):
    global _TENSOR_FRONTEND
    if context is None:
        context = get_install_context(jt)
    _validate_factory_contract(name, args, kwargs, context.target_namespace)
    implementation = context.state.get("factory_implementations", {}).get(name)
    if implementation is None:
        raise RuntimeError("torch.%s is not installed" % name)
    tensor_frontend = _TENSOR_FRONTEND
    if tensor_frontend is None:
        from ..frontend import tensor_frontend
        _TENSOR_FRONTEND = tensor_frontend
    if name.endswith("_like") or name in _TENSOR_FIRST_ARGUMENT:
        if not args:
            if "input" in kwargs:
                kwargs = dict(kwargs)
                args = (kwargs.pop("input"),)
            elif "x" in kwargs:
                kwargs = dict(kwargs)
                args = (kwargs.pop("x"),)
        elif "input" in kwargs:
            raise TypeError("%s() got multiple values for argument 'input'" % name)
    like = args[0] if args and (name.endswith("_like") or name in _TENSOR_FIRST_ARGUMENT) else None
    if name == "normal":
        mean, std = kwargs.get("mean", args[0] if args else None), kwargs.get("std", args[1] if len(args) > 1 else None)
        plain_tps = (context.target_namespace.Var, jt.Var)
        if (mean is not None and type(mean) not in plain_tps) or (std is not None and type(std) not in plain_tps):
            from ..wrapper_subclass import dispatch_torch_function
            rels = tuple(v for v in (mean, std) if isinstance(v, jt.Var) or hasattr(type(v), "__torch_function__"))
            if rels:
                handled, dispatched = dispatch_torch_function(getattr(context.target_namespace, name), args, kwargs, relevant_objects=rels, include_tensor=True)
                if handled: return dispatched
        like = (mean if (isinstance(mean, jt.Var) and type(mean) not in plain_tps)
                else std if (isinstance(std, jt.Var) and type(std) not in plain_tps)
                else mean if isinstance(mean, jt.Var) else std if isinstance(std, jt.Var) else None)
    elif like is not None:
        like_tp = type(like)
        if like_tp is not context.target_namespace.Var and like_tp is not jt.Var:
            from .cuda.api import _torch_function_override
            tf = _torch_function_override(like_tp)
            if tf is not None:
                result = tf(getattr(context.target_namespace, name), (like_tp,), args, kwargs)
                if result is not NotImplemented: return result
    out_arg = kwargs.get("out") if kwargs else None
    if out_arg is not None:
        out_tp = type(out_arg)
        if out_tp is not context.target_namespace.Var and out_tp is not jt.Var:
            from ..wrapper_subclass import dispatch_torch_function
            public_api = getattr(context.target_namespace, name)
            handled, dispatched = dispatch_torch_function(
                public_api, args, kwargs, relevant_objects=(out_arg,))
            if handled:
                return dispatched
    if (_active_threads or (like is not None and type(like) is not context.target_namespace.Var
                            and type(like) is not jt.Var)
            or (out_arg is not None and type(out_arg) is not context.target_namespace.Var)):
        handled, result = _dispatch_factory(context.target_namespace, name, args, kwargs)
        if handled:
            return result
    if kwargs.get("layout") is not None:
        from .tensor import _SPARSE_LAYOUTS
        if any(kwargs["layout"] is value for value in _SPARSE_LAYOUTS.values()):
            raise NotImplementedError(
                f"torch.{name} does not allocate tensors with layout={kwargs['layout']!r}")
    size_factory = name in _SIZE_FACTORIES
    if size_factory and kwargs:
        if args and "size" in kwargs:
            raise TypeError(f"{name}() got multiple values for argument 'size'")
        if kwargs.get("out") is not None and _is_stock_constructor_partial(name, implementation):
            return _size_out(name, args, kwargs, context)
    if jt.compiler.has_rocm and name in _ROCM_FACTORY_FILLS:
        result = _try_rocm_factory(context.target_namespace, name, implementation, args, kwargs)
        if result is not None:
            return result
    if not kwargs and name in _CONSTANT_LIKE_VALUES and len(args) == 1:
        reference = args[0]
        tensor_type = context.target_namespace.Var
        if (type(reference) is tensor_type
                and not getattr(reference, "_is_meta", False)
                and not getattr(reference, "_jittor_torch_meta", False)
                and _is_stock_constructor_partial(name, implementation)):
            # The frontend scope already resolves placement, so the native
            # like factory's inner device lookup would repeat that work. A
            # plain Tensor also supplies a validated shape and dtype.
            with tensor_frontend(tensor_type, like=reference):
                output = _native_creation.full(reference.shape,
                                               _CONSTANT_LIKE_VALUES[name], reference.dtype)
                if not _has_canonical_contiguous_strides(reference):
                    output = _format_constant_like(output, reference, None).detach()
                else:
                    output.stop_grad()
                output._jittor_torch_ext_mutable = True
                return output
    requested = kwargs.get("device")
    if requested is None and isinstance(out_arg, jt.Var) and kwargs.get("generator") is not None:
        requested = out_arg.device
    # ``torch.arange(tensor_bound)`` inherits the bound tensor's device when no
    # explicit device is supplied. This matters for CUDA scalar bounds used by
    # multimodal position-grid construction. Keep the general factory default
    # for ordinary Python bounds and never let a tensor step decide placement.
    if requested is None and name == "arange":
        for value in (*args[:2], kwargs.get("start"), kwargs.get("end")):
            if isinstance(value, jt.Var):
                requested = value.device if getattr(value, "_is_meta", False) else ("cuda" if value.is_cuda else "cpu")
                break
    if requested is None:
        from ..frontend import default_device
        requested = (like.device if isinstance(like, jt.Var) else
                     out_arg.device if isinstance(out_arg, jt.Var) else
                     active_device_context() or default_device())
    meta = _is_meta_device_request(requested)
    if not meta and name in _RANDOM_KERNEL_FACTORIES:
        _check_random_kernel_dtype(name, args, kwargs, like, out_arg, requested, context.target_namespace)
    if (not meta and (name == "empty" or name == "empty_like")
            and not (type(requested) is str and requested == "cpu"
                     and _fresh_cuda_empty is _ORIG_FRESH_CUDA_EMPTY)):
        result = _fresh_cuda_empty(context.target_namespace, name, implementation, args,
                                   kwargs, requested, like)
        if result is not None:
            return result
    with tensor_frontend(context.target_namespace.Var,
                         device=requested, like=like):
        if meta:
            return _meta_factory(name, args, kwargs, context.target_namespace)
        if (size_factory and not jt.compiler.has_rocm
                and (type(requested) is str or type(requested) is _Device)
                and getattr(context.target_namespace.Var, "_frontend_backend", None) is jt
                and (name != "empty" or _fresh_cuda_empty is _ORIG_FRESH_CUDA_EMPTY)
                and _is_stock_constructor_partial(name, implementation)):
            result = _plain_size_result(name, implementation.args[1], context.target_namespace,
                                        args, kwargs, full_dtype)
            if result is not None:
                return result
        return implementation(*args, **kwargs)


_META_SHAPE_FACTORIES = frozenset({"empty", "zeros", "ones", "rand", "randn"})
_META_COMMON_KWARGS = frozenset({
    "dtype", "device", "requires_grad", "layout",
    "pin_memory", "memory_format", "generator",
})
_META_EXTRA_KWARGS = {
    "empty": frozenset({"size"}),
    "zeros": frozenset({"size"}),
    "ones": frozenset({"size"}),
    "rand": frozenset({"size"}),
    "randn": frozenset({"size"}),
    "full": frozenset({"size", "fill_value"}),
    "full_like": frozenset({"fill_value"}),
    "randint_like": frozenset({"low", "high"}),
    "arange": frozenset({"start", "end", "step"}),
    "logspace": frozenset({"start", "end", "steps", "base"}),
    "linspace": frozenset({"start", "end", "steps"}),
    "randint": frozenset({"low", "high", "size"}),
    "randperm": frozenset({"n"}),
}


def _meta_int_dim(value):
    if isinstance(value, bool):
        raise TypeError("dimension must be an integer, not bool")
    if isinstance(value, jt.Var):
        if value.ndim != 0:
            raise TypeError("dimension tensor must be 0-dimensional")
        value = value.item()
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise TypeError("meta tensor dimensions must be integers")


def _meta_parse_size(raw):
    if isinstance(raw, (jt.NanoVector, tuple, list)):
        return tuple(_meta_int_dim(v) for v in raw)
    return (_meta_int_dim(raw),)


def _meta_parse_arange(args, kwargs, owner):
    positional = list(args)
    has_start = "start" in kwargs
    has_end = "end" in kwargs
    has_step = "step" in kwargs
    if has_end:
        if len(positional) == 0:
            start = kwargs.get("start", 0)
            end = kwargs["end"]
            step = kwargs.get("step", 1)
        elif len(positional) == 1 and not has_start:
            start = positional[0]
            end = kwargs["end"]
            step = kwargs.get("step", 1)
        else:
            raise TypeError("arange() got multiple values for bounds")
    elif has_start:
        raise TypeError("arange() missing required argument 'end'")
    else:
        if len(positional) == 1:
            start, end = 0, positional[0]
            step = kwargs.get("step", 1)
        elif len(positional) == 2:
            start, end = positional[0], positional[1]
            step = kwargs.get("step", 1)
        elif len(positional) == 3:
            if has_step:
                raise TypeError("arange() got multiple values for argument 'step'")
            start, end, step = positional
        else:
            raise TypeError("arange expects end or start, end, step")
    raw_bounds = (start, end, step)
    if any(isinstance(x, jt.Var) and (x.ndim or x.requires_grad) for x in raw_bounds):
        raise TypeError("arange(): expected scalar bounds without gradients")
    start_v, end_v, step_v = map(_range_scalar, raw_bounds)
    if step_v == 0:
        raise RuntimeError("step must be nonzero")
    if (step_v > 0 and end_v < start_v) or (step_v < 0 and end_v > start_v):
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")
    dt = kwargs.get("dtype")
    if dt is None:
        dt = owner.get_default_dtype() if any(_is_floating_bound(v) for v in raw_bounds) else owner.int64
    ds = _dtype_to_str(dt)
    if ds == "bool" or ds.startswith("complex"):
        label = "Bool" if ds == "bool" else {"complex64": "ComplexFloat", "complex128": "ComplexDouble"}.get(ds, ds)
        raise NotImplementedError("\"arange_cpu\" not implemented for '%s'" % label)
    if ds == "int64" and any(isinstance(x, float) for x in (start_v, end_v, step_v)):
        start_v, end_v, step_v = int(start_v), int(end_v), int(step_v)
        if step_v == 0:
            raise RuntimeError("step must be nonzero for int64 output")
    if all(isinstance(x, int) and not isinstance(x, bool) for x in (start_v, end_v, step_v)):
        if (step_v > 0 and end_v <= start_v) or (step_v < 0 and end_v >= start_v):
            length = 0
        elif step_v > 0:
            length = (end_v - start_v + step_v - 1) // step_v
        else:
            length = (start_v - end_v - step_v - 1) // (-step_v)
    else:
        length = max(0, int(math.ceil((end_v - start_v) / step_v)))
    return (length,), dt


def _meta_parse_linspace(name, args, kwargs, owner):
    positional = list(args)
    start = kwargs.get("start")
    end = kwargs.get("end")
    steps = kwargs.get("steps")
    if len(positional) >= 1:
        if start is not None:
            raise TypeError(f"{name}() got multiple values for argument 'start'")
        start = positional[0]
    if len(positional) >= 2:
        if end is not None:
            raise TypeError(f"{name}() got multiple values for argument 'end'")
        end = positional[1]
    if len(positional) >= 3:
        if steps is not None:
            raise TypeError(f"{name}() got multiple values for argument 'steps'")
        steps = positional[2]
    if len(positional) > 3:
        raise TypeError(f"{name}() takes at most 3 positional arguments")
    if start is None or end is None or steps is None:
        raise TypeError(f"{name}() missing required arguments 'start', 'end', 'steps'")
    for bound_name, bound in (("start", start), ("end", end)):
        if isinstance(bound, (jt.Var, np.ndarray)) and bound.ndim != 0:
            raise RuntimeError(
                f"{name} only supports 0-dimensional start and end tensors, "
                f"but got {bound_name} with {bound.ndim} dimension(s)."
            )
    steps_i = _meta_int_dim(steps)
    if steps_i < 0:
        raise RuntimeError("number of steps must be non-negative")
    dt = kwargs.get("dtype")
    if dt is None:
        dt = owner.get_default_dtype()
    return (steps_i,), dt


def _meta_parse_randint(args, kwargs, owner):
    size = kwargs.get("size")
    low = kwargs.get("low")
    high = kwargs.get("high")
    positional = list(args)
    if size is None and len(positional) >= 2:
        size = positional.pop()
    if high is None:
        if len(positional) == 1:
            high = positional.pop()
        elif len(positional) == 2:
            low, high = positional[0], positional[1]
            positional.clear()
        elif len(positional) > 2:
            raise TypeError("randint() takes at most 3 positional arguments")
    elif positional:
        if len(positional) == 1 and low is None:
            low = positional.pop()
        else:
            raise TypeError("randint() got multiple values for an argument")
    if high is None:
        raise TypeError("randint() missing required argument 'high'")
    if size is None:
        raise TypeError("randint() missing required argument 'size'")
    if low is None:
        low = 0
    low_i = _meta_int_dim(low)
    high_i = _meta_int_dim(high)
    if low_i >= high_i:
        raise RuntimeError("random_ expects 'from' to be less than 'to', but got from=%d >= to=%d" % (low_i, high_i))
    shape = _meta_parse_size(size)
    dt = kwargs.get("dtype")
    if dt is None:
        dt = owner.int64
    return shape, dt


def _meta_factory(name, args, kwargs, owner):
    """Allocate a genuine native metadata-only Var, never a CPU substitute."""
    from ..tensor_layout import make_meta_tensor, resolve_meta_strides
    allowed = _META_COMMON_KWARGS | _META_EXTRA_KWARGS.get(name, frozenset())
    unknown = set(kwargs) - allowed
    if unknown:
        raise TypeError("unsupported meta factory options: " + ", ".join(sorted(unknown)))
    if kwargs.get("layout") not in (None, getattr(owner, "strided", None)):
        raise NotImplementedError("meta construction currently supports strided tensors")
    if kwargs.get("pin_memory"):
        raise RuntimeError("meta tensors cannot use pinned host memory")
    generator = kwargs.get("generator")
    if generator is not None:
        from ...generator import Generator
        if not isinstance(generator, Generator):
            raise TypeError("generator must be a torch.Generator")
    like = args[0] if args and name.endswith("_like") else None
    src_strides = None
    dt = kwargs.get("dtype")
    if like is not None:
        shape = tuple(int(d) for d in like.shape)
        if isinstance(like, jt.Var):
            src_strides = tuple(int(s) for s in like._storage_strides())
        if dt is None:
            dt = like.dtype
        if name == "full_like":
            if len(args) < 2 and "fill_value" not in kwargs:
                raise TypeError("full_like() missing required argument 'fill_value'")
    elif name == "arange":
        shape, dt = _meta_parse_arange(args, kwargs, owner)
    elif name in ("linspace", "logspace"):
        shape, dt = _meta_parse_linspace(name, args, kwargs, owner)
    elif name == "randint":
        shape, dt = _meta_parse_randint(args, kwargs, owner)
    elif name == "randperm":
        raw_n = args[0] if args else kwargs.get("n")
        if raw_n is None:
            raise TypeError("randperm() missing required argument 'n'")
        n_val = _meta_int_dim(raw_n)
        if n_val < 0:
            raise RuntimeError("n must be non-negative")
        shape = (n_val,)
        if dt is None:
            dt = owner.int64
    elif name == "full":
        if args:
            raw_size = args[0]
            fill = args[1] if len(args) > 1 else kwargs.get("fill_value")
        else:
            raw_size = kwargs.get("size")
            fill = kwargs.get("fill_value")
        if raw_size is None:
            raise TypeError("full() missing required argument 'size'")
        if fill is None and len(args) < 2 and "fill_value" not in kwargs:
            raise TypeError("full() missing required argument 'fill_value'")
        shape = _meta_parse_size(raw_size)
        if dt is None:
            if isinstance(fill, bool):
                dt = owner.bool
            elif isinstance(fill, (int, np.integer)):
                dt = owner.int64
            elif isinstance(fill, (complex, np.complexfloating)):
                default_ds = _dtype_to_str(owner.get_default_dtype())
                dt = owner.complex128 if default_ds == "float64" else owner.complex64
            else:
                dt = owner.get_default_dtype()
    elif name in _META_SHAPE_FACTORIES:
        if args:
            if len(args) == 1 and isinstance(args[0], (jt.NanoVector, tuple, list)):
                shape = _meta_parse_size(args[0])
            else:
                shape = tuple(_meta_int_dim(v) for v in args)
        elif "size" in kwargs:
            shape = _meta_parse_size(kwargs["size"])
        else:
            shape = ()
        if dt is None:
            dt = owner.get_default_dtype()
    else:
        raise NotImplementedError("genuine meta factory is not implemented for " + name)
    strides = resolve_meta_strides(
        shape, src_strides=src_strides, memory_format=kwargs.get("memory_format"),
    )
    req_grad = bool(kwargs.get("requires_grad", False))
    value = make_meta_tensor(shape, _dtype_to_str(dt), strides=strides, requires_grad=req_grad)
    if req_grad:
        _torch_register_leaf(value)
    return value


def _is_floating_bound(value):
    if isinstance(value, jt.Var):
        return _jittor_dtype_name(value.dtype).startswith(("float", "bfloat"))
    return isinstance(value, (float, np.floating))


_CUDA_EAGER_ARANGE_I64 = getattr(jt.core, "_cuda_eager_arange_i64", None)
_CUDA_FAST_EMPTY = (None if jt.compiler.has_rocm else getattr(jt.core, "_cuda_fast_empty", None))
_CUDA_FAST_ZEROS = (None if jt.compiler.has_rocm else getattr(jt.core, "_cuda_fast_zeros", None))
_MAKE_FAST_EMPTY = getattr(jt.core, "_make_fast_empty", None)
_MAKE_FAST_ZEROS = getattr(jt.core, "_make_fast_zeros", None)
_MAKE_FAST_ZEROS_LIKE = getattr(jt.core, "_make_fast_zeros_like", None)
_EMPTY_FAST_KWARGS = frozenset(("dtype", "device", "requires_grad"))
_EMPTY_LIKE_FAST_KWARGS = frozenset(("dtype", "device", "requires_grad", "pin_memory", "memory_format"))
_NANO_STRING_TYPE = type(jt.core.NanoString("float32"))
_DEFAULT_EMPTY_IMPL = None
_EMPTY_FAST_TARGET = None
_EMPTY_DTYPE_CACHE = {}
_ROCM_FACTORY_FILLS = {"empty": -1, "empty_like": -1, "zeros": 0, "zeros_like": 0, "ones_like": 1}
_ROCM_FACTORY = None
_ROCM_FACTORY_TARGETS = {}
_CONTEXT_ATTR = InstallContext.CONTEXT_ATTR


def _cache_rocm_factory(root, context, name, implementation):
    # Cache only the stock delegate identity. Overrides and installation
    # rollback can replace the live immutable delegate table independently.
    _ROCM_FACTORY_TARGETS.pop(name, None)
    if not jt.compiler.has_rocm or name not in _ROCM_FACTORY_FILLS:
        return
    tensor_type = getattr(root, "Var", None)
    if getattr(tensor_type, "_frontend_backend", None) is not jt:
        return
    if name == "empty_like":
        stock = implementation is _empty_like_implementation
    else:
        stock = _is_stock_constructor_partial(name, implementation)
    if stock:
        from .tensor.autograd_api import requires_grad_
        _ROCM_FACTORY_TARGETS[name] = ((root, context), root.__dict__, context.state,
                                       tensor_type, implementation, requires_grad_)


def _rocm_factory_target(name):
    target = _ROCM_FACTORY_TARGETS.get(name)
    if target is None:
        return None
    entry, root_dict, state, tensor_type, implementation, grad_method = target
    # The owner cache is invalidated by the installation ledger. Also check
    # the live context and delegate so this shortcut cannot outlive a rebind.
    if (_CONTEXT_CACHE.get(jt) != entry
            or root_dict.get(_CONTEXT_ATTR) is not entry[1]
            or root_dict.get("Var") is not tensor_type
            or getattr(tensor_type, "_frontend_backend", None) is not jt
            or entry[1].state is not state
            or state.get("factory_implementations", {}).get(name) is not implementation
            or (implementation is not _empty_like_implementation
                if name == "empty_like"
                else not _is_stock_constructor_partial(name, implementation))):
        return None
    if name in ("empty", "empty_like") and (
            _fresh_cuda_empty is not _ORIG_FRESH_CUDA_EMPTY
            or tensor_type.requires_grad_ is not grad_method):
        return None
    return target


def _fast_rocm_like(name, x, fill):
    target = _rocm_factory_target(name)
    if target is not None:
        tensor_type = target[3]
        if (type(x) is tensor_type and not getattr(x, "_is_meta", False)
                and not getattr(x, "_jittor_torch_meta", False)
                and not getattr(x, "_jittor_torch_meta_data", False)):
            # C++ checks the runtime backend, placement, capture, grad,
            # storage layout and ownership before constructing a leaf.
            return _ROCM_FACTORY(x, tensor_type, "", -2, fill)
    return None


def _fast_rocm_size(name, args, kwargs):
    target = _rocm_factory_target(name)
    if target is not None:
        implementation = target[4]
        native = _native_creation.empty if name == "empty" else _native_creation.zeros
        if implementation.args[1] is native:
            return _try_rocm_factory(target[0][0], name, implementation, args, kwargs, stock=True)
    return None


def _try_rocm_factory(namespace, name, implementation, args, kwargs, *, stock=False):
    # Keep uncommon options, overrides, subclass dispatch and autograd leaf
    # registration in the ordinary owner. No input values are read here.
    if (not args or kwargs.keys() - _EMPTY_FAST_KWARGS
            or kwargs.get("requires_grad", False) is not False or not jt.flags.use_cuda):
        return None
    tensor_type = namespace.Var
    if getattr(tensor_type, "_frontend_backend", None) is not jt:
        return None
    dev = kwargs.get("device")
    dtype = kwargs.get("dtype")
    if not stock and name in ("empty", "empty_like"):
        from .tensor.autograd_api import requires_grad_
        if tensor_type.requires_grad_ is not requires_grad_:
            return None
    if name.endswith("_like"):
        if len(args) != 1 or type(args[0]) is not tensor_type:
            return None
        x = args[0]
        if (getattr(x, "_is_meta", False) or getattr(x, "_jittor_torch_meta", False)
                or getattr(x, "_jittor_torch_meta_data", False)
                or x.placement_backend != 3):
            return None
        if name == "empty_like":
            if implementation is not _empty_like_implementation or _fresh_cuda_empty is not _ORIG_FRESH_CUDA_EMPTY:
                return None
        elif not _is_stock_constructor_partial(name, implementation):
            return None
        shape = x
    else:
        if dev is None or (not stock and (not _is_stock_constructor_partial(name, implementation)
                or (name == "empty" and _fresh_cuda_empty is not _ORIG_FRESH_CUDA_EMPTY))):
            return None
        shape = args[0] if len(args) == 1 and type(args[0]) in (tuple, list) else args
        if len(args) == 1 and type(args[0]) is _TorchSize:
            shape = tuple(args[0])
        if dtype is None:
            dtype = namespace.get_default_dtype()
    dev_id = -2  # inherit the reference; -1 denotes explicit current device
    if dev is not None:
        if type(dev) not in (str, _Device):
            return None
        dev_id = _parse_cuda_device_id(dev)
        if dev_id < -1 or (dev_id == -1 and type(dev) is str and dev != "cuda"):
            return None
    if dtype is not None:
        if type(dtype) is not str:
            dtype = _EMPTY_DTYPE_CACHE.get(dtype) if type(dtype) is type(namespace.float32) else None
        if not dtype or "\0" in dtype:
            return None
    global _ROCM_FACTORY
    factory = _ROCM_FACTORY
    if factory is None:
        if (not jt.compiler.build_is_allowed() or jt.flags.keep_graph
                or jt.core.graph_capture_active() or jt.core._state_capture_active()):
            return None
        from jittor.backends.rocm.eager import load
        mod = load()
        if mod is None:
            return None
        factory = _ROCM_FACTORY = mod.factory
    return factory(shape, tensor_type, dtype or "", dev_id, _ROCM_FACTORY_FILLS[name])


def _parse_cuda_device_id(dev):
    is_acl = bool(getattr(jt.compiler, "has_acl", False))
    if type(dev) is str:
        if dev == "cuda" or (is_acl and dev in ("npu", "acl")):
            return -1
        prefixes = ("cuda:", "npu:", "acl:") if is_acl else ("cuda:",)
        for prefix in prefixes:
            if dev.startswith(prefix):
                try:
                    return int(dev[len(prefix):])
                except ValueError:
                    return -2
        return -2
    dev_type = getattr(dev, "type", None)
    if dev_type == "cuda" or (is_acl and dev_type in ("npu", "acl")):
        idx = getattr(dev, "index", None)
        return idx if type(idx) is int else (-1 if idx is None else -2)
    return -2


def _range_scalar(value):
    if isinstance(value, jt.Var):
        if value.ndim != 0:
            raise RuntimeError("range bounds must be 0-dimensional tensors")
        return value.item()
    return value.item() if isinstance(value, np.generic) else value


def _arange_values(dtype, start, end, step=1):
    if any(isinstance(x, jt.Var) and (x.ndim or x.requires_grad) for x in (start, end, step)):
        raise TypeError("arange(): expected scalar bounds without gradients")
    start, end, step = map(_range_scalar, (start, end, step))
    if step == 0:
        raise RuntimeError("step must be nonzero")
    if (step > 0 and end < start) or (step < 0 and end > start):
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")

    if dtype.startswith(("int", "uint")) and any(
            isinstance(x, float) for x in (start, end, step)):
        # Torch's long overload computes the count from integral bounds.
        # Narrower integer outputs use the original count but integral values.
        if dtype == "int64":
            start, end, step = int(start), int(end), int(step)
            if step == 0:
                raise RuntimeError("step must be nonzero for int64 output")
        else:
            import math
            count = math.ceil((end - start) / step)
            return (jt.index((count,), 0) * int(step) + int(start)).cast(dtype)
    return jt.arange(start, end, step, dtype=dtype)


def _linspace_values(dtype, start, end, steps, *, on_cpu=False):
    start, end, steps = map(_range_scalar, (start, end, steps))
    if type(steps) is not int:
        raise TypeError("linspace(): steps must be an integer")
    if steps < 0:
        raise RuntimeError("number of steps must be non-negative")
    if on_cpu and dtype == "float32":
        return _linspace_cpu_float32(start, end, steps, dtype=dtype)
    if dtype.startswith(("int", "uint")):
        start, end = int(start), int(end)
    if steps <= 1:
        return jt.array([start] if steps else [], dtype=dtype)

    # A post-hoc cast of native float32 linspace loses wide endpoints.
    # Interpolate from the closer endpoint, as Torch does, then truncate
    # once for integer outputs.
    work = "float64" if dtype.startswith(("int", "uint")) else dtype
    first = jt.array(start, dtype=work)
    last = jt.array(end, dtype=work)
    delta = (last - first) / jt.array(steps - 1, dtype=work)
    index = jt.index((steps,), 0)
    left = first + index.cast(work) * delta
    right = last - (steps - 1 - index).cast(work) * delta
    values = jt.ternary(index < steps // 2, left, right)
    return values if work == dtype else values.cast(dtype)


def _range_out(name, args, *, out, dtype=None, device=None, layout=None,
               requires_grad=False, pin_memory=False, **bounds):
    from ..frontend import tensor_frontend
    from .core import _write_tensor_out

    g = get_install_context(jt).target_namespace
    if not isinstance(out, jt.Var):
        raise TypeError(f"{name}(): out must be a Tensor")
    dtype = _normalize_public_dtype(dtype, g)
    if dtype is not None and not isinstance(dtype, g.dtype):
        raise TypeError(f"{name}(): dtype must be a torch.dtype")
    if dtype is not None and dtype != out.dtype:
        raise RuntimeError(f"{name}(): dtype must match out dtype")
    if device is not None and g.device(device).type != out.device.type:
        raise RuntimeError(f"{name}(): device type must match out device")
    if layout is not None and layout != out.layout:
        raise RuntimeError(f"{name}(): layout must match out layout")
    if not isinstance(requires_grad, bool):
        raise TypeError(f"{name}(): requires_grad must be a bool")
    if pin_memory is not None and not isinstance(pin_memory, bool):
        raise TypeError(f"{name}(): pin_memory must be a bool")
    dtype = _dtype_to_str(out.dtype)
    if requires_grad and not (out.dtype.is_floating_point or out.dtype.is_complex):
        raise RuntimeError("Only Tensors of floating point and complex dtype can require gradients")
    if dtype == "bool" or (name == "arange" and dtype.startswith("complex")):
        raise NotImplementedError(f"{name} is not implemented for {dtype}")

    with tensor_frontend(g.Var, device=out.device):
        if name == "arange":
            if len(args) == 1 and not bounds:
                args = (0, args[0])
            elif not args and bounds.keys() == {"end"}:
                args = (0,)
            values = _arange_values(dtype, *args, **bounds)
        elif name == "logspace":
            values = _native_random.logspace(*args, dtype=dtype, **bounds)
        else:
            values = _linspace_values(
                dtype, *args, on_cpu=(out.device.type == "cpu"), **bounds
            )
        # Range factories preserve an existing shape when the count matches.
        if out.numel() == values.numel():
            if tuple(out.shape) != tuple(values.shape):
                values = values.reshape(tuple(out.shape))
        elif name == "arange" and out.numel():
            import warnings
            warnings.warn("The number of elements in the out tensor does not match the "
                          "computed number of elements. The out tensor will be resized.",
                          stacklevel=3)
        _write_tensor_out(out, values.detach(), name)
    if out.requires_grad != requires_grad:
        out.requires_grad_(requires_grad)
    return out


def arange(*args, **kwargs):
    owner = get_install_context(jt).target_namespace
    if "dtype" in kwargs and kwargs["dtype"] is not None:
        dtype = _normalize_public_dtype(kwargs["dtype"], owner)
        if dtype is not kwargs["dtype"]:
            kwargs = dict(kwargs)
            kwargs["dtype"] = dtype
        if not isinstance(dtype, getattr(owner, "dtype")):
            raise TypeError("arange() received an invalid dtype argument")
    if _active_threads:
        return _invoke_factory("arange", args, kwargs)
    if kwargs.get("out") is not None:
        return _range_out("arange", args, **kwargs)
    # Fast-path materialized CUDA int64 arange with integer bounds (e.g.
    # transformers' `prepare_inputs_for_generation` creating `cache_position`
    # and `position_ids` every decode step): skips `tensor_frontend`,
    # `_invoke_factory`, lazy `index`+`add`, and pending syncs in StepCapture.
    if (_CUDA_EAGER_ARANGE_I64 is not None and args and len(args) <= 3
            and not (kwargs.keys() - {"device", "dtype"})
            and all(type(v) is int for v in args)):
        req_dtype = kwargs.get("dtype")
        if req_dtype is None or req_dtype == "int64" or getattr(req_dtype, "name", None) == "int64":
            dev = kwargs.get("device")
            if dev is not None and _device_is_cuda(dev):
                if len(args) == 1:
                    start, end, step = 0, args[0], 1
                elif len(args) == 2:
                    start, end, step = args[0], args[1], 1
                else:
                    start, end, step = args[0], args[1], args[2]
                if step != 0:
                    if (step > 0 and end <= start) or (step < 0 and end >= start):
                        length = 0
                    elif step > 0:
                        length = (end - start + step - 1) // step
                    else:
                        length = (start - end - step - 1) // (-step)
                    if type(dev) is str:
                        dev_id = int(dev.split(":", 1)[1]) if ":" in dev else -1
                    elif type(dev) is int:
                        dev_id = dev
                    else:
                        idx = getattr(dev, "index", None)
                        dev_id = int(idx) if isinstance(idx, int) else -1
                    ctx = get_install_context(jt)
                    if _is_stock_constructor_partial(
                            "arange", ctx.state.get("factory_implementations", {}).get("arange")):
                        res = _CUDA_EAGER_ARANGE_I64(
                            start, length, step,
                            ctx.target_namespace.Var,
                            dev_id,
                        )
                        if res is not None:
                            return res
    # Torch infers int64 for all-integer bounds and the current default
    # floating dtype for any floating bound. Explicit dtype=None has the same
    # inference semantics as omitting dtype, unlike the size factories.
    if kwargs.get("dtype") is None:
        if (args and len(args) <= 3 and all(type(v) is int for v in args)
                and "start" not in kwargs and "end" not in kwargs and "step" not in kwargs):
            kwargs = dict(kwargs)
            kwargs["dtype"] = owner.int64
        else:
            bounds = tuple(args[:3]) + tuple(kwargs[k] for k in ("start", "end", "step") if k in kwargs)
            kwargs = dict(kwargs)
            kwargs["dtype"] = (owner.get_default_dtype()
                               if any(_is_floating_bound(value) for value in bounds) else owner.int64)
    return _invoke_factory("arange", args, kwargs)


def bernoulli(*args, **kwargs):
    return _invoke_factory("bernoulli", args, kwargs)


def empty(*args, **kwargs):
    if _active_threads:
        return _invoke_factory("empty", args, kwargs)
    if _ROCM_FACTORY is not None and args and kwargs:
        result = _fast_rocm_size("empty", args, kwargs)
        if result is not None:
            return result
    if (_CUDA_FAST_EMPTY is not None and _fresh_cuda_empty is _ORIG_FRESH_CUDA_EMPTY
            and args and kwargs):
        dev = kwargs.get("device")
        if dev is not None and (len(kwargs) == 1
                or (len(kwargs) == 2 and "dtype" in kwargs)
                or (kwargs.keys() <= _EMPTY_FAST_KWARGS and kwargs.get("requires_grad", False) is False)):
            dev_id = -1 if (type(dev) is str and dev == "cuda") else _parse_cuda_device_id(dev)
            if dev_id >= -1:
                target = _EMPTY_FAST_TARGET
                if target is not None:
                    impl, tensor_type, namespace, state = target
                    if (state.get("factory_implementations", {}).get("empty") is impl
                            and _is_stock_constructor_partial("empty", impl)):
                        req_dtype = _validate_public_dtype("empty", kwargs.get("dtype"), namespace)
                        if req_dtype is None:
                            req_dtype = namespace.get_default_dtype()
                        dt_name = _EMPTY_DTYPE_CACHE.get(req_dtype)
                        if dt_name is None:
                            dt_name = _dtype_to_str(req_dtype)
                            _EMPTY_DTYPE_CACHE[req_dtype] = dt_name
                        res = _CUDA_FAST_EMPTY(
                            args[0] if len(args) == 1 else args, dt_name, tensor_type, dev_id)
                        if res is not None:
                            return res
    return _invoke_factory("empty", args, kwargs)


_PY_EMPTY = empty


_LIKE_DELEGATE_CACHE = {}
_NANO_STR_CACHE = {}


def _cuda_like_delegate_matches(name, state):
    impl = state.get("factory_implementations", {}).get(name)
    if name == "empty_like":
        return (
            _fresh_cuda_empty is _ORIG_FRESH_CUDA_EMPTY
            and impl is _empty_like_implementation
        )
    key = (id(state), name)
    func = getattr(impl, "func", None)
    pargs = getattr(impl, "args", None)
    has_kw = bool(getattr(impl, "keywords", None))
    cached = _LIKE_DELEGATE_CACHE.get(key)
    if (cached is not None and cached[0] is impl
            and cached[2] is func and cached[3] is pargs and cached[4] == has_kw):
        return cached[1]
    ok = _is_stock_constructor_partial(name, impl)
    _LIKE_DELEGATE_CACHE[key] = (impl, ok, func, pargs, has_kw)
    return ok


def _canonical_contiguous_shape(x):
    if not x._storage_is_contiguous():
        return None
    sh = tuple(x.shape)
    nd = len(sh)
    if nd == 0 or (1 not in sh and 0 not in sh):
        return sh
    st = x._storage_strides()
    if len(st) != nd:
        return None
    exp = 1
    for i in range(nd - 1, -1, -1):
        if st[i] != exp:
            return None
        exp *= sh[i]
    return sh


def _has_canonical_contiguous_strides(x):
    return _canonical_contiguous_shape(x) is not None


def _resolve_fast_dtype_name(req_dtype):
    t = type(req_dtype)
    if t is str:
        return req_dtype
    if t is _NANO_STRING_TYPE:
        e = _NANO_STR_CACHE.get(id(req_dtype))
        if e is not None and e[0] is req_dtype:
            return e[1]
        dt_name = str(req_dtype)
        if len(_NANO_STR_CACHE) < 128:
            _NANO_STR_CACHE[id(req_dtype)] = (req_dtype, dt_name)
        return dt_name
    try:
        dt_name = _EMPTY_DTYPE_CACHE.get(req_dtype)
    except TypeError:
        dt_name = None
    if dt_name is None:
        try:
            dt_name = _dtype_to_str(req_dtype)
        except (TypeError, ValueError, KeyError, AttributeError):
            return None
        if type(dt_name) is str and len(_EMPTY_DTYPE_CACHE) < 128:
            _EMPTY_DTYPE_CACHE[req_dtype] = dt_name
    return dt_name


def _is_fast_accel_pb(pb):
    if pb == -1:
        return bool(jt.flags.use_cuda)
    if getattr(jt.compiler, "has_acl", False):
        return pb == 2
    return pb == 1


def _try_cuda_fast_like(name, fast_fn, x, kwargs):
    target = _EMPTY_FAST_TARGET
    if target is None:
        return None
    _, tensor_type, namespace, state = target
    if type(x) is not tensor_type or namespace.__dict__.get("Var") is not tensor_type:
        return None
    if x._is_meta:
        return None
    xd = x.__dict__
    if xd and ("_jittor_torch_meta" in xd or "_jittor_torch_meta_data" in xd):
        if xd.get("_jittor_torch_meta") or xd.get("_jittor_torch_meta_data"):
            return None
    if not _cuda_like_delegate_matches(name, state):
        return None
    if not kwargs:
        if not _is_fast_accel_pb(x.placement_backend):
            return None
        sh = _canonical_contiguous_shape(x)
        if sh is None:
            return None
        dt_name = _resolve_fast_dtype_name(x.dtype)
        return fast_fn(sh, dt_name, tensor_type, x.device_id) if type(dt_name) is str else None
    if len(kwargs) == 1 and "dtype" in kwargs:
        if not _is_fast_accel_pb(x.placement_backend):
            return None
        sh = _canonical_contiguous_shape(x)
        if sh is None:
            return None
        req_dtype = kwargs["dtype"]
        dt_name = _resolve_fast_dtype_name(x.dtype if req_dtype is None else req_dtype)
        return fast_fn(sh, dt_name, tensor_type, x.device_id) if type(dt_name) is str else None
    if (not (kwargs.keys() <= _EMPTY_LIKE_FAST_KWARGS)
            or kwargs.get("requires_grad", False) is not False
            or kwargs.get("pin_memory", False) is not False):
        return None
    mf = kwargs.get("memory_format")
    if mf is None or mf is PRESERVE_FORMAT:
        sh = _canonical_contiguous_shape(x)
        if sh is None:
            return None
    elif mf is CONTIGUOUS_FORMAT:
        sh = tuple(x.shape)
    else:
        return None
    dev = kwargs.get("device")
    if dev is None:
        if not _is_fast_accel_pb(x.placement_backend):
            return None
        dev_id = x.device_id
    else:
        dev_id = -1 if (type(dev) is str and dev == "cuda") else _parse_cuda_device_id(dev)
        if dev_id < -1:
            return None
    req_dtype = kwargs.get("dtype")
    dt_name = _resolve_fast_dtype_name(x.dtype if req_dtype is None else req_dtype)
    if type(dt_name) is str:
        return fast_fn(sh, dt_name, tensor_type, dev_id)
    return None


def empty_like(*args, **kwargs):
    if _active_threads:
        return _invoke_factory("empty_like", args, kwargs)
    if len(args) == 1:
        if not kwargs:
            if _ROCM_FACTORY is not None:
                result = _fast_rocm_like("empty_like", args[0], -1)
                if result is not None:
                    return result
            if _CUDA_FAST_EMPTY is not None:
                target = _EMPTY_FAST_TARGET
                if target is not None:
                    x = args[0]
                    _, tensor_type, namespace, state = target
                    if (type(x) is tensor_type
                            and namespace.__dict__.get("Var") is tensor_type
                            and not x._is_meta
                            and _fresh_cuda_empty is _ORIG_FRESH_CUDA_EMPTY
                            and state.get("factory_implementations", {}).get("empty_like") is _empty_like_implementation):
                        xd = x.__dict__
                        if not (xd and (xd.get("_jittor_torch_meta") or xd.get("_jittor_torch_meta_data"))):
                            if _is_fast_accel_pb(x.placement_backend):
                                sh = _canonical_contiguous_shape(x)
                                if sh is not None:
                                    dt = x.dtype
                                    e = _NANO_STR_CACHE.get(id(dt))
                                    dt_name = e[1] if (e is not None and e[0] is dt) else _resolve_fast_dtype_name(dt)
                                    if type(dt_name) is str:
                                        res = _CUDA_FAST_EMPTY(sh, dt_name, tensor_type, x.device_id)
                                        if res is not None:
                                            return res
        elif _CUDA_FAST_EMPTY is not None:
            res = _try_cuda_fast_like("empty_like", _CUDA_FAST_EMPTY, args[0], kwargs)
            if res is not None:
                return res
    return _invoke_factory("empty_like", args, kwargs)


_SCALAR_INT64_MIN = -(1 << 63)
_SCALAR_INT64_MAX = (1 << 63) - 1
_SCALAR_UINT64_MAX = (1 << 64) - 1
_UINT_FILL_BITS = {
    "uint8": 8,
    "uint16": 16,
    "uint32": 32,
    "uint64": 64,
}
_SINT_FILL_BOUNDS = {
    "int8": (-128, 127),
    "int16": (-(1 << 15), (1 << 15) - 1),
    "int32": (-(1 << 31), (1 << 31) - 1),
    "int64": (-(1 << 63), (1 << 63) - 1),
}
_FLOAT_FILL_MAX = {
    "float16": float(np.finfo(np.float16).max),
    "bfloat16": float.fromhex("0x1.fe0000p+127"),
    "float32": float(np.finfo(np.float32).max),
    "float64": float(np.finfo(np.float64).max),
}


def _full_devices_match(namespace, requested, out_device):
    req = namespace.device(requested)
    if req.type != out_device.type:
        return False
    if req.type in ("cpu", "meta") or req.index is None:
        return True
    return req.index == out_device.index


def _check_scalar_int64_or_uint64_range(iv):
    if iv < _SCALAR_INT64_MIN or iv > _SCALAR_UINT64_MAX:
        raise OverflowError("int too big to convert")


def _check_full_scalar_bounds(value, dtype_name):
    if dtype_name in _UINT_FILL_BITS:
        bits = _UINT_FILL_BITS[dtype_name]
        hi = (1 << bits) - 1
        if isinstance(value, (bool, np.bool_)):
            return int(bool(value))
        if isinstance(value, (int, np.integer)):
            iv = int(value)
            _check_scalar_int64_or_uint64_range(iv)
            lo = _SCALAR_INT64_MIN if bits == 64 else -hi
            if iv < lo or iv > hi:
                raise RuntimeError(
                    f"value cannot be converted to type {dtype_name} without overflow"
                )
            return (iv & hi) if iv < 0 else iv
        if isinstance(value, (float, np.floating)):
            fv = float(value)
            if not math.isfinite(fv) or fv < 0 or fv > hi:
                raise RuntimeError(
                    f"value cannot be converted to type {dtype_name} without overflow"
                )
            return int(fv)
        return value

    if dtype_name in _SINT_FILL_BOUNDS:
        lo, hi = _SINT_FILL_BOUNDS[dtype_name]
        if isinstance(value, (bool, np.bool_)):
            return int(bool(value))
        if isinstance(value, (int, np.integer)):
            iv = int(value)
            _check_scalar_int64_or_uint64_range(iv)
            if iv < lo or iv > hi:
                raise RuntimeError(
                    f"value cannot be converted to type {dtype_name} without overflow"
                )
            return iv
        if isinstance(value, (float, np.floating)):
            fv = float(value)
            if not math.isfinite(fv) or fv < lo or fv > hi:
                raise RuntimeError(
                    f"value cannot be converted to type {dtype_name} without overflow"
                )
            return int(fv)
        return value

    if dtype_name in _FLOAT_FILL_MAX:
        fmax = _FLOAT_FILL_MAX[dtype_name]
        if isinstance(value, (bool, np.bool_)):
            return float(bool(value))
        if isinstance(value, (int, np.integer)):
            iv = int(value)
            _check_scalar_int64_or_uint64_range(iv)
            fv = float(iv)
            if fv < -fmax or fv > fmax:
                raise RuntimeError(
                    f"value cannot be converted to type {dtype_name} without overflow"
                )
            return fv
        if isinstance(value, (float, np.floating)):
            fv = float(value)
            if math.isfinite(fv) and (fv < -fmax or fv > fmax):
                raise RuntimeError(
                    f"value cannot be converted to type {dtype_name} without overflow"
                )
            return fv
        return value

    if dtype_name in _COMPLEX_COMPONENTS:
        fmax = _FLOAT_FILL_MAX[_COMPLEX_COMPONENTS[dtype_name]]
        if isinstance(value, (bool, np.bool_)):
            return complex(float(bool(value)), 0.0)
        if isinstance(value, (int, np.integer)):
            iv = int(value)
            _check_scalar_int64_or_uint64_range(iv)
            return complex(float(iv), 0.0)
        if isinstance(value, (float, np.floating)):
            fv = float(value)
            if math.isfinite(fv) and (fv < -fmax or fv > fmax):
                raise RuntimeError(
                    f"value cannot be converted to type {dtype_name} without overflow"
                )
            return complex(fv, 0.0)
        if isinstance(value, complex):
            rv, iv_c = float(value.real), float(value.imag)
            if ((math.isfinite(rv) and (rv < -fmax or rv > fmax))
                    or (math.isfinite(iv_c) and (iv_c < -fmax or iv_c > fmax))):
                raise RuntimeError(
                    f"value cannot be converted to type {dtype_name} without overflow"
                )
            return complex(rv, iv_c)
        return value

    return value


def full(size, fill_value, *, out=None, dtype=None, layout=None, device=None,
         requires_grad=False, pin_memory=False):
    context = get_install_context(jt)
    namespace = context.target_namespace
    if out is not None:
        out_tp = type(out)
        if out_tp is not namespace.Var and out_tp is not jt.Var:
            from ..wrapper_subclass import dispatch_torch_function
            full_kwargs = {"out": out}
            if dtype is not None:
                full_kwargs["dtype"] = dtype
            if layout is not None:
                full_kwargs["layout"] = layout
            if device is not None:
                full_kwargs["device"] = device
            if requires_grad is not False:
                full_kwargs["requires_grad"] = requires_grad
            if pin_memory is not False:
                full_kwargs["pin_memory"] = pin_memory
            handled, dispatched = dispatch_torch_function(
                namespace.full, (size, fill_value), full_kwargs, relevant_objects=(out,))
            if handled:
                return dispatched
    if not isinstance(requires_grad, bool):
        raise TypeError(
            f"full(): argument 'requires_grad' must be bool, not {type(requires_grad).__name__}"
        )
    if not isinstance(pin_memory, bool):
        raise TypeError(
            f"full(): argument 'pin_memory' must be bool, not {type(pin_memory).__name__}"
        )
    if layout is not None and layout != namespace.strided:
        raise NotImplementedError(f"full(...) is not implemented for layout {layout}")
    if isinstance(fill_value, jt.Var):
        if fill_value.ndim != 0 or bool(fill_value.requires_grad):
            raise TypeError(
                "full(): argument 'fill_value' (position 2) must be Number, not Tensor"
            )
        if (
            getattr(fill_value, "is_meta", False)
            or getattr(getattr(fill_value, "device", None), "type", None) == "meta"
        ):
            raise RuntimeError("Tensor.item() cannot be called on meta tensors")
        fill_value = fill_value.item()
    if not isinstance(fill_value, (bool, int, float, complex, np.bool_, np.number)):
        raise TypeError(
            f"full(): argument 'fill_value' (position 2) must be Number, not {type(fill_value).__name__}"
        )
    if isinstance(fill_value, np.unsignedinteger) and int(fill_value) > (1 << 63) - 1:
        raise TypeError("an integer is required")
    dtype = _validate_public_dtype("full", dtype, namespace)
    if out is not None:
        _validate_factory_out(namespace, "full", out, dtype, device)
        dtype, device = out.dtype, out.device
    elif dtype is None:
        # Match PyTorch's scalar parser (np.bool_/np.complex64 use default real dtype).
        if isinstance(fill_value, bool):
            dtype = namespace.bool
        elif isinstance(fill_value, (int, np.integer)):
            dtype = namespace.int64
        elif isinstance(fill_value, complex):
            default = _dtype_to_str(namespace.get_default_dtype())
            if default not in ("float32", "float64"):
                raise NotImplementedError("full(): complex fill requires a supported default complex dtype")
            dtype = namespace.complex128 if default == "float64" else namespace.complex64
        elif isinstance(fill_value, (float, np.floating, np.bool_, np.complexfloating)):
            dtype = namespace.get_default_dtype()
    dtype_name = _dtype_to_str(dtype) if dtype is not None else None
    if isinstance(fill_value, np.complexfloating) and not isinstance(fill_value, complex):
        # PyTorch accepts non-complex-subclass NumPy complex scalars (e.g.
        # np.complex64) through its real-number parser, emitting NumPy's
        # ordinary ComplexWarning when discarding the imaginary part.
        fill_value = float(fill_value)
    if dtype_name == "bool":
        if isinstance(fill_value, (int, np.integer)) and not isinstance(fill_value, (bool, np.bool_)):
            _check_scalar_int64_or_uint64_range(int(fill_value))
        fill_value = bool(fill_value)
    else:
        if isinstance(fill_value, complex) and dtype_name not in _COMPLEX_COMPONENTS:
            if fill_value.imag:
                raise RuntimeError(
                    f"value cannot be converted to type {dtype_name} without overflow"
                )
            fill_value = fill_value.real
        fill_value = _check_full_scalar_bounds(fill_value, dtype_name)
    # Pass fill_value via keyword so _constructor_adapter normalizes only `size`
    # through _shape_arg and never coerces fill_value as a shape dimension.
    options = dict(fill_value=fill_value, dtype=dtype, layout=layout, device=device,
                   requires_grad=requires_grad if out is None else False,
                   pin_memory=pin_memory)
    result = _invoke_factory("full", (size,), options, context=context, full_dtype=dtype_name)
    if out is not None:
        return _write_factory_out("full", out, result, requires_grad)
    if requires_grad:
        _validate_size_grad(result)
    return result


def _validate_factory_out(namespace, name, out, dtype, device):
    if not isinstance(out, jt.Var):
        raise TypeError(f"{name}(): out must be a Tensor")
    if dtype is not None and _dtype_to_str(dtype) != _jittor_dtype_name(out.dtype):
        raise RuntimeError(f"{name}(): dtype must match the dtype of out")
    if device is not None and not _full_devices_match(namespace, device, out.device):
        raise RuntimeError(f"{name}(): device must match the device of out")
    if out.requires_grad:
        if name in ("empty", "randn"):
            raise RuntimeError("cannot resize variables that require grad")
        if not jt.flags.no_grad:
            raise RuntimeError(f"aten::{name}(): functions with out=... arguments don't support automatic differentiation, but one of the arguments requires grad.")


def _validate_size_grad(result):
    if _jittor_dtype_name(result.dtype) in ("bool", "uint8", "uint16", "uint32", "uint64",
                                            "int8", "int16", "int32", "int64"):
        raise RuntimeError("Only Tensors of floating point and complex dtype can require gradients")


def _write_factory_out(name, out, result, requires_grad):
    if tuple(out.shape) != tuple(result.shape):
        raise NotImplementedError(f"{name}(): resizing out storage is not supported")
    if name != "empty" and not out.is_meta:
        with jt.no_grad():
            out.copy_(result)
    # Native full(out=...) writes before rejecting integral gradients.
    if requires_grad:
        _validate_size_grad(out)
    # A no-grad write resets a leaf's flag, but keeps a non-leaf's history.
    if out.is_leaf:
        out.requires_grad_(requires_grad)
    return out


def full_like(*args, **kwargs):
    return _invoke_factory("full_like", args, kwargs)


def linspace(*args, **kwargs):
    if kwargs.get("out") is not None:
        return _range_out("linspace", args, **kwargs)
    return _invoke_factory("linspace", args, kwargs)


def logspace(start, end, steps, base=10.0, *, out=None, **kwargs):
    args = (start, end, steps)
    if out is not None:
        return _range_out("logspace", args, base=base, out=out, **kwargs)
    return _invoke_factory("logspace", args, dict(kwargs, base=base))


def multinomial(*args, **kwargs):
    if "input" in kwargs and not args:
        kwargs = dict(kwargs)
        args = (kwargs.pop("input"),)
    return _invoke_factory("multinomial", args, kwargs)


def normal(*args, **kwargs):
    return _invoke_factory("normal", args, kwargs)


def ones(*args, **kwargs):
    return _invoke_factory("ones", args, kwargs)


def ones_like(*args, **kwargs):
    if _ROCM_FACTORY is not None and not kwargs and len(args) == 1:
        result = _fast_rocm_like("ones_like", args[0], 1)
        if result is not None:
            return result
    return _invoke_factory("ones_like", args, kwargs)


def rand(*args, **kwargs):
    return _invoke_factory("rand", args, kwargs)


def rand_like(*args, **kwargs):
    return _invoke_factory("rand_like", args, kwargs)


def randint(*args, **kwargs):
    return _invoke_factory("randint", args, kwargs)


def randn(*args, **kwargs):
    return _invoke_factory("randn", args, kwargs)


def randn_like(*args, **kwargs):
    return _invoke_factory("randn_like", args, kwargs)


def randperm(*args, **kwargs):
    return _invoke_factory("randperm", args, kwargs)


def tril(*args, out=None, **kwargs):
    if out is not None:
        from .core import _write_tensor_out
        result = tril(*args, **kwargs)
        return _write_tensor_out(out, result, "tril", args or (kwargs.get("input"),), exact_dtype=True)
    if args and isinstance(args[0], jt.Var) and not getattr(args[0], "_is_meta", False):
        if len(args) <= 2 and (not kwargs or (len(kwargs) == 1 and "diagonal" in kwargs)):
            x = args[0]
            ctx = get_install_context(jt)
            if ((type(x) is ctx.target_namespace.Var or type(x) is jt.Var)
                    and x.ndim >= 2
                    and _is_stock_constructor_partial(
                        "tril", ctx.state.get("factory_implementations", {}).get("tril"))):
                diag = args[1] if len(args) == 2 else kwargs.get("diagonal", 0)
                res = _BACKEND_SHAPE(x, 0, int(diag), 3)
                if res is not None:
                    return res
                if (getattr(jt.compiler, "has_acl", False)
                        and (x.placement_backend == 2
                             or (x.placement_backend < 0 and jt.flags.use_cuda))):
                    from jittor._runtime.dispatch import try_dispatch
                    res = try_dispatch("tensor.tril", x, int(diag))
                    if res is not None:
                        return res
    return _invoke_factory("tril", args, kwargs)


def triu(*args, out=None, **kwargs):
    if out is not None:
        from .core import _write_tensor_out
        result = triu(*args, **kwargs)
        return _write_tensor_out(out, result, "triu", args or (kwargs.get("input"),), exact_dtype=True)
    if args and isinstance(args[0], jt.Var) and not getattr(args[0], "_is_meta", False):
        if len(args) <= 2 and (not kwargs or (len(kwargs) == 1 and "diagonal" in kwargs)):
            x = args[0]
            ctx = get_install_context(jt)
            if ((type(x) is ctx.target_namespace.Var or type(x) is jt.Var)
                    and x.ndim >= 2
                    and _is_stock_constructor_partial(
                        "triu", ctx.state.get("factory_implementations", {}).get("triu"))):
                diag = args[1] if len(args) == 2 else kwargs.get("diagonal", 0)
                res = _BACKEND_SHAPE(x, 0, int(diag), 2)
                if res is not None:
                    return res
                if (getattr(jt.compiler, "has_acl", False)
                        and (x.placement_backend == 2
                             or (x.placement_backend < 0 and jt.flags.use_cuda))):
                    from jittor._runtime.dispatch import try_dispatch
                    res = try_dispatch("tensor.triu", x, int(diag))
                    if res is not None:
                        return res
    return _invoke_factory("triu", args, kwargs)


def zeros(*args, **kwargs):
    if _ROCM_FACTORY is not None and args and kwargs:
        result = _fast_rocm_size("zeros", args, kwargs)
        if result is not None:
            return result
    return _invoke_factory("zeros", args, kwargs)


_PY_ZEROS = zeros


def zeros_like(*args, **kwargs):
    if _active_threads:
        return _invoke_factory("zeros_like", args, kwargs)
    if _ROCM_FACTORY is not None and not kwargs and len(args) == 1:
        result = _fast_rocm_like("zeros_like", args[0], 0)
        if result is not None:
            return result
    if len(args) == 1 and _CUDA_FAST_ZEROS is not None:
        res = _try_cuda_fast_like("zeros_like", _CUDA_FAST_ZEROS, args[0], kwargs)
        if res is not None:
            return res
    return _invoke_factory("zeros_like", args, kwargs)


_PY_ZEROS_LIKE = zeros_like


FACTORY_APIS = {name: globals()[name] for name in _FACTORY_NAMES}
for _name, _api in FACTORY_APIS.items():
    register_fidelity(
        "torch." + _name,
        _api,
        Fidelity.APPROXIMATE,
        (_EMPTY_LIKE_FIDELITY_DETAIL
         if _name == "empty_like" else _FACTORY_FIDELITY_DETAIL),
    )
del _name, _api


def _resolve_default_dtype(root):
    return root.get_default_dtype()


def _publish_factory(root, name, implementation):
    global _DEFAULT_EMPTY_IMPL, _EMPTY_FAST_TARGET
    context = get_install_context(root)
    delegates = dict(context.state.get("factory_implementations", {}))
    delegates[name] = implementation
    bind_delegates(context, "factory_implementations", delegates)
    cache_rocm = globals().get("_cache_rocm_factory")
    if cache_rocm is not None:
        cache_rocm(root, context, name, implementation)
    published = FACTORY_APIS.get(name, implementation)
    if name == "empty":
        if _is_stock_constructor_partial("empty", implementation):
            _DEFAULT_EMPTY_IMPL = implementation
            tensor_type = getattr(root, "Var", None)
            if getattr(tensor_type, "_frontend_backend", None) is jt:
                _EMPTY_FAST_TARGET = (implementation, tensor_type, root, context.state)
                if _MAKE_FAST_EMPTY is not None:
                    # Pre-populate common Torch dtypes so the C fast wrapper
                    # resolves them on the very first call.
                    for dt_name in ("float32", "float16", "bfloat16", "float64",
                                    "int64", "int32", "int16", "int8", "uint8", "bool"):
                        dt_obj = getattr(root, dt_name, None)
                        if dt_obj is not None:
                            _EMPTY_DTYPE_CACHE[dt_obj] = dt_name
                    default_dtype = functools.partial(_resolve_default_dtype, root)
                    if jt.compiler.has_rocm:
                        # core.extended publishes the getter later in installation.
                        # The binding checks its live identity before reading
                        # the same mutable default-dtype state directly.
                        from .core import get_default_dtype
                        from .tensor.autograd_api import requires_grad_
                        default_dtype = (vars(root), get_default_dtype, _Device, _TorchSize,
                                         requires_grad_)
                    published = _MAKE_FAST_EMPTY(
                        _PY_EMPTY, tensor_type, globals(), _ORIG_FRESH_CUDA_EMPTY,
                        _EMPTY_DTYPE_CACHE, implementation, context.state, default_dtype,
                    )
                    globals()["empty"] = published
                    FACTORY_APIS["empty"] = published
                    register_fidelity("torch.empty", published, Fidelity.APPROXIMATE,
                                      _FACTORY_FIDELITY_DETAIL)
            else:
                _EMPTY_FAST_TARGET = None
        else:
            _DEFAULT_EMPTY_IMPL = None
            _EMPTY_FAST_TARGET = None
    elif name == "zeros" and globals().get("_MAKE_FAST_ZEROS") is not None:
        if _is_stock_constructor_partial("zeros", implementation):
            tensor_type = getattr(root, "Var", None)
            if getattr(tensor_type, "_frontend_backend", None) is jt and _MAKE_FAST_ZEROS is not None:
                for dt_name in ("float32", "float16", "bfloat16", "float64",
                                "int64", "int32", "int16", "int8", "uint8", "bool"):
                    dt_obj = getattr(root, dt_name, None)
                    if dt_obj is not None:
                        _EMPTY_DTYPE_CACHE[dt_obj] = dt_name
                published = _MAKE_FAST_ZEROS(
                    _PY_ZEROS, tensor_type, _EMPTY_DTYPE_CACHE, implementation,
                    context.state, functools.partial(_resolve_default_dtype, root),
                )
                globals()["zeros"] = published
                FACTORY_APIS["zeros"] = published
                register_fidelity("torch.zeros", published, Fidelity.APPROXIMATE,
                                  _FACTORY_FIDELITY_DETAIL)
    elif name == "zeros_like" and globals().get("_MAKE_FAST_ZEROS_LIKE") is not None:
        if _is_stock_constructor_partial("zeros_like", implementation):
            tensor_type = getattr(root, "Var", None)
            if getattr(tensor_type, "_frontend_backend", None) is jt and _MAKE_FAST_ZEROS_LIKE is not None:
                published = _MAKE_FAST_ZEROS_LIKE(
                    _PY_ZEROS_LIKE, tensor_type, root.__dict__, implementation, context.state,
                )
                globals()["zeros_like"] = published
                FACTORY_APIS["zeros_like"] = published
                register_fidelity("torch.zeros_like", published, Fidelity.APPROXIMATE,
                                  _FACTORY_FIDELITY_DETAIL)
    setattr(root, name, published)


def _factory_implementation(value):
    name = getattr(value, "__name__", None)
    if name in FACTORY_APIS and value is FACTORY_APIS[name]:
        return get_install_context(jt).state["factory_implementations"][name]
    return value


def _is_non_overlapping_and_dense(shape, strides):
    if 0 in shape:
        return False
    pairs = sorted((strides[i], shape[i]) for i in range(len(shape)) if shape[i] > 1)
    expected = 1
    for st, sz in pairs:
        if st != expected:
            return False
        expected *= sz
    return True


def _apply_singleton_strides(output, shape, ref_strides):
    if (len(shape) == 0 or len(ref_strides) != len(shape) or output.numel() == 0
            or not _is_non_overlapping_and_dense(shape, ref_strides)):
        return output
    cur = output._storage_strides()
    if len(cur) != len(shape):
        return output
    target = None
    for i, (sz, rst, cst) in enumerate(zip(shape, ref_strides, cur)):
        if sz == 1 and rst >= 0 and rst != cst:
            if target is None:
                target = list(cur)
            target[i] = rst
    if target is not None and hasattr(output, "as_strided"):
        return output.as_strided(shape, tuple(target))
    return output


def _format_constant_like(output, reference, memory_format):
    """Give a freshly filled tensor the requested dense physical order."""
    strides = None
    if memory_format in (CHANNELS_LAST, CHANNELS_LAST_3D):
        shape, rank = tuple(output.shape), output.ndim
        req, label = (4, "channels_last") if memory_format is CHANNELS_LAST else (5, "channels_last_3d")
        if rank != req:
            raise RuntimeError(f"required rank {req} tensor to use {label} format")
        order = [0, *range(2, rank), 1]
    elif memory_format in (None, PRESERVE_FORMAT) and not _has_canonical_contiguous_strides(reference):
        shape = tuple(output.shape)
        rank = len(shape)
        strides = reference._storage_strides()
        # Use the physical order for transposes and positive-stride slices.
        # Expanded axes do not designate a distinct storage dimension.
        if any(size > 1 and stride <= 0 for size, stride in zip(shape, strides)):
            return output
        order = sorted(range(rank), key=lambda axis: (strides[axis], shape[axis]), reverse=True)
    else:
        return output
    if order != list(range(rank)):
        inverse = [0] * rank
        for position, axis in enumerate(order):
            inverse[axis] = position
        physical = output.reshape(tuple(shape[axis] for axis in order))
        output = physical._storage_permute(jt.NanoVector(inverse))
    if strides is not None:
        output = _apply_singleton_strides(output, shape, strides)
    return output


def _allocate_empty_like(input, dtype=None, memory_format=None):
    shape = tuple(input.shape)
    dtype = input.dtype if dtype is None else dtype
    if memory_format is CHANNELS_LAST:
        return empty_channels_last(shape, dtype=dtype)
    if memory_format is CHANNELS_LAST_3D:
        return empty_channels_last_3d(shape, dtype=dtype)
    if memory_format not in (None, PRESERVE_FORMAT, CONTIGUOUS_FORMAT):
        raise TypeError(f"empty_like(): argument 'memory_format' must be torch.memory_format, not {type(memory_format).__name__}")
    if memory_format in (None, PRESERVE_FORMAT) and not _has_canonical_contiguous_strides(input):
        strides = input._storage_strides()
        # Torch densifies a strided slice in its physical axis order. The
        # dimension order matters even when the source has gaps between rows.
        if all(size <= 1 or stride > 0 for size, stride in zip(shape, strides)):
            order = sorted(range(len(shape)), key=lambda axis: (strides[axis], shape[axis]),
                           reverse=True)
            if order != list(range(len(shape))):
                inverse = [0] * len(order)
                for position, axis in enumerate(order):
                    inverse[axis] = position
                storage = jt.empty([shape[axis] for axis in order], dtype=dtype)
                out = storage._storage_permute(jt.NanoVector(inverse))
            else:
                out = jt.empty(shape, dtype=dtype)
            return _apply_singleton_strides(out, shape, strides)
    return jt.empty(shape, dtype=dtype)


def _fresh_cuda_empty(namespace, name, implementation, args, kwargs, device, like):
    # Exact dense ROCm no-grad empty_like can retain the ordinary fresh
    # stopped leaf instead of an additional detached storage alias.
    rocm_like = (name == "empty_like" and jt.compiler.has_rocm and jt.flags.no_grad
                 and type(like) is namespace.Var and like.placement_backend == 3
                 and _has_canonical_contiguous_strides(like))
    if (not args or kwargs.keys() - {"dtype", "device", "requires_grad"}
            or kwargs.get("requires_grad", False) is not False
            or (device is None and (not isinstance(like, jt.Var)
                                    or (like.placement_backend != 1 and not rocm_like)))
            or (device is not None and not _device_is_cuda(device))):
        return None
    if name == "empty":
        # A replacement factory can compute on inputs or return an alias.
        if not _is_stock_constructor_partial("empty", implementation):
            return None
        if _plain_dimensions(args) is None:
            return None
    elif (implementation is not _empty_like_implementation or len(args) != 1
          or not isinstance(like, jt.Var) or getattr(like, "_is_meta", False)):
        return None
    elif not jt.flags.no_grad and not _has_canonical_contiguous_strides(like):
        # Densifying in physical axis order may return a view. In grad mode
        # let the existing constructor apply the frontend's leaf policy.
        return None

    from ..frontend import _placement_request
    tensor_type = namespace.Var
    if getattr(tensor_type, "_frontend_backend", None) is not jt:
        return None
    placement = _placement_request(jt, device, like)
    # The plain EmptyOp also handles explicitly placed ROCm leaves.
    if placement[0] != 1 and not (placement[0] == 3
                                  and ((name == "empty" and device is not None) or rocm_like)):
        return None
    dtype = kwargs.get("dtype")
    if dtype is None:
        dtype = namespace.get_default_dtype() if like is None else like.dtype
    dtype = _dtype_to_str(dtype)

    if _CUDA_FAST_EMPTY is not None:
        if like is None:
            shape_arg = args[0] if len(args) == 1 else args
            fast = _CUDA_FAST_EMPTY(shape_arg, dtype, tensor_type, placement[1])
            if fast is not None:
                return fast
        else:
            shape_arg = _canonical_contiguous_shape(like)
            if shape_arg is not None:
                fast = _CUDA_FAST_EMPTY(shape_arg, dtype, tensor_type, placement[1])
                if fast is not None:
                    return fast

    # These built-ins only allocate a fresh leaf. The native constructors
    # still read the frontend and placement, and the leaf is explicitly stopped.
    token = jt.core._set_tensor_frontend_type(tensor_type)
    try:
        placement_token = jt.core._set_tensor_placement(*placement)
        try:
            result = (_native_creation.empty(*args, dtype=dtype) if like is None
                      else _allocate_empty_like(like, dtype=dtype))
            result._jittor_torch_ext_mutable = True
            result.requires_grad_(False)
            return result
        finally:
            jt.core._reset_tensor_placement(placement_token)
    finally:
        jt.core._reset_tensor_frontend_type(token)


_ORIG_FRESH_CUDA_EMPTY = _fresh_cuda_empty

def _empty_like_implementation(input, **kwargs):
    factory = _allocate_empty_like
    memory_format = kwargs.get("memory_format")
    if memory_format not in (None, PRESERVE_FORMAT):
        factory = functools.partial(factory, memory_format=memory_format)
    return _constructor_adapter("empty_like", factory, True, input, **kwargs)


def _install_empty_like(root):
    """Publish the family-owned stable object at the legacy install step."""
    if not hasattr(root, "empty_like"):
        _publish_factory(root, "empty_like", _empty_like_implementation)


_DROP = ("device", "requires_grad", "layout", "pin_memory", "memory_format", "out", "non_blocking")
_EMPTY_PINNED_HOST = getattr(jt.core, "_empty_pinned_host", None)
_PIN_HOST_TENSOR = getattr(jt.core, "_pin_host_tensor", None)
_IS_PINNED_HOST_VAR = getattr(jt.core, "_is_pinned_host_var", None)
_DEFAULT_FLOAT_FACTORIES = {"zeros", "ones", "empty", "rand", "randn", "eye", "linspace", "logspace", "normal"}
_RANDOM_KERNEL_FACTORIES = frozenset(("rand", "randn", "rand_like", "randn_like", "normal"))
_RANDOM_FLOAT_DTYPES = frozenset(("float16", "bfloat16", "float32", "float64", "complex64", "complex128"))
_ATEN_DTYPE_NAMES = {"bool": "Bool", "uint8": "Byte", "int8": "Char", "int16": "Short", "int32": "Int", "int64": "Long", "uint16": "UInt16", "uint32": "UInt32", "uint64": "UInt64"}

def _broadcast_two_shapes(a, b):
    ndim = max(len(a), len(b))
    pa, pb = (1,) * (ndim - len(a)) + tuple(int(s) for s in a), (1,) * (ndim - len(b)) + tuple(int(s) for s in b)
    out = []
    for da, db in zip(pa, pb):
        if da != db and da != 1 and db != 1:
            raise RuntimeError(f"The size of tensor a ({da}) must match the size of tensor b ({db}) at non-singleton dimension")
        out.append(max(da, db))
    return tuple(out)

def _check_random_kernel_dtype(name, args, kwargs, like, out_arg, requested, owner):
    if name in ("rand", "randn"):
        raw = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list, jt.NanoVector)) else (args or kwargs.get("size") or ())
        if isinstance(raw, (tuple, list, jt.NanoVector)):
            for d in raw:
                if type(d) is int and d < 0: raise RuntimeError(f"Trying to create tensor with negative dimension {d}")
    eff = kwargs.get("dtype")
    if eff is None:
        eff = out_arg.dtype if isinstance(out_arg, jt.Var) else (like.dtype if isinstance(like, jt.Var) else owner.get_default_dtype())
    ds = _dtype_to_str(eff, require_compute=False)
    if name == "normal" and ds in _COMPLEX_COMPONENTS: _complex_normal_refusal()
    if ds not in _RANDOM_FLOAT_DTYPES:
        aten = _ATEN_DTYPE_NAMES.get(ds, ds)
        if name in ("rand", "rand_like"): raise NotImplementedError('"check_uniform_bounds" not implemented for %r' % aten)
        raise NotImplementedError('"normal_kernel_%s" not implemented for %r' % ("cuda" if _device_is_cuda(requested) else "cpu", aten))
_FRESH_LEAF_FACTORIES = frozenset({
    "empty", "zeros", "ones", "full", "arange", "linspace", "logspace",
    "empty_like", "zeros_like", "ones_like", "full_like",
    "rand", "randn", "randint", "randperm", "rand_like", "randn_like",
})
# Identity proves that these allocate from shape/scalar metadata only. A
# replaced factory may return an existing tensor, which still needs detach.
_CONSTANT_LIKE_VALUES = {"zeros_like": 0, "ones_like": 1}
_FRESH_CONSTANT_LIKE = {
    "zeros_like": _native_creation.zeros_like,
    "ones_like": _native_creation.ones_like,
    "full_like": _native_creation.full_like,
}
_TENSOR_ARGUMENT = ("tril", "triu")
#: Factories whose first positional argument supplies default placement.
_TENSOR_FIRST_ARGUMENT = _TENSOR_ARGUMENT + ("multinomial", "bernoulli")


def _creates_fresh_leaf(name, args, kwargs):
    if name in _FRESH_LEAF_FACTORIES:
        return True
    if name == "normal":
        # Tensor mean/std have their own sampling/autograd contract. Only the
        # scalar overload creates a leaf with no input tensor history.
        values = args[:2] + (kwargs.get("mean"), kwargs.get("std"))
        return not any(isinstance(value, jt.Var) for value in values)
    return False


def _torch_cpu_normal_available(dtype):
    if _dtype_to_str(dtype) not in ("float32", "float64"):
        return False
    placement = jt.core._current_tensor_placement()
    return placement[0] == 0 if placement is not None else not jt.flags.use_cuda


def _implicit_torch_cpu_normal(name, original, args, kwargs, default_dtype):
    """Use the native compat stream inside the established factory scope."""
    if name not in ("randn", "randn_like") or original is not getattr(_native_creation, name):
        return None
    if name == "randn_like":
        if not args and set(kwargs) - {"dtype", "input", "x"}:
            return None
        if args and (len(args) != 1 or set(kwargs) - {"dtype"}):
            return None
        reference = args[0] if args else kwargs.get("input", kwargs.get("x"))
        if not isinstance(reference, jt.Var):
            return None
        shape = reference.shape
        dtype = kwargs.get("dtype", reference.dtype)
    else:
        if set(kwargs) - {"dtype"} or not args:
            return None
        shape = _shape_tuple(args[0]) if len(args) == 1 else None
        if shape is None and all(_is_dim(arg) for arg in args):
            shape = args
        if shape is None:
            return None
        dtype = kwargs.get("dtype", default_dtype)
    if not _torch_cpu_normal_available(dtype):
        return None
    return jt.random(shape, _dtype_to_str(dtype), "normal", _torch_normal=True)


def _draw_inputs_require_grad(args, kwargs):
    values = list(args) + [kwargs.get("mean"), kwargs.get("std"),
                           kwargs.get("input")]
    return any(isinstance(value, jt.Var) and bool(value.requires_grad)
               for value in values)


def _shape_dim(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, jt.Var):
        try:
            if int(np.prod(tuple(v.shape))) == 1:
                return int(v.item())
        except EXPECTED as exc:
            swallowed("torch/installers/factories.py _shape_dim: if int(np.prod(tuple(v.shape))) == 1:", exc)
    return v
def _shape_arg(v):
    if isinstance(v, jt.NanoVector):
        return tuple(int(x) for x in v)
    if isinstance(v, tuple):
        return tuple(_shape_dim(x) for x in v)
    if isinstance(v, list):
        return tuple(_shape_dim(x) for x in v)
    return _shape_dim(v)


def _constructor_adapter(name, orig, _accepts_dtype, *args, **kwargs):
    # Native integer arange already constructs a fresh, stopped int64 Var.
    # Placement is established by _invoke_factory; no input normalization,
    # dtype conversion or detach is needed for this common position-ID case.
    # An overridden factory may return an existing tensor, so it must retain
    # the general constructor's conversion and leaf handling below.
    if (name == "arange" and orig is jt.arange and _accepts_dtype and
            1 <= len(args) <= 3 and all(type(value) is int for value in args) and
            kwargs.get("requires_grad", False) is False and
            kwargs.keys() <= {"dtype", "device", "requires_grad"}):
        dtype = kwargs.get("dtype")
        if ((type(dtype) is str and dtype == "int64") or
                dtype is get_install_context(jt).target_namespace.int64):
            out = orig(*args, dtype="int64")
            out._jittor_torch_ext_mutable = True
            return out
    if (orig is _FRESH_CONSTANT_LIKE.get(name)
            and len(args) == (2 if name == "full_like" else 1)
            and isinstance(args[0], jt.Var)
            and (name != "full_like" or type(args[1]) in (int, float, bool))
            and kwargs.get("dtype") is None and kwargs.get("device") is None
            and kwargs.get("requires_grad", False) is False
            and kwargs.keys() <= {"dtype", "device", "requires_grad"}):
        # Placement is already scoped; native like factories inherit dtype.
        # Stop the fresh result's internal constant/broadcast history without
        # creating a second holder through detach or changing the input leaf.
        out = orig(*args)
        if name in _FRESH_CONSTANT_LIKE and not _has_canonical_contiguous_strides(args[0]):
            out = _format_constant_like(out, args[0], None).detach()
        else:
            out.stop_grad()
        out._jittor_torch_ext_mutable = True
        return out
    g = get_install_context(jt).target_namespace
    if (name == "empty" and orig is _native_creation.empty and _accepts_dtype
            and args and kwargs.keys() <= {"device", "dtype", "requires_grad", "pin_memory"}
            and kwargs.get("requires_grad", False) is False):
        shape = _plain_dimensions(args)
        if shape is not None and not kwargs.get("pin_memory", False):
            # EmptyOp creates independent uninitialized storage with the exact
            # dtype. Mark its holder directly to avoid a second detached alias.
            dtype = kwargs.get("dtype")
            dtype = _dtype_to_str(g.get_default_dtype() if dtype is None else dtype)
            out = orig(*args, dtype=dtype)
            out._jittor_torch_ext_mutable = True
            out.requires_grad_(False)
            return out
        if shape is not None and _EMPTY_PINNED_HOST is not None and jt.flags.use_cuda:
            dev_arg = kwargs.get("device")
            if dev_arg is not None:
                is_cpu_req = str(dev_arg).split(":")[0] == "cpu"
            else:
                from ..frontend import _placement_request
                is_cpu_req = _placement_request(jt, None)[0] == 0
            if is_cpu_req:
                shape_nv = shape if isinstance(shape, jt.NanoVector) else jt.NanoVector(tuple(shape))
                dtype = kwargs.get("dtype")
                dtype = _dtype_to_str(g.get_default_dtype() if dtype is None else dtype)
                out = _EMPTY_PINNED_HOST(shape_nv, jt.NanoString(dtype), g.Tensor)
                if out is not None:
                    out._jittor_torch_ext_mutable = True
                    return out
    if name == "empty" and kwargs.get("memory_format") is not None:
        from .compat_final_batch45 import resolve_empty_memory_format
        orig, _accepts_dtype = resolve_empty_memory_format(
            orig, _accepts_dtype, kwargs["memory_format"], CHANNELS_LAST, CHANNELS_LAST_3D,
            CONTIGUOUS_FORMAT, PRESERVE_FORMAT, empty_channels_last, empty_channels_last_3d)
    _requires_grad = bool(kwargs.get("requires_grad", False))
    _pin_memory = bool(kwargs.get("pin_memory", False))
    _ctor_out = kwargs.get("out") if name in ("normal", "rand", "randn", "randperm") else None
    if _ctor_out is not None:
        _validate_factory_out(g, name, _ctor_out, kwargs.get("dtype"), kwargs.get("device"))
        if kwargs.get("dtype") is None: kwargs["dtype"] = _ctor_out.dtype
    fresh_like = name in ("empty_like", "zeros_like", "ones_like", "full_like")
    fresh_leaf = _creates_fresh_leaf(name, args, kwargs)
    input_requires_grad = not fresh_leaf and any(
        isinstance(v, jt.Var) and v.requires_grad for v in tuple(args) + tuple(kwargs.values()))
    memory_format = kwargs.get("memory_format")
    for k in _DROP: kwargs.pop(k, None)
    _takes_shape = not (name.endswith("_like") or name in _TENSOR_ARGUMENT or name == "normal")
    if name == "normal":
        for k in ("mean", "std"):
            if isinstance(kwargs.get(k), np.generic): kwargs[k] = kwargs[k].item()
        if args:
            head = tuple(a.item() if isinstance(a, np.generic) else a for a in args[:2])
            if len(head) == 1 and isinstance(head[0], jt.Var) and "std" not in kwargs: head = (head[0], 1.0)
            args = head + ((_shape_arg(args[2]),) + args[3:] if len(args) >= 3 else ())
        elif isinstance(kwargs.get("mean"), jt.Var) and "std" not in kwargs:
            kwargs["std"] = 1.0
        if kwargs.get("size") is not None:
            sz = _shape_arg(kwargs.pop("size"))
            if not args: args = (kwargs.pop("mean", 0.0), kwargs.pop("std", 1.0), sz)
            elif len(args) < 3: kwargs["size"] = sz
        m_v, s_v = (args[0] if args else kwargs.get("mean", 0.0)), (args[1] if len(args) > 1 else kwargs.get("std", 1.0))
        if isinstance(m_v, jt.Var) or isinstance(s_v, jt.Var):
            if len(args) < 3 and kwargs.get("size") is None:
                kwargs["size"] = (_broadcast_two_shapes(m_v.shape, s_v.shape) if isinstance(m_v, jt.Var) and isinstance(s_v, jt.Var)
                                  else tuple(int(d) for d in (m_v if isinstance(m_v, jt.Var) else s_v).shape))
            if kwargs.get("dtype") is None: kwargs["dtype"] = _jittor_dtype_name((m_v if isinstance(m_v, jt.Var) else s_v).dtype)
    elif args and name in ("arange", "logspace"):
        args = tuple(a.item() if isinstance(a, np.generic) else a for a in args)
    elif args and _takes_shape:
        args = tuple(_shape_arg(a) for a in args)
    if _takes_shape and args and (isinstance(args[0], jt.NanoVector) or (isinstance(args[0], tuple) and type(args[0]) is not tuple)):
        args = (tuple(int(x) for x in args[0]),) + tuple(args[1:])
    if name != "normal" and "size" in kwargs and not args:
        args = (_shape_arg(kwargs.pop("size")),)
    if args and name in ("zeros", "ones", "empty", "rand", "randn"):
        args = tuple(tuple(int(x) if isinstance(x, (bool, np.bool_)) else x for x in a)
                     if isinstance(a, tuple) else (int(a) if isinstance(a, (bool, np.bool_)) else a) for a in args)
    if name == "empty" and args:
        dims = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        for dim in dims:
            if type(dim) is int and dim < 0:
                raise RuntimeError("Trying to create tensor with negative dimension")
    if "fill_value" in kwargs:
        args = tuple(args) + (kwargs.pop("fill_value"),)
    _cast_to = None
    if name == "randint" and kwargs.get("dtype") is None:
        kwargs["dtype"] = "int64"
    if "dtype" not in kwargs and name in _DEFAULT_FLOAT_FACTORIES:
        default_dtype = _dtype_to_str(g.get_default_dtype())
        if _jittor_dtype_name(default_dtype) != "float32":
            if _accepts_dtype:
                kwargs["dtype"] = default_dtype
            else:
                _cast_to = default_dtype
    if fresh_like and kwargs.get("dtype", False) is None:
        # Unlike size factories, explicit None follows the input dtype.
        kwargs.pop("dtype")
    if "dtype" in kwargs:
        if kwargs["dtype"] is None:
            # torch.empty/zeros(..., dtype=None) -> the default dtype.
            # jittor's factories reject dtype=None, so resolve it.
            if _accepts_dtype:
                try:
                    kwargs["dtype"] = _dtype_to_str(g.get_default_dtype())
                except EXPECTED as exc:
                    swallowed("torch/installers/factories.py wrapped: kwargs['dtype'] = _dtype_to_str(g.get_default_dtype())", exc)
                    kwargs.pop("dtype")
            else:
                kwargs.pop("dtype")
        elif _accepts_dtype:
            kwargs["dtype"] = _dtype_to_str(kwargs["dtype"])
            _cast_to = kwargs["dtype"]
        else:
            # ones_like / tril / triu have no dtype param in jittor; torch
            # accepts one. Pop it and cast the result instead.
            _cast_to = _dtype_to_str(kwargs.pop("dtype"))
    # rand_like/randn_like inherit the input dtype when dtype= is omitted, so
    # the complex check must see that inherited dtype, not just an explicit one.
    _draw_dtype = _cast_to
    if (_draw_dtype is None and name.endswith("_like") and args
            and isinstance(args[0], jt.Var)):
        _inherited = _jittor_dtype_name(args[0].dtype)
        if _inherited in _COMPLEX_COMPONENTS:
            _draw_dtype = _inherited
    if _draw_dtype in _COMPLEX_COMPONENTS and name in _COMPLEX_RANDOM_FACTORIES:
        shape = _complex_random_shape(name, args)
        if shape is None:
            raise NotImplementedError(
                "torch.%s on a complex dtype needs a resolvable shape for the "
                "two-draw composition" % name)
        out = _complex_random(name, shape, _draw_dtype)
    elif _cast_to in _COMPLEX_COMPONENTS and name == "normal":
        _complex_normal_refusal()
    elif name == "full" and orig is _native_creation.full and (
        _cast_to in _COMPLEX_COMPONENTS
        or (_cast_to == "uint64" and isinstance(args[1], int) and args[1] > _SCALAR_INT64_MAX)
        or (
            _cast_to == "float64"
            and isinstance(args[1], float)
            and math.isfinite(args[1])
            and (
                abs(args[1]) > _FLOAT_FILL_MAX["float32"]
                or float(np.float32(args[1])) != args[1]
            )
        )
    ):
        # ArrayOp preserves complex, >INT64_MAX uint64, and full-precision float64 fills.
        shape, value = args
        for dim in shape:
            if dim < 0:
                raise RuntimeError("Trying to create tensor with negative dimension")
        out = jt.array(np.asarray(value, dtype=_cast_to), dtype=_cast_to).broadcast(shape)._as_tensor()
    else:
        out = None
        if name in ("randn", "randn_like"):
            out = _implicit_torch_cpu_normal(name, orig, args, kwargs, g.get_default_dtype())
        if out is None:
            out = orig(*args, **kwargs)
    # Typed factories can already return the requested dtype. A final cast
    # should convert values, rather than repeat frontend dispatch unchanged.
    if (_cast_to is not None and
            _jittor_dtype_name(out.dtype) != _jittor_dtype_name(_cast_to)):
        out = out.cast(_cast_to)
    if name in _FRESH_CONSTANT_LIKE and orig is _FRESH_CONSTANT_LIKE[name] and args:
        out = _format_constant_like(out, args[0], memory_format)
    if fresh_leaf or not (_requires_grad or input_requires_grad):
        # Internal allocation/cast nodes do not create public history for a
        # fresh factory, or for an operation whose tensor inputs are stopped.
        out = out.detach()
    out._jittor_torch_ext_mutable = True
    if _requires_grad:
        _validate_size_grad(out)
    if fresh_leaf or (_requires_grad and not out.requires_grad):
        out.requires_grad_(_requires_grad)
        if _requires_grad:
            _torch_register_leaf(out)
    if _pin_memory and (out.placement_backend == 0 or (out.placement_backend < 0 and not jt.flags.use_cuda)):
        if (_PIN_HOST_TENSOR is not None and jt.flags.use_cuda and out.numel() > 0
                and not (_IS_PINNED_HOST_VAR is not None and _IS_PINNED_HOST_VAR(out))):
            pinned = _PIN_HOST_TENSOR(out, g.Tensor)
            if pinned is not None and pinned._mem_ptr_now:
                pinned._jittor_torch_ext_mutable = True
                if _requires_grad:
                    pinned.requires_grad_(True)
                    pinned.sync(False, False)
                    _torch_register_leaf(pinned)
                out = pinned
        elif not jt.flags.use_cuda and out.numel() > 0:
            try:
                setattr(out, "_jittor_torch_pinned", True)
            except (AttributeError, TypeError) as exc:
                swallowed("torch/installers/factories.py _constructor_adapter: setattr(out, '_jittor_torch_pinned', True)",
                          exc, "is_pinned() will report False for a tensor created with pin_memory=True")
    return _write_factory_out(name, _ctor_out, out, _requires_grad) if _ctor_out is not None else out


def _wrap_constructors(g):
    # Keep a subset of _FACTORY_NAMES (minus `eye`, which owns its placement).
    for name in ("zeros", "ones", "empty", "full", "arange", "rand", "randn",
                 "randint", "randperm", "linspace", "zeros_like",
                 "ones_like", "empty_like", "full_like", "randn_like",
                 "rand_like", "tril", "triu", "normal"):
        original = getattr(g, name, None)
        if original is None or original is FACTORY_APIS.get(name):
            continue
        accepts_dtype = _native_accepts_dtype(original)
        _publish_factory(g, name, functools.partial(
            _constructor_adapter, name, original, accepts_dtype))


def _linspace_cpu_float32(start, end, steps, dtype=None):
    """Torch CPU FP32 scalar rounding and two-ended interpolation.

    Only the factory's scalar metadata is converted on the host. Values are
    generated by Jittor operations in the caller's CPU construction scope.
    The constructor adapter still owns leaf, dtype and requires-grad policy.
    """
    if steps < 0:
        raise RuntimeError("number of steps must be non-negative")
    if steps == 0:
        return jt.empty((0,), dtype="float32")
    with np.errstate(all="ignore"):
        first = np.float32(start)
        if steps == 1:
            if np.isfinite(first):
                return jt.full((1,), float(first), dtype="float32")
            return jt.array(np.array([first], dtype=np.float32), dtype="float32")
        last = np.float32(end)
        # ATen's CPU kernel casts endpoints before subtracting/dividing in FP32.
        step = np.float32(np.float32(last - first) / np.float32(steps - 1))
    index = jt.index((steps,))[0]
    remaining = (steps - 1 - index).cast("float32")
    if np.isfinite(first) and np.isfinite(last) and np.isfinite(step):
        first_v = float(first)
        last_v = float(last)
        step_v = float(step)
    else:
        # Keep non-finite scalars out of C++ literal codegen by using 0-D arrays.
        first_v = jt.array(first, dtype="float32")
        last_v = jt.array(last, dtype="float32")
        step_v = jt.array(step, dtype="float32")
    left = index.cast("float32") * step_v + first_v
    right = last_v - remaining * step_v
    return jt.where(index < steps // 2, left, right)


def _linspace_adapter(original, *args, dtype=None, **kwargs):
    # torch.linspace(start, end, steps): mmdet (DETR reference points) passes
    # tensor/float scalars for start/end and a tensor for steps; jittor needs
    # python float start/end and an int steps.
    args = list(args)
    if len(args) >= 1 and hasattr(args[0], "item"): args[0] = float(args[0])
    if len(args) >= 2 and hasattr(args[1], "item"): args[1] = float(args[1])
    if "start" in kwargs and hasattr(kwargs["start"], "item"):
        kwargs["start"] = float(kwargs["start"])
    if "end" in kwargs and hasattr(kwargs["end"], "item"):
        kwargs["end"] = float(kwargs["end"])
    if len(args) >= 3 and not isinstance(args[2], int): args[2] = int(args[2])
    if "steps" in kwargs and not isinstance(kwargs["steps"], int):
        kwargs["steps"] = int(kwargs["steps"])
    # Keep the shared constructor policy and custom factory replacements,
    # while remaining self-contained when AST-extracted in structure tests.
    _ctor = globals().get("_constructor_adapter")
    _orig_args = getattr(original, "args", None)
    if (_ctor is not None
            and getattr(original, "func", None) is _ctor
            and isinstance(_orig_args, tuple) and len(_orig_args) == 3
            and _orig_args[0] == "linspace" and _orig_args[1] is getattr(jt, "linspace", None)
            and not getattr(original, "keywords", None)
            and not _is_meta_device_request(kwargs.get("device"))):
        import functools as _functools
        from ..frontend import _placement_request
        target = get_install_context(jt).target_namespace
        resolved_dtype = _dtype_to_str(dtype if dtype is not None else target.get_default_dtype())
        bounds = (args[0] if args else kwargs.get("start"),
                  args[1] if len(args) > 1 else kwargs.get("end"))
        scalar_bounds = all(isinstance(value, (int, float, np.integer, np.floating))
                            for value in bounds)
        _lin_req = _placement_request(
            jt,
            kwargs.get("device") if kwargs.get("device") is not None
            else getattr(kwargs.get("out"), "device", None),
        ) if resolved_dtype == "float32" and scalar_bounds else None
        if _lin_req is not None and _lin_req[0] == 0:
            original = _functools.partial(_ctor, "linspace", _linspace_cpu_float32, True)
    if dtype is not None:
        # The constructor casts before detaching/registering the fresh leaf.
        # A cast here creates another holder after that registration.
        kwargs["dtype"] = dtype
    return original(*args, **kwargs)


#: A generator changes the random stream, not the public default dtype.
_INTEGER_DRAWS = {"randperm": "int64", "randint": "int64"}

#: Native complex dtypes and the real dtype each part is drawn from.
_COMPLEX_COMPONENTS = {"complex64": "float32", "complex128": "float64"}

#: Random factories defined over a complex dtype. torch draws the real
#: and imaginary parts independently over the same shape and distribution.
_COMPLEX_RANDOM_FACTORIES = frozenset({
    "rand", "randn", "rand_like", "randn_like",
})


def _complex_random_shape(name, args):
    """The shape a complex random factory would draw (None if unresolvable)."""
    if name.endswith("_like"):
        return (tuple(int(s) for s in args[0].shape) if args else None)
    if len(args) == 1:
        resolved = _shape_tuple(args[0])
        if resolved is not None:
            return resolved
    if args and all(_is_dim(a) for a in args):
        return tuple(int(a) for a in args)
    return None


def _complex_random(name, shape, dtype, generator=None):
    """Draw a complex tensor from two independent real native draws."""
    component = _COMPLEX_COMPONENTS[dtype]
    distribution = "normal" if name.startswith("randn") else "uniform"
    real = jt.random(list(shape), component, distribution, generator=generator)
    imag = jt.random(list(shape), component, distribution, generator=generator)
    return jt.nn.view_as_complex(jt.stack([real, imag], dim=-1))


def _complex_normal_refusal():
    raise NotImplementedError(
        "torch.normal does not sample complex dtypes: the core has no "
        "complex normal kernel; use torch.randn for a complex normal draw")


def _is_dim(value):
    """True for something torch accepts as one dimension of a shape."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _shape_tuple(value):
    """Return ``value`` as an int shape tuple (including ``NanoVector``), or None."""
    if isinstance(value, jt.NanoVector):
        return tuple(int(s) for s in value)
    if isinstance(value, (tuple, list)) and all(_is_dim(s) for s in value):
        return tuple(int(s) for s in value)
    return None


def _native_generator(generator):
    """Validate placement before a native stream reserves or draws anything."""
    if generator is None:
        return None
    context = get_install_context(jt)
    default = getattr(context.target_namespace, "default_generator", None)
    native = getattr(generator, "_native", None)
    from ..generator import Generator
    if generator is not default and (not isinstance(generator, Generator)
                                     or not isinstance(native, jt.Generator)):
        raise TypeError("generator must be a torch.Generator")
    placement = jt.core._current_tensor_placement()
    backend, ordinal = placement if placement is not None else (0, 0)
    selected = str(getattr(native, "device", "cpu"))
    kind = selected.split(":", 1)[0]
    expected = {0: "cpu", 1: "cuda", 2: "acl"}.get(backend, "unsupported")
    if kind != expected:
        raise RuntimeError("Expected a '%s' device type for generator but found '%s'" % (expected, kind))
    if kind in ("cuda", "acl"):
        index = int(selected.split(":", 1)[1])
        if index != ordinal:
            raise RuntimeError("Generator and output must use the same %s device" % kind.upper())
    return native


def _draw_from_generator(name, generator, args, kwargs):
    """Adapt signatures to existing native samplers, retaining their PRNG owner."""
    out = kwargs.get("out")
    if out is not None:
        namespace = get_install_context(jt).target_namespace
        _validate_factory_out(namespace, name, out, kwargs.get("dtype"), kwargs.get("device"))
        # The generator overload resizes the destination even at equal shape.
        # A trainable destination is invalid even when grad recording is off.
        if name in ("rand", "randn") and out.requires_grad:
            raise RuntimeError("cannot resize variables that require grad")
    native = _native_generator(generator)
    if native is None:
        return None
    src = None
    values_args = ()
    if name.endswith("_like"):
        src = args[0] if args else kwargs.get("input")
        shape = tuple(int(s) for s in src.shape)
    elif name in ("multinomial", "bernoulli"):
        src = args[0] if args else kwargs.get("input")
        shape = tuple(int(s) for s in src.shape)
    elif name == "randperm":
        n = args[0] if args else kwargs.get("n")
        if not _is_dim(n):
            raise TypeError("randperm expects an integer n")
        shape = (int(n),)
    elif name in ("normal", "randint"):
        values_args = list(args)
        size = kwargs.get("size")
        if name == "normal":
            mean = kwargs.get("mean", values_args[0] if values_args else 0.0)
            std = kwargs.get("std", values_args[1] if len(values_args) > 1 else 1.0)
            src = mean if isinstance(mean, jt.Var) else std if isinstance(std, jt.Var) else None
            if size is None and len(values_args) > 2: size = values_args[2]
            shape = (_broadcast_two_shapes(mean.shape, std.shape) if isinstance(mean, jt.Var) and isinstance(std, jt.Var) and size is None
                     else tuple(int(s) for s in src.shape) if src is not None and size is None else _shape_tuple(size))
        else:
            if size is None and values_args:
                size = values_args.pop()
            shape = _shape_tuple(size)
    else:
        shape = _shape_tuple(args[0]) if len(args) == 1 else None
        if shape is None and args and all(_is_dim(a) for a in args):
            shape = tuple(int(a) for a in args)
        if shape is None and not args:
            shape = _shape_tuple(kwargs.get("size"))
    if shape is None:
        raise TypeError("%s requires a valid size for an explicit generator" % name)
    dtype = out.dtype if out is not None else kwargs.get("dtype")
    if dtype is not None:
        cast_to = _dtype_to_str(dtype)
    elif src is not None:
        cast_to = _dtype_to_str(src.dtype)
    elif name in _INTEGER_DRAWS:
        cast_to = _INTEGER_DRAWS[name]
    else:
        cast_to = _dtype_to_str(get_install_context(jt).target_namespace.get_default_dtype())
    # Initial ACL private-stream contract: native float32 uniform only. Reject
    # before creating any draw; transforms such as exponential_ explicitly
    # request this uniform dtype through their existing implementation.
    if str(native.device).split(":", 1)[0] == "acl" and (
            name not in ("rand", "rand_like") or cast_to != "float32"):
        raise NotImplementedError("ACL private Generator supports float32 uniform draws only")
    if name in ("randn", "randn_like", "rand", "rand_like"):
        if cast_to in _COMPLEX_COMPONENTS:
            t = _complex_random(name, shape, cast_to, generator=native)
        else:
            distribution = "normal" if name.startswith("randn") else "uniform"
            if distribution == "normal" and _torch_cpu_normal_available(cast_to):
                t = jt.random(shape, cast_to, distribution, generator=native, _torch_normal=True)
            else:
                t = jt.random(shape, cast_to, distribution, generator=native)
    elif name == "normal":
        if cast_to in _COMPLEX_COMPONENTS: _complex_normal_refusal()
        t = jt.normal(mean, std, size=shape, dtype=cast_to, generator=native)
        if _jittor_dtype_name(t.dtype) != cast_to: t = t.cast(cast_to)
    elif name == "randint":
        if "high" in kwargs:
            low = kwargs.get("low", values_args[0] if values_args else 0)
            high = kwargs["high"]
        elif len(values_args) >= 2:
            low, high = values_args[0], values_args[1]
        elif len(values_args) == 1:
            low, high = kwargs.get("low", 0), values_args[0]
        else:
            raise TypeError("randint requires high")
        t = jt.randint(low, high, shape, dtype=cast_to, generator=native)
    elif name == "randperm":
        t = jt.randperm(shape[0], dtype=cast_to, generator=native)
    elif name == "multinomial":
        count = args[1] if len(args) > 1 else kwargs.get("num_samples")
        replacement = args[2] if len(args) > 2 else kwargs.get("replacement", False)
        t = jt.multinomial(src, count, replacement, generator=native)
    elif name == "bernoulli":
        t = jt.bernoulli(src, generator=native)
    else:
        raise NotImplementedError("%s does not support an explicit native generator" % name)
    if out is not None:
        return _write_factory_out(name, out, t, kwargs.get("requires_grad", False))
    if _creates_fresh_leaf(name, args, kwargs):
        t = t.detach()
    t._jittor_torch_ext_mutable = True
    requires_grad = bool(kwargs.get("requires_grad", False))
    if requires_grad:
        if not bool(t.requires_grad):
            t.requires_grad_(True)
        _torch_register_leaf(t)
    elif bool(t.requires_grad) and not _draw_inputs_require_grad(args, kwargs):
        # The native draw flags its result even when no input asks for a
        # gradient; torch's factory result is a leaf that does not require
        # one. A non-leaf refuses the flag change, so cut it outright.
        if t.is_backward_leaf:
            t.requires_grad_(False)
        else:
            t.stop_grad()
    return t


_BERNOULLI_UNSET = object()

def _bernoulli_adapter(original, input, p=_BERNOULLI_UNSET, *, generator=None, **kwargs):
    """Route the scalar-p overload through the same sampler as Tensor.bernoulli."""
    if p is not _BERNOULLI_UNSET:
        if p is None: raise TypeError("bernoulli(input, p) expects a scalar probability")
        if generator is not None:
            native = _native_generator(generator)
            if native is not None and str(native.device).split(":", 1)[0] == "acl":
                raise NotImplementedError("ACL private Generator supports float32 uniform draws only")
        if kwargs: raise TypeError("bernoulli(input, p) accepts only generator as a keyword option")
        if isinstance(p, jt.Var):
            if p.ndim != 0 or p.requires_grad: raise TypeError("bernoulli(input, p) expects a scalar probability")
            p = p.item()
        return input.bernoulli(p, generator=generator)
    if not isinstance(input, jt.Var): raise TypeError("bernoulli(): argument 'input' must be Tensor")
    out = kwargs.pop("out", None)
    if kwargs: raise TypeError("bernoulli() got an unexpected keyword argument %r" % next(iter(kwargs)))
    if out is not None and not isinstance(out, jt.Var): raise TypeError("bernoulli(): out must be a Tensor")
    in_dt = _jittor_dtype_name(input.dtype)
    if in_dt not in ("float16", "bfloat16", "float32", "float64"):
        aten = _ATEN_DTYPE_NAMES.get(in_dt, {"complex64": "ComplexFloat", "complex128": "ComplexDouble"}.get(in_dt, in_dt))
        if input.is_cuda: raise RuntimeError("expected probabilities tensor to have floating type, got %s" % aten)
        kern = "bernoulli_tensor_cpu_self_" if in_dt.startswith("complex") else "bernoulli_tensor_cpu_p_"
        raise NotImplementedError('"%s" not implemented for %r' % (kern, aten))
    res = _draw_from_generator("bernoulli", generator, (input,), {}) if generator is not None else None
    if res is None: res = original(input)
    if out is not None:
        from .core import _write_tensor_out
        out_dt = _jittor_dtype_name(out.dtype)
        if out_dt.startswith("complex"): raise RuntimeError("bernoulli_ requires a real or integral tensor")
        return _write_tensor_out(out, res.detach().cast(out_dt), "bernoulli", (input,))
    return res

def _randint_adapter(original, *args, generator=None, **kwargs):
    """Accept torch.randint's (low[, high], size) positional and keyword spellings."""
    out = kwargs.pop("out", None)
    if out is not None:
        namespace = get_install_context(jt).target_namespace
        _validate_factory_out(namespace, "randint", out, kwargs.get("dtype"), kwargs.get("device"))
        if kwargs.get("dtype") is None: kwargs["dtype"] = out.dtype
        if kwargs.get("device") is None: kwargs["device"] = out.device
    size = kwargs.pop("size", None)
    low = kwargs.pop("low", None)
    high = kwargs.pop("high", None)
    positional = list(args)
    if size is None and len(positional) >= 2:
        size = positional.pop()
    if high is None:
        if len(positional) == 1:
            high = positional.pop()
        elif len(positional) == 2:
            low, high = positional[0], positional[1]
            positional.clear()
        elif len(positional) > 2:
            raise TypeError("randint() takes at most 3 positional arguments")
    elif positional:
        if len(positional) == 1 and low is None:
            low = positional.pop()
        else:
            raise TypeError("randint() got multiple values for an argument")
    if high is None:
        raise TypeError("randint() missing required argument 'high'")
    if size is None:
        raise TypeError("randint() missing required argument 'size'")
    if low is None:
        low = 0

    def _scalar(value):
        return int(value.item()) if isinstance(value, jt.Var) else int(value)

    shape = (tuple(_scalar(dim) for dim in size)
             if isinstance(size, (jt.NanoVector, tuple, list))
             else (_scalar(size),))
    result = _random_adapter(original, _scalar(low), _scalar(high), shape,
                             generator=generator, _name="randint", **kwargs)
    if out is not None:
        return _write_factory_out("randint", out, result, kwargs.get("requires_grad", False))
    return result


def _random_adapter(original, *args, generator=None, _name=None, **kwargs):
    from jittor.compat.torch.installers.numerical.batching import current_vmap_randomness
    if current_vmap_randomness() == "error":
        raise RuntimeError(
            "vmap: called random operation while in randomness error mode. "
            "Please use the 'randomness' argument to vmap to specify a randomness "
            "mode ('same' or 'different')."
        )
    if _name == "bernoulli":
        return _bernoulli_adapter(original, *args, generator=generator, **kwargs)
    if generator is None:
        return original(*args, **kwargs)
    drawn = _draw_from_generator(_name, generator, args, kwargs)
    return original(*args, **kwargs) if drawn is None else drawn


def _install_random_and_linspace(g):
    _publish_factory(g, "logspace", functools.partial(
        _constructor_adapter, "logspace", _native_random.logspace, True))
    original = _factory_implementation(getattr(g, "linspace", None))
    if original is not None:
        _publish_factory(g, "linspace", functools.partial(_linspace_adapter, original))
    for name in ("randn", "rand", "randint", "randperm", "normal",
                 "randn_like", "rand_like", "multinomial", "bernoulli"):
        original = _factory_implementation(getattr(g, name, None))
        if original is None:
            continue
        if name == "randint":
            # torch's size=/high= spellings need their own normalization before
            # the constructor adapter sees a shape in the low slot.
            _publish_factory(g, name, functools.partial(_randint_adapter, original))
        else:
            _publish_factory(g, name,
                             functools.partial(_random_adapter, original, _name=name))
