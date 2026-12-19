"""Torch-compatible tensor factories.

Jittor's constructors take a shape and a dtype; torch's take a shape and half a
dozen kwargs about where the result should live and whether it records a
gradient. This module wraps the former into the latter, and does the same for
the random samplers, whose torch signatures carry a ``generator=``.

Split out of the tensor installer, which it runs as part of.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core import var as _native_creation
from jittor._runtime.dispatch import backend_op

_BACKEND_SHAPE = backend_op("shape")

import functools
import inspect
from ..context import get_install_context
from ..api_delegates import bind_delegates

import jittor as jt
import numpy as np

from ..types import (
    _device_is_cpu, _device_is_cuda, _dtype_to_str,
    _make_cpu_resident, _make_cuda_resident, in_meta_device_context,
)
from ..nested import _torch_register_leaf
from ..tensor_layout import CHANNELS_LAST_3D, empty_channels_last_3d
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
    "linspace", "multinomial", "normal", "ones", "ones_like", "rand",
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

    Jittor has no meta backend; callers that honour the request do so through
    the observable-meta contract (see ``device.__enter__``), not by silently
    picking a real device.
    """
    if value is None:
        return False
    name = getattr(value, "type", None)
    if name is None:
        name = str(value).split(":", 1)[0]
    return name == "meta"


_TENSOR_FRONTEND = None


def _invoke_factory(name, args, kwargs):
    global _TENSOR_FRONTEND
    context = get_install_context(jt)
    implementation = context.state.get("factory_implementations", {}).get(name)
    if implementation is None:
        raise RuntimeError("torch.%s is not installed" % name)
    tensor_frontend = _TENSOR_FRONTEND
    if tensor_frontend is None:
        from ..frontend import tensor_frontend
        _TENSOR_FRONTEND = tensor_frontend
    like = args[0] if args and (name.endswith("_like") or name in _TENSOR_FIRST_ARGUMENT) else None
    if name == "randn_like" and not args:
        like = kwargs.get("input", kwargs.get("x"))
    elif name == "normal":
        mean = kwargs.get("mean", args[0] if args else None)
        std = kwargs.get("std", args[1] if len(args) > 1 else None)
        like = mean if isinstance(mean, jt.Var) else std if isinstance(std, jt.Var) else None
    if like is not None:
        like_tp = type(like)
        if like_tp is not context.target_namespace.Var and like_tp is not jt.Var:
            from .cuda.api import _torch_function_override
            tf = _torch_function_override(like_tp)
            if tf is not None:
                public_api = getattr(context.target_namespace, name)
                return tf(public_api, (like_tp,), args, kwargs)
    requested = kwargs.get("device")
    # ``torch.arange(tensor_bound)`` inherits the bound tensor's device when no
    # explicit device is supplied. This matters for CUDA scalar bounds used by
    # multimodal position-grid construction. Keep the general factory default
    # for ordinary Python bounds and never let a tensor step decide placement.
    if requested is None and name == "arange":
        for value in args[:2]:
            if isinstance(value, jt.Var):
                requested = "cuda" if value.is_cuda else "cpu"
                break
    meta = _is_meta_device_request(requested) or (
        requested is None
        and (
            (like is None and in_meta_device_context())
            or (isinstance(like, jt.Var) and getattr(like, "_jittor_torch_meta", False))
        )
    )
    if not meta and (name == "empty" or name == "empty_like"):
        result = _fresh_cuda_empty(context.target_namespace, name, implementation, args,
                                   kwargs, requested, like)
        if result is not None:
            return result
    # torch's meta tensors carry shape/dtype only; Jittor has no meta backend,
    # so the same contract `with torch.device("meta")` uses applies here: the
    # Var is really allocated (on the host) and reports "meta" via the
    # `_jittor_torch_meta` mark that `Tensor.device`/`is_meta` read.
    with tensor_frontend(context.target_namespace.Var,
                         device="cpu" if meta else requested, like=like):
        result = implementation(*args, **kwargs)
    if meta:
        try:
            result._jittor_torch_meta = True
        except (AttributeError, TypeError) as exc:
            swallowed("torch/installers/factories.py _invoke_factory: meta mark", exc)
    return result


def _is_floating_bound(value):
    if isinstance(value, jt.Var):
        return _jittor_dtype_name(value.dtype).startswith(("float", "bfloat"))
    return isinstance(value, (float, np.floating))


_CUDA_EAGER_ARANGE_I64 = getattr(jt.core, "_cuda_eager_arange_i64", None)
_CUDA_FAST_EMPTY = getattr(jt.core, "_cuda_fast_empty", None)
_CUDA_FAST_ZEROS = getattr(jt.core, "_cuda_fast_zeros", None)
_MAKE_FAST_EMPTY = getattr(jt.core, "_make_fast_empty", None)
_MAKE_FAST_ZEROS = getattr(jt.core, "_make_fast_zeros", None)
_EMPTY_FAST_KWARGS = frozenset(("dtype", "device", "requires_grad"))
_DEFAULT_EMPTY_IMPL = None
_EMPTY_FAST_TARGET = None
_EMPTY_DTYPE_CACHE = {}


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


def _linspace_values(dtype, start, end, steps):
    start, end, steps = map(_range_scalar, (start, end, steps))
    if type(steps) is not int:
        raise TypeError("linspace(): steps must be an integer")
    if steps < 0:
        raise RuntimeError("number of steps must be non-negative")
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
        else:
            values = _linspace_values(dtype, *args, **bounds)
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
                    res = _CUDA_EAGER_ARANGE_I64(
                        start, length, step,
                        get_install_context(jt).target_namespace.Var,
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
            kwargs["dtype"] = "int64"
        else:
            bounds = tuple(args[:3]) + tuple(kwargs[k] for k in ("start", "end", "step") if k in kwargs)
            kwargs = dict(kwargs)
            kwargs["dtype"] = (get_install_context(jt).target_namespace.get_default_dtype()
                               if any(_is_floating_bound(value) for value in bounds) else "int64")
    return _invoke_factory("arange", args, kwargs)


def bernoulli(*args, **kwargs):
    return _invoke_factory("bernoulli", args, kwargs)


def empty(*args, **kwargs):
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
                    if state.get("factory_implementations", {}).get("empty") is impl:
                        req_dtype = kwargs.get("dtype")
                        if req_dtype is None:
                            req_dtype = namespace.get_default_dtype()
                        if type(req_dtype) is str:
                            dt_name = req_dtype
                        else:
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


def empty_like(*args, **kwargs):
    if (not kwargs and len(args) == 1 and _CUDA_FAST_EMPTY is not None
            and _EMPTY_FAST_TARGET is not None):
        x = args[0]
        if (isinstance(x, jt.Var) and not getattr(x, "_jittor_torch_meta_data", False)
                and int(x.placement_backend) in (1, 2) and x._storage_is_contiguous()):
            dt_name = _EMPTY_DTYPE_CACHE.get(x.dtype)
            if dt_name is None:
                dt_name = _dtype_to_str(x.dtype)
                _EMPTY_DTYPE_CACHE[x.dtype] = dt_name
            if dt_name is not None:
                res = _CUDA_FAST_EMPTY(tuple(x.shape), dt_name, _EMPTY_FAST_TARGET[1], int(x.device_id))
                if res is not None:
                    return res
    return _invoke_factory("empty_like", args, kwargs)


def full(*args, **kwargs):
    return _invoke_factory("full", args, kwargs)


def full_like(*args, **kwargs):
    return _invoke_factory("full_like", args, kwargs)


def linspace(*args, **kwargs):
    if kwargs.get("out") is not None:
        return _range_out("linspace", args, **kwargs)
    return _invoke_factory("linspace", args, kwargs)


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


def tril(*args, **kwargs):
    if args and isinstance(args[0], jt.Var) and not getattr(args[0], "_jittor_torch_meta", False):
        if len(args) <= 2 and (not kwargs or (len(kwargs) == 1 and "diagonal" in kwargs)):
            x = args[0]
            if x.ndim >= 2:
                diag = args[1] if len(args) == 2 else kwargs.get("diagonal", 0)
                res = _BACKEND_SHAPE(x, 0, int(diag), 3)
                if res is not None:
                    return res
    return _invoke_factory("tril", args, kwargs)


def triu(*args, **kwargs):
    if args and isinstance(args[0], jt.Var) and not getattr(args[0], "_jittor_torch_meta", False):
        if len(args) <= 2 and (not kwargs or (len(kwargs) == 1 and "diagonal" in kwargs)):
            x = args[0]
            if x.ndim >= 2:
                diag = args[1] if len(args) == 2 else kwargs.get("diagonal", 0)
                res = _BACKEND_SHAPE(x, 0, int(diag), 2)
                if res is not None:
                    return res
    return _invoke_factory("triu", args, kwargs)


def zeros(*args, **kwargs):
    return _invoke_factory("zeros", args, kwargs)


_PY_ZEROS = zeros


def zeros_like(*args, **kwargs):
    if (not kwargs and len(args) == 1 and _CUDA_FAST_ZEROS is not None
            and _EMPTY_FAST_TARGET is not None):
        x = args[0]
        if (isinstance(x, jt.Var) and not getattr(x, "_jittor_torch_meta_data", False)
                and int(x.placement_backend) in (1, 2) and x._storage_is_contiguous()):
            dt_name = _EMPTY_DTYPE_CACHE.get(x.dtype)
            if dt_name is None:
                dt_name = _dtype_to_str(x.dtype)
                _EMPTY_DTYPE_CACHE[x.dtype] = dt_name
            if dt_name is not None:
                res = _CUDA_FAST_ZEROS(tuple(x.shape), dt_name, _EMPTY_FAST_TARGET[1], int(x.device_id))
                if res is not None:
                    return res
    return _invoke_factory("zeros_like", args, kwargs)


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
    published = FACTORY_APIS.get(name, implementation)
    if name == "empty":
        if (type(implementation) is functools.partial
                and implementation.func is _constructor_adapter
                and implementation.args == ("empty", _native_creation.empty, True)
                and not implementation.keywords):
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
                    published = _MAKE_FAST_EMPTY(
                        _PY_EMPTY, tensor_type, globals(), _ORIG_FRESH_CUDA_EMPTY,
                        _EMPTY_DTYPE_CACHE, implementation, context.state,
                        functools.partial(_resolve_default_dtype, root),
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
        if (type(implementation) is functools.partial
                and implementation.func is _constructor_adapter
                and implementation.args == ("zeros", _native_creation.zeros, True)
                and not implementation.keywords):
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
    setattr(root, name, published)


def _factory_implementation(value):
    name = getattr(value, "__name__", None)
    if name in FACTORY_APIS and value is FACTORY_APIS[name]:
        return get_install_context(jt).state["factory_implementations"][name]
    return value


def _allocate_empty_like(input, dtype=None, memory_format=None):
    shape = tuple(input.shape)
    dtype = input.dtype if dtype is None else dtype
    if memory_format == CHANNELS_LAST_3D:
        return empty_channels_last_3d(shape, dtype=dtype)
    if memory_format in (None, "preserve_format") and not input._storage_is_contiguous():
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
                return storage._storage_permute(jt.NanoVector(inverse))
    return jt.empty(shape, dtype=dtype)


def _fresh_cuda_empty(namespace, name, implementation, args, kwargs, device, like):
    if (not args or kwargs.keys() - {"dtype", "device", "requires_grad"}
            or kwargs.get("requires_grad", False) is not False
            or (device is None and (not isinstance(like, jt.Var) or like.placement_backend != 1))
            or (device is not None and not _device_is_cuda(device))):
        return None
    if name == "empty":
        # A replacement factory can compute on inputs or return an alias.
        if (type(implementation) is not functools.partial
                or implementation.func is not _constructor_adapter
                or implementation.args != ("empty", _native_creation.empty, True)
                or implementation.keywords):
            return None
        head = args[0]
        dimensions = head if (len(args) == 1
                              and (type(head) in (tuple, list) or isinstance(head, jt.NanoVector))) else args
        if not all(type(dim) is int for dim in dimensions):
            return None
    elif (implementation is not _empty_like_implementation or len(args) != 1
          or not isinstance(like, jt.Var) or getattr(like, "_jittor_torch_meta", False)
          or getattr(like, "_jittor_torch_meta_data", False)):
        return None
    elif not jt.flags.no_grad and not like._storage_is_contiguous():
        # Densifying in physical axis order may return a view. In grad mode
        # let the existing constructor apply the frontend's leaf policy.
        return None

    from ..frontend import _placement_request
    tensor_type = namespace.Var
    if getattr(tensor_type, "_frontend_backend", None) is not jt:
        return None
    placement = _placement_request(jt, device, like)
    if placement[0] != 1:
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
        elif like._storage_is_contiguous():
            fast = _CUDA_FAST_EMPTY(tuple(like.shape), dtype, tensor_type, placement[1])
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


def _copy_like(input):
    return input.clone()


def _materialize_meta_like(input, device, **kwargs):
    """Copy an emulated-meta buffer's values onto the device the call asked for.

    The copy has to be made explicitly: ``input.clone()`` keeps the input's
    device, so a buffer built under the ``torch.device("meta")`` emulation (real
    host storage) stayed on CPU even when the factory was called with
    ``device="cuda"``. transformers materializes Qwen2's non-persistent rotary
    buffers this way while loading with ``device_map="cuda"``; the parameters
    moved to CUDA, those buffers did not, and DDP's NCCL broadcast then had no
    CPU kernel. A fresh allocation under the factory's ambient placement would
    follow the request, but it holds no values, so copy first and then move.
    """
    copied = _constructor_adapter("empty_like", _copy_like, False, input, **kwargs)
    if _device_is_cpu(device):
        return _make_cpu_resident(copied)
    if _device_is_cuda(device):
        return _make_cuda_resident(copied, force=True, device=device)
    return copied


def _empty_like_implementation(input, **kwargs):
    """Apply the shared factory options to the compiler's empty allocation."""
    if getattr(input, "_jittor_torch_meta_data", False):
        # The shim's meta context allocates real host storage, so a buffer
        # built there already holds the values from __init__.  transformers'
        # _move_missing_keys_from_meta_to_device materializes non-persistent
        # buffers with torch.empty_like; returning uninitialized memory makes
        # it lose those values, and the later _init_weights restore is skipped
        # for modules that are already initialized (CLIP position_ids,
        # SpeechT5 sinusoidal weights).  Materializing the emulated meta
        # storage therefore copies it instead of exposing garbage -- onto the
        # device the factory call requested.
        device = kwargs.pop("device", None)
        return _materialize_meta_like(input, device, **kwargs)
    factory = _allocate_empty_like
    memory_format = kwargs.get("memory_format")
    if memory_format not in (None, "preserve_format"):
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
_DEFAULT_FLOAT_FACTORIES = {"zeros", "ones", "empty", "rand", "randn", "eye", "linspace"}
_FRESH_LEAF_FACTORIES = frozenset({
    "empty", "zeros", "ones", "full", "arange", "linspace",
    "empty_like", "zeros_like", "ones_like", "full_like",
    "rand", "randn", "randint", "randperm", "rand_like", "randn_like",
})
# Identity proves that these allocate from shape/scalar metadata only. A
# replaced factory may return an existing tensor, which still needs detach.
_FRESH_CONSTANT_LIKE = {
    "zeros_like": _native_creation.zeros_like,
    "ones_like": _native_creation.ones_like,
    "full_like": _native_creation.full_like,
}
_TENSOR_ARGUMENT = ("tril", "triu")
#: Factories whose first positional argument is the tensor the result should
#: follow, so it is the placement reference when no `device=` is given. The
#: samplers belong here as much as `tril`/`triu` do: `torch.multinomial` builds
#: its own working buffers, and with no reference they landed on the ambient
#: device -- `torch.multinomial(weights_on_cuda1, 2)` died with "Expected all
#: tensor inputs on the same backend and device" instead of sampling.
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
        out = orig(*args).stop_grad()
        out._jittor_torch_ext_mutable = True
        return out
    g = get_install_context(jt).target_namespace
    if (name == "empty" and orig is _native_creation.empty and _accepts_dtype
            and args and (len(args) == 1 or all(type(dim) is int for dim in args))
            and kwargs.keys() <= {"device", "dtype", "requires_grad", "pin_memory"}
            and kwargs.get("requires_grad", False) is False
            and kwargs.get("pin_memory", False)
            and _EMPTY_PINNED_HOST is not None and jt.flags.use_cuda):
        dev_arg = kwargs.get("device")
        if dev_arg is not None:
            is_cpu_req = (str(dev_arg).split(":")[0] == "cpu")
        else:
            from ..frontend import _placement_request
            is_cpu_req = (_placement_request(jt, None)[0] == 0)
        if is_cpu_req:
            shape = args[0] if len(args) == 1 else args
            if type(shape) is int:
                shape_nv = jt.NanoVector((shape,))
            elif isinstance(shape, jt.NanoVector):
                shape_nv = shape
            elif type(shape) in (tuple, list) and all(type(dim) is int for dim in shape):
                shape_nv = jt.NanoVector(tuple(shape))
            else:
                shape_nv = None
            if shape_nv is not None:
                dtype = kwargs.get("dtype")
                dtype = _dtype_to_str(g.get_default_dtype() if dtype is None else dtype)
                out = _EMPTY_PINNED_HOST(shape_nv, jt.NanoString(dtype), g.Tensor)
                if out is not None:
                    out._jittor_torch_ext_mutable = True
                    return out
    if (name == "empty" and orig is _native_creation.empty and _accepts_dtype
            and args and (len(args) == 1 or all(type(dim) is int for dim in args))
            and kwargs.keys() <= {"device", "dtype", "requires_grad", "pin_memory"}
            and kwargs.get("requires_grad", False) is False
            and not kwargs.get("pin_memory", False)):
        shape = args[0]
        native_shape = isinstance(shape, jt.NanoVector) or type(shape) is int
        if type(shape) in (tuple, list):
            native_shape = all(type(dim) is int for dim in shape)
        if native_shape:
            # EmptyOp creates independent uninitialized storage with the exact
            # dtype. Mark its holder directly to avoid a second detached alias.
            dtype = kwargs.get("dtype")
            dtype = _dtype_to_str(g.get_default_dtype() if dtype is None else dtype)
            out = orig(*args, dtype=dtype)
            out._jittor_torch_ext_mutable = True
            out.requires_grad_(False)
            return out
    # _invoke_factory already established native construction placement.
    if name == "empty" and kwargs.get("memory_format") == CHANNELS_LAST_3D:
        orig = empty_channels_last_3d
        _accepts_dtype = True
    _requires_grad = bool(kwargs.get("requires_grad", False))
    _pin_memory = bool(kwargs.get("pin_memory", False))
    fresh_like = name in ("empty_like", "zeros_like", "ones_like", "full_like")
    fresh_leaf = _creates_fresh_leaf(name, args, kwargs)
    input_requires_grad = not fresh_leaf and any(
        isinstance(value, jt.Var) and value.requires_grad
        for value in tuple(args) + tuple(kwargs.values()))
    for k in _DROP:
        kwargs.pop(k, None)
    # Jittor shape conversion rejects numpy scalars; normalize them.
    # Only for the factories that really take a shape: tril/triu take
    # the matrix to transform, and a 1x1 matrix holds a single element,
    # so shape conversion would collapse it into an integer dimension.
    _takes_shape = not (name.endswith("_like") or name in _TENSOR_ARGUMENT)
    if args and name == "arange":
        # arange takes bounds and a step, not dimensions: a 0-D float tensor
        # step (`1 / count`) must stay fractional, which `_shape_arg` would
        # truncate to 0. Only numpy scalars need unwrapping; Vars are read by
        # the native arange itself.
        args = tuple(a.item() if isinstance(a, np.generic) else a for a in args)
    elif args and _takes_shape:
        args = tuple(_shape_arg(a) for a in args)
        if name in ("zeros", "ones", "empty", "rand", "randn"):
            args = tuple(
                tuple(int(x) if isinstance(x, (bool, np.bool_)) else x for x in a)
                if isinstance(a, tuple)
                else (int(a) if isinstance(a, (bool, np.bool_)) else a)
                for a in args
            )
    # Jittor factories reject Size/NanoVector tuple subclasses.
    if _takes_shape and args and (isinstance(args[0], jt.NanoVector) or
                 (isinstance(args[0], tuple) and type(args[0]) is not tuple)):
        args = (tuple(int(x) for x in args[0]),) + tuple(args[1:])
    # Torch also allows shape via size=.
    if name == "normal" and "size" in kwargs and not args:
        size = _shape_arg(kwargs.pop("size"))
        mean = kwargs.pop("mean", 0.0)
        std = kwargs.pop("std", 1.0)
        args = (mean, std, size)
    elif "size" in kwargs and not args:
        sz = kwargs.pop("size")
        # Route the keyword spelling through the same scalar-dimension
        # normalization as the positional spelling. Multimodal audio encoders
        # commonly compute a padded length as a CUDA 0-D tensor and pass it
        # through ``torch.full(size=(..., length))``.
        args = (_shape_arg(sz),)
    # torch.full(size, fill_value=...) / full_like(input, fill_value=...):
    # jittor's full(shape, val) / full_like(x, val) take the value as the 2nd
    # positional. transformers' beam scorer passes fill_value= as a keyword, so
    # map it onto the next positional slot (only full/full_like ever get it).
    if "fill_value" in kwargs:
        args = tuple(args) + (kwargs.pop("fill_value"),)
    _cast_to = None  # cast after construction when needed for torch dtype semantics
    # PyTorch's torch.full infers dtype from fill_value when dtype is omitted/None:
    # bool -> bool, int -> int64, complex -> complex64/128, float -> default dtype.
    if name == "full" and kwargs.get("dtype") is None and len(args) >= 2:
        _fv = args[1]
        if isinstance(_fv, jt.Var):
            kwargs["dtype"] = _jittor_dtype_name(_fv.dtype)
        elif isinstance(_fv, (bool, np.bool_)):
            kwargs["dtype"] = "bool"
        elif isinstance(_fv, (int, np.integer)):
            kwargs["dtype"] = "int64"
        elif isinstance(_fv, (complex, np.complexfloating)):
            _def = _dtype_to_str(g.get_default_dtype())
            kwargs["dtype"] = "complex128" if _jittor_dtype_name(_def) == "float64" else "complex64"
        else:
            kwargs["dtype"] = _dtype_to_str(g.get_default_dtype())
    # PyTorch's integer sampler defaults to long, while jt.randint defaults
    # to int32. Distributed peers may allocate torch.long receive buffers.
    if name == "randint" and kwargs.get("dtype") is None:
        kwargs["dtype"] = "int64"
    if name == "full" and kwargs.get("dtype") is None and len(args) >= 2:
        fill_val = args[1]
        if isinstance(fill_val, (bool, np.bool_)):
            kwargs["dtype"] = "bool"
        elif isinstance(fill_val, (int, np.integer)):
            kwargs["dtype"] = "int64"
        elif isinstance(fill_val, (complex, np.complexfloating)):
            default_f = _jittor_dtype_name(_dtype_to_str(g.get_default_dtype()))
            kwargs["dtype"] = "complex128" if default_f == "float64" else "complex64"
        elif isinstance(fill_val, jt.Var):
            kwargs["dtype"] = _dtype_to_str(fill_val.dtype)
        else:
            kwargs["dtype"] = _dtype_to_str(g.get_default_dtype())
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
    if fresh_leaf or not (_requires_grad or input_requires_grad):
        # Internal allocation/cast nodes do not create public history for a
        # fresh factory, or for an operation whose tensor inputs are stopped.
        out = out.detach()
    out._jittor_torch_ext_mutable = True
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
                swallowed(
                    "torch/installers/factories.py _constructor_adapter: "
                    "setattr(out, '_jittor_torch_pinned', True)", exc,
                    "is_pinned() will report False for a tensor created with pin_memory=True")
    return out


def _wrap_constructors(g):
    # Keep this a subset of _FACTORY_NAMES, minus `eye` (see the note there):
    # a name here but not there is published without the placement wrapper,
    # and a name there but not here hands torch's `device=`/`requires_grad=`
    # straight to a jittor factory that has no such parameter
    # (`torch.randperm(4, device="cuda:1")` raised "randperm() got an
    # unexpected keyword argument 'device'").
    for name in ("zeros", "ones", "empty", "full", "arange", "rand", "randn",
                 "randint", "randperm", "linspace", "zeros_like",
                 "ones_like", "empty_like", "full_like", "randn_like",
                 "rand_like", "tril", "triu", "normal"):
        original = getattr(g, name, None)
        if original is None or original is FACTORY_APIS.get(name):
            continue
        try:
            signature = inspect.signature(original)
            accepts_dtype = ("dtype" in signature.parameters or any(
                p.kind == p.VAR_KEYWORD for p in signature.parameters.values()))
        except (ValueError, TypeError):
            accepts_dtype = True
        _publish_factory(g, name, functools.partial(
            _constructor_adapter, name, original, accepts_dtype))


def _linspace_adapter(original, *args, dtype=None, **kwargs):
    # torch.linspace(start, end, steps): mmdet (DETR reference points) passes
    # tensor/float scalars for start/end and a tensor for steps; jittor needs
    # python float start/end and an int steps.
    args = list(args)
    if len(args) >= 1 and hasattr(args[0], "item"): args[0] = float(args[0])
    if len(args) >= 2 and hasattr(args[1], "item"): args[1] = float(args[1])
    if len(args) >= 3 and not isinstance(args[2], int): args[2] = int(args[2])
    if "steps" in kwargs and not isinstance(kwargs["steps"], int):
        kwargs["steps"] = int(kwargs["steps"])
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
    """Draw a complex tensor from two independent real native draws.

    Jittor instantiates its random kernels over real scalar types, so a
    complex dtype request never compiles. torch defines rand/randn on a
    complex dtype as two independent draws over the same shape, one for
    the real part and one for the imaginary part; composing them here
    keeps the draw on the native real kernels instead of narrowing it to
    a dtype the core does not compute.
    """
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
    """``value`` read as a shape, or None when it is not one.

    torch spells one shape four ways -- ``randn(2, 3)``, ``randn((2, 3))``,
    ``randn(t.shape)`` and ``randn(size=(2, 3))`` -- and under this shim a
    ``torch.Size`` is a jittor ``NanoVector``, which is neither tuple nor list.
    A spelling missed here is not a small loss: the call falls back to the
    *global* stream, which is exactly the rank-dependent draw a passed
    generator says it must not use.
    """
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
    if generator is not default and not isinstance(native, jt.Generator):
        raise TypeError("generator must be a torch.Generator")
    placement = jt.core._current_tensor_placement()
    backend, ordinal = placement if placement is not None else (0, 0)
    selected = str(getattr(native, "device", "cpu"))
    kind = selected.split(":", 1)[0]
    expected = "cpu" if backend == 0 else "cuda" if backend in (1, 2) else "unsupported"
    if kind != expected:
        raise RuntimeError("Expected a '%s' device type for generator but found '%s'" % (expected, kind))
    if kind == "cuda":
        index = int(selected.split(":", 1)[1])
        if index != ordinal:
            raise RuntimeError("Generator and output must use the same CUDA device")
    return native


def _draw_from_generator(name, generator, args, kwargs):
    """Adapt signatures to existing native samplers, retaining their PRNG owner."""
    native = _native_generator(generator)
    if native is None:
        return None
    if kwargs.get("out") is not None:
        raise NotImplementedError("explicit-generator factories do not support out yet")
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
            if size is None and len(values_args) > 2:
                size = values_args[2]
            shape = tuple(int(s) for s in src.shape) if src is not None and size is None else _shape_tuple(size)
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
    dtype = kwargs.get("dtype")
    if dtype is not None:
        cast_to = _dtype_to_str(dtype)
    elif src is not None:
        cast_to = _dtype_to_str(src.dtype)
    elif name in _INTEGER_DRAWS:
        cast_to = _INTEGER_DRAWS[name]
    else:
        cast_to = _dtype_to_str(get_install_context(jt).target_namespace.get_default_dtype())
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
        if cast_to in _COMPLEX_COMPONENTS:
            _complex_normal_refusal()
        t = jt.normal(mean, std, size=shape, dtype=cast_to, generator=native)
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


def _bernoulli_adapter(original, *args, generator=None, **kwargs):
    """torch.bernoulli(input, p=...): sample with one constant probability.

    jittor's bernoulli draws each element with the probability stored in that
    element and takes no ``p``; transformers' SpeechT5 decoder calls the scalar
    torch form ``torch.bernoulli(inputs_embeds[0], p=p)``.
    """
    p = kwargs.pop("p", None)
    if p is not None:
        reference = args[0] if args else kwargs.pop("input", None)
        if reference is None:
            raise TypeError("bernoulli() missing required argument: 'input'")
        probs = jt.full_like(reference, float(p))
        return jt.bernoulli(probs) if generator is None else jt.bernoulli(probs, generator=generator)
    if generator is None:
        return original(*args, **kwargs)
    drawn = _draw_from_generator("bernoulli", generator, args, kwargs)
    return original(*args, **kwargs) if drawn is None else drawn


def _randint_adapter(original, *args, generator=None, **kwargs):
    """Accept torch.randint's (low[, high], size) spellings.

    torch accepts ``randint(high, size)``, ``randint(low, high, size)`` and the
    keyword spellings ``high=``/``low=``/``size=`` with size positional or a
    keyword; jittor's sampler is ``randint(low, high, shape)``.  The generic
    constructor adapter routes a keyword ``size`` into the first positional
    slot, which jittor reads as ``low`` and fails with ``high - low`` TypeError.
    torchmetrics' classification fixtures and transformers' DETR determinism
    test use exactly that keyword form.
    """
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
    return _random_adapter(original, _scalar(low), _scalar(high), shape,
                           generator=generator, _name="randint", **kwargs)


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
