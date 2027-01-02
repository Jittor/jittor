"""PyTorch ``Tensor._make_wrapper_subclass`` and ``__torch_dispatch__`` support.

All metadata properties and dispatch hooks are installed only on wrapper
subclasses on first construction, leaving plain ``torch.Tensor``, ``jt.Var``,
and ``nn.Parameter`` fast paths untouched.
"""
from copy import deepcopy as _deepcopy
import operator as _operator
import threading

import jittor as jt

from ..diagnostics import swallowed
from .nested import _TorchSize
from .tensor_state import compatibility_owner

_NOT_DISPATCHED = object()
_ELEMENT_SIZES = {
    "bool": 1, "uint8": 1, "int8": 1,
    "float8_e4m3fn": 1, "float8_e4m3fnuz": 1, "float8_e5m2": 1,
    "float8_e5m2fnuz": 1, "float8_e8m0fnu": 1, "float4_e2m1fn_x2": 1,
    "uint16": 2, "int16": 2, "float16": 2, "bfloat16": 2,
    "uint32": 4, "int32": 4, "float32": 4,
    "uint64": 8, "int64": 8, "float64": 8,
    "complex64": 8, "complex128": 16,
}


class _WrapperMeta:
    __slots__ = (
        "shape", "strides", "dtype", "device", "layout",
        "storage_offset", "requires_grad", "pin_memory",
    )

    def __init__(self, shape, strides, dtype, device, layout, storage_offset,
                 requires_grad, pin_memory):
        self.shape = shape
        self.strides = strides
        self.dtype = dtype
        self.device = device
        self.layout = layout
        self.storage_offset = storage_offset
        self.requires_grad = requires_grad
        self.pin_memory = pin_memory


def _compute_contiguous_strides(shape):
    if not shape:
        return ()
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= max(int(shape[i]), 1)
    return tuple(strides)


def _dtype_element_size(dt):
    itemsize = getattr(dt, "itemsize", None)
    if isinstance(itemsize, int) and itemsize > 0:
        return itemsize
    return _ELEMENT_SIZES.get(str(dt).replace("torch.", ""), 4)


def _resolve_torch_dtype(torch_mod, req_dtype):
    if req_dtype is None:
        return torch_mod.get_default_dtype()
    if isinstance(req_dtype, str):
        return getattr(torch_mod, req_dtype.replace("torch.", ""), torch_mod.float32)
    return req_dtype


def _resolve_torch_device(torch_mod, req_device):
    from .frontend import default_device
    from .types import active_device_context

    if req_device is None:
        req_device = active_device_context() or default_device()
    dev = torch_mod.device(req_device)
    if dev.type == "cuda" and dev.index is None:
        cur = 0
        if hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "current_device"):
            try:
                cur = int(torch_mod.cuda.current_device())
            except RuntimeError as exc:
                swallowed("torch/wrapper_subclass.py _resolve_torch_device: current_device()", exc)
                cur = 0
        dev = torch_mod.device("cuda", cur)
    return dev


def is_wrapper_subclass(obj):
    return getattr(obj, "_torch_wrapper_meta", None) is not None


def _iter_relevant_objects(args, kwargs):
    for a in args:
        if isinstance(a, (list, tuple)):
            for sub in a:
                yield sub
        else:
            yield a
    if kwargs:
        for v in kwargs.values():
            if isinstance(v, (list, tuple)):
                for sub in v:
                    yield sub
            else:
                yield v


def _order_types_by_mro(types_list):
    unique = list(dict.fromkeys(types_list))
    if len(unique) <= 1:
        return tuple(unique)
    ordered = []
    for tp in unique:
        inserted = False
        for i, existing in enumerate(ordered):
            if issubclass(tp, existing) and tp is not existing:
                ordered.insert(i, tp)
                inserted = True
                break
        if not inserted:
            ordered.append(tp)
    return tuple(ordered)


_TF_CHECKED_FN = threading.local()


def make_native_fallback(tensor_type, param_type):
    """Wrap a C++ fast path's Python fallback with public dispatch."""
    import functools
    from ._dispatch_mode import _active_threads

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
                if name is None:
                    handled, res = dispatch_torch_function(pub_ref[0], args, kwargs)
                else:
                    handled, res = dispatch_public_op(name, args, kwargs, pub_ref[0])
                if handled:
                    return res
            return orig_fn(*args, **kwargs)
        return _tf_fallback

    return _wrap_fallback


def dispatch_torch_function(torch_fn, args, kwargs=None, *,
                            relevant_objects=None, _prechecked=None, include_tensor=False):
    """Run Layer-1 ``__torch_function__`` dispatch if any arg overrides it."""
    from .installers.cuda.api import _torch_function_override

    kwargs = {} if kwargs is None else kwargs
    handlers = {}
    checked = set()
    source = (
        _iter_relevant_objects(args, kwargs)
        if relevant_objects is None
        else relevant_objects
    )
    for obj in source:
        tp = type(obj)
        if tp is jt.Var or tp in checked:
            continue
        checked.add(tp)
        if _prechecked is not None and tp in _prechecked:
            override = _prechecked[tp]
        else:
            override = _torch_function_override(tp)
        if override is not None:
            handlers[tp] = override
    if not handlers:
        return False, _NOT_DISPATCHED
    # Python handle_torch_function includes ordinary Tensor participants in
    # types, even though only overrides need to be invoked here.
    ordered_types = _order_types_by_mro(handlers)
    callbacks = ordered_types
    if include_tensor:
        base = compatibility_owner(jt).Tensor
        if base in checked and base not in handlers:
            ordered_types = _order_types_by_mro((*ordered_types, base))
    for tp in callbacks:
        override = handlers[tp]
        res = override(torch_fn, ordered_types, args, kwargs)
        if res is not NotImplemented:
            return True, res
    raise TypeError(
        "no implementation found for '{}' on types that implement __torch_function__: {}".format(
            torch_fn, list(ordered_types)
        )
    )


def _bind_linear_args(args, kwargs):
    def linear(input, weight, bias=None):
        return input, weight, bias

    return linear(*args, **kwargs)


def dispatch_linear_fallback(public_fn, fallback, args, kwargs):
    """Validate F.linear signature/operands and run Layer-1 ``__torch_function__`` once."""
    from .fx.proxy import _find_proxy
    from .installers.cuda.api import _torch_function_override

    bound_input, bound_weight, bound_bias = _bind_linear_args(args, kwargs)
    formal_args = (bound_input, bound_weight, bound_bias)
    proxy = _find_proxy(formal_args)
    if proxy is not None:
        # The Python fallback is FX-wrapped and would record its private
        # _linear implementation. Graph consumers match the public operator.
        return proxy.tracer.create_proxy("call_function", public_fn, args, kwargs)

    # Validate operand types before invoking any __torch_function__ hook,
    # matching PyTorch 2.11's PythonArgParser contract.
    prechecked = {}
    for name, val, allow_none in (
        ("input", bound_input, False),
        ("weight", bound_weight, False),
        ("bias", bound_bias, True),
    ):
        if (allow_none and val is None) or isinstance(val, jt.Var):
            continue
        tp = type(val)
        if tp not in prechecked:
            prechecked[tp] = _torch_function_override(tp)
        if prechecked[tp] is None:
            raise TypeError(
                "linear(): argument '%s' must be Tensor, not %s"
                % (name, tp.__name__)
            )

    handled, res = dispatch_torch_function(
        public_fn,
        args,
        kwargs,
        relevant_objects=formal_args,
        _prechecked=prechecked,
    )
    if handled:
        return res
    prev = getattr(_TF_CHECKED_FN, "fn", None)
    _TF_CHECKED_FN.fn = public_fn
    try:
        return fallback(*args, **kwargs)
    finally:
        _TF_CHECKED_FN.fn = prev


def _dispatch_result(aten_op, result):
    """Validate Tensor results at the Python/ATen boundary."""
    name = aten_op.__name__
    if name in ("is_pinned.default", "equal.default", "allclose.default"):
        if isinstance(result, bool):
            return True, result
        raise RuntimeError(f"Unable to cast {result} to bool")
    # PyTorch converts None to an undefined Tensor for Tensor returns.
    if result is None or isinstance(result, jt.Var):
        return True, result
    if name.split(".")[0] in ("split", "split_with_sizes", "unbind", "chunk",
                              "sort", "topk", "median", "nanmedian", "max", "min", "var_mean", "std_mean"):
        if isinstance(result, (list, tuple)) and all(isinstance(x, jt.Var) for x in result):
            return True, result
    raise RuntimeError(f"Unable to cast {result} to Tensor")


def dispatch_torch_dispatch(aten_op, args, kwargs=None, *, allow_not_implemented=False):
    """Dispatch to the innermost mode, then participating Tensor subclasses."""
    from .installers.cuda.api import _is_torch_dispatch_disabled
    from ._dispatch_mode import _get_current_dispatch_mode, _pop_mode_temporarily

    if _is_torch_dispatch_disabled():
        return False, _NOT_DISPATCHED
    kwargs = {} if kwargs is None else kwargs
    handlers = {}
    checked = set()
    wrapper = False
    for obj in _iter_relevant_objects(args, kwargs):
        tp = type(obj)
        if tp in checked or not isinstance(obj, jt.Var):
            continue
        checked.add(tp)
        dispatch_fn = getattr(tp, "__torch_dispatch__", None)
        if dispatch_fn is not None:
            handlers[tp] = dispatch_fn
            wrapper = wrapper or is_wrapper_subclass(obj)
    mode = _get_current_dispatch_mode()
    if mode is None and not handlers:
        return False, _NOT_DISPATCHED
    if isinstance(aten_op, str):
        aten_op, args, kwargs = _resolve_aten_call(aten_op, args, kwargs)
    elif isinstance(kwargs.get("memory_format"), str) and aten_op.__name__ == "_to_copy.default":
        from .tensor_layout import coerce_memory_format
        kwargs = dict(kwargs, memory_format=coerce_memory_format(kwargs["memory_format"]))
    ordered_types = _order_types_by_mro(handlers)
    if mode is not None:
        with _pop_mode_temporarily():
            res = mode.__torch_dispatch__(aten_op, ordered_types, args, kwargs)
        if res is not NotImplemented:
            return _dispatch_result(aten_op, res)
    for tp in ordered_types:
        res = handlers[tp](aten_op, ordered_types, args, kwargs)
        if res is not NotImplemented:
            # Non-wrapper Parameter hooks also implement internal, non-ATen
            # protocols (e.g. the frontend linear delegate).
            return _dispatch_result(aten_op, res) if wrapper else (True, res)
    if allow_not_implemented:
        return False, _NOT_DISPATCHED
    raise TypeError(
        f"Multiple dispatch failed for 'torch._ops.aten.{aten_op.__name__}'; "
        "all __torch_dispatch__ handlers returned NotImplemented:"
    )


def dispatch_public_op(name, args, kwargs, public_fn=None):
    """Resolve the ATen overload only after __torch_function__ delegates."""
    if public_fn is not None:
        handled, result = dispatch_torch_function(public_fn, args, kwargs)
        if handled:
            return True, result
    return dispatch_torch_dispatch(name, args, kwargs)


def _resolve_aten_call(name, args, kwargs):
    """Translate Python arguments only when there is a callback to receive them."""
    from ._library_aten_dispatch import _select_aten_packet_overload

    torch = compatibility_owner(jt)
    kwargs = dict(kwargs)
    name = {"multiply": "mul", "subtract": "sub", "divide": "div",
            "true_divide": "div"}.get(name, name)
    if not args and "input" in kwargs:
        args = (kwargs.pop("input"),)
    if "keepdims" in kwargs:
        keepdims_val = kwargs.pop("keepdims")
        if "keepdim" not in kwargs and keepdims_val is not None:
            kwargs["keepdim"] = bool(keepdims_val)
    if name in ("add", "sub", "mul", "div", "matmul"):
        if len(args) == 1 and "other" in kwargs:
            args += (kwargs.pop("other"),)
        if len(args) == 2 and name == "matmul":
            ranks = (args[0].ndim, args[1].ndim)
            name = {(2, 2): "mm", (1, 1): "dot", (2, 1): "mv",
                    (3, 3): "bmm"}.get(ranks, name)
        elif name in ("add", "mul") and len(args) == 2 and not isinstance(args[0], jt.Var):
            args = args[::-1]
    elif name in ("sum", "mean"):
        for alias in ("dims", "axis"):
            if alias in kwargs and "dim" not in kwargs:
                kwargs["dim"] = kwargs.pop(alias)
        if len(args) > 1 or "dim" in kwargs or "keepdim" in kwargs:
            dim = args[1] if len(args) > 1 else kwargs.pop("dim", None)
            keep = bool(args[2] if len(args) > 2 else kwargs.pop("keepdim", False))
            if isinstance(dim, int):
                dim = [dim]
            elif isinstance(dim, tuple):
                dim = list(dim)
            args = (args[0], dim, True) if keep else (args[0], dim)
    elif name in ("cat", "stack"):
        values = args[0] if args else kwargs.pop("tensors")
        dim = args[1] if len(args) > 1 else kwargs.pop("dim", kwargs.pop("axis", 0))
        args = (list(values), dim) if dim else (list(values),)
    elif name in ("view", "reshape", "permute", "expand") and len(args) > 1:
        shape = args[1] if isinstance(args[1], (tuple, list)) else args[1:]
        args = (args[0], list(shape))

    if name in ("add", "sub", "mul", "div"):
        # Python arithmetic uses the Tensor overload even for wrapped scalars.
        overload = "out" if kwargs.get("out") is not None else "Tensor"
        if name == "div" and "rounding_mode" in kwargs:
            overload += "_mode"
    else:
        overload = _select_aten_packet_overload(name, None, None, args, kwargs)
    aten_op = getattr(getattr(torch.ops.aten, name), overload)
    return aten_op, args, kwargs


def dispatch_subclass_op(torch_fn, aten_op, args, kwargs=None):
    """Run PyTorch's two-layer dispatch: ``__torch_function__`` then ``__torch_dispatch__``."""
    kwargs = {} if kwargs is None else kwargs
    if torch_fn is not None:
        if getattr(_TF_CHECKED_FN, "fn", None) is torch_fn:
            _TF_CHECKED_FN.fn = None
        else:
            handled, result = dispatch_torch_function(torch_fn, args, kwargs)
            if handled:
                return True, result
    if aten_op is not None:
        handled, result = dispatch_torch_dispatch(aten_op, args, kwargs)
        if handled:
            return True, result
    return False, _NOT_DISPATCHED


def _wrapper_meta(self):
    meta = getattr(self, "_torch_wrapper_meta", None)
    if meta is None:
        raise RuntimeError("Expected a wrapper subclass instance with metadata")
    return meta


def _w_shape(self): return _wrapper_meta(self).shape
def _w_ndim(self): return len(_wrapper_meta(self).shape)
def _w_dim(self): return len(_wrapper_meta(self).shape)
def _w_size(self, dim=None):
    sh = _wrapper_meta(self).shape
    return sh if dim is None else sh[_operator.index(dim)]
def _w_numel(self): return _wrapper_meta(self).shape.numel()
def _w_stride(self, dim=None):
    st = _wrapper_meta(self).strides
    return st if dim is None else st[_operator.index(dim)]
def _w_storage_offset(self): return _wrapper_meta(self).storage_offset
def _w_dtype(self): return _wrapper_meta(self).dtype
def _w_device(self): return _wrapper_meta(self).device
def _w_is_cuda(self): return _wrapper_meta(self).device.type == "cuda"
def _w_is_cpu(self): return _wrapper_meta(self).device.type == "cpu"
def _w_is_mps(self): return _wrapper_meta(self).device.type == "mps"
def _w_is_xpu(self): return _wrapper_meta(self).device.type == "xpu"
def _w_is_meta(self): return _wrapper_meta(self).device.type == "meta"
def _w_layout(self): return _wrapper_meta(self).layout
def _w_element_size(self): return _dtype_element_size(_wrapper_meta(self).dtype)
def _w_is_contiguous(self, memory_format=None):
    meta = _wrapper_meta(self)
    return meta.strides == _compute_contiguous_strides(meta.shape)
def _w_requires_grad_get(self): return _wrapper_meta(self).requires_grad
def _w_requires_grad_set(self, value):
    flag = bool(value)
    _wrapper_meta(self).requires_grad = flag
    if flag:
        jt.Var.start_grad(self)
    else:
        jt.Var.stop_grad(self)
def _w_requires_grad_(self, requires_grad=True):
    _w_requires_grad_set(self, requires_grad)
    return self


def _w_detach(self):
    torch_mod = compatibility_owner(jt)
    _, res = dispatch_subclass_op(torch_mod.Tensor.detach, torch_mod.ops.aten.detach.default, (self,), {})
    return res


def _w_clone(self, *, memory_format=None):
    torch_mod = compatibility_owner(jt)
    kw = {} if memory_format is None else {"memory_format": memory_format}
    _, res = dispatch_subclass_op(torch_mod.Tensor.clone, torch_mod.ops.aten.clone.default, (self,), kw)
    return res


def _w_contiguous(self, memory_format=None):
    torch_mod = compatibility_owner(jt)
    kw = {} if memory_format is None else {"memory_format": memory_format}
    _, res = dispatch_subclass_op(torch_mod.Tensor.contiguous, torch_mod.ops.aten.contiguous.default, (self,), kw)
    return res


def _w_copy_(self, src, non_blocking=False):
    torch_mod = compatibility_owner(jt)
    kw = {"non_blocking": non_blocking} if non_blocking else {}
    _, res = dispatch_subclass_op(torch_mod.Tensor.copy_, torch_mod.ops.aten.copy_.default, (self, src), kw)
    return self if res is None else res


def _w_to(self, *args, **kwargs):
    torch_mod = compatibility_owner(jt)
    aten = torch_mod.ops.aten
    handled, res = dispatch_torch_function(torch_mod.Tensor.to, (self,) + args, kwargs)
    if handled:
        return res
    try:
        handled, res = dispatch_torch_dispatch(
            aten._to_copy.default, (self,) + args, kwargs, allow_not_implemented=True,
        )
        if handled:
            return res
    except NotImplementedError as exc:
        swallowed("torch/wrapper_subclass.py _w_to: fallback to aten.to.dtype_layout", exc)
    dev, dt, _, _ = torch_mod._C._nn._parse_to(*args, **kwargs)
    to_kw = {}
    if dev is not None:
        to_kw["device"] = torch_mod.device(dev)
    if dt is not None:
        to_kw["dtype"] = dt
    _, res = dispatch_torch_dispatch(aten.to.dtype_layout, (self,), to_kw)
    return res


def _w_cpu(self, memory_format=None): return self.to("cpu")
def _w_cuda(self, device=None, non_blocking=False, memory_format=None):
    return self.to("cuda" if device is None else device, non_blocking=non_blocking)
def _w_float(self): return self.to(dtype=compatibility_owner(jt).float32)
def _w_half(self): return self.to(dtype=compatibility_owner(jt).float16)
def _w_bfloat16(self): return self.to(dtype=compatibility_owner(jt).bfloat16)
def _w_double(self): return self.to(dtype=compatibility_owner(jt).float64)


def _w_is_pinned(self, device=None):
    torch_mod = compatibility_owner(jt)
    handled, res = dispatch_subclass_op(torch_mod.Tensor.is_pinned, torch_mod.ops.aten.is_pinned.default, (self,), {})
    return res if handled else _wrapper_meta(self).pin_memory


def _w_pin_memory(self, device=None):
    torch_mod = compatibility_owner(jt)
    _, res = dispatch_subclass_op(torch_mod.Tensor.pin_memory, torch_mod.ops.aten._pin_memory.default, (self,), {})
    return res


def _w_select(self, dim, index):
    torch_mod = compatibility_owner(jt)
    _, res = dispatch_subclass_op(
        torch_mod.select, torch_mod.ops.aten.select.int,
        (self, _operator.index(dim), _operator.index(index)), {},
    )
    return res


def _w_t(self):
    torch_mod = compatibility_owner(jt)
    _, res = dispatch_subclass_op(torch_mod.Tensor.t, torch_mod.ops.aten.t.default, (self,), {})
    return res


def _w_transpose(self, dim0, dim1):
    torch_mod = compatibility_owner(jt)
    _, res = dispatch_subclass_op(
        torch_mod.Tensor.transpose, torch_mod.ops.aten.transpose.int,
        (self, _operator.index(dim0), _operator.index(dim1)), {},
    )
    return res


def _w_view(self, *shape):
    torch_mod = compatibility_owner(jt)
    target_shape = list(shape[0]) if (len(shape) == 1 and isinstance(shape[0], (tuple, list))) else list(shape)
    _, res = dispatch_subclass_op(torch_mod.Tensor.view, torch_mod.ops.aten.view.default, (self, target_shape), {})
    return res


def _w_reshape(self, *shape):
    torch_mod = compatibility_owner(jt)
    target_shape = list(shape[0]) if (len(shape) == 1 and isinstance(shape[0], (tuple, list))) else list(shape)
    _, res = dispatch_subclass_op(torch_mod.Tensor.reshape, torch_mod.ops.aten.reshape.default, (self, target_shape), {})
    return res


def _w_getitem(self, item):
    torch_mod = compatibility_owner(jt)
    handled, res = dispatch_torch_function(torch_mod.Tensor.__getitem__, (self, item), {})
    if handled:
        return res
    idx_tuple = item if isinstance(item, tuple) else (item,)
    if any(x is Ellipsis for x in idx_tuple):
        non_none = sum(1 for x in idx_tuple if x is not Ellipsis and x is not None)
        fill = max(0, self.ndim - non_none)
        expanded, replaced = [], False
        for x in idx_tuple:
            if x is Ellipsis and not replaced:
                expanded.extend([slice(None)] * fill)
                replaced = True
            else:
                expanded.append(x)
        idx_tuple = tuple(expanded)
    if any(isinstance(x, jt.Var) for x in idx_tuple):
        indices = [None if isinstance(x, slice) and x == slice(None) else x for x in idx_tuple]
        _, res = dispatch_torch_dispatch(torch_mod.ops.aten.index.Tensor, (self, indices), {})
        return res
    cur, dim, aten = self, 0, torch_mod.ops.aten
    for x in idx_tuple:
        if isinstance(x, slice):
            if x.start is None and x.stop is None and x.step in (None, 1):
                dim += 1
                continue
            start = 0 if x.start is None else int(x.start)
            stop = cur.shape[dim] if x.stop is None else int(x.stop)
            step = 1 if x.step is None else int(x.step)
            if start < 0:
                start = max(0, cur.shape[dim] + start)
            if stop < 0:
                stop = max(0, cur.shape[dim] + stop)
            _, cur = dispatch_torch_dispatch(aten.slice.Tensor, (cur, dim, start, stop, step), {})
            dim += 1
        elif isinstance(x, int):
            idx = int(x)
            if idx < 0:
                idx += cur.shape[dim]
            _, cur = dispatch_torch_dispatch(aten.select.int, (cur, dim, idx), {})
        else:
            raise NotImplementedError(
                "Unsupported index type %s for wrapper subclass %s"
                % (type(x).__name__, type(self).__name__)
            )
    return cur


class _BinaryWrapperMethod:
    """Share ATen overload selection with the corresponding public op."""

    def __init__(self, torch_name, reverse=False):
        self._torch_name = torch_name
        self._reverse = reverse

    def __call__(self, self_obj, other):
        torch_mod = compatibility_owner(jt)
        torch_fn = getattr(torch_mod, self._torch_name)
        args = (other, self_obj) if self._reverse else (self_obj, other)
        handled, res = dispatch_public_op(self._torch_name, args, {}, torch_fn)
        return res if handled else NotImplemented

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        from functools import partial
        return partial(self.__call__, instance)


def _w_jt_op_dispatch(self, op_name, *args, **kwargs):
    torch_mod = compatibility_owner(jt)
    if op_name == "linear":
        return torch_mod.nn.functional.linear(args[0], args[1], args[2])
    if op_name == "embedding":
        weight, indices, pad, max_norm, norm_type, scale_grad, sparse = args
        return torch_mod.nn.functional.embedding(
            indices, weight, padding_idx=pad, max_norm=max_norm,
            norm_type=norm_type, scale_grad_by_freq=scale_grad, sparse=sparse,
        )
    raise NotImplementedError("Unsupported native op dispatch %r" % op_name)


def _rebuild_wrapper_subclass(cls, flattened_dict, metadata, outer_size, outer_stride, is_param):
    rebuilt = cls.__tensor_unflatten__(flattened_dict, metadata, outer_size, outer_stride)
    if is_param:
        rebuilt._is_param = True
    return rebuilt


def _w_deepcopy(self, memo):
    if hasattr(self, "__tensor_flatten__") and hasattr(type(self), "__tensor_unflatten__"):
        tensor_names, metadata = self.__tensor_flatten__()
        copied_tensors = {name: _deepcopy(getattr(self, name), memo) for name in tensor_names}
        rebuilt = type(self).__tensor_unflatten__(
            copied_tensors, _deepcopy(metadata, memo), self.shape, self.stride()
        )
        if getattr(self, "_is_param", False):
            rebuilt._is_param = True
        memo[id(self)] = rebuilt
        return rebuilt
    return self.clone()


def _w_reduce_ex(self, proto):
    if hasattr(self, "__tensor_flatten__") and hasattr(type(self), "__tensor_unflatten__"):
        tensor_names, metadata = self.__tensor_flatten__()
        flattened = {name: getattr(self, name) for name in tensor_names}
        return (
            _rebuild_wrapper_subclass,
            (type(self), flattened, metadata, self.shape, self.stride(),
             bool(getattr(self, "_is_param", False))),
        )
    return object.__reduce_ex__(self, proto)


_WRAPPER_PROPERTIES = (
    ("shape", property(_w_shape)),
    ("ndim", property(_w_ndim)),
    ("dtype", property(_w_dtype)),
    ("device", property(_w_device)),
    ("is_cuda", property(_w_is_cuda)),
    ("is_cpu", property(_w_is_cpu)),
    ("is_mps", property(_w_is_mps)),
    ("is_xpu", property(_w_is_xpu)),
    ("is_meta", property(_w_is_meta)),
    ("layout", property(_w_layout)),
    ("requires_grad", property(_w_requires_grad_get, _w_requires_grad_set)),
)

_WRAPPER_METHODS = (
    ("dim", _w_dim), ("size", _w_size), ("numel", _w_numel),
    ("stride", _w_stride), ("storage_offset", _w_storage_offset),
    ("element_size", _w_element_size), ("is_contiguous", _w_is_contiguous),
    ("requires_grad_", _w_requires_grad_), ("detach", _w_detach),
    ("clone", _w_clone), ("contiguous", _w_contiguous), ("copy_", _w_copy_),
    ("to", _w_to), ("cpu", _w_cpu), ("cuda", _w_cuda),
    ("float", _w_float), ("half", _w_half), ("bfloat16", _w_bfloat16), ("double", _w_double),
    ("is_pinned", _w_is_pinned), ("pin_memory", _w_pin_memory),
    ("select", _w_select), ("t", _w_t), ("transpose", _w_transpose),
    ("view", _w_view), ("reshape", _w_reshape), ("__getitem__", _w_getitem),
    ("__add__", _BinaryWrapperMethod("add")),
    ("__radd__", _BinaryWrapperMethod("add", reverse=True)),
    ("__sub__", _BinaryWrapperMethod("sub")),
    ("__rsub__", _BinaryWrapperMethod("sub", reverse=True)),
    ("__mul__", _BinaryWrapperMethod("mul")),
    ("__rmul__", _BinaryWrapperMethod("mul", reverse=True)),
    ("__truediv__", _BinaryWrapperMethod("div")),
    ("__matmul__", _BinaryWrapperMethod("matmul")),
    ("__rmatmul__", _BinaryWrapperMethod("matmul", reverse=True)),
    ("__deepcopy__", _w_deepcopy), ("__reduce_ex__", _w_reduce_ex),
    ("_jt_op_dispatch", _w_jt_op_dispatch),
)


def _has_user_override(cls, name, base_tensor_type, var_type):
    from .installers.tensor.subclass_support import _SubclassTFMethod, _SubclassTFProperty
    for base in cls.__mro__:
        if base is base_tensor_type or base is var_type or base is object:
            break
        if name in base.__dict__ and not isinstance(base.__dict__[name], (_SubclassTFMethod, _SubclassTFProperty)):
            return True
    return False


def _ensure_wrapper_subclass_protocol(cls, backend):
    if cls.__dict__.get("_torch_wrapper_protocol_installed", False):
        return
    base_tensor_type = compatibility_owner(backend).Tensor
    var_type = backend.Var
    for name, prop in _WRAPPER_PROPERTIES:
        if not _has_user_override(cls, name, base_tensor_type, var_type):
            setattr(cls, name, prop)
    for name, method in _WRAPPER_METHODS:
        if not _has_user_override(cls, name, base_tensor_type, var_type):
            setattr(cls, name, method)
    cls._torch_wrapper_protocol_installed = True


def tensor_make_wrapper_subclass(
    cls, size, strides=None, storage_offset=None, memory_format=None,
    dtype=None, layout=None, device=None, pin_memory=False, requires_grad=False,
    dispatch_sizes_strides_policy=None, dispatch_device=False,
    dispatch_layout=False, _custom_metadata=None,
):
    """Create a wrapper ``torch.Tensor`` subclass carrying logical metadata."""
    from .frontend import tensor_frontend

    backend = getattr(cls, "_frontend_backend", None)
    if backend is None or not issubclass(cls, backend.Var):
        raise TypeError("_make_wrapper_subclass expects a Torch Tensor subclass")
    shape_tuple = (int(size),) if isinstance(size, int) else tuple(_operator.index(s) for s in size)
    shape = _TorchSize(shape_tuple)
    resolved_strides = (_compute_contiguous_strides(shape_tuple) if strides is None
                        else tuple(_operator.index(s) for s in strides))
    torch_mod = compatibility_owner(backend)
    resolved_dtype = _resolve_torch_dtype(torch_mod, dtype)
    resolved_device = _resolve_torch_device(torch_mod, device)
    resolved_layout = torch_mod.strided if layout is None else layout

    _ensure_wrapper_subclass_protocol(cls, backend)

    with tensor_frontend(cls, device=resolved_device):
        value = backend.empty((0,), dtype="float32")
    if not requires_grad:
        backend.Var.stop_grad(value)
    else:
        from .tensor_state import set_requires_grad_raw
        set_requires_grad_raw(backend, value, True)
    object.__setattr__(
        value, "_torch_wrapper_meta",
        _WrapperMeta(
            shape=shape, strides=resolved_strides, dtype=resolved_dtype,
            device=resolved_device, layout=resolved_layout,
            storage_offset=0 if storage_offset is None else int(storage_offset),
            requires_grad=bool(requires_grad), pin_memory=bool(pin_memory),
        ),
    )
    return value
