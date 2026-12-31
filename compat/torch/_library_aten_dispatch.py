"""ATen eager fallback dispatch and proxy classes for torch.library."""
import jittor as jt

from ._library_dispatch import (
    _argument_residency,
    _call_with_registered_autograd,
    _device_type_to_dispatch_key,
    _dispatch_order,
    _library_state,
)

_ATEN_SPECIAL_OPS = frozenset((
    "linear", "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "convolution", "embedding", "slice", "select", "index", "alias",
    "_to_copy", "to", "detach", "clone", "contiguous", "copy_",
    "view", "_unsafe_view", "reshape", "t", "transpose",
    "is_pinned", "_pin_memory",
    "_convert_weight_to_int4pack", "_weight_int4pack_mm",
    "_convert_weight_to_int4pack_for_cpu", "_weight_int4pack_mm_for_cpu",
    "_weight_int4pack_mm_with_scales_and_zeros",
))
_ATEN_EAGER_DISPATCH_KEYS = frozenset((
    "CPU", "CUDA", "PrivateUse1", "AutogradPrivateUse1",
    "CompositeExplicitAutograd", "CompositeImplicitAutograd", "Autograd",
))


def _resolve_aten_function(name):
    torch_module = _library_state()["torch_module"]
    fn = getattr(torch_module, name, None)
    return fn if callable(fn) else None


_ATEN_FUNCTIONAL_OPS = frozenset((
    "linear", "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "embedding",
))
_ATEN_CONV_NAMES = (
    "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
)
_ATEN_INT4_MM_OPS = frozenset((
    "_weight_int4pack_mm",
    "_weight_int4pack_mm_for_cpu",
    "_weight_int4pack_mm_with_scales_and_zeros",
))
_ATEN_SPECIAL_METHOD_MAP = {
    "alias": "view",
    "_to_copy": "to",
    "to": "to",
    "detach": "detach",
    "clone": "clone",
    "contiguous": "contiguous",
    "copy_": "copy_",
    "view": "reshape",
    "_unsafe_view": "reshape",
    "reshape": "reshape",
    "t": "t",
    "transpose": "transpose",
    "is_pinned": "is_pinned",
    "_pin_memory": "pin_memory",
    "slice": "__getitem__",
    "index": "__getitem__",
}


def _lift_fresh(value):
    return value


def _resolve_aten_eager_locked(torch_module, name):
    if name == "lift_fresh":
        return ("func", torch_module, _lift_fresh)
    if name in _ATEN_SPECIAL_OPS:
        fn = None
        if name == "select":
            fn = getattr(torch_module, "select", None)
            if not callable(fn):
                return None
        elif name in _ATEN_FUNCTIONAL_OPS:
            f_mod = getattr(getattr(torch_module, "nn", None), "functional", None)
            fn = getattr(f_mod, name, None) if f_mod is not None else None
            if not callable(fn):
                return None
        elif name == "convolution":
            f_mod = getattr(getattr(torch_module, "nn", None), "functional", None)
            if f_mod is None:
                return None
            fn = {k: getattr(f_mod, k, None) for k in _ATEN_CONV_NAMES}
            if not any(callable(v) for v in fn.values()):
                return None
        elif name in _ATEN_INT4_MM_OPS:
            fn = getattr(torch_module, "matmul", None)
            if not callable(fn):
                return None
        elif name in _ATEN_SPECIAL_METHOD_MAP:
            meth_name = _ATEN_SPECIAL_METHOD_MAP[name]
            tensor_cls = getattr(torch_module, "Tensor", None)
            meth = getattr(tensor_cls, meth_name, None) if tensor_cls is not None else None
            fn = (tensor_cls, meth, getattr(jt.Var, meth_name, None))
        return ("special", torch_module, fn)
    fn = getattr(torch_module, name, None)
    if callable(fn):
        return ("func", torch_module, fn)
    if not name.startswith("_"):
        tensor_cls = getattr(torch_module, "Tensor", None)
        meth = getattr(tensor_cls, name, None) if tensor_cls is not None else None
        if callable(meth):
            return ("method", torch_module, (tensor_cls, meth, getattr(jt.Var, name, None)))
    return None


def _aten_autograd_forward(aten_eager_call, eager_kind, torch_mod, op_name, fn_cap, overload="default"):
    if eager_kind == "func" and callable(fn_cap):
        return fn_cap
    if eager_kind == "special":
        if op_name in _ATEN_CONV_NAMES and callable(fn_cap):
            return fn_cap
        if op_name == "select":
            def _select(input, dim, index):
                return aten_eager_call(torch_mod, op_name, fn_cap, (input, dim, index), {})
            return _select
        if op_name == "linear":
            def _linear(input, weight, bias=None):
                return aten_eager_call(torch_mod, op_name, fn_cap, (input, weight, bias), {})
            return _linear
        if op_name == "embedding":
            def _embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
                return aten_eager_call(
                    torch_mod, op_name, fn_cap,
                    (weight, indices, padding_idx, scale_grad_by_freq, sparse), {},
                )
            return _embedding
        if op_name == "convolution":
            def _convolution(input, weight, bias=None, stride=1, padding=0,
                             dilation=1, transposed=False, output_padding=0, groups=1):
                return aten_eager_call(
                    torch_mod, op_name, fn_cap,
                    (input, weight, bias, stride, padding, dilation, transposed, output_padding, groups), {},
                )
            return _convolution
        if op_name == "slice":
            def _slice(self, dim=0, start=0, end=None, step=1):
                return aten_eager_call(torch_mod, op_name, fn_cap, (self, dim, start, end, step), {})
            return _slice
        if op_name == "transpose":
            def _transpose(self, dim0, dim1):
                return aten_eager_call(torch_mod, op_name, fn_cap, (self, dim0, dim1), {})
            return _transpose
    return lambda *a, **kw: aten_eager_call(torch_mod, op_name, fn_cap, a, kw, overload=overload)


def _lookup_aten_registered(ns, name, overload):
    ops = object.__getattribute__(ns, "_ops")
    full = "%s.%s" % (name, overload)
    if full in ops:
        return ops[full]
    if overload == "default" and name in ops:
        return ops[name]
    return None


# Exact per-operator PyTorch ATen tensor overload allowlist shared by
# invocation, selection, dispatch-key introspection, and overloads(). Unlisted
# operators expose only "default" so rolled-back custom overloads (such as
# aten::add.msg or aten::add.Tensor_out) never silently fall back to eager ops.
_ATEN_DEFAULT_OUT = ("default", "out")
_ATEN_ARITH_OUT = ("Tensor", "Scalar", "out", "Scalar_out")
_ATEN_CMP_OUT = ("Tensor", "Scalar", "Tensor_out", "Scalar_out")
_ATEN_BITWISE_OUT = ("Tensor", "Scalar", "Scalar_Tensor", "Tensor_out", "Scalar_out", "Scalar_Tensor_out")
_ATEN_MM_DTYPE_OUT = ("default", "out", "dtype", "dtype_out")
_ATEN_VAR_STD = (
    "default", "dim", "correction", "out", "correction_out",
    "names_dim", "names_out", "correction_names", "correction_names_out",
)
_ATEN_ANY_ALL = ("default", "dim", "dims", "dimname", "out", "all_out", "dims_out", "dimname_out")
_ATEN_EAGER_OVERLOADS = {
    "_assert_async": ("default", "msg"),
    "slice": ("Tensor",),
    "select": ("int", "Dimname"),
    "transpose": ("int", "Dimname"),
    "index": ("Tensor", "Tensor_out"),
    "to": ("dtype_layout", "dtype", "device", "other"),
    "view": ("default", "dtype"),
    "copy_": ("default", "Tensor"),
    "conv1d": ("default", "padding"),
    "conv2d": ("default", "padding"),
    "conv3d": ("default", "padding"),
    "conv_transpose2d": ("input",),
    "conv_transpose3d": ("input",),
    "div": ("Tensor", "Scalar", "Tensor_mode", "Scalar_mode", "out", "Scalar_out", "out_mode", "Scalar_mode_out"),
    "pow": ("Tensor_Scalar", "Tensor_Tensor", "Scalar", "Tensor_Scalar_out", "Tensor_Tensor_out", "Scalar_out"),
    "remainder": _ATEN_BITWISE_OUT,
    "fmod": _ATEN_CMP_OUT,
    "floor_divide": ("default", "Scalar", "out", "Scalar_out"),
    "true_divide": ("Tensor", "Scalar", "out"),
    "clamp": ("default", "Tensor", "out", "Tensor_out"),
    "where": ("self", "default", "ScalarSelf", "ScalarOther", "Scalar", "self_out"),
    "squeeze": ("default", "dim", "dims", "dimname"),
    "split": ("Tensor", "sizes", "default"),
    "fill": ("Scalar", "Tensor", "Scalar_out", "Tensor_out"),
    "masked_fill": ("Scalar", "Tensor", "Scalar_out", "Tensor_out"),
    "scatter": (
        "src", "value", "reduce", "value_reduce",
        "src_out", "value_out", "reduce_out", "value_reduce_out",
        "dimname_src", "dimname_value",
    ),
    "arange": ("default", "start", "start_step", "out", "start_out"),
    "zeros": ("default", "names", "out", "names_out"),
    "ones": ("default", "names", "out", "names_out"),
    "empty": ("memory_format", "names", "out", "names_out"),
    "full": ("default", "names", "out", "names_out"),
    "norm": (
        "ScalarOpt_dim", "ScalarOpt_dtype", "ScalarOpt_dim_dtype", "Scalar",
        "out", "Scalar_out", "ScalarOpt_dtype_out", "dtype_out",
    ),
    "var": _ATEN_VAR_STD,
    "std": _ATEN_VAR_STD,
    "max": ("default", "dim", "dim_max", "other", "out", "unary_out", "names_dim", "names_dim_max"),
    "min": ("default", "dim", "dim_min", "other", "out", "unary_out", "names_dim", "names_dim_min"),
    "sum": ("default", "dim_IntList", "dim_DimnameList", "out", "IntList_out", "DimnameList_out"),
    "mean": ("default", "dim", "names_dim", "out", "dtype_out", "names_out"),
    "prod": ("default", "dim_int", "dim_Dimname", "out", "int_out", "Dimname_out"),
    "any": _ATEN_ANY_ALL,
    "all": _ATEN_ANY_ALL,
    "cumsum": ("default", "dimname", "out", "dimname_out"),
    "cumprod": ("default", "dimname", "out", "dimname_out"),
    "logsumexp": ("default", "names", "out", "names_out"),
    "softmax": ("int", "Dimname", "int_out"),
    "log_softmax": ("int", "Dimname", "int_out"),
    "cat": ("default", "out", "names", "names_out"),
    "lerp": ("Scalar", "Tensor", "Scalar_out", "Tensor_out"),
    "sort": (
        "default", "stable", "values", "values_stable",
        "dimname", "dimname_stable", "dimname_values", "dimname_values_stable",
    ),
    "topk": ("default", "values"),
    "round": ("default", "decimals", "out", "decimals_out"),
    "isfinite": ("default",),
}
for _op in ("add", "sub", "mul"):
    _ATEN_EAGER_OVERLOADS[_op] = _ATEN_ARITH_OUT
for _op in ("eq", "ne", "lt", "le", "gt", "ge"):
    _ATEN_EAGER_OVERLOADS[_op] = _ATEN_CMP_OUT
for _op in ("bitwise_and", "bitwise_or", "bitwise_xor"):
    _ATEN_EAGER_OVERLOADS[_op] = _ATEN_BITWISE_OUT
for _op in ("mm", "bmm", "addmm", "baddbmm"):
    _ATEN_EAGER_OVERLOADS[_op] = _ATEN_MM_DTYPE_OUT
for _op in (
    "atan2", "maximum", "minimum", "logical_and", "logical_or", "logical_xor",
    "amax", "amin", "argmax", "argmin", "nansum", "nanmean",
    "stack", "matmul", "mv", "dot", "addcmul", "addcdiv",
    "linear", "convolution", "embedding", "_to_copy", "clone", "_unsafe_view", "_pin_memory",
    "abs", "neg", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
    "sqrt", "rsqrt", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh",
    "tanh", "sigmoid", "relu", "gelu", "silu", "floor", "ceil", "trunc",
    "sign", "reciprocal", "square", "isnan", "isinf", "logical_not",
    "bitwise_not", "erf", "erfc",
):
    _ATEN_EAGER_OVERLOADS[_op] = _ATEN_DEFAULT_OUT


def _is_tensor_arg(value):
    if isinstance(value, jt.Var):
        return True
    if getattr(value, "__torch_dispatch__", None) is not None:
        return True
    return hasattr(value, "device") and hasattr(value, "dtype") and hasattr(value, "shape")


def _extract_arg(args, kwargs, pos, names):
    if len(args) > pos:
        return True, args[pos]
    for key in names:
        if key in kwargs:
            return True, kwargs[key]
    return False, None


def _is_dimname_arg(val):
    if isinstance(val, str):
        return True
    return isinstance(val, (list, tuple)) and bool(val) and all(isinstance(v, str) for v in val)


def _select_aten_packet_overload(base, ns, lock, args, kwargs):
    has_out = kwargs.get("out") is not None
    ovs = _ATEN_EAGER_OVERLOADS.get(base)
    if ovs is None:
        if has_out and ns is not None and lock is not None:
            from ..transaction import _call_locked
            out_key = base + ".out"
            if _call_locked(lock, lambda: out_key in object.__getattribute__(ns, "_ops")):
                return "out"
        return "default"
    if not has_out and "default" not in ovs and ns is not None and lock is not None:
        from ..transaction import _call_locked
        if _call_locked(lock, lambda: base in object.__getattribute__(ns, "_ops")):
            return "default"
    if "Tensor_Tensor" in ovs and "Tensor_Scalar" in ovs:
        _, first = _extract_arg(args, kwargs, 0, ("self", "input"))
        _, second = _extract_arg(args, kwargs, 1, ("exponent", "other"))
        if not _is_tensor_arg(first):
            return "Scalar_out" if has_out else "Scalar"
        if _is_tensor_arg(second):
            return "Tensor_Tensor_out" if has_out else "Tensor_Tensor"
        return "Tensor_Scalar_out" if has_out else "Tensor_Scalar"
    if "Tensor_mode" in ovs:
        _, second = _extract_arg(args, kwargs, 1, ("other",))
        has_mode, _ = _extract_arg(args, kwargs, 2, ("rounding_mode",))
        sec_t = _is_tensor_arg(second)
        if has_mode and has_out:
            return "out_mode" if sec_t else "Scalar_mode_out"
        if has_mode:
            return "Tensor_mode" if sec_t else "Scalar_mode"
        if has_out:
            return "out" if sec_t else "Scalar_out"
        return "Tensor" if sec_t else "Scalar"
    if "Scalar_Tensor" in ovs:
        _, first = _extract_arg(args, kwargs, 0, ("self", "input"))
        _, second = _extract_arg(args, kwargs, 1, ("other",))
        if not _is_tensor_arg(first):
            return "Scalar_Tensor_out" if has_out else "Scalar_Tensor"
        if _is_tensor_arg(second):
            return "Tensor_out" if has_out else "Tensor"
        return "Scalar_out" if has_out else "Scalar"
    if base == "sum":
        has_dim, dim_val = _extract_arg(args, kwargs, 1, ("dim",))
        if has_dim:
            if _is_dimname_arg(dim_val):
                return "DimnameList_out" if has_out else "dim_DimnameList"
            return "IntList_out" if has_out else "dim_IntList"
        return "out" if has_out else "default"
    if base == "mean":
        has_dim, dim_val = _extract_arg(args, kwargs, 1, ("dim",))
        if has_dim:
            if _is_dimname_arg(dim_val):
                return "names_out" if has_out else "names_dim"
            return "out" if has_out else "dim"
        return "dtype_out" if has_out else "default"
    if base == "prod":
        has_dim, dim_val = _extract_arg(args, kwargs, 1, ("dim",))
        if has_dim:
            if isinstance(dim_val, str):
                return "Dimname_out" if has_out else "dim_Dimname"
            return "int_out" if has_out else "dim_int"
        return "out" if has_out else "default"
    if base in ("any", "all"):
        has_dim, dim_val = _extract_arg(args, kwargs, 1, ("dim",))
        if not has_dim:
            return "all_out" if has_out else "default"
        if isinstance(dim_val, (list, tuple)) or dim_val is None:
            return "dims_out" if has_out else "dims"
        if isinstance(dim_val, str):
            return "dimname_out" if has_out else "dimname"
        return "out" if has_out else "dim"
    if base == "where":
        has_x, x_val = _extract_arg(args, kwargs, 1, ("self",))
        has_y, y_val = _extract_arg(args, kwargs, 2, ("other",))
        if not has_x and not has_y:
            return "default"
        xt, yt = _is_tensor_arg(x_val), _is_tensor_arg(y_val)
        if xt and yt:
            return "self_out" if has_out else "self"
        if not xt and yt:
            return "ScalarSelf"
        if xt and not yt:
            return "ScalarOther"
        return "Scalar"
    if base == "clamp":
        _, lo = _extract_arg(args, kwargs, 1, ("min",))
        _, hi = _extract_arg(args, kwargs, 2, ("max",))
        if _is_tensor_arg(lo) or _is_tensor_arg(hi):
            return "Tensor_out" if has_out else "Tensor"
        return "out" if has_out else "default"
    if base in ("max", "min"):
        has_sec, sec = _extract_arg(args, kwargs, 1, ("dim", "other"))
        if not has_sec:
            return "unary_out" if has_out else "default"
        if "other" in kwargs or _is_tensor_arg(sec):
            return "out" if has_out else "other"
        dim_out = has_out or (
            (kwargs.get("max") is not None or kwargs.get("max_values") is not None)
            if base == "max" else
            (kwargs.get("min") is not None or kwargs.get("min_indices") is not None)
        )
        if isinstance(sec, str):
            return ("names_dim_" + base) if dim_out else "names_dim"
        return ("dim_" + base) if dim_out else "dim"
    if base in ("var", "std"):
        if len(args) >= 2 and isinstance(args[1], bool):
            has_dim, dim_val = ("dim" in kwargs), kwargs.get("dim")
        else:
            has_dim, dim_val = _extract_arg(args, kwargs, 1, ("dim",))
        if "correction" in kwargs:
            if has_dim and _is_dimname_arg(dim_val):
                return "correction_names_out" if has_out else "correction_names"
            return "correction_out" if has_out else "correction"
        if has_dim:
            if _is_dimname_arg(dim_val):
                return "names_out" if has_out else "names_dim"
            return "out" if has_out else "dim"
        return "out" if has_out else "default"
    if base == "norm":
        has_dim, _ = _extract_arg(args, kwargs, 2, ("dim",))
        has_dtype = "dtype" in kwargs and kwargs["dtype"] is not None
        if has_dim and has_dtype:
            return "dtype_out" if has_out else "ScalarOpt_dim_dtype"
        if has_dim:
            return "out" if has_out else "ScalarOpt_dim"
        if has_dtype:
            return "ScalarOpt_dtype_out" if has_out else "ScalarOpt_dtype"
        return "Scalar_out" if has_out else "Scalar"
    if base == "squeeze":
        has_dim, dim_val = _extract_arg(args, kwargs, 1, ("dim",))
        if not has_dim:
            return "default"
        if isinstance(dim_val, (list, tuple)):
            return "dims"
        return "dimname" if isinstance(dim_val, str) else "dim"
    if base == "split":
        _, sz = _extract_arg(args, kwargs, 1, ("split_size", "split_size_or_sections"))
        return "sizes" if isinstance(sz, (list, tuple)) else "Tensor"
    if base == "round":
        has_dec = len(args) >= 2 or "decimals" in kwargs
        if has_dec:
            return "decimals_out" if has_out else "decimals"
        return "out" if has_out else "default"
    if base == "sort":
        has_vals = has_out or kwargs.get("values") is not None or kwargs.get("indices") is not None
        _, dim_val = _extract_arg(args, kwargs, 1, ("dim",))
        is_dn = isinstance(dim_val, str)
        if "stable" in kwargs:
            if is_dn:
                return "dimname_values_stable" if has_vals else "dimname_stable"
            return "values_stable" if has_vals else "stable"
        if is_dn:
            return "dimname_values" if has_vals else "dimname"
        return "values" if has_vals else "default"
    if base == "topk":
        has_vals = has_out or kwargs.get("values") is not None or kwargs.get("indices") is not None
        return "values" if has_vals else "default"
    if base == "view":
        from .types import dtype as _TorchDtype
        if "dtype" in kwargs or (
            len(args) == 2 and "size" not in kwargs
            and isinstance(args[1], (_TorchDtype, jt.NanoString))
        ):
            return "dtype"
        return "default"
    if base == "lerp":
        _, w = _extract_arg(args, kwargs, 2, ("weight",))
        wt = _is_tensor_arg(w)
        return ("Tensor_out" if wt else "Scalar_out") if has_out else ("Tensor" if wt else "Scalar")
    if base in ("fill", "masked_fill"):
        _, val = _extract_arg(args, kwargs, 1 if base == "fill" else 2, ("value",))
        vt = _is_tensor_arg(val)
        return ("Tensor_out" if vt else "Scalar_out") if has_out else ("Tensor" if vt else "Scalar")
    if base == "scatter":
        _, sv = _extract_arg(args, kwargs, 3, ("src", "value"))
        has_red = "reduce" in kwargs or len(args) >= 5
        is_src = "src" in kwargs or _is_tensor_arg(sv)
        if is_src:
            return ("reduce_out" if has_out else "reduce") if has_red else ("src_out" if has_out else "src")
        return ("value_reduce_out" if has_out else "value_reduce") if has_red else ("value_out" if has_out else "value")
    if base == "arange":
        if len(args) >= 2 or "start" in kwargs or "step" in kwargs:
            if has_out:
                return "start_out"
            return "start_step" if (len(args) >= 3 or "step" in kwargs) else "start"
        return "out" if has_out else "default"
    if base in ("cumsum", "cumprod"):
        _, dim_val = _extract_arg(args, kwargs, 1, ("dim",))
        if isinstance(dim_val, str):
            return "dimname_out" if has_out else "dimname"
        return "out" if has_out else "default"
    if base in ("select", "transpose", "softmax", "log_softmax"):
        _, dim_val = _extract_arg(args, kwargs, 1, ("dim",))
        if isinstance(dim_val, str):
            return "Dimname"
        return "int_out" if (has_out and "int_out" in ovs) else "int"
    if "Tensor" in ovs and "Scalar" in ovs:
        _, second = _extract_arg(args, kwargs, 1, ("other",))
        sec_t = _is_tensor_arg(second)
        if has_out:
            if sec_t:
                return "Tensor_out" if "Tensor_out" in ovs else "out"
            return "Scalar_out" if "Scalar_out" in ovs else "out"
        return "Tensor" if sec_t else "Scalar"
    if base == "floor_divide":
        _, second = _extract_arg(args, kwargs, 1, ("other",))
        sec_t = _is_tensor_arg(second)
        return ("out" if sec_t else "Scalar_out") if has_out else ("default" if sec_t else "Scalar")
    if "names" in kwargs and "names" in ovs:
        return "names_out" if (has_out and "names_out" in ovs) else "names"
    if has_out:
        if "out" in ovs:
            return "out"
        if "Tensor_out" in ovs:
            return "Tensor_out"
    return "default" if "default" in ovs else ovs[0]

def _aten_eager_overloads_locked(name):
    torch_module = _library_state()["torch_module"]
    if _resolve_aten_eager_locked(torch_module, name) is None:
        return []
    return list(_ATEN_EAGER_OVERLOADS.get(name, ("default",)))


def _is_aten_eager_overload(name, overload):
    return overload in _ATEN_EAGER_OVERLOADS.get(name, ("default",))


def _resolve_aten_eager_overload_locked(torch_module, name, overload):
    if not _is_aten_eager_overload(name, overload):
        return None
    return _resolve_aten_eager_locked(torch_module, name)


def _snapshot_aten_call(ns, name, overload, args, kwargs):
    reg = _lookup_aten_registered(ns, name, overload)
    if reg is not None and reg._implementations:
        selected = reg._select_impl_optional_locked(args, kwargs)
        if selected is not None:
            return ("reg", reg, selected, reg._backward, reg._setup_context, reg._schema, None)
    torch_module = _library_state()["torch_module"]
    eager = _resolve_aten_eager_overload_locked(torch_module, name, overload)
    if eager is None:
        if reg is not None:
            fn, bwd, setup, schema = reg._snapshot_call_locked(args, kwargs)
            return ("reg", reg, fn, bwd, setup, schema, None)
        if not _is_aten_eager_overload(name, overload):
            raise NotImplementedError(
                "operator aten::%s.%s has no kernel" % (name, overload)
            )
        return ("eager", None, None, None, None, None, ("none", torch_module, name, None))
    bwd = reg._backward if reg is not None else None
    setup = reg._setup_context if reg is not None else None
    schema = reg._schema if reg is not None else None
    return ("eager", reg, eager[2], bwd, setup, schema, (eager[0], torch_module, name, eager[2]))


def _select_aten_impl(ns, name, overload, args, kwargs):
    from .aten_eager import aten_eager_call
    reg = _lookup_aten_registered(ns, name, overload)
    if reg is not None and reg._implementations:
        selected = reg._select_impl_optional_locked(args, kwargs)
        if selected is not None:
            return selected
    torch_module = _library_state()["torch_module"]
    eager = _resolve_aten_eager_overload_locked(torch_module, name, overload)
    if eager is None:
        if reg is not None:
            return reg._select_impl_locked(args, kwargs)
        raise NotImplementedError(
            "operator aten::%s.%s has no kernel" % (name, overload)
        )
    if eager[0] == "func":
        return eager[2]
    fn_cap = eager[2]
    return _aten_autograd_forward(aten_eager_call, eager[0], torch_module, name, fn_cap, overload=overload)


def _aten_has_kernel_locked(ns, name, overload, k):
    key = _device_type_to_dispatch_key(str(k.name if hasattr(k, "name") else k))
    reg = _lookup_aten_registered(ns, name, overload)
    if reg is not None and key in reg._implementations:
        return True
    torch_module = _library_state()["torch_module"]
    if _resolve_aten_eager_overload_locked(torch_module, name, overload) is None:
        return False
    return key in _ATEN_EAGER_DISPATCH_KEYS


class _AtenOpOverloadProxy:
    """Cached overload identity for ``torch.ops.aten.<name>.<overload>``."""

    def __init__(self, name, overload, function=None, packet=None):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_overload", overload)
        object.__setattr__(self, "_function", function)
        object.__setattr__(self, "_packet", packet)
        object.__setattr__(self, "__name__", "%s.%s" % (name, overload))
        object.__setattr__(self, "__qualname__", "aten.%s.%s" % (name, overload))
        object.__setattr__(self, "__module__", "torch.ops.aten")

    def _ns_and_lock(self):
        packet = object.__getattribute__(self, "_packet")
        if packet is None:
            return None, None
        return (
            object.__getattribute__(packet, "_namespace_obj"),
            object.__getattribute__(packet, "_lock"),
        )

    def _registered_op(self):
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is None or lock is None:
            return None
        from ..transaction import _call_locked
        return _call_locked(
            lock,
            _lookup_aten_registered,
            ns,
            object.__getattribute__(self, "_name"),
            object.__getattribute__(self, "_overload"),
        )

    @property
    def overloadpacket(self):
        packet = object.__getattribute__(self, "_packet")
        if packet is not None:
            ns = object.__getattribute__(packet, "_namespace_obj")
            if ns is not None:
                return getattr(ns, object.__getattribute__(self, "_name"))
        return packet

    def __call__(self, /, *args, **kwargs):
        from .wrapper_subclass import dispatch_torch_dispatch
        from .aten_eager import aten_eager_call
        handled, result = dispatch_torch_dispatch(self, args, kwargs)
        if handled:
            return result
        name = object.__getattribute__(self, "_name")
        overload = object.__getattribute__(self, "_overload")
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            kind, reg, fn, backward, setup_context, schema, extra = _call_locked(
                lock, _snapshot_aten_call, ns, name, overload, args, kwargs
            )
            if kind == "reg":
                if backward is None:
                    return fn(*args, **kwargs)
                return _call_with_registered_autograd(
                    reg, fn, args, kwargs,
                    backward=backward, setup_context=setup_context, schema=schema,
                )
            eager_kind, torch_mod, op_name, fn_cap = extra
            if backward is None:
                return aten_eager_call(torch_mod, op_name, fn_cap, args, kwargs, overload=overload)
            fwd = _aten_autograd_forward(
                aten_eager_call, eager_kind, torch_mod, op_name, fn_cap, overload=overload
            )
            return _call_with_registered_autograd(
                reg, fwd, args, kwargs,
                backward=backward, setup_context=setup_context, schema=schema,
            )
        return aten_eager_call(
            _library_state()["torch_module"],
            name,
            _resolve_aten_function(name),
            args,
            kwargs,
            overload=overload,
        )

    def select_impl(self, args=(), kwargs=None):
        name = object.__getattribute__(self, "_name")
        overload = object.__getattribute__(self, "_overload")
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            return _call_locked(
                lock, _select_aten_impl, ns, name, overload, args, kwargs
            )
        if not _is_aten_eager_overload(name, overload):
            raise NotImplementedError(
                "operator aten::%s.%s has no kernel" % (name, overload)
            )
        fn = _resolve_aten_function(name)
        if fn is None:
            raise NotImplementedError(
                "operator aten::%s.%s has no kernel" % (name, overload)
            )
        return fn

    @property
    def namespace(self):
        return "aten"

    @property
    def tags(self):
        reg = object.__getattribute__(self, "_registered_op")()
        return reg.tags if reg is not None else ()

    def has_kernel_for_dispatch_key(self, k):
        name = object.__getattribute__(self, "_name")
        overload = object.__getattribute__(self, "_overload")
        ns, lock = object.__getattribute__(self, "_ns_and_lock")()
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            return _call_locked(lock, _aten_has_kernel_locked, ns, name, overload, k)
        if not _is_aten_eager_overload(name, overload) or _resolve_aten_function(name) is None:
            return False
        key = str(k.name if hasattr(k, "name") else k)
        return _device_type_to_dispatch_key(key) in _ATEN_EAGER_DISPATCH_KEYS

    def __repr__(self):
        return "torch.ops.aten.%s.%s" % (
            object.__getattribute__(self, "_name"),
            object.__getattribute__(self, "_overload"),
        )


class _AtenOpProxy:
    """A cached ``torch.ops.aten.<name>`` packet with stable overload proxies.

    Libraries reference aten overloads (``aten.linear.default``,
    ``aten.slice.Tensor``) as dictionary keys in subclass ``__torch_dispatch__``
    tables and invoke them directly on inner tensors. Caching both packets and
    per-overload proxies guarantees stable object identity, distinct hashes,
    and consistent ``__torch_dispatch__`` routing across dynamic registrations.
    """

    def __init__(self, name, function=None, namespace_obj=None, lock=None):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_function", function)
        object.__setattr__(self, "_overloads", {})
        object.__setattr__(self, "_namespace_obj", namespace_obj)
        object.__setattr__(self, "_lock", lock)
        object.__setattr__(self, "__name__", str(name))
        object.__setattr__(self, "__qualname__", "aten.%s" % name)
        object.__setattr__(self, "__module__", "torch.ops.aten")

    def __call__(self, /, *args, **kwargs):
        base = object.__getattribute__(self, "_name")
        ns = object.__getattribute__(self, "_namespace_obj")
        lock = object.__getattribute__(self, "_lock")
        ov = _select_aten_packet_overload(base, ns, lock, args, kwargs)
        return self.__getattr__(ov)(*args, **kwargs)

    def overloads(self):
        """Return eager and registered overload names without executing the operator.

        The proxy cache also contains names probed by dispatch tables. Such
        lookups do not register kernels or extend the operator schema.
        """
        base = object.__getattribute__(self, "_name")
        ns = object.__getattribute__(self, "_namespace_obj")
        lock = object.__getattribute__(self, "_lock")
        if ns is not None and lock is not None:
            from ..transaction import _call_locked
            def _collect():
                names = list(_aten_eager_overloads_locked(base))
                prefix = base + "."
                reg = sorted(
                    "default" if k == base else k[len(prefix):]
                    for k in object.__getattribute__(ns, "_ops")
                    if k == base or k.startswith(prefix)
                )
                for item in reg:
                    if item not in names:
                        names.append(item)
                return names
            return _call_locked(lock, _collect)
        return list(_aten_eager_overloads_locked(base))

    def __getattr__(self, overload):
        if overload.startswith("__") and overload.endswith("__"):
            raise AttributeError(overload)
        overloads = object.__getattribute__(self, "_overloads")
        proxy = overloads.get(overload)
        if proxy is not None:
            return proxy
        name = object.__getattribute__(self, "_name")
        lock = object.__getattribute__(self, "_lock")
        if lock is not None:
            from ..transaction import _call_locked
            return _call_locked(
                lock,
                lambda: overloads.setdefault(
                    overload, _AtenOpOverloadProxy(name, overload, None, self)
                ),
            )
        return overloads.setdefault(
            overload, _AtenOpOverloadProxy(name, overload, None, self)
        )

    def __str__(self):
        return "aten.%s" % object.__getattribute__(self, "_name")

    def __repr__(self):
        return "torch.ops.aten.%s" % object.__getattribute__(self, "_name")
