"""Bind direct ATen calls before translating them to Python frontend APIs."""
from functools import lru_cache
from numbers import Integral, Number, Real
import re

import jittor as jt

from ._aten_signatures import SIGNATURES
from .types import device, dtype
from .tensor_layout import memory_format


@lru_cache(None)
def _parameters(signature):
    parameters = []
    keyword_only = False
    for field in re.split(r", (?=[a-zA-Z*\.])", signature):
        if field == "*":
            keyword_only = True
        elif field == "...":
            break
        elif field:
            kind, arg = field.split(" ", 1)
            name, _, default = arg.partition("=")
            parameters.append((name, kind, keyword_only, bool(default)))
    return tuple(parameters)


def _matches(kind, value):
    if kind.endswith("?"):
        return value is None or _matches(kind[:-1], value)
    if kind == "Tensor":
        return isinstance(value, jt.Var) or hasattr(value, "__torch_dispatch__")
    if kind.endswith("]"):
        element, _, count = kind[:-1].partition("[")
        if element == "t":
            # JIT type variables have no Python IValue conversion.
            return False
        if count and _matches(element, value):
            return True
        if element == "str" and isinstance(value, str):
            return True
        return isinstance(value, (list, tuple, range)) and all(_matches(element, v) for v in value)
    if kind == "Scalar":
        return isinstance(value, Number)
    if kind in ("int", "SymInt"):
        return isinstance(value, Integral)
    if kind == "float":
        return isinstance(value, Real)
    if kind == "complex":
        return isinstance(value, Number)
    if kind == "bool":
        return isinstance(value, (bool, int))
    if kind == "str":
        return isinstance(value, str)
    if kind == "Device":
        return isinstance(value, (device, str))
    if kind == "ScalarType":
        return isinstance(value, (dtype, jt.NanoString, int))
    if kind == "Layout":
        return type(value).__name__ == "layout"
    if kind == "MemoryFormat":
        return isinstance(value, memory_format) or (isinstance(value, str) and value in (
            "preserve_format", "contiguous_format", "channels_last", "channels_last_3d",
        ))
    return kind != "t" and type(value).__name__ == kind


_ARITHMETIC = frozenset(("add", "sub", "mul", "div", "add_", "sub_", "mul_", "div_"))


def _mismatch(name, signature, args, kwargs, *, packet):
    params = _parameters(signature)
    if len(args) > len(params) and not signature.endswith("..."):
        return "received too many positional arguments."
    remaining = len(kwargs)
    for i, (key, kind, kw_only, optional) in enumerate(params):
        if i < len(args):
            if kw_only:
                return f"argument '{key}' is keyword-only."
            value = args[i]
        elif key in kwargs:
            value = kwargs[key]
            remaining -= 1
        elif optional:
            continue
        else:
            return f"is missing value for argument '{key}'."
        # Public arithmetic redispatches wrapped scalars via the Tensor overload.
        # A packet must still prefer its real Scalar overload.
        if kind == "Tensor" and isinstance(value, Number):
            if name in _ARITHMETIC and (key == "self" or (key == "other" and not packet)):
                continue
            if not packet and name in ("to", "copy_") and key in ("other", "src"):
                continue
        if name == "to" and key == "dtype" and isinstance(value, dtype):
            continue
        if not _matches(kind, value):
            expected = {"Scalar": "number", "int[]": "List[int]"}.get(kind, kind)
            actual = "Tensor" if isinstance(value, jt.Var) else type(value).__name__
            return (f"Expected a value of type '{expected}' for argument '{key}' "
                    f"but instead found type '{actual}'.\nPosition: {i}")
    if remaining:
        return "received duplicate or unexpected keyword arguments."
    return None


def select_overload(name, args, kwargs):
    schemas = SIGNATURES[name]
    if len(schemas) == 1:
        return next(iter(schemas))
    for overload, signature in schemas.items():
        if _mismatch(name, signature, args, kwargs, packet=True) is None:
            return overload
    # The view family has its own parser for iterable shapes and symbolic ints.
    if name in ("view", "reshape", "_unsafe_view"):
        return "default"
    if name in ("max", "min", "sort", "topk") and any(
        k in kwargs for k in ("max", "max_values", "min", "min_indices", "values", "indices")
    ):
        raise TypeError(f"{name}(): expected both named output buffers")
    raise RuntimeError(
        "Overloaded torch operator invoked from Python failed to match any schema:\naten::" + name
    )


def bind_eager(name, overload, args, kwargs):
    if name in ("view", "reshape", "_unsafe_view") and overload == "default":
        return args, kwargs
    signature = SIGNATURES[name][overload]
    error = _mismatch(name, signature, args, kwargs, packet=False)
    if error:
        raise RuntimeError(f"aten::{name}() {error}")
    # Frontend functions often use 'input' for 'self' or a different
    # spelling for the second argument. Pass the contiguous prefix by position.
    params = _parameters(signature)
    kwargs = dict(kwargs)
    for key, _, kw_only, _ in params[len(args):]:
        if kw_only or key not in kwargs:
            break
        args += (kwargs.pop(key),)
    if name == "to":
        for (key, *_), value in zip(params[1:], args[1:]):
            kwargs[key] = value
        args = args[:1]
    return args, kwargs
