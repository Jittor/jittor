"""Generalized single-pass tuple / monoid reduction meta-operators.

Provides single-pass CPU and CUDA reductions returning coupled statistics:
  - ``tuple_welford``:    ``(mean, var)`` via the parallel Chan/Welford monoid
  - ``tuple_logsumexp``:  ``(max_val, logsumexp)`` via online softmax stats
  - ``tuple_argmax``:     ``(values, int64 indices)`` with PyTorch tie/NaN parity
  - ``tuple_argmin``:     ``(values, int64 indices)`` with PyTorch tie/NaN parity
"""

from jittor_core import Var, ops

from .._core.dtypes import dtype_name
from .._runtime.dispatch import dispatch_context

_FLOAT_DTYPES = ("float32", "float64", "float16", "bfloat16")
_ALL_ARG_DTYPES = _FLOAT_DTYPES + (
    "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "bool",
)


def _tuple_reduce(x, mode, dim=-1, keepdims=False, unbiased=True):
    if not isinstance(x, Var):
        raise TypeError("x must be a Jittor Var")
    if not x.ndim:
        raise ValueError("x must have at least 1 dimension")
    if not isinstance(dim, int):
        raise TypeError("dim must be an int")
    d = dim + x.ndim if dim < 0 else dim
    if d < 0 or d >= x.ndim:
        raise IndexError(f"dim {dim} out of range for tensor with ndim {x.ndim}")
    dt = dtype_name(x.dtype)
    if mode in (0, 1):
        if dt not in _FLOAT_DTYPES:
            raise TypeError(f"expected floating-point dtype, got {dt}")
    else:
        if dt not in _ALL_ARG_DTYPES:
            raise TypeError(f"unsupported dtype for tuple arg reduction: {dt}")
    if dispatch_context(x).backend not in ("cpu", "cuda"):
        raise ValueError("tuple_reduce operations require CPU or CUDA tensors")
    out0, out1 = ops.tuple_reduce(x, mode, d, bool(keepdims), bool(unbiased))
    return out0, out1


def tuple_welford(x, dim=-1, keepdims=False, unbiased=True):
    """Single-pass numerically stable ``(mean, var)`` via parallel Chan/Welford."""
    return _tuple_reduce(x, 0, dim=dim, keepdims=keepdims, unbiased=unbiased)


def tuple_logsumexp(x, dim=-1, keepdims=False):
    """Single-pass online ``(max_val, logsumexp)`` reduction along ``dim``."""
    return _tuple_reduce(x, 1, dim=dim, keepdims=keepdims, unbiased=False)


def tuple_argmax(x, dim=-1, keepdims=False):
    """Single-pass ``(values, int64 indices)`` maximum reduction along ``dim``."""
    return _tuple_reduce(x, 2, dim=dim, keepdims=keepdims, unbiased=False)


def tuple_argmin(x, dim=-1, keepdims=False):
    """Single-pass ``(values, int64 indices)`` minimum reduction along ``dim``."""
    return _tuple_reduce(x, 3, dim=dim, keepdims=keepdims, unbiased=False)
