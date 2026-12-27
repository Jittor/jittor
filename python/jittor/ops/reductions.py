"""Small native reduction aliases retained for the historical root API."""

from .._runtime.dispatch import backend_op

_BACKEND_COUNT_NONZERO = backend_op("count_nonzero")
_BACKEND_REDUCE_EXT = backend_op("reduce_ext")


def _try_lastdim_ext(x, dim, keepdim, kind):
    if x.ndim < 1 or x.numel() == 0:
        return None
    if isinstance(dim, int):
        d = dim
    elif isinstance(dim, (tuple, list)) and len(dim) == 1 and isinstance(dim[0], int):
        d = dim[0]
    else:
        return None
    nd = d + x.ndim if d < 0 else d
    if nd != x.ndim - 1 or x.shape[nd] <= 0:
        return None
    return _BACKEND_REDUCE_EXT(x, kind, 0.0, bool(keepdim))


def amax(input, dim=None, keepdim=False, keepdims=None):
    """Return values-only maximum reduction (the native Jittor contract)."""
    import jittor as jt
    if keepdims is not None:
        keepdim = keepdims
    if dim is None:
        return input.max(keepdims=keepdim)
    if isinstance(input, jt.Var):
        fast = _try_lastdim_ext(input, dim, keepdim, 8)
        if fast is not None:
            return fast
    return jt.max(input, dim, keepdims=keepdim)


def amin(input, dim=None, keepdim=False, keepdims=None):
    """Return values-only minimum reduction (the native Jittor contract)."""
    import jittor as jt
    if keepdims is not None:
        keepdim = keepdims
    if dim is None:
        return input.min(keepdims=keepdim)
    if isinstance(input, jt.Var):
        fast = _try_lastdim_ext(input, dim, keepdim, 9)
        if fast is not None:
            return fast
    return jt.min(input, dim, keepdims=keepdim)


def count_nonzero(input, dim=None):
    """Count non-zero entries without requiring Torch compatibility mode."""
    if dim is None:
        res = _BACKEND_COUNT_NONZERO(input, -1000)
        if res is not None:
            return res
    elif isinstance(dim, int) and -input.ndim <= dim < input.ndim:
        res = _BACKEND_COUNT_NONZERO(input, int(dim))
        if res is not None:
            return res
    values = (input != 0).int32()
    return values.sum(dim) if dim is not None else values.sum()


__all__ = ["amax", "amin", "count_nonzero"]
