"""Small native reduction aliases retained for the historical root API."""

from .._runtime.dispatch import backend_op

_BACKEND_COUNT_NONZERO = backend_op("count_nonzero")



def amax(input, dim=None, keepdim=False, keepdims=None):
    """Return values-only maximum reduction (the native Jittor contract)."""
    import jittor as jt
    if keepdims is not None:
        keepdim = keepdims
    if dim is None:
        return input.max(keepdims=keepdim)
    return jt.max(input, dim, keepdims=keepdim)


def amin(input, dim=None, keepdim=False, keepdims=None):
    """Return values-only minimum reduction (the native Jittor contract)."""
    import jittor as jt
    if keepdims is not None:
        keepdim = keepdims
    if dim is None:
        return input.min(keepdims=keepdim)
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
