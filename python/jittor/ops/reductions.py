"""Small native reduction aliases retained for the historical root API."""

from .._runtime.dispatch import cuda_fast_ops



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
    ops = cuda_fast_ops(
        input,
        dtypes=("float32", "float16", "bfloat16", "int32", "int64", "bool"),
        allow_amp=True,
    )
    if ops is not None and (dim is None or isinstance(dim, int)):
        fast_cnz = getattr(ops, "fast_count_nonzero", None)
        if fast_cnz is not None:
            if dim is None:
                return fast_cnz(input, -1000)
            if -input.ndim <= dim < input.ndim:
                return fast_cnz(input, int(dim))
    values = (input != 0).int32()
    return values.sum(dim) if dim is not None else values.sum()


__all__ = ["amax", "amin", "count_nonzero"]
