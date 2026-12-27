"""Shape-preserving associative scans on a single axis."""

from jittor_core import ops as _ops

__all__ = ("associative_scan", "affine_scan", "selective_scan_affine")

_KINDS = {"add": 0, "mul": 1, "max": 2, "min": 3}


def associative_scan(x, dim=-1, op="add", reverse=False, exclusive=False):
    """Scan x along dim with add, mul, max or min, preserving dtype.

    Reverse scans start at the last element. Exclusive scans omit the
    current element and start at zero, one, or the corresponding extremal
    identity. For tied extrema the last encountered value receives the
    gradient. Half and bfloat16 inputs accumulate in float32.
    """
    if op not in _KINDS:
        raise ValueError("op must be one of add, mul, max, min")
    return _ops.scan(x, dim, _KINDS[op], reverse, exclusive)


def affine_scan(a, b, dim=-1, reverse=False):
    """Evaluate h[t] = a[t] * h[t-1] + b[t] from a zero initial state.

    Inputs have identical shape and floating dtype. With reverse=True
    this applies the transposed recurrence, starting with g[-1] = b[-1]
    at the last position and using g[t] = a[t+1] * g[t+1] + b[t].
    """
    return _ops.scan(a, b, dim, reverse)


selective_scan_affine = affine_scan
