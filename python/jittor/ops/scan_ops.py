"""Shape-preserving associative scans on a single axis."""

from jittor_core import ops as _ops

__all__ = ("associative_scan", "affine_scan", "selective_scan_affine")

_KINDS = {"add": 0, "mul": 1, "max": 2, "min": 3}


def associative_scan(x, dim=-1, op="add", reverse=False, exclusive=False,
                     init_state=None, reset_mask=None):
    """Scan x along dim with add, mul, max or min, preserving dtype.

    Reverse scans start at the last element. Exclusive scans omit the
    current element and start at zero, one, or the corresponding extremal
    identity (or ``init_state`` for the leading segment). When ``reset_mask``
    is provided (boolean tensor matching ``x.shape``), positions where
    ``reset_mask`` is True start a new segment in traversal order and do not
    inherit prior state or ``init_state``. For tied extrema the last
    encountered value receives the gradient. Half and bfloat16 inputs
    accumulate in float32.
    """
    if op not in _KINDS:
        raise ValueError("op must be one of add, mul, max, min")
    if init_state is None and reset_mask is None:
        return _ops.scan(x, dim, _KINDS[op], reverse, exclusive)
    tensors = [x]
    if init_state is not None:
        tensors.append(init_state)
    if reset_mask is not None:
        tensors.append(reset_mask)
    return _ops.scan(
        tensors, dim, _KINDS[op], reverse, exclusive,
        init_state is not None, reset_mask is not None,
    )


def affine_scan(a, b, dim=-1, reverse=False, init_state=None, reset_mask=None):
    """Evaluate h[t] = a[t] * h[t-1] + b[t] from a zero or given initial state.

    Inputs have identical shape and floating dtype. With reverse=True
    this applies the transposed recurrence, starting with g[-1] = b[-1]
    (or init_state + b[-1] when init_state is given and not reset)
    at the last position and using g[t] = a[t+1] * g[t+1] + b[t].
    When reset_mask is provided (boolean tensor matching a.shape),
    positions where reset_mask is True reset the recurrence in traversal
    order and do not inherit prior state.
    """
    if init_state is None and reset_mask is None:
        return _ops.scan(a, b, dim, reverse)
    tensors = [a, b]
    if init_state is not None:
        tensors.append(init_state)
    if reset_mask is not None:
        tensors.append(reset_mask)
    return _ops.scan(
        tensors, dim, 4, reverse, False,
        init_state is not None, reset_mask is not None,
    )


selective_scan_affine = affine_scan
