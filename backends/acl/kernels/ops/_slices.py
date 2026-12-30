"""Normalize ACL input axes without comparing tensors or reading their data."""

from jittor_core import Var
from jittor._core.dtypes import dtype_name


def _width(item):
    if item is None:
        return 0
    if isinstance(item, Var) and dtype_name(item.dtype) == "bool":
        return item.ndim
    return 1


def expand_slices(slices, rank, *, pad=True):
    """Expand a single ellipsis. Return None for an invalid axis count."""
    items = slices if isinstance(slices, tuple) else (slices,)
    pos = None
    for i, item in enumerate(items):
        if item is Ellipsis:
            if pos is not None:
                return None
            pos = i
    if pos is None and not pad:
        return items
    used = sum(_width(s) for s in items if s is not Ellipsis)
    if used > rank:
        return None
    fill = (slice(None),) * (rank - used)
    if pos is None:
        return items + fill
    return items[:pos] + fill + items[pos + 1:]


def normalize_indices(slices, shape):
    """Resolve negative integers only after their actual input axes are known."""
    items = expand_slices(slices, len(shape), pad=False)
    if items is None:
        raise IndexError("too many indices or multiple ellipses")
    result = list(items)
    axis = 0
    for i, item in enumerate(items):
        if type(item) is int:
            if axis >= len(shape):
                raise IndexError("too many indices for tensor")
            size = int(shape[axis])
            if not -size <= item < size:
                raise IndexError(f"index {item} is out of bounds for dimension {axis} with size {size}")
            if item < 0:
                result[i] = item + size
        axis += _width(item)
    if axis > len(shape):
        raise IndexError("too many indices for tensor")
    return result
