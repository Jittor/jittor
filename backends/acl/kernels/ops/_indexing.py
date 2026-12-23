"""Index metadata shared by ACL reads and writes. No device work here."""
import numpy as np


def index_shape(index):
    """Read shape metadata without converting an index tensor to NumPy."""
    if isinstance(index, (int, float)):
        return ()
    if isinstance(index, (tuple, list)):
        if not index:
            return (0,)
        shape = index_shape(index[0])
        if any(index_shape(item) != shape for item in index[1:]):
            raise ValueError("ragged index sequence")
        return (len(index),) + shape
    if hasattr(index, "shape"):
        return tuple(index.shape)
    raise TypeError("unsupported index type: %s" % type(index).__name__)


def broadcast_indices(indices):
    """Return the shape of the broadcast indices, or None on a mismatch."""
    shapes = [index_shape(item) for item in indices]
    try:
        return np.broadcast_shapes(*shapes)
    except ValueError:
        return None


def indexed_shape(shape, indices, operation):
    batch = broadcast_indices(indices)
    if batch is None:
        raise ValueError("%s indices cannot be broadcast" % operation)
    return list(batch) + list(shape[len(indices):]) or [1]


def full_slice(index):
    return (isinstance(index, slice) and index.start is None
            and index.stop is None and index.step is None)


def expand_axes(items, ndim, *, pad=True):
    """Resolve ellipsis after removing new axes. Decline invalid fast paths."""
    positions = [i for i, item in enumerate(items) if item is Ellipsis]
    missing = ndim - len(items) + len(positions)
    if len(positions) > 1 or missing < 0:
        return None
    if positions:
        pos = positions[0]
        return items[:pos] + (slice(None),) * missing + items[pos + 1:]
    return items + (slice(None),) * missing if pad else items


def normalize_indices(shape, items):
    """Resolve Python integer positions only after their axes are known."""
    items = expand_axes(items, len(shape), pad=False)
    if items is None:
        raise IndexError("too many indices or multiple ellipses")
    result = []
    for axis, item in enumerate(items):
        if type(item) is int:
            size = shape[axis]
            if not -size <= item < size:
                raise IndexError("index out of bounds for dimension %d" % axis)
            if item < 0:
                item += size
        result.append(item)
    return tuple(result)


def single_tensor_axis(items, ndim, tensor_type):
    """One rank-one index, full slices on every other dimension."""
    items = expand_axes(items, ndim)
    if items is None:
        return None
    selected = None
    for axis, item in enumerate(items):
        if isinstance(item, tensor_type):
            if selected is not None or item.ndim != 1:
                return None
            selected = (axis, item)
        elif not full_slice(item):
            return None
    return selected


def check_mask_shape(mask, shape, axis=0):
    if tuple(mask.shape) != tuple(shape[axis:axis + mask.ndim]):
        raise IndexError("boolean mask shape does not match indexed dimensions")
