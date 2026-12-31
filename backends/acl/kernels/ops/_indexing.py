"""Host keys and shape inference shared by ACL gather and scatter."""

from numbers import Integral

from jittor_core import Var
from jittor._core.shapes import broadcast_shape


def _index_shape(index):
    if isinstance(index, Var):
        return tuple(index.shape)
    if isinstance(index, (Integral, float)):
        return ()
    if isinstance(index, (list, tuple)):
        if not index:
            return (0,)
        inner = _index_shape(index[0])
        if any(_index_shape(row) != inner for row in index[1:]):
            raise ValueError("ragged sequence of indices")
        return (len(index),) + inner
    raise TypeError(f"unsupported ACL index type {type(index)}")


def broadcast_indices(indices, operation):
    shape = broadcast_shape(*(_index_shape(index) for index in indices))
    if shape is None:
        raise ValueError(f"{operation} indices cannot be broadcast")
    return shape


def indexed_shape(shape, indices, operation):
    leading = broadcast_indices(indices, operation)
    return leading + tuple(shape[len(indices):]) or (1,)


def host_index(x, index):
    """Keep host coordinates wide until the tensor path validates the axis."""
    import numpy as np
    import jittor as jt
    if isinstance(index, (list, tuple, range, np.bool_)):
        try:
            index = np.asarray(index)
        except ValueError as exc:
            raise ValueError("ragged sequence of indices") from exc
        if not index.size and index.dtype.kind == "f":
            index = index.astype(np.int32)
    if isinstance(index, np.integer) or (
            isinstance(index, np.ndarray) and index.ndim == 0 and index.dtype.kind in "iu"):
        value = int(index)
        if not -(1 << 63) <= value < (1 << 63):
            raise IndexError("Index out of range for int64")
        return value
    if not isinstance(index, np.ndarray):
        return index
    if index.dtype.kind == "b":
        dtype = "bool"
    elif index.dtype.kind in "iu":
        if not np.can_cast(index.dtype, np.int64, casting="safe"):
            if index.size and (int(index.max()) >= (1 << 63) or int(index.min()) < -(1 << 63)):
                raise IndexError("Index out of range for int64")
            index = index.astype(np.int64)
        dtype = "int32" if np.can_cast(index.dtype, np.int32, casting="safe") else "int64"
    else:
        raise TypeError("ACL array indices must be boolean or representable as int64")
    from jittor._core.var import device_scope_like
    with device_scope_like(x, prefer_reference=True):
        return jt.array(index, dtype=dtype)
