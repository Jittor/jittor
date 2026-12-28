"""Shape-only indexing utilities shared by ACL gather and scatter."""

from jittor_core import Var
from jittor._core.shapes import broadcast_shape


def _index_shape(index):
    if isinstance(index, Var):
        return tuple(index.shape)
    if isinstance(index, (int, float)):
        return ()
    if isinstance(index, (list, tuple)):
        if not index:
            return (0,)
        inner = _index_shape(index[0])
        if inner and any(_index_shape(row) != inner for row in index[1:]):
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
