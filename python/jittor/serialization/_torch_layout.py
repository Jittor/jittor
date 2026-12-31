"""Element offsets and strides shared by the Torch checkpoint readers."""
from math import prod
from operator import index

import numpy as np


def checked_integer(value, name):
    """Checkpoint metadata must be integral, including for empty tensors."""
    if not isinstance(value, (bool, np.bool_)):
        try:
            return index(value)
        except TypeError:
            pass
    raise ValueError(f"checkpoint {name} must be an integer, got {value!r}")


def checked_storage_size(value):
    size = checked_integer(value, "storage size")
    if size < 0:
        raise ValueError(f"checkpoint describes a negative storage size {size}")
    return size


def expected_stride(size):
    """The stride torch gives a freshly allocated (contiguous) tensor of this size."""
    stride = [1] * len(size)
    for i in range(len(size) - 2, -1, -1):
        stride[i] = stride[i + 1] * max(size[i + 1], 1)
    return tuple(stride)


def checked_layout(storage_size, offset, size, stride):
    """Normalize one stored view and validate its entire reachable range."""
    storage_size = checked_storage_size(storage_size)
    offset = checked_integer(offset, "storage offset")
    size = tuple(checked_integer(s, "dimension") for s in size)
    stride = (expected_stride(size) if stride is None
              else tuple(checked_integer(s, "stride") for s in stride))
    if len(stride) != len(size):
        raise ValueError(
            f"checkpoint describes shape {size} with {len(stride)} strides; the two must agree")
    if any(extent < 0 for extent in size):
        raise ValueError(f"checkpoint describes a negative dimension in shape {size}")
    if any(step < 0 for step in stride):
        raise ValueError(f"checkpoint describes shape {size} with negative stride {stride}")
    if offset < 0:
        raise ValueError(f"checkpoint describes a negative storage offset {offset}")

    # Empty views never dereference storage. They can legitimately begin
    # past its end. Scalars, in contrast, address exactly one element.
    numel = prod(size)
    if numel:
        last = offset + sum((extent - 1) * step for extent, step in zip(size, stride))
        if last >= storage_size:
            raise ValueError(
                f"checkpoint storage holds {storage_size} elements, but the tensor "
                f"saved from it (shape {size}, stride {stride}, offset {offset}) "
                f"reaches element {last}; the file is truncated or does not match this loader")
    return offset, size, stride, numel
