"""Tensor repetition, chunking, and broadcast shape transforms."""

from collections.abc import Sequence

import numpy as np
from .._runtime.dispatch import backend_op

_BACKEND_REPEAT = backend_op("repeat")


def repeat(x, *shape):
    '''
    Repeats this var along the specified dimensions.

    Args:

        x (var): jittor var.

        shape (tuple): int or tuple. The number of times to repeat this var along each dimension.
\x20
    Example:

        >>> x = jt.array([1, 2, 3])

        >>> x.repeat(4, 2)
        [[ 1,  2,  3,  1,  2,  3],
        [ 1,  2,  3,  1,  2,  3],
        [ 1,  2,  3,  1,  2,  3],
        [ 1,  2,  3,  1,  2,  3]]

        >>> x.repeat(4, 2, 1).size()
        [4, 2, 3,]
    '''
    if len(shape) == 1 and isinstance(shape[0], Sequence):
        shape = shape[0]
    counts = []
    for size in shape:
        if (isinstance(size, int) or isinstance(size, np.integer)) and not isinstance(size, bool):
            count = int(size)
        elif isinstance(size, np.ndarray) and size.ndim == 0 and np.issubdtype(size.dtype, np.integer):
            count = int(size.item())
        else:
            from jittor_core import Var
            if not (isinstance(size, Var) and size.ndim == 0 and size.dtype.is_int() and not size.dtype.is_bool()):
                raise TypeError("repeat expects integer counts or scalar integer tensors")
            from .._runtime import step_capture
            # Replaying a different count would change the output shape.
            # Let the host read refuse capture if no scalar guard is available.
            value = step_capture.guarded_scalar(size) if step_capture.tracing() else None
            count = int(size.item() if value is None else value)
        if count < 0:
            raise ValueError("repeat counts must be non-negative")
        counts.append(count)
    shape = tuple(counts)
    if all(size == 1 for size in shape):
        result = x.clone()
        if len(shape) > x.ndim:
            result = result.reshape((1,) * (len(shape) - x.ndim) + tuple(x.shape))
        return result
    len_x_shape = len(x.shape)
    len_shape = len(shape)
    if hasattr(np, "integer") and len_x_shape >= 1 and max(len_x_shape, len_shape) <= 6:
        x_in = x
        if len_x_shape < len_shape:
            x_in = x.reshape((1,) * (len_shape - len_x_shape) + tuple(x.shape))
        reps = [1] * (len_x_shape - len_shape) + counts
        res = _BACKEND_REPEAT(x_in, reps)
        if res is not None:
            return res
    x_shape = list(x.shape)
    rep_shape = shape
    if len_x_shape < len_shape:
        x_shape = (len_shape - len_x_shape) * [1] + x_shape
        x = x.broadcast(x_shape)
    elif len_x_shape > len_shape:
        rep_shape = (len_x_shape - len_shape) * [1] + list(shape)

    reshape_shape = []
    broadcast_shape = []
    for x_s,r_s in zip(x_shape,rep_shape):
        if r_s != 1:
            reshape_shape.append(1)
            broadcast_shape.append(r_s)
        reshape_shape.append(x_s)
        broadcast_shape.append(1)

    x = x.reshape(reshape_shape)
    x = x.broadcast(broadcast_shape)

    tar_shape = (np.array(x_shape) * np.array(rep_shape)).tolist()

    x = x.reshape(tar_shape)
    # A copy, as torch's repeat is: the expand/reshape above is a view with a
    # zero stride on every reproduced axis, so a write through the result was
    # refused and it kept aliasing the source. `contiguous` keeps the graph
    # lazy; it only makes the produced buffer its own.
    return x.contiguous()


def chunk(x, chunks, dim=0):
    r'''
    Splits a var into a specific number of chunks. Each chunk is a view of the input var.

    Last chunk will be smaller if the var size along the given dimension dim is not divisible by chunks.

    Args:

        input (var) – the var to split.

        chunks (int) – number of chunks to return.

        dim (int) – dimension along which to split the var.

    Example:

        >>> x = jt.random((10,3,3))

        >>> res = jt.chunk(x, 2, 0)

        >>> print(res[0].shape, res[1].shape)
        [5,3,3,] [5,3,3,]
    '''
    ndim = x.ndim
    orig_dim = dim
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {orig_dim})"
        )
    l = x.shape[dim]
    res = []
    if l == 0:
        for _ in range(chunks):
            res.append(x[(slice(None,),) * dim + (slice(0, 0),)])
        return res
    if l <= chunks:
        fast_narrow = getattr(getattr(__import__("jittor"), "core", None), "_cuda_fast_narrow", None) if dim == 0 else None
        for i in range(l):
            if fast_narrow is not None:
                part = fast_narrow(x, 0, i, 1)
                if part is not None:
                    res.append(part)
                    continue
            res.append(x[(slice(None,),)*dim+(slice(i, i+1),)])
    else:
        # ceil(l/chunks) per chunk, last may be shorter -- matches torch.chunk.
        # NB: iterate by start offset, not `range(chunks-1)`; the latter left `i`
        # unbound (UnboundLocalError) for chunks==1 (e.g. single-GPU dispatch).
        if (chunks >= 3 and dim == ndim - 1 and l > 0 and (l % chunks) == 0
                and getattr(x, "placement_backend", 0) in (2, -1)):
            from jittor._runtime.dispatch import try_dispatch
            dispatched = try_dispatch("tensor.chunk_last_dim", x, chunks, dim)
            if dispatched is not None:
                return dispatched
        nums = (l-1) // chunks + 1
        fast_narrow = getattr(getattr(__import__("jittor"), "core", None), "_cuda_fast_narrow", None) if dim == 0 else None
        for start in range(0, l, nums):
            end = min(start+nums, l)
            if fast_narrow is not None:
                part = fast_narrow(x, 0, start, end - start)
                if part is not None:
                    res.append(part)
                    continue
            res.append(x[(slice(None,),)*dim+(slice(start, end),)])
    if (chunks == 2 and len(res) == 2 and dim == ndim - 1
            and l > 0 and (l & 1) == 0
            and getattr(x, "placement_backend", 0) == 2):
        res[0]._jt_chunk2_pair = (
            x,
            x.var_ptr,
            x._saved_storage_version(),
            res[0].var_ptr,
            res[1].var_ptr,
            res[1]._saved_storage_version(),
            dim,
        )
    return tuple(res)


def expand(x, *shape):
    ''' Expand and broadcast this array, -1 represents this dimension is not changed.

Example::

    a = jt.zeros((3,1))
    b = a.expand(3, 4)
    assert b.shape == (3,4)
    b = a.expand(-1, 4)
    assert b.shape == (3,4)
    b = a.expand((3, 4))
    assert b.shape == (3,4)
    b = a.expand((-1, 4))
    assert b.shape == (3,4)

    '''
    import jittor as jt
    if len(shape) == 1 and isinstance(shape[0], (tuple,list,jt.NanoVector)):
        shape = shape[0]
    shape = list(shape)
    offset = len(shape) - len(x.shape)
    for i in range(len(x.shape)):
        if shape[offset + i] == -1:
            shape[offset + i] = x.shape[i]
    result = x.broadcast(shape)
    result._set_storage_view_of(x, True)
    return result
