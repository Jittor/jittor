"""Torch numerical indexing operations."""

def take_along_dim(input, indices, dim=None):
    """Gather values after broadcasting indices outside the gather dimension."""
    from . import (
        jt,
    )
    if dim is None:
        return jt.gather(input.reshape(-1), 0, indices.reshape(-1))
    d = dim % input.ndim
    target = list(input.shape)
    target[d] = indices.shape[d]
    if list(indices.shape) != target:
        indices = jt.broadcast(indices, target)
    return jt.gather(input, d, indices)


def _masked_select_impl(input, mask, out=None):
    # Keep the compatibility boundary: ``out`` is accepted for API shape
    # compatibility but is not populated by this approximate fallback.
    from . import jt
    from jittor._core.dtypes import dtype_name as _dt_name
    if (isinstance(input, jt.Var) and isinstance(mask, jt.Var)
            and tuple(input.shape) == tuple(mask.shape)
            and _dt_name(mask.dtype) == "bool"
            and 0 <= input.numel() <= 2147483647
            and jt.flags.use_cuda and not jt.flags.amp_reg
            and not getattr(jt, "has_rocm", False) and not getattr(jt, "has_acl", False)
            and (input.placement_backend == 1 or input.placement_backend < 0)
            and (mask.placement_backend == 1 or mask.placement_backend < 0)):
        fast_ms = getattr(jt.core.ops, "fast_masked_select", None)
        if fast_ms is not None:
            return fast_ms(input, mask)
    return input[mask]


def masked_select(input, mask, out=None):
    """Return the flattened elements selected by a boolean mask."""
    from . import (
        _masked_select_impl,
    )
    return _masked_select_impl(input, mask, out=out)


def split_with_sizes(input, split_sizes, dim=0):
    """Split a tensor into chunks with the requested sizes."""
    return input.split(split_sizes, dim)


def equal(a, b):
    """Return a Python bool for Torch's same-shape, elementwise equality."""
    from . import (
        EXPECTED,
        _NestedTensor,
        jt,
        swallowed,
    )
    try:
        if isinstance(a, _NestedTensor) or isinstance(b, _NestedTensor):
            return bool(a.equal(b)) if isinstance(a, _NestedTensor) else False
        if not isinstance(a, jt.Var) or not isinstance(b, jt.Var):
            return bool(a == b)
        if tuple(a.shape) != tuple(b.shape):
            return False
        if a.numel() == 0:
            return True
        return bool((a == b).all().item())
    except EXPECTED as exc:
        swallowed("torch/installers/numerical.py equal", exc)
        return False


def tensor_split(input, indices_or_sections, dim=0):
    """Split a tensor into uneven chunks using view slices."""
    d = dim % input.ndim
    length = int(input.shape[d])

    def _slice(start, stop):
        index = [slice(None)] * input.ndim
        index[d] = slice(start, stop)
        return input[tuple(index)]

    if isinstance(indices_or_sections, int):
        n = indices_or_sections
        base, rem = divmod(length, n)
        sizes = [base + 1] * rem + [base] * (n - rem)
        result, start = [], 0
        for size in sizes:
            result.append(_slice(start, start + size))
            start += size
        return result
    points, result, previous = list(indices_or_sections), [], 0
    for point in points + [length]:
        result.append(_slice(previous, point))
        previous = point
    return result


def take(input, index):
    """Select flattened elements using Torch's ``take`` semantics."""
    from . import jt
    from jittor._core.dtypes import dtype_name as _dt_name
    if (isinstance(input, jt.Var) and isinstance(index, jt.Var)
            and input.numel() > 0 and index.numel() > 0
            and _dt_name(index.dtype) in ("int32", "int64")
            and jt.flags.use_cuda and not jt.flags.amp_reg
            and not getattr(jt, "has_rocm", False) and not getattr(jt, "has_acl", False)
            and (input.placement_backend == 1 or input.placement_backend < 0)
            and (index.placement_backend == 1 or index.placement_backend < 0)):
        fast_g = getattr(jt.core.ops, "fast_gather", None)
        if fast_g is not None:
            return fast_g(input, index, 0, 2)
    return input.reshape((-1,))[index]


def index_copy(input, dim, index, source):
    """Copy rows/slices into a clone along ``dim`` (Torch non-inplace form)."""
    from . import (
        jt,
    )
    result = input.clone()
    d = dim % result.ndim
    idx = index if isinstance(index, jt.Var) else jt.array(index)
    if d == 0:
        result[idx] = source
    else:
        slices = [slice(None)] * result.ndim
        slices[d] = idx
        result[tuple(slices)] = source
    return result


def index_copy_(input, dim, index, source):
    """Copy rows/slices in place along ``dim`` (Torch inplace form)."""
    from . import (
        jt,
    )
    if (jt.flags.no_grad
            and isinstance(input, jt.Var)
            and isinstance(source, jt.Var)
            and isinstance(index, jt.Var)
            and getattr(input, "_torch_data_owner", None) is None):
        if input._mem_ptr_now and not jt.core._state_capture_active():
            jt.graph_replay_barrier("an in-place storage update requires step capture")
        d = int(dim) % input.ndim
        idx = index if index.ndim == 1 else index.reshape((-1,))
        if not idx.is_contiguous():
            idx = idx.contiguous()
        src = source if source.is_contiguous() else source.contiguous()
        if input._try_indexed_storage_write(src, [idx], [d]):
            return input
    if jt.flags.no_grad or not (
        getattr(input, "requires_grad", False)
        or getattr(source, "requires_grad", False)
    ):
        d = dim % input.ndim
        idx = index if isinstance(index, jt.Var) else jt.array(index)
        if d == 0:
            input[idx] = source
        else:
            slices = [slice(None)] * input.ndim
            slices[d] = idx
            input[tuple(slices)] = source
        return input
    return input.copy_(index_copy(input, dim, index, source))


def index_put(input, indices, values, accumulate=False):
    """Return a clone with indexed values assigned using Torch semantics."""
    from . import (
        jt,
    )
    result = input.clone()
    idx = tuple(indices) if isinstance(indices, (tuple, list)) else (indices,)
    if not accumulate:
        result[idx if len(idx) > 1 else idx[0]] = values
        return result
    vals = values if isinstance(values, jt.Var) else jt.array(values)
    if len(idx) == 1:
        index = idx[0] if isinstance(idx[0], jt.Var) else jt.array(idx[0])
        result.assign(result.index_add(0, index.int64().reshape((-1,)), vals))
        return result
    raise NotImplementedError(
        "index_put(accumulate=True) with a partial multi-dim index")


def index_put_(input, indices, values, accumulate=False):
    """Assign indexed values in place using Torch's duplicate-safe path."""
    from . import (
        jt,
    )
    idx = tuple(indices) if isinstance(indices, (tuple, list)) else (indices,)
    if not accumulate:
        input[idx if len(idx) > 1 else idx[0]] = values
        return input
    vals = values if isinstance(values, jt.Var) else jt.array(values)
    if len(idx) == input.ndim:
        shape = input.shape
        strides = [1] * input.ndim
        for k in range(input.ndim - 2, -1, -1):
            strides[k] = strides[k + 1] * int(shape[k + 1])
        linear = None
        for k, ind in enumerate(idx):
            term = (ind if isinstance(ind, jt.Var) else jt.array(ind)).int64().reshape((-1,)) * strides[k]
            linear = term if linear is None else linear + term
        flat_values = vals.reshape((-1,))
        if int(flat_values.shape[0]) == 1 and int(linear.shape[0]) > 1:
            flat_values = flat_values.broadcast(linear.shape)
        input.assign(input.reshape((-1,)).index_add(0, linear, flat_values).reshape(shape))
        return input
    if len(idx) == 1:
        index = idx[0] if isinstance(idx[0], jt.Var) else jt.array(idx[0])
        input.assign(input.index_add(0, index.int64().reshape((-1,)), vals))
        return input
    raise NotImplementedError("index_put_(accumulate=True) with a partial multi-dim index")
