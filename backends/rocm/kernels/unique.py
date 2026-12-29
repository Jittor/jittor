"""Native ROCm unique implementation composed from ROCm-native ops.

Avoids the legacy CUDA CUB/Thrust ``jt.code`` templates in
``python/jittor/ops/sorting.py`` by composing Jittor primitives that dispatch
natively on ROCm (``rocprim_argsort``, ``WhereOp``, ``rocprim_cumsum`` / axis
scan, ``scatter_``, and standard elementwise/indexing ops).
"""
import operator

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._core.var import device_scope_like
from jittor._runtime.step_capture import keep_shape_dependency

_INT32_MAX = 2147483647
_NATIVE_SORT_DTYPES = frozenset((
    "float16", "bfloat16", "float32", "float64", "int32", "int64",
))
_PROMOTE_INT32_DTYPES = frozenset((
    "bool", "int8", "uint8", "int16", "uint16",
))


def _pack_result(values, inverse, counts, return_inverse, return_counts):
    if return_inverse and return_counts:
        return values, inverse, counts
    if return_inverse:
        return values, inverse
    if return_counts:
        return values, counts
    return values


def _sort_permutation_1d(vec):
    """Return an int32 stable ascending sort permutation for a 1-D vector."""
    dt = dtype_name(vec.dtype)
    if dt in _NATIVE_SORT_DTYPES:
        perm, _ = jt.argsort(vec, dim=0, descending=False, dtype="int32", stable=True)
        return perm
    if dt in _PROMOTE_INT32_DTYPES:
        perm, _ = jt.argsort(vec.cast("int32"), dim=0, descending=False, dtype="int32", stable=True)
        return perm
    if dt == "uint32":
        perm, _ = jt.argsort(vec.cast("int64"), dim=0, descending=False, dtype="int32", stable=True)
        return perm
    if dt == "uint64":
        # Two-pass stable radix sort using nonnegative 32-bit halves in int64.
        mask32 = jt.array(0xFFFFFFFF, dtype="uint64")
        shift32 = jt.array(32, dtype="uint64")
        lo = (vec & mask32).cast("int64")
        p0, _ = jt.argsort(lo, dim=0, descending=False, dtype="int32", stable=True)
        hi = (vec >> shift32).cast("int64")[p0]
        p1, _ = jt.argsort(hi, dim=0, descending=False, dtype="int32", stable=True)
        return p0[p1]
    raise RuntimeError(f"ROCm unique does not support dtype {dt}")


def _run_lengths(positions, n):
    """Compute run lengths from sorted run-start positions without scatter-add."""
    terminal = jt.array([n], dtype="int32")
    ends = jt.concat([positions[1:], terminal], dim=0)
    return ends - positions


def _scatter_inverse(perm, keep, n):
    """Compute inverse indices for each input element/slice from sorted keep flags."""
    group = jt.cumsum(keep.int32(), dim=0).int32() - 1
    inverse = jt.zeros((n,), dtype="int32")
    jt.scatter_(inverse, 0, perm, group)
    return inverse


def _unique_flat(x, return_inverse, return_counts):
    orig_shape = tuple(int(s) for s in x.shape)
    n = int(x.numel())
    if n >= _INT32_MAX:
        raise RuntimeError(
            f"ROCm unique requires fewer than {_INT32_MAX} elements, got {n}"
        )
    with device_scope_like(x, prefer_reference=True):
        if n == 0:
            values = jt.empty((0,), dtype=x.dtype)
            inverse = jt.empty(orig_shape, dtype="int32") if return_inverse else None
            counts = jt.empty((0,), dtype="int32") if return_counts else None
            return _pack_result(values, inverse, counts, return_inverse, return_counts)
        if n == 1:
            values = x.reshape((1,)).clone()
            inverse = jt.zeros(orig_shape, dtype="int32") if return_inverse else None
            counts = jt.ones((1,), dtype="int32") if return_counts else None
            return _pack_result(values, inverse, counts, return_inverse, return_counts)

        flat = x.reshape((n,))
        perm = _sort_permutation_1d(flat)
        ordered = flat[perm]
        first = jt.index((n,), 0) == 0
        prev = ordered.reindex((n,), ["i0-1"])
        keep = first | (ordered != prev)
        positions = jt.where(keep, dtype="int32")[0]
        keep_shape_dependency(positions)
        values = ordered[positions]
        inverse = None
        if return_inverse:
            inverse = _scatter_inverse(perm, keep, n).reshape(orig_shape)
        counts = _run_lengths(positions, n) if return_counts else None
        return _pack_result(values, inverse, counts, return_inverse, return_counts)


def _unique_dim(x, dim, return_inverse, return_counts):
    ndim = len(x.shape)
    if ndim == 0:
        raise IndexError(
            f"Dimension specified as {dim} but tensor has no dimensions"
        )
    norm_dim = operator.index(dim)
    if norm_dim < 0:
        norm_dim += ndim
    if norm_dim < 0 or norm_dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-ndim}, {ndim - 1}], but got {dim})"
        )

    shape = tuple(int(s) for s in x.shape)
    n = shape[norm_dim]
    zero_count = shape.count(0)
    if n == 0:
        if zero_count > 1:
            raise RuntimeError(
                "Number of zero sized dimensions is more than one, so unique cannot be applied"
            )
        with device_scope_like(x, prefer_reference=True):
            values = jt.empty(shape, dtype=x.dtype)
            inverse = jt.empty((0,), dtype="int32") if return_inverse else None
            counts = jt.empty((0,), dtype="int32") if return_counts else None
            return _pack_result(values, inverse, counts, return_inverse, return_counts)
    if zero_count > 0:
        raise RuntimeError(
            "There are 0 sized dimensions, and they aren't selected, so unique cannot be applied"
        )
    if n >= _INT32_MAX or int(x.numel()) >= _INT32_MAX:
        raise RuntimeError(
            f"ROCm unique along dim requires fewer than {_INT32_MAX} elements"
        )

    with device_scope_like(x, prefer_reference=True):
        if n == 1:
            values = x.clone()
            inverse = jt.zeros((1,), dtype="int32") if return_inverse else None
            counts = jt.ones((1,), dtype="int32") if return_counts else None
            return _pack_result(values, inverse, counts, return_inverse, return_counts)

        if norm_dim != 0:
            axes = [norm_dim] + [i for i in range(ndim) if i != norm_dim]
            inv_axes = [0] * ndim
            for pos, ax in enumerate(axes):
                inv_axes[ax] = pos
            moved = x.permute(axes)
        else:
            inv_axes = None
            moved = x

        moved_shape = tuple(int(s) for s in moved.shape)
        k = int(moved.numel()) // n
        rows = moved.contiguous().reshape((n, k))

        if k == 1:
            perm = _sort_permutation_1d(rows.reshape((n,)))
        else:
            perm = None
            for col in range(k - 1, -1, -1):
                col_vals = rows[:, col] if perm is None else rows[:, col][perm]
                step = _sort_permutation_1d(col_vals)
                perm = step if perm is None else perm[step]

        ordered = rows[perm]
        first = jt.index((n,), 0) == 0
        if k == 1:
            flat_ord = ordered.reshape((n,))
            prev = flat_ord.reindex((n,), ["i0-1"])
            keep = first | (flat_ord != prev)
        else:
            prev = ordered.reindex((n, k), ["i0-1", "i1"])
            keep = first | jt.logical_not(jt.all(ordered == prev, 1))

        positions = jt.where(keep, dtype="int32")[0]
        keep_shape_dependency(positions)
        unique_rows = ordered[positions]
        values = unique_rows.view((-1,) + moved_shape[1:])
        if inv_axes is not None:
            values = values.permute(inv_axes)

        inverse = _scatter_inverse(perm, keep, n) if return_inverse else None
        counts = _run_lengths(positions, n) if return_counts else None
        return _pack_result(values, inverse, counts, return_inverse, return_counts)


def unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None):
    """Native ROCm implementation of ``jt.unique`` (always sorted)."""
    _ = sorted
    if dim is None:
        return _unique_flat(input, return_inverse, return_counts)
    return _unique_dim(input, dim, return_inverse, return_counts)
