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


_F64_BITS_NEQ_HEADER = r'''#include <cstdint>
static inline bool _jt_f64_bits_neq(uint64_t a, uint64_t b) {
    const uint64_t exp_mask = 0x7ff0000000000000ULL;
    const uint64_t man_mask = 0x000fffffffffffffULL;
    const uint64_t mag_mask = 0x7fffffffffffffffULL;
    bool a_nan = ((a & exp_mask) == exp_mask) && ((a & man_mask) != 0);
    bool b_nan = ((b & exp_mask) == exp_mask) && ((b & man_mask) != 0);
    if (a_nan || b_nan) return true;
    if (((a | b) & mag_mask) == 0) return false;
    return a != b;
}
'''

_F64_BITS_NEQ_CUDA_HEADER = r'''#include <cstdint>
__device__ static inline bool _jt_f64_bits_neq(uint64_t a, uint64_t b) {
    const uint64_t exp_mask = 0x7ff0000000000000ULL;
    const uint64_t man_mask = 0x000fffffffffffffULL;
    const uint64_t mag_mask = 0x7fffffffffffffffULL;
    bool a_nan = ((a & exp_mask) == exp_mask) && ((a & man_mask) != 0);
    bool b_nan = ((b & exp_mask) == exp_mask) && ((b & man_mask) != 0);
    if (a_nan || b_nan) return true;
    if (((a | b) & mag_mask) == 0) return false;
    return a != b;
}
__global__ static void _jt_f64_keep_1d_kernel(const uint64_t* __restrict__ p, bool* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (i == 0) || _jt_f64_bits_neq(p[i], p[i - 1]);
}
__global__ static void _jt_f64_keep_rows_kernel(const uint64_t* __restrict__ p, bool* __restrict__ out, int64_t n, int64_t k) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == 0) { out[0] = true; return; }
    const uint64_t* cur = p + i * k;
    const uint64_t* prev = cur - k;
    bool diff = false;
    for (int64_t j = 0; j < k; ++j) {
        if (_jt_f64_bits_neq(cur[j], prev[j])) { diff = true; break; }
    }
    out[i] = diff;
}
'''


def _f64_keep_1d(ordered):
    """Compare adjacent float64 values by IEEE-754 bits (DTK gfx928 narrows double ops to float)."""
    n = int(ordered.shape[0])
    src = ordered.contiguous()
    return jt.code(
        (n,), "bool", [src],
        cpu_header=_F64_BITS_NEQ_HEADER,
        cpu_src=r'''
        const uint64_t* p = reinterpret_cast<const uint64_t*>(in0_p);
        int64 n = in0->shape[0];
        for (int64 i = 0; i < n; ++i)
            out0_p[i] = (i == 0) || _jt_f64_bits_neq(p[i], p[i - 1]);
        ''',
        cuda_header=_F64_BITS_NEQ_CUDA_HEADER,
        cuda_src=r'''
        int64_t n = in0->shape[0];
        if (n > 0) {
            int64_t blocks = (n + 255) / 256;
            _jt_f64_keep_1d_kernel<<<blocks, 256>>>(
                reinterpret_cast<const uint64_t*>(in0_p),
                reinterpret_cast<bool*>(out0_p), n);
        }
        ''',
    )


def _f64_keep_rows(ordered):
    """Compare adjacent float64 rows by IEEE-754 bits (DTK gfx928 narrows double ops to float)."""
    n, k = int(ordered.shape[0]), int(ordered.shape[1])
    src = ordered.contiguous()
    return jt.code(
        (n,), "bool", [src],
        cpu_header=_F64_BITS_NEQ_HEADER,
        cpu_src=r'''
        const uint64_t* p = reinterpret_cast<const uint64_t*>(in0_p);
        int64 n = in0->shape[0], k = in0->shape[1];
        for (int64 i = 0; i < n; ++i) {
            if (i == 0) { out0_p[0] = true; continue; }
            const uint64_t* cur = p + i * k;
            const uint64_t* prev = cur - k;
            bool diff = false;
            for (int64 j = 0; j < k; ++j) {
                if (_jt_f64_bits_neq(cur[j], prev[j])) { diff = true; break; }
            }
            out0_p[i] = diff;
        }
        ''',
        cuda_header=_F64_BITS_NEQ_CUDA_HEADER,
        cuda_src=r'''
        int64_t n = in0->shape[0], k = in0->shape[1];
        if (n > 0) {
            int64_t blocks = (n + 255) / 256;
            _jt_f64_keep_rows_kernel<<<blocks, 256>>>(
                reinterpret_cast<const uint64_t*>(in0_p),
                reinterpret_cast<bool*>(out0_p), n, k);
        }
        ''',
    )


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
        if dtype_name(flat.dtype) == "float64":
            keep = _f64_keep_1d(ordered)
        else:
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
        if dtype_name(rows.dtype) == "float64":
            keep = _f64_keep_1d(ordered.reshape((n,))) if k == 1 else _f64_keep_rows(ordered)
        else:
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
