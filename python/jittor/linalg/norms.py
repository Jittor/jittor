# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Haoyang Peng <2247838039@qq.com>
#     Guowei Yang <471184555@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Matrix and vector norms, ranks and condition numbers."""
import math
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
# Value reductions by name: under the Torch frontend ``Var.max(dim=)`` is
# torch's (values, indices) pair, which made ``norm(A, ord=inf)`` a tuple.
from jittor_core import ops as _native_ops


def _require_norm_input(x, op_name):
    """Validate the dtypes accepted by torch.linalg norm-family APIs."""
    name = _jittor_dtype_name(x.dtype)
    if name in ("bool", "int8", "uint8", "int16", "int32", "int64", "uint16", "uint32", "uint64"):
        raise RuntimeError(
            f"linalg.{op_name}: Expected a floating point or complex tensor as input. "
            f"Got {name.replace('int32', 'Int').replace('int64', 'Long')}"
        )



def matrix_rank(x, tol=None, hermitian=False):
    r"""
    Return the numerical rank of a (batch of) matrix.

    Equivalent to ``torch.linalg.matrix_rank`` / ``numpy.linalg.matrix_rank``:
    the rank is the number of singular values greater than ``tol``. When ``tol``
    is ``None`` the default threshold ``S.max(-1) * max(M, N) * eps`` is used
    (``eps`` is the machine epsilon of the input dtype), matching numpy/torch.

    The singular values are obtained from the existing differentiable
    :func:`svd`; the rank itself is an integer count and therefore has no
    gradient (matching numpy/torch).

    :param x (...,M,N): batch of matrices.
    :param tol (float, optional): explicit singular-value threshold.
    :param hermitian (bool): if ``True``, use the symmetric eigensolver
        (eigenvalue magnitudes) instead of the SVD; ``x`` must be square.
    :return: integer rank tensor with shape ``x.shape[:-2]``.
    """
    import jittor as jt
    from .decompositions import eigh
    if x.ndim < 2:
        raise RuntimeError("linalg.matrix_rank: The input tensor A must have at least 2 dimensions.")
    _require_norm_input(x, "matrix_rank")
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16"):
        raise RuntimeError("This function doesn't handle low precision dtypes")
    if x.shape[-2] == 0 or x.shape[-1] == 0:
        return jt.zeros(tuple(x.shape[:-2]), dtype="int64")
    if hermitian:
        if x.shape[-2] != x.shape[-1]:
            raise ValueError("matrix_rank(hermitian=True) expects square matrices")
        w, _ = eigh(x)
        s = jt.abs(w)
    else:
        # reduced svd keeps S differentiable and is shape-agnostic; the rank
        # itself is non-differentiable (an integer count), but other callers of
        # the returned S (matrix_norm/cond) rely on the gradient.
        s = _real_singular_values(x)

    smax = _native_ops.reduce_maximum(s, -1)
    # torch_compat gives max(dim=...) the torch return type (values, indices),
    # while this native linalg helper needs only the values tensor.
    if hasattr(smax, "values"):
        smax = smax.values
    if tol is None:
        import numpy as _np
        try:
            eps = float(_np.finfo(_np.dtype(_jittor_dtype_name(x.dtype))).eps)
        except Exception:
            eps = float(_np.finfo(_np.float32).eps)
        m, n = x.shape[-2], x.shape[-1]
        tol_v = smax * (max(m, n) * eps)
    else:
        tol_v = jt.array(tol).broadcast(smax.shape) if not isinstance(tol, (int, float)) \
            else smax * 0 + float(tol)
    # count singular values strictly greater than the threshold
    keep = (s > tol_v.unsqueeze(-1)).int32()
    return keep.sum(dim=-1)


def matrix_norm(x, ord='fro', dim=(-2, -1), keepdim=False):
    r"""
    Compute a matrix norm of a (batch of) matrix.

    Matches ``torch.linalg.matrix_norm`` / ``numpy.linalg.norm`` for the
    matrix-valued orders:

    - ``'fro'`` (default): Frobenius norm ``sqrt(sum(|x|**2))`` (native jittor).
    - ``'nuc'``: nuclear norm, the sum of singular values (via :func:`svd`).
    - ``2`` / ``-2``: largest / smallest singular value (via :func:`svd`).
    - ``1`` / ``-1``: max / min absolute column sum (native jittor).
    - ``inf`` / ``-inf``: max / min absolute row sum (native jittor).

    The Frobenius and the ``1/inf`` family are built from native jittor ops and
    stay differentiable on-device; the spectral (``2``/``-2``/``'nuc'``) orders
    use the existing differentiable :func:`svd`.

    :param x (...,M,N): batch of matrices.
    :param ord: matrix order, see above. Default ``'fro'``.
    :param dim (tuple[int, int]): the two dims that form each matrix.
    :param keepdim (bool): keep the reduced dims as size-1.
    :return: matrix norm with the two ``dim`` axes reduced.
    """
    import jittor as jt
    import math
    if x.ndim < 2:
        raise RuntimeError("linalg.matrix_norm: The input tensor A must have at least 2 dimensions.")
    _require_norm_input(x, "matrix_norm")
    d0, d1 = dim
    nd = len(x.shape)
    d0 = d0 % nd
    d1 = d1 % nd
    if d0 == d1:
        raise ValueError("matrix_norm: dim must reference two distinct axes")
    if x.shape[d0] == 0 or x.shape[d1] == 0:
        out_shape = tuple(size if axis not in (d0, d1) else (1 if keepdim else None)
                         for axis, size in enumerate(x.shape))
        out_shape = tuple(size for size in out_shape if size is not None)
        dtype_name = _jittor_dtype_name(x.dtype)
        out_dtype = "float64" if dtype_name in ("float64", "complex128") else "float32"
        return jt.zeros(out_shape, dtype=out_dtype)

    def _restore(res, reduced_axes):
        # re-insert size-1 axes so keepdim=True lines up with the input rank
        if not keepdim:
            return res
        out = res
        for ax in sorted(reduced_axes):
            out = out.unsqueeze(ax)
        return out

    if ord == 'fro':
        if _jittor_dtype_name(x.dtype).startswith("complex"):
            absx = jt.abs(x)
            res = jt.sqrt((absx * absx).sum(dims=[d0, d1]))
        else:
            res = jt.sqrt((x * x).sum(dims=[d0, d1]))
        return _restore(res, [d0, d1])
    if ord == 'nuc':
        # move matrix dims to the end, take sum of singular values
        s = _matrix_singular_values(x, d0, d1)
        res = s.sum(dim=-1)
        return _restore(res, [d0, d1])
    if ord in (2, -2):
        s = _matrix_singular_values(x, d0, d1)
        res = _native_ops.reduce_maximum(s, -1) if ord == 2 else _native_ops.reduce_minimum(s, -1)
        return _restore(res, [d0, d1])
    if ord in (1, -1):
        # absolute column sums (reduce the row dim d0), then max/min over cols
        col_sums = jt.abs(x).sum(dim=d0)
        # after reducing d0, the column axis d1 shifts left if d0 < d1
        col_axis = d1 - 1 if d0 < d1 else d1
        res = _native_ops.reduce_maximum(col_sums, col_axis) if ord == 1 else _native_ops.reduce_minimum(col_sums, col_axis)
        return _restore(res, [d0, d1])
    if ord in (math.inf, -math.inf, float('inf'), float('-inf')):
        # absolute row sums (reduce the column dim d1), then max/min over rows
        row_sums = jt.abs(x).sum(dim=d1)
        row_axis = d0 - 1 if d1 < d0 else d0
        if ord > 0:
            res = _native_ops.reduce_maximum(row_sums, row_axis)
        else:
            res = _native_ops.reduce_minimum(row_sums, row_axis)
        return _restore(res, [d0, d1])
    raise ValueError(f"matrix_norm: unsupported matrix order {ord!r}")


def _matrix_singular_values(x, d0, d1):
    # Bring the two matrix axes to the last two positions, run the existing
    # differentiable svd, and return the singular values (shape batch + [k]).
    nd = len(x.shape)
    others = [a for a in range(nd) if a not in (d0, d1)]
    perm = others + [d0, d1]
    xt = x.permute(perm) if perm != list(range(nd)) else x
    # reduced form -> differentiable singular values (nuc/2/-2 matrix norms)
    return _real_singular_values(xt)


def _real_singular_values(x):
    # Native complex SVD stores the real spectrum in a complex Var. Rank,
    # condition number and spectral norms all reduce over real values.
    from .decompositions import svd
    _, s, _ = svd(x, full_matrices=False)
    return s.real if _jittor_dtype_name(s.dtype).startswith("complex") else s


_JT_MOD = None
_NATIVE_VAR_CLS = None
_MT_L2_NORM = None
_EAGER_CUDA_NORM = None
_MT_NORM_DTYPES = frozenset(("float32", "float16", "bfloat16", "float64"))
_MT_WIDEN_SRC_DTYPES = frozenset(("float32", "float16", "bfloat16"))


def resolve_widen_f64_source(x):
    """Return the original lower-precision source for an unmutated FP64 widening cast, else ``x``.

    Validates destination identity (``var_ptr``), destination storage version,
    unmodified cast/detach producer ancestry, matching shape/placement/device,
    and source storage version so any mutation to either destination or source
    invalidates substitution.
    """
    if x.is_finished or x._mem_ptr_now:
        return x
    if _jittor_dtype_name(x.dtype) != "float64":
        return x
    d = getattr(x, "__dict__", None)
    widen = d.get("_jt_widen_f64_src") if d else None
    if widen is None or len(widen) != 5:
        return x
    orig, orig_saved_ver, exp_dst_ptr, exp_dst_ver, exp_dst_prod = widen
    global _JT_MOD, _NATIVE_VAR_CLS
    if _NATIVE_VAR_CLS is None:
        import jittor as jt
        _JT_MOD = jt
        _NATIVE_VAR_CLS = jt.Var
    if (x.var_ptr != exp_dst_ptr
            or x._saved_storage_version() != exp_dst_ver
            or x._producer_name() != exp_dst_prod):
        return x
    if exp_dst_prod not in ("unary", "clone"):
        return x
    if (not isinstance(orig, _NATIVE_VAR_CLS)
            or orig.shape != x.shape
            or orig.placement_backend != x.placement_backend
            or orig.device_id != x.device_id
            or orig.placement_backend == 0
            or not orig._storage_is_contiguous()
            or orig._saved_storage_version() != orig_saved_ver
            or _jittor_dtype_name(orig.dtype) not in _MT_WIDEN_SRC_DTYPES):
        return x
    cur = x
    for _ in range(4):
        pname = cur._producer_name()
        if pname == "clone":
            cur = cur._input(0)
            if cur is None:
                return x
            continue
        if pname == "unary":
            base = cur._input(0)
            if base is not None and base.var_ptr == orig.var_ptr:
                return orig
        return x
    return x


def _validate_norm_dims(dims, ndim):
    """Validate and normalize axis indices against ``[-ndim, ndim)`` with no duplicates."""
    norm_dims = []
    seen = set()
    for d in dims:
        di = int(d)
        if di < -ndim or di >= ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {di})"
            )
        if di < 0:
            di += ndim
        if di in seen:
            raise RuntimeError(f"dim {di} appears multiple times in the list of dims")
        seen.add(di)
        norm_dims.append(di)
    return norm_dims


def _expected_reduced_shape(shape, reduced_axes, keepdim):
    reduced = set(reduced_axes)
    if keepdim:
        return tuple(1 if i in reduced else int(s) for i, s in enumerate(shape))
    return tuple(int(s) for i, s in enumerate(shape) if i not in reduced)


def _try_cuda_full_vector_norm(x, ord, keepdim=False, out_shape=None):
    """Fast precompiled CUDA full-tensor L1/L2/Inf norm for non-differentiable tensors."""
    if isinstance(ord, bool) or ord not in (1, 2, math.inf):
        return None
    global _JT_MOD, _NATIVE_VAR_CLS
    jt = _JT_MOD
    if jt is None:
        import jittor as jt
        _JT_MOD = jt
        _NATIVE_VAR_CLS = jt.Var
    if not isinstance(x, _NATIVE_VAR_CLS) or not jt.flags.use_cuda:
        return None
    if x.placement_backend == 0:
        return None
    xd = x.__dict__
    if xd and xd.get("_is_meta", False):
        return None
    if not (jt.flags.no_grad or x.is_stop_grad() or not x.requires_grad):
        return None
    dt_name = _jittor_dtype_name(x.dtype)
    if dt_name not in _MT_NORM_DTYPES:
        return None
    if x.numel() <= 0 or not x._storage_is_contiguous():
        return None

    src = resolve_widen_f64_source(x) if dt_name == "float64" else x
    out_is_f64 = dt_name == "float64"
    if out_shape is None:
        target_shape = (1,) * x.ndim if (keepdim and x.ndim > 0) else ()
    else:
        target_shape = tuple(out_shape)

    global _EAGER_CUDA_NORM
    eager = _EAGER_CUDA_NORM
    if eager is None:
        eager = getattr(jt.core, "_try_cuda_eager_clip_grad_norm", False)
        _EAGER_CUDA_NORM = eager
    if eager:
        res_pair = eager([src], 0.0, -2.0 if out_is_f64 else -1.0, type(x), float(ord))
        if res_pair is not None:
            res = res_pair[0]
            if dt_name in ("float16", "bfloat16"):
                res = res.cast(dt_name)
            if target_shape:
                res = res.reshape(target_shape)
            return res

    if not x.is_finished and x.numel() == 1:
        res = _native_ops.unary(src, "abs")
        if out_is_f64 and _jittor_dtype_name(src.dtype) != "float64":
            res = res.cast("float64")
        if target_shape:
            res = res.reshape(target_shape)
        elif res.ndim > 0:
            res = res.reshape(())
        return res

    global _MT_L2_NORM
    mt = _MT_L2_NORM
    if mt is None:
        from jittor._runtime.dispatch import backend_op
        mt = backend_op("multi_tensor_l2_norm")
        _MT_L2_NORM = mt

    take_sqrt = (ord == 2)
    res = mt([src], out_is_f64, take_sqrt, float(ord))
    if res is None:
        return None
    if dt_name in ("float16", "bfloat16"):
        res = res.cast(dt_name)
    if target_shape:
        res = res.reshape(target_shape)
    return res


def _try_vector_norm(x, ord, dim, keepdim):
    """Query a vector-norm implementation, leaving unsupported calls unchanged.

    The native and Torch norm/normalize entry points share this boundary;
    their different epsilon and argument conventions remain with each owner.
    """
    if dim is None or (isinstance(dim, (tuple, list)) and not dim):
        fast = _try_cuda_full_vector_norm(x, ord, keepdim=keepdim)
        if fast is not None:
            return fast
    elif getattr(x, "ndim", 0) == 1 and (
            dim in (0, -1)
            or (isinstance(dim, (tuple, list)) and len(dim) == 1 and dim[0] in (0, -1))):
        fast = _try_cuda_full_vector_norm(x, ord, keepdim=keepdim)
        if fast is not None:
            return fast

    from jittor._runtime.dispatch import select_kernel
    from jittor.backends.cuda.kernels.math.vector_norm_cuda import vector_norm_columns_cuda  # noqa: F401

    kernel = select_kernel("linalg.vector_norm", x, ord, dim, keepdim)
    return None if kernel is None else kernel(x, ord, dim, keepdim)


_VECTOR_NORM_DTYPE_WIDTHS = {
    "float16": 16, "bfloat16": 16, "float32": 32, "float64": 64,
    "complex64": 32, "complex128": 64,
}


def _vector_norm_input_dtype(x, dtype):
    # Norms keep the input's real/complex category, and an explicit compute
    # dtype may widen but not narrow. In particular float16 and bfloat16 are
    # not interchangeable widenings despite having the same storage width.
    widths = _VECTOR_NORM_DTYPE_WIDTHS
    source = _jittor_dtype_name(x.dtype)
    if source not in widths:
        raise RuntimeError("linalg.vector_norm: Expected a floating point or complex tensor as input, got %s" % source)
    target = _jittor_dtype_name(dtype)
    if target not in widths:
        raise RuntimeError("linalg.vector_norm: dtype should be a supported floating point or complex dtype, got %s" % target)
    if source.startswith("complex") != target.startswith("complex"):
        raise RuntimeError("linalg.vector_norm: dtype should be %s for %s inputs, got %s" %
                           ("complex" if source.startswith("complex") else "real",
                            "complex" if source.startswith("complex") else "real", target))
    if widths[target] < widths[source] or (widths[target] == widths[source] and target != source):
        raise RuntimeError("linalg.vector_norm: input dtype %s should be convertible without narrowing to dtype %s" %
                           (source, target))
    return x if target == source else x.cast(target)


def vector_norm(x, ord=2, dim=None, keepdim=False, *, dtype=None):
    r"""
    Compute a vector norm, matching ``torch.linalg.vector_norm``.

    The whole tensor (``dim=None``) or the given ``dim`` axes are treated as a
    flat vector. Supported orders:

    - ``2`` (default): Euclidean norm ``sqrt(sum(|x|**2))``.
    - ``1``: sum of absolute values.
    - ``0``: number of non-zero entries.
    - any finite ``p``: ``(sum(|x|**p))**(1/p)``.
    - ``inf`` / ``-inf``: max / min absolute value.

    Built entirely from native jittor ops, so it is differentiable on-device.

    :param x: input tensor.
    :param ord: vector order, see above. Default ``2``.
    :param dim (int | tuple[int] | None): axis/axes to reduce; ``None`` flattens.
    :param keepdim (bool): keep each reduced axis as size 1, including all
        input axes when ``dim`` is ``None``.
    :param dtype: optional compute dtype applied before reduction. It must
        preserve the real or complex category and cannot narrow precision.
        Complex inputs produce a real norm.
    :return: the requested vector norm.
    """
    if dtype is not None:
        x = _vector_norm_input_dtype(x, dtype)
    _require_norm_input(x, "vector_norm")
    if isinstance(dim, int):
        dims = [dim]
    elif dim is None or (isinstance(dim, (tuple, list)) and not dim):
        fast = _try_cuda_full_vector_norm(x, ord, keepdim=keepdim)
        if fast is not None:
            return fast
        flat = x.reshape([-1])
        ax = 0
        out = _vector_norm_reduce(flat, ord, ax)
        return out.reshape((1,) * x.ndim) if (keepdim and x.ndim > 0) else out
    else:
        dims = list(dim)
    return _vector_norm_reduce(x, ord, dims, keepdim=keepdim)


def _vector_norm_reduce(x, ord, dims, keepdim=False):
    import jittor as jt
    import math
    from jittor._runtime.dispatch import backend_op
    if isinstance(x, jt.Var) and x.ndim >= 1:
        raw_dims = [dims] if isinstance(dims, int) else (list(dims) if isinstance(dims, (list, tuple)) else None)
        if raw_dims is not None and raw_dims:
            norm_dims = _validate_norm_dims(raw_dims, x.ndim)
            if len(norm_dims) == x.ndim:
                out_shape = _expected_reduced_shape(x.shape, norm_dims, keepdim)
                fast = _try_cuda_full_vector_norm(x, ord, keepdim=keepdim, out_shape=out_shape)
                if fast is not None:
                    return fast
            elif len(norm_dims) == 1:
                nd = norm_dims[0]
                if nd == x.ndim - 1 and x.shape[nd] > 0:
                    rows = x.numel() // x.shape[nd]
                    if rows == 1 and (x.shape[nd] > 65536 or ord != 2 or _jittor_dtype_name(x.dtype) == "float64"):
                        out_shape = _expected_reduced_shape(x.shape, norm_dims, keepdim)
                        fast = _try_cuda_full_vector_norm(x, ord, keepdim=keepdim, out_shape=out_shape)
                        if fast is not None:
                            return fast
                    if ord == 2 and (rows >= 16 or x.shape[nd] <= 65536):
                        res = backend_op("reduce_ext")(x, 2, 0.0, bool(keepdim))
                        if res is not None:
                            return res
    result = _try_vector_norm(x, ord, dims, keepdim)
    if result is not None:
        return result
    ax = dims
    absx = jt.abs(x)
    if ord == 2:
        res = jt.sqrt((absx * absx).sum(dims=ax) if isinstance(ax, list)
                      else (absx * absx).sum(dim=ax))
    elif ord == 1:
        res = absx.sum(dims=ax) if isinstance(ax, list) else absx.sum(dim=ax)
    elif ord == 0:
        # Count in the real norm dtype, retaining float32 for integer inputs.
        nz = (x != 0).cast(absx.dtype if absx.dtype.is_float() else "float32")
        res = nz.sum(dims=ax) if isinstance(ax, list) else nz.sum(dim=ax)
    elif ord == math.inf:
        return _native_ops.reduce_maximum(absx, ax, keepdims=keepdim)
    elif ord == -math.inf:
        return _native_ops.reduce_minimum(absx, ax, keepdims=keepdim)
    else:
        p = float(ord)
        power, inverse_power = p, 1.0 / p
        if _jittor_dtype_name(absx.dtype) == "float64":
            # A Python float passed to a native binary op first becomes a
            # float32 scalar. Casting that scalar afterwards cannot recover
            # 1/p (or a non-integral p) to the requested float64 precision.
            # Explicit-dtype array construction retains the Python value,
            # and uses the operand's actual device without reading it back.
            from jittor._core.var import device_scope_like
            with device_scope_like(absx, prefer_reference=True):
                power = jt.array(p, dtype="float64").reshape(()).stop_grad()
                inverse_power = jt.array(1.0 / p, dtype="float64").reshape(()).stop_grad()
        powed = absx ** power
        s = powed.sum(dims=ax) if isinstance(ax, list) else powed.sum(dim=ax)
        res = s ** inverse_power
    if keepdim and isinstance(ax, list):
        for a in sorted(a % len(x.shape) for a in ax):
            res = res.unsqueeze(a)
    return res


def norm(x, ord=None, dim=None, keepdim=False):
    r"""
    General ``torch.linalg.norm`` / ``numpy.linalg.norm`` dispatcher.

    Behaviour (matching torch/numpy):

    - ``dim`` is a 2-tuple, or ``dim is None`` and ``x`` is 2-D: matrix norm
      (default ``ord`` is the Frobenius norm), see :func:`matrix_norm`.
    - ``dim`` is an int, or ``dim is None`` and ``x`` is 1-D, or ``ord`` is set
      with ``dim is None``: vector norm (default ``ord`` is 2), see
      :func:`vector_norm`.
    - ``dim is None`` and ``ord is None``: the 2-norm of the flattened tensor
      (Frobenius), built from native jittor ops.

    :param x: input tensor.
    :param ord: order of the norm; meaning depends on whether a matrix or a
        vector norm is selected (see :func:`matrix_norm` / :func:`vector_norm`).
    :param dim (int | tuple | None): axis/axes defining the norm.
    :param keepdim (bool): keep reduced dims as size-1.
    :return: the requested norm.
    """
    if dim is None:
        if ord is None:
            # flatten and take the 2-norm (== Frobenius for matrices)
            return vector_norm(x, ord=2, dim=None, keepdim=keepdim)
        if len(x.shape) > 2:
            raise RuntimeError(
                "linalg.norm: If dim is not specified but ord is, the input must be 1D or 2D. "
                f"Got {len(x.shape)}D."
            )
        if len(x.shape) == 2:
            # ord given, 2-D input, dim=None -> matrix norm (torch/numpy rule)
            return matrix_norm(x, ord=ord, dim=(-2, -1), keepdim=keepdim)
        # 1-D, or higher-rank with ord set but no dim -> vector norm over the
        # flattened input (matches numpy.linalg.norm).
        return vector_norm(x, ord=ord, dim=None, keepdim=keepdim)
    if isinstance(dim, (tuple, list)) and len(dim) == 2:
        m_ord = 'fro' if ord is None else ord
        return matrix_norm(x, ord=m_ord, dim=tuple(dim), keepdim=keepdim)
    v_ord = 2 if ord is None else ord
    return vector_norm(x, ord=v_ord, dim=dim, keepdim=keepdim)


def cond(x, p=None):
    r"""
    Condition number of a (batch of) matrix, matching
    ``torch.linalg.cond`` / ``numpy.linalg.cond``.

    - ``p`` in ``{None, 2}``: ratio of largest to smallest singular value
      (via the existing differentiable :func:`svd`).
    - ``p == -2``: smallest over largest singular value.
    - ``p`` in ``{1, -1, inf, -inf}``: ``norm(x, p) * norm(inv(x), p)`` using the
      matrix-norm definitions above; ``x`` must be invertible.
    - ``p == 'fro'``: ``norm(x, 'fro') * norm(inv(x), 'fro')``.

    :param x (...,M,M): batch of square matrices (square required for all ``p``
        except the ``None/2/-2`` singular-value forms, which also accept the
        general case numpy/torch allow).
    :param p: order of the norm used for the condition number.
    :return: condition number with shape ``x.shape[:-2]``.
    """
    from .solving import inv
    import math
    if x.ndim < 2:
        raise RuntimeError("linalg.cond: The input tensor A must have at least 2 dimensions.")
    _require_norm_input(x, "cond")
    if x.shape[-2] == 0 or x.shape[-1] == 0:
        import jittor as jt
        dtype_name = _jittor_dtype_name(x.dtype)
        out_dtype = "float64" if dtype_name in ("float64", "complex128") else "float32"
        return jt.zeros(tuple(x.shape[:-2]), dtype=out_dtype)
    if p is None or p == 2 or p == -2:
        # reduced form -> differentiable singular values
        s = _real_singular_values(x)
        smax = _native_ops.reduce_maximum(s, -1)
        smin = _native_ops.reduce_minimum(s, -1)
        if p == -2:
            return smin / smax
        return smax / smin
    # p in {1, -1, inf, -inf, 'fro'} -> norm(x, p) * norm(inv(x), p)
    if x.shape[-2] != x.shape[-1]:
        raise ValueError("cond(p={!r}) expects square matrices".format(p))
    xi = inv(x)
    return matrix_norm(x, ord=p, dim=(-2, -1)) * matrix_norm(xi, ord=p, dim=(-2, -1))
