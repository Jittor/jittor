"""ACL tensor adapters selected by the shared runtime dispatch table."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from collections.abc import Iterable
from numbers import Integral
from typing import Union
import numpy as np
import jittor as jt
from .ops.multinomial_op import multinomial_acl
from .ops.clamp_op import ClampACL
from .ops.triu_op import (
    TriuACL,
    TrilACL,
    DiagACL,
    CumminACL,
    CummaxACL,
    histc_acl_call,
    Atan2ACL,
)
from ._soc import _lazy_op
from .ops.flip_op import FlipACL
from .ops.concat_op import ConcatACL, SplitWithSizeACL
from .ops.gather_scatter_op import (
    GatherACL, IndexAddACL, ScatterACL,
    ScatterReduceExtremumACL, scatter_reduce_extremum_forward,
)
from .ops.embedding_op import EmbeddingACL
from .ops.truth_reduce_op import truth_reduce
from .ops.cumsum_op import CumsumACL
from .ops.index_op import IndexACL
from .ops.arg_reduce_op import ArgReduceACL
from .ops.where_op import WhereACL, NonzeroACL, where_acl_select
from .ops.floor_op import FloorIntACL
from .ops.getitem_op import ConstantPadNdACL, GetItemACL, basic_slice_acl, high_rank_slice_acl, single_axis_gather_acl
from .ops.setitem_op import SetItemACL
from .ops.roll_op import RollACL
from .ops.topk_op import TopkACL
from ._soc import acl_float_ok, kernel_available, soc_name, supports_bfloat16


def topk_supported(input, k, dim=-1, largest=True, sorted=True):
    soc = soc_name()
    is_310p = soc.startswith("Ascend310P")
    is_910b = soc.startswith("Ascend910B")
    if not ((bool(jt.flags.no_grad) or input.is_stop_grad()) and (is_310p or is_910b)):
        return False
    allowed_dts = ("float16", "bfloat16", "float32") if is_910b else ("float16", "float32")
    return (input.ndim == 2 and all(int(size) > 0 for size in input.shape)
            and dim in (-1, 1) and largest is True and sorted is True
            and isinstance(k, Integral) and not isinstance(k, bool)
            and 0 < k <= input.shape[-1]
            and _jittor_dtype_name(input.dtype) in allowed_dts
            and input._storage_is_contiguous())


def topk_acl(input, k, dim=-1, largest=True, sorted=True):
    return TopkACL()(input, k)


def _clamp_acl(input, min_value, max_value):
    if (
        isinstance(input, jt.Var)
        and isinstance(min_value, jt.Var)
        and isinstance(max_value, jt.Var)
        and (_jittor_dtype_name(input.dtype) in ("float32", "float16", "bfloat16"))
        and (_jittor_dtype_name(min_value.dtype) == _jittor_dtype_name(input.dtype))
        and (_jittor_dtype_name(max_value.dtype) == _jittor_dtype_name(input.dtype))
        and (min_value.numel() == 1)
        and (max_value.numel() == 1)
        and min_value.is_stop_grad()
        and max_value.is_stop_grad()
    ):
        return ClampACL()(input, min_value, max_value)
    return None


_ACL_FLOAT_AND_INT_DTYPES = (
    "float16", "bfloat16", "float32", "int8", "int16", "int32", "int64", "uint8",
)


def _dt_in(var, allowed):
    return _jittor_dtype_name(var.dtype) in allowed


def triu_acl(x, diagonal=0):
    fast = getattr(TriuACL, "_acl_fast_emit", None)
    if fast is not None and (getattr(jt.flags, "no_grad", 0) or x.is_stop_grad()):
        return fast(x, diagonal)
    return TriuACL()(x, diagonal)


def tril_acl(input, diagonal=0):
    if input.ndim >= 2 and _dt_in(input, _ACL_FLOAT_AND_INT_DTYPES):
        fast = getattr(TrilACL, "_acl_fast_emit", None)
        if fast is not None and (getattr(jt.flags, "no_grad", 0) or input.is_stop_grad()):
            return fast(input, diagonal)
        return TrilACL.apply(input, diagonal)
    return None


def diag_acl(x, diagonal=0):
    if x.ndim in (1, 2) and x.numel() > 0 and _dt_in(x, _ACL_FLOAT_AND_INT_DTYPES):
        fast = getattr(DiagACL, "_acl_fast_emit", None)
        if fast is not None and (getattr(jt.flags, "no_grad", 0) or x.is_stop_grad()):
            return fast(x, diagonal)
        return DiagACL.apply(x, diagonal)
    return None


def cummin_acl(x, dim):
    if x.ndim >= 1 and x.numel() > 0 and _dt_in(x, _ACL_FLOAT_AND_INT_DTYPES):
        return CumminACL.apply(x, dim)
    return None


def cummax_acl(x, dim):
    if x.ndim >= 1 and x.numel() > 0 and _dt_in(x, _ACL_FLOAT_AND_INT_DTYPES):
        return CummaxACL.apply(x, dim)
    return None


_SCAN_OP_SUM = 0
_SCAN_OP_PROD = 1


def _normalize_acl_dim(dim, ndim):
    d = int(dim)
    if d < 0:
        d += ndim
    return d if 0 <= d < ndim else None


def _scan_acl(x, dim, op_code):
    d = _normalize_acl_dim(dim, x.ndim)
    if d is None:
        return None
    if op_code == _SCAN_OP_SUM and 1 <= x.ndim <= 8 and x.numel() > 0 and _dt_in(x, ("complex64",)):
        # Mirror acl_dispatch_scan when the direct binding is unavailable.
        original = list(x.shape)
        dense = x.clone() if x._storage_offset() else _contiguous_if_needed(x)
        if x.ndim == 8:
            inner = 1
            for n in original[d + 1:]:
                inner *= n
            dense = dense.reshape([-1, original[d], inner])
            d = 1
        lanes = jt.reinterpret_view(dense, list(dense.shape) + [2], "float32")
        sums = jt.core.ops.scan(lanes, d, op_code, False, False)
        result = jt.reinterpret_view(sums, list(dense.shape), "complex64")
        return result.reshape(original) if x.ndim == 8 else result
    if 1 <= x.ndim <= 8 and x.numel() > 0 and _dt_in(x, _ACL_FLOAT_AND_INT_DTYPES):
        return jt.core.ops.scan(x, d, op_code, False, False)
    return None


def cumprod_acl(x, dim=-1):
    return _scan_acl(x, dim, _SCAN_OP_PROD)


def trace_acl(x):
    """ACL 2-D matrix trace without CPU fallback on forward or backward."""
    if not (x.ndim == 2 and x.numel() > 0 and _dt_in(x, _ACL_FLOAT_AND_INT_DTYPES)):
        return None
    if getattr(jt.flags, "no_grad", 0) or x.is_stop_grad():
        return jt.diagonal(x, 0, 0, 1).sum()
    return jt.diag(x).sum()


def histc_acl(x, bins, min_val, max_val):
    if not _dt_in(x, _ACL_FLOAT_AND_INT_DTYPES):
        return None
    if x.numel() == 0:
        # The ACL histogram kernel rejects empty tensors. Match its output
        # dtype and placement without constructing a reindex reduction.
        from jittor._core.var import device_scope_like

        with device_scope_like(x, prefer_reference=True):
            return jt.zeros((bins,), dtype=x.dtype)
    return histc_acl_call(x, bins, min_val, max_val)


def atan2_acl(y, x):
    if (isinstance(y, jt.Var) and isinstance(x, jt.Var)
            and y.numel() > 0 and x.numel() > 0
            and _dt_in(y, ("float16", "bfloat16", "float32"))
            and _jittor_dtype_name(y.dtype) == _jittor_dtype_name(x.dtype)):
        return Atan2ACL.apply(y, x)
    return None


def spatial_pad_acl(x, padding, mode):
    if any(w < 0 for w in padding):
        return None
    if mode not in ("reflect", "replicate", "circular"):
        return None
    dims = len(padding) // 2
    if mode in ("reflect", "replicate"):
        if dims not in (1, 2, 3):
            return None
        if dims == 1 and x.ndim not in (2, 3):
            return None
        if dims == 2 and x.ndim not in (3, 4):
            return None
        if dims == 3 and x.ndim not in (4, 5):
            return None
    else:
        if dims not in (2, 3):
            return None
        if dims == 2 and x.ndim not in (3, 4):
            return None
        if dims == 3 and x.ndim not in (4, 5):
            return None
    for i in range(dims):
        sz = int(x.shape[x.ndim - 1 - i])
        pl, pr = int(padding[2 * i]), int(padding[2 * i + 1])
        if sz <= 0:
            return None
        if mode in ("reflect", "circular") and (pl >= sz or pr >= sz):
            return None
    dt = _jittor_dtype_name(x.dtype)
    if dt not in _ACL_FLOAT_AND_INT_DTYPES:
        return None
    if dt == "bfloat16" and mode in ("replicate", "circular"):
        return _lazy_op('pad_op', 'SpatialPadACL').apply(x.cast("float32"), padding, mode).cast("bfloat16")
    return _lazy_op('pad_op', 'SpatialPadACL').apply(x, padding, mode)


def argsort_indices_acl(x, dim, descending):
    if x.ndim >= 1 and x.numel() > 0 and _dt_in(x, _ACL_FLOAT_AND_INT_DTYPES):
        if _dt_in(x, ("bfloat16",)) and soc_name().startswith("Ascend310P"):
            return None
        return _lazy_op('sort_op', 'argsort_acl_call')(x, dim, descending)
    return None


def kthvalue_acl(x, k, dim, keepdim):
    if x.ndim >= 1 and x.numel() > 0 and _dt_in(x, ("float16", "bfloat16", "float32", "int32")):
        return _lazy_op('sort_op', 'KthvalueACL').apply(x, k, dim, keepdim)
    return None


def median_acl(x, dim=None, keepdim=False):
    if x.ndim >= 1 and x.numel() > 0 and _dt_in(x, _ACL_FLOAT_AND_INT_DTYPES):
        if dim is None:
            return _lazy_op('sort_op', 'median_full_acl_call')(x)
        return _lazy_op('sort_op', 'MedianDimACL').apply(x, dim, keepdim)
    return None


def searchsorted_acl(sorted_seq, values, right, out_int32):
    if (isinstance(sorted_seq, jt.Var) and isinstance(values, jt.Var)
            and 1 <= sorted_seq.ndim <= 8 and 1 <= values.ndim <= 8
            and (not _dt_in(sorted_seq, ("bfloat16",)) or supports_bfloat16())
            and sorted_seq.numel() > 0 and values.numel() > 0
            and _dt_in(sorted_seq, _ACL_FLOAT_AND_INT_DTYPES)
            and _jittor_dtype_name(sorted_seq.dtype) == _jittor_dtype_name(values.dtype)):
        return _lazy_op('sort_op', 'searchsorted_acl_call')(sorted_seq, values, right, out_int32)
    return None


def unique_acl(x, sorted=True, return_inverse=False, return_counts=False, dim=None):
    if (dim is None and 0 < x.numel() <= 2147483647
            and _dt_in(x, _ACL_FLOAT_AND_INT_DTYPES + ("bool",))):
        return _lazy_op('sort_op', 'unique2_acl_call')(x, sorted=sorted, return_inverse=return_inverse, return_counts=return_counts)
    return None


_ACL_PAYLOAD_DTYPES = _ACL_FLOAT_AND_INT_DTYPES + ("bool", "complex64")


def _acl_payload_supported(x):
    return (isinstance(x, jt.Var) and x.ndim <= 8
            and _dt_in(x, _ACL_PAYLOAD_DTYPES)
            and (not _dt_in(x, ("bfloat16",)) or supports_bfloat16()))


def flip_acl(x, dim):
    if not _acl_payload_supported(x):
        return None
    dims = dim if isinstance(dim, (tuple, list)) else (dim,)
    if any(not isinstance(axis, Integral) for axis in dims):
        return None
    axes = [_normalize_acl_dim(axis, x.ndim) for axis in dims]
    if None in axes or len(set(axes)) != len(axes):
        return None
    if not axes or x.numel() == 0:
        return x.clone()
    return FlipACL()(x, axes)


def concat(x, dim=0):
    return ConcatACL()(x, dim)


_ORIG_CONCAT = concat


def constant_pad_acl(x, amounts, value):
    if not all((isinstance(width, (int, np.integer)) for width in amounts)) or any(
        (int(width) < 0 for width in amounts)
    ):
        return None
    fill_value = float(value)
    dtype_name = _jittor_dtype_name(x.dtype)
    if (
        len(amounts) > 0
        and len(amounts) % 2 == 0
        and len(amounts) <= 2 * x.ndim
        and x.ndim <= 8
        and int(x.numel()) > 0
        and np.isfinite(fill_value)
        and dtype_name in ("float16", "bfloat16", "float32", "int32", "int64", "uint8", "bool")
        and kernel_available("ConstantPadNd")
    ):
        if not any(int(w) != 0 for w in amounts):
            return x
        return ConstantPadNdACL()(x, amounts, fill_value)
    result = x
    for pair_index in range(len(amounts) // 2):
        before = int(amounts[2 * pair_index])
        after = int(amounts[2 * pair_index + 1])
        if before == 0 and after == 0:
            continue
        axis = result.ndim - pair_index - 1
        parts = []
        fill_shape = list(result.shape)
        if before:
            fill_shape[axis] = before
            parts.append(jt.full(fill_shape, fill_value, dtype=result.dtype))
        parts.append(result)
        if after:
            fill_shape[axis] = after
            parts.append(jt.full(fill_shape, fill_value, dtype=result.dtype))
        result = concat(parts, axis)
    return result


def _acl_index_axis(input, dim, index):
    if not (_acl_payload_supported(input) and isinstance(index, jt.Var)
            and isinstance(dim, Integral) and index.ndim == input.ndim
            and _dt_in(index, _SCATTER_INDEX_DTYPES)):
        return None
    axis = _normalize_acl_dim(dim, input.ndim)
    if axis is None or any(int(n) < 0 or (i != axis and n > input.shape[i])
                           for i, n in enumerate(index.shape)):
        return None
    if input.shape[axis] <= 0 and index.numel():
        return None
    return axis


def gather_acl(input, dim, index):
    dim = _acl_index_axis(input, dim, index)
    if dim is None:
        return None
    if getattr(jt.flags, "no_grad", 0) or input.is_stop_grad():
        return GatherACL._fast_infer(input, dim, index)
    return GatherACL()(input, dim, index)


def embedding_acl(
    input,
    weight,
    padding_idx=None,
    max_norm=None,
    norm_type=2.0,
    scale_grad_by_freq=False,
    sparse=False,
):
    del norm_type
    if (
        not isinstance(input, jt.Var)
        or not isinstance(weight, jt.Var)
        or input.ndim < 1
        or (weight.ndim != 2)
        or (_jittor_dtype_name(input.dtype) not in ("int32", "int64"))
        or (_jittor_dtype_name(weight.dtype) not in ("float32", "bfloat16"))
        or (max_norm is not None)
        or sparse
        or (not isinstance(scale_grad_by_freq, (bool, np.bool_)))
        or bool(scale_grad_by_freq)
    ):
        return None
    try:
        num_embeddings = int(weight.shape[0])
    except (TypeError, ValueError):
        return None
    if padding_idx is not None:
        if not isinstance(padding_idx, (int, np.integer)):
            return None
        padding_idx = int(padding_idx)
        if padding_idx < 0:
            return None
        if padding_idx >= num_embeddings:
            return None
    if num_embeddings == 0 and input.numel():
        raise IndexError("embedding index out of range for empty weight")
    fast = getattr(EmbeddingACL, "_acl_fast_emit", None)
    if fast is not None and (getattr(jt.flags, "no_grad", 0) or weight.is_stop_grad()):
        return fast(input, weight)
    if fast is not None and input._storage_is_contiguous() and weight._storage_is_contiguous():
        from .ops.embedding_op import embedding_training_acl
        result = embedding_training_acl(input, weight, padding_idx)
        if result is not None:
            return result
    return EmbeddingACL(padding_idx, scale_grad_by_freq)(input, weight)


def _truth_reduce_keepdims(input, dim, reduce_all, keepdims):
    result = truth_reduce(input, dim, reduce_all=reduce_all)
    if not keepdims:
        return result
    dims = {axis % input.ndim for axis in range(input.ndim)} if dim is None or (
        isinstance(dim, (list, tuple)) and not dim
    ) else {axis % input.ndim for axis in ([dim] if isinstance(dim, int) else dim)}
    return result.reshape([1 if axis in dims else size for axis, size in enumerate(input.shape)])


def any_acl(input, dim=None, keepdims=False):
    return _truth_reduce_keepdims(input, dim, False, keepdims)


def all_acl(input, dim=(), keepdims=False):
    return _truth_reduce_keepdims(input, dim, True, keepdims)


def multinomial_single_draw_acl(weights, num_samples=1, replacement=False):
    """``jt.multinomial`` on ACL for the one draw CANN serves, or None.

    Registered as ``random.multinomial``: a None answer leaves the call to the
    portable sampler, as any other draw goes.
    """
    if num_samples != 1 or replacement or weights.ndim not in (1, 2):
        return None
    return multinomial_acl(weights, num_samples, replacement)


def cumsum_acl(input, dim=-1):
    if not _acl_payload_supported(input) or not isinstance(dim, Integral):
        return None
    if input.ndim == 0:
        return input.clone() if int(dim) in (0, -1) else None
    d = _normalize_acl_dim(dim, input.ndim)
    if d is None:
        return None
    if input.numel() == 0:
        return input.clone()
    if _dt_in(input, ("bool",)):
        raise NotImplementedError("cumsum is not implemented for Bool on ACL")
    out = _scan_acl(input, d, _SCAN_OP_SUM)
    if out is not None or _dt_in(input, ("complex64",)):
        return out
    return CumsumACL()(input, d)


def index_acl(inshape: Union[jt.Var, list], dim=None, dtype="int32"):
    if isinstance(inshape, jt.Var):
        inshape = inshape.shape
    return IndexACL()(inshape, dim, dtype)


_ORIG_SCATTER_ACL = (
    ScatterACL
    if isinstance(ScatterACL, type)
    and getattr(ScatterACL, "__module__", "").endswith(".gather_scatter_op")
    else None
)
_SCATTER_FAST_INFER = getattr(_ORIG_SCATTER_ACL, "_fast_infer", None)


_INDEX_ADD_ACL_DTYPES = ("float32", "float16", "bfloat16", "int32", "int64")
_SCATTER_INDEX_DTYPES = ("int32", "int64")


def _contiguous_if_needed(var):
    return var if var._storage_is_contiguous() else var.contiguous()


def _acl_index_add_dtype_ok(dtype_name):
    if dtype_name == "bfloat16":
        return supports_bfloat16()
    return dtype_name in _INDEX_ADD_ACL_DTYPES


def _extract_broadcast_1d_index(index, dim):
    """Return a 1-D index Var along ``dim`` iff ``index`` is broadcast-constant on every other axis."""
    ndim = index.ndim
    if ndim <= 0:
        return None
    dim = int(dim)
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        return None
    dim_len = int(index.shape[dim])
    if all(int(index.shape[a]) == 1 for a in range(ndim) if a != dim):
        return index.reshape((dim_len,))

    # Broadcast view (finished stride-0 view OR pending broadcast_to with
    # expand_is_view=True whose storage strides are already populated by
    # BroadcastToOp::infer_shape). Verify stride == 0 on every non-`dim` axis
    # with extent > 1 so explicit-dims broadcasts such as
    # `jt.broadcast(idx1d, (N, N), dims=[1])` are never misrouted for `dim=1`.
    if not index._storage_is_contiguous():
        strides = index._storage_strides()
        if (len(strides) == ndim
                and all(int(strides[a]) == 0 for a in range(ndim)
                        if a != dim and int(index.shape[a]) > 1)):
            if not index.is_finished and index._producer_name() == "broadcast_to":
                ins = index._inputs()
                if ins and isinstance(ins[0], jt.Var):
                    base = ins[0]
                    if (base.ndim == ndim
                            and int(base.shape[dim]) == dim_len
                            and all(int(base.shape[a]) == 1 for a in range(ndim) if a != dim)):
                        return base.reshape((dim_len,))
                    if base.ndim == 1 and int(base.shape[0]) == dim_len:
                        return base
            sel = [0] * ndim
            sel[dim] = slice(None)
            return index[tuple(sel)]

    # Pending non-view lazy broadcast_to (e.g. 1-element source or dynamic shape
    # without view strides). Only accept when every non-`dim` axis of the source
    # is statically 1 (same rank) or the source is a 1-element constant; never
    # infer axis alignment for a multi-element 1-D source without verified
    # strides because `jt.broadcast(x, shape, dims=[...])` can map axis 0 onto
    # an arbitrary output axis.
    cur = index
    for _ in range(2):
        if cur.is_finished or cur._producer_name() != "broadcast_to":
            break
        ins = cur._inputs()
        if not ins:
            break
        base = ins[0]
        if not isinstance(base, jt.Var):
            break
        if base.ndim == 1 and int(base.shape[0]) == 1 and dim_len == 1:
            return base
        if (base.ndim == ndim
                and int(base.shape[dim]) == dim_len
                and all(int(base.shape[a]) == 1 for a in range(ndim) if a != dim)):
            return base.reshape((dim_len,))
        if base.ndim != ndim:
            break
        cur = base
    return None


def index_add_acl(x, dim, index, source, alpha=1):
    if not (isinstance(x, jt.Var) and isinstance(index, jt.Var) and isinstance(source, jt.Var)):
        return None
    if index.ndim != 1 or source.ndim != x.ndim:
        return None
    x_dt = _jittor_dtype_name(x.dtype)
    if x_dt != _jittor_dtype_name(source.dtype):
        return None
    if x_dt == "complex64":
        if alpha != 1 or x.ndim > 7:
            return None
    elif not _acl_index_add_dtype_ok(x_dt):
        return None
    idx_dt = _jittor_dtype_name(index.dtype)
    if idx_dt not in _SCATTER_INDEX_DTYPES:
        return None
    dim = int(dim)
    if dim < 0:
        dim += x.ndim
    if dim < 0 or dim >= x.ndim:
        return None
    if (int(source.shape[dim]) != int(index.shape[0])
            or any(int(source.shape[a]) != int(x.shape[a]) for a in range(x.ndim) if a != dim)):
        return None
    if int(index.shape[0]) == 0 or int(x.numel()) == 0:
        return x.clone()
    if alpha == 1:
        src = source
    else:
        src = source * alpha
        if _jittor_dtype_name(src.dtype) != x_dt:
            if x_dt in ("float16", "bfloat16"):
                src = src.cast(x.dtype)
            else:
                return None
    x_c = _contiguous_if_needed(x)
    idx_c = _contiguous_if_needed(index)
    src_c = _contiguous_if_needed(src)
    if getattr(jt.flags, "no_grad", 0):
        return IndexAddACL._emit(x_c, dim, idx_c, src_c)
    return IndexAddACL()(x_c, dim, idx_c, src_c)


def scatter_acl(input, dim, index, src, reduce="void"):
    dim = _acl_index_axis(input, dim, index)
    if dim is None or reduce not in ("void", "add", "mul"):
        return None
    if _dt_in(input, ("complex64",)) and reduce == "mul":
        return None
    if isinstance(src, jt.Var):
        if _jittor_dtype_name(src.dtype) != _jittor_dtype_name(input.dtype):
            return None
        if tuple(src.shape) != tuple(index.shape):
            if src.numel() == 1:
                src = src.reshape(()).broadcast(index.shape)
            elif src.ndim == index.ndim and all(a >= b for a, b in zip(src.shape, index.shape)):
                src = src[tuple(slice(0, int(s)) for s in index.shape)]
            else:
                return None
    else:
        if not isinstance(src, (int, float, complex, np.number)):
            return None
        from jittor._core.var import device_scope_like
        with device_scope_like(input, prefer_reference=True):
            src = jt.full(index.shape, src, input.dtype).stop_grad()
    if index.numel() == 0:
        return input.clone()
    inference = jt.flags.no_grad or (input.is_stop_grad() and src.is_stop_grad())
    if not inference and (reduce == "mul" or (reduce == "void" and _dt_in(input, ("complex64",)))):
        return None
    if (inference and reduce == "add"
            and all(int(index.shape[a]) == int(input.shape[a])
                    for a in range(input.ndim) if a != dim)):
        idx1d = _extract_broadcast_1d_index(index, dim)
        if idx1d is not None:
            fast = index_add_acl(input, dim, idx1d, src, 1)
            if fast is not None:
                return fast
    if (
        inference
        and ScatterACL is _ORIG_SCATTER_ACL
        and _SCATTER_FAST_INFER is not None
    ):
        return _SCATTER_FAST_INFER(input, dim, index, src, reduce)
    return ScatterACL()(input, dim, index, src, reduce)


def scatter_reduce_acl(x, dim, index, src, reduce, include_self=True):
    """On-device ACL scatter_reduce (sum/mean/prod/amax/amin) with zero CPU fallback."""
    if not (isinstance(x, jt.Var) and isinstance(index, jt.Var) and isinstance(src, jt.Var)):
        return None
    x_dt = _jittor_dtype_name(x.dtype)
    if x_dt != _jittor_dtype_name(src.dtype) or not _acl_index_add_dtype_ok(x_dt):
        return None
    if _jittor_dtype_name(index.dtype) not in _SCATTER_INDEX_DTYPES:
        return None
    if int(x.numel()) == 0 or int(index.numel()) == 0:
        return x.clone()

    dim = int(dim)
    if dim < 0:
        dim += x.ndim
    if dim < 0 or dim >= x.ndim:
        return None
    is_int = x_dt in ("int32", "int64")
    is_float = x_dt in ("float16", "bfloat16", "float32")

    if reduce in ("sum", "add"):
        if include_self:
            return scatter_acl(x, dim, index, src, "add")
        contrib = scatter_acl(jt.zeros(x.shape, x.dtype), dim, index, src, "add")
        hit = scatter_acl(
            jt.zeros(x.shape, "float32"), dim, index, jt.ones(index.shape, "float32"), "add"
        ) > 0
        return jt.ternary(hit, contrib, x)

    if reduce == "mean":
        cnt_dt = x.dtype if is_int else "float32"
        count = scatter_acl(jt.zeros(x.shape, cnt_dt), dim, index, jt.ones(index.shape, cnt_dt), "add")
        s = scatter_acl(jt.zeros(x.shape, x.dtype), dim, index, src, "add")
        ones_x = jt.ones(x.shape, cnt_dt)
        if include_self:
            denom = count + ones_x
            if is_int:
                return jt.floor_divide(x + s, denom).cast(x.dtype)
            return ((x.float32() + s.float32()) / denom).cast(x.dtype) if x_dt != "float32" else (x + s) / denom
        hit = count > 0
        safe_count = count.maximum(ones_x)
        if is_int:
            return jt.ternary(hit, jt.floor_divide(s, safe_count).cast(x.dtype), x)
        avg = (s.float32() / safe_count).cast(x.dtype) if x_dt != "float32" else s / safe_count
        return jt.ternary(hit, avg, x)

    if reduce in ("prod", "multiply"):
        if not getattr(jt.flags, "no_grad", 0):
            return None
        if include_self:
            return scatter_acl(x, dim, index, src, "mul")
        contrib = scatter_acl(jt.ones(x.shape, x.dtype), dim, index, src, "mul")
        hit = scatter_acl(
            jt.zeros(x.shape, "float32"), dim, index, jt.ones(index.shape, "float32"), "add"
        ) > 0
        return jt.ternary(hit, contrib, x)

    if reduce in ("amax", "max", "maximum", "amin", "min", "minimum"):
        is_max = reduce in ("amax", "max", "maximum")
        if (is_float and not getattr(jt.flags, "no_grad", 0)
                and (not x.is_stop_grad() or not src.is_stop_grad())):
            return ScatterReduceExtremumACL()(x, src, dim, index, include_self, is_max)
        return scatter_reduce_extremum_forward(x, dim, index, src, include_self, is_max)

    return None


def arg_reduce_acl(input, op, dim, keepdims=False):
    dtype = _jittor_dtype_name(input.dtype)
    if dtype == "float16" and soc_name().startswith("Ascend310P"):
        # CANN half extrema kernels can return values and indices from different
        # rows. Use exact FP32 comparisons for both extrema on this SoC.
        # Gather the original half values instead of narrowing the SDK result:
        # the device Cast kernel saturates infinities when narrowing to half.
        indices, _ = ArgReduceACL(jt.ops.arg_reduce)(input.float32(), op, dim, keepdims)
        gather_shape = list(input.shape)
        gather_shape[dim] = 1
        gather_indices = indices.reshape(gather_shape)
        values = jt.gather(input, dim, gather_indices)
        return indices, values.reshape(indices.shape)
    if dtype == "int32":
        # aclnnMaxDim/MinDim on Ascend A2 does not accept int32 values.
        # int64 preserves every int32 value exactly across the reduction.
        indices, values = ArgReduceACL(jt.ops.arg_reduce)(input.cast("int64"), op, dim, keepdims)
        return indices, values.cast("int32")
    if dtype == "bfloat16":
        if soc_name().startswith("Ascend310P"):
            return None
        res = ArgReduceACL(jt.ops.arg_reduce)(input, op, dim, keepdims)
        return tuple(res) if isinstance(res, list) else res
    if dtype not in ("float16", "float32", "int64"):
        return None
    res = ArgReduceACL(jt.ops.arg_reduce)(input, op, dim, keepdims)
    return tuple(res) if isinstance(res, list) else res


def where_acl(condition, x=None, y=None):
    if y is not None:
        if not _acl_payload_supported(condition) or any(
                isinstance(v, jt.Var) and not _acl_payload_supported(v) for v in (x, y)):
            return None
        return where_acl_select(condition, x, y)
    return WhereACL()(condition, x, y)


def nonzero_acl(x):
    return NonzeroACL()(x)


def floor_int_acl(x):
    return FloorIntACL()(x)


#: The numpy integer scalar types that reach an index, resolved once. Asking
#: `hasattr(np, "int128")` per call goes through numpy's module `__getattr__`
#: and raises -- twice an index, 5710 times a Qwen3 decode step -- to learn
#: something that is fixed for the process.
_NUMPY_INTS = tuple(
    getattr(np, name) for name in
    ("int8", "int16", "int32", "int64", "int128", "int256")
    if hasattr(np, name))


def _static_basic_view_index(index):
    """Indices the native storage view can resolve without tensor values."""
    items = index if isinstance(index, tuple) else (index,)
    for item in items:
        if item is None or item is Ellipsis or type(item) is int:
            continue
        if not isinstance(item, slice):
            return False
        if any(part is not None and type(part) is not int
               for part in (item.start, item.stop, item.step)):
            return False
        if item.step is not None and item.step <= 0:
            return False
    return True


def _partition_view(x, index):
    """Keep single-axis training slices visible to core partition backward."""
    if not isinstance(index, tuple) or not 1 < x.ndim <= 8 or len(index) > x.ndim:
        return False
    selected = False
    for axis, item in enumerate(index):
        if type(item) is slice:
            if item.step is not None and (type(item.step) is not int or item.step != 1):
                return False
            if item.start is None and item.stop is None:
                continue
            # split/chunk use aligned bounds. Classify the actual interval
            # after clipping, leaving empty selections to basic slicing.
            if type(item.start) is not int or type(item.stop) is not int:
                return False
            extent = int(x.shape[axis])
            if extent <= 0:
                return False
            start, stop, _ = item.indices(extent)
            width = stop - start
            if width <= 0 or start % width or extent % width:
                return False
        elif type(item) is not int:
            return False
        if selected:
            return False
        selected = True
    return selected and _jittor_dtype_name(x.dtype) in ("float16", "bfloat16", "float32")


def _has_symbolic_slice(slices):
    return isinstance(slices, str) or (
        isinstance(slices, tuple) and any(isinstance(item, str) for item in slices)
    )


def getitem_acl(x, slices, return_x=None):
    if return_x is not None or _has_symbolic_slice(slices):
        return None
    if (jt.flags.no_grad or x.is_stop_grad()) and _static_basic_view_index(slices):
        # GetitemOp already carries positive strides and the storage offset.
        # The public indexing owner records writeback to the base afterwards.
        return jt.core.ops.getitem(x, slices)
    if _partition_view(x, slices):
        # SliceV2's per-output padding hides sibling slices from autograd.
        # Native views retain offsets/strides, including for x[:, :, i].
        return jt.core.ops.getitem(x, slices)
    selected = single_axis_gather_acl(x, slices)
    if selected is not None:
        return selected
    # A tuple of plain slices and ellipses -- `q[..., :64]` in a rotary
    # embedding, `cache[:, :, :n]` in an attention -- is what the decode
    # loop indexes with, and none of the shapes below apply to it.
    if type(slices) is tuple and x.ndim > 1:
        for item in slices:
            if item is not Ellipsis and item.__class__ is not slice:
                break
        else:
            return _getitem_without_none(x, slices)
    # ZeRO unflattens one dense 1-D parameter buffer with unit-stride slices.
    # The native getitem represents those slices as storage views, while the
    # ACL SliceV2 lowering materializes every result.  Materializing hundreds
    # of views multiplies the full flat-buffer footprint and can OOM before the
    # first training step.  Leave this exact view-safe case to native getitem;
    # ACL still handles tensor indices, masks and multi-dimensional slices.
    flat_slice = None
    if x.ndim == 1 and isinstance(slices, slice):
        flat_slice = slices
    elif x.ndim == 1 and isinstance(slices, tuple) and len(slices) == 1:
        flat_slice = slices[0]
    if isinstance(flat_slice, slice) and flat_slice.step in (None, 1):
        return None
    if isinstance(slices, jt.Var):
        return GetItemACL()(x, slices, return_x)
    if isinstance(slices, list):
        return GetItemACL()(x, jt.array(slices), return_x)
    if isinstance(slices, np.integer) and not isinstance(slices, np.bool_):
        slices = int(slices)

    if slices is not None and (not isinstance(slices, Iterable) or isinstance(slices, str)):
        return _getitem_without_none(x, slices)
    # `x[None]` is a bare None, which is neither Iterable nor a tuple; without
    # this it reached the TypeError below instead of adding an axis.
    if slices is None or isinstance(slices, (int, slice)):
        slices = (slices,)
    if not isinstance(slices, tuple):
        raise TypeError("ACL getitem slices must be a tuple, integer, slice, or tensor")

    if any(isinstance(s, np.integer) and not isinstance(s, np.bool_) for s in slices):
        slices = tuple(
            int(s) if isinstance(s, np.integer) and not isinstance(s, np.bool_) else s
            for s in slices
        )

    insert_positions = _get_insert_positions(x, slices)
    slices_without_none = tuple((s for s in slices if s is not None))
    result = _getitem_without_none(x, slices_without_none)
    for i in insert_positions:
        result = result.unsqueeze(i)
    return result


def _getitem_without_none(x, items):
    result = high_rank_slice_acl(x, items)
    if result is not None:
        return result
    result = basic_slice_acl(x, items)
    if result is not None:
        return result
    return GetItemACL()(x, items)


def _get_insert_positions(x, slices):
    """Count the broadcast axes of advanced indices exactly once."""
    if not any(item is None for item in slices):
        return []
    from .ops._slices import expand_slices

    items = expand_slices(slices, x.ndim, pad=False)
    if items is None:
        raise IndexError("too many indices or multiple ellipses")
    advanced = []
    rank = 0
    for axis, item in enumerate(items):
        if isinstance(item, jt.Var):
            width = 1 if _jittor_dtype_name(item.dtype) == "bool" else item.ndim
        elif isinstance(item, list):
            width = 1
        else:
            continue
        if width:
            advanced.append(axis)
            rank = max(rank, width)
    # A separating slice or new axis moves the shared broadcast block to
    # the front. Integer scalars consume an input axis but emit no axis.
    first = advanced[0] if advanced else 0
    if advanced and any(item is None or isinstance(item, slice)
                        for item in items[first:advanced[-1]]):
        first = 0
    pos = 0
    result = []
    for i, item in enumerate(items):
        if i == first:
            pos += rank
        if item is None:
            result.append(pos)
        if item is None or isinstance(item, slice):
            pos += 1
    return result


def setitem_acl(x, slices, value, reduce=None):
    if reduce not in (None, "void") or _has_symbolic_slice(slices):
        return None
    # A scalar overwrite with two detached operands must not acquire
    # a gradient edge from the temporary slice-assignment output.
    if (x.ndim == 0 and not x.requires_grad
            and (not isinstance(value, jt.Var) or not value.requires_grad)):
        with jt.no_grad():
            return SetItemACL()(x, slices, value)
    return SetItemACL()(x, slices, value)


def _roll_acl(x, shifts, dims=None):
    if not (
        isinstance(x, jt.Var)
        and _jittor_dtype_name(x.dtype)
        in ("bfloat16", "float16", "float32", "int8", "uint8",
            "int32", "int64", "uint32", "bool")
    ):
        return None
    if dims is None:
        shift = shifts[0] if isinstance(shifts, (tuple, list)) else shifts
        if not isinstance(shift, int):
            return None
        return RollACL()(x.reshape((-1,)), (shift,), (0,)).reshape(x.shape)
    normalized_shifts = shifts if isinstance(shifts, (tuple, list)) else (shifts,)
    normalized_dims = dims if isinstance(dims, (tuple, list)) else (dims,)
    if (
        len(normalized_shifts) != len(normalized_dims)
        or not all((isinstance(value, int) for value in normalized_shifts))
        or (not all((isinstance(value, int) for value in normalized_dims)))
    ):
        return None
    rank = int(x.ndim)
    if rank == 0 or any((dim < -rank or dim >= rank for dim in normalized_dims)):
        return None
    normalized_dims = tuple((dim % rank for dim in normalized_dims))
    return RollACL()(x, tuple(normalized_shifts), normalized_dims)


def _split_acl(x, split_size, dim=0):
    if (
        not getattr(jt.flags, "no_grad", 0)
        or not isinstance(x, jt.Var)
        or _jittor_dtype_name(x.dtype) not in ("float16", "bfloat16", "float32")
        or (not isinstance(dim, (int, np.integer)))
        or isinstance(dim, (bool, np.bool_))
    ):
        return None
    axis = int(dim)
    if axis < 0:
        axis += x.ndim
    if axis < 0 or axis >= x.ndim:
        return None
    if isinstance(split_size, (int, np.integer)) and (not isinstance(split_size, (bool, np.bool_))):
        size = int(split_size)
        if size <= 0:
            return None
        extent = int(x.shape[axis])
        split_sizes = [size] * (extent // size)
        if extent % size:
            split_sizes.append(extent % size)
    elif isinstance(split_size, Iterable):
        split_sizes = list(split_size)
        if not split_sizes or not all(
            (
                isinstance(size, (int, np.integer))
                and (not isinstance(size, (bool, np.bool_)))
                and (int(size) > 0)
                for size in split_sizes
            )
        ):
            return None
        split_sizes = [int(size) for size in split_sizes]
    else:
        return None
    if not split_sizes:
        return None
    if sum(split_sizes) != int(x.shape[axis]):
        return None
    return SplitWithSizeACL()(x, split_sizes, axis)


def chunk_last_dim_acl(x, chunks, dim):
    """Split contiguous last-dim inference tensors into >=3 equal chunks via aclnnSplitWithSize."""
    if not getattr(jt.flags, "no_grad", 0):
        return None
    if not (chunks >= 3 and dim == x.ndim - 1 and x._storage_is_contiguous()):
        return None
    length = int(x.shape[dim])
    if length <= 0 or (length % chunks) != 0:
        return None
    if str(x.dtype).replace("torch.", "") not in ("float16", "bfloat16", "float32"):
        return None
    return list(jt.split(x, length // chunks, dim=dim))


_ACL_MATH_FLOATS = ("float32", "float16", "bfloat16")


def _is_scalar_bound(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def clamp_supported(x, min_v=None, max_v=None):
    if not isinstance(x, jt.Var) or x.numel() == 0:
        return False
    if min_v is None and max_v is None:
        return True
    if (min_v is not None and not _is_scalar_bound(min_v)) or (
        max_v is not None and not _is_scalar_bound(max_v)
    ):
        return False
    dt = _jittor_dtype_name(x.dtype)
    if dt not in _ACL_FLOAT_AND_INT_DTYPES:
        return False
    if dt == "bfloat16" and not supports_bfloat16():
        return False
    has_min = min_v is not None
    has_max = max_v is not None
    lo = float(min_v) if has_min else 0.0
    hi = float(max_v) if has_max else 0.0
    if (has_min and lo != lo) or (has_max and hi != hi):
        return False
    if has_min and has_max and lo > hi:
        return False
    return True


def clamp_acl(x, min_v=None, max_v=None):
    if not clamp_supported(x, min_v, max_v):
        return None
    if min_v is None and max_v is None:
        return x
    # Match Jittor promotion when int tensor receives float bound.
    dt = _jittor_dtype_name(x.dtype)
    if dt not in _ACL_MATH_FLOATS and (
        isinstance(min_v, float) or isinstance(max_v, float)
    ):
        x = x.cast("float32")
    has_min = min_v is not None
    has_max = max_v is not None
    lo = float(min_v) if has_min else 0.0
    hi = float(max_v) if has_max else 0.0
    return _lazy_op('pointwise_op', 'clamp_scalar_fast')(x, lo, hi, has_min, has_max)


def _math_float_ok(x):
    return acl_float_ok(x, jt.Var, _jittor_dtype_name)


def rsqrt_acl(x):
    if _math_float_ok(x):
        return _lazy_op('pointwise_op', 'RsqrtACL').apply(x)
    return None


def log2_acl(x):
    if _math_float_ok(x):
        return _lazy_op('pointwise_op', 'Log2ACL').apply(x)
    return None


def expm1_acl(x):
    if _math_float_ok(x):
        return _lazy_op('pointwise_op', 'Expm1ACL').apply(x)
    return None


def reciprocal_acl(x):
    if _math_float_ok(x):
        return _lazy_op('pointwise_op', 'ReciprocalACL').apply(x)
    return None


def sign_acl(x):
    if isinstance(x, jt.Var) and x.numel() > 0 and _dt_in(x, _ACL_FLOAT_AND_INT_DTYPES):
        dt = _jittor_dtype_name(x.dtype)
        if dt == "bfloat16" and not supports_bfloat16():
            return None
        return _lazy_op('pointwise_op', 'SignACL').apply(x)
    return None


def trunc_acl(x):
    if _math_float_ok(x):
        return _lazy_op('pointwise_op', 'TruncACL').apply(x)
    return None


def isfinite_acl(x):
    if _math_float_ok(x):
        return _lazy_op('pointwise_op', 'isfinite_emit')(x)
    return None


def isinf_acl(x):
    if _math_float_ok(x):
        return _lazy_op('pointwise_op', 'isinf_emit')(x)
    return None


def logaddexp_acl(a, b):
    if (
        _math_float_ok(a)
        and isinstance(b, jt.Var)
        and b.numel() > 0
        and _jittor_dtype_name(a.dtype) == _jittor_dtype_name(b.dtype)
    ):
        return _lazy_op('pointwise_op', 'LogAddExpACL').apply(a, b)
    return None


def var_std_acl(x, dim, correction, keepdim, is_std):
    if not _math_float_ok(x) or x.ndim < 1:
        return None
    if int(correction) != correction:
        return None
    nd = int(x.ndim)
    if dim is None:
        norm_dims = list(range(nd))
    else:
        dims_raw = [dim] if isinstance(dim, int) else list(dim)
        if not dims_raw:
            norm_dims = list(range(nd))
        else:
            norm_dims = []
            seen = set()
            for d in dims_raw:
                di = int(d)
                if di < 0:
                    di += nd
                if di < 0 or di >= nd or di in seen:
                    return None
                seen.add(di)
                norm_dims.append(di)
    return _lazy_op('pointwise_op', 'VarStdACL').apply(x, norm_dims, int(correction), bool(keepdim), bool(is_std))
