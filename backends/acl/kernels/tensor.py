"""ACL tensor adapters selected by the shared runtime dispatch table."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from collections.abc import Iterable
from math import prod
from numbers import Integral
from typing import Union
import numpy as np
import jittor as jt
from .ops.multinomial_op import multinomial_acl
from .ops.clamp_op import ClampACL
from .ops.triu_op import TriuACL
from .ops.flip_op import FlipACL
from .ops.concat_op import ConcatACL, SplitWithSizeACL
from .ops.gather_scatter_op import GatherACL, ScatterACL
from .ops.embedding_op import EmbeddingACL
from .ops.truth_reduce_op import truth_reduce
from .ops.cumsum_op import CumsumACL
from .ops.index_op import IndexACL
from .ops.arg_reduce_op import ArgReduceACL
from .ops.where_op import WhereACL, NonzeroACL
from .ops.floor_op import FloorIntACL
from .ops.getitem_op import GetItemACL, basic_slice_acl, single_axis_gather_acl
from .ops.setitem_op import SetItemACL
from .ops.roll_op import RollACL
from .ops.topk_op import TopkACL
from ._soc import soc_name


def topk_supported(input, k, dim=-1, largest=True, sorted=True):
    return (bool(jt.flags.no_grad) and soc_name().startswith("Ascend310P")
            and input.ndim == 2 and all(int(size) > 0 for size in input.shape)
            and dim in (-1, 1) and largest is True and sorted is True
            and isinstance(k, Integral) and not isinstance(k, bool)
            and 0 < k <= input.shape[-1]
            and _jittor_dtype_name(input.dtype) in ("float16", "float32")
            and input._storage_is_contiguous())


def topk_acl(input, k, dim=-1, largest=True, sorted=True):
    return TopkACL()(input, k)


def _clamp_acl(input, min_value, max_value):
    if (
        isinstance(input, jt.Var)
        and isinstance(min_value, jt.Var)
        and isinstance(max_value, jt.Var)
        and (_jittor_dtype_name(input.dtype) == "float32")
        and (_jittor_dtype_name(min_value.dtype) == "float32")
        and (_jittor_dtype_name(max_value.dtype) == "float32")
        and (min_value.numel() == 1)
        and (max_value.numel() == 1)
        and min_value.is_stop_grad()
        and max_value.is_stop_grad()
    ):
        return ClampACL()(input, min_value, max_value)
    return None


_REAL_FLOATS = ("float16", "bfloat16", "float32")
_INTEGRAL_DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64")


def atan2_acl(y, x):
    if (not soc_name().startswith("Ascend910B") or not isinstance(y, jt.Var)
            or not isinstance(x, jt.Var)):
        return None
    left, right = _jittor_dtype_name(y.dtype), _jittor_dtype_name(x.dtype)
    if left not in _REAL_FLOATS + _INTEGRAL_DTYPES or right not in _REAL_FLOATS + _INTEGRAL_DTYPES:
        return None
    if left != right or left in _INTEGRAL_DTYPES:
        if left in _INTEGRAL_DTYPES and right in _INTEGRAL_DTYPES:
            dtype = "float32"
        elif left in _INTEGRAL_DTYPES:
            dtype = right
        elif right in _INTEGRAL_DTYPES:
            dtype = left
        elif bool(x.ndim) != bool(y.ndim):
            dtype = left if y.ndim else right
        else:
            dtype = "float32"  # Includes the float16/bfloat16 pair.
        y, x = y.cast(dtype), x.cast(dtype)
    if y.shape != x.shape:
        shape = np.broadcast_shapes(tuple(y.shape), tuple(x.shape))
        y, x = y.broadcast(shape), x.broadcast(shape)
    if x.ndim > 8:
        return jt.core.ops.mapped_atan2(y.reshape((y.numel(),)), x.reshape((x.numel(),))).reshape(x.shape)
    return jt.core.ops.mapped_atan2(y, x)


def logsumexp_acl(x, dim, keepdim):
    if not soc_name().startswith("Ascend910B"):
        return None
    dtype = _jittor_dtype_name(x.dtype)
    if dtype in _INTEGRAL_DTYPES:
        x = x.float32()
    elif dtype not in _REAL_FLOATS:
        return None
    if not x.ndim:
        axes = (dim,) if isinstance(dim, Integral) else tuple(dim)
        if axes not in ((), (0,), (-1,)):
            raise IndexError("invalid scalar logsumexp dimensions")
        return jt.core.ops.mapped_logsumexp(x.reshape((1,)), (0,)).reshape(())
    axes = (dim,) if isinstance(dim, Integral) else tuple(dim)
    if not axes:
        return None
    if any(not -x.ndim <= axis < x.ndim for axis in axes):
        raise IndexError("logsumexp dimension out of range")
    axes = tuple(axis % x.ndim for axis in axes)
    if len(set(axes)) != len(axes):
        raise RuntimeError("repeated logsumexp dimension")
    if x.ndim > 8:
        # Pack reduction axes after the kept axes without a high-rank ACL
        # transpose. Each rotation only exchanges two contiguous axis groups.
        order = list(range(x.ndim))
        packed = x
        for axis in axes:
            pos = order.index(axis)
            outer = prod(x.shape[d] for d in order[:pos])
            inner = prod(x.shape[d] for d in order[pos+1:])
            packed = packed.reshape((outer, x.shape[axis], inner)).transpose(0, 2, 1)
            order.append(order.pop(pos))
        kept = tuple(x.shape[d] for d in order[:-len(axes)])
        matrix = packed.reshape((prod(kept), prod(x.shape[d] for d in axes)))
        result = jt.core.ops.mapped_logsumexp(matrix, (1,))
        return result.reshape(tuple(1 if i in axes else n for i, n in enumerate(x.shape)) if keepdim else kept)
    result = jt.core.ops.mapped_logsumexp(x, axes)
    if keepdim:
        return result
    return result.reshape(tuple(size for i, size in enumerate(x.shape) if i not in axes))


def cross_acl(a, b, dim):
    if (soc_name().startswith("Ascend910B") and a.dtype == b.dtype and
            _jittor_dtype_name(a.dtype) in ("float32", "float16", "bfloat16", "int64", "int32", "int16", "int8", "uint8")):
        if a.ndim > 8:
            shape = (prod(a.shape[:dim]), 3, prod(a.shape[dim+1:]))
            return jt.core.ops.mapped_cross(a.reshape(shape), b.reshape(shape), 1).reshape(a.shape)
        return jt.core.ops.mapped_cross(a, b, dim)


def _mapped_triangle(x, diagonal, upper):
    if (soc_name().startswith("Ascend910B") and x.ndim >= 2 and
            _jittor_dtype_name(x.dtype) in ("bool", "uint8", "int8", "int16", "int32", "int64",
                                            "float16", "bfloat16", "float32")):
        if x.ndim > 8:
            matrix = x.reshape((prod(x.shape[:-2]), *x.shape[-2:]))
            return jt.core.ops.mapped_triangular(matrix, int(diagonal), upper).reshape(x.shape)
        return jt.core.ops.mapped_triangular(x, int(diagonal), upper)


def tril_acl(x, diagonal=0):
    return _mapped_triangle(x, diagonal, False)


def pad_acl(x, widths, mode, value):
    if not soc_name().startswith("Ascend910B") or mode not in ("constant", "replicate", "reflect"):
        return None
    if value is None:
        value = 0
    elif mode != "constant" and value != 0:
        raise RuntimeError("only constant padding accepts a fill value")
    dims = len(widths) // 2
    if mode != "constant" and (dims not in (1, 2, 3) or x.ndim not in (dims + 1, dims + 2)):
        return None
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in ("float16", "bfloat16", "float32", "int32", "int64"):
        return None
    if mode == "constant" and x.ndim > 8:
        shape = list(x.shape)
        for pair in range(dims):
            left, right = widths[2*pair:2*pair+2]
            if not (left or right):
                continue
            axis = x.ndim - 1 - pair
            view = x.reshape((prod(shape[:axis]), shape[axis], prod(shape[axis+1:])))
            x = pad_acl(view, (0, 0, left, right), mode, value)
            shape[axis] += left + right
            x = x.reshape(shape)
        return x
    if mode != "constant" and any(width < 0 for width in widths):
        output_sizes = [x.shape[-1-i] + widths[2*i] + widths[2*i+1] for i in range(dims)]
        if min(output_sizes) < 0 or max(output_sizes) == 0:
            raise RuntimeError("spatial padding produced an invalid output size")
        # CANN spatial kernels require nonnegative widths. Pad first so a
        # reflected element can still read from the subsequently cropped side.
        positive = [max(0, width) for width in widths]
        if any(positive):
            x = jt.core.ops.mapped_pad([x], positive, mode, 0., False)
        widths = [min(0, width) for width in widths]
        mode = "constant"
        value = 0.
    integer_value = 0
    if dtype in ("int32", "int64") and mode == "constant":
        integer_value = int(value)
        limits = np.iinfo(dtype)
        if not limits.min <= integer_value <= limits.max:
            raise RuntimeError("constant pad value overflows input dtype")
    return jt.core.ops.mapped_pad([x], widths, mode, float(value), False, integer_value)


def triu_acl(x, diagonal=0):
    mapped = _mapped_triangle(x, diagonal, True)
    if mapped is not None:
        return mapped
    return TriuACL()(x, diagonal)


def flip_acl(x, dim):
    return FlipACL()(x, dim)


def concat(x, dim=0):
    return ConcatACL()(x, dim)


def constant_pad_acl(x, amounts, value):
    if not all((isinstance(width, (int, np.integer)) for width in amounts)) or any(
        (int(width) < 0 for width in amounts)
    ):
        return None
    result = x
    fill_value = float(value)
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


def gather_acl(input, dim, index):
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
    return CumsumACL()(input, dim)


def index_acl(inshape: Union[jt.Var, list], dim=None, dtype="int32"):
    if isinstance(inshape, jt.Var):
        inshape = inshape.shape
    return IndexACL()(inshape, dim, dtype)


def scatter_acl(input, dim, index, src, reduce="void"):
    if not isinstance(src, jt.Var):
        src = jt.full(index.shape, src, input.dtype)
    return ScatterACL()(input, dim, index, src, reduce)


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
    if dtype not in ("float16", "float32", "int64"):
        return None
    return ArgReduceACL(jt.ops.arg_reduce)(input, op, dim, keepdims)


def where_acl(condition, x=None, y=None):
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


def getitem_acl(x, slices, return_x=None):
    if return_x is not None:
        return None
    if jt.flags.no_grad and _static_basic_view_index(slices):
        # GetitemOp already carries positive strides and the storage offset.
        # The public indexing owner records writeback to the base afterwards.
        # Inference needs neither a SliceV2 copy nor a generated gradient;
        # training keeps the existing Concat gradient for last-axis slices.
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
    if isinstance(slices, _NUMPY_INTS):
        slices = int(slices)

    if slices is not None and (not isinstance(slices, Iterable) or isinstance(slices, str)):
        return _getitem_without_none(x, slices)
    # `x[None]` is a bare None, which is neither Iterable nor a tuple; without
    # this it reached the TypeError below instead of adding an axis.
    if slices is None or isinstance(slices, (int, slice)):
        slices = (slices,)
    if not isinstance(slices, tuple):
        raise TypeError("ACL getitem slices must be a tuple, integer, slice, or tensor")

    insert_positions = _get_insert_positions(x, slices)
    slices_without_none = tuple((s for s in slices if s is not None))
    result = _getitem_without_none(x, slices_without_none)
    for i in insert_positions:
        result = result.unsqueeze(i)
    return result


def _getitem_without_none(x, items):
    result = basic_slice_acl(x, items)
    if result is not None:
        return result
    return GetItemACL()(x, items)


def _get_insert_positions(x, slices):
    result = []
    pos = 0
    not_none_cnt = sum(1 for item in slices if item is not None)
    for item in slices:
        if isinstance(item, jt.Var):
            pos += 1
        elif isinstance(item, int):
            continue
        elif item is None:
            result.append(pos)
            pos += 1
        elif item is Ellipsis:
            pos += 1 + x.ndim - not_none_cnt
        else:
            pos += 1
    return result


def setitem_acl(x, slices, value, reduce=None):
    if reduce not in (None, "void"):
        return None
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
