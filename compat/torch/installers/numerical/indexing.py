"""Torch numerical indexing operations."""

import math
from operator import index as _index_dim

import numpy as np
import jittor as jt
from jittor._core.dtypes import dtype_name, var_dtype_name
from ...dtype_metadata import _torch_cpp_type_name, _torch_scalar_type_name
from ..factories import (_FLOAT_FILL_MAX, _SINT_FILL_BOUNDS, _UINT_FILL_BITS,
                         _check_scalar_int64_or_uint64_range)

# Capture the native entry points at install time. A dispatch override can
# already be active on the first call, including during backend simulation.
_native_dispatch = jt.core.dispatch_context
_native_indexed_write = jt.Var._try_indexed_storage_write
_native_cuda = (jt.has_cuda and not getattr(jt.compiler, "has_rocm", False)
                and not getattr(jt.compiler, "has_acl", False))


def _arg_type_label(obj):
    if isinstance(obj, np.ndarray):
        return "numpy.ndarray"
    return type(obj).__name__


def _device_label(tensor):
    if getattr(tensor, "_is_meta", False):
        return "meta"
    kind, idx = _device_key(tensor)
    return f"cuda:{idx}" if kind == "cuda" else kind


def take_along_dim(input, indices, dim=None, *, out=None):
    """Gather values after broadcasting input and indices outside ``dim``."""
    from . import jt
    from jittor._core.var import device_scope_like
    from ..cuda.api import _handle_torch_function, _has_torch_function_variadic

    rel = (input, indices) if out is None else (input, indices, out)
    if _has_torch_function_variadic(*rel):
        if out is None:
            return _handle_torch_function(take_along_dim, rel, input, indices, dim)
        return _handle_torch_function(take_along_dim, rel, input, indices, dim, out=out)

    if not isinstance(input, jt.Var):
        raise TypeError(
            "take_along_dim(): argument 'input' (position 1) must be Tensor, "
            f"not {_arg_type_label(input)}"
        )
    if not isinstance(indices, jt.Var):
        raise TypeError(
            "take_along_dim(): argument 'indices' (position 2) must be Tensor, "
            f"not {_arg_type_label(indices)}"
        )
    if out is not None and not isinstance(out, jt.Var):
        raise TypeError(
            f"take_along_dim(): argument 'out' must be Tensor, not {_arg_type_label(out)}"
        )

    if _device_key(input) != _device_key(indices):
        raise RuntimeError(
            f"Expected tensor to have {_device_label(input)} Device, "
            f"but got tensor with {_device_label(indices)} Device "
            "(while checking arguments for torch.take_along_dim():)"
        )
    if out is not None and _device_key(out) != _device_key(input):
        raise RuntimeError(
            f"Expected tensor to have {_device_label(input)} Device, "
            f"but got tensor with {_device_label(out)} Device "
            "(while checking arguments for torch.take_along_dim():)"
        )

    def _validate_out():
        from ..core import _check_out_autograd
        _check_out_autograd("gather", out, inputs=(input, indices))
        in_dn = var_dtype_name(input)
        out_dn = var_dtype_name(out)
        if out_dn != in_dn:
            raise RuntimeError(
                f"Expected out tensor to have dtype {_torch_cpp_type_name(in_dn)}, "
                f"but got {_torch_cpp_type_name(out_dn)} instead"
            )

    def _finish_out(res, orig_inputs):
        from ..core import _write_tensor_out
        return _write_tensor_out(
            out, res, "gather", inputs=orig_inputs, exact_dtype=True
        )

    if dim is None:
        if var_dtype_name(indices) not in ("int32", "int64"):
            raise RuntimeError("gather(): Expected dtype int32/int64 for index")
        if out is not None:
            _validate_out()
        result = jt.gather(input.reshape(-1), 0, indices.reshape(-1))
        if out is not None:
            return _finish_out(result, (input, indices))
        return result

    if isinstance(dim, bool):
        raise TypeError("take_along_dim(): argument 'dim' must be int, not bool")
    if not isinstance(dim, int):
        try:
            dim = _index_dim(dim)
        except TypeError:
            raise TypeError(
                f"take_along_dim(): argument 'dim' must be int, not {type(dim).__name__}"
            ) from None

    rank = input.ndim
    if rank == 0:
        if dim in (0, -1):
            raise IndexError("Dimension specified as 0 but tensor has no dimensions")
        raise IndexError(
            f"Dimension out of range (expected to be in range of [-1, 0], but got {dim})"
        )
    if dim < -rank or dim >= rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-rank}, {rank - 1}], but got {dim})"
        )
    d = dim + rank if dim < 0 else dim

    idx_dn = var_dtype_name(indices)
    if idx_dn != "int64":
        raise RuntimeError(
            "torch.take_along_dim(): dtype of indices should be Long "
            f"but got {_torch_scalar_type_name(idx_dn)}"
        )

    if indices.ndim != rank:
        raise RuntimeError(
            f"take_along_dim expects input and indices to have the same number of dimensions, "
            f"got {rank} and {indices.ndim}"
        )

    in_target = list(input.shape)
    idx_target = list(indices.shape)
    for axis in range(rank):
        if axis == d:
            continue
        a_sz, b_sz = int(input.shape[axis]), int(indices.shape[axis])
        if a_sz == b_sz:
            out_sz = a_sz
        elif a_sz == 1:
            out_sz = b_sz
        elif b_sz == 1:
            out_sz = a_sz
        else:
            raise RuntimeError(
                f"take_along_dim cannot broadcast axis {axis} with sizes {a_sz} and {b_sz}"
            )
        in_target[axis] = out_sz
        idx_target[axis] = out_sz

    if out is not None:
        _validate_out()

    orig_input, orig_indices = input, indices
    axis_len = int(input.shape[d])
    if axis_len > 0 and int(indices.numel()) > 0 and not getattr(indices, "_is_meta", False):
        with device_scope_like(input, prefer_reference=True):
            indices = jt.where(indices < 0, indices + axis_len, indices)

    if list(input.shape) != in_target:
        input = jt.broadcast(input, in_target)
    if list(indices.shape) != idx_target:
        indices = jt.broadcast(indices, idx_target)

    result = jt.gather(input, d, indices)
    if out is not None:
        return _finish_out(result, (orig_input, orig_indices))
    return result


def _device_key(tensor):
    dev = getattr(tensor, "device", None)
    if dev is None:
        return ("cpu", 0)
    dev_type = getattr(dev, "type", None)
    if dev_type is not None:
        idx = getattr(dev, "index", None)
        return (str(dev_type), 0 if idx is None else int(idx))
    s = str(dev)
    if ":" in s:
        kind, idx = s.split(":", 1)
        return (kind, int(idx))
    return (s, 0)


def _canonical_dtype(dtype):
    return str(dtype).replace("torch.", "")


def _broadcast_pair_shape(shape_a, shape_b):
    na, nb = len(shape_a), len(shape_b)
    nd = max(na, nb)
    out = []
    for k in range(nd):
        da = int(shape_a[na - nd + k]) if k >= nd - na else 1
        db = int(shape_b[nb - nd + k]) if k >= nd - nb else 1
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise RuntimeError(
                f"The size of tensor a ({da}) must match the size of tensor b ({db}) at non-singleton dimension {k}"
            )
    return tuple(out)


_COMPLEX_COMPONENT = {"complex64": "float32", "complex128": "float64"}
_FILL_BOUNDS = {
    "bool": (0, 1),
    **_SINT_FILL_BOUNDS,
    **{name: (0, (1 << bits) - 1) for name, bits in _UINT_FILL_BITS.items()},
    **{name: (-limit, limit) for name, limit in _FLOAT_FILL_MAX.items()},
}


def _masked_fill_value(input, mask, value):
    if not isinstance(mask, jt.Var):
        raise TypeError(f"masked_fill(): argument 'mask' must be Tensor, not {type(mask).__name__}")
    mask_dtype = var_dtype_name(mask)
    if mask_dtype != "bool":
        raise RuntimeError(
            "masked_fill_ only supports boolean masks, but got mask with dtype "
            + _torch_cpp_type_name(mask_dtype)
        )
    try:
        _broadcast_pair_shape(tuple(int(s) for s in input.shape), tuple(int(s) for s in mask.shape))
    except RuntimeError as exc:
        raise RuntimeError(str(exc))
    tensor = isinstance(value, jt.Var)
    if tensor and value.ndim:
        raise RuntimeError(
            "masked_fill_ only supports a 0-dimensional value tensor, "
            f"but got tensor with {value.ndim} dimension(s)."
        )
    dtype = var_dtype_name(input)
    if not tensor:
        if not isinstance(value, (bool, int, float, complex, np.bool_, np.number)):
            raise TypeError(
                f"masked_fill(): argument 'value' must be Number or Tensor, not {type(value).__name__}"
            )
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            value = int(value)
            _check_scalar_int64_or_uint64_range(value)
        elif isinstance(value, np.complexfloating):
            value = complex(value)
        elif isinstance(value, np.floating):
            value = float(value)
    if dtype == "bool":
        return value.cast(dtype) if tensor else bool(value)
    if tensor:
        source = var_dtype_name(value)
        if source == dtype:
            return value
        if value._is_meta or input._is_meta:
            return value.cast(dtype)
        target = _COMPLEX_COMPONENT.get(dtype, dtype)
        source_for_bounds = _COMPLEX_COMPONENT.get(source, source) if dtype in _COMPLEX_COMPONENT else source
        if source_for_bounds in _FILL_BOUNDS and target in _FILL_BOUNDS:
            low, high = _FILL_BOUNDS[target]
            src_low, src_high = _FILL_BOUNDS[source_for_bounds]
            if low <= src_low and src_high <= high:
                return value.cast(dtype)
        scalar = value.item()
    else:
        scalar = value
    if dtype in _COMPLEX_COMPONENT:
        limit = _FLOAT_FILL_MAX[_COMPLEX_COMPONENT[dtype]]
        parts = (scalar.real, scalar.imag) if isinstance(scalar, complex) else (scalar, 0)
        overflow = any(abs(part) > limit and math.isfinite(part) for part in parts)
    else:
        imaginary = isinstance(scalar, complex) and scalar.imag != 0
        if isinstance(scalar, complex):
            scalar = scalar.real
        if dtype in _FLOAT_FILL_MAX:
            overflow = imaginary or (abs(scalar) > _FLOAT_FILL_MAX[dtype] and math.isfinite(scalar))
        else:
            low, high = _FILL_BOUNDS[dtype]
            if low == 0 and isinstance(scalar, int):
                low = -high
            overflow = imaginary or not low <= scalar <= high
    if overflow:
        label = f"{dtype}_t" if "int" in dtype and dtype != "int32" else _torch_cpp_type_name(dtype)
        raise RuntimeError(f"value cannot be converted to type {label} without overflow")
    return value.cast(dtype) if tensor else scalar


def masked_fill(input, mask, value):
    return jt.masked_fill(input, mask, _masked_fill_value(input, mask, value))


def _masked_select_impl(input, mask, out=None):
    from . import jt
    from jittor._runtime.dispatch import backend_op
    if not isinstance(mask, jt.Var) or _canonical_dtype(mask.dtype) != "bool":
        raise RuntimeError(
            f"masked_select: expected BoolTensor for mask (got {getattr(mask, 'dtype', type(mask).__name__)})"
        )
    if mask._is_meta:
        from ...wrapper_subclass import dispatch_torch_dispatch
        handled, result = dispatch_torch_dispatch("masked_select", (input, mask))
        if handled:
            return result
    if isinstance(input, jt.Var) and _device_key(input) != _device_key(mask):
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but found at least two devices, {input.device} and {mask.device}!"
        )
    if out is not None:
        if not jt.flags.no_grad and any(
            getattr(t, "requires_grad", False) for t in (input, mask, out)
        ):
            raise RuntimeError(
                "masked_select(): functions with out=... arguments don't support automatic "
                "differentiation, but one of the arguments requires grad."
            )
        if isinstance(input, jt.Var) and _device_key(out) != _device_key(input):
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, {input.device} and {out.device}!"
            )
        if _canonical_dtype(out.dtype) != _canonical_dtype(input.dtype):
            raise RuntimeError(
                f"masked_select: expected out tensor to have dtype {input.dtype}, got {out.dtype}"
            )
    result = None
    if tuple(input.shape) != tuple(mask.shape):
        bshape = _broadcast_pair_shape(input.shape, mask.shape)
        if 0 in bshape:
            result = input.reshape((-1,))[:0]
        else:
            if tuple(input.shape) != bshape:
                input = jt.broadcast(input, bshape)
            if tuple(mask.shape) != bshape:
                mask = jt.broadcast(mask, bshape)
    if result is None:
        if isinstance(input, jt.Var) and 0 <= input.numel() <= 2147483647:
            result = backend_op("masked_select")(input, mask)
        if result is None:
            result = input[mask]
    if out is not None:
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        out.copy_(result)
        return out
    return result


def masked_select(input, mask, out=None):
    """Return the flattened elements selected by a boolean mask."""
    from . import (
        _masked_select_impl,
    )
    return _masked_select_impl(input, mask, out=out)


def split_with_sizes(input, split_sizes, dim=0):
    """Split a tensor into chunks with the requested sizes."""
    if any(isinstance(size, bool) or int(size) < 0 for size in split_sizes):
        raise RuntimeError(f"split_with_sizes expects split_sizes have only non-negative entries, but got split_sizes={split_sizes}")
    return tuple(input.split(split_sizes, dim))


def equal(a, b):
    """Return a Python bool for Torch's same-shape, elementwise equality."""
    from . import (
        EXPECTED,
        _NestedTensorBase,
        jt,
        swallowed,
    )
    if (getattr(a, "is_sparse", False) or getattr(b, "is_sparse", False)
            or getattr(a, "is_sparse_csr", False) or getattr(b, "is_sparse_csr", False)):
        sp_obj = a if (getattr(a, "is_sparse", False) or getattr(a, "is_sparse_csr", False)) else b
        dev_str = str(getattr(sp_obj, "device", "cpu"))
        is_csr = bool(getattr(sp_obj, "is_sparse_csr", False))
        if is_csr:
            backend = "SparseCsrCUDA" if dev_str.startswith("cuda") else "SparseCsrCPU"
        else:
            backend = "SparseCUDA" if dev_str.startswith("cuda") else "SparseCPU"
        raise NotImplementedError(
            f"Could not run 'aten::equal' with arguments from the '{backend}' backend."
        )
    if not isinstance(a, (jt.Var, _NestedTensorBase)):
        ta = type(a).__name__ if type(a).__module__ == "builtins" else f"{type(a).__module__}.{type(a).__qualname__}"
        raise TypeError(f"equal(): argument 'input' (position 1) must be Tensor, not {ta}")
    if not isinstance(b, (jt.Var, _NestedTensorBase)):
        tb = type(b).__name__ if type(b).__module__ == "builtins" else f"{type(b).__module__}.{type(b).__qualname__}"
        raise TypeError(f"equal(): argument 'other' (position 2) must be Tensor, not {tb}")
    if isinstance(a, _NestedTensorBase) or isinstance(b, _NestedTensorBase):
        return bool(a.equal(b)) if isinstance(a, _NestedTensorBase) else False
    if a._is_meta or b._is_meta:
        from ...wrapper_subclass import dispatch_torch_dispatch
        handled, result = dispatch_torch_dispatch("equal", (a, b))
        if handled:
            return result
    if a.device != b.device:
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but got other is on {b.device}, "
            f"different from other tensors on {a.device} (when checking argument in method wrapper_CUDA__equal)"
        )
    try:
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
    import operator as _operator
    from . import jt
    if input.ndim == 0:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [0, -1], but got {dim})"
        )
    if isinstance(dim, bool) or not isinstance(dim, int):
        dim = _operator.index(dim)
    if dim < -input.ndim or dim >= input.ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-input.ndim}, {input.ndim - 1}], but got {dim})"
        )
    d = dim + input.ndim if dim < 0 else dim
    length = int(input.shape[d])

    def _slice(start, stop):
        index = [slice(None)] * input.ndim
        index[d] = slice(start, stop)
        return input[tuple(index)]

    if isinstance(indices_or_sections, jt.Var):
        if _device_key(indices_or_sections)[0] != "cpu":
            raise RuntimeError(
                f"tensor_split expected tensor_indices_or_sections to be a CPU tensor, but got {indices_or_sections.device}"
            )
        if _canonical_dtype(indices_or_sections.dtype) != "int64":
            raise RuntimeError(
                f"tensor_split expected tensor_indices_or_sections to have dtype of long, but got {indices_or_sections.dtype}"
            )
        if indices_or_sections.ndim == 0:
            indices_or_sections = int(indices_or_sections.item())
        elif indices_or_sections.ndim == 1:
            indices_or_sections = [int(v) for v in indices_or_sections.tolist()]
        else:
            raise RuntimeError(
                "tensor_split expected tensor_indices_or_sections to be a zero-dimensional or one-dimensional tensor, "
                f"got a tensor with {indices_or_sections.ndim} dims"
            )

    if isinstance(indices_or_sections, bool):
        raise TypeError(
            "tensor_split(): argument 'indices_or_sections' must be int, tuple of ints, or Tensor, not bool"
        )
    if isinstance(indices_or_sections, int):
        n = indices_or_sections
        if n <= 0:
            raise RuntimeError(f"number of sections must be larger than 0, got {n}")
        base, rem = divmod(length, n)
        sizes = [base + 1] * rem + [base] * (n - rem)
        result, start = [], 0
        for size in sizes:
            result.append(_slice(start, start + size))
            start += size
        return tuple(result)
    if not isinstance(indices_or_sections, (list, tuple)):
        raise TypeError(
            "tensor_split(): argument 'indices_or_sections' must be int, tuple of ints, or Tensor, "
            f"not {type(indices_or_sections).__name__}"
        )
    points = []
    for p in indices_or_sections:
        if isinstance(p, bool) or not isinstance(p, int):
            raise TypeError(
                "tensor_split(): indices must be integers, "
                f"got {type(p).__name__}"
            )
        points.append(p)
    result, previous = [], 0
    for point in points:
        clamped = point + length if point < 0 else point
        clamped = max(0, min(length, clamped))
        result.append(_slice(previous, max(previous, clamped)))
        previous = clamped
    result.append(_slice(previous, length))
    return tuple(result)


def take(input, index, *, out=None):
    """Select flattened elements using Torch's ``take`` semantics."""
    if out is not None:
        from ..core import _write_tensor_out
        return _write_tensor_out(out, take(input, index), "take", (input, index), exact_dtype=True)
    from . import jt
    from jittor._runtime.dispatch import backend_op
    if (isinstance(input, jt.Var) and isinstance(index, jt.Var)
            and input.numel() > 0 and index.numel() > 0):
        res = backend_op("gather")(input, index, 0, 2)
        if res is not None:
            return res
    flat = input.reshape((-1,))
    if isinstance(input, jt.Var) and input.is_stop_grad() and not flat.is_stop_grad():
        flat.stop_grad()
    return flat[index]


def index_copy(input, dim, index, source):
    """Copy rows/slices into a clone along ``dim`` (Torch non-inplace form)."""
    from . import (
        jt,
    )
    if isinstance(dim, bool):
        raise TypeError(
            "index_copy() received an invalid combination of arguments - "
            "dim must be int, not bool"
        )
    if not isinstance(dim, int):
        try:
            dim = _index_dim(dim)
        except TypeError:
            raise TypeError(
                "index_copy() received an invalid combination of arguments - "
                f"dim must be int, not {type(dim).__name__}"
            ) from None
    result = input.clone()
    rank = result.ndim
    if rank == 0:
        if dim not in (0, -1):
            raise IndexError(
                f"Dimension out of range (expected to be in range of [-1, 0], but got {dim})"
            )
        idx = index if isinstance(index, jt.Var) else jt.array(index)
        if int(idx.numel()) > 0:
            return source.reshape(()).cast(result.dtype).clone()
        return result
    if dim < -rank or dim >= rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-rank}, {rank - 1}], but got {dim})"
        )
    d = dim + rank if dim < 0 else dim
    idx = index if isinstance(index, jt.Var) else jt.array(index)
    if d == 0:
        result[idx] = source
    else:
        slices = [slice(None)] * rank
        slices[d] = idx
        result[tuple(slices)] = source
    return result


def index_copy_(input, dim, index, source):
    """Copy rows/slices in place along ``dim`` (Torch inplace form)."""
    Var = jt.Var
    if type(dim) is not int:
        if isinstance(dim, bool):
            raise TypeError("index_copy_ expects an integer dimension")
        dim = _index_dim(dim)
    rank = input.ndim
    if not -rank <= dim < rank:
        raise IndexError(f"Dimension out of range for index_copy_: {dim}")
    no_grad = jt.flags.no_grad
    can_write = (no_grad and isinstance(input, Var) and isinstance(source, Var)
                 and isinstance(index, Var) and getattr(input, "_torch_data_owner", None) is None)
    native = (can_write and _native_cuda and jt.core.dispatch_context is _native_dispatch
              and type(input)._try_indexed_storage_write is _native_indexed_write)
    if native:
        if input._mem_ptr_now and not jt.core._state_capture_active():
            jt.graph_replay_barrier("an in-place storage update requires step capture")
        # The native path validates shapes before dispatch, without constructing Python tuples.
        if input._try_index_copy_inplace(dim, index, source):
            return input

    axis = dim % rank
    index = index if isinstance(index, Var) else jt.array(index)
    if dtype_name(index.dtype) not in _INTEGER_INDEX_DTYPES:
        raise RuntimeError("index_copy_ expects an int32 or int64 index")
    if index.ndim > 1:
        raise RuntimeError("index_copy_ expects a scalar or vector index")
    if source.ndim != rank:
        raise RuntimeError("index_copy_ source and destination must have the same rank")
    shape, src_shape = tuple(input.shape), tuple(source.shape)
    if src_shape[axis] != index.numel():
        raise RuntimeError("index_copy_ source length along dim must match the number of indices")
    if src_shape[:axis] != shape[:axis] or src_shape[axis + 1:] != shape[axis + 1:]:
        raise RuntimeError("index_copy_ source and destination must have the same slice shape")
    if not index.ndim:
        index = index.reshape((1,))
    if index.numel() and not index.is_meta:
        size = shape[axis]
        if _device_key(index)[0] == "cpu":
            if ((index < 0) | (index >= size)).any().item():
                raise IndexError(f"index_copy_ index out of bounds for dimension {axis} with size {size}")
        else:
            # Generic assignment wraps negatives. Send them to its upper-bound
            # check without synchronizing an accelerator index with the host.
            index = jt.ternary(index < 0, size, index)
    if can_write and not native:
        if jt.core.dispatch_context([input, index, source])[0] == "rocm":
            if (index.numel() == 1 and dtype_name(index.dtype) == "int64"
                    and source.dtype == input.dtype
                    and dtype_name(input.dtype) in ("float16", "bfloat16", "float32")
                    and not input._has_view_provenance()
                    and input._storage_is_contiguous()
                    and source._storage_is_contiguous()
                    and source.id != input.id
                    and source._view_base_id() != input.id
                    and input.device == index.device == source.device):
                if input._try_indexed_storage_write(source, [index], [axis]):
                    return input
                if not jt.core._state_capture_active():
                    indices = [slice(None)] * rank
                    indices[axis] = index
                    input[tuple(indices)] = source
                    return input
            recv = input._inplace_view_receiver()
            return input.copy_(index_copy(input if recv is None else recv, dim, index, source))
        if input._mem_ptr_now and not jt.core._state_capture_active():
            jt.graph_replay_barrier("an in-place storage update requires step capture")
        idx = index if index.is_contiguous() else index.contiguous()
        src = source if source.is_contiguous() else source.contiguous()
        if input._try_indexed_storage_write(src, [idx], [axis]):
            return input
    if no_grad or not (
        getattr(input, "requires_grad", False)
        or getattr(source, "requires_grad", False)
    ):
        slices = [slice(None)] * rank
        slices[axis] = index
        input[tuple(slices)] = source
        return input
    recv = input._inplace_view_receiver()
    return input.copy_(index_copy(input if recv is None else recv, dim, index, source))


_INTEGER_INDEX_DTYPES = ("int64", "int32")


def _wrap_axis_index(jt, ind, axis, axis_size, ref_tensor, flatten=True):
    if isinstance(ind, jt.Var):
        if _device_key(ind) != _device_key(ref_tensor):
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, {ref_tensor.device} and {ind.device}!"
            )
        coord = ind
    else:
        coord = jt.array(ind)
    dname = _canonical_dtype(coord.dtype)
    if dname not in _INTEGER_INDEX_DTYPES:
        raise IndexError("tensors used as indices must be long, int, byte or bool tensors")
    coord = coord.int64()
    if flatten:
        coord = coord.reshape((-1,))
    size = int(axis_size)
    if coord.numel() > 0:
        bad = (coord < -size) | (coord >= size)
        if bool(bad.any().item()):
            raise IndexError(
                f"index is out of bounds for dimension {axis} with size {size}"
            )
    return jt.ternary(coord < 0, coord + size, coord)


def _index_put_empty_anchor(jt, input_var, vals_var):
    """Preserve bitwise input values (including -0.0) while attaching a zero grad edge to vals."""
    class _IndexPutEmptyAnchor(jt.Function):
        def execute(self, x, v):
            self._v_shape = tuple(int(s) for s in v.shape)
            self._v_dtype = v.dtype
            self._v_is_diff = not v.is_stop_grad()
            out = x.copy()
            out.start_grad()
            return out

        def grad(self, grad_out):
            from jittor._core.var import device_scope_like
            grad_v = None
            if self._v_is_diff:
                with device_scope_like(grad_out, prefer_reference=True):
                    grad_v = jt.zeros(self._v_shape, dtype=self._v_dtype)
            return grad_out, grad_v

    return _IndexPutEmptyAnchor.apply(input_var, vals_var)


def index_put(input, indices, values, accumulate=False):
    """Return a clone with indexed values assigned using Torch semantics."""
    result = input.clone()
    return index_put_(result, indices, values, accumulate=accumulate)


def index_put_(input, indices, values, accumulate=False):
    """Assign indexed values in place using Torch's duplicate-safe path."""
    from . import (
        jt,
    )
    idx = tuple(indices) if isinstance(indices, (tuple, list)) else (indices,)
    if not accumulate:
        norm_idx = tuple(
            ind.bool()
            if isinstance(ind, jt.Var) and _canonical_dtype(ind.dtype) == "uint8"
            else ind
            for ind in idx
        )
        # Validate broadcasting before assigning so the public operation raises
        # the torch contract instead of a backend-specific setitem error.
        if isinstance(values, jt.Var):
            vshape = tuple(int(s) for s in values.shape)
        else:
            vshape = tuple(int(s) for s in jt.array(values).shape)
        if norm_idx and all(hasattr(ind, "shape") for ind in norm_idx):
            target_parts = []
            consumed = 0
            for ind in norm_idx:
                dtype = _canonical_dtype(ind.dtype)
                if dtype in ("bool", "uint8"):
                    count = int(ind.sum().item())
                    target_parts.append(count)
                    consumed += ind.ndim
                else:
                    target_parts.extend(int(s) for s in ind.shape)
                    consumed += 1
            target_parts.extend(int(s) for s in input.shape[consumed:])
            ishape = tuple(target_parts)
            try:
                _broadcast_pair_shape(vshape, ishape)
            except RuntimeError:
                raise RuntimeError(
                    "shape mismatch: value tensor of shape %s cannot be broadcast to indexing result of shape %s"
                    % (list(vshape), list(ishape)))
        input[norm_idx if len(norm_idx) > 1 else norm_idx[0]] = values
        return input
    if len(idx) == 0:
        return input
    from jittor._core.var import device_scope_like
    if isinstance(values, jt.Var):
        if _device_key(values) != _device_key(input):
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, {input.device} and {values.device}!"
            )
        vals = values
    else:
        with device_scope_like(input, prefer_reference=True):
            vals = jt.array(values).cast(input.dtype)
    shape = tuple(int(s) for s in input.shape)
    # Expand bool and uint8 masks along their consumed axes before per-axis integer validation.
    expanded_idx = []
    axis = 0
    with device_scope_like(input, prefer_reference=True):
        for ind in idx:
            if ind is None:
                raise NotImplementedError("index_put_(accumulate=True) with None placeholders")
            if isinstance(ind, jt.Var):
                if _device_key(ind) != _device_key(input):
                    raise RuntimeError(
                        f"Expected all tensors to be on the same device, but found at least two devices, {input.device} and {ind.device}!"
                    )
                cur = ind
            else:
                cur = jt.array(ind)
            dname = _canonical_dtype(cur.dtype)
            if dname in ("bool", "uint8"):
                mask_ndim = cur.ndim
                if mask_ndim == 0:
                    raise NotImplementedError("index_put_(accumulate=True) with 0-D mask")
                if axis + mask_ndim > input.ndim or tuple(int(s) for s in cur.shape) != shape[axis : axis + mask_ndim]:
                    raise IndexError(
                        f"The shape of the mask {list(cur.shape)} at index {axis} does not match the shape of the indexed tensor {list(shape)}"
                    )
                coords = jt.where(cur != 0 if dname == "uint8" else cur)
                if not isinstance(coords, (tuple, list)):
                    coords = (coords,)
                expanded_idx.extend(coords)
                axis += mask_ndim
            else:
                if axis >= input.ndim:
                    raise IndexError(f"too many indices for tensor of dimension {input.ndim}")
                expanded_idx.append(cur)
                axis += 1
    idx = tuple(expanded_idx)
    m = len(idx)
    wrapped = []
    idx_bshape = ()
    with device_scope_like(input, prefer_reference=True):
        for k, ind in enumerate(idx):
            coord = _wrap_axis_index(jt, ind, k, shape[k], input, flatten=False)
            wrapped.append(coord)
            idx_bshape = _broadcast_pair_shape(idx_bshape, tuple(coord.shape))
        lead_strides = [1] * m
        for k in range(m - 2, -1, -1):
            lead_strides[k] = lead_strides[k + 1] * shape[k + 1]
        lead_size = lead_strides[0] * shape[0]
        tail_shape = shape[m:]
        expected_val_shape = idx_bshape + tail_shape
        bval_shape = _broadcast_pair_shape(tuple(vals.shape), expected_val_shape)
        if bval_shape != expected_val_shape:
            raise RuntimeError(
                f"shape mismatch: value tensor of shape {list(vals.shape)} cannot be broadcast to indexing result of shape {list(expected_val_shape)}"
            )
        needs_grad = not jt.flags.no_grad and (
            getattr(input, "requires_grad", False)
            or getattr(vals, "requires_grad", False)
        )
        if 0 in expected_val_shape:
            if needs_grad:
                recv = input._inplace_view_receiver()
                input.copy_(_index_put_empty_anchor(jt, input if recv is None else recv, vals))
            return input
        linear = None
        for k, coord in enumerate(wrapped):
            if tuple(coord.shape) != idx_bshape:
                coord = jt.broadcast(coord, idx_bshape)
            term = coord * lead_strides[k]
            linear = term if linear is None else linear + term
        if tuple(vals.shape) != expected_val_shape:
            vals = jt.broadcast(vals, expected_val_shape)
        flat_linear = linear.reshape((-1,))
        flat_vals = vals.reshape((int(flat_linear.shape[0]),) + tail_shape)
        recv = input._inplace_view_receiver()
        flat_input = (input if recv is None else recv).reshape((lead_size,) + tail_shape)
        updated = flat_input.index_add(0, flat_linear, flat_vals).reshape(shape)
    if needs_grad:
        input.copy_(updated)
    else:
        from ..tensor.method_api import _ip
        _ip(input, updated)
    return input
