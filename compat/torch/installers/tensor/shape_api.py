"""Stable Torch shape and reduction adapters using native Tensor operations."""
from ..._dispatch_mode import _active_threads
from ...context import get_install_context
from . import jt, np, dtype, _jittor_dtype_name, _dtype_to_str, _diff, _trapz, nn
from .method_api import _ip, _tensor_pow
from ...amp import _autocast_fp32_call

_TENSOR_TYPE = None
_NATIVE_SUM = None
from jittor.backends.cuda.kernels.indexing.index_add_cuda import (
    try_index_add_inplace_cuda as _try_index_add_inplace_cuda,
)

from importlib import import_module
from jittor.ops.shape_ops import diagonal
from ...fidelity import Fidelity, register_fidelity

# _install_reductions publishes the same module-level owner for both spellings.
# Resolve it before installation so Tensor and module calls share the native view.
import_module(__package__).diagonal = diagonal
for _api in ("torch.diagonal", "torch.Tensor.diagonal"):
    register_fidelity(
        _api, diagonal, Fidelity.APPROXIMATE,
        "Torch re-exports the native shared-storage diagonal view for non-negative strides.",
    )


def _torch_view_base(self):
    return self._view_base_object()


def _permutation_view(input, axes):
    # This primitive asks for a physical view while constructing the native
    # op under the GIL. No Python flag scope spans dispatch or lazy loading,
    # and no intermediate AD target is removed by transpose composition.
    result = input._storage_permute(jt.NanoVector(axes))
    result._set_transpose_view_of(input, jt.NanoVector(axes))
    return result


def _unbind_bindings(owner, tensor_type):
    make_fast = getattr(jt.core, "_make_fast_unbind", None)
    if make_fast is None:
        return _torch_unbind, _torch_unbind

    def split(input, length, axis):
        return owner.split(input, [1] * length, dim=axis)

    fast = make_fast(_torch_unbind, tensor_type, split)

    # A PyCFunction with dispatcher state does not bind a Tensor as self.
    def unbind(input, dim=0):
        return fast(input, dim)

    return fast, unbind


def _torch_unbind(input, dim=0):
    """Return slices along the axis; share split backward when autograd tracks input."""
    if getattr(input, "is_nested", False) and hasattr(input, "unbind"):
        return input.unbind(dim)
    from jittor._core.var import _transpose_axis

    rank = input.ndim
    if not rank:
        raise IndexError("unbind requires a tensor with at least one dimension")
    axis = _transpose_axis(dim, rank, 0)
    length = int(input.shape[axis])
    if not length:
        return ()
    if getattr(input, "requires_grad", False) and not jt.flags.no_grad:
        # Share one native multi-output split backward instead of building a
        # full-input setitem-gradient graph per independently indexed slice.
        owner = get_install_context(jt).target_namespace
        return tuple(part.squeeze(axis) for part in owner.split(input, [1] * length, dim=axis))
    prefix = (slice(None),) * axis
    # The native CUDA unbind can copy several slices in one launch. Torch
    # exposes a view even for large slices whose innermost stride is > 1.
    return tuple(input[prefix + (index,)] for index in range(length))


def _torch_permute(input, *dims, **kwargs):
    if kwargs:
        if set(kwargs) != {'dims'} or dims:
            raise TypeError('permute expects one dims sequence or positional dimensions')
        dims = kwargs['dims']
    elif len(dims) == 1 and isinstance(dims[0], (tuple, list, jt.NanoVector)):
        dims = dims[0]
    if _FAST_STORAGE_PERMUTE is not None:
        result = _FAST_STORAGE_PERMUTE(input, dims)
        if result is not None:
            return result
    from jittor._core.var import _transpose_permutation
    axes = _transpose_permutation(dims, input.ndim, input.shape)
    return _permutation_view(input, axes)


def _torch_transpose(input, *dims, **kwargs):
    if getattr(input, "_torch_wrapper_meta", None) is not None and len(dims) == 2 and not kwargs:
        from ...wrapper_subclass import _w_transpose
        return _w_transpose(input, dims[0], dims[1])
    if not kwargs and _FAST_STORAGE_TRANSPOSE is not None:
        result = _FAST_STORAGE_TRANSPOSE(input, dims)
        if result is not None:
            return result
    from jittor._core.var import _transpose_axis
    if kwargs:
        if set(kwargs) - {'dim0', 'dim1'} or len(dims) > 2:
            raise TypeError('transpose expects dim0 and dim1')
        values = dict(zip(('dim0', 'dim1'), dims))
        if values.keys() & kwargs.keys():
            raise TypeError('transpose received a dimension more than once')
        values.update(kwargs)
        if set(values) != {'dim0', 'dim1'}:
            raise TypeError('transpose expects dim0 and dim1')
        dims = (values['dim0'], values['dim1'])
    # Native NN implementations also use the permutation spelling on Tensor
    # inputs. Preserve that existing extension, through the same native view.
    if not dims:
        return _torch_permute(input, tuple(reversed(range(input.ndim))))
    if len(dims) == 1 and isinstance(dims[0], (tuple, list, jt.NanoVector)):
        return _torch_permute(input, dims[0])
    if len(dims) > 2:
        return _torch_permute(input, dims)
    if len(dims) != 2:
        raise TypeError('transpose expects dim0 and dim1')
    ndim = input.ndim
    first = _transpose_axis(dims[0], max(ndim, 1), 1)
    second = _transpose_axis(dims[1], max(ndim, 1), 2)
    axes = list(range(ndim))
    if ndim:
        axes[first], axes[second] = axes[second], axes[first]
    return _permutation_view(input, axes)


def _torch_t(input):
    if _active_threads:
        from ...wrapper_subclass import dispatch_public_op
        handled, result = dispatch_public_op("t", (input,), {}, _torch_t)
        if handled:
            return result
    if getattr(input, "_torch_wrapper_meta", None) is not None:
        from ...wrapper_subclass import _w_t
        return _w_t(input)
    if input.ndim > 2:
        raise RuntimeError('t() expects a tensor with <= 2 dimensions')
    axes = (1, 0) if input.ndim == 2 else tuple(range(input.ndim))
    return _permutation_view(input, axes)


def _torch_t_(self):
    if self.ndim > 2:
        raise RuntimeError(
            f"t_() expects a tensor with <= 2 dimensions, but self is {self.ndim}D"
        )
    view = self if self.ndim < 2 else _torch_t(self)
    return self._apply_inplace_view(view)


def _torch_transpose_(self, dim0, dim1):
    view = _torch_transpose(self, dim0, dim1)
    return self._apply_inplace_view(view)


def _torch_squeeze_(self, dim=None):
    view = self.squeeze() if dim is None else self.squeeze(dim)
    is_0d = bool(getattr(view, "_torch_0d", False))
    self._apply_inplace_view(view)
    self._torch_0d = is_0d
    return self


def _torch_unsqueeze_(self, dim):
    view = self.unsqueeze(dim)
    is_0d = bool(getattr(view, "_torch_0d", False))
    self._apply_inplace_view(view)
    self._torch_0d = is_0d
    return self

_SIZE_CLS = None

def _torch_size(self, dim=None):
    if dim is not None:
        nd = len(self.shape)
        idx = int(dim)
        if idx < 0:
            idx += nd
        if idx < 0 or idx >= nd:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {dim})"
                if nd > 0 else f"Dimension specified as {dim} but tensor has no dimensions"
            )
        return self.shape[idx]
    size_cls = _SIZE_CLS
    if size_cls is not None:
        return size_cls(self.shape)
    _context = get_install_context(jt)
    _native = _context.state["tensor_shape_api"]
    _Size = _native['_Size']
    return _Size(self.shape)


def _dtype_itemsize_name(ds):
    d = dtype._registry.get(ds)
    if d is not None:
        return d.itemsize
    return dtype(ds).itemsize


def _bitcast(self, dt):
    import numpy as _np
    if True:
        _np_view_of = {"bool": _np.bool_, "uint8": _np.uint8, "int8": _np.int8, "uint16": _np.uint16,
                       "int16": _np.int16, "uint32": _np.uint32, "int32": _np.int32,
                       "uint64": _np.uint64, "int64": _np.int64,
                       "float16": _np.float16, "bfloat16": _np.uint16,
                       "float32": _np.float32, "float64": _np.float64}
    ds = getattr(dt, "name", str(dt)).replace("torch.", "")
    itemsize = getattr(dt, "itemsize", None)
    itemsize = itemsize if isinstance(itemsize, int) else _dtype_itemsize_name(ds)
    old_itemsize = getattr(getattr(self, "dtype", None), "itemsize", None)
    if old_itemsize is None:
        old_itemsize = _dtype_itemsize_name(_jittor_dtype_name(self.dtype))
    shape = list(self.shape)
    if len(shape) == 0:
        if old_itemsize != itemsize:
            raise RuntimeError("view(dtype) cannot change itemsize on a scalar tensor")
    else:
        last_bytes = int(shape[-1]) * int(old_itemsize)
        if itemsize <= 0 or last_bytes % int(itemsize) != 0:
            raise RuntimeError("view(dtype) requires the last dimension to be byte-compatible")
        shape[-1] = last_bytes // int(itemsize)
    reinterpret_view = getattr(jt, "reinterpret_view", None)
    npd = _np_view_of.get(ds, _np.uint8)
    if reinterpret_view is not None and ds in _np_view_of:
        result = reinterpret_view(self, shape, ds)
        return result._set_dtype_view_of(self)
    return jt.array(_np.ascontiguousarray(self._jt_host_numpy()).view(npd))


#: `src/bindings/pyjt/py_compat_fast.h`'s `_fast_view`, once the tensor
#: installer has bound it: a dense tensor reshaped by integer sizes, without
#: the frames. None answers for everything else.
_FAST_VIEW = None
_FAST_STORAGE_TRANSPOSE = None
_FAST_STORAGE_PERMUTE = None


_MISSING_SHAPE = object()


def reshape(input, shape=_MISSING_SHAPE, **kwargs):
    """Top-level ``torch.reshape(input, shape)`` with strict keyword validation."""
    if shape is _MISSING_SHAPE:
        raise TypeError('reshape() missing 1 required positional arguments: "shape"')
    if kwargs:
        bad = next(iter(kwargs))
        raise TypeError(f"reshape() got an unexpected keyword argument {bad!r}")
    if type(input) not in (_TENSOR_TYPE, jt.Var):
        from ...wrapper_subclass import dispatch_torch_function, dispatch_public_op
        from ...tensor_state import compatibility_owner
        g = compatibility_owner(jt)
        handled, res = dispatch_torch_function(g.reshape, (input, shape), {})
        if handled:
            return res
        handled, res = dispatch_public_op("reshape", (input, shape), {})
        if handled:
            return res
    if not isinstance(shape, (tuple, list, jt.NanoVector)):
        raise TypeError(
            f"reshape(): argument 'shape' (position 2) must be tuple of ints, not {type(shape).__name__}"
        )
    return input.reshape(shape)


def _torch_reshape(self, *shape, **_kw):
    flat_shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if not _kw and flat_shape and -1 in flat_shape and self.numel() == 0:
        raise RuntimeError(f"cannot reshape tensor of 0 elements into shape {list(flat_shape)} because the unspecified dimension size -1 can be any value and is ambiguous")
    if not _kw:
        d = getattr(self, "__dict__", None)
        if not d or "_torch_wrapper_meta" not in d:
            if _FAST_VIEW is not None:
                out = _FAST_VIEW(self, shape)
                if out is not None:
                    return out
        elif d["_torch_wrapper_meta"] is not None:
            from ...wrapper_subclass import _w_reshape
            return _w_reshape(self, *shape)
    return _reshape_or_view(self, shape, _kw, allow_copy=True)


def _torch_view(self, *shape, **_kw):
    if not _kw:
        d = getattr(self, "__dict__", None)
        if not d or "_torch_wrapper_meta" not in d:
            if _FAST_VIEW is not None:
                out = _FAST_VIEW(self, shape)
                if out is not None:
                    return out
        elif d["_torch_wrapper_meta"] is not None:
            from ...wrapper_subclass import _w_view
            return _w_view(self, *shape)
    return _reshape_or_view(self, shape, _kw, allow_copy=False)


def _can_view_strides(old_shape, old_strides, new_shape):
    """Match src/ops/composite/reshape_op.cc stride-view check without throwing."""
    nd = len(old_shape)
    if nd == 0:
        return True
    vd = len(new_shape) - 1
    chunk_stride = old_strides[nd - 1]
    old_count = 1
    new_count = 1
    for d in range(nd - 1, -1, -1):
        old_count *= old_shape[d]
        if d and (old_shape[d - 1] == 1 or old_strides[d - 1] == old_count * chunk_stride):
            continue
        while vd >= 0 and (new_count < old_count or new_shape[vd] == 1):
            new_count *= new_shape[vd]
            vd -= 1
        if new_count != old_count:
            return False
        if d:
            chunk_stride = old_strides[d - 1]
        old_count = 1
        new_count = 1
    return vd == -1


def _resolve_reshape_target(self, shape):
    target = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list, jt.NanoVector)) else shape
    out = []
    infer = -1
    known = 1
    for i, s in enumerate(target):
        if isinstance(s, int):
            v = s
        elif isinstance(s, jt.Var):
            v = int(s.item())
        else:
            return None
        if v == -1:
            if infer >= 0:
                return None
            infer = i
            out.append(-1)
        elif v < 0:
            return None
        else:
            known *= v
            out.append(v)
    total = int(self.numel())
    if infer >= 0:
        if known == 0 or total % known != 0:
            return None
        out[infer] = total // known
    elif known != total:
        return None
    return tuple(out)


def _view_invalid_combo(shape, _kw):
    parts = [type(a).__name__ for a in shape]
    for k, v in _kw.items():
        v_name = "torch.dtype" if isinstance(v, dtype) else type(v).__name__
        parts.append(f"{k}={v_name}")
    got = ", ".join(parts) + (", " if not shape and _kw else "")
    return TypeError(
        f"view() received an invalid combination of arguments - got ({got}), but expected one of:\n"
        f" * (torch.dtype dtype)\n"
        f" * (tuple of ints size)"
    )


def _reshape_or_view(self, shape, _kw, *, allow_copy):
    if not _kw and shape and _FAST_VIEW is not None:
        out = _FAST_VIEW(self, shape)
        if out is not None:
            return out
    # torch's `.view(dtype)` / `.view(dtype=...)` REINTERPRETS the bytes as
    # another dtype (bitcast), e.g. weight.view(torch.uint8) for byte-packing
    # in vLLM weight transfer. The native reinterpret_view preserves the byte
    # storage and rescales valid non-contiguous strides into the new dtype.
    # (NB: 'dtype' the kwarg must not shadow the `dtype` class used below.)
    _context = get_install_context(jt)
    _native = _context.state["tensor_shape_api"]
    _orig_reshape = _native['_orig_reshape']
    if allow_copy:
        if not shape:
            if "shape" not in _kw:
                raise TypeError('reshape() missing 1 required positional arguments: "shape"')
            kw = dict(_kw)
            _named = kw.pop("shape")
            if kw:
                bad = next(iter(kw))
                raise TypeError(f"reshape() got an unexpected keyword argument {bad!r}")
            if not isinstance(_named, (jt.NanoVector, tuple, list)):
                raise TypeError(
                    f"reshape(): argument 'shape' must be tuple of ints, not {type(_named).__name__}"
                )
            shape = (tuple(int(s.item()) if isinstance(s, jt.Var) else int(s) for s in _named),)
        else:
            if "shape" in _kw:
                raise TypeError("reshape() got multiple values for argument 'shape'")
            if _kw:
                bad = next(iter(_kw))
                raise TypeError(f"reshape() got an unexpected keyword argument {bad!r}")
            if len(shape) == 1 and isinstance(shape[0], dtype):
                raise TypeError(
                    "reshape(): argument 'shape' (position 1) must be tuple of ints, not torch.dtype"
                )
        flat_shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        if -1 in flat_shape and self.numel() == 0:
            raise RuntimeError(
                f"cannot reshape tensor of 0 elements into shape {list(flat_shape)} "
                "because the unspecified dimension size -1 can be any value and is ambiguous"
            )
    else:
        if _kw:
            if not shape and len(_kw) == 1 and "dtype" in _kw:
                _dt = _kw["dtype"]
                if not isinstance(_dt, dtype):
                    raise _view_invalid_combo(shape, _kw)
                return _bitcast(self, _dt)
            if not shape and len(_kw) == 1 and "size" in _kw:
                _named = _kw["size"]
                if not isinstance(_named, (jt.NanoVector, tuple, list)):
                    raise _view_invalid_combo(shape, _kw)
                shape = (tuple(int(s.item()) if isinstance(s, jt.Var) else int(s) for s in _named),)
            else:
                raise _view_invalid_combo(shape, _kw)
        elif not shape:
            raise _view_invalid_combo(shape, _kw)
        elif len(shape) == 1 and isinstance(shape[0], dtype):
            return _bitcast(self, shape[0])
    if len(shape) == 1 and isinstance(shape[0], tuple) and type(shape[0]) is not tuple:
        shape = (tuple(int(s) for s in shape[0]),)
    if shape and not self._storage_is_contiguous():
        resolved = _resolve_reshape_target(self, shape)
        if resolved is not None and int(self.numel()) > 0:
            if not _can_view_strides(tuple(self.shape), tuple(self._storage_strides()), resolved):
                if allow_copy:
                    return jt.ops.reshape(self.contiguous(), resolved)
                if hasattr(self, "_has_conj_in_view") and self._has_conj_in_view():
                    raise RuntimeError(
                        "view size is not compatible with input tensor's size and stride "
                        "(at least in one dimension spans across two contiguous subspaces). "
                        "Use .reshape(...) instead."
                    )
    try:
        return _orig_reshape(self, *shape)
    except RuntimeError as error:
        # torch's `reshape` is "a view when possible, otherwise a copy"; the
        # native reshape implements only the view half, so a non-contiguous
        # input -- a permuted tensor, or the transposed layout `repeat` builds
        # -- has to be materialized before the view can be taken.
        if not allow_copy or "call contiguous() first" not in str(error):
            raise
    # This allocation is a copy boundary, not a public view of a hidden
    # Python temporary. Build the same native reshape producer directly;
    # the graph owns the contiguous input and its real backward edge.
    target = shape
    if len(target) == 1 and isinstance(target[0], (tuple, list, jt.NanoVector)):
        target = target[0]
    target = tuple(int(s.item()) if isinstance(s, jt.Var) else int(s) for s in target)
    return jt.ops.reshape(self.contiguous(), target)


def _norm_reduce_kw(a, k):
    d = None
    if "axis" in k:
        d = k.pop("axis")
    if "dim" in k:
        d = k.pop("dim")
    if "dims" in k:
        d = k.pop("dims")
    if d is None and len(a) >= 1:
        if isinstance(a[0], (tuple, list)):
            d = a[0]
            a = a[1:]
        elif type(a[0]) is int:
            d = a[0]
            a = a[1:]
        elif isinstance(a[0], str):
            raise RuntimeError("Invalid name: %r" % a[0])
        elif isinstance(a[0], (bool, float, np.generic)):
            raise TypeError("reduction dim must be an integer or tuple of integers")
    keep = k.pop("keepdim", k.pop("keepdims", None))
    if keep is not None and type(keep) is not bool:
        raise TypeError("keepdim must be a bool")
    if keep is None and d is not None and len(a) >= 1 and type(a[0]) is bool:
        keep = a[0]
        a = a[1:]
    if d is None and keep is not None:
        raise TypeError("reduction received keepdim without dim")
    if d is not None:
        if isinstance(d, (tuple, list)):
            for value in d:
                if type(value) is str:
                    raise RuntimeError("Invalid name: %r" % value)
                if type(value) is not int:
                    raise TypeError("reduction dim must be an integer")
            dims = tuple(d)
            k["dims"] = dims
        elif type(d) is str:
            raise RuntimeError("Invalid name: %r" % d)
        elif type(d) is not int:
            raise TypeError("reduction dim must be an integer")
        elif keep is not None:
            k["dims"] = (d,)
        else:
            k["dim"] = d
    if keep is not None:
        k["keepdims"] = keep
    return a, k


_PROMOTE_TO_INT64 = ("bool", "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64")


def _invalid_reduction_out(name, args, kwargs, *, module=False):
    # NumPy calls tensor methods with out=None even for implicit outputs.
    from ...types import _argument_type_name
    parts = [_argument_type_name(v) for v in args]
    keys = list(reversed(kwargs))
    # Torch's parser reports NumPy mean's three keywords in this order.
    if keys == ["out", "dtype", "axis"]:
        keys = ["dtype", "out", "axis"]
    parts.extend(f"{key}={_argument_type_name(kwargs[key])}" for key in keys)
    got = ", ".join(parts) + ("" if args else ", ")
    dims = ("int", "name") if name == "prod" else ("tuple of ints", "tuple of names")
    prefix = "Tensor input, " if module else ""
    extra = ", Tensor out = None" if module else ""
    detail = ""
    if not args and len(keys) == 2:
        detail = f"      didn't match because some of the keywords were incorrect: {', '.join(keys)}\n"
    raise TypeError(
        f"{name}() received an invalid combination of arguments - got ({got}), but expected one of:\n"
        f" * ({prefix}*, torch.dtype dtype = None)\n{detail}"
        + "".join(f" * ({prefix}{dim} dim, bool keepdim = False, *, torch.dtype dtype = None{extra})\n"
                  for dim in dims))


def _torch_var_sum(self, *a, **k):
    if _active_threads or (type(self) is not _TENSOR_TYPE
                           and getattr(type(self), "_torch_wrapper_protocol_installed", False)):
        from ...wrapper_subclass import dispatch_public_op
        handled, result = dispatch_public_op("sum", (self,) + a, k, get_install_context(jt).target_namespace.sum)
        if handled:
            return result
    if not a and not k:
        # Preserve the no-argument fast path, including integer accumulation.
        if _jittor_dtype_name(self.dtype) not in _PROMOTE_TO_INT64:
            return _autocast_fp32_call(_NATIVE_SUM, self)
        dt = "int64"
    else:
        if "out" in k:
            _invalid_reduction_out("sum", a, k)
        dt = k.pop("dtype", None)
        a, k = _norm_reduce_kw(a, k)
        dt = _reduction_target("sum", self, a, dt, None)
    return _sum_impl(self, a, k, dt, None)


def _sum_impl(self, a, k, dt, out):
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("sum", out, inputs=(self,))
    if dt is not None:
        self = self.cast(dt)
    ndim = self.ndim
    if ndim == 0 and ("dim" in k or "dims" in k):
        # Torch accepts dim 0/-1 on a scalar (it is the only axis); jittor's
        # reduce rejects every dim on a 0-D Var. torchmetrics reduces 0-D
        # statistics this way.
        requested = k.get("dim", k.get("dims"))
        _validate_scalar_reduce_dims(requested)
        result = self.clone()
        if out is not None:
            return _write_tensor_out(out, result, "sum", inputs=(self,))
        return result
    if out is None and dt is None and ndim == 4 and jt.flags.no_grad:
        if (a == (-1,) and not k) or (not a and k == {"dim": -1}):
            from jittor.backends.cuda.kernels.nn.grid_sample_cuda import try_reduce_sampled_grids

            fused = try_reduce_sampled_grids(self)
            if fused is not None:
                return fused
    result = _autocast_fp32_call(_NATIVE_SUM, self, *a, eligible=dt is None and out is None, **k)
    if dt is not None and _jittor_dtype_name(result.dtype) != dt:
        result = result.cast(dt)
    if out is not None:
        return _write_tensor_out(out, result, "sum", inputs=(self,))
    return result


def _torch_sum(input, *a, **k):
    if "out" in k and isinstance(input, jt.Var):
        if not a and "dim" not in k and "axis" not in k:
            _invalid_reduction_out("sum", (input,), k, module=True)
        out = k.pop("out")
        if out is not None:
            from ..core import _check_out_autograd
            _check_out_autograd("sum", out, inputs=(input,))
        dt = k.pop("dtype", None)
        a, k = _norm_reduce_kw(a, k)
        return _sum_impl(input, a, k, _reduction_target("sum", input, a, dt, out), out)
    # Only a native holder can use the dense reduction descriptor.
    if type(input) is _TENSOR_TYPE:
        return _TENSOR_TYPE.sum(input, *a, **k)
    if isinstance(input, jt.Var):
        return _torch_var_sum(input, *a, **k)
    if getattr(input, "is_nested", False) and hasattr(input, "sum"):
        return input.sum(*a, **k)
    if getattr(input, "is_sparse", False) and hasattr(input, "sum"):
        return input.sum(*a, **k)
    native = get_install_context(jt).state['tensor_shape_api']
    return native['_orig_module_sum'](input, *a, **k)


def _torch_mean(input, *a, **k):
    """torch.mean with torch's dim, dtype, out, and 0-D scalar semantics."""
    _context = get_install_context(jt)
    Var = _context.state["Var"]
    if "out" in k and isinstance(input, jt.Var):
        out = k.pop("out")
        return _mean_impl(input, a, k, out)
    if type(input) is Var:
        return Var.mean(input, *a, **k)
    _orig_module_mean = _context.state["tensor_shape_api"]['_orig_module_mean']
    if isinstance(input, (Var, jt.Var)):
        return _method_mean(input, *a, **k)
    return _orig_module_mean(input, *a, **k)


def _index_add_inplace(self, dim, index, source, *, alpha=1):
    from ..op_contracts import _validate_index_add_contract
    _validate_index_add_contract((self, dim, index, source), {})
    if jt.flags.no_grad and not jt.flags.amp_reg and self.placement_backend == 1:
        fast = _try_index_add_inplace_cuda(self, dim, index, source, alpha=alpha)
        if fast is not None:
            return fast
    _dt = str(self.dtype).replace("torch.", "")
    if (jt.compiler.has_acl and jt.flags.use_cuda
            and isinstance(index, jt.Var) and isinstance(source, jt.Var)
            and bool(getattr(self, "is_cuda", False))
            and bool(getattr(index, "is_cuda", False))
            and bool(getattr(source, "is_cuda", False))
            and not jt.flags.amp_reg
            and index.ndim == 1 and self.ndim == source.ndim
            and self.dtype == source.dtype
            and _dt in ("float32", "float16", "bfloat16", "int32", "int64")):
        d = int(dim) + self.ndim if int(dim) < 0 else int(dim)
        if (0 <= d < self.ndim and int(source.shape[d]) == int(index.shape[0])
                and all(int(source.shape[a]) == int(self.shape[a]) for a in range(self.ndim) if a != d)):
            if int(index.shape[0]) == 0:
                return self
            src = source if alpha == 1 else (source * alpha).cast(self.dtype)
            idx = index if _jittor_dtype_name(index.dtype) in ("int32", "int64") else index.cast("int32")
            from jittor.backends.acl.kernels.ops.gather_scatter_op import IndexAddACL
            if jt.flags.no_grad or (self.is_stop_grad() and src.is_stop_grad()):
                res = IndexAddACL._emit(self.contiguous(), d, idx.contiguous(), src.contiguous())
            else:
                res = IndexAddACL()(self.contiguous(), d, idx.contiguous(), src.contiguous())
            return _ip(self, res)
    # Through the Tensor in-place owner, not the native `index_add_`: that one
    # assigns without the requires-grad bookkeeping, so the written sources
    # dropped out of the graph whenever the target did not already require grad.
    from .method_api import _inplace_view_input
    return _ip(
        self,
        _inplace_view_input(self).index_add(dim, index, source, alpha=alpha),
    )


def _index_fill_inplace(self, dim, index, value):
    from .method_api import _inplace_view_input
    return _ip(
        self,
        _inplace_view_input(self).index_fill(dim, index, value),
    )


def _scatter_inplace(self, dim, index, src=None, reduce=None, *, value=None):
    if src is None:
        if value is None:
            raise TypeError("scatter_() missing required argument 'src' or 'value'")
        src = value
    elif value is not None:
        raise TypeError("scatter_() received both 'src' and 'value'")
    if (type(dim) is int
            and (reduce is None or (type(reduce) is str and reduce in ("void", "add")))):
        rocm_eager = getattr(jt.core, "_rocm_eager_scatter_inplace", None)
        if rocm_eager is not None and -(1 << 63) <= dim < (1 << 63):
            res = rocm_eager(self, dim, index, src, reduce == "add")
            if res is not None:
                return res
        cuda_eager = getattr(jt.core, "_cuda_eager_scatter_inplace", None)
        if cuda_eager is not None and -2147483648 <= dim <= 2147483647:
            res = cuda_eager(self, dim, index, src, reduce == "add")
            if res is not None:
                return res
    from .method_api import _inplace_view_input
    recv = _inplace_view_input(self)
    if (reduce == "multiply" and not jt.flags.no_grad
            and (self.requires_grad
                 or (isinstance(src, jt.Var) and src.requires_grad))):
        recv = recv.clone()
    return _ip(
        self,
        recv.scatter(dim, index, src, reduce=reduce),
    )


def _scatter_add_inplace(self, dim, index, src):
    if type(dim) is int:
        rocm_eager = getattr(jt.core, "_rocm_eager_scatter_inplace", None)
        if rocm_eager is not None and -(1 << 63) <= dim < (1 << 63):
            res = rocm_eager(self, dim, index, src, True)
            if res is not None:
                return res
        cuda_eager = getattr(jt.core, "_cuda_eager_scatter_inplace", None)
        if cuda_eager is not None and -2147483648 <= dim <= 2147483647:
            res = cuda_eager(self, dim, index, src, True)
            if res is not None:
                return res
    from .method_api import _inplace_view_input
    return _ip(
        self,
        _inplace_view_input(self).scatter(dim, index, src, reduce="add"),
    )


def _scatter_reduce_inplace(self, dim, index, src, reduce, include_self=True):
    from .method_api import _inplace_view_input
    recv = _inplace_view_input(self)
    if not jt.flags.no_grad and (
        self.requires_grad
        or (isinstance(src, jt.Var) and src.requires_grad)
    ):
        recv = recv.clone()
    return _ip(
        self,
        recv.scatter_reduce(dim, index, src, reduce, include_self=include_self),
    )



def _validate_scalar_reduce_dims(requested):
    dims = requested if isinstance(requested, (tuple, list)) else (requested,)
    seen = False
    for dim in dims:
        d = int(dim)
        if d not in (0, -1):
            raise IndexError(
                "Dimension out of range (expected to be in range of [-1, 0], "
                "but got %d)" % d)
        if seen:
            raise RuntimeError("dim 0 appears multiple times in the list of dims")
        seen = True


def _plain_reduce(name, self, *a, **k):
    orig = get_install_context(jt).state["tensor_shape_api"]["reductions"][name]
    a, k = _norm_reduce_kw(a, k)
    if name == "mean":
        # Native mean constructs a divisor and broadcasts it. Keep that
        # helper storage-free even when CUDA is the ambient backend.
        if self._is_meta:
            from jittor._core.var import device_scope_like
            with device_scope_like(self, prefer_reference=True):
                return orig(self, *a, **k)
        # The common full-tensor reduction has no dtype, dimension, out or
        # autocast policy to resolve. Calling the native reduction directly
        # avoids the adapter's policy probe and keyword reconstruction while
        # retaining the general path for every other overload.
        if not a and not k and self.ndim > 0:
            dt = _jittor_dtype_name(self.dtype)
            if dt.startswith(("float", "bfloat", "complex")):
                return orig(self)
        # Preserve the dtype selected by mean (including explicit dtype/out).
        # Narrowing the divisor also rounds every incoming gradient.
        return _autocast_fp32_call(orig, self, *a, eligible=False, **k)
    return orig(self, *a, **k)


def _anyall_reduce(name, self, dim=None, keepdim=False, *, axis=None,
                   dims=None, keepdims=None):
    from ..numerical.reductions import _reduce_alias

    orig = get_install_context(jt).state["tensor_shape_api"]["reductions"][name]
    if dims is not None:
        dim = dims
    return _reduce_alias(orig, self, dim, keepdim, axis=axis, keepdims=keepdims,
                         _is_all=(name == "all"))


def _axis_reduce(name, self, *a, **k):
    orig = get_install_context(jt).state["tensor_shape_api"]["reductions"][name]
    if name in ("amax", "amin"):
        if "dtype" in k:
            raise TypeError("%s() got an unexpected keyword argument 'dtype'" % name)
        out = k.pop("out", None)
        k_copy = dict(k)
        raw_dim = k_copy.get("dim", k_copy.get("axis", k_copy.get("dims", a[0] if a else None)))
        if raw_dim is not None:
            if isinstance(raw_dim, (tuple, list)):
                for item in raw_dim:
                    if isinstance(item, bool) or type(item) is not int:
                        raise TypeError(
                            "%s(): argument 'dim' must be tuple of ints, not %s"
                            % (name, type(item).__name__)
                        )
            elif isinstance(raw_dim, bool) or type(raw_dim) is not int:
                raise TypeError(
                    "%s(): argument 'dim' must be tuple of ints, not %s"
                    % (name, type(raw_dim).__name__)
                )
        if out is not None:
            from ..core import _check_out_autograd, _write_tensor_out
            _check_out_autograd(name, out, inputs=(self,))
        a, k = _norm_reduce_kw(a, k_copy)
        result = orig(self, *a, **k)
        if out is not None:
            return _write_tensor_out(out, result, name, inputs=(self,))
        return result
    if "axis" in k:
        k["dim"] = k.pop("axis")
    return orig(self, *a, **k)


def _reduction_dtype(name, requested):
    if (not isinstance(requested, dtype)
            and not any(requested is scalar for scalar in (bool, int, float, complex))):
        raise TypeError("%s(): argument 'dtype' must be torch.dtype" % name)
    return 'complex128' if requested is complex else _dtype_to_str(requested)


def _reduction_target(name, x, args, requested, out):
    """Resolve a public Torch dtype before casting or touching the output."""
    if args:
        dim = args[0]
        if isinstance(dim, (dtype, type)):
            raise TypeError(f"{name}(): dtype must be specified by keyword")
        if isinstance(dim, str):
            raise RuntimeError(f"{name}(): dimension name {dim!r} not found")
    target = None if requested is None else _reduction_dtype(name, requested)
    if name == "mean":
        # An explicit dtype can convert integral inputs. An out buffer cannot.
        compute = _jittor_dtype_name(x.dtype) if target is None else target
        if not compute.startswith(("float", "bfloat", "complex")):
            raise RuntimeError(
                "mean(): could not infer output dtype. Input or optional dtype "
                f"must be floating point or complex. Got: {compute}")
    if out is not None:
        result = _jittor_dtype_name(out.dtype)
        if target is not None and target != result:
            raise RuntimeError(f"{name}(): dtype must match the dtype of out")
        if name == "mean" and not result.startswith(("float", "bfloat", "complex")):
            raise RuntimeError("mean(): out must have floating point or complex dtype")
        return result
    if target is None and name != "mean" and _jittor_dtype_name(x.dtype) in _PROMOTE_TO_INT64:
        return "int64"
    return target


def _method_mean(self, *a, **k):
    if _active_threads or (type(self) is not _TENSOR_TYPE
                           and getattr(type(self), "_torch_wrapper_protocol_installed", False)):
        from ...wrapper_subclass import dispatch_public_op
        handled, result = dispatch_public_op("mean", (self,) + a, k, get_install_context(jt).target_namespace.mean)
        if handled:
            return result
    if "out" in k:
        _invalid_reduction_out("mean", a, k)
    return _mean_impl(self, a, k, None)


def _mean_impl(self, a, k, out):
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("mean", out, inputs=(self,))
    # torch casts the input before reducing when dtype is supplied. The native
    # reduction has no dtype keyword, and passing it through raises TypeError.
    target = _reduction_target("mean", self, a, k.pop("dtype", None), out)
    if target is not None:
        self = self.cast(target)
    if self.ndim == 0:
        _, k_norm = _norm_reduce_kw(a, dict(k))
        if 'dim' in k_norm or 'dims' in k_norm:
            requested = k_norm.get('dim', k_norm.get('dims'))
            _validate_scalar_reduce_dims(requested)
        result = self.clone()
        if out is not None:
            return _write_tensor_out(out, result, "mean", inputs=(self,))
        return result
    if (out is None and self.ndim == 4 and jt.flags.use_cuda and jt.flags.no_grad
            and not jt.flags.amp_reg and not self._storage_is_contiguous()):
        dim = a[0] if len(a) >= 1 else k.get('dim', k.get('axis', None))
        keepdim = a[1] if len(a) >= 2 else bool(k.get('keepdim', k.get('keepdims', False)))
        if keepdim and isinstance(dim, int) and dim in (1, -3) and len(a) <= 2:
            from jittor.backends.cuda.kernels.nn.nhwc_channel_norm_cuda import (
                try_nhwc_channel_mean_cuda,
            )
            fast = try_nhwc_channel_mean_cuda(self)
            if fast is not None:
                return fast
    result = _plain_reduce('mean', self, *a, **k)
    if out is not None:
        return _write_tensor_out(out, result, "mean", inputs=(self,))
    return result


def _method_prod(self, *a, **k):
    if "out" in k:
        _invalid_reduction_out("prod", a, k)
    return _prod_impl(self, a, k, None)


def _torch_prod(input, *a, **k):
    if "out" in k and not a and "dim" not in k and "axis" not in k:
        _invalid_reduction_out("prod", (input,), k, module=True)
    out = k.pop("out", None)
    return _prod_impl(input, a, k, out)


def _prod_impl(self, a, k, out):
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd("prod", out, inputs=(self,))
    reduce_dtype = _reduction_target("prod", self, a, k.pop("dtype", None), out)
    if reduce_dtype is not None:
        self = self.cast(reduce_dtype)
    if self.ndim == 0:
        a_norm, k_norm = _norm_reduce_kw(a, dict(k))
        requested = k_norm.get('dim', k_norm.get('dims'))
        if requested is None and a_norm:
            requested = a_norm[0]
        if requested is not None:
            _validate_scalar_reduce_dims(requested)
        result = self.clone()
        if out is not None:
            return _write_tensor_out(out, result, "prod", inputs=(self,))
        return result
    # Fast warp-per-row CUDA path for single last-dim prod reductions
    dim = a[0] if len(a) >= 1 else k.get('dim', k.get('axis', None))
    keepdim = a[1] if len(a) >= 2 else bool(k.get('keepdim', k.get('keepdims', False)))
    if out is None and isinstance(dim, int) and len(a) <= 2:
        eager_fn = getattr(jt.core, "_cuda_eager_prod", None)
        if eager_fn is not None:
            eager = eager_fn(self, dim, bool(keepdim))
            if eager is not None:
                if reduce_dtype is not None and _jittor_dtype_name(eager.dtype) != reduce_dtype:
                    eager = eager.cast(reduce_dtype)
                return eager
        from jittor._runtime.dispatch import try_dispatch
        from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
        fast = try_dispatch("math.prod_lastdim", self, dim, bool(keepdim))
        if fast is not None:
            if reduce_dtype is not None and _jittor_dtype_name(fast.dtype) != reduce_dtype:
                fast = fast.cast(reduce_dtype)
            return fast
    result = _plain_reduce('prod', self, *a, **k)
    # Native boolean reductions return int32; an explicit Torch dtype owns the
    # result dtype as well as the input cast.
    if reduce_dtype is not None and _jittor_dtype_name(result.dtype) != reduce_dtype:
        result = result.cast(reduce_dtype)
    if out is not None:
        return _write_tensor_out(out, result, "prod", inputs=(self,))
    return result


def _method_any(self, *a, **k):
    return _anyall_reduce('any', self, *a, **k)


def _method_all(self, *a, **k):
    return _anyall_reduce('all', self, *a, **k)


def _method_max(self, *a, **k):
    return _axis_reduce('max', self, *a, **k)


def _method_min(self, *a, **k):
    return _axis_reduce('min', self, *a, **k)


def _method_argmax(self, *a, **k):
    return _axis_reduce('argmax', self, *a, **k)


def _method_argmin(self, *a, **k):
    return _axis_reduce('argmin', self, *a, **k)


def _method_amax(self, *a, **k):
    return _axis_reduce('amax', self, *a, **k)


def _method_amin(self, *a, **k):
    return _axis_reduce('amin', self, *a, **k)


def _method_cumsum(self, *a, **k):
    return _axis_reduce('cumsum', self, *a, **k)


def _method_norm(self, *a, **k):
    return _axis_reduce('norm', self, *a, **k)


def _method_std(self, *a, **k):
    return _axis_reduce('std', self, *a, **k)


def _method_var(self, *a, **k):
    return _axis_reduce('var', self, *a, **k)

_SHAPE_REDUCTION_APIS = {
    'mean': _method_mean,
    'prod': _method_prod,
    'any': _method_any,
    'all': _method_all,
    'max': _method_max,
    'min': _method_min,
    'argmax': _method_argmax,
    'argmin': _method_argmin,
    'amax': _method_amax,
    'amin': _method_amin,
    'cumsum': _method_cumsum,
    'norm': _method_norm,
    'std': _method_std,
    'var': _method_var,
}


def _shape_relu(self):
    from ..nn.functional import _api_F_relu
    return _api_F_relu(self, inplace=False)


def _shape_relu_(self):
    from ..nn.functional import _api_F_relu
    return _api_F_relu(self, inplace=True)


def _shape_absolute(self):
    return self.abs()


def _shape_absolute_(self):
    from .method_api import _api_abs_
    return _api_abs_(self)


def _shape_resize_(self, *size, memory_format=None):
    from ...tensor_layout import (
        CHANNELS_LAST,
        CHANNELS_LAST_3D,
        CONTIGUOUS_FORMAT,
        PRESERVE_FORMAT,
        channels_last_3d_strides,
        channels_last_strides,
        contiguous_strides,
        memory_format as _MemoryFormat,
    )
    if len(size) == 1 and isinstance(size[0], (tuple, list, jt.NanoVector)):
        target_shape = tuple(int(s) for s in size[0])
    else:
        target_shape = tuple(int(s) for s in size)
    if memory_format is not None and type(memory_format) is not _MemoryFormat:
        raise TypeError(
            f"resize_(): argument 'memory_format' must be torch.memory_format, not {type(memory_format).__name__}"
        )
    if memory_format is PRESERVE_FORMAT:
        raise RuntimeError("Unsupported memory formatPreserve")
    if memory_format is CHANNELS_LAST and len(target_shape) != 4:
        raise RuntimeError("required rank 4 tensor to use channels_last format")
    if memory_format is CHANNELS_LAST_3D and len(target_shape) != 5:
        raise RuntimeError("required rank 5 tensor to use channels_last_3d format")
    cur_shape = tuple(int(s) for s in self.shape)
    if cur_shape == target_shape:
        if memory_format is None:
            return self
        cur_strides = tuple(int(s) for s in self._storage_strides())
        if memory_format is CONTIGUOUS_FORMAT and cur_strides == contiguous_strides(target_shape):
            return self
        if memory_format is CHANNELS_LAST and cur_strides == channels_last_strides(target_shape):
            return self
        if memory_format is CHANNELS_LAST_3D and cur_strides == channels_last_3d_strides(target_shape):
            return self
    old_n = int(self.numel())
    new_n = 1
    for s in target_shape:
        if s < 0:
            raise RuntimeError(f"Trying to resize storage to negative size {target_shape}")
        new_n *= s
    from jittor._core.var import device_scope_like

    def _raw_flat_storage(tensor):
        if tensor._storage_is_contiguous():
            return jt.Var.copy(tensor).reshape((-1,))
        if tensor.ndim == 4 and tensor.is_contiguous(memory_format=CHANNELS_LAST):
            return jt.Var.copy(tensor._storage_permute((0, 2, 3, 1))).reshape((-1,))
        if tensor.ndim == 5 and tensor.is_contiguous(memory_format=CHANNELS_LAST_3D):
            return jt.Var.copy(tensor._storage_permute((0, 2, 3, 4, 1))).reshape((-1,))
        return jt.Var.copy(tensor.contiguous()).reshape((-1,))

    def _apply_format(flat_buf):
        if memory_format is CHANNELS_LAST:
            nhwc = (target_shape[0], target_shape[2], target_shape[3], target_shape[1])
            return flat_buf.reshape(nhwc)._storage_permute((0, 3, 1, 2))
        if memory_format is CHANNELS_LAST_3D:
            ndhwc = (target_shape[0], target_shape[2], target_shape[3], target_shape[4], target_shape[1])
            return flat_buf.reshape(ndhwc)._storage_permute((0, 4, 1, 2, 3))
        return flat_buf.reshape(target_shape)

    def _bind_layout_view(target_var, sliced):
        if memory_format is CHANNELS_LAST:
            nhwc = (target_shape[0], target_shape[2], target_shape[3], target_shape[1])
            base_nhwc = sliced.reshape(nhwc)
            new_view = base_nhwc._storage_permute((0, 3, 1, 2))
            target_var._rebind_detached(new_view)
            target_var._set_transpose_view_of(base_nhwc, (0, 3, 1, 2))
        elif memory_format is CHANNELS_LAST_3D:
            ndhwc = (target_shape[0], target_shape[2], target_shape[3], target_shape[4], target_shape[1])
            base_ndhwc = sliced.reshape(ndhwc)
            new_view = base_ndhwc._storage_permute((0, 4, 1, 2, 3))
            target_var._rebind_detached(new_view)
            target_var._set_transpose_view_of(base_ndhwc, (0, 4, 1, 2, 3))
        else:
            new_view = (
                sliced
                if tuple(int(d) for d in sliced.shape) == target_shape
                else sliced.reshape(target_shape)
            )
            target_var._rebind_detached(new_view)
            target_var._set_storage_view_of(sliced, False)

    base_fn = getattr(self, "_storage_view_base_object", None)
    root = base_fn() if callable(base_fn) else None
    base_id = int(getattr(self, "_view_base_id", lambda: -1)())
    is_view = (root is not None and root is not self) or bool(
        getattr(self, "_has_view_provenance", lambda: False)()
    )
    if root is not None and root is not self and base_id >= 0:
        root_id = int(getattr(root, "id", -2))
        is_phys = bool(getattr(self, "_storage_view_is_physical", lambda: False)())
        same_dtype = _jittor_dtype_name(root.dtype) == _jittor_dtype_name(self.dtype)
        same_dev = getattr(root, "device", None) == getattr(self, "device", None)
        if root_id == base_id and is_phys and same_dtype and same_dev and bool(root.is_contiguous()):
            if old_n > 0:
                self_ptr = int(self.untyped_storage().data_ptr())
                root_ptr = int(root.untyped_storage().data_ptr())
                same_alloc = self_ptr != 0 and self_ptr == root_ptr
            else:
                same_alloc = True
            if same_alloc:
                rel_offset = int(self.storage_offset()) - int(root.storage_offset())
                if rel_offset >= 0 and rel_offset + new_n <= int(root.numel()):
                    with device_scope_like(self, prefer_reference=True):
                        flat_root = root if root.ndim == 1 else root.reshape((-1,))
                        sliced = (
                            flat_root
                            if rel_offset == 0 and new_n == int(flat_root.numel())
                            else flat_root[rel_offset : rel_offset + new_n]
                        )
                        _bind_layout_view(self, sliced)
                    if hasattr(self, "_jittor_torch_meta_layout"):
                        del self._jittor_torch_meta_layout
                    return self
    if is_view:
        flat_fn = getattr(self, "_storage_flat_view", None)
        is_phys = bool(getattr(self, "_storage_view_is_physical", lambda: False)())
        if callable(flat_fn) and is_phys:
            from ...frontend import tensor_frontend
            with device_scope_like(self, prefer_reference=True):
                with tensor_frontend(type(self), like=self):
                    flat_origin = flat_fn()
                abs_offset = int(self.storage_offset())
                flat_n = int(flat_origin.numel())
                self_ptr = int(self.untyped_storage().data_ptr())
                flat_ptr = int(flat_origin.untyped_storage().data_ptr())
                if (_jittor_dtype_name(flat_origin.dtype) == _jittor_dtype_name(self.dtype)
                        and self_ptr != 0 and self_ptr == flat_ptr
                        and abs_offset >= 0 and abs_offset + new_n <= flat_n):
                    sliced = (
                        flat_origin
                        if abs_offset == 0 and new_n == flat_n
                        else flat_origin[abs_offset : abs_offset + new_n]
                    )
                    _bind_layout_view(self, sliced)
                    if hasattr(self, "_jittor_torch_meta_layout"):
                        del self._jittor_torch_meta_layout
                    return self
    if not is_view:
        flat_fn = getattr(self, "_storage_flat_view", None)
        reanchor_fn = getattr(self, "_reanchor_views_to_flat", None)
        if callable(flat_fn) and callable(reanchor_fn):
            from ...frontend import tensor_frontend
            with device_scope_like(self, prefer_reference=True):
                with tensor_frontend(type(self), like=self):
                    flat = flat_fn()
                rel_offset = int(self.storage_offset())
                flat_n = int(flat.numel())
                if (_jittor_dtype_name(flat.dtype) == _jittor_dtype_name(self.dtype)
                        and rel_offset >= 0 and rel_offset + new_n <= flat_n
                        and reanchor_fn(flat)):
                    sliced = (
                        flat
                        if rel_offset == 0 and new_n == flat_n
                        else flat[rel_offset : rel_offset + new_n]
                    )
                    _bind_layout_view(self, sliced)
                    if hasattr(self, "_jittor_torch_meta_layout"):
                        del self._jittor_torch_meta_layout
                    return self
        if (new_n == old_n
                and memory_format not in (CHANNELS_LAST, CHANNELS_LAST_3D)
                and tuple(int(s) for s in self._storage_strides()) == contiguous_strides(cur_shape)):
            self.assign(self.reshape(target_shape))
            if hasattr(self, "_jittor_torch_meta_layout"):
                del self._jittor_torch_meta_layout
            return self
    with device_scope_like(self, prefer_reference=True):
        buf = jt.empty((new_n,), dtype=self.dtype).stop_grad()
        keep = min(old_n, new_n)
        if keep > 0:
            flat = _raw_flat_storage(self)
            buf[:keep] = flat[:keep]
        new_val = _apply_format(buf)
    if is_view:
        self._rebind_detached(new_val)
    else:
        self.assign(new_val)
    if hasattr(self, "_jittor_torch_meta_layout"):
        del self._jittor_torch_meta_layout
    return self


def _shape_dim_order(self, *, ambiguity_check=False):
    nd = int(self.ndim)
    if nd <= 1:
        return tuple(range(nd))
    shape = tuple(int(s) for s in self.shape)
    strides = tuple(int(s) for s in self.stride())
    return tuple(sorted(range(nd), key=lambda d: (-strides[d], -shape[d], d)))


def _shape_eq(self, other):
    return self == other


def _shape_ne(self, other):
    return self != other


def _shape_gt(self, other):
    return self > other


def _shape_ge(self, other):
    return self >= other


def _shape_lt(self, other):
    return self < other


def _shape_le(self, other):
    return self <= other


def _shape_neg(self):
    return -self


def _shape_reciprocal(self):
    return 1.0 / self


def _shape_expm1(self):
    return jt.exp(self) - 1


def _shape_log1p(self):
    from ..numerical.elementwise import log1p
    return log1p(self)


def _shape_square(self):
    return _tensor_pow(self, 2)


def _shape_square_(self):
    from .method_api import _inplace_saved_input, _ip
    self._check_inplace_autograd()
    src = _inplace_saved_input(self, self)
    return _ip(self, src * src, preserve_storage=True)


def _shape_clamp_min(self, min):
    from .clamp_api import clamp_min_method
    return clamp_min_method(self, min)


def _shape_clamp_max(self, max):
    from .clamp_api import clamp_max_method
    return clamp_max_method(self, max)


def _shape_bmm(self, other):
    from .method_api import _prepare_matmul_operands
    self, other = _prepare_matmul_operands(self, other)
    return jt.matmul(self, other)


def _shape_mm(self, other):
    from .method_api import _prepare_matmul_operands
    self, other = _prepare_matmul_operands(self, other)
    return jt.matmul(self, other)


def _shape_mv(self, vec):
    g = get_install_context(jt).target_namespace
    return g.mv(self, vec)


def _shape_fliplr(self):
    return jt.flip(self, 1)


def _shape_flipud(self):
    return jt.flip(self, 0)


def _shape_diff(self, n=1, dim=-1, prepend=None, append=None):
    return _diff(self, n, dim, prepend, append)


def _shape_trapz(self, x=None, dx=1, dim=-1):
    return _trapz(self, x=x, dx=dx, dim=dim)


def _shape_trapezoid(self, x=None, dx=1, dim=-1):
    return _trapz(self, x=x, dx=dx, dim=dim)


def _shape_fmod(self, other):
    # Truncated remainder: the result takes the sign of the dividend, which is
    # what separates `fmod` from `remainder` (floored, sign of the divisor).
    # Only reached when the native `Var.fmod` binding is absent; jittor's own
    # `fmod` computes it exactly (C fmod), where `self - trunc(self / other) *
    # other` rounded the quotient first (fmod(1, 0.1) came out 0) and turned a
    # finite dividend over an infinite divisor into 0 * inf = NaN.
    return jt.fmod(self, other)


def _shape_remainder(self, other):
    # jittor's `%` is the floored remainder with the corrected quotient,
    # signed zeros and infinite divisors of torch.remainder / numpy.mod.
    return self % other


def _shape_softplus(self, beta=1, threshold=20):
    return nn.softplus(self)
