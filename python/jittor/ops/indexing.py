"""Public Var indexing behavior and its installation boundary."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.shapes import broadcast_shape

import numpy as np
from jittor_core import Var

from .._runtime.dispatch import dispatch_context, try_dispatch


_native_var_getitem = Var.getitem
_native_var_setitem = Var.setitem

#: `jittor` itself, bound on first use. It cannot be imported at module scope
#: -- jittor imports this module -- but the `import jittor as jt` statement the
#: functions below used instead is an IMPORT_NAME on every indexing operation,
#: and one `x[i]` reaches four of them.
_jt = None


def _jittor():
    global _jt
    import jittor
    _jt = jittor
    return jittor


_PYINT = (0).__class__


def _is_cascade_index(slices):
    if isinstance(slices, tuple) and len(slices) == 1:
        slices = slices[0]
    return _is_plain_int(slices)


def _is_plain_int(value):
    # `x[0]` -- the commonest index there is -- settles on the first line.
    if type(value) is _PYINT:
        return True
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _is_basic_index(index):
    """Whether ``x[index]`` is a view of ``x`` rather than a gather from it.

    Torch's rule, and the same one the storage model needs: basic indexing
    selects a sub-range that keeps naming the same elements, so a write through
    the result belongs to ``x``; advanced indexing collects elements into a new
    tensor, so a write to it does not.
    """
    if isinstance(index, tuple):
        return all(_is_basic_index(item) for item in index)
    if index is None or index is Ellipsis:
        return True
    if isinstance(index, slice):
        return all(part is None or _is_plain_int(part)
                   for part in (index.start, index.stop, index.step))
    return _is_plain_int(index)


def _is_static_positive_basic_index(index):
    """The no-grad subset shared with the native frontend short path."""
    for item in index if type(index) is tuple else (index,):
        if item is None or item is Ellipsis or type(item) is _PYINT:
            continue
        if (isinstance(item, slice)
                and all(part is None or type(part) is _PYINT
                        for part in (item.start, item.stop, item.step))
                and (item.step is None or item.step > 0)):
            continue
        return False
    return True


def _tuple_bool_coordinates(x, slices):
    """Replace each tuple mask with one index per consumed dimension."""
    masks = {}
    for position, item in enumerate(slices):
        if isinstance(item, Var):
            dtype = _jittor_dtype_name(item.dtype)
            if dtype in _MASK_DTYPES:
                masks[position] = item != 0 if dtype == "uint8" else item
    if not masks:
        return x, slices

    widths = [
        0 if item is None or item is Ellipsis else 1 for item in slices
    ]
    for position, mask in masks.items():
        widths[position] = mask.ndim
    remaining = x.ndim - sum(widths)
    if remaining < 0:
        raise IndexError("too many indices for tensor of dimension %d" % x.ndim)
    normalized = []
    axis = 0
    for position, (item, width) in enumerate(zip(slices, widths)):
        if position in masks:
            mask = masks[position]
            if mask.ndim == 0:
                # Scalar bool mask inserts a size-1 axis and selects 0 or 1 rows.
                x = x.unsqueeze(axis)
                normalized.extend(mask.reshape((1,)).where())
                axis += 1
            else:
                if tuple(mask.shape) != tuple(x.shape)[axis:axis + width]:
                    raise IndexError("boolean mask shape does not match indexed dimensions")
                normalized.extend(mask.where())
                axis += width
        elif item is Ellipsis:
            normalized.extend([slice(None)] * remaining)
            axis += remaining
        else:
            normalized.append(item)
            axis += width
    return x, tuple(normalized)


def _native_bool_coordinates(x, slices):
    if isinstance(slices, Var) and _jittor_dtype_name(slices.dtype) == "bool":
        if slices.ndim == 0:
            return x.unsqueeze(0), tuple(slices.reshape((1,)).where())
        return x, tuple(slices.where())
    if isinstance(slices, tuple):
        return _tuple_bool_coordinates(x, slices)
    return x, slices


def var_getitem(x, slices, return_x=None):
    """Native getitem overloads with optional backend execution."""
    # Integer views retain their native producer so chained assignment can
    # discover the held ancestor without a second Python view graph.
    if return_x is None and not _is_cascade_index(slices):
        result = try_dispatch("tensor.getitem", x, slices, return_x)
        if result is not None:
            return result
    x, slices = _native_bool_coordinates(x, slices)
    if return_x is None:
        return _native_var_getitem(x, slices)
    return _native_var_getitem(x, slices, return_x)


def var_setitem(x, slices, value, reduce=None):
    """Return an updated Var; assignment belongs to the public write owner."""
    value = _acl_assignment_value(x, value, reduce)
    if reduce in (None, "void"):
        result = try_dispatch("tensor.setitem", x, slices, value, reduce)
        if result is not None:
            return result
    orig_shape = x.shape
    x_target, slices = _native_bool_coordinates(x, slices)
    if reduce is None:
        out = _native_var_setitem(x_target, slices, value)
    else:
        out = _native_var_setitem(x_target, slices, value, reduce)
    if x_target is not x:
        out = out.reshape(orig_shape)
    return out


def _assignment_backend(x):
    # `dispatch_context(x).backend`. Every assignment asks it -- twice, once
    # from `setitem` and once from `var_setitem` -- and reads nothing else, so
    # the native context answers it without building the dtype names and the
    # tuple around it. A replaced `dispatch_context` is how a caller states the
    # device; it has no such shortcut and is asked as before.
    backend_of = getattr(dispatch_context, "_backend_of", None)
    if backend_of is not None:
        return backend_of(x)
    return dispatch_context(x).backend


def _acl_assignment_value(x, value, reduce=None):
    jt = _jt if _jt is not None else _jittor()
    if reduce not in (None, "void") or _assignment_backend(x) != "acl":
        return value
    if not isinstance(value, jt.Var):
        return jt.array(value, dtype=x.dtype).stop_grad()
    if value.dtype != x.dtype:
        return value.cast(x.dtype)
    return value


def _dispatch_slices(x, slices):
    jt = _jt if _jt is not None else _jittor()

    def prepare(item):
        if isinstance(item, jt.Var) and _jittor_dtype_name(item.dtype) == "uint8":
            return item != 0
        if isinstance(item, range):
            # Let ACL normalize the host coordinates before creating a Var.
            # With auto_convert_64_to_32, array(list(...)) can wrap them.
            return item if _assignment_backend(x) == "acl" else jt.array(list(item))
        if isinstance(item, np.bool_) or (
                isinstance(item, np.ndarray) and item.ndim == 0 and item.dtype.kind == "b"):
            if _assignment_backend(x) == "acl":
                from .._core.var import device_scope_like
                with device_scope_like(x, prefer_reference=True):
                    return jt.array(np.asarray(item), dtype="bool")
        if isinstance(item, np.unsignedinteger) and int(item) >= (1 << 63):
            raise IndexError("Index out of range for int64")
        return item

    if isinstance(slices, tuple):
        return tuple(prepare(item) for item in slices)
    return prepare(slices)


def _maybe_constant_index_gather(x, slices):
    jt = _jt if _jt is not None else _jittor()
    if not isinstance(slices, jt.Var) or slices.ndim != 1 or x.ndim < 1:
        return None
    const_value = getattr(slices, "_jittor_constant_index_value", None)
    if const_value is None:
        return None
    index_length = int(slices.shape[0])
    dim_zero = int(x.shape[0])
    index = int(const_value)
    if index < 0:
        index += dim_zero
    if index < 0 or index >= dim_zero:
        return None
    output_shape = [index_length] + list(x.shape[1:])
    base = x.getitem(
        (slice(index, index + 1),) + (slice(None),) * (x.ndim - 1)
    )
    return base.broadcast(output_shape)


#: `_fast_getitem`'s answer when the index needs the full path.
_SLOW = object()
_NONE_TYPE = type(None)
_ELLIPSIS_TYPE = type(Ellipsis)
#: Index dtypes `_getitem_result` rewrites: a mask becomes its coordinates.
_MASK_DTYPES = ("bool", "uint8")


def _plain_slice(index):
    # The `slice` arm of `_is_basic_index`, restricted to exact ints.
    start, stop, step = index.start, index.stop, index.step
    return ((start is None or start.__class__ is _PYINT)
            and (stop is None or stop.__class__ is _PYINT)
            and (step is None or step.__class__ is _PYINT))


def _fast_getitem(x, slices):
    """``x[slices]`` for the index forms the full path passes through
    unchanged, or `_SLOW`.

    While no backend registers ``tensor.getitem`` and ``Var.getitem`` is still
    `var_getitem`, every rewrite in `_getitem_result` and `var_getitem` is a
    no-op for an exact int, a slice of exact ints, None, Ellipsis, a tuple of
    those and of index Vars, and a lone index Var; a lone bool mask becomes
    its ``where()`` coordinates, as the full path does. Index Vars here are
    neither bool nor uint8 and carry no constant-index value. Every other form
    (uint8 masks, ranges, lists, numpy scalars) takes the full path, so the
    result and the recorded view are the same either way. This matters
    because ``x[...]`` is the commonest Var operation: the full path costs
    several microseconds of Python per call on top of the native getitem.
    """
    if x.__class__.getitem is not var_getitem:
        return _SLOW
    cls = slices.__class__
    if (cls is _PYINT or cls is _NONE_TYPE or cls is _ELLIPSIS_TYPE
            or (cls is slice and _plain_slice(slices))):
        basic = True
    elif cls is tuple:
        basic = True
        for item in slices:
            item_cls = item.__class__
            if item_cls is _PYINT or item_cls is _NONE_TYPE or item_cls is _ELLIPSIS_TYPE:
                continue
            if item_cls is slice:
                if _plain_slice(item):
                    continue
                return _SLOW
            if isinstance(item, Var) and _jittor_dtype_name(item.dtype) not in _MASK_DTYPES:
                basic = False
                continue
            return _SLOW
    elif isinstance(slices, Var):
        name = _jittor_dtype_name(slices.dtype)
        if name == "bool":
            if slices.ndim == 0:
                return _SLOW
            return _native_var_getitem(x, slices.where())
        if name == "uint8" or (slices.ndim == 1 and x.ndim >= 1 and getattr(
                slices, "_jittor_constant_index_value", None) is not None):
            return _SLOW
        return _native_var_getitem(x, slices)
    else:
        return _SLOW
    out = _native_var_getitem(x, slices)
    if basic and isinstance(out, Var):
        out._set_view_of(x, slices)
    return out


def getitem(x, slices):
    """Apply Jittor indexing, recording a view when the index is a basic one."""
    # The fast path answers only what `try_dispatch` would not have: with the
    # native dispatcher and nothing registered for `tensor.getitem`. A
    # replaced `try_dispatch` has no `_is_registered` and is always consulted.
    is_registered = getattr(try_dispatch, "_is_registered", None)
    if is_registered is not None and not is_registered("tensor.getitem"):
        # A basic index of a plain Var is answered natively in one call --
        # the getitem op and the view record `_fast_getitem` would make --
        # and so, while `Var.getitem` is still `var_getitem`, are the index
        # Var forms `_fast_getitem` passes through (a bool mask as its
        # `where()` coordinates). It declines (NotImplemented) for anything
        # else, including a subclass, which may own `getitem` itself.
        native = getattr(try_dispatch, "_native_basic_getitem", None)
        if (native is not None and x.__class__ is Var
                and not (isinstance(slices, Var) and slices.ndim == 0
                         and _jittor_dtype_name(slices.dtype) == "bool")):
            out = native(x, slices, Var.getitem is var_getitem)
            if out is not NotImplemented:
                return out
        out = _fast_getitem(x, slices)
        if out is not _SLOW:
            return out
    jt = _jt if _jt is not None else _jittor()

    out = _getitem_result(x, slices)
    if isinstance(out, jt.Var) and _is_basic_index(slices) and not out._is_view():
        # A backend may return an already recorded view of a different base.
        # Keep that owner, as the Torch wrapper does, for later writes.
        out._set_view_of(x, slices)
    return out


def _has_0d_bool_mask(slices):
    jt = _jt if _jt is not None else _jittor()
    if isinstance(slices, jt.Var):
        return slices.ndim == 0 and _jittor_dtype_name(slices.dtype) in ("bool", "uint8")
    if isinstance(slices, tuple):
        return any(
            isinstance(item, jt.Var) and item.ndim == 0
            and _jittor_dtype_name(item.dtype) in ("bool", "uint8")
            for item in slices
        )
    return False


def _getitem_result(x, slices):
    """Apply Jittor indexing with the established Torch-compatible extensions."""
    jt = _jt if _jt is not None else _jittor()

    if isinstance(slices, (bool, np.bool_)):
        indices = jt.array([0], dtype="int64") if bool(slices) else jt.zeros((0,), dtype="int64")
        return _native_var_getitem(x.unsqueeze(0), indices)
    if isinstance(slices, jt.Var) and _jittor_dtype_name(slices.dtype) == "uint8":
        slices = slices != 0
    slices = _dispatch_slices(x, slices)
    if not _is_cascade_index(slices) and not _has_0d_bool_mask(slices):
        result = try_dispatch("tensor.getitem", x, slices, None)
        if result is not None:
            return result
        if jt.flags.no_grad and _is_static_positive_basic_index(slices):
            # Selection has already happened. Calling x.getitem here retries
            # a declining provider, including any callback side effects.
            return _native_var_getitem(x, slices)
    if isinstance(slices, jt.Var) and _jittor_dtype_name(slices.dtype) == "bool":
        if slices.ndim == 0:
            x, coords = _tuple_bool_coordinates(x, (slices,))
            return x.getitem(coords)
        return getitem(x, slices.where())

    constant_gather = _maybe_constant_index_gather(x, slices)
    if constant_gather is not None:
        return constant_gather

    if isinstance(slices, tuple):
        x, slices = _tuple_bool_coordinates(x, slices)
    return x.getitem(slices)


def _bool_mask_fill(x, slices, value):
    """x[<indices containing one bool mask>] = value through ternary.

    A boolean mask consumes as many axes as its rank (torch basic indexing):
    ``out[mask]`` on a [N, D] tensor masks the first axis, while a [1, L]
    mask on [1, L, D] masks the first two. Every other index must be an int or
    a full slice; trailing axes may be left implicit.
    """
    jt = _jt if _jt is not None else _jittor()
    entries = (slices,) if isinstance(slices, Var) else slices
    if not isinstance(entries, tuple) or not entries:
        return None
    items = []
    mask_seen = False
    for item in entries:
        dtype = _jittor_dtype_name(item.dtype) if isinstance(item, Var) else None
        if isinstance(item, Var) and dtype in ("bool", "uint8"):
            if mask_seen:
                return None
            mask_seen = True
            mask = item != 0 if dtype == "uint8" else item
            items.append(("mask", mask, int(mask.ndim)))
        elif isinstance(item, slice) and item == slice(None, None, None):
            items.append(("full", None, 1))
        elif isinstance(item, int) and not isinstance(item, bool):
            items.append(("int", item, 1))
        else:
            return None
    consumed = sum(width for _, _, width in items)
    if not mask_seen or consumed > x.ndim:
        return None
    items.extend([("full", None, 1)] * (x.ndim - consumed))

    mask = None
    axis = 0
    for kind, item, width in items:
        if kind == "mask":
            if width == 0:
                return None
            if tuple(item.shape) != tuple(x.shape[axis:axis + width]):
                raise IndexError("boolean mask shape does not match indexed dimensions")
            shape = [1] * x.ndim
            for offset in range(width):
                shape[axis + offset] = item.shape[offset]
            mask = item.reshape(shape).broadcast(list(x.shape))
        axis += width
    if mask is None:
        return None
    axis = 0
    for kind, item, width in items:
        if kind == "int":
            size = int(x.shape[axis])
            if item < -size or item >= size:
                raise IndexError("index out of bounds for dimension %d" % axis)
            if item < 0:
                item += size
            axis_shape = [1] * x.ndim
            axis_shape[axis] = x.shape[axis]
            one_hot = (jt.arange(x.shape[axis]).reshape(axis_shape) == item)
            mask = mask & one_hot.broadcast(list(x.shape))
        axis += width

    if isinstance(value, (int, float)):
        fill = jt.array(value, dtype=x.dtype).broadcast(list(x.shape))
        return x.assign(jt.ternary(mask, fill, x))
    if isinstance(value, Var):
        # A full mask selects a vector. Defer higher-rank values to the
        # backend's shape check before flattening can erase the mismatch.
        # Prefix masks can select rows, including legal matrix assignments.
        if len(items) == 1 and value.ndim > 1:
            return None
        # A mask contributes one coordinate axis. Integers remove an axis,
        # while explicit and implicit full slices retain their extents.
        logical = []
        axis = 0
        for kind, item, width in items:
            if kind == "mask":
                logical.append(int(item.int32().sum().item()) if item.numel() else 0)
            elif kind == "full":
                logical.append(int(x.shape[axis]))
            axis += width
        target, source = tuple(logical), tuple(value.shape)
        if source != target:
            # Leave legal broadcasting, including redundant leading ones
            # in mixed assignments, to the normal differentiable writer.
            trimmed = source
            while len(trimmed) > len(target) and trimmed[0] == 1:
                trimmed = trimmed[1:]
            if broadcast_shape(trimmed, target) != target:
                raise ValueError(f"cannot broadcast value of shape {source} to {target}")
            return None
        elements = int(value.numel())
        if elements == 0:
            return None
        picked = mask.reshape(-1).int32().cumsum(0) - 1
        picked = picked.maximum(0).minimum(elements - 1)
        gathered = value.reshape(-1)[picked].reshape(list(x.shape))
        return x.assign(jt.ternary(mask, gathered, x))
    return None


def setitem(x, slices, value):
    """Apply Jittor assignment with the established mask and complex rules."""
    # The common assignments -- a plain Var, an index of ints, slices and
    # index Vars or a bool mask, a Var or Python number value -- are built
    # natively, op for op what the rest of this function and `var_setitem`
    # build; it declines (NotImplemented) for everything else. Only with
    # nothing registered for `tensor.setitem`, `Var.setitem` still
    # `var_setitem`, and the native `dispatch_context` answering the ACL
    # question below.
    is_registered = getattr(try_dispatch, "_is_registered", None)
    if is_registered is not None and not is_registered("tensor.setitem"):
        native = getattr(try_dispatch, "_native_setitem", None)
        if (native is not None and x.__class__ is Var and Var.setitem is var_setitem
                and getattr(dispatch_context, "_backend_of", None) is not None):
            out = native(x, slices, value)
            if out is not NotImplemented:
                return out
    jt = _jt if _jt is not None else _jittor()

    # A boolean mask plus a scalar means masked_fill, which ternary expresses
    # on every backend. The ACL setitem kernel only takes an exact-shape mask,
    # so ``out[mask] = 0`` on a higher-rank tensor (or ``out[mask, :]`` and
    # ``out[:, i, mask]``) used to reach it as a Var index list and raise.
    # Use the mask decomposition only on ACL; keep the existing CPU/CUDA paths.
    if dispatch_context(x).backend == "acl":
        filled = _bool_mask_fill(x, slices, value)
        if filled is not None:
            return filled

    if _jittor_dtype_name(x.dtype) == "complex64" and isinstance(value, (complex, np.complexfloating)):
        # 0-d, so it fits a single indexed element as well as a slice; a
        # [1]-shaped value tripped setitem's ``data_dim <= out dims`` check
        # on ``z[i, j] = 1 + 2j``.
        value = jt.array(np.asarray(value, dtype=np.complex64))
    value = _acl_assignment_value(x, value)

    if isinstance(slices, jt.Var) and _jittor_dtype_name(slices.dtype) == "uint8":
        slices = slices != 0
    slices = _dispatch_slices(x, slices)
    if not _has_0d_bool_mask(slices):
        result = try_dispatch("tensor.setitem", x, slices, value, None)
        if result is not None:
            # assign handles recorded views as well as ordinary tensor holders.
            return x.assign(result)
    orig_shape = x.shape
    x_target = x
    if isinstance(slices, jt.Var) and _jittor_dtype_name(slices.dtype) == "bool":
        if slices.ndim == 0:
            x_target = x.unsqueeze(0)
            slices = slices.reshape((1,)).where()
        elif slices.shape == x.shape:
            if isinstance(value, (int, float)):
                from .._core.var import placement_scope_like as _factory_scope_like
                with _factory_scope_like(x):
                    value = jt.array(value, dtype=x.dtype).broadcast(x.shape)
                return x.assign(slices.ternary(value, x))
            if isinstance(value, jt.Var) and value.shape == [1]:
                value = jt.broadcast(value, x.shape)
                return x.assign(slices.ternary(value, x))
            slices = slices.where()
        else:
            slices = slices.where()
    elif isinstance(slices, tuple):
        x_target, slices = _tuple_bool_coordinates(x, slices)
    result = x_target.setitem(slices, value)
    if x_target is not x:
        result = result.reshape(orig_shape)
    return x.assign(result)


def install_var_indexing():
    """Install the native indexing layer before backend and Torch wrappers."""
    jt = _jt if _jt is not None else _jittor()

    jt.Var.getitem = var_getitem
    jt.Var.setitem = var_setitem
    jt.Var.__getitem__ = getitem
    jt.Var.slice_var = getitem
    jt.Var.__setitem__ = setitem


__all__ = ["getitem", "install_var_indexing", "setitem", "var_getitem", "var_setitem"]
