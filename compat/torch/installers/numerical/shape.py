"""Torch numerical shape operations."""

import jittor as jt

from .reductions import _reduction_dims


def _validate_tensor_sequence(tensors, name):
    if not isinstance(tensors, (list, tuple)):
        raise TypeError(
            f"{name}(): argument 'tensors' (position 1) must be tuple of Tensors, "
            f"not {type(tensors).__name__}"
        )
    values = list(tensors)
    if not values:
        raise RuntimeError(f"{name} expects a non-empty TensorList")
    for idx, t in enumerate(values):
        if not isinstance(t, jt.Var):
            raise TypeError(
                f"expected Tensor as element {idx} in argument 0, but got {type(t).__name__}"
            )
    return values


def _vstack_impl(tensors, name="vstack"):
    from . import (
        jt,
    )
    tensors = _validate_tensor_sequence(tensors, name)
    return jt.concat(
        [t if t.ndim >= 2 else t.reshape((1, -1)) for t in tensors], dim=0)


def vstack(tensors):
    """Stack tensors vertically using the Torch-compatible shape rules."""
    from . import (
        _vstack_impl,
    )
    return _vstack_impl(tensors, "vstack")


def row_stack(tensors):
    """Alias of :func:`vstack` with Torch's historical spelling."""
    from . import (
        _vstack_impl,
    )
    return _vstack_impl(tensors, "row_stack")


def hstack(tensors):
    """Stack one-dimensional tensors along 0 and higher-rank tensors along 1."""
    from . import (
        jt,
    )
    from ..core import _result_type_many
    tensors = _validate_tensor_sequence(tensors, "hstack")
    # Torch applies atleast_1d first: 0-dim scalars join as one-element rows.
    tensors = [t.reshape((1,)) if t.ndim == 0 else t for t in tensors]
    ref_dev = getattr(tensors[0], "device", None)
    for t in tensors[1:]:
        t_dev = getattr(t, "device", None)
        if ref_dev is not None and t_dev is not None and t_dev != ref_dev:
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, "
                f"{ref_dev} and {t_dev}!"
            )
    out_dn = _result_type_many(*tensors)
    # Match torch._refs.hstack: axis is determined by the first tensor's rank.
    dim = 0 if tensors[0].ndim == 1 else 1
    non_empty = [t for t in tensors if not (t.ndim == 1 and int(t.shape[0]) == 0)]
    skipped = [t for t in tensors if (t.ndim == 1 and int(t.shape[0]) == 0)]
    from ...frontend import tensor_frontend
    with tensor_frontend(type(tensors[0]), like=tensors[0]):
        if not non_empty:
            casted = [t.cast(out_dn) if str(t.dtype).replace("torch.", "") != out_dn else t for t in tensors]
            res = jt.concat(casted, dim=0)
            zero_grad_inputs = list(tensors)
        else:
            casted = [t.cast(out_dn) if str(t.dtype).replace("torch.", "") != out_dn else t for t in non_empty]
            res = jt.concat(casted, dim=dim)
            zero_grad_inputs = list(skipped) + [
                t for t in non_empty if t.ndim > dim and int(t.shape[dim]) == 0
            ]
        grad_skipped = [s for s in zero_grad_inputs if not s.is_stop_grad()]
        if grad_skipped and not jt.flags.no_grad:
            class _HstackEmptyAnchor(jt.Function):
                def execute(self, out, *empties):
                    self._empties = empties
                    self._out_needs_grad = not out.is_stop_grad()
                    out = out.clone()
                    out.start_grad()
                    return out

                def grad(self, grad_output):
                    from jittor._core.var import _zeros_with_frontend
                    out_grad = grad_output if self._out_needs_grad else None
                    return (out_grad,) + tuple(
                        _zeros_with_frontend(e, tuple(int(d) for d in e.shape), e.dtype)
                        for e in self._empties
                    )

            res = _HstackEmptyAnchor.apply(res, *grad_skipped)
    return res


def dstack(tensors):
    """Stack tensors along the third dimension."""
    from . import (
        jt,
    )
    out = []
    for t in _validate_tensor_sequence(tensors, "dstack"):
        # atleast_3d: () -> (1, 1, 1), (n,) -> (1, n, 1), (m, n) -> (m, n, 1).
        out.append(t.reshape((1, -1, 1)) if t.ndim <= 1
                   else (t.unsqueeze(-1) if t.ndim == 2 else t))
    return jt.concat(out, dim=2)


def column_stack(tensors):
    """Stack one-dimensional tensors as columns."""
    from . import (
        jt,
    )
    tensors = _validate_tensor_sequence(tensors, "column_stack")
    return jt.concat(
        [t.reshape((-1, 1)) if t.ndim <= 1 else t for t in tensors], dim=1)


def _strict_int(value, fn_name, arg_name, position=None):
    import operator
    if isinstance(value, bool) or not hasattr(type(value), "__index__"):
        pos = f" (position {position})" if position is not None else ""
        raise TypeError(
            f"{fn_name}(): argument '{arg_name}'{pos} must be int, not {type(value).__name__}"
        )
    return operator.index(value)


def _is_strict_int(value):
    return not isinstance(value, bool) and hasattr(type(value), "__index__")


def _movedim_impl(x, source, destination):
    import operator
    src_is_seq = isinstance(source, (list, tuple))
    dst_is_seq = isinstance(destination, (list, tuple))
    if src_is_seq and dst_is_seq:
        if not all(_is_strict_int(s) for s in source) or not all(_is_strict_int(d) for d in destination):
            raise TypeError(
                f"movedim() received an invalid combination of arguments - got "
                f"(Tensor, {type(source).__name__}, {type(destination).__name__}), but expected one of:\n"
                f" * (Tensor input, tuple of ints source, tuple of ints destination)\n"
                f" * (Tensor input, int source, int destination)"
            )
        src_in = [operator.index(s) for s in source]
        dst_in = [operator.index(d) for d in destination]
    elif _is_strict_int(source) and _is_strict_int(destination):
        src_in = [operator.index(source)]
        dst_in = [operator.index(destination)]
    else:
        raise TypeError(
            f"movedim() received an invalid combination of arguments - got "
            f"(Tensor, {type(source).__name__}, {type(destination).__name__}), but expected one of:\n"
            f" * (Tensor input, tuple of ints source, tuple of ints destination)\n"
            f" * (Tensor input, int source, int destination)"
        )
    if len(src_in) != len(dst_in):
        raise RuntimeError(
            f"movedim: Invalid source or destination dims: source ({src_in} dims) "
            f"should contain the same number of dims as destination ({dst_in} dims)"
        )
    if not src_in:
        return x
    nd = x.ndim
    if nd == 0:
        for value in (*src_in, *dst_in):
            if value not in (0, -1):
                raise IndexError(
                    f"Dimension out of range (expected to be in range of [-1, 0], but got {value})"
                )
        if len(src_in) > 1:
            raise RuntimeError(f"movedim: repeated dim in `source` ({src_in})")
        return x
    for value in (*src_in, *dst_in):
        if value < -nd or value >= nd:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {value})"
            )
    src = [s + nd if s < 0 else s for s in src_in]
    dst = [d + nd if d < 0 else d for d in dst_in]
    if len(set(src)) != len(src):
        raise RuntimeError(f"movedim: repeated dim in `source` ({src_in})")
    if len(set(dst)) != len(dst):
        raise RuntimeError(f"movedim: repeated dim in `destination` ({dst_in})")
    src_set = set(src)
    order = [None] * nd
    for s, d in zip(src, dst):
        order[d] = s
    remaining = iter(i for i in range(nd) if i not in src_set)
    for i in range(nd):
        if order[i] is None:
            order[i] = next(remaining)
    return x.permute(order)


def movedim(x, source, destination):
    """Move tensor dimensions using Torch-compatible axis numbering."""
    from . import (
        _movedim_impl,
    )
    return _movedim_impl(x, source, destination)


def moveaxis(x, source, destination):
    """Alias of :func:`movedim` with NumPy-compatible naming."""
    from . import (
        _movedim_impl,
    )
    return _movedim_impl(x, source, destination)


def _unflatten_impl(input, dim, sizes):
    import operator
    d = _strict_int(dim, "unflatten", "dim", position=2)
    if not isinstance(sizes, (tuple, list)):
        raise TypeError(
            f"unflatten(): argument 'sizes' (position 3) must be tuple of ints, not {type(sizes).__name__}"
        )
    resolved = []
    for pos, s in enumerate(sizes):
        if not _is_strict_int(s):
            raise TypeError(
                f"unflatten(): argument 'sizes' (position 3) must be tuple of ints, "
                f"but found element of type {type(s).__name__} at pos {pos}"
            )
        resolved.append(operator.index(s))
    nd = input.ndim
    if nd == 0:
        raise IndexError(f"Dimension out of range (expected to be in range of [-1, 0], but got {d})")
    orig_d = d
    if d < 0:
        d += nd
    if d < 0 or d >= nd:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {orig_d})"
        )
    target_dim_size = int(input.shape[d])
    if not resolved:
        raise RuntimeError("unflatten: sizes must be non-empty")
    neg_idx = [i for i, s in enumerate(resolved) if s == -1]
    if len(neg_idx) > 1:
        raise RuntimeError("unflatten: only one dimension can be inferred (-1)")
    for s in resolved:
        if s < -1:
            raise RuntimeError(f"unflatten: invalid size {s}")
    known = 1
    for s in resolved:
        if s != -1:
            known *= s
    if len(neg_idx) == 1:
        if known == 0:
            raise RuntimeError(
                f"unflatten: cannot infer size for -1 when another size is 0 in {resolved}"
            )
        if target_dim_size % known != 0:
            raise RuntimeError(
                f"unflatten: Provided sizes {resolved} don't multiply up to the size of dim {d} ({target_dim_size}) in the input tensor"
            )
        resolved[neg_idx[0]] = target_dim_size // known
    else:
        if known != target_dim_size:
            raise RuntimeError(
                f"unflatten: Provided sizes {resolved} don't multiply up to the size of dim {d} ({target_dim_size}) in the input tensor"
            )
    return input.reshape(
        list(input.shape[:d]) + resolved + list(input.shape[d + 1:]))


def unflatten(input, dim, sizes):
    """Unflatten one tensor dimension according to Torch shape rules."""
    from . import (
        _unflatten_impl,
    )
    return _unflatten_impl(input, dim, sizes)


def _swapaxes_impl(input, axis0, axis1):
    a0 = _strict_int(axis0, "swapaxes", "axis0", position=2)
    a1 = _strict_int(axis1, "swapaxes", "axis1", position=3)
    nd = input.ndim
    if nd == 0:
        if a0 not in (0, -1):
            raise IndexError(f"Dimension out of range (expected to be in range of [-1, 0], but got {a0})")
        if a1 not in (0, -1):
            raise IndexError(f"Dimension out of range (expected to be in range of [-1, 0], but got {a1})")
        return input
    if a0 < -nd or a0 >= nd:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {a0})"
        )
    if a1 < -nd or a1 >= nd:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {a1})"
        )
    a = a0 + nd if a0 < 0 else a0
    b = a1 + nd if a1 < 0 else a1
    perm = list(range(nd))
    perm[a], perm[b] = perm[b], perm[a]
    return input.permute(perm)


def swapaxes(input, axis0, axis1):
    """Swap two tensor dimensions."""
    from . import (
        _swapaxes_impl,
    )
    return _swapaxes_impl(input, axis0, axis1)


def swapdims(input, axis0, axis1):
    """Alias of :func:`swapaxes`."""
    from . import (
        _swapaxes_impl,
    )
    return _swapaxes_impl(input, axis0, axis1)


def _ravel_impl(input):
    return input.reshape((-1,))


def ravel(input):
    """Flatten a tensor to one dimension."""
    from . import (
        _ravel_impl,
    )
    return _ravel_impl(input)


def _narrow_impl(input, dim, start, length):
    return input.narrow(dim, start, length)


def narrow(input, dim, start, length):
    """Return a length-sized slice along ``dim`` starting at ``start``."""
    from . import (
        _narrow_impl,
    )
    return _narrow_impl(input, dim, start, length)


_MISSING_TILE_DIMS = object()


def _tile_impl(input, dims=_MISSING_TILE_DIMS, **kwargs):
    if dims is _MISSING_TILE_DIMS:
        raise TypeError('tile() missing 1 required positional arguments: "dims"')
    if kwargs:
        bad = next(iter(kwargs))
        raise TypeError(f"tile() got an unexpected keyword argument {bad!r}")
    if not isinstance(dims, (tuple, list)):
        raise TypeError(
            f"tile(): argument 'dims' (position 2) must be tuple of ints, not {type(dims).__name__}"
        )
    return input.tile(dims)


def tile(input, dims=_MISSING_TILE_DIMS, **kwargs):
    """Repeat tensor dimensions using Torch-compatible tile semantics."""
    from . import (
        _tile_impl,
    )
    return _tile_impl(input, dims, **kwargs)


def triu_indices(row, col, offset=0, *, dtype=None, device=None, layout=None):
    """Return row-major upper-triangular coordinates on the requested device."""
    return _triangular_indices(row, col, offset, dtype, device, layout, True)


def tril_indices(row, col, offset=0, *, dtype=None, device=None, layout=None):
    """Return row-major lower-triangular coordinates on the requested device."""
    return _triangular_indices(row, col, offset, dtype, device, layout, False)


def _triangular_indices(row, col, offset, dtype, device, layout, upper):
    import operator
    from . import jt
    from ...context import get_install_context

    g = get_install_context(jt).target_namespace
    row, col, offset = operator.index(row), operator.index(col), operator.index(offset)
    if row < 0 or col < 0:
        raise RuntimeError("row and col must be non-negative")
    dtype = g.int64 if dtype is None else dtype
    if dtype not in (g.int32, g.int64):
        raise RuntimeError("triu_indices supports only int32 and int64")
    if layout is not None and layout != g.strided:
        raise RuntimeError("triu_indices supports only strided layout")
    if row == 0 or col == 0:
        return g.empty((2, 0), dtype=dtype, device=device)
    rows = g.arange(row, dtype=g.int64, device=device).reshape((-1, 1))
    cols = g.arange(col, dtype=g.int64, device=device).reshape((1, -1))
    mask = cols - rows >= offset if upper else cols - rows <= offset
    return g.nonzero(mask, as_tuple=False).transpose(0, 1).to(dtype=dtype)


_MISSING_DIMS = object()


def flip(input, *args, dims=_MISSING_DIMS):
    if len(args) > 1:
        raise TypeError(f"flip() takes 2 positional arguments but {len(args) + 1} were given")
    return _flip(input, args, dims, method=False)


def tensor_flip(self, *args, dims=_MISSING_DIMS):
    return _flip(self, args, dims, method=True)


def _flip(input, args, dims, *, method):
    if args:
        if dims is not _MISSING_DIMS:
            raise TypeError("flip() got multiple values for argument 'dims'")
        first = args[0]
        # Only the method accepts a positional sequence of integer arguments.
        if method and type(first) is not bool and hasattr(type(first), "__index__"):
            dims = args
        elif len(args) == 1:
            dims = first
        else:
            raise TypeError(f"flip() takes 1 positional argument but {len(args)} were given")
    elif dims is _MISSING_DIMS:
        raise TypeError('flip() missing 1 required positional arguments: "dims"')
    if not isinstance(dims, (tuple, list)):
        position = f" (position {1 if method else 2})" if args else ""
        raise TypeError(
            f"flip(): argument 'dims'{position} must be tuple of ints, not {type(dims).__name__}"
        )
    # The argument parser rejects a leading bool but converts subsequent
    # integer-like arguments via __index__, including Python bool.
    if dims and isinstance(dims[0], bool):
        position = f" (position {1 if method else 2})" if args else ""
        raise TypeError(f"flip(): argument 'dims'{position} must be tuple of ints, "
                        "but found element of type bool at pos 0")
    axes = _reduction_dims(input.ndim, dims, allow_trailing_bool=True)
    if input.ndim == 0 or not axes:
        return input.clone()
    return jt.flip(input, axes)


def _roll_ints(values):
    import operator
    if not isinstance(values, (tuple, list)):
        values = (values,)
    if any(isinstance(v, bool) for v in values):
        raise TypeError("roll(): shifts and dims must be integers")
    return tuple(operator.index(v) for v in values)


def roll(input, shifts, dims=None):
    from . import jt

    shifts = _roll_ints(shifts)
    dims = () if dims is None else _roll_ints(dims)
    if not shifts:
        raise RuntimeError("`shifts` required")
    if not dims and len(shifts) == 1:
        return jt.roll(input, shifts[0])
    if len(shifts) != len(dims):
        raise RuntimeError(
            f"shifts and dimensions must align. shifts: {len(shifts)}, dims:{len(dims)}"
        )
    # Native roll accumulates repeated axes. Validate before its modulo step.
    rank = input.ndim
    for dim in dims:
        if rank == 0:
            raise IndexError(f"Dimension specified as {dim} but tensor has no dimensions")
        if not -rank <= dim < rank:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-rank}, {rank - 1}], but got {dim})"
            )
    if len(dims) == 1:
        return jt.roll(input, shifts[0], dims[0])
    return jt.roll(input, shifts, dims)


def meshgrid(*tensors, indexing=None):
    from . import jt

    if len(tensors) == 1 and isinstance(tensors[0], (tuple, list)):
        tensors = tensors[0]
    if not tensors:
        raise RuntimeError("meshgrid expects a non-empty TensorList")
    if indexing not in (None, "ij", "xy"):
        raise RuntimeError(
            f'torch.meshgrid: indexing must be one of "xy" or "ij", but received: {indexing}'
        )
    return tuple(jt.meshgrid(*tensors, indexing=indexing))


def fliplr(input):
    """Reverse the columns of a dense tensor with at least two dimensions."""
    from . import jt
    if input.ndim < 2:
        raise RuntimeError("Input must be >= 2-d.")
    return jt.flip(input, 1)


def flipud(input):
    """Reverse the order of elements along axis 0 of a dense tensor."""
    from . import jt
    if input.ndim < 1:
        raise RuntimeError("Input must be >= 1-d.")
    return jt.flip(input, 0)


def rot90(input, k=1, dims=(0, 1)):
    """Rotate a tensor by 90 degrees ``k`` times in the plane specified by ``dims``."""
    from . import jt
    if len(dims) != 2:
        raise RuntimeError("expected total rotation dims == 2, but got dims = %d" % len(dims))
    nd = input.ndim
    if nd < 2:
        raise RuntimeError("Input must be >= 2-d.")
    d0 = int(dims[0])
    d1 = int(dims[1])
    if d0 < 0:
        d0 += nd
    if d1 < 0:
        d1 += nd
    if d0 < 0 or d0 >= nd or d1 < 0 or d1 >= nd:
        raise IndexError("Dimension out of range (expected to be in range of [%d, %d])" % (-nd, nd - 1))
    if d0 == d1:
        raise RuntimeError("expected rotation dims to be different, but got dim0 = %d and dim1 = %d" % (d0, d1))
    k = int(k) % 4
    if k == 0:
        return input.clone()
    if k == 1:
        return jt.flip(input, d1).transpose(d0, d1)
    if k == 2:
        return jt.flip(input, (d0, d1))
    return jt.flip(input, d0).transpose(d0, d1)


def _atleast_nd_one(t, min_ndim):
    if t.ndim >= min_ndim:
        return t
    if min_ndim == 1:
        return t.reshape((1,))
    if min_ndim == 2:
        if t.ndim == 0:
            return t.reshape((1, 1))
        return t.reshape((1, int(t.shape[0])))
    if t.ndim == 0:
        return t.reshape((1, 1, 1))
    if t.ndim == 1:
        return t.reshape((1, int(t.shape[0]), 1))
    return t.reshape((int(t.shape[0]), int(t.shape[1]), 1))


def _atleast_nd(tensors, min_ndim, name):
    if len(tensors) == 0:
        return ()
    if len(tensors) == 1:
        first = tensors[0]
        if isinstance(first, jt.Var):
            return _atleast_nd_one(first, min_ndim)
        if isinstance(first, (list, tuple)):
            out = []
            for idx, item in enumerate(first):
                if not isinstance(item, jt.Var):
                    raise TypeError(
                        f"expected Tensor as element {idx} in argument 0, but got {type(item).__name__}"
                    )
                out.append(_atleast_nd_one(item, min_ndim))
            return tuple(out)
        raise TypeError(
            f"{name}() received an invalid combination of arguments - got ({type(first).__name__}), "
            f"but expected one of:\n * (Tensor self)\n * (tuple of Tensors tensors)"
        )
    out = []
    for idx, item in enumerate(tensors):
        if not isinstance(item, jt.Var):
            raise TypeError(
                f"expected Tensor as element {idx} in argument 0, but got {type(item).__name__}"
            )
        out.append(_atleast_nd_one(item, min_ndim))
    return tuple(out)


def atleast_1d(*tensors):
    """Return views with at least 1 dimension, rejecting non-Tensor inputs."""
    return _atleast_nd(tensors, 1, "atleast_1d")


def atleast_2d(*tensors):
    """Return views with at least 2 dimensions, rejecting non-Tensor inputs."""
    return _atleast_nd(tensors, 2, "atleast_2d")


def atleast_3d(*tensors):
    """Return views with at least 3 dimensions, rejecting non-Tensor inputs."""
    return _atleast_nd(tensors, 3, "atleast_3d")


def broadcast_tensors(*tensors):
    """Broadcast tensors to a common shape, matching ``torch.broadcast_tensors``."""
    from . import jt
    from ...context import get_install_context
    if not tensors:
        return ()
    for idx, t in enumerate(tensors):
        if not isinstance(t, jt.Var):
            raise TypeError(
                f"expected Tensor as element {idx} in argument 0, but got {type(t).__name__}"
            )
    g = get_install_context(jt).target_namespace
    shape = tuple(g.broadcast_shapes(*(t.shape for t in tensors)))
    return tuple(t if tuple(t.shape) == shape else t.expand(shape) for t in tensors)
