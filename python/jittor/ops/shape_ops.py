"""Shape ops tensor operations."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from collections.abc import Sequence, Iterable
from jittor_core import Var
from .._runtime.dispatch import backend_op, select_kernel, try_dispatch

_BACKEND_SHAPE = backend_op("shape")


from .indexing import var_getitem

def _repeat_interleave_cpu_source():
    return ('''
        @alias(x, in0)
        @alias(offsets, in1)
        @alias(min_rep, in2)
        @alias(out, out0)
        int64_t total = out->num;
        int n = x_shape0;
        int64_t out_rows = out_shape0;
        if (n > 0) {
            USER_CHECK((int64_t)min_rep_p[0] >= 0) << "repeats can not be negative";
            USER_CHECK((int64_t)offsets_p[n - 1] == out_rows)
                << "allocated size (" << out_rows << ") does not match required size (" << (int64_t)offsets_p[n - 1] << ")";
        }
        if (total > 0) {
            int64_t inner = out->num / out_rows;
            for (int64_t linear = 0; linear < total; ++linear) {
                int64_t out_row = linear / inner;
                int lo = 0, hi = n - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if ((int64_t)offsets_p[mid] > out_row) hi = mid;
                    else lo = mid + 1;
                }
                out_p[linear] = (out_type)x_p[(int64_t)lo * inner + (linear % inner)];
            }
        }
        '''
    )


def _stack_cpu_source(n, write_lines):
    return (f"""
    const index_t suffix = (index_t)data["suffix"];
    for (index_t iid=0; iid<in0_shape0; ++iid) {{
        index_t prefix = iid / suffix;
        index_t rem = iid - prefix * suffix;
        index_t base_out = prefix * ({n} * suffix);
{write_lines}
    }}
    """
    )


def _unbind_cpu_source(suffix, n, write_lines):
    return (f"""
    const index_t suffix = {suffix};
    const index_t full_stride = suffix * {n};
    for (index_t oid=0; oid<out0_shape0; ++oid) {{
        index_t prefix = oid / suffix;
        index_t rem = oid - prefix * suffix;
        index_t base_in = prefix * full_stride + rem;
{write_lines}
    }}
    """
    )


def repeat_interleave(x, repeats=None, dim=None, output_size=None):
    # torch-compatible: supports both the 1-arg counts-only overload
    # `repeat_interleave(repeats, *, output_size=None)` (generating repeated
    # indices `0..len-1`) and the 2-arg form where `repeats` is a python int or
    # a 1-D Var/list giving per-element repeat counts (len == x.shape[dim]).
    from jittor.backends.cuda.kernels.misc.tensor_ops import (
        _repeat_interleave_dim0_cuda, _repeat_interleave_indices_cuda,
        _stack_no_grad_cuda_fast, _unbind_no_grad_cuda_fast,
        _unique_code_cuda, _scan_2d_cuda,
    )
    import jittor as jt
    if repeats is None:
        if dim is not None:
            raise ValueError("repeat_interleave: dim must be None when repeats is omitted")
        if not isinstance(x, Var):
            raise TypeError(f"repeat_interleave: expected Tensor for counts-only overload, got {type(x).__name__}")
        counts = x
        if counts.ndim != 1:
            raise RuntimeError("repeat_interleave only accept 1D vector as repeat")
        count_dtype = _jittor_dtype_name(counts.dtype)
        if count_dtype not in ("int32", "int64"):
            raise RuntimeError(
                f"repeat_interleave: counts-only overload requires int32 or int64 tensor, got {counts.dtype}"
            )
        from jittor._core.var import device_scope_like
        with device_scope_like(counts, prefer_reference=True):
            indices = jt.arange(int(counts.shape[0]), dtype=count_dtype)
        return repeat_interleave(indices, counts, dim=0, output_size=output_size)
    if dim is None:
        x = x.reshape(-1)
        dim = 0
    if dim < 0:
        dim += x.ndim
    if dim < 0 or dim >= x.ndim:
        raise IndexError(f"Dimension out of range (expected to be in range of [-{x.ndim}, {x.ndim - 1}], but got {dim})")
    if output_size is not None:
        output_size = int(output_size)
        if output_size < 0:
            raise RuntimeError("repeat_interleave: output_size must be non-negative")

    def _empty_like_along_dim():
        sl = tuple(slice(0, 0) if d == dim else slice(None) for d in range(x.ndim))
        return x[sl].clone()

    if isinstance(repeats, Var):
        if _jittor_dtype_name(repeats.dtype) not in (
            "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"
        ):
            raise RuntimeError(
                f"repeat_interleave: repeats must be an integer tensor, got {repeats.dtype}"
            )
    elif isinstance(repeats, bool):
        raise RuntimeError("repeat_interleave: repeats must be an integer or integer tensor, got bool")

    if isinstance(repeats, Var) and repeats.numel() == 1 and output_size is None:
        # A scalar repeat count defines the shape. Keep the values being
        # repeated live on their device, including integer index tensors.
        repeats = int(repeats.item())
        if repeats < 0:
            raise RuntimeError("repeat_interleave: repeats must be nonnegative")

    if isinstance(repeats, int):
        if repeats < 0:
            raise RuntimeError("repeat_interleave: repeats must be nonnegative")
        expected = int(x.shape[dim]) * repeats
        if output_size is not None and output_size != expected:
            raise RuntimeError(
                f"repeat_interleave: output_size ({output_size}) does not match expected size ({expected})"
            )
        if repeats == 0:
            return _empty_like_along_dim()
        # Built as expand + reshape rather than a `reindex` with a divided
        # index expression (``i{dim}/{repeats}``): that specific reindex
        # shape is a fused-kernel variant no backend registers natively (it
        # surfaced on ACL running Qwen's GQA head repeat, "unregistered
        # fused operator variant: reindex/void"), while expand + reshape is
        # built from ops every backend already has. Same result on every
        # backend, not an ACL-only branch: `x[..., k, ...]` repeated
        # `repeats` times consecutively along `dim` is exactly what
        # unsqueezing a size-1 axis right after `dim`, broadcasting it to
        # `repeats`, and folding it back into `dim` produces.
        if repeats == 1:
            return x.clone()
        tar_shape = list(x.shape)
        tar_shape[dim] = tar_shape[dim] * repeats
        broadcast_shape = [-1] * (dim + 1) + [repeats] + [-1] * (x.ndim - dim - 1)
        # Torch's repeat_interleave is a copy. The reshape above can be a
        # stride-0 view (a size-1 axis expanded then folded back in), which
        # refused in-place writes and kept aliasing the source; `contiguous`
        # makes the produced buffer its own without materializing eagerly.
        return x.unsqueeze(dim + 1).expand(broadcast_shape).reshape(
            tar_shape).contiguous()

    result = _repeat_interleave_dim0_cuda(x, repeats, dim, output_size, _repeat_interleave_cpu_source)
    if result is not None:
        return result

    n = int(x.shape[dim])
    if output_size is not None and isinstance(repeats, Var):
        from .._runtime.dispatch import dispatch_context
        rep_len = int(repeats.numel())
        if rep_len != n and not (rep_len == 1 and n != 1):
            raise ValueError(
                f"repeat_interleave: repeats length {rep_len} != dim size {n}"
            )
        if output_size == 0 and dispatch_context(x).backend in ("cuda", "rocm_legacy", "corex_legacy"):
            from ..backends.cuda.kernels.misc.tensor_ops import _validate_cuda_repeat_zero_anchor
            anchor = _validate_cuda_repeat_zero_anchor(x, repeats, dim)
            empty_out = _empty_like_along_dim()
            return empty_out if anchor is None else (empty_out + anchor)
        index = _repeat_interleave_indices_cuda(x, repeats, dim, output_size)
        if index is not None:
            return x.getitem(tuple(slice(None) if d != dim else index for d in range(x.ndim)))

    # per-element repeats: build a gather index along `dim` then index_select.
    if isinstance(repeats, Var):
        if _jittor_dtype_name(repeats.dtype) not in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
            raise RuntimeError(f"repeat_interleave: repeats must be an integer tensor, got {repeats.dtype}")
        rep_list = [int(c) for c in repeats.reshape(-1).tolist()]
    else:
        rep_list = [int(c) for c in repeats]
    if len(rep_list) == 1 and n != 1:
        rep_list = rep_list * n
    if len(rep_list) != n:
        raise ValueError(
            "repeat_interleave: repeats length {} != dim size {}".format(
                len(rep_list), n
            )
        )
    if any(c < 0 for c in rep_list):
        raise RuntimeError("repeat_interleave: repeats must be nonnegative")
    total = sum(rep_list)
    if output_size is not None and output_size != total:
        raise RuntimeError(
            f"repeat_interleave: output_size ({output_size}) does not match expected size ({total})"
        )
    if total == 0:
        return _empty_like_along_dim()
    from .._core.var import device_scope_like
    idx = []
    for i, c in enumerate(rep_list):
        idx.extend([i] * c)
    with device_scope_like(x, prefer_reference=True):
        index = jt.array(idx).int64()
        if dim == 0 and n == 1 and x.ndim == 1 and _jittor_dtype_name(x.dtype) in (
            "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"
        ):
            value = int(x.item())
            out = jt.full((index.shape[0],), value, x.dtype)
            out._jittor_constant_index_value = value
            return out
        return x.getitem(tuple(slice(None) if d != dim else index for d in range(x.ndim)))


def t(x):
    pose = [i for i in range(x.ndim)]
    pose[-1], pose[-2] = pose[-2], pose[-1]
    return x.transpose(*pose)


def stack(x, dim=0):
    r'''
    Concatenates sequence of vars along a new dimension.

    All vars need to be of the same size.

    Args:

        x (sequence of vars) – sequence of vars to concatenate.

        dim (int) – dimension to insert. Has to be between 0 and the number of dimensions of concatenated vars (inclusive).

    Example:

        >>> a1 = jt.array([[1,2,3]])

        >>> a2 = jt.array([[4,5,6]])

        >>> jt.stack([a1, a2], 0)
        [[[1 2 3]
        [[4 5 6]]]
    '''
    import jittor as jt
    if not isinstance(x, Sequence):
        raise TypeError("stack: expected a sequence of tensors")
    if isinstance(x, tuple):
        x = list(x)
    # Two or more inputs are copied into the result anyway, so a plain Var is
    # taken as it is rather than cloned first: the clone was an op to build
    # and run per input of every stack. A lone input keeps the jt.array call
    # it always had, since the result is then just an unsqueeze of it, and so
    # does a Var subclass, which may carry attributes the paths below read.
    copy_plain = len(x) < 2
    for i,x_ in enumerate(x):
        if copy_plain or x_.__class__ is not jt.Var:
            x[i] = jt.array(x_)
    if len(x) < 2:
        return x[0].unsqueeze(dim)
    first = list(x[0].shape)
    for index, value in enumerate(x[1:], 1):
        if list(value.shape) != first:
            # Checked here: concat would compare the unsqueezed shapes and
            # name a dim of those instead.
            raise jt.JittorShapeError(
                "stack expects each var to be equal size, but got %s at entry "
                "0 and %s at entry %d" % (first, list(value.shape), index))

    fast = jt.misc._stack_no_grad_cuda_fast(x, dim, _stack_cpu_source)
    if fast is not None:
        return fast

    res = [x_.unsqueeze(dim) for x_ in x]
    return jt.concat(res, dim=dim)


def flip(x, dim=0, dims=None):
    r'''
    Reverse the order of a n-D var along given axis in dims.

    Args:

        input (var) – the input var.

        dims (a list or tuple) – axis to flip on.

    Example:

        >>> x = jt.array([[1,2,3,4]])

        >>> x.flip(1)
        [[4 3 2 1]]
    '''
    if dims is not None:          # torch spells the flip axis kwarg `dims`
        dim = dims
    single_axis = None
    if isinstance(dim, int):
        d0 = dim + x.ndim if dim < 0 else dim
        if d0 < 0 or d0 >= x.ndim:
            raise ValueError(
                "flip: dim {} out of range for tensor with {} dimensions".format(
                    d0, x.ndim
                )
            )
        single_axis = d0
        dim = [d0]
    elif isinstance(dim, (tuple, list)) and len(dim) == 1:
        d0 = int(dim[0])
        if d0 < 0:
            d0 += x.ndim
        if d0 < 0 or d0 >= x.ndim:
            raise ValueError(
                "flip: dim {} out of range for tensor with {} dimensions".format(
                    d0, x.ndim
                )
            )
        single_axis = d0
        dim = [d0]
    else:
        dim = list(dim)           # copy/materialize iterables before mutating in place
        for i in range(len(dim)):
            if dim[i] < 0:
                dim[i] += x.ndim
            if dim[i] < 0 or dim[i] >= x.ndim:
                raise ValueError(
                    "flip: dim {} out of range for tensor with {} dimensions".format(
                        dim[i], x.ndim
                    )
                )
        if len(dim) == 1:
            single_axis = int(dim[0])
    if len(dim) > 1:
        from .._runtime.dispatch import dispatch_context
        if dispatch_context(x).backend == "acl":
            # The ACL flip kernel handles one axis per launch; passing the whole
            # list silently flipped only the last axis, so ``flip(2, 3)`` left
            # dim 2 unchanged. Keep the fused CPU/CUDA path unchanged.
            for axis in dict.fromkeys(dim):
                x = flip(x, axis)
            return x
    _is_reg = getattr(try_dispatch, "_is_registered", None)
    if _is_reg is None or _is_reg("tensor.flip"):
        result = try_dispatch("tensor.flip", x, dim)
        if result is not None:
            return result
    if single_axis is not None and isinstance(x, Var):
        res = _BACKEND_SHAPE(x, single_axis, 0, 0)
        if res is not None:
            return res
    dim = set(dim)

    # Reindex pays index arithmetic for every dimension it is given, and its
    # loops are never merged (they carry a bounds branch): a [2]*20 state
    # flipped on one axis ran 370x slower than the same bytes seen as rank 3.
    # Adjacent dims flipped alike are one dim flipped (or not) as a whole, and
    # unit dims flip to themselves, so reindex the coalesced shape instead.
    shape = list(x.shape)
    groups = []                   # [extent, flipped]
    for i, extent in enumerate(shape):
        if extent == 1:
            continue
        flipped = i in dim
        if groups and groups[-1][1] == flipped:
            groups[-1][0] *= extent
        else:
            groups.append([extent, flipped])
    if len(groups) == len(shape):
        tar_dims = [f"xshape{i}-1-i{i}" if i in dim else f"i{i}"
                    for i in range(len(shape))]
        return x.reindex(shape, tar_dims)
    if not groups:
        groups = [[1, False]]
    merged = [extent for extent, _ in groups]
    tar_dims = [f"xshape{i}-1-i{i}" if flipped else f"i{i}"
                for i, (_, flipped) in enumerate(groups)]
    return x.reshape(merged).reindex(merged, tar_dims).reshape(shape)


def unbind(x, dim=0):
    r'''
    Removes a var dimension.

    Returns a tuple of all slices along a given dimension, already without it.

    Args:

        input (var) – the var to unbind

        dim (int) – dimension to remove

    Example:

        a = jt.random((3,3))
        b = jt.unbind(a, 0)

    '''
    import jittor as jt
    if dim < 0: dim += len(x.shape)
    fast = jt.misc._unbind_no_grad_cuda_fast(x, dim, _unbind_cpu_source)
    if fast is not None:
        return fast
    return [x[(slice(None),)*dim+(i,)] for i in range(x.shape[dim])]


def meshgrid(*tensors, indexing=None):
    r'''
    Take N tensors, each of which can be 1-dimensional vector, and create N n-dimensional grids,
    where the i th grid is defined by expanding the i th input over dimensions defined by other inputs.

    `indexing` matches torch.meshgrid: 'ij' (default, matrix indexing — jittor's
    native behavior) or 'xy' (Cartesian, which swaps the first two axes). swin and
    many vision models call torch.meshgrid(..., indexing='ij').
    '''
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tensors[0]
    size = len(tensors)
    norm_tensors = []
    shape = []
    for i in range(size):
        if not isinstance(tensors[i], Var) or tensors[i].ndim > 1:
            raise TypeError(
                "meshgrid: tensor {} must be a 0-D or 1-D Var".format(i)
            )
        ti = tensors[i].reshape((1,)) if tensors[i].ndim == 0 else tensors[i]
        norm_tensors.append(ti)
        shape.append(ti.shape[0])
    is_xy = (indexing == "xy" and size >= 2)
    if is_xy:
        shape[0], shape[1] = shape[1], shape[0]
    grids = []
    view_shape = [1] * size
    for i in range(size):
        vs = view_shape[:]
        axis = (1 - i) if (is_xy and i < 2) else i
        vs[axis] = -1
        grids.append(norm_tensors[i].reshape(vs).expand(shape))
    return grids


def _split_slice(d, selection, is_last, gopt_disable):
    # The multi-output getitem hands the caller a piece that reads the source's
    # storage linearly. That is only the same thing as the requested slice when
    # the source is dense and the slice names a single axis: on a strided source
    # -- anything that came out of a slicing view, a transpose or an expand --
    # it silently returns the wrong elements. `jt.split(jt.array(a)[:, 1:], 2)`
    # returned rows [[1,2],[3,4]] where numpy gives [[1,2],[4,5]].
    if (not gopt_disable and len(selection) == 1
            and d._storage_is_contiguous()):
        return d.getitem(selection, int(is_last))
    return d.getitem(selection), d


def _split_slice_acl(d, selection, is_last, gopt_disable):
    return d.getitem(selection), d


def split(d, split_size, dim=0):
    r'''
    Splits the tensor into chunks. Each chunk is a view of the original tensor.

    If  split_size is an integer type, then tensor will be split into equally sized chunks (if possible). Last chunk will be smaller if the tensor size along the given dimension dim is not divisible by split_size.

    If split_size is a list, then tensor will be split into len(split_size) chunks with sizes in dim according to split_size_or_sections.

    Args:
        d (Tensor) – tensor to split.

        split_size (int) or (list(int)) – size of a single chunk or list of sizes for each chunk

        dim (int) – dimension along which to split the tensor.
    '''
    import jittor as jt
    result = try_dispatch("tensor.split", d, split_size, dim)
    if result is not None:
        return result
    if dim<0:
        dim+=d.ndim
    if dim < 0 or dim >= d.ndim:
        raise ValueError("split: dim {} out of range for tensor with {} dimensions".format(dim, d.ndim))
    if isinstance(split_size,int):
        shape = d.shape[dim]
        if split_size < 0:
            raise ValueError("split: split_size must be non-negative, got {}".format(split_size))
        if shape == 0:
            return (d[(slice(None),) * dim + (slice(0, 0),)],)
        if split_size == 0:
            raise ValueError("split: split_size can only be 0 when dimension size is 0")
        if shape % split_size == 0:
            split_size = [split_size]*(shape//split_size)
        else:
            split_size = [split_size]*(shape//split_size)+[shape%split_size]
    if isinstance(split_size, Iterable):
        if sum(split_size) != d.shape[dim]:
            raise ValueError(
                "split: split sizes must sum to dimension {}, got {}".format(
                    d.shape[dim], sum(split_size)
                )
            )

    orig_d = d
    ans = []
    last = 0
    s_last = len(split_size)-1
    gopt_disable = jt.flags.gopt_disable
    slice_kernel = select_kernel("misc.split_slice", d)
    if (slice_kernel is _split_slice and isinstance(d, Var)
            and type(d).__getattribute__ is Var.__getattribute__ and type(d).getitem is var_getitem):
        if (dim == 0 and isinstance(split_size, (list, tuple)) and len(split_size) > 0
                and all(isinstance(i, int) and not isinstance(i, bool) and i > 0 for i in split_size)):
            d_dict = getattr(d, "__dict__", None)
            if not (d_dict and "getitem" in d_dict):
                from jittor._runtime.dispatch import _is_registered
                if not _is_registered("tensor.getitem"):
                    fast_narrow = getattr(jt.core, "_cuda_fast_narrow", None)
                    if fast_narrow is not None:
                        parts = []
                        offset = 0
                        for i in split_size:
                            part = fast_narrow(d, 0, offset, i)
                            if part is None:
                                parts = None
                                break
                            parts.append(part)
                            offset += i
                        if parts is not None:
                            return tuple(parts)
        result = jt.core._fast_split_slices(d, split_size, dim, gopt_disable)
        if result is not None:
            return result
    for j, i in enumerate(split_size):
        if i==0:
            ans.append(orig_d[(slice(None),) * dim + (slice(last, last),)])
            continue

        ss = (slice(None),)*dim+(slice(last,last+i),)
        new_d, d = slice_kernel(d, ss, j == s_last, gopt_disable)
        if isinstance(orig_d, Var) and isinstance(new_d, Var) and not new_d._is_view():
            new_d._set_view_of(orig_d, ss)

        last +=i
        ans.append(new_d)
    return tuple(ans)


def view_as(x,y):
    return x.reshape(y.shape)


def diag(x,diagonal=0):
    if not (x.ndim == 1 or x.ndim == 2):
        raise ValueError("diag: input must be a 1-D vector or 2-D matrix")
    diagonal = int(diagonal)
    _is_reg = getattr(try_dispatch, "_is_registered", None)
    if _is_reg is None or _is_reg("tensor.diag"):
        result = try_dispatch("tensor.diag", x, diagonal)
        if result is not None:
            return result
    if isinstance(x, Var):
        if x.ndim == 1:
            res = _BACKEND_SHAPE(x, 0, diagonal, 5)
            if res is not None:
                return res
        elif x.ndim == 2 and x.shape[0] == x.shape[1] and x.shape[0] - abs(diagonal) >= 0:
            res = _BACKEND_SHAPE(x, 0, diagonal, 6)
            if res is not None:
                return res
    d = diagonal if diagonal>=0 else -diagonal
    d_str = f'+{diagonal}' if diagonal>=0 else f'{diagonal}'

    if x.ndim==1:
        output_shape = (x.shape[0]+d,)*2
        return x.reindex(output_shape,[f'i1-{d}' if diagonal>=0 else f'i0-{d}'],overflow_conditions=[f'i0{d_str}!=i1'])
    else:
        rows, cols = int(x.shape[0]), int(x.shape[1])
        diag_len = max(0, min(rows, cols - diagonal)) if diagonal >= 0 else max(0, min(rows + diagonal, cols))
        if diag_len == 0:
            return x.reshape((-1,))[:0]
        output_shape = (diag_len,)
        return x.reindex(output_shape,[f'i0+{d}' if diagonal<=0 else 'i0',f'i0+{d}' if diagonal>=0 else 'i0'])


def diagonal(input, offset=0, dim1=0, dim2=1):
    # Torch names the operand ``input`` and accepts it by keyword
    # (``torch.diagonal(input=x)``); torch.diagonal re-exports this owner.
    x = input
    def __normalize_dim(d, rank):
        if d < 0:
            d += rank
        if d < 0 or d >= rank:
            msg = f"Dimension out of range (expected to be in range of [{-rank}, {rank - 1}], but got {d})"
            raise IndexError(msg)
        return d
    if x.ndim < 2:
        raise ValueError(
            "diagonal dimensions requires ndim larger than 2, but got {}".format(x.ndim)
        )
    dim1 = __normalize_dim(dim1, x.ndim)
    dim2 = __normalize_dim(dim2, x.ndim)
    if dim1 == dim2:
        raise ValueError("diagonal dimensions cannot be identical {}".format(dim1))
    if isinstance(x, Var) and dim1 == x.ndim - 2 and dim2 == x.ndim - 1:
        res = _BACKEND_SHAPE(x, 0, int(offset), 6)
        if res is not None:
            return res

    if offset >= 0:
        diag_size = max(min(x.shape[dim1], x.shape[dim2] - offset), 0)
    else:
        diag_size = max(min(x.shape[dim1] + offset, x.shape[dim2]), 0)
    sizes = []
    indices = []
    lsizes = 0
    dim_diag = x.ndim - 2
    abs_offset = offset if offset >= 0 else -offset
    for i, s in enumerate(x.shape):
        if i == dim1:
            if offset >= 0:
                indices.append(f"i{dim_diag}")
            else:
                indices.append(f"i{dim_diag}+{abs_offset}")
        elif i == dim2:
            if offset >= 0:
                indices.append(f"i{dim_diag}+{abs_offset}")
            else:
                indices.append(f"i{dim_diag}")
        else:
            indices.append(f"i{lsizes}")
            sizes.append(s)
            lsizes += 1
    out_shape = tuple(sizes + [diag_size])
    is_registered = getattr(try_dispatch, "_is_registered", None)
    if isinstance(x, Var) and (is_registered is None or is_registered("tensor.diag")):
        from .._runtime.dispatch import dispatch_context
        if dispatch_context(x).backend == "acl":
            if diag_size == 0:
                return x.reshape((-1,))[:0].reshape(out_shape)
            if x.ndim == 2:
                mat = x if dim1 == 0 else x.transpose(1, 0)
                diag_res = try_dispatch("tensor.diag", mat, int(offset))
                if diag_res is not None:
                    return diag_res
                return diag(mat, offset)
            perm = [i for i in range(x.ndim) if i != dim1 and i != dim2] + [dim1, dim2]
            x_p = x.permute(perm)
            h = int(x_p.shape[-2])
            w = int(x_p.shape[-1])
            r0 = 0 if offset >= 0 else -offset
            c0 = offset if offset >= 0 else 0
            import jittor as _jt
            k = _jt.arange(diag_size).cast("int64")
            flat_idx = (k + r0) * w + (k + c0)
            x_flat = x_p.reshape((-1, h * w))
            gathered = x_flat.index_select(1, flat_idx)
            return gathered.reshape(out_shape)
    return x.reindex(out_shape, indices)


def roll(x, shifts, dims=None):
    '''Roll the tensor along the given dimension(s).

Parameters::

    * x (jt.Var) – the source array
    * shifts (int or tuple) – shift offset of dims
    * dims (int or tuple) – shift dims

Examples::

        x = jt.array([1, 2, 3, 4, 5, 6, 7, 8]).view(4, 2)
        y = x.roll(1, 0)
        assert (y.numpy() == [[7,8],[1,2],[3,4],[5,6]]).all()
        y = x.roll(-1, 0)
        assert (y.numpy() == [[3,4],[5,6],[7,8],[1,2]]).all()
        y = x.roll(shifts=(2, 1), dims=(0, 1))
        assert (y.numpy() == [[6,5],[8,7],[2,1],[4,3]]).all()

    '''
    if dims is not None:
        s_t = (shifts,) if isinstance(shifts, int) else shifts
        d_t = (dims,) if isinstance(dims, int) else dims
        if len(d_t) != len(s_t):
            raise ValueError(
                "roll: shifts and dims must have the same length, got {} and {}".format(
                    len(d_t), len(s_t)
                )
            )
        if len(d_t) == 1 and isinstance(x, Var) and x.ndim > 0:
            _is_reg = getattr(try_dispatch, "_is_registered", None)
            if _is_reg is None or _is_reg("tensor.roll"):
                result = try_dispatch("tensor.roll", x, shifts, dims)
                if result is not None:
                    return result
            d0 = d_t[0] % x.ndim
            if x.shape[d0] > 0:
                res = _BACKEND_SHAPE(x, int(d0), int(s_t[0]), 1)
                if res is not None:
                    return res
    import jittor as jt
    if dims is None or not (isinstance(x, Var) and x.ndim > 0 and len(dims if not isinstance(dims, int) else (dims,)) == 1):
        result = try_dispatch("tensor.roll", x, shifts, dims)
        if result is not None:
            return result
    if dims is None:
        # torch: when dims is None the tensor is FLATTENED, rolled by the (scalar)
        # shift, then restored to the original shape (NOT rolled along dim 0).
        s = shifts[0] if isinstance(shifts, (tuple, list)) else shifts
        return jt.misc.roll(x.reshape((-1,)), s, 0).reshape(x.shape)
    if isinstance(shifts, int):
        shifts = (shifts,)
    if isinstance(dims, int):
        dims = (dims,)
    ids = [ f'i{i}' for i in range(x.ndim) ]
    axis_shifts = {}
    for i in range(len(dims)):
        # normalize negative dims: f'i{d}' with d=-1 emits the literal 'i-1' (an
        # undeclared codegen variable -> "'op0_i' was not declared" compile error).
        # torch allows dims=-1 and repeated dims; accumulate shifts per axis.
        d = dims[i] % x.ndim
        axis_shifts[d] = axis_shifts.get(d, 0) + shifts[i]
    for d, shift in axis_shifts.items():
        size = x.shape[d]
        if size == 0:
            # torch.roll is a no-op on an empty dim; avoid modulo-by-zero.
            continue
        shift = shift % size
        if shift < 0:
            shift += size
        if shift == 0:
            continue
        # Express the index map via runtime xshape{d} so rolling by a fixed
        # offset (e.g. shifts=-1 in causal LM label alignment) reuses one
        # compiled kernel across all sequence lengths.
        if size - shift < shift:
            k = size - shift
            ids[d] = f'(i{d}<xshape{d}-{k}?i{d}+{k}:(i{d}-(xshape{d}-{k})))'
        else:
            ids[d] = f'(i{d}<{shift}?i{d}+(xshape{d}-{shift}):(i{d}-{shift}))'
    return x.reindex(x.shape, ids)


def triu(input: Var, diagonal:int=0) -> Var:
    ''' Returns the upper triangular part of a matrix (2-D tensor) or batch of matrices input, the other elements of the result tensor out are set to 0.

    :param input: the input tensor.
    :param diagonal:  the diagonal to consider(int).

    Example::

        a = jt.ones(3, 3)
        b = jt.triu(a)
        assert jt.all_equal(b, [[1,1,1],[0,1,1],[0,0,1]])

        b = jt.triu(a, diagonal=1)
        assert jt.all_equal(b, [[0,1,1],[0,0,1],[0,0,0]])

        b = jt.triu(a, diagonal=-1)
        assert jt.all_equal(b, [[1,1,1],[1,1,1],[0,1,1]])

    '''
    _is_reg = getattr(try_dispatch, "_is_registered", None)
    if _is_reg is None or _is_reg("tensor.triu"):
        result = try_dispatch("tensor.triu", input, diagonal)
        if result is not None:
            return result
    if isinstance(input, Var) and input.ndim >= 2:
        res = _BACKEND_SHAPE(input, 0, int(diagonal), 2)
        if res is not None:
            return res
    import jittor as jt
    nd = input.ndim
    if nd >= 2:
        d = int(diagonal)
        return input.reindex(
            input.shape,
            [f"i{k}" for k in range(nd)],
            overflow_conditions=[f"i{nd - 2} > i{nd - 1} - ({d})"],
            overflow_value=0,
        )
    index = input.index()
    mask = index[-2] <= index[-1] - diagonal
    return jt.ternary(mask, input, jt.zeros_like(input))


def tril(input: Var, diagonal:int=0) -> Var:
    ''' Returns the lower triangular part of a matrix (2-D tensor) or batch of matrices input, the other elements of the result tensor out are set to 0.

    :param input: the input tensor.
    :param diagonal:  the diagonal to consider(int).

    Example::

        a = jt.ones(3, 3)
        b = jt.tril(a)
        assert jt.all_equal(b, [[1,0,0],[1,1,0],[1,1,1]])

        b = jt.tril(a, diagonal=1)
        assert jt.all_equal(b, [[1,1,0],[1,1,1],[1,1,1]])

        b = jt.tril(a, diagonal=-1)
        assert jt.all_equal(b, [[0,0,0],[1,0,0],[1,1,0]])

    '''
    _is_reg = getattr(try_dispatch, "_is_registered", None)
    if _is_reg is None or _is_reg("tensor.tril"):
        result = try_dispatch("tensor.tril", input, diagonal)
        if result is not None:
            return result
    if isinstance(input, Var) and input.ndim >= 2:
        res = _BACKEND_SHAPE(input, 0, int(diagonal), 3)
        if res is not None:
            return res
    import jittor as jt
    nd = input.ndim
    if nd >= 2:
        d = int(diagonal)
        return input.reindex(
            input.shape,
            [f"i{k}" for k in range(nd)],
            overflow_conditions=[f"i{nd - 2} < i{nd - 1} - ({d})"],
            overflow_value=0,
        )
    index = input.index()
    mask = index[-2] >= index[-1] - diagonal
    return jt.ternary(mask, input, jt.zeros_like(input))


def _pending_slice_of_float_add(value):
    """Return the corresponding reads from an unexecuted FP32 broadcast add.

    Match a view that fixes one axis and retains the other axes unchanged.
    Callers may read the two slices without evaluating the larger add.
    """
    if not value._is_view() or value.is_finished:
        return None
    root = value._view_base_object()
    if root is None or root._producer_op() != "binary.add" or not root._storage_is_contiguous():
        return None
    shape, strides = tuple(root.shape), tuple(root._storage_strides())
    view_shape, view_strides = tuple(value.shape), tuple(value._storage_strides())
    if (len(shape) != len(view_shape) + 1 or not shape[-1] or view_shape[-1] != shape[-1]
            or any(size == 0 for size in view_shape)):
        return None
    offset = value._storage_offset() - root._storage_offset()
    for axis, (size, stride) in enumerate(zip(shape[:-1], strides[:-1])):
        if (stride <= 0 or shape[:axis] + shape[axis + 1:] != view_shape
                or strides[:axis] + strides[axis + 1:] != view_strides):
            continue
        index, remainder = divmod(offset, stride)
        if 0 <= index < size and remainder == 0:
            break
    else:
        return None

    operands = root._inputs()
    if len(operands) != 2 or any(tuple(t.shape) != shape for t in operands):
        return None
    terms = []
    for tensor in operands:
        if str(tensor.dtype).removeprefix("torch.") != "float32":
            return None
        if tensor._producer_name() == "broadcast_to":
            inputs = tensor._inputs()
            if len(inputs) != 1:
                return None
            source = inputs[0]
            sizes = tuple(source.shape)
            expected = tuple(s if extent == full else 0
                             for s, extent, full in zip(source._storage_strides(), sizes, shape))
            if (len(sizes) != len(shape) or any(s not in (1, n) for s, n in zip(sizes, shape))
                    or any(s != t for s, t, n in zip(expected, tensor._storage_strides(), shape) if n > 1)):
                return None
            tensor = source
        if tensor._producer_unary() == "float32":
            inputs = tensor._inputs()
            if len(inputs) != 1 or tuple(inputs[0].shape) != tuple(tensor.shape):
                return None
            if str(inputs[0].dtype).removeprefix("torch.") in ("float16", "bfloat16"):
                tensor = inputs[0]
        terms.append(tensor[(slice(None),) * axis + (index if tensor.shape[axis] > 1 else 0,)])
    return tuple(terms)
