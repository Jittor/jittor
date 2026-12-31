"""Sorting tensor operations."""

import collections as _collections
import operator as _operator
from jittor_core import Var
from .._core.function import Function
from .._core.dtypes import dtype_name as _dtype_name
from .._runtime.dispatch import backend_op, select_kernel, try_dispatch

_BACKEND_ORDER = backend_op("order")
_BACKEND_UNIQUE = backend_op("unique")


def _try_backend_order(x, dim, k, largest, mode, keepdim):
    if not isinstance(x, Var) or x.ndim == 0 or dim != x.ndim - 1 or x.numel() <= 0:
        return None
    return _BACKEND_ORDER(x, int(k), bool(largest), int(mode), bool(keepdim))


def sort(input, dim=-1, descending=False, stable=False):
    ''' Sort along ``dim``, returning ``(values, indices)`` like ``torch.sort``.

    ``stable=True`` preserves the input order of equal keys on CPU and CUDA
    (and routes through ``jt.argsort`` with ``int32`` indices).
    The default routes CUDA last-dim float tensors with ``width <= 8192`` through
    single-block ``fast_order`` (returning ``int64`` indices) and wider tensors
    through ``jt.argsort``.
    '''
    if not stable and isinstance(input, Var) and input.ndim > 0:
        d = dim if dim >= 0 else dim + input.ndim
        res = _try_backend_order(input, d, 0, descending, 3, False)
        if res is not None:
            return res
    import jittor as jt
    index, value = jt.argsort(input, dim, descending, stable=stable)
    return value, index


class _MedianGradient(Function):
    """The full reduction distributes the seed among equal selected values."""

    def execute(self, x, value, matches):
        self.matches = matches
        return Var.copy(value).start_grad()

    def grad(self, dout):
        import jittor as jt
        # Count outside half precision. Select explicitly so an infinite
        # incoming gradient cannot contaminate unselected positions.
        count = self.matches.int32().sum().maximum(1)
        dtype = "float64" if _dtype_name(dout.dtype) == "float64" else "float32"
        portion = (dout.cast(dtype) / count.cast(dtype)).cast(dout.dtype)
        return jt.ternary(self.matches, portion, 0).cast(dout.dtype), None, None


def _propagate_dim_median_nan(x, v, idx, axis, keepdim):
    import jittor as jt
    from jittor._core.var import device_scope_like
    if not isinstance(x, Var) or not x.dtype.is_float() or int(x.numel()) == 0:
        return v, idx
    rank = x.ndim
    dim_len = int(x.shape[axis])
    if dim_len <= 0:
        return v, idx
    keep_shape = tuple(1 if i == axis else int(x.shape[i]) for i in range(rank))
    out_shape = keep_shape if keepdim else tuple(
        int(x.shape[i]) for i in range(rank) if i != axis
    )
    with device_scope_like(x, prefer_reference=True):
        nan_mask = jt.isnan(x)
        has_nan = nan_mask.any(dim=axis, keepdims=True)
        pos_shape = tuple(dim_len if i == axis else 1 for i in range(rank))
        pos = jt.index((dim_len,), dim=0, dtype="int64").reshape(pos_shape).broadcast(x.shape)
        sentinel = jt.full(x.shape, dim_len, dtype="int64")
        first_nan = jt.ternary(nan_mask, pos, sentinel).min(dim=axis, keepdims=True).int64()
        idx_keep = idx.int64() if keepdim else idx.int64().reshape(keep_shape)
        idx_keep = jt.ternary(has_nan, first_nan, idx_keep)
        v_keep = jt.gather(x, axis, idx_keep)
        if not keepdim:
            return v_keep.reshape(out_shape), idx_keep.reshape(out_shape)
        return v_keep, idx_keep


def _full_median_result(x, selected, keepdim):
    import jittor as jt
    value = selected.reshape(())
    if x.dtype.is_float():
        # Sorting backends place NaNs differently. A full median propagates
        # any NaN and treats all NaN positions as tied.
        missing = jt.isnan(x)
        has_nan = missing.any().reshape(())
        value = jt.ternary(has_nan, jt.full_like(value, float("nan")), value)
        if not jt.flags.no_grad and x.requires_grad:
            matches = jt.ternary(has_nan, missing, x == value).stop_grad()
            # Keep the forward value independent of the tie count. A sum of
            # selected values can overflow even when the median is finite.
            value = _MedianGradient.apply(x, value.detach().stop_grad(), matches)
    return value.reshape((1,) * x.ndim) if keepdim else value


def median(x, dim=None, keepdim=False, keepdims=False):
    import jittor as jt
    keepdim = keepdim or keepdims
    full_reduction = dim is None
    orig_x = x
    if full_reduction:
        if isinstance(x, Var) and x.numel() == 0 and x.dtype.is_float():
            empty = (x.sum() + float("nan")).cast(x.dtype)
            return empty.reshape((1,) * x.ndim if keepdim else ())
        if isinstance(x, Var) and 0 < x.numel() <= 2048:
            res = _try_backend_order(x.reshape(-1), 0, 0, False, 2, False)
            if res is not None:
                return _full_median_result(orig_x, res[0], keepdim)
        x = x.reshape(-1)
        dim = 0
        requested_dim = dim
    else:
        requested_dim = dim
        if dim < 0:
            dim += x.ndim
    if dim < 0 or dim >= x.ndim:
        raise IndexError(
            f"median(): dimension out of range (expected to be in range of "
            f"[-{x.ndim}, {x.ndim - 1}], but got {requested_dim})"
        )
    res = _try_backend_order(x, dim, 0, False, 2, keepdim)
    if res is not None:
        v, idx = res[0], res[1]
        if full_reduction:
            return _full_median_result(orig_x, v, keepdim)
        if x.ndim == 1 and not keepdim:
            v, idx = v.reshape(()), idx.reshape(())
        v, _ = _propagate_dim_median_nan(x, v, idx, dim, keepdim)
        return v
    fast_m = try_dispatch("tensor.median", orig_x if full_reduction else x, None if full_reduction else dim, False if full_reduction else keepdim)
    if fast_m is not None:
        if full_reduction:
            return _full_median_result(orig_x, fast_m, keepdim)
        v, idx = fast_m[0], fast_m[1]
        if x.ndim == 1 and not keepdim:
            v, idx = v.reshape(()), idx.reshape(())
        v, _ = _propagate_dim_median_nan(x, v, idx, dim, keepdim)
        return v

    sorted_result = jt.argsort(x, dim)
    if isinstance(sorted_result, (tuple, list)):
        indices, values = sorted_result
    else:
        indices = sorted_result
        values = jt.gather(x, dim, sorted_result)

    slices = [slice(None)] * x.ndim
    k = (x.shape[dim] - 1) // 2
    if keepdim:
        slices[dim] = slice(k, k + 1)
    else:
        slices[dim] = k
    window = tuple(slices)
    out = values[window]
    if full_reduction:
        return _full_median_result(orig_x, out, keepdim)
    idx = indices[window].int64()
    out, _ = _propagate_dim_median_nan(x, out, idx, dim, keepdim)
    return out


def _unique_code_generic(*args, **kwargs):
    import jittor as jt
    with jt.flag_scope(compile_options={}):
        return jt.code(*args, **kwargs)


def unique(
    input: Var,
    sorted: bool=True,          # torch kwarg; jittor's unique is always sorted
    return_inverse: bool=False,
    return_counts: bool=False,
    dim: int=None):

    r'''
    Returns the unique elements of the input tensor.

    Args:

        input (var) – the input var

        return_inverse (bool) – Whether to also return the indices for where elements in the original input ended up in the returned unique list. default: False

        return_counts (bool) – Whether to also return the counts for each unique element. default: False

        dim (int) – the dimension to apply unique. If None, the unique of the flattened input is returned. default: None

    Example:

        >>> jittor.unique(jittor.array([1, 3, 2, 3]))
        jt.Var([1 2 3], dtype=int32)

        >>> jittor.unique(jittor.array([1, 3, 2, 3, 2]), return_inverse=True, return_counts=True)
        (jt.Var([1 2 3], dtype=int32), jt.Var([0 2 1 2 1], dtype=int32), jt.Var([1 2 2], dtype=int32))

        >>> jittor.unique(jittor.array([[1, 3], [2, 3]]), return_inverse=True)
            (jt.Var([1 2 3], dtype=int32), jt.Var([[0 2]
                                                   [1 2]], dtype=int32))

        >>> jittor.unique(jittor.array([[1, 3], [1, 3]]), dim=0)
            jt.Var([[1 3]], dtype=int32)
    '''
    if (dim is None and not return_inverse and not return_counts
            and isinstance(input, Var) and 0 <= input.numel() <= 2147483647):
        res = _BACKEND_UNIQUE(input)
        if res is not None:
            return res
    if isinstance(input, Var) and input.numel() >= 0:
        fast_u = try_dispatch("tensor.unique", input, bool(sorted), bool(return_inverse), bool(return_counts), dim)
        if fast_u is not None:
            return fast_u
    from jittor.backends.cuda.kernels.misc import tensor_ops as _cuda_tensor_ops
    import jittor as jt

    # One implementation, every dtype, both devices. There used to be four
    # arms here: the native int32 CUDA kernel; "cast to int32 and recurse" for
    # integers that fit; `flag_scope(use_cuda=0)` -- compute the whole thing on
    # the CPU and move it back -- for everything else; and the CPU path itself.
    # Choosing between them read a reduction back to the host with a Python
    # truth test, once per call, in the middle of a lazy graph.
    #
    # The reason given for the detour was that the CUDA kernel "only sorts
    # correctly for 32-bit int keys". cub sorts any key type; what was wrong was
    # the *index* var the kernels write their answer into -- see the second
    # jt.code below -- plus a hand-carved scratch buffer that misaligned 64-bit
    # keys. Both are fixed here, so the arms that worked around them are gone,
    # along with the CPU detour they sent float inputs down -- whose comparator
    # truncated the sort key to int.
    temp_shape = None
    if dim == None:
        temp_shape = list(input.shape)
        input_flatten = input.flatten()
        dim = 0
    else:
        input_flatten = input

    input_flatten = input_flatten.transpose(dim, 0)
    orig_shape = input_flatten.shape
    input_flatten = input_flatten.contiguous().reshape(orig_shape[0], -1)

    code = select_kernel("misc.unique_code", input_flatten)
    indice = code((input_flatten.shape[0], ), 'int32', [input_flatten],
        cpu_header='''
        #include <algorithm>
        #include <type_traits>
        #include "type/fp_class_compute.h"
        template <typename T>
        inline typename std::enable_if<std::is_integral<T>::value, bool>::type
        _jt_unique_isnan(T) { return false; }
        template <typename T>
        inline typename std::enable_if<!std::is_integral<T>::value, bool>::type
        _jt_unique_isnan(T x) { return ::jittor::_fp_isnan(x); }
        ''',
        cpu_src='''
        @alias(input_flatten, in0)
        @alias(indice, out)

        int dimlen = input_flatten_shape0, dimsize = input_flatten_shape1;
        for(int i = 0; i < dimlen; ++i) @indice(i) = i;
        std::sort(&@indice(0), &@indice(dimlen), [&](int a, int b){
            for(int i = 0; i < dimsize; ++i) {
                input_flatten_type lhs = @input_flatten(a, i),
                                   rhs = @input_flatten(b, i);
                bool lhs_nan = _jt_unique_isnan(lhs),
                     rhs_nan = _jt_unique_isnan(rhs);
                if (lhs_nan || rhs_nan) {
                    if (lhs_nan && rhs_nan) continue;
                    return rhs_nan;
                }
                if (lhs < rhs) return true;
                if (rhs < lhs) return false;
            }
            return false;
        });
        ''',
        cuda_header=_cuda_tensor_ops.unique_sort_header(),
        cuda_src=
        _cuda_tensor_ops.unique_sort_source()
    )
    input_sorted = input_flatten[indice][:]

    dimlen = indice.shape[0]

    # counts are derived from inverse, so the kernel has to fill inverse in
    # whenever either of the two is asked for.
    need_inverse = return_inverse or return_counts

    # `diff[i]` says whether sorted row i+1 starts a new value. Row 0 always
    # does, and both kernels below say so themselves instead of reading it.
    #
    # There used to be a prepended element for row 0. As `Var([False])` it was
    # built on the ambient device, which broke every input living elsewhere;
    # built as `not all(x[0:1] == x[0:1])` it carried the input's device but
    # was True whenever that row held a NaN -- and the CUDA kernel's scan does
    # read element 0, so every inverse index of such an input came back one too
    # high and `return_counts` scattered past the end of `counts`, a sticky
    # launch failure that took the CUDA context down. Not prepending anything
    # needs no device and no value, and drops the five ops and the concat it
    # cost on every call.
    diff = jt.logical_not(jt.all(input_sorted[1:] == input_sorted[: -1], 1))
    diff = jt.array(diff, dtype = jt.int32)

    # `output` holds *positions* in input_sorted, so it is an index var --
    # both kernels below write indices into it and the caller immediately
    # gathers with it. It used to be created with `input_sorted.dtype`, and
    # the CUDA body memcpy's raw int32 indices into it: with an int32 input
    # that reinterpretation is a no-op and everything worked, with any other
    # dtype the indices came back as garbage. That, not cub, is what "the
    # CUDA unique kernel only sorts correctly for 32-bit int keys" was.
    output, inverse = code(
        [(-input_sorted.shape[0], ), (indice.shape)],
        [indice.dtype, indice.dtype],
        [input_sorted, diff, indice],
        cpu_header='''
            #include <algorithm>
            @alias(input_sorted, in0)
            @alias(diff, in1)
            @alias(indice, in2)
            @alias(output, out0)
            @alias(inverse, out1)
        ''',
        cpu_src=
        f"bool return_inverse = {int(need_inverse)};" +
        '''
            int tot = -1;
            for (int i = 0; i < input_sorted_shape0; ++i) {
                if (i == 0 || @diff(i - 1)) {
                    ++tot; @output(tot) = i;
                }
                if (return_inverse)
                    @inverse(@indice(i)) = tot;
            }
            output->set_shape({tot + 1});
        ''',
        cuda_header=_cuda_tensor_ops.unique_compact_header(),
        cuda_src=
        _cuda_tensor_ops.unique_compact_source(need_inverse)
    )
    unique_indices = output
    output = input_sorted[output][:]

    new_shape = list(orig_shape[1:])
    new_shape.insert(0, -1)
    output = output.view(new_shape).transpose(dim, 0)
    if temp_shape != None:
        inverse = inverse.view(temp_shape).transpose(dim, 0)

    if return_counts:
        # Keep auxiliaries on the input device, independent of factory defaults.
        counts = unique_indices * 0
        ones = inverse.flatten() * 0 + 1
        jt.scatter_(counts, 0, inverse.flatten(), ones, reduce='add')

    if return_inverse and return_counts:
        return output, inverse, counts
    if return_inverse:
        return output, inverse
    if return_counts:
        return output, counts
    return output


def unique_consecutive(input, return_inverse=False, return_counts=False, dim=None):
    r'''Eliminates all but the FIRST element from every consecutive group of
    equivalent elements (torch.unique_consecutive). Unlike ``unique`` this does NOT
    sort and only collapses runs, so ``[1,1,2,2,1]`` -> ``[1,2,1]``. Needed by the
    Qwen2.5-VL window-attention index computation.
    '''
    import jittor as jt
    from .._core.var import placement_scope_like
    if not isinstance(input, Var):
        input = jt.array(input)
    if dim is None:
        flat = input.reshape(-1)
        n = flat.shape[0]
        if n == 0:
            out = flat
            group = jt.zeros([0], dtype='int64')
        else:
            # Build the run starts without concatenating into a temporary
            # via setitem. The read-only mask can run in a step shape prefix.
            with placement_scope_like(flat):
                first = jt.index(flat.shape, 0) == 0
            previous = flat.reindex(flat.shape, ["i0-1"])
            keep = first | (flat != previous)
            indices = jt.where(keep)[0]
            from .._runtime.step_capture import keep_shape_dependency
            keep_shape_dependency(indices)
            out = flat[indices]
            if return_inverse or return_counts:
                group = keep.int32().cumsum(0) - 1
        ret = [out]
        if return_inverse:
            inv = group.int64() if n else group
            ret.append(inv.reshape(input.shape))
        if return_counts:
            if n == 0:
                counts = jt.zeros([0], dtype='int64')
            else:
                num_groups = int(out.shape[0])
                # scatter-add in int32 (int64 scatter-add fails to compile on this
                # CUDA build, same atomic limitation as int64 reduce), then widen.
                # Allocate where the input is: `jt.zeros`/`jt.ones` follow the
                # *ambient* placement, so a run over an explicitly placed
                # tensor (CPU inside a CUDA process) mixed placements here.
                with placement_scope_like(flat):
                    counts = jt.zeros([num_groups], dtype='int32')
                    scatter_ones = jt.ones([n], dtype='int32')
                jt.scatter_(counts, 0, group.int32(), scatter_ones, reduce='add')
                counts = counts.int64()
            ret.append(counts)
        return ret[0] if len(ret) == 1 else tuple(ret)
    # dim-wise: collapse consecutive equal slices along `dim`.
    if dim < 0:
        dim += input.ndim
    moved = input.transpose(0, dim) if dim != 0 else input
    m = moved.shape[0]
    flat2 = moved.reshape(m, -1)
    if m <= 1:
        keep = jt.ones([m], dtype='bool')
    else:
        eq = (flat2[1:] == flat2[:-1]).all(dim=1)
        keep = jt.concat([jt.ones([1], dtype='bool'), eq.logical_not()], dim=0)
    out = moved[keep]
    out = out.transpose(0, dim) if dim != 0 else out
    if not (return_inverse or return_counts):
        return out
    group = keep.int32().cumsum(0) - 1
    ret = [out]
    if return_inverse:
        ret.append(group.int64())
    if return_counts:
        num_groups = int(keep.int32().sum().item())
        with placement_scope_like(moved):
            counts = jt.zeros([num_groups], dtype='int32')
            scatter_ones = jt.ones([m], dtype='int32')
        jt.scatter_(counts, 0, group.int32(), scatter_ones, reduce='add')
        ret.append(counts.int64())
    return tuple(ret)


def _select_topk_kernel(input, k, dim, largest, sorted):
    """Shared native/frontend selection; each owner keeps its existing fallback."""
    return select_kernel("tensor.topk", input, k, dim, largest, sorted)


def _validate_int_arg(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    return _operator.index(value)


def topk(input, k, dim=None, largest=True, sorted=True):
    ''' Top-``k`` values and indices along ``dim``, like ``torch.topk``.

    ``sorted=False`` is accepted and has no effect: torch leaves the ordering
    *unspecified* in that case, and this implementation always returns the k
    elements in sorted order, which satisfies the weaker contract. Nothing the
    caller asked for is withheld, so this one is not routed through
    ``_arg_policy`` -- see ``tests/ops/test_ignored_arguments.py``.
    '''
    k = _validate_int_arg(k, "k")
    if k < 0:
        raise RuntimeError(f"selected index k out of range (k={k})")
    if input.ndim == 0:
        import jittor as jt
        from jittor._core.var import device_scope_like
        if dim is not None:
            dim = _validate_int_arg(dim, "dim")
            if dim not in (0, -1):
                raise IndexError(
                    f"Dimension out of range (expected to be in range of [-1, 0], but got {dim})"
                )
        if k > 1:
            raise RuntimeError(f"selected index k out of range (k={k} for scalar input)")
        with device_scope_like(input, prefer_reference=True):
            return input.clone(), jt.zeros((), dtype="int64")
    orig_dim = -1 if dim is None else _validate_int_arg(dim, "dim")
    dim = orig_dim + input.ndim if orig_dim < 0 else orig_dim
    if dim < 0 or dim >= input.ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-input.ndim}, {input.ndim - 1}], but got {orig_dim})"
        )
    dim_size = int(input.shape[dim])
    # Preserve the historical native 1-D empty `jt.topk(jt.float32([]), 1)`
    # contract (tests/ops/test_index_dtype.py), while rejecting out-of-range k
    # on every other shape (including multi-dim zero-length axes).
    legacy_empty_1d = (input.ndim == 1 and dim_size == 0 and k == 1)
    if k > dim_size and not legacy_empty_1d:
        raise RuntimeError(f"selected index k out of range (k={k}, dim size={dim_size})")
    numel = input.numel()
    if numel == 0 or k == 0:
        import jittor as jt
        from jittor._core.var import device_scope_like
        out_k = 0 if legacy_empty_1d else k
        out_shape = list(input.shape)
        out_shape[dim] = out_k
        window = (slice(None),) * dim + (slice(0, out_k),)
        values = input[window]
        with device_scope_like(input, prefer_reference=True):
            indices = jt.empty(tuple(out_shape), dtype="int64")
        return values, indices

    # Block order has lower launch overhead for short batches. For large
    # router batches the per-row register/warp kernels amortize dispatch.
    prefer_selection = (k <= 8 and dim == input.ndim - 1 and dim_size <= 2048
                        and numel >= dim_size * (4096 if dim_size <= 512 else 1024))
    if prefer_selection:
        kernel = _select_topk_kernel(input, k, dim, largest, sorted)
        if kernel is not None:
            return kernel(input, k, dim, largest, sorted)

    res = _try_backend_order(input, dim, k, largest, 0, False)
    if res is not None:
        return res
    if not prefer_selection:
        kernel = _select_topk_kernel(input, k, dim, largest, sorted)
        if kernel is not None:
            return kernel(input, k, dim, largest, sorted)
    import jittor as jt
    index,values = jt.argsort(input,dim=dim,descending=largest)
    dims = (slice(None),)*dim+(slice(0,k),)
    # int64 like torch, and the same dtype on both branches: the empty case
    # builds its own array and used to be the only one anybody looked at.
    # jt.argsort itself still hands back int32 (a C++ op default with a CUB
    # path under it, out of scope here), so the cast is what makes topk agree
    # with itself.
    indices = index[dims].int64()
    values = values[dims]
    return values,indices


_kthvalue_native_argsort = None  # Captured by the ordered facade.

def _kthvalue_argsort(input, dim):
    import jittor as jt
    return jt.argsort(input, dim=dim)


_KthValueResult = _collections.namedtuple("kthvalue", ["values", "indices"])


def kthvalue(input, k, dim=None, keepdim=False, keepdims=False):
    keepdim = keepdim or keepdims
    if dim is None:
        dim = -1
    if input.ndim == 0:
        import operator as _operator
        if isinstance(k, bool):
            raise TypeError("kthvalue(): k must be an int, not bool")
        k_i = _operator.index(k)
        dim_i = _operator.index(dim)
        if dim_i not in (-1, 0):
            raise IndexError(
                f"Dimension out of range (expected to be in range of [-1, 0], but got {dim_i})"
            )
        if k_i != 1:
            raise RuntimeError("kthvalue(): selected number k out of range for dimension 0")
        import jittor as jt
        from jittor._core.var import device_scope_like
        with device_scope_like(input, prefer_reference=True):
            return _KthValueResult(input.clone(), jt.array(0, dtype="int64").reshape(()))
    if dim < 0:
        dim += input.ndim
    if 1 <= k <= int(input.shape[dim]):
        res = _try_backend_order(input, dim, k, False, 1, keepdim)
        def _contig_kth(v, idx):
            if hasattr(v, "_storage_is_contiguous") and not v._storage_is_contiguous():
                v = v.contiguous()
            if hasattr(idx, "_storage_is_contiguous") and not idx._storage_is_contiguous():
                idx = idx.contiguous()
            return _KthValueResult(v, idx)
        if res is not None:
            v, idx = res
            if input.ndim == 1 and not keepdim:
                return _contig_kth(v.reshape(()), idx.reshape(()))
            return _contig_kth(v, idx)
        fast_k = try_dispatch("tensor.kthvalue", input, int(k), int(dim), bool(keepdim))
        if fast_k is not None:
            v, idx = fast_k
            if input.ndim == 1 and not keepdim:
                return _contig_kth(v.reshape(()), idx.reshape(()))
            return _contig_kth(v, idx)
    import jittor as jt
    # native jt.argsort returns (index, values); the torch_compat layer overrides
    # the module-level argsort to torch's indices-only. Handle both.
    sorter = select_kernel("misc.kthvalue_argsort", input)
    _srt = sorter(input, dim=dim)
    if isinstance(_srt, tuple):
        index, values = _srt
    else:
        index = _srt
        values = jt.gather(input, dim, index)
    dims = (slice(None),)*dim+(slice(k-1,k),)
    indices = index[dims].int64()
    values = values[dims]
    if not keepdim:
        if indices.ndim == 1:
            indices = indices.reshape(())
            values = values.reshape(())
        else:
            indices = indices.squeeze(dim)
            values = values.squeeze(dim)
    if hasattr(values, "_storage_is_contiguous") and not values._storage_is_contiguous():
        values = values.contiguous()
    if hasattr(indices, "_storage_is_contiguous") and not indices._storage_is_contiguous():
        indices = indices.contiguous()
    return _KthValueResult(values, indices)
