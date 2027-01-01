"""Advanced indexing tensor operations."""

import numbers as _numbers
import jittor_core as _core
from jittor_core import Var
from .._core.dtypes import dtype_name as _jittor_dtype_name
from .._runtime.dispatch import backend_op, try_dispatch
from .._runtime import dispatch as _dispatch
from . import indexing as _indexing

_try_dispatch = try_dispatch

# Installed alongside the native gather bindings. Keep mutable Python owners
# observable without importing modules or resolving bound methods per scatter.
_rocm_scatter_bindings = tuple(
    (vars(module), name, getattr(module, name))
    for module, names in (
        (_dispatch, ('try_dispatch', 'select_kernel', 'dispatch_context', '_candidates')),
        (_indexing, ('var_setitem',)),
    ) for name in names
) + ((vars(_dispatch.dispatch_context), '_backend_of', _dispatch.dispatch_context._backend_of),)

_BACKEND_NONZERO = backend_op("nonzero")
_BACKEND_SCATTER = backend_op("scatter")
_BACKEND_GATHER = backend_op("gather")
_ORIG_TRY_DISPATCH = try_dispatch
_ORIG_SELECT_KERNEL = _dispatch.select_kernel
_ORIG_DISPATCH_CONTEXT = _dispatch.dispatch_context
_ORIG_CANDIDATES = _dispatch._candidates
_ORIG_BACKEND_OF = _dispatch.dispatch_context._backend_of
_CANONICAL_GATHER_CUDA = None
_CANONICAL_GATHER_SUPPORTS = None
_CANONICAL_INDEX_ADD_CUDA = None
_CANONICAL_INDEX_ADD_SUPPORTS = None
_SOLO_PROVIDER_CACHE = {}
_GATHER_SOLO_STATE = [-1, False]


def _only_builtin_cuda_provider(op_name, canonical_impl, canonical_supports):
    if (try_dispatch is not _ORIG_TRY_DISPATCH
            or _dispatch.try_dispatch is not _ORIG_TRY_DISPATCH
            or _dispatch.select_kernel is not _ORIG_SELECT_KERNEL
            or _dispatch.dispatch_context is not _ORIG_DISPATCH_CONTEXT
            or _dispatch._candidates is not _ORIG_CANDIDATES
            or _dispatch.dispatch_context._backend_of is not _ORIG_BACKEND_OF):
        return False
    gen = _dispatch.generation
    cached = _SOLO_PROVIDER_CACHE.get(op_name)
    if (cached is not None and cached[0] == gen
            and cached[1] is canonical_impl and cached[2] is canonical_supports):
        return cached[3]
    cands = _ORIG_CANDIDATES(op_name, "cuda")
    if not cands:
        ok = True
    elif len(cands) != 1 or canonical_impl is None:
        ok = False
    else:
        c = cands[0]
        ok = (c.implementation is canonical_impl
              and c.supports is canonical_supports
              and c.dtypes is None
              and c.runtime_modes is None)
    _SOLO_PROVIDER_CACHE[op_name] = (gen, canonical_impl, canonical_supports, ok)
    if op_name == "tensor.gather" and canonical_impl is _CANONICAL_GATHER_CUDA and canonical_supports is _CANONICAL_GATHER_SUPPORTS:
        _GATHER_SOLO_STATE[0] = gen
        _GATHER_SOLO_STATE[1] = ok
    return ok

_CUDA_INDEXING_LOADED = False


def _ensure_cuda_indexing():
    global _CUDA_INDEXING_LOADED
    global _CANONICAL_GATHER_CUDA, _CANONICAL_GATHER_SUPPORTS
    global _CANONICAL_INDEX_ADD_CUDA, _CANONICAL_INDEX_ADD_SUPPORTS
    if not _CUDA_INDEXING_LOADED:
        _CUDA_INDEXING_LOADED = True
        from jittor.backends.cuda.kernels.indexing import (
            gather_cuda as _gather_cuda_mod,
            index_add_cuda as _index_add_cuda_mod,
        )
        g_fn = getattr(_gather_cuda_mod, "_gather_last_dim_cuda", None)
        ia_fn = getattr(_index_add_cuda_mod, "_index_add_cuda", None)
        _CANONICAL_GATHER_CUDA = getattr(g_fn, "__wrapped__", g_fn)
        _CANONICAL_GATHER_SUPPORTS = getattr(_gather_cuda_mod, "_supports_gather_cuda", None)
        _CANONICAL_INDEX_ADD_CUDA = getattr(ia_fn, "__wrapped__", ia_fn)
        _CANONICAL_INDEX_ADD_SUPPORTS = getattr(_index_add_cuda_mod, "_supports_index_add_cuda", None)
        _only_builtin_cuda_provider("tensor.gather", _CANONICAL_GATHER_CUDA, _CANONICAL_GATHER_SUPPORTS)

def index_add_(x, dim, index, tensor):
    """ Take out each index subscript vector of the dim dimension and add the corresponding tensor variable.

    Example:

        x = jt.ones((5,3))
        tensor = jt.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        index = jt.array([0,4,2])
        x.index_add_(0, index, tensor)
        print(x)

        >>> jt.Var([[  2.,   3.,   4.],
        [  1.,   1.,   1.],
        [  8.,   9.,  10.],
        [  1.,   1.,   1.],
        [  5.,   6.,   7.]])
    """
    d = _indexing_dim("index_add_", x, dim)
    if len(index.shape) != 1:
        raise ValueError("index_add_: index must be one-dimensional")
    if tensor.ndim != x.ndim:
        raise ValueError(
            "index_add_: tensor and self must have the same number of dimensions ({} vs {})".format(
                tensor.ndim, x.ndim
            )
        )
    if tensor.shape[d] != index.shape[0]:
        raise ValueError(
            "index_add_: tensor and index lengths along dim {} differ ({} vs {})".format(
                d, tensor.shape[d], index.shape[0]
            )
        )
    # torch parity: index_add_ ACCUMULATES all contributions at DUPLICATE indices
    # (e.g. index=[0,0] adds both rows to row 0). The old impl used `x[adv_idx] += t`,
    # which compiles to a read-add-write and is LAST-WRITE-WINS for dups (drops the
    # earlier contribution). Route through the dup-correct out-of-place index_add
    # (scatter_add path) and assign back in place. See test_torch_compat_scatter.py.
    x.assign(x.index_add(d, index, tensor))


def nonzero(x):
    r'''
    Return the index of the elements of input tensor which are not equal to zero.
    '''
    import jittor as jt
    result = try_dispatch("tensor.nonzero", x)
    if result is not None:
        return result
    if isinstance(x, Var) and 1 <= x.ndim <= 8:
        upper_n = 1
        for s in x.uncertain_shape:
            upper_n *= abs(int(s))
        if 0 <= upper_n <= 2147483647:
            res = _BACKEND_NONZERO(x)
            if res is not None:
                return res
    coords = jt.where(x)
    cols = [xx.unsqueeze(1) for xx in coords]
    if len(cols) < 2:
        return cols[0]
    if any(s < 0 for s in cols[0].uncertain_shape):
        from .._core.var import device_scope_like
        ndim = len(cols)
        with device_scope_like(cols[0]):
            col_idx = jt.arange(ndim, dtype="int32").reshape((1, ndim))
            res = cols[-1]
            for d in range(ndim - 2, -1, -1):
                res = jt.ternary(col_idx == d, cols[d], res)
            return res
    return jt.concat(cols, dim=1)


def index_fill_(x,dim,indexs,val):
    r'''
    Fills the elements of the input tensor with value val by selecting the indices in the order given in index.

    Args:
        x - the input tensor
        dim - dimension along which to index
        index – indices of input tensor to fill in
        val – the value to fill with
    '''
    import jittor as jt
    if isinstance(indexs, Var) and _jittor_dtype_name(indexs.dtype) != "int64":
        raise IndexError("index_fill_(): Expected dtype int64 for index.")
    # NOTE: the old impl (`overflow_conditions=[f'i{dim}=={i}' for i in indexs]`) was
    # broken three ways: f'i{dim}' crashed JIT compile for negative dim (emits 'i-1'),
    # it iterated the index TENSOR into an f-string (only worked for a python int list),
    # and it overwrote `indexs`. Rewrite mask-based: build a 1-D membership mask along
    # `dim` and blend. Matches torch.index_fill_ (in-place); index may be a tensor/list.
    res = jt.misc.index_fill(x, dim, indexs, val)
    return x.assign(res)


def index_fill(x, dim, index, val):
    ''' Out-of-place torch.index_fill: fill x along `dim` at the given `index`
    positions with scalar `val`. '''
    import jittor as jt
    from .._core.var import device_scope_like
    if isinstance(index, Var) and _jittor_dtype_name(index.dtype) != "int64":
        raise IndexError("index_fill_(): Expected dtype int64 for index.")
    d = _indexing_dim("index_fill", x, dim)
    size = int(x.shape[d])
    with device_scope_like(x):
        idx = index.reshape((-1,)) if isinstance(index, Var) else jt.array(index).reshape((-1,))
        if int(idx.numel()) == 0:
            return x.clone()
        idx = jt.ternary(idx < 0, idx + size, idx)
        lo = int(idx.min().item())
        hi = int(idx.max().item())
        if lo < 0 or hi >= size:
            raise IndexError(
                f"index_fill: index out of range for dimension {d} with size {size}"
            )
        ar = jt.arange(size).cast(idx.dtype)
        mask1d = (ar.reshape((-1, 1)) == idx.reshape((1, -1))).any(1)      # (size,) bool
        shp = [1] * x.ndim; shp[d] = size
        mask = mask1d.reshape(shp).broadcast(x.shape)
        # Selection must not convert untouched integers through floating point or
        # multiply overwritten NaN/Inf values by zero. The fill shares x's dtype
        # and placement, so both branches preserve their exact stored values.
        # Supply dtype at construction: full_like's scalar fast path can
        # first narrow a Python int to int32 before casting it to int64.
        fill = jt.array(val, dtype=x.dtype).broadcast(x.shape)
        result = jt.ternary(mask, fill, x)
        if not getattr(x, "requires_grad", False) and not getattr(val, "requires_grad", False):
            result = result.stop_grad()
        return result


def _indexing_dim(op, x, dim):
    """The ``dim`` argument of gather/scatter, normalised against ``x``'s rank.

    Without this the only thing standing between a bad ``dim`` and the user was
    ``indexes[dim] = index`` -- a list assignment, which answered
    ``IndexError: list assignment index out of range``: no operation, no rank,
    no bound.
    """
    ndim = x.ndim
    if isinstance(dim, bool) or not isinstance(dim, _numbers.Integral):
        raise TypeError("%s: dim must be an integer, got %s"
                        % (op, type(dim).__name__))
    dim = int(dim)
    if ndim == 0 and dim == 0:
        return 0
    if not -ndim <= dim < ndim:
        raise IndexError(
            "%s: dim %d is out of range for a %d-D input of shape %s "
            "(expected a dim in [%d, %d])"
            % (op, dim, ndim, list(x.shape), -ndim, ndim - 1))
    return dim + ndim if dim < 0 else dim


def _indexing_index(op, x, dim, index, bounded):
    """The ``index`` argument of gather/scatter: a Var of ``x``'s rank.

    ``gather``/``scatter`` build a reindex expression out of ``index.shape``
    and one ``i{k}`` per remaining axis. When ``index`` has a different rank
    from ``x`` that expression is still well formed -- it just indexes
    something the caller did not ask for -- so ``jt.ones((3,4)).gather(0,
    jt.array([0,1,2]))`` returned a [3,4] var with no complaint, and
    ``.gather(0, jt.zeros((3,6)))`` read four columns into six. torch rejects
    both; so does this.
    """
    if not isinstance(index, Var):
        raise TypeError("%s: index must be a jt.Var, got %s"
                        % (op, type(index).__name__))
    # Torch compatibility exposes ``Var.dtype`` as a frontend dtype object,
    # whose ``is_complex`` is a property, while native NanoString exposes
    # callable flags.  Use the canonical name at this shared boundary so both
    # process modes reject floating/complex indices without a shape-dependent
    # ``bool object is not callable`` failure.
    index_dtype = _jittor_dtype_name(index.dtype)
    if index_dtype not in ("int32", "int64"):
        if op == "scatter":
            raise RuntimeError("scatter(): Expected dtype int32/int64 for index")
        raise RuntimeError("%s(): Expected dtype int32/int64 for index" % op)
    if index.ndim != x.ndim:
        raise RuntimeError(
            "%s: index must have the same number of dims as the input, but "
            "index is %d-D with shape %s and the input is %d-D with shape %s"
            % (op, index.ndim, list(index.shape), x.ndim, list(x.shape)))
    if not bounded or index.numel() == 0:
        return
    for axis in range(x.ndim):
        if axis != dim and index.shape[axis] > x.shape[axis]:
            raise RuntimeError(
                "%s: index shape %s is larger than the input shape %s at dim "
                "%d; apart from dim %d every index dim must be no larger than "
                "the input's"
                % (op, list(index.shape), list(x.shape), axis, dim))


def _scatter_into(x, dim, index, src, reduce='void'):
    '''The in-place core shared by ``scatter`` and ``scatter_``: writes into ``x``.'''
    # A reducing native builder returns the same SetitemOp. Keep assignment
    # with scatter_ so live alias/version and method ownership remain intact.
    native = getattr(try_dispatch, "_native_scatter_add", None)
    if native is not None and type(reduce) is str and reduce == 'add':
        result = native(x, dim, index, src)
        if result is not NotImplemented:
            return result
    import jittor as jt
    dim = _indexing_dim("scatter", x, dim)
    _indexing_index("scatter", x, dim, index, bounded=False)
    result = try_dispatch("tensor.scatter", x, dim, index, src, reduce)
    if result is not None:
        return result
    shape = index.shape
    # torch allows a SCALAR src: scatter(x, dim, index, value) fills the indexed
    # positions with a constant (e.g. phimoe masks logits with torch.scatter(.., -inf)).
    if not isinstance(src, Var):
        src = jt.array(src).cast(x.dtype).broadcast(shape)
    if src.shape != shape and src.numel() != 1:
        src = src[tuple( slice(None,s) for s in shape )]
    indexes = [ f'i{i}' for i in range(len(shape)) ]
    indexes[dim] = index
    return x.setitem(tuple(indexes), src, reduce)


def scatter(x:Var, dim:int, index:Var, src=None, reduce='void', *, value=None):
    ''' Out-of-place scatter, matching ``torch.Tensor.scatter``: ``x`` is left
    unchanged and a new array is returned. Use :func:`scatter_` for the in-place
    form.

    if x is a 3-D array, the RESULT looks like x with:

    self[index[i][j][k]][j][k] = src[i][j][k]  # if dim == 0
    self[i][index[i][j][k]][k] = src[i][j][k]  # if dim == 1
    self[i][j][index[i][j][k]] = src[i][j][k]  # if dim == 2

Parameters::

    * x (jt.Var) – input array
    * dim (int) – the axis along which to index
    * index (jt.Var) – the indices of elements to scatter, can be either empty or of the same dimensionality as src. When empty, the operation returns self unchanged.
    * src (jt.Var) – the source element(s) to scatter.
    * reduce (str, optional) – reduction operation to apply, can be either 'add' or 'multiply'.

Example::

    src = jt.arange(1, 11).reshape((2, 5))
    index = jt.array([[0, 1, 2, 0]])
    x = jt.zeros((3, 5), dtype=src.dtype).scatter_(0, index, src)
    assert (x.data ==
        [[1, 0, 0, 4, 0],
        [0, 2, 0, 0, 0],
        [0, 0, 3, 0, 0]]).all()
    index = jt.array([[0, 1, 2], [0, 1, 4]])
    x = jt.zeros((3, 5), dtype=src.dtype).scatter_(1, index, src)
    assert (x.data ==
        [[1, 2, 3, 0, 0],
        [6, 7, 0, 0, 8],
        [0, 0, 0, 0, 0]]).all()
    x = jt.full((2, 4), 2.).scatter_(1, jt.array([[2], [3]]),
            jt.array(1.23), reduce='multiply')
    assert np.allclose(x.data,
        [[2.0000, 2.0000, 2.4600, 2.0000],
        [2.0000, 2.0000, 2.0000, 2.4600]]), x
    x = jt.full((2, 4), 2.).scatter_(1, jt.array([[2], [3]]),
            jt.array(1.23), reduce='add')
    assert np.allclose(x.data,
        [[2.0000, 2.0000, 3.2300, 2.0000],
        [2.0000, 2.0000, 2.0000, 3.2300]])

    '''
    if src is None:
        if value is None:
            raise TypeError("scatter() missing required argument 'src' or 'value'")
        src = value
    elif value is not None:
        raise TypeError("scatter() received both 'src' and 'value'")
    if reduce is None:
        reduce = 'void'
    return _scatter_impl(x, dim, index, src, reduce, False)


def scatter_(x, dim, index, src=None, reduce='void', *, value=None):
    ''' In-place scatter, matching ``torch.Tensor.scatter_``: writes into ``x``
    and returns it. '''
    if src is None:
        if value is None:
            raise TypeError("scatter_() missing required argument 'src' or 'value'")
        src = value
    elif value is not None:
        raise TypeError("scatter_() received both 'src' and 'value'")
    if reduce is None:
        reduce = 'void'
    if (type(dim) is int and -(1 << 63) <= dim < (1 << 63)
            and type(reduce) is str and reduce in ('void', 'add')
            and try_dispatch is _try_dispatch):
        result = _core._rocm_eager_scatter_inplace(x, dim, index, src, reduce == 'add')
        if result is not None:
            return result
    return _scatter_impl(x, dim, index, src, reduce, True)


# Shared by FastGatherOp and FastScatterOp. Native Var accepts negative indices.
_STRICT_SCATTER_BOUNDS = 16


def _scatter_impl(x, dim, index, src, reduce, inplace):
    d = _indexing_dim("scatter", x, dim)
    _indexing_index("scatter", x, d, index, bounded=True)
    strict = _STRICT_SCATTER_BOUNDS if type(x) is not Var and x.placement_backend == 1 else 0
    if reduce in ("void", "add") and all(
            index.shape[a] == x.shape[a] for a in range(x.ndim) if a != d):
        res = None
        if isinstance(src, Var):
            if x.dtype == src.dtype and tuple(index.shape) == tuple(src.shape):
                mode = strict | int(reduce == "add")
                # Torch calls its strict eager entry directly. Native scatter_
                # uses the lazy writer so it retains negative index wrapping.
                if inplace and x.placement_backend == 1:
                    res = _BACKEND_SCATTER(x, index, src, d, 1.0, mode, False, True, True)
                else:
                    res = _BACKEND_SCATTER(x, index, src, d, 1.0, mode, False)
        elif type(src) in (int, float, bool) and x.placement_backend == 1:
            # Scalar launches take a double. Preserve large integers through
            # the tensor fallback instead of discarding their low bits.
            dtype = _jittor_dtype_name(x.dtype)
            if not (type(src) is int and (
                    (dtype == "int64" and abs(src) > (1 << 53)) or
                    (dtype == "int32" and not -(1 << 31) <= src < (1 << 31)))):
                mode = strict | (4 if reduce == "add" else 3)
                res = _BACKEND_SCATTER(x, index, None, d, float(src), mode, False)
        if res is not None:
            return x.assign(res) if inplace else res
    # Partial shapes and unsupported fast dtypes still require Torch bounds.
    guard = _torch_cuda_index_guard(x, index, d) if strict else None
    if guard is not None:
        # The fallback can finish (or mutate x) before it returns to Python.
        guard.sync()
    res = _scatter_into(x if inplace else x.clone(), d, index, src, reduce)
    return x.assign(res) if inplace else res


def scatter_add(x, dim, index, src):
    ''' torch's Tensor.scatter_add (out-of-place): accumulate src into a COPY of x
    at `index` along `dim`. `scatter` is itself out-of-place, so no extra clone. '''
    return x.scatter(dim, index, src, reduce='add')


def scatter_add_(x, dim, index, src):
    return x.scatter_(dim, index, src, reduce='add')


_SCATTER_REDUCE_JT = {'sum': 'add', 'add': 'add', 'prod': 'multiply',
                      'multiply': 'multiply', 'amax': 'maximum', 'max': 'maximum',
                      'maximum': 'maximum', 'amin': 'minimum', 'min': 'minimum',
                      'minimum': 'minimum'}

def _segment_reduce(x, dim, index, src, jt_op):
    ''' contrib[out_cell] = jt_op-reduce over the src elements that scatter into it
    (cells receiving nothing get the reduce identity: 0/1/-inf/+inf). Uses
    reindex_reduce (PULL-based, race-free) rather than scatter's setitem-reduce,
    because jittor's CUDA min/max setitem-reduce is buggy for multi-column index
    patterns (deterministically drops contributions; tracked core bug). '''
    d = dim if dim >= 0 else dim + x.ndim
    nd = index.ndim
    if tuple(src.shape) != tuple(index.shape):
        src = src[tuple(slice(0, int(s)) for s in index.shape)]
    coords = ",".join(f"i{t}" for t in range(nd))
    exprs = [("@e0(" + coords + ")") if k == d else f"i{k}" for k in range(nd)]
    return src.reindex_reduce(jt_op, list(x.shape), exprs, extras=[index])


def scatter_reduce(x, dim, index, src, reduce, include_self=True):
    ''' torch's Tensor.scatter_reduce(dim, index, src, reduce, include_self=True).
    Supports reduce = sum/prod/mean/amax/amin and BOTH include_self values, out-of-place
    and DUAL-CARD correct (Ascend + CUDA). include_self=False excludes the original
    `self` at receiving positions while leaving non-receiving positions untouched. '''
    import jittor as jt
    if reduce != 'mean' and reduce not in jt.misc._SCATTER_REDUCE_JT:
        raise NotImplementedError(f"scatter_reduce reduce='{reduce}' not supported (tracked)")
    d = _indexing_dim("scatter_reduce", x, dim)
    if index.ndim != x.ndim or src.ndim != x.ndim:
        raise RuntimeError(
            f"scatter_reduce expects self, index, and src to have the same number of dimensions, "
            f"got {x.ndim}, {index.ndim}, and {src.ndim}"
        )
    for k in range(x.ndim):
        if int(index.shape[k]) > int(src.shape[k]):
            raise RuntimeError(
                f"scatter_reduce expects index.size({k}) ({int(index.shape[k])}) <= "
                f"src.size({k}) ({int(src.shape[k])})"
            )
        if k != d and int(index.shape[k]) > int(x.shape[k]):
            raise RuntimeError(
                f"scatter_reduce expects index.size({k}) ({int(index.shape[k])}) <= "
                f"self.size({k}) ({int(x.shape[k])})"
            )
    if tuple(src.shape) != tuple(index.shape):
        src = src[tuple(slice(0, int(s)) for s in index.shape)]
    from .._core.dtypes import dtype_name as _dt_name
    from .._core.var import device_scope_like
    x_dname = _dt_name(x.dtype)
    is_int = x_dname in ("int8", "int16", "int32", "int64", "uint8")
    is_float = x_dname in ("float16", "bfloat16", "float32", "float64")
    # Allocate helper buffers on `x`'s placement even when invoked through
    # Torch's functional wrapper (`torch.scatter_reduce`) under CPU frontend default.
    with device_scope_like(x, prefer_reference=True):
        dispatched = try_dispatch("tensor.scatter_reduce", x, d, index, src, reduce, include_self)
        if dispatched is not None:
            return dispatched
        ones_like_index = jt.ones(index.shape, x.dtype)
        count = jt.misc._segment_reduce(x, d, index, ones_like_index, "add")
        hit = count > 0
        if reduce == 'mean':
            s = jt.misc._segment_reduce(
                x, d, index, src, "add",
            )                                                            # sum of src per cell
            ones_x = jt.ones(x.shape, x.dtype)
            if include_self:
                denom = count + ones_x
                if is_int:
                    return jt.floor_divide(x + s, denom).cast(x.dtype)
                return (x + s) / denom
            safe_count = count.maximum(ones_x)
            if is_int:
                return jt.ternary(hit, jt.floor_divide(s, safe_count).cast(x.dtype), x)
            return jt.ternary(hit, s / safe_count, x)
        jr = jt.misc._SCATTER_REDUCE_JT[reduce]
        contrib = jt.misc._segment_reduce(
            x, d, index, src, jr,
        )                                                               # identity where unreceived
        if include_self:
            if jr == 'add':       return x + contrib
            if jr == 'multiply':  return x * contrib
            out = jt.maximum(x, contrib) if jr == 'maximum' else jt.minimum(x, contrib)
        else:
            # include_self=False: receiving cells use contrib, non-receiving keep self
            out = jt.ternary(hit, contrib, x)
        if (jr in ('maximum', 'minimum') and is_float and not jt.flags.no_grad
                and (not x.is_stop_grad() or not src.is_stop_grad())):
            # PyTorch splits extremum gradients equally across all tied participants
            # (including `self` when `include_self=True`).
            out_det = out.detach()
            out_at_idx = out_det.gather(d, index)
            src_eq = (src.detach() == out_at_idx).cast(x.dtype).stop_grad()
            tied_src_cnt = jt.misc._segment_reduce(x, d, index, src_eq, "add").stop_grad()
            if include_self:
                self_eq = (x.detach() == out_det).cast(x.dtype).stop_grad()
            else:
                self_eq = jt.logical_not(hit).cast(x.dtype).stop_grad()
            total_tied = (self_eq + tied_src_cnt).maximum(1.0).stop_grad()
            src_tied_sum = jt.misc._segment_reduce(x, d, index, src * src_eq, "add")
            tied_avg = (x * self_eq + src_tied_sum) / total_tied
            out = out_det + (tied_avg - tied_avg.detach())
        return out


def index_add(x, dim, index, source, alpha=1):
    ''' torch's Tensor.index_add (out-of-place): out[..,index[k],..] += alpha*source[..,k,..],
    ACCUMULATING duplicate indices. jittor's native index_add_ uses `+=` on an advanced
    index, which is last-write-wins (does NOT accumulate dups), so route through
    scatter_add (the proper reduce='add' path) with the 1-D index broadcast to source. '''
    d = _indexing_dim("index_add", x, dim)
    _ensure_cuda_indexing()
    can_shortcut = _only_builtin_cuda_provider("tensor.index_add", _CANONICAL_INDEX_ADD_CUDA, _CANONICAL_INDEX_ADD_SUPPORTS)
    tried_dispatch = False
    if not can_shortcut or (isinstance(x, Var) and isinstance(source, Var)
                            and d == 0 and x.ndim == 2 and not source.is_finished):
        tried_dispatch = True
        result = try_dispatch("tensor.index_add", x, d, index, source, alpha)
        if result is not None:
            return result
    if isinstance(x, Var) and isinstance(index, Var) and isinstance(source, Var):
        if (index.ndim == 1 and source.ndim == x.ndim and x.dtype == source.dtype
                and source.shape[d] == index.shape[0]
                and all(source.shape[a] == x.shape[a] for a in range(x.ndim) if a != d)):
            res = _BACKEND_SCATTER(x, index, source, d, float(alpha), 2, False)
            if res is not None:
                return res
    if not tried_dispatch:
        result = try_dispatch("tensor.index_add", x, d, index, source, alpha)
        if result is not None:
            return result
    src = source if alpha == 1 else source * alpha
    shp = [1] * source.ndim
    shp[d] = index.shape[0]
    # Keep int64 offsets intact until bounds checking: an invalid offset
    # could otherwise truncate to a valid row. Preserve the old conversion
    # for the other index dtypes accepted by the composite path.
    idx = index if _jittor_dtype_name(index.dtype) == 'int64' else index.int32()
    full_idx = idx.reshape(shp).broadcast(source.shape)
    return x.scatter_add(d, full_idx, src)


def _torch_cuda_index_guard(x, index, dim):
    """Check Torch bounds without copying a broadcast index or replacing its version token."""
    if (type(x) is Var or x.placement_backend != 1 or index.placement_backend != 1
            or x.device_id != index.device_id
            or _jittor_dtype_name(index.dtype) not in ("int64", "int32") or not index.numel()):
        return None
    ic = index
    if not index._storage_is_contiguous():
        # Only one element along each zero-stride axis needs checking.
        strides = tuple(index._storage_strides())
        if 0 in strides:
            ic = index[tuple(slice(0, 1) if s == 0 else slice(None) for s in strides)]
        ic = ic.contiguous()
    from jittor.backends.cuda.kernels.indexing.gather_cuda import _run_torch_bounds_kernel
    return _run_torch_bounds_kernel(ic, int(x.shape[dim]), dim)


def gather(x, dim, index):
    ''' if x is a 3-D array, reindex x like:

    out[i][j][k] = input[index[i][j][k]][j][k]  # if dim == 0
    out[i][j][k] = input[i][index[i][j][k]][k]  # if dim == 1
    out[i][j][k] = input[i][j][index[i][j][k]]  # if dim == 2


Parameters::

    * x (jt.Var) – the source array
    * dim (int) – the axis along which to index
    * index (jt.Var) – the indices of elements to gather

Example::

    t = jt.array([[1, 2], [3, 4]])
    data = t.gather(1, jt.array([[0, 0], [1, 0]]))
    assert (data.data == [[ 1,  1], [ 4,  3]]).all()
    data = t.gather(0, jt.array([[0, 0], [1, 0]]))
    assert (data.data == [[ 1,  2], [ 3,  2]]).all()

    '''
    strict = (_STRICT_SCATTER_BOUNDS if isinstance(x, Var) and type(x) is not Var
              and x.placement_backend == 1 else 0)
    fast = getattr(gather, "_cuda_fast", None)
    # Pending tensors may match an optional fused gather kernel (e.g. pending
    # log_softmax -> selective log_softmax gather) before the native gather slot.
    if isinstance(x, Var) and not x.is_finished:
        fast = None
    if fast is not None:
        if not _CUDA_INDEXING_LOADED:
            _ensure_cuda_indexing()
        if (type(dim) is int
                and fast[0].generation == fast[1][0]
                and fast[1][1]
                and try_dispatch is fast[2]
                and fast[0].try_dispatch is fast[2]
                and fast[0].select_kernel is fast[3]
                and fast[0].dispatch_context is fast[4]
                and fast[0]._candidates is fast[5]
                and fast[0].dispatch_context._backend_of is fast[6]
                and _indexing_dim is fast[7]
                and _indexing_index is fast[8]
                and _jittor_dtype_name is fast[9]):
            res = fast[10](x, index, dim, strict, 3)
            if res is not None:
                return res
    # The native builder validates the ordinary integer-index contract and
    # builds the same GetitemOp. Custom selectors, tensor methods, invalid
    # arguments and all other index dtypes continue through this Python owner.
    native = getattr(try_dispatch, "_native_gather", None)
    if native is not None and not strict:
        result = native(x, dim, index, None)
        if result is not NotImplemented:
            return result
    dim = _indexing_dim("gather", x, dim)
    if not isinstance(index, Var):
        raise TypeError("gather: index must be a jt.Var, got %s"
                        % type(index).__name__)
    if x.ndim == 0 and index.ndim == 0:
        _indexing_index("gather", x, dim, index, bounded=True)
        return x.clone()
    if index.numel() == 0:
        return x.reshape((-1,))[:0].reshape(index.shape)
    _indexing_index("gather", x, dim, index, bounded=True)
    same_non_dim = (
        isinstance(x, Var) and isinstance(index, Var)
        and all(index.shape[a] == x.shape[a] for a in range(x.ndim) if a != dim)
    )
    _ensure_cuda_indexing()
    if (fast is not None
            and fast[11]("tensor.gather", _CANONICAL_GATHER_CUDA, _CANONICAL_GATHER_SUPPORTS)
            and same_non_dim
            and not (x.ndim == 3 and dim == 2 and _jittor_dtype_name(x.dtype) == "float32")):
        res = fast[10](x, index, dim, strict)
        if res is not None:
            return res
    result = try_dispatch("tensor.gather", x, dim, index)
    if result is not None:
        return result
    if same_non_dim:
        res = _BACKEND_GATHER(x, index, dim, strict)
        if res is not None:
            return res
    if strict:
        guard = _torch_cuda_index_guard(x, index, dim)
        if guard is not None:
            guard.sync()
    indexes = [f'i{i}' for i in range(index.ndim)]
    indexes[dim] = index
    return x.getitem(tuple(indexes))


_ORIG_INDEXING_DIM = _indexing_dim
_ORIG_INDEXING_INDEX = _indexing_index
_ORIG_DTYPE_NAME = _jittor_dtype_name
gather._cuda_fast = (
    _dispatch,
    _GATHER_SOLO_STATE,
    _ORIG_TRY_DISPATCH,
    _ORIG_SELECT_KERNEL,
    _ORIG_DISPATCH_CONTEXT,
    _ORIG_CANDIDATES,
    _ORIG_BACKEND_OF,
    _ORIG_INDEXING_DIM,
    _ORIG_INDEXING_INDEX,
    _ORIG_DTYPE_NAME,
    _BACKEND_GATHER,
    _only_builtin_cuda_provider,
)


def isin(elements, test_elements, assume_unique=False, invert=False):

    import jittor as jt
    if not isinstance(elements, Var):
        elements = jt.array(elements)
    if not isinstance(test_elements, Var):
        test_elements = jt.array(test_elements)
    flat_test = test_elements.reshape((-1,))
    if flat_test.numel() == 0:
        from .._core.var import _zeros_with_frontend
        res = _zeros_with_frontend(elements, elements.shape, "bool")
        return jt.logical_not(res) if invert else res
    comparison = elements.unsqueeze(-1) == flat_test
    result = comparison.any(dim=-1)

    if invert:
        result = jt.logical_not(result)

    return result
