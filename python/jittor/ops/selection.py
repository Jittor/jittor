"""Selection tensor operations."""

from jittor_core import Var
from .._runtime.dispatch import backend_op, optional_kernel

_BACKEND_GATHER = backend_op("gather")

_ACL_INDEX_SELECT_DTYPES = frozenset(
    ("float16", "bfloat16", "float32", "int32", "int64", "int16", "int8", "uint8", "bool")
)
_ACL_INDEX_SELECT_FLOAT_DTYPES = frozenset(("float16", "bfloat16", "float32"))
_ACL_INDEX_SELECT_RUNNER = None
_JT_MOD = None
_DTYPE_NAME_FN = None


@optional_kernel("misc.index_select", "acl")
def _index_select_acl(input, dim, indices):
    global _ACL_INDEX_SELECT_RUNNER, _JT_MOD, _DTYPE_NAME_FN
    jt = _JT_MOD
    if jt is None:
        import jittor as jt
        from jittor._core.dtypes import dtype_name as _dtype_name
        _JT_MOD = jt
        _DTYPE_NAME_FN = _dtype_name
    else:
        _dtype_name = _DTYPE_NAME_FN
    idx_len = int(indices.shape[0])
    if idx_len == 0 or int(input.numel()) == 0:
        output_shape = list(input.shape)
        output_shape[dim] = idx_len
        return jt.empty(output_shape, dtype=input.dtype)
    in_dt = _dtype_name(input.dtype)
    if in_dt in _ACL_INDEX_SELECT_DTYPES:
        idx = indices
        idx_dt = _dtype_name(idx.dtype)
        if idx_dt not in ("int32", "int64"):
            idx = idx.cast("int64")
        need_grad = (
            not getattr(jt.flags, "no_grad", 0)
            and not input.is_stop_grad()
            and in_dt in _ACL_INDEX_SELECT_FLOAT_DTYPES
        )
        if not need_grad:
            eager_isel = getattr(jt.core, "_acl_eager_index_select", None)
            if eager_isel is not None:
                eager_out = eager_isel(input, int(dim), idx)
                if eager_out is not None:
                    return eager_out
        if need_grad:
            from jittor.backends.acl.kernels.ops.gather_scatter_op import IndexSelectACL
            return IndexSelectACL()(input, dim, idx, need_grad=True)
        runner = _ACL_INDEX_SELECT_RUNNER
        if runner is None:
            from jittor.backends.acl.kernels.ops.gather_scatter_op import IndexSelectACL
            runner = _ACL_INDEX_SELECT_RUNNER = IndexSelectACL()
        return runner(input, dim, idx, need_grad=False)
    ndim = input.ndim
    output_shape = list(input.shape)
    output_shape[dim] = idx_len
    index_shape = [1] * ndim
    index_shape[dim] = idx_len
    index = indices.reshape(index_shape).broadcast(output_shape)
    return jt.gather(input, dim, index)


def index_select(input: Var, dim: int, indices: Var) -> Var:
    '''Returns a new var which indexes the x var along dimension dim using the entries in index.

The returned var has the same number of dimensions as the original var (x). The dimth dimension has the same size as the length of index; other dimensions have the same size as in the original tensor.

    :param input: the input tensor.
    :param dim:  the dimension to index.
    :param indices:  the 1-D tensor containing the indices to index.

    Example::

        x = jt.randn(3, 4)
        indices = jt.array([2, 1])
        y = jt.index_select(x, 0, indices)
        assert jt.all_equal(y, x[indices])
        y = jt.index_select(x, 1, indices)
        assert jt.all_equal(y, x[:, indices])


    '''
    ndim = input.ndim
    original_dim = dim
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-ndim}, {ndim - 1}], but got {original_dim})"
        )
    if not isinstance(indices, Var):
        raise TypeError(
            "index_select: index must be a jt.Var, got %s"
            % type(indices).__name__)
    if indices.ndim != 1:
        # ``input[..., indices]`` happily takes an index of any rank and folds
        # it into the output shape, so a 2-D index against a [3,4] input used
        # to return a [2,2,4] var instead of being rejected. torch requires a
        # vector here and raises IndexError; so does this.
        raise IndexError(
            "index_select: index is supposed to be a vector, but got a %d-D "
            "index of shape %s" % (indices.ndim, list(indices.shape)))
    result = _index_select_acl(input, dim, indices)
    if result is not None:
        return result
    res = _BACKEND_GATHER(input, indices, dim, 1)
    if res is not None:
        return res
    return input[(slice(None),) * dim + (indices,)]
