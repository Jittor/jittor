from ._code import acl_emit, acl_program
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

_TRUTH_REDUCE_PROGRAMS = {}
_TRUTH_REDUCE_PROGRAM_LIMIT = 256
_DIRECT_TRUTH_DTYPES = frozenset(("bool", "float16", "bfloat16", "float32", "int32", "int64"))


def _normalize_dims(input, dim):
    if dim is None or (isinstance(dim, (list, tuple)) and not dim):
        return tuple(range(input.ndim))
    if isinstance(dim, int):
        dims = (dim,)
    elif isinstance(dim, (list, tuple)):
        dims = dim
    else:
        raise TypeError("dim must be an int, tuple, list, or None")

    ndim = input.ndim
    normalized = []
    for axis in dims:
        if not isinstance(axis, int):
            raise TypeError("each reduction dimension must be an int")
        if axis < 0:
            axis += ndim
        if not 0 <= axis < ndim:
            raise ValueError(
                f"dimension {axis} out of range for tensor with {ndim} dimensions"
            )
        if axis in normalized:
            raise ValueError(f"dimension {axis} appears more than once")
        normalized.append(axis)
    return tuple(normalized)


def _truth_reduce_program(dims, reduce_all, keepdims):
    key = (dims, bool(reduce_all), bool(keepdims))
    prog = _TRUTH_REDUCE_PROGRAMS.get(key)
    if prog is None:
        if len(_TRUTH_REDUCE_PROGRAMS) >= _TRUTH_REDUCE_PROGRAM_LIMIT:
            _TRUTH_REDUCE_PROGRAMS.clear()
        prog = acl_program(
            "TruthReduce",
            1,
            1,
            attributes={
                "axes": list(dims),
                "keepdims": bool(keepdims),
                "reduce_all": bool(reduce_all),
            },
        )
        _TRUTH_REDUCE_PROGRAMS[key] = prog
    return prog


def truth_reduce(input, dim, reduce_all, keepdims=False):
    dims = _normalize_dims(input, dim)
    dt = _jittor_dtype_name(input.dtype)
    src = input if dt in _DIRECT_TRUTH_DTYPES else (input != 0)
    if not src._storage_is_contiguous():
        src = src.contiguous()
    if keepdims:
        output_shape = tuple(
            1 if axis in dims else int(size) for axis, size in enumerate(src.shape)
        )
    else:
        output_shape = tuple(
            int(size) for axis, size in enumerate(src.shape) if axis not in dims
        ) or (1,)
    prog = _truth_reduce_program(dims, reduce_all, keepdims)
    return acl_emit(prog, [src], ["bool"], [output_shape])[0]
