from collections import OrderedDict
import jittor as jt

from ._code import acl_emit, acl_program

_RANGE_PROGRAMS = OrderedDict()
_RANGE_CACHE_LIMIT = 256


def _get_range_program(max_len: int):
    prog = _RANGE_PROGRAMS.get(max_len)
    if prog is not None:
        _RANGE_PROGRAMS.move_to_end(max_len)
        return prog
    prog = acl_program(
        "Range",
        0,
        1,
        attributes={"start": 0, "end": max_len, "step": 1},
    )
    _RANGE_PROGRAMS[max_len] = prog
    if len(_RANGE_PROGRAMS) > _RANGE_CACHE_LIMIT:
        _RANGE_PROGRAMS.popitem(last=False)
    return prog


class IndexACL(jt.Function):
    def __init__(self):
        super(IndexACL, self).__init__()

    def execute(self, inshape: list, dim=None, dtype="int32"):
        dim_input = dim
        if dim == None:
            dim = [i for i in range(len(inshape))]
        elif type(dim) == int:
            dim = [dim]
        out_dtype = jt.dtype(dtype)
        results = []

        for i, d in enumerate(dim):
            max_len = int(inshape[d])
            result = acl_emit(
                _get_range_program(max_len),
                [],
                [out_dtype],
                [[max_len]],
            )[0]
            if len(inshape) > 1:
                broadcast_dims = list(range(len(inshape)))
                broadcast_dims.remove(d)
                result = jt.broadcast(result, shape=inshape, dims=broadcast_dims)
            results.append(result)

        if len(results) != 1 or dim_input == None:
            return tuple(results)
        elif len(results) == 1 and dim_input != None:
            return results[0]
        else:
            return results

    def grad(self, grad_output):
        return grad_output
