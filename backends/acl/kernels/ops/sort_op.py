"""Native ACL ordering, selection, search, and unique operators."""
import jittor as jt
from ._code import acl_emit, acl_program

_SORT_PROGRAMS = {}
_ARGSORT_PROGRAMS = {}
_KTH_PROGRAMS = {}
_MEDIAN_PROGRAM = [None]
_MEDIAN_DIM_PROGRAMS = {}
_SEARCH_PROGRAMS = {}
_UNIQUE_PROGRAMS = {}


def sort_acl_call(x, dim, descending=False, stable=False):
    dt = str(x.dtype).replace("torch.", "")
    cast_bf16 = dt == "bfloat16"
    src = x.cast("float32") if cast_bf16 else x
    key = (int(dim), bool(descending), bool(stable))
    prog = _SORT_PROGRAMS.get(key)
    if prog is None:
        prog = acl_program(
            "Sort", 1, 2,
            attributes={
                "stable": bool(stable),
                "dim": int(dim),
                "descending": bool(descending),
            },
        )
        _SORT_PROGRAMS[key] = prog
    src_c = src if src._storage_is_contiguous() else src.contiguous()
    vals, indices = acl_emit(prog, [src_c], [src_c.dtype, "int64"], [src_c.shape, src_c.shape])
    if cast_bf16:
        vals = vals.cast("bfloat16")
    return vals, indices


def argsort_acl_call(x, dim, descending):
    key = (int(dim), bool(descending))
    prog = _ARGSORT_PROGRAMS.get(key)
    if prog is None:
        prog = acl_program("Argsort", 1, 1, attributes={"dim": int(dim), "descending": bool(descending)})
        _ARGSORT_PROGRAMS[key] = prog
    return acl_emit(prog, [x.contiguous()], ["int64"], [x.shape])[0]


class KthvalueACL(jt.Function):
    def execute(self, x, k, dim, keepdim):
        self._in_shape = tuple(int(s) for s in x.shape)
        self._dim = int(dim)
        self._keepdim = bool(keepdim)
        self._in_dtype = x.dtype
        dt = str(x.dtype).replace("torch.", "")
        cast_bf16 = dt == "bfloat16"
        src = x.cast("float32") if cast_bf16 else x
        out_shape = list(self._in_shape)
        if self._keepdim:
            out_shape[self._dim] = 1
        else:
            out_shape.pop(self._dim)
        out_shape_t = tuple(out_shape) if out_shape else (1,)
        key = (int(k), self._dim, self._keepdim)
        prog = _KTH_PROGRAMS.get(key)
        if prog is None:
            prog = acl_program(
                "Kthvalue", 1, 2,
                attributes={"k": int(k), "dim": self._dim, "keepdim": self._keepdim},
            )
            if len(_KTH_PROGRAMS) >= 64:
                _KTH_PROGRAMS.clear()
            _KTH_PROGRAMS[key] = prog
        vals, idx = acl_emit(prog, [src.contiguous()], [src.dtype, "int64"], [out_shape_t, out_shape_t])
        if not out_shape:
            vals = vals.reshape(())
            idx = idx.reshape(())
        if cast_bf16:
            vals = vals.cast("bfloat16")
        self._idx = idx
        return vals, idx

    def grad(self, grad_vals, _grad_idx=None):
        if grad_vals is None:
            return jt.zeros(self._in_shape, dtype=self._in_dtype)
        g = grad_vals
        idx = self._idx
        if not self._keepdim:
            if len(self._in_shape) == 1:
                g = g.reshape((1,))
                idx = idx.reshape((1,))
            else:
                g = g.unsqueeze(self._dim)
                idx = idx.unsqueeze(self._dim)
        zeros = jt.zeros(self._in_shape, dtype=g.dtype)
        return zeros.scatter(self._dim, idx, g, reduce="add")


class MedianDimACL(jt.Function):
    def execute(self, x, dim, keepdim):
        self._in_shape = tuple(int(s) for s in x.shape)
        self._dim = int(dim)
        self._keepdim = bool(keepdim)
        self._in_dtype = x.dtype
        dt = str(x.dtype).replace("torch.", "")
        cast_bf16 = dt == "bfloat16"
        src = x.cast("float32") if cast_bf16 else x
        out_shape = list(self._in_shape)
        if self._keepdim:
            out_shape[self._dim] = 1
        else:
            out_shape.pop(self._dim)
        out_shape_t = tuple(out_shape) if out_shape else (1,)
        key = (self._dim, self._keepdim)
        prog = _MEDIAN_DIM_PROGRAMS.get(key)
        if prog is None:
            prog = acl_program(
                "MedianDim", 1, 2,
                attributes={"dim": self._dim, "keepdim": self._keepdim},
            )
            _MEDIAN_DIM_PROGRAMS[key] = prog
        vals, idx = acl_emit(prog, [src.contiguous()], [src.dtype, "int64"], [out_shape_t, out_shape_t])
        if not out_shape:
            vals = vals.reshape(())
            idx = idx.reshape(())
        if cast_bf16:
            vals = vals.cast("bfloat16")
        self._idx = idx
        return vals, idx

    def grad(self, grad_vals, _grad_idx=None):
        if grad_vals is None:
            return jt.zeros(self._in_shape, dtype=self._in_dtype)
        g = grad_vals
        idx = self._idx
        if not self._keepdim:
            if len(self._in_shape) == 1:
                g = g.reshape((1,))
                idx = idx.reshape((1,))
            else:
                g = g.unsqueeze(self._dim)
                idx = idx.unsqueeze(self._dim)
        zeros = jt.zeros(self._in_shape, dtype=g.dtype)
        return zeros.scatter(self._dim, idx, g, reduce="add")


def median_full_acl_call(x):
    dt = str(x.dtype).replace("torch.", "")
    cast_bf16 = dt == "bfloat16"
    src = x.cast("float32") if cast_bf16 else x
    prog = _MEDIAN_PROGRAM[0]
    if prog is None:
        prog = acl_program("Median", 1, 1)
        _MEDIAN_PROGRAM[0] = prog
    out = acl_emit(prog, [src.contiguous()], [src.dtype], [(1,)])[0].reshape(())
    return out.cast("bfloat16") if cast_bf16 else out


def searchsorted_acl_call(sorted_seq, values, right, out_int32):
    dt = str(sorted_seq.dtype).replace("torch.", "")
    cast_bf16 = dt == "bfloat16"
    s_in = sorted_seq.cast("float32") if cast_bf16 else sorted_seq
    v_in = values.cast("float32") if cast_bf16 else values
    key = (bool(out_int32), bool(right))
    prog = _SEARCH_PROGRAMS.get(key)
    if prog is None:
        prog = acl_program(
            "SearchSorted", 2, 1,
            attributes={"outInt32": bool(out_int32), "right": bool(right)},
        )
        _SEARCH_PROGRAMS[key] = prog
    out_dtype = "int32" if out_int32 else "int64"
    return acl_emit(prog, [s_in.contiguous(), v_in.contiguous()], [out_dtype], [v_in.shape])[0]


def unique2_acl_call(x, sorted=True, return_inverse=False, return_counts=False):
    dt = str(x.dtype).replace("torch.", "")
    cast_bf16 = dt == "bfloat16"
    src = x.cast("float32") if cast_bf16 else x
    n = int(src.numel())
    key = (bool(sorted), bool(return_inverse), bool(return_counts))
    prog = _UNIQUE_PROGRAMS.get(key)
    if prog is None:
        prog = acl_program(
            "Unique2", 1, 4,
            attributes={
                "sorted": bool(sorted),
                "returnInverse": bool(return_inverse),
                "returnCounts": bool(return_counts),
            },
        )
        _UNIQUE_PROGRAMS[key] = prog
    inv_shape = x.shape if return_inverse else (1,)
    cnt_shape = (n,) if return_counts else (1,)
    val_buf, inv_buf, cnt_buf, len_buf = acl_emit(
        prog, [src.contiguous()],
        [src.dtype, "int64", "int64", "int64"],
        [(n,), inv_shape, cnt_shape, (1,)],
    )
    m = int(len_buf.item())
    vals = val_buf[:m]
    if cast_bf16:
        vals = vals.cast("bfloat16")
    if not return_inverse and not return_counts:
        return vals
    out = [vals]
    if return_inverse:
        out.append(inv_buf)
    if return_counts:
        out.append(cnt_buf[:m])
    return tuple(out)
