import jittor as jt
from ._code import acl_emit, acl_program


#: One assembled program per diagonal; the gradient uses the same one, because
#: the derivative of ``triu(x, k)`` masks with exactly the same triangle.
_TRIU_PROGRAMS = {}


def _triu_program(diagonal):
    program = _TRIU_PROGRAMS.get(diagonal)
    if program is None:
        program = acl_program("Triu", 1, 1, attributes={"diagonal": diagonal})
        _TRIU_PROGRAMS[diagonal] = program
    return program


def triu_acl_emit(x, diagonal=0):
    return acl_emit(_triu_program(int(diagonal)), [x], [x.dtype], [x.shape])[0]


def tril_acl_emit(x, diagonal=0):
    return acl_emit(_tril_program(int(diagonal)), [x], [x.dtype], [x.shape])[0]


def diag_acl_emit(x, diagonal=0):
    d = int(diagonal)
    in_shape = tuple(int(s) for s in x.shape)
    if x.ndim == 1:
        n = in_shape[0] + abs(d)
        out_shape = (n, n)
    else:
        rows, cols = in_shape
        length = max(0, min(rows, cols - d)) if d >= 0 else max(0, min(rows + d, cols))
        out_shape = (length,)
    src = x if x._storage_is_contiguous() else x.contiguous()
    return acl_emit(_diag_program(d), [src], [src.dtype], [out_shape])[0]


class TriuACL(jt.Function):
    def execute(self, input, diagonal):
        self.diagonal = diagonal
        return acl_emit(
            _triu_program(diagonal), [input], [input.dtype], [input.shape]
        )[0]

    def grad(self, grad_output):
        # ``triu`` zeroes everything below the diagonal, so those inputs have
        # no influence on the output and their gradient is zero. Returning
        # ``grad_output`` unchanged handed every masked-out element the
        # upstream gradient instead; jittor's own portable triu (index +
        # ternary) has always produced the masked one, and so does torch.
        return acl_emit(
            _triu_program(self.diagonal), [grad_output],
            [grad_output.dtype], [grad_output.shape],
        )[0]


_TRIL_PROGRAMS = {}
_DIAG_PROGRAMS = {}
_CUMMIN_PROGRAMS = {}
_CUMMAX_PROGRAMS = {}
_HISTC_PROGRAMS = {}
_ATAN2_PROGRAM = [None]


def _tril_program(diagonal):
    program = _TRIL_PROGRAMS.get(diagonal)
    if program is None:
        program = acl_program("Tril", 1, 1, attributes={"diagonal": int(diagonal)})
        _TRIL_PROGRAMS[diagonal] = program
    return program


class TrilACL(jt.Function):
    def execute(self, input, diagonal):
        self.diagonal = int(diagonal)
        return acl_emit(
            _tril_program(self.diagonal), [input], [input.dtype], [input.shape]
        )[0]

    def grad(self, grad_output):
        return acl_emit(
            _tril_program(self.diagonal), [grad_output],
            [grad_output.dtype], [grad_output.shape],
        )[0]


def _diag_program(diagonal):
    program = _DIAG_PROGRAMS.get(diagonal)
    if program is None:
        program = acl_program("Diag", 1, 1, attributes={"diagonal": int(diagonal)})
        _DIAG_PROGRAMS[diagonal] = program
    return program


class DiagACL(jt.Function):
    def execute(self, x, diagonal):
        d = int(diagonal)
        self._diagonal = d
        self._in_shape = tuple(int(s) for s in x.shape)
        if x.ndim == 1:
            n = self._in_shape[0] + abs(d)
            out_shape = (n, n)
        else:
            rows, cols = self._in_shape
            length = max(0, min(rows, cols - d)) if d >= 0 else max(0, min(rows + d, cols))
            out_shape = (length,)
        return acl_emit(_diag_program(d), [x.contiguous()], [x.dtype], [out_shape])[0]

    def grad(self, grad_output):
        d = self._diagonal
        in_shape = self._in_shape
        if len(in_shape) == 1:
            return acl_emit(_diag_program(d), [grad_output.contiguous()],
                            [grad_output.dtype], [in_shape])[0]
        rows, cols = in_shape
        if rows == cols:
            return acl_emit(_diag_program(d), [grad_output.contiguous()],
                            [grad_output.dtype], [in_shape])[0]
        # Rectangular 2D -> 1D: embed 1D grad on diagonal of (rows, cols)
        n = int(grad_output.shape[0]) + abs(d)
        sq = acl_emit(_diag_program(d), [grad_output.contiguous()],
                      [grad_output.dtype], [(n, n)])[0]
        if n >= rows and n >= cols:
            return sq[:rows, :cols]
        out = jt.zeros(in_shape, dtype=grad_output.dtype)
        r_copy = min(rows, n)
        c_copy = min(cols, n)
        out[:r_copy, :c_copy] = sq[:r_copy, :c_copy]
        return out


def _cummin_program(dim):
    program = _CUMMIN_PROGRAMS.get(dim)
    if program is None:
        program = acl_program("Cummin", 1, 2, attributes={"dim": int(dim)})
        _CUMMIN_PROGRAMS[dim] = program
    return program


class CumminACL(jt.Function):
    def execute(self, x, dim):
        d = int(dim)
        self._dim = d
        self._in_shape = tuple(int(s) for s in x.shape)
        self._in_dtype = x.dtype
        vals, idx = acl_emit(
            _cummin_program(d), [x.contiguous()], [x.dtype, "int64"], [x.shape, x.shape]
        )
        self._idx = idx
        return vals, idx

    def grad(self, grad_vals, _grad_idx=None):
        if grad_vals is None:
            return jt.zeros(self._in_shape, dtype=self._in_dtype)
        zeros = jt.zeros(self._in_shape, dtype=grad_vals.dtype)
        return zeros.scatter(self._dim, self._idx, grad_vals, reduce="add")


def _cummax_program(dim):
    program = _CUMMAX_PROGRAMS.get(dim)
    if program is None:
        program = acl_program("Cummax", 1, 2, attributes={"dim": int(dim)})
        _CUMMAX_PROGRAMS[dim] = program
    return program


class CummaxACL(jt.Function):
    def execute(self, x, dim):
        d = int(dim)
        self._dim = d
        self._in_shape = tuple(int(s) for s in x.shape)
        self._in_dtype = x.dtype
        vals, idx = acl_emit(
            _cummax_program(d), [x.contiguous()], [x.dtype, "int64"], [x.shape, x.shape]
        )
        self._idx = idx
        return vals, idx

    def grad(self, grad_vals, _grad_idx=None):
        if grad_vals is None:
            return jt.zeros(self._in_shape, dtype=self._in_dtype)
        zeros = jt.zeros(self._in_shape, dtype=grad_vals.dtype)
        return zeros.scatter(self._dim, self._idx, grad_vals, reduce="add")


def histc_acl_call(x, bins, min_val, max_val):
    dt = str(x.dtype).replace("torch.", "")
    cast_bf16 = dt == "bfloat16"
    src = x.cast("float32") if cast_bf16 else x
    key = (int(bins), float(min_val), float(max_val))
    prog = _HISTC_PROGRAMS.get(key)
    if prog is None:
        prog = acl_program(
            "Histc", 1, 1,
            attributes={"bins": int(bins), "minVal": float(min_val), "maxVal": float(max_val)},
        )
        if len(_HISTC_PROGRAMS) >= 64:
            _HISTC_PROGRAMS.clear()
        _HISTC_PROGRAMS[key] = prog
    out = acl_emit(prog, [src.contiguous()], [src.dtype], [(int(bins),)])[0]
    return out.cast("bfloat16") if cast_bf16 else out


def _bcast_shape(a, b):
    na, nb = len(a), len(b)
    n = max(na, nb)
    out = []
    for i in range(1, n + 1):
        da = int(a[-i]) if i <= na else 1
        db = int(b[-i]) if i <= nb else 1
        if da != db and da != 1 and db != 1:
            return None
        out.append(max(da, db))
    return tuple(reversed(out))


def _reduce_bcast(g, target_shape):
    t = tuple(int(s) for s in target_shape)
    if tuple(int(s) for s in g.shape) == t:
        return g
    extra = g.ndim - len(t)
    dims = list(range(extra))
    for i, sz in enumerate(t):
        if sz == 1 and int(g.shape[extra + i]) != 1:
            dims.append(extra + i)
    if dims:
        g = g.sum(dims=dims, keepdims=True)
    return g.reshape(t)


class Atan2ACL(jt.Function):
    def execute(self, y, x):
        self._y = y
        self._x = x
        out_shape = _bcast_shape(y.shape, x.shape)
        if out_shape is None:
            return None
        prog = _ATAN2_PROGRAM[0]
        if prog is None:
            prog = acl_program("Atan2", 2, 1)
            _ATAN2_PROGRAM[0] = prog
        return acl_emit(prog, [y.contiguous(), x.contiguous()], [y.dtype], [out_shape])[0]

    def grad(self, grad_out):
        y, x = self._y, self._x
        denom = x * x + y * y
        dy = grad_out * (x / denom)
        dx = -grad_out * (y / denom)
        return _reduce_bcast(dy, y.shape), _reduce_bcast(dx, x.shape)

TriuACL._acl_fast_emit = staticmethod(triu_acl_emit)
TrilACL._acl_fast_emit = staticmethod(tril_acl_emit)
DiagACL._acl_fast_emit = staticmethod(diag_acl_emit)
