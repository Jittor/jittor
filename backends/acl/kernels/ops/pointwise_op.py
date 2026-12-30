"""Native CANN aclnn pointwise math, predicate, clamp, and stat-reduction kernels."""

import jittor as jt
from jittor.nn.functional.loss import _reduce_broadcast_grad
from ._code import acl_emit, acl_program, cached_program, canonical_dtype_name, scalar_key

_PROGRAMS = {}


def _unary_emit(op_name, x, out_dtype=None):
    prog = cached_program(
        _PROGRAMS,
        ("unary", op_name),
        lambda: acl_program("Unary", 1, 1, attributes={"operation": op_name}),
    )
    return acl_emit(prog, [x], [out_dtype or x.dtype], [x.shape])[0]


def _clamp_scalar_emit(x, lo, hi, has_min, has_max):
    key = ("clamp_scalar", scalar_key(lo), scalar_key(hi), has_min, has_max)
    attrs = {"minVal": lo, "maxVal": hi, "hasMin": has_min, "hasMax": has_max}
    prog = cached_program(_PROGRAMS, key, lambda: acl_program("ClampScalar", 1, 1, attributes=attrs))
    return acl_emit(prog, [x], [x.dtype], [x.shape])[0]


class ClampScalarACL(jt.Function):
    def execute(self, x, min_val, max_val, has_min, has_max):
        self.x = x
        self.has_min, self.has_max = bool(has_min), bool(has_max)
        self.lo = 0.0 if not self.has_min else float(min_val)
        self.hi = 0.0 if not self.has_max else float(max_val)
        return _clamp_scalar_emit(x, self.lo, self.hi, self.has_min, self.has_max)

    def grad(self, grad_output):
        if self.has_min and self.has_max:
            in_range = (self.x >= self.lo) & (self.x <= self.hi)
        elif self.has_min:
            in_range = self.x >= self.lo
        else:
            in_range = self.x <= self.hi
        return jt.ternary(in_range, grad_output, jt.zeros_like(grad_output))


_CE_UNARY_CLAMP = None
_CE_UNARY_CLAMP_PROBED = False


def clamp_scalar_fast(x, min_val, max_val, has_min, has_max):
    global _CE_UNARY_CLAMP, _CE_UNARY_CLAMP_PROBED
    if getattr(jt.flags, "no_grad", 0) or x.is_stop_grad():
        hmin, hmax = bool(has_min), bool(has_max)
        lo = 0.0 if not hmin else float(min_val)
        hi = 0.0 if not hmax else float(max_val)
        if not _CE_UNARY_CLAMP_PROBED:
            _CE_UNARY_CLAMP = getattr(jt.core, "_cuda_eager_unary", None)
            _CE_UNARY_CLAMP_PROBED = True
        if _CE_UNARY_CLAMP is not None:
            cflags = (1 if hmin else 0) | (2 if hmax else 0)
            out = _CE_UNARY_CLAMP(x, 27, lo, hi, cflags)
            if out is not None:
                return out
        return _clamp_scalar_emit(x, lo, hi, hmin, hmax)
    return ClampScalarACL.apply(x, min_val, max_val, has_min, has_max)


class _UnaryFuncACL(jt.Function):
    _op_name = ""
    _save = "none"

    @classmethod
    def apply(cls, x):
        if jt.flags.no_grad or x.is_stop_grad():
            return _unary_emit(cls._op_name, x)
        return cls()._run_call(x)

    def execute(self, x):
        y = _unary_emit(self._op_name, x)
        if self._save == "x":
            self.x = x
        elif self._save == "y":
            self.y = y
        return y


class RsqrtACL(_UnaryFuncACL):
    _op_name, _save = "Rsqrt", "y"

    def grad(self, grad_out):
        # For small inputs the FP16 reciprocal root can be finite while its
        # square overflows, turning even a zero upstream gradient into NaN.
        if canonical_dtype_name(self.y.dtype) == "float16":
            with jt.flag_scope(amp_reg=0):
                y = self.y.cast("float32")
                dx = grad_out.cast("float32") * (-0.5 * (y * y) * y)
                return dx.cast("float16")
        return grad_out * (-0.5 * (self.y * self.y) * self.y)


class Log2ACL(_UnaryFuncACL):
    _op_name, _save = "Log2", "x"
    def grad(self, grad_out): return (grad_out * 1.4426950408889634) / self.x


class Expm1ACL(_UnaryFuncACL):
    _op_name, _save = "Expm1", "y"
    def grad(self, grad_out): return grad_out * (self.y + 1.0)


class ReciprocalACL(_UnaryFuncACL):
    _op_name, _save = "Reciprocal", "y"
    def grad(self, grad_out): return -grad_out * (self.y * self.y)


class SignACL(_UnaryFuncACL):
    _op_name = "Sign"
    def grad(self, grad_out): return jt.zeros_like(grad_out)


class TruncACL(_UnaryFuncACL):
    _op_name = "Trunc"
    def grad(self, grad_out): return jt.zeros_like(grad_out)


def isfinite_emit(x):
    return _unary_emit("IsFinite", x, out_dtype="bool")


def isinf_emit(x):
    return _unary_emit("IsInf", x, out_dtype="bool")


def _broadcast_shape(s1, s2):
    r1, r2 = len(s1), len(s2)
    ndim = max(r1, r2)
    out = []
    for i in range(ndim):
        d1 = int(s1[i - (ndim - r1)]) if i >= ndim - r1 else 1
        d2 = int(s2[i - (ndim - r2)]) if i >= ndim - r2 else 1
        if d1 == d2 or d1 == 1:
            out.append(d2)
        elif d2 == 1:
            out.append(d1)
        else:
            return None
    return out


class LogAddExpACL(jt.Function):
    @classmethod
    def apply(cls, a, b):
        if jt.flags.no_grad or (a.is_stop_grad() and b.is_stop_grad()):
            out_shape = _broadcast_shape(a.shape, b.shape)
            if out_shape is None:
                raise ValueError(f"logaddexp shapes {tuple(a.shape)} and {tuple(b.shape)} cannot broadcast")
            prog = cached_program(_PROGRAMS, "logaddexp", lambda: acl_program("LogAddExp", 2, 1))
            return acl_emit(prog, [a, b], [a.dtype], [out_shape])[0]
        return cls()._run_call(a, b)

    def execute(self, a, b):
        out_shape = _broadcast_shape(a.shape, b.shape)
        if out_shape is None:
            raise ValueError(f"logaddexp shapes {tuple(a.shape)} and {tuple(b.shape)} cannot broadcast")
        prog = cached_program(_PROGRAMS, "logaddexp", lambda: acl_program("LogAddExp", 2, 1))
        y = acl_emit(prog, [a, b], [a.dtype], [out_shape])[0]
        self.a, self.b, self.y = a, b, y
        return y

    def grad(self, grad_out):
        da = None if self.a.is_stop_grad() else _reduce_broadcast_grad(grad_out * jt.exp(self.a - self.y), self.a.shape)
        db = None if self.b.is_stop_grad() else _reduce_broadcast_grad(grad_out * jt.exp(self.b - self.y), self.b.shape)
        return da, db


def _reduce_output_shape(shape, dims, keepdim):
    dim_set = set(dims)
    return [1 if i in dim_set else int(s) for i, s in enumerate(shape) if keepdim or i not in dim_set]


def _kept_shape(shape, dims):
    dim_set = set(dims)
    return [1 if i in dim_set else int(s) for i, s in enumerate(shape)]


class LogSumExpACL(jt.Function):
    def execute(self, x, dims, keepdim):
        dims_tuple = tuple(int(d) for d in dims)
        keep = bool(keepdim)
        self.x, self.dims, self.keepdim = x, dims_tuple, keep
        attrs = {"dims": list(dims_tuple), "correction": 0, "keepdim": keep}
        prog = cached_program(_PROGRAMS, ("logsumexp", dims_tuple, keep), lambda: acl_program("LogSumExp", 1, 1, attributes=attrs))
        self.y = acl_emit(prog, [x], [x.dtype], [_reduce_output_shape(x.shape, dims_tuple, keep)])[0]
        return self.y

    def grad(self, grad_out):
        kshape = _kept_shape(self.x.shape, self.dims)
        g_kept = grad_out if self.keepdim else grad_out.reshape(kshape)
        if len(self.dims) == 1:
            return g_kept * jt.nn.softmax(self.x, dim=self.dims[0])
        y_kept = self.y if self.keepdim else self.y.reshape(kshape)
        return g_kept * jt.exp(self.x - y_kept)


class VarStdACL(jt.Function):
    def execute(self, x, dims, correction, keepdim, is_std):
        dims_tuple = tuple(int(d) for d in dims)
        corr, keep, is_std = int(correction), bool(keepdim), bool(is_std)
        self.x, self.dims, self.correction, self.keepdim, self.is_std = x, dims_tuple, corr, keep, is_std
        op_name = "Std" if is_std else "VarCorrection"
        attrs = {"dims": list(dims_tuple), "correction": corr, "keepdim": keep}
        prog = cached_program(_PROGRAMS, (op_name, dims_tuple, corr, keep), lambda: acl_program(op_name, 1, 1, attributes=attrs))
        self.y = acl_emit(prog, [x], [x.dtype], [_reduce_output_shape(x.shape, dims_tuple, keep)])[0]
        return self.y

    def grad(self, grad_out):
        kshape = _kept_shape(self.x.shape, self.dims)
        g_kept = grad_out if self.keepdim else grad_out.reshape(kshape)
        n = 1
        for d in self.dims:
            n *= int(self.x.shape[d])
        denom = float(max(n - self.correction, 0))
        if denom == 0.0:
            return jt.full_like(self.x, float("nan"))
        diff = self.x - self.x.mean(list(self.dims), keepdims=True)
        if not self.is_std:
            return g_kept * (2.0 / denom) * diff
        y_kept = self.y if self.keepdim else self.y.reshape(kshape)
        pos = y_kept > 0
        safe_y = jt.ternary(pos, y_kept, jt.ones_like(y_kept))
        grad = (g_kept * diff) / (denom * safe_y)
        zero_std = y_kept == 0
        return jt.ternary(zero_std, jt.zeros_like(grad), grad)
