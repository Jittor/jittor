"""Native CANN aclnn pointwise math, predicate, clamp, and stat-reduction kernels."""

import math
import jittor as jt
from ._code import acl_emit, acl_program, cached_program, scalar_key

_PROGRAMS = {}




def _unary_emit(op_name, x, out_dtype=None):
    prog = cached_program(_PROGRAMS, 
        ("unary", op_name),
        lambda: acl_program("Unary", 1, 1, attributes={"operation": op_name}),
    )
    return acl_emit(prog, [x], [out_dtype or x.dtype], [x.shape])[0]


from jittor.nn.functional.loss import _reduce_broadcast_grad


class ClampScalarACL(jt.Function):
    def execute(self, x, min_val, max_val, has_min, has_max):
        lo = 0.0 if not has_min else float(min_val)
        hi = 0.0 if not has_max else float(max_val)
        self.x = x
        self.lo = lo
        self.hi = hi
        self.has_min = bool(has_min)
        self.has_max = bool(has_max)
        key = ("clamp_scalar", scalar_key(lo), scalar_key(hi), self.has_min, self.has_max)
        attrs = {"minVal": lo, "maxVal": hi, "hasMin": self.has_min, "hasMax": self.has_max}
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("ClampScalar", 1, 1, attributes=attrs))
        return acl_emit(prog, [x], [x.dtype], [x.shape])[0]

    def grad(self, grad_output):
        if self.has_min and self.has_max:
            in_range = (self.x >= self.lo) & (self.x <= self.hi)
        elif self.has_min:
            in_range = self.x >= self.lo
        else:
            in_range = self.x <= self.hi
        return jt.ternary(in_range, grad_output, jt.zeros_like(grad_output))


def clamp_scalar_fast(x, min_val, max_val, has_min, has_max):
    if getattr(jt.flags, "no_grad", 0) or x.is_stop_grad():
        lo = 0.0 if not has_min else float(min_val)
        hi = 0.0 if not has_max else float(max_val)
        key = ("clamp_scalar", scalar_key(lo), scalar_key(hi), bool(has_min), bool(has_max))
        attrs = {"minVal": lo, "maxVal": hi, "hasMin": bool(has_min), "hasMax": bool(has_max)}
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("ClampScalar", 1, 1, attributes=attrs))
        return acl_emit(prog, [x], [x.dtype], [x.shape])[0]
    return ClampScalarACL.apply(x, min_val, max_val, has_min, has_max)


class RsqrtACL(jt.Function):
    def execute(self, x):
        y = _unary_emit("Rsqrt", x)
        self.y = y
        return y

    def grad(self, grad_out):
        y = self.y
        return grad_out * (-0.5 * (y * y) * y)


class Log2ACL(jt.Function):
    def execute(self, x):
        self.x = x
        return _unary_emit("Log2", x)

    def grad(self, grad_out):
        return (grad_out * 1.4426950408889634) / self.x


class Expm1ACL(jt.Function):
    def execute(self, x):
        y = _unary_emit("Expm1", x)
        self.y = y
        return y

    def grad(self, grad_out):
        return grad_out * (self.y + 1.0)


class ReciprocalACL(jt.Function):
    def execute(self, x):
        y = _unary_emit("Reciprocal", x)
        self.y = y
        return y

    def grad(self, grad_out):
        y = self.y
        return -grad_out * (y * y)


class SignACL(jt.Function):
    def execute(self, x):
        return _unary_emit("Sign", x)

    def grad(self, grad_out):
        return jt.zeros_like(grad_out)


class TruncACL(jt.Function):
    def execute(self, x):
        return _unary_emit("Trunc", x)

    def grad(self, grad_out):
        return jt.zeros_like(grad_out)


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
    def execute(self, a, b):
        out_shape = _broadcast_shape(a.shape, b.shape)
        if out_shape is None:
            raise ValueError(f"logaddexp shapes {tuple(a.shape)} and {tuple(b.shape)} cannot broadcast")
        prog = cached_program(_PROGRAMS, "logaddexp", lambda: acl_program("LogAddExp", 2, 1))
        y = acl_emit(prog, [a, b], [a.dtype], [out_shape])[0]
        self.a = a
        self.b = b
        self.y = y
        return y

    def grad(self, grad_out):
        da = None
        db = None
        if not self.a.is_stop_grad():
            ga = grad_out * jt.exp(self.a - self.y)
            da = _reduce_broadcast_grad(ga, self.a.shape)
        if not self.b.is_stop_grad():
            gb = grad_out * jt.exp(self.b - self.y)
            db = _reduce_broadcast_grad(gb, self.b.shape)
        return da, db


def _reduce_output_shape(shape, dims, keepdim):
    dim_set = set(dims)
    out = []
    for i, s in enumerate(shape):
        if i in dim_set:
            if keepdim:
                out.append(1)
        else:
            out.append(int(s))
    return out


def _kept_shape(shape, dims):
    dim_set = set(dims)
    return [1 if i in dim_set else int(s) for i, s in enumerate(shape)]


class LogSumExpACL(jt.Function):
    def execute(self, x, dims, keepdim):
        dims_tuple = tuple(int(d) for d in dims)
        keep = bool(keepdim)
        self.x = x
        self.dims = dims_tuple
        self.keepdim = keep
        attrs = {"dims": list(dims_tuple), "correction": 0, "keepdim": keep}
        key = ("logsumexp", dims_tuple, keep)
        prog = cached_program(_PROGRAMS, key, lambda: acl_program("LogSumExp", 1, 1, attributes=attrs))
        out_shape = _reduce_output_shape(x.shape, dims_tuple, keep)
        y = acl_emit(prog, [x], [x.dtype], [out_shape])[0]
        self.y = y
        return y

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
        corr = int(correction)
        keep = bool(keepdim)
        is_std = bool(is_std)
        self.x = x
        self.dims = dims_tuple
        self.correction = corr
        self.keepdim = keep
        self.is_std = is_std
        op_name = "Std" if is_std else "VarCorrection"
        attrs = {"dims": list(dims_tuple), "correction": corr, "keepdim": keep}
        key = (op_name, dims_tuple, corr, keep)
        prog = cached_program(_PROGRAMS, key, lambda: acl_program(op_name, 1, 1, attributes=attrs))
        out_shape = _reduce_output_shape(x.shape, dims_tuple, keep)
        y = acl_emit(prog, [x], [x.dtype], [out_shape])[0]
        self.y = y
        return y

    def grad(self, grad_out):
        kshape = _kept_shape(self.x.shape, self.dims)
        g_kept = grad_out if self.keepdim else grad_out.reshape(kshape)
        n = 1
        for d in self.dims:
            n *= int(self.x.shape[d])
        denom = float(max(n - self.correction, 0))
        mean = self.x.mean(list(self.dims), keepdims=True)
        diff = self.x - mean
        if denom == 0.0:
            return jt.full_like(self.x, float("nan"))
        if not self.is_std:
            return g_kept * (2.0 / denom) * diff
        y_kept = self.y if self.keepdim else self.y.reshape(kshape)
        return (g_kept * diff) / (denom * y_kept)
