"""Dense FP32 forward kernels. The public linalg Functions own the adjoints."""
import numpy as np

import jittor as jt
from .._soc import soc_name


def supported(*inputs):
    return soc_name().startswith("Ascend910B") and all(
        2 <= x.ndim <= 8 for x in inputs)


def _run(name, inputs, *shapes):
    from ._code import acl_code
    return acl_code(name, [x.contiguous() for x in inputs],
                    output_shapes=list(shapes), output_dtypes=[inputs[0].dtype] * len(shapes))


def svd(x, full=False, vectors=True):
    batch = tuple(x.shape[:-2])
    m, n = x.shape[-2:]
    k = min(m, n)
    su = batch + (m, m if full else k)
    ss = batch + (k,)
    sv = batch + (n, n if full else k)
    if not x.numel():
        def basis(shape):
            if full and vectors and all(shape):
                return _eye(x, shape[-1]).broadcast(shape)
            return x.new_zeros(shape)
        return basis(su), x.new_zeros(ss), basis(sv).transpose(-1, -2)
    u, s, v = _run("Svd" if vectors else "SvdValues", [x], su, ss, sv)
    return u, s, v.transpose(-1, -2)


def svd_full(x):
    return svd(x, full=True)


def svd_values(x):
    # CANN 9.1.1 leaves the vector buffers unwritten with computeUV=false.
    return svd(x, vectors=False)[1]


def _matmul(a, b):
    # Solve must retain FP32 even if the model enables HF32 for other products.
    return jt.core.ops.mapped_matmul(a, b, False, False, False)


def _eye(x, size=None):
    from jittor._core.var import device_scope_like
    with device_scope_like(x, prefer_reference=True):
        return jt.init.eye(x.shape[-1] if size is None else size, x.dtype)


def _accurate(a, x, b):
    """Certify each component in units of its equation and solution column."""
    row = a.abs().reduce("maximum", -1, keepdims=True)
    col = x.abs().reduce("maximum", -2, keepdims=True)
    scale = row * col
    zero = col == 0
    # Division uses safe placeholders for entries rejected below. For a
    # zero solution column the only valid RHS is the zero column.
    aa = a / jt.where(row > 0, row, 1.)
    xx = x / jt.where(zero, 1., col)
    bb = b / jt.where(scale > 0, scale, 1.)
    valid = jt.isfinite(a).all(-1, keepdims=True) & (row > 0)
    valid = valid & jt.isfinite(x) & jt.isfinite(b) & jt.isfinite(scale)
    valid = valid & jt.isfinite(bb) & (bb.abs() <= 1.e18)
    valid = valid & ((b == 0) | (bb != 0))
    error = (_matmul(aa, xx) - bb).abs()
    bound = _matmul(aa.abs(), xx.abs()) + bb.abs()
    tol = min(1.e-4, 4 * a.shape[-1] * np.finfo(np.float32).eps)
    ok = (scale > 0) & (error <= float(tol) * bound)
    return (valid & jt.where(zero, b == 0, ok)).all().item()


def _jacobi(a, b):
    # Sum 16 terms of the diagonally preconditioned Neumann series.
    eye = _eye(a)
    diagonal = (a * eye).sum(-1, keepdims=True)
    if not (a.abs().sum(-1, keepdims=True) < 3 * diagonal.abs()).all().item():
        return None
    r = eye - a / diagonal
    x = b / diagonal
    for _ in range(3):
        x = x + _matmul(r, x)
        r = _matmul(r, r)
    # The remainder certifies convergence even for zero RHS. It cannot
    # certify the computed solution in the presence of FP32 roundoff.
    if not (r.abs().sum(-1) < 1.e-4).all().item():
        return None
    return x + _matmul(r, x)


def _upper_solve(r, rhs):
    return _run("TriangularSolve", [rhs, r], rhs.shape, r.shape)[0]


def _inf_norm(matrix):
    return matrix.abs().sum(-1).reduce("maximum", -1)


def _qr_solve(a, b):
    q, r = _run("LinalgQr", [a], a.shape, a.shape)
    eye = _eye(r)
    diag = (r * eye).sum(-1).abs()
    # A pivot must be large relative to its own original column, even
    # when the RHS is empty or consistent with a singular system.
    col = a.abs().reduce("maximum", -2)
    tol = float(a.shape[-1] * np.finfo(np.float32).eps)
    good = jt.isfinite(r).all(-2) & (col > 0) & (diag > tol * col)
    batch = tuple(a.shape[:-2])
    sign, _ = _run("Slogdet", [a], batch, batch)
    scale = r.abs().reduce("maximum", -2, keepdims=True)
    if not (good.all() & (sign != 0).all() & (scale > 0).all()).item():
        return None

    # Cancellation during QR can leave plausible pivots even for dependent
    # columns. Certify R independently of the RHS, including zero columns.
    # For D = diag(scale), the inverse of R D^-1 is D R^-1.
    inverse = _upper_solve(r, eye.broadcast(r.shape))
    cond = _inf_norm(r / scale) * _inf_norm(scale.transpose(-1, -2) * inverse)
    if not (jt.isfinite(inverse).all() & (cond < 1.e4).all()).item():
        return None
    if not b.numel():
        return b.new_zeros(b.shape)
    rhs = _matmul(q.transpose(-1, -2), b)
    x = _upper_solve(r, rhs)
    return x if _accurate(a, x, b) else None


def solve(a, b):
    if a.shape[-1] != a.shape[-2] or b.shape[-2] != a.shape[-1]:
        raise ValueError("solve requires square coefficients and a matching RHS")
    if not a.numel():
        return b.new_zeros(b.shape)
    a, b = a.contiguous(), b.contiguous()
    if a.shape[-1] >= 32 and b.numel():
        x = _jacobi(a, b)
        if x is not None:
            return x if _accurate(a, x, b) else None
    return _qr_solve(a, b)
