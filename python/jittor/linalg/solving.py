# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Haoyang Peng <2247838039@qq.com>
#     Guowei Yang <471184555@qq.com>
#     Dun Liang <randonlang@gmail.com>.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Linear solves, inverses, determinants and matrix powers."""
import importlib.util as _importlib_util
import os as _os
import numpy as np

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.function import Function
from ._helpers import (
    _cuda_gesv, _cuda_trsm, _host_lapack, _host_trsm, _is_batched, _is_cupy,
    _batching_aware, _linalg_errors_raise,
    _cn_to_native, _is_native_complex, _matmul, _native_to_cn, _reconnect,
    _transpose,
)
from .results import INVEX
from jittor._runtime.dispatch import dispatch_context, select_kernel

_CUSOLVER_PATH_REGISTERED = False


def _ensure_cusolver_path(jt):
    global _CUSOLVER_PATH_REGISTERED
    if _CUSOLVER_PATH_REGISTERED:
        return
    _CUSOLVER_PATH_REGISTERED = True
    setter = getattr(jt.core, "_cuda_eager_set_lib_path", None)
    if setter is None or _importlib_util.find_spec("nvidia") is None:
        return
    for mod_name in ("nvidia.cu13", "nvidia.cusolver"):
        spec = _importlib_util.find_spec(mod_name)
        locs = getattr(spec, "submodule_search_locations", None) if spec is not None else None
        if locs:
            for base in locs:
                for fn in ("libcusolver.so.12", "libcusolver.so.11", "libcusolver.so"):
                    cand = _os.path.join(base, "lib", fn)
                    if _os.path.isfile(cand):
                        setter(2, cand)
                        return


def _materialize_cuda_f32(jt, xt):
    pb = int(getattr(xt, "placement_backend", -1))
    if _jittor_dtype_name(xt.dtype) != "float32" or not (pb == 1 or (pb == -1 and jt.flags.use_cuda)):
        return None
    src = xt.detach().stop_grad()
    if not src.is_finished:
        src.sync()
    if src.location() != "device" or int(getattr(src, "device_id", -1)) < 0:
        if pb == -1 and jt.flags.use_cuda:
            dev = int(getattr(src, "device_id", -1))
            src = src.to_device(dev if dev >= 0 else 0).stop_grad()
            if not src.is_finished:
                src.sync()
        if src.location() != "device" or int(getattr(src, "device_id", -1)) < 0:
            return None
    if hasattr(src, "_storage_is_contiguous") and not src._storage_is_contiguous():
        src = src.contiguous().stop_grad()
        if not src.is_finished:
            src.sync()
    return src


def _try_cuda_eager_f32(jt, fn_name, xt, *extra, materialize=False):
    fn = getattr(jt.core, fn_name, None)
    if fn is None:
        return None
    if not _CUSOLVER_PATH_REGISTERED:
        _ensure_cusolver_path(jt)
    if materialize:
        need_grad = (not jt.flags.no_grad) and bool(xt.requires_grad)
        with jt.no_grad():
            src = _materialize_cuda_f32(jt, xt)
            if src is None:
                return None
            res = fn(src, *extra, need_grad)
            if res is None:
                src = src.clone().stop_grad()
                src.sync()
                res = fn(src, *extra, need_grad)
            return res
    return fn(xt, *extra)


def _try_cuda_eager_solve_f32(jt, at, bt, materialize=False):
    fn = getattr(jt.core, "_cuda_eager_solve_f32", None)
    if fn is None:
        return None
    if not _CUSOLVER_PATH_REGISTERED:
        _ensure_cusolver_path(jt)
    if materialize:
        need_grad = (not jt.flags.no_grad) and (bool(at.requires_grad) or bool(bt.requires_grad))
        with jt.no_grad():
            sa = _materialize_cuda_f32(jt, at)
            sb = _materialize_cuda_f32(jt, bt)
            if sa is None or sb is None:
                return None
            res = fn(sa, sb, need_grad)
            if res is None:
                sa = sa.clone().stop_grad()
                sb = sb.clone().stop_grad()
                jt.sync([sa, sb])
                res = fn(sa, sb, need_grad)
            return res
    return fn(at, bt)


@_batching_aware("single")
def inv(x):
    r"""
    calculate the inverse of x.
    :param x (...,M,M):
    :return:x^-1 (...,M,M).
    """
    from ..nn import ComplexNumber
    from .complex import complex_inv
    if isinstance(x, ComplexNumber):
        return complex_inv(x)
    import jittor as jt
    if x.ndim < 2 or x.shape[-1] != x.shape[-2]:
        raise np.linalg.LinAlgError("inv expects square matrices")
    eager = _try_cuda_eager_f32(jt, "_cuda_eager_inv_f32", x)
    if eager is not None:
        return eager
    return _Inv(x)(x)


@_host_lapack
def _inv_forward(np, data):
    a = data["inputs"][0]
    m_a = data["outputs"][0]
    if _is_cupy(np) and a.ndim == 2 and a.size and a.dtype == m_a.dtype:
        _cuda_gesv(np, a, np.eye(a.shape[0], dtype=a.dtype), m_a)
        return
    with _linalg_errors_raise(np):
        t_a = np.linalg.inv(a)
    np.copyto(m_a, t_a)


class _Inv(Function):
    # A plain numpy_code op's analytic backward is built as a SECOND,
    # opaque numpy_code call with no backward of its own -- so a second
    # derivative through `inv` raised instead of computing a real answer.
    # Real higher-order AD instead: express the backward *formula* with
    # ordinary differentiable jittor ops (matmul/transpose) and recompute
    # `inv(x)` via a live, non-taped recursive call to this same function.
    # `jt.Function` tapes and stop-grads its own `execute()` inputs/
    # outputs (so a value cached as `self.mx` is permanently detached
    # from x's autograd graph) -- but a value computed by calling
    # `inv(x)` again on the *outer*, still-live `x`, is not, so
    # `_reconnect` reconnects the backward expression to x's real
    # graph. `jt.grad(jt.grad(loss, x), x)` then differentiates straight
    # through it like any composed op. The one-time cost is recomputing
    # the inversion during backward (the cached forward value can't be
    # reused for this) -- the standard trade-off for a recompute-based
    # higher-order-differentiable op.
    #
    # The live `x` reaches `grad` as an attribute set in `__init__`, and
    # this class (like the others here) is defined once. A class built
    # inside each call is a reference cycle that only the cyclic GC frees,
    # and its `grad` closed over `x` -- through which (C++ graph edges the
    # GC cannot see) it held the previous call's context. A chain of n
    # calls then took n full collections to free and piled up meanwhile.
    def __init__(self, x):
        self.x = x

    def execute(self, xt):
        import jittor as jt
        eager = _try_cuda_eager_f32(jt, "_cuda_eager_inv_f32", xt, materialize=True)
        if eager is not None:
            self.mx = eager
            return self.mx
        kernel = select_kernel("linalg_inv", xt)
        self.mx = kernel(xt) if kernel is not None else None
        if self.mx is None:
            self.mx = jt.numpy_code([xt.shape], [xt.dtype], [xt], _inv_forward)[0]
        return self.mx

    def grad(self, dout):
        import jittor as jt
        # -A^-H dout A^-H: the conjugate-Wirtinger gradient of A^-1
        # (.conj() is the identity for real dtypes).
        mx = _reconnect(self.mx, inv(self.x))
        mxH = mx.transpose(-1, -2).conj()
        return -jt.matmul(jt.matmul(mxH, dout), mxH)


def inv_ex(x, *, check_errors=False, out=None):
    r"""
    Compute a matrix inverse and return ``(inverse, info)`` like
    ``torch.linalg.inv_ex``.

    .. warning::
        ``info`` is **always zero**. torch reports a singular input by returning
        ``info > 0`` for the offending matrix and leaving ``check_errors=False``
        callers to build a validity mask from ``info == 0``; Jittor's :func:`inv`
        raises instead, so a singular input never reaches the ``info`` tensor and
        a mask built from it marks every matrix valid. Detect singular inputs by
        catching the exception until non-raising reporting is implemented.
    """
    import jittor as jt
    from .. import _arg_policy
    if not check_errors:
        # check_errors=True happens to be honoured -- jt.linalg.inv raises on a
        # singular input, which is what torch does for that flag.  It is the
        # *default* that is broken: torch promises the caller can keep going and
        # read the failure out of `info`, and here `info` never reports anything.
        _arg_policy.ignored(
            "jittor.linalg.inv_ex", "check_errors", check_errors,
            "info is always 0 -- a singular input raises out of jt.linalg.inv "
            "instead of being reported through info, so an `info == 0` validity "
            "mask is unconditionally all-true (check_errors=True *is* honoured)")
    inverse = inv(x)
    info_shape = tuple(int(s) for s in x.shape[:-2])
    from jittor._core.var import device_scope_like
    from ..nn import ComplexNumber
    reference = x.value if isinstance(x, ComplexNumber) else x
    with device_scope_like(reference, prefer_reference=True):
        info = jt.zeros(info_shape, dtype="int32")
    if out is not None:
        out_inverse, out_info = out
        out_inverse.assign(inverse)
        out_info.assign(info)
        inverse, info = out_inverse, out_info
    return INVEX(inverse, info)


def pinv(x):
    r"""
    calculate the pseudo-inverse of a x.
    :param x (...,M,N)
    :return: x's pinv (...N,M)
    """
    import jittor as jt
    from ..nn import ComplexNumber
    from .complex import complex_pinv
    if _is_native_complex(x):
        # native complex64 -> bridge to the ComplexNumber path, return native.
        return _cn_to_native(complex_pinv(_native_to_cn(x)))
    if isinstance(x, ComplexNumber):
        # complex pseudo-inverse on the legacy ComplexNumber type. (The real
        # path below cannot take a ComplexNumber — previously this raised.)
        return complex_pinv(x)
    @_host_lapack
    def forward_code(np, data):
        a = data["inputs"][0]
        m_a = data["outputs"][0]
        rcond = max(a.shape[-2], a.shape[-1]) * float(np.finfo(a.dtype).eps)
        t_a = np.linalg.pinv(a, rcond=rcond)
        np.copyto(m_a, t_a)

    def backward_code(np, data):
        T = _transpose
        _dot = _matmul
        dout = data["dout"]
        out = data["outputs"][0]
        inp = data["inputs"][0]
        lmx = data["f_outputs"]
        mx = lmx[0]
        t = T(
            -_dot(_dot(mx, T(dout)), mx)
            + _dot(_dot(_dot(mx, T(mx)), dout), np.eye(inp.shape[-2]) - _dot(inp, mx))
            + _dot(_dot(_dot(np.eye(mx.shape[-2]) - _dot(mx, inp), dout), T(mx)), mx)
        )
        np.copyto(out, t)
    sw = list(x.shape[:-2]) + [x.shape[-1]] + [x.shape[-2]]
    lmx = jt.numpy_code(
        [sw],
        [x.dtype],
        [x],
        forward_code,
        [backward_code],
    )
    mx = lmx[0]
    return mx


def matrix_power(x, n):
    r"""
    Compute the ``n``-th power of a (batch of) square matrix.

    Equivalent to ``torch.linalg.matrix_power`` / ``numpy.linalg.matrix_power``.
    The power is formed entirely from existing jittor ops (``jt.matmul`` and
    :func:`inv`), so the result is differentiable on-device with no numpy
    round-trip.

    :param x (...,M,M): batch of square matrices.
    :param n (int): integer exponent. ``n == 0`` returns identity matrices,
        ``n < 0`` uses the matrix inverse ``x^{-1}`` raised to ``-n``.
    :return: ``x ** n`` (...,M,M).
    """
    import jittor as jt
    if not isinstance(n, int):
        # mirror numpy/torch: only integer exponents are supported
        if hasattr(n, "__index__"):
            n = n.__index__()
        else:
            raise TypeError("matrix_power: exponent 'n' must be an integer")
    if x.shape[-2] != x.shape[-1]:
        raise ValueError("matrix_power expects square matrices (last two dims equal)")

    if n == 0:
        # batched identity, broadcast to x's batch shape and dtype on x's device
        from jittor._core.var import device_scope_like
        m = x.shape[-1]
        with device_scope_like(x, prefer_reference=True):
            eye = jt.init.eye(m, dtype=x.dtype)
            batch = list(x.shape[:-2])
            if batch:
                eye = eye.broadcast(batch + [m, m])
            if not jt.flags.no_grad and bool(x.requires_grad):
                class _ZeroGradDep(jt.Function):
                    def execute(self, out_val, dep):
                        self.dep_shape = tuple(int(s) for s in dep.shape)
                        self.dep_dtype = dep.dtype
                        out = jt.Var.copy(out_val)
                        out.start_grad()
                        return out
                    def grad(self, dout):
                        with device_scope_like(dout, prefer_reference=True):
                            return dout, jt.zeros(self.dep_shape, dtype=self.dep_dtype)
                eye = _ZeroGradDep.apply(eye, x)
        return eye
    if n < 0:
        x = inv(x)
        n = -n

    # binary exponentiation to keep the matmul count at O(log n)
    result = None
    base = x
    e = n
    while e > 0:
        if e & 1:
            result = base if result is None else jt.matmul(result, base)
        e >>= 1
        if e > 0:
            base = jt.matmul(base, base)
    return result


def det(x):
    r"""
    calculate the determinant of x.
    :param x (...,M,M):
    :return:|x| (...,1)
    """
    import jittor as jt
    eager = _try_cuda_eager_f32(jt, "_cuda_eager_det_f32", x, True)
    if eager is not None:
        return eager
    return _Det(x)(x)


@_host_lapack
def _det_forward(np, data):
    a = data["inputs"][0]
    L = data["outputs"][0]
    tL = np.linalg.det(a)
    has_nan = np.isnan(a).any(axis=(-2, -1))
    if np.any(has_nan):
        tL = np.where(has_nan, np.nan, tL)
    np.copyto(L, tL)


class _Det(Function):
    # See `inv`/`_Inv` above for the general real-higher-order-AD
    # pattern (live recursive call instead of an opaque numpy_code
    # backward-of-backward) and for why the class is defined once.
    # `d(det)/dx = det(x) * inv(x)^T` is holomorphic, so the
    # conjugate-Wirtinger gradient is `dout * conj(det(x)) * inv(x)^H`;
    # without the conjugates a complex determinant's gradient was silently
    # wrong (identical for real). Both `det(x)` and `inv(x)` recurse into
    # their own higher-order-differentiable public functions on the live
    # `x`, so this composes to any order.
    def __init__(self, x):
        self.x = x

    def execute(self, xt):
        import jittor as jt
        eager = _try_cuda_eager_f32(jt, "_cuda_eager_det_f32", xt, True, materialize=True)
        if eager is not None:
            self.d = eager
            return self.d
        x_s = xt.shape[:-2]
        if len(xt.shape) == 2:
            x_s.append(1)
        self.d = jt.numpy_code([x_s], [xt.dtype], [xt], _det_forward)[0]
        return self.d

    def grad(self, dout):
        import jittor as jt
        x = self.x
        n = x.shape[-1]
        if n == 0:
            return jt.zeros_like(x)
        if n == 1:
            return dout.reshape(x.shape)
        d_arr = self.d.numpy()
        if np.any(d_arr == 0) or not np.all(np.isfinite(d_arr)):
            # Singular (or underflowing-det) inputs cannot be inverted, but
            # det(A) is a smooth polynomial with gradient adj(A)^H. Compute
            # adj(A)^H = conj(det(U @ Vh)) * U @ diag(prod_{j != i} s_j) @ Vh
            # from the full square SVD without dividing by zero singular values.
            u, s, vh = jt.linalg.svd(x)
            # Compute cofactor singular-value products in float64 and short-circuit
            # rows with >= 2 zero singular values so large finite singular values
            # cannot overflow to inf and produce inf * 0 = NaN.
            s64 = s.float64()
            zero_counts = (s64 == 0).int32().sum(-1, keepdims=True)
            s_safe = jt.ternary(zero_counts >= 2, jt.zeros_like(s64), s64)
            ones = jt.ones(list(s64.shape[:-1]) + [1], dtype="float64")
            prefix = [ones]
            for i in range(n - 1):
                prefix.append(prefix[-1] * s_safe[..., i:i + 1])
            suffix = [ones]
            for i in range(n - 1, 0, -1):
                suffix.append(suffix[-1] * s_safe[..., i:i + 1])
            suffix.reverse()
            cof_s = (jt.concat(prefix, dim=-1) * jt.concat(suffix, dim=-1)).cast(s.dtype)
            sign = det(jt.matmul(u, vh)).reshape(list(x.shape[:-2]) + [1, 1]).conj()
            n_d = dout.reshape(list(x.shape[:-2]) + [1, 1])
            return (n_d * sign * jt.matmul(u * cof_s.unsqueeze(-2), vh)).reshape(x.shape)
        d = _reconnect(self.d, det(x))
        n_d = dout.reshape(list(dout.shape) + [1, 1])
        n_o = d.reshape(list(d.shape) + [1, 1])
        # inv(x) was never cached during forward (det's forward never
        # computes it) -- this recompute is not new, the original numpy
        # backward_code called np.linalg.inv(inp) fresh every time too.
        xinvH = inv(x).transpose(-1, -2).conj()
        return (n_d * n_o.conj() * xinvH).reshape(x.shape)


def slogdet(x):
    r"""
    calculate the sign and log of the determinant of x.
    :param x (...,M,M):
    :return sign, x's logdet.
    sign array decides the sign of determinant and their values can be -1,0,1.Only Real number now.0 means det is 0 and logdet is -inf.
    logdet in shape (...,1).
    """
    import jittor as jt
    eager = _try_cuda_eager_f32(jt, "_cuda_eager_slogdet_f32", x, True)
    if eager is not None:
        return eager
    sign, mx = _Slogdet(x)(x)
    return sign, mx


@_host_lapack
def _slogdet_forward(np, data):
    a = data["inputs"][0]
    sign, m_a = data["outputs"]
    sign_, t_a = np.linalg.slogdet(a)
    has_nan = np.isnan(a).any(axis=(-2, -1)) | np.isnan(t_a)
    if np.any(has_nan):
        t_a = np.where(has_nan, np.nan, t_a)
        sign_ = np.where(has_nan, np.nan, sign_)
    np.copyto(m_a, t_a)
    np.copyto(sign, sign_)


class _Slogdet(Function):
    # With l = log det A (holomorphic, dl = tr(A^-1 dA)): logabs = Re l
    # and sign = exp(i Im l). The conjugate-Wirtinger gradient of l is
    #   g_l = g_logabs - i Im(conj(g_sign) sign)
    # and the input gradient g_l * A^-H. For real input sign is +-1 and
    # the second term vanishes, giving the previous g_logabs * A^-T; the
    # previous backward also left out both the conjugate and the sign
    # term, so a complex input's gradient was silently wrong. Written
    # with differentiable ops around live recursive calls (see `inv`).
    def __init__(self, x):
        self.x = x

    def execute(self, xt):
        import jittor as jt
        eager = _try_cuda_eager_f32(jt, "_cuda_eager_slogdet_f32", xt, True, materialize=True)
        if eager is not None:
            self.sign, self.logabs = eager
            return self.sign, self.logabs
        det_s = xt.shape[:-2]
        if len(det_s) == 0:
            det_s.append(1)
        from jittor._core.dtypes import dtype_name as _dtype_name
        dname = _dtype_name(xt.dtype)
        logabs_dtype = (
            "float64" if dname == "complex128"
            else ("float32" if dname == "complex64" else xt.dtype)
        )
        self.sign, self.logabs = jt.numpy_code(
            [det_s, det_s], [xt.dtype, logabs_dtype], [xt], _slogdet_forward)
        return self.sign, self.logabs

    def grad(self, gsign, glogabs):
        import jittor as jt
        x = self.x
        complex_input = _is_native_complex(x)
        g = None
        if glogabs is not None:
            g = glogabs.real * (1 + 0j) if complex_input else glogabs
        if complex_input and gsign is not None:
            sign = _reconnect(self.sign, slogdet(x)[0])
            term = -(gsign.conj() * sign).imag * 1j
            g = term if g is None else g + term
        if g is None:
            return jt.zeros_like(x)
        if len(x.shape) == 2:
            g = g.reshape([])
        inv_h = inv(x).transpose(-1, -2).conj()
        return g.unsqueeze(-1).unsqueeze(-1) * inv_h


def _solve_rhs_is_vector(a_shape, b_shape):
    """Whether `b` is a (batch of) vector right-hand side(s) for `a`.

    PyTorch's rule: `b` is 1-D, or `b.shape == a.shape[:-1]` exactly. It does
    not depend on which NumPy is installed (1.x reads any `b.ndim ==
    a.ndim - 1` as vectors, 2.x only a 1-D `b`), so a mapped (2,2,2) `a` with
    a shared (2,1) `b` is a batch of 2x1 matrices under every NumPy.
    """
    return len(b_shape) == 1 or (
        len(b_shape) == len(a_shape) - 1 and list(b_shape) == list(a_shape[:-1]))


@_batching_aware("solve")
def solve(a,b):
    r"""
    Solve a linear matrix equation Ax = B.This is done by calculating x = A^-1B.So A must not be singular.
    :param a:(...,M,M)
    :param b:(...,M) or (...,M,K); leading batch dimensions broadcast
    :return:solution of Ax = b formula, in the broadcast shape of b
    """
    import jittor as jt
    vector = _solve_rhs_is_vector(a.shape, b.shape)
    b_mat = b.unsqueeze(-1) if vector else b
    # Broadcast the batch dimensions explicitly, so the core below only ever
    # sees matching (...,M,M) and (...,M,K) operands: the output is allocated
    # at the broadcast shape, and the broadcast op's own backward sums a
    # gradient back over every dimension an operand was broadcast along.
    batch = list(np.broadcast_shapes(tuple(a.shape[:-2]), tuple(b_mat.shape[:-2])))
    a_full = batch + list(a.shape[-2:])
    b_full = batch + list(b_mat.shape[-2:])
    if list(a.shape) != a_full:
        a = a.broadcast(a_full)
    if list(b_mat.shape) != b_full:
        b_mat = b_mat.broadcast(b_full)
    x = _solve_matrix(a, b_mat)
    return x.squeeze(-1) if vector else x


def _solve_matrix(a, b, known=None):
    """solve() on (...,M,M) and (...,M,K) operands with identical batch dims.

    ``known`` is the solution when it has been computed already: the result
    then has that value without solving again, and the gradients of a solve.
    """
    # The result follows the RHS dtype. Promote a narrower coefficient
    # matrix before taping so native CUDA LU and its adjoint share a dtype.
    if (a.dtype != b.dtype and _jittor_dtype_name(a.dtype) == "float32"
            and _jittor_dtype_name(b.dtype) == "float64"):
        a = a.cast(b.dtype)
    return _Solve(a, b, known)(a, b)


def _is_full_rank_mod_p(a, p):
    """A full-rank reduction certifies nonsingularity of binary FP32 data."""
    n = a.shape[0]
    # frexp also normalizes subnormals. The 24-bit significand is exact,
    # and powers of two (including negative ones) are units modulo odd p.
    m, e = np.frexp(a)
    mant = np.ldexp(m, 24).astype(np.int64)
    powers, indices = np.unique(e - 24, return_inverse=True)
    # Python 3.7 requires nonnegative exponents for modular powers.
    inv_two = (p + 1) // 2
    residues = np.array([pow(2 if k >= 0 else inv_two, abs(int(k)), p)
                         for k in powers], dtype=np.int64)
    mat = ((mant % p) * residues[indices].reshape(n, n)) % p
    # The primes are below 2**31, so products of residues fit in int64.
    for col in range(n):
        nz = np.flatnonzero(mat[col:, col])
        if not nz.size:
            return False
        pivot = col + nz[0]
        if pivot != col:
            mat[[col, pivot]] = mat[[pivot, col]]
        # The first nonzero became the pivot. If swapped, the displaced
        # row had a zero here, so the other nonzero indices still apply.
        if nz.size > 1:
            rows = col + nz[1:]
            inv = pow(int(mat[col, col]), p - 2, p)
            factors = (mat[rows, col] * inv) % p
            mat[rows, col:] = (mat[rows, col:] - np.outer(factors, mat[col, col:])) % p
    return True


def _check_ambiguous_rank(a):
    """Resolve a low FP64 numerical rank without rejecting tiny pivots."""
    if not np.tril(a, -1).any() or not np.triu(a, 1).any():
        if not np.diag(a).all():
            raise np.linalg.LinAlgError("Singular matrix")
    else:
        # A nonzero determinant modulo any prime suffices. Three zero
        # residues are strong evidence of singularity, not a proof.
        primes = (2147483647, 2147483629, 2147483587)
        if not any(_is_full_rank_mod_p(a, p) for p in primes):
            raise np.linalg.LinAlgError("Singular matrix")


def _solve_nonfinite(a, b):
    """Partial pivoting with explicit IEEE propagation for non-finite inputs.

    LAPACK builds disagree on NaN pivots and may skip zero multipliers.
    Visit each row even for a zero RHS width so zero pivots still raise.
    """
    lu, x = a.copy(), b.copy()
    with np.errstate(invalid="ignore"):
        for i in range(len(lu)):
            pivot = i + np.argmax(np.abs(lu[i:, i]))
            if lu[pivot, i] == 0:
                raise np.linalg.LinAlgError("Singular matrix")
            if pivot != i:
                lu[[i, pivot]] = lu[[pivot, i]]
                x[[i, pivot]] = x[[pivot, i]]
            factors = lu[i + 1:, i:i + 1] / lu[i, i]
            lu[i + 1:, i + 1:] -= factors * lu[i, i + 1:]
            x[i + 1:] -= factors * x[i]
        for i in reversed(range(len(lu))):
            x[i] /= lu[i, i]
            x[:i] -= lu[:i, i:i + 1] * x[i]
    return x


def _checked_solve_fp32(a, b):
    """FP64 recovery for a declined FP32 solve, including empty RHS."""
    out = np.empty_like(b, dtype=np.float32)
    if not a.size:
        return out
    n = a.shape[-1]
    for index in np.ndindex(a.shape[:-2]):
        matrix = np.asarray(a[index], dtype=np.float64)
        rhs = np.asarray(b[index], dtype=np.float64)
        # A non-finite RHS must never bypass the coefficient rank check.
        if not np.isfinite(matrix).all():
            out[index] = _solve_nonfinite(matrix, rhs)
            continue

        # Power-of-two equilibration preserves every FP32 significand.
        rows = np.max(np.abs(matrix), axis=1, keepdims=True)
        if np.any(rows == 0):
            raise np.linalg.LinAlgError("Singular matrix")
        row_scale = np.ldexp(1., np.frexp(rows)[1])
        scaled = matrix / row_scale
        cols = np.max(np.abs(scaled), axis=0, keepdims=True)
        if np.any(cols == 0):
            raise np.linalg.LinAlgError("Singular matrix")
        col_scale = np.ldexp(1., np.frexp(cols)[1])
        scaled /= col_scale
        if np.linalg.matrix_rank(scaled) < n:
            _check_ambiguous_rank(matrix)
        if rhs.size:
            y = np.linalg.solve(scaled, rhs / row_scale)
            out[index] = y / col_scale.T
    return out


@_host_lapack
def _checked_solve_forward(np, data):
    np.copyto(data["outputs"][0], _checked_solve_fp32(*data["inputs"]))


@_host_lapack
def _solve_forward(np, data):
    a, b = data["inputs"]
    L = data["outputs"][0]
    if _is_cupy(np) and a.ndim == 2 and b.size and a.dtype == b.dtype == L.dtype:
        _cuda_gesv(np, a, b, L)
        return
    if (not _is_cupy(np) and a.dtype == b.dtype == np.float32
            and (not b.size or not np.isfinite(a).all() or not np.isfinite(b).all())):
        np.copyto(L, _checked_solve_fp32(a, b))
        return
    with _linalg_errors_raise(np):
        ans = np.linalg.solve(a, b)
    np.copyto(L, ans)


def _T(v):
    # conjugate (Hermitian) transpose; .conj() is a no-op for real
    # dtypes, so this also covers the real case unchanged, matching the
    # Wirtinger-conjugate convention used throughout this module.
    return v.transpose(-1, -2).conj()


class _Solve(Function):
    # See `inv`/`_Inv` above for the general real-higher-order-AD
    # pattern. dL/db = A^-H @ dout = solve(A^H, dout); dL/dA = -db @ x^H
    # (x = solve(A,b)). The operands already share their batch shape and
    # `b` is always a matrix, so both gradients have exactly the input
    # shapes. Both recursive calls use the live `a`/`b`, so this
    # composes to any order.
    def __init__(self, a, b, known=None):
        self.a, self.b, self.known = a, b, known

    def execute(self, at, bt):
        import jittor as jt
        if self.known is not None:
            # Create a fresh differentiable view so Torch-mode taped outputs do
            # not inherit `self.known`'s stop_grad bit and drop second derivatives
            # through `x` in `dA = -db @ x^H`.
            self.x = jt.ops.reshape(self.known, self.known.shape)
            if (bool(at.requires_grad) or bool(bt.requires_grad)) and not jt.flags.no_grad:
                if self.x.is_stop_grad():
                    self.x.start_grad()
            elif not self.x.is_stop_grad():
                self.x.stop_grad()
            return self.x
        eager = _try_cuda_eager_solve_f32(jt, at, bt, materialize=True)
        if eager is not None:
            self.x = eager
            return self.x
        kernel = select_kernel("linalg_solve", at, bt)
        self.x = kernel(at, bt) if kernel is not None else None
        if self.x is None:
            forward = _solve_forward
            if dispatch_context(at, bt).backend == "acl":
                # numpy_code stages ACL inputs on the host internally. The
                # executor therefore cannot infer this fallback from placement.
                jt.core._check_cpu_fallback("linalg.solve", "no certified ACL solution")
                if at.dtype == bt.dtype and _jittor_dtype_name(at.dtype) == "float32":
                    forward = _checked_solve_forward
            self.x = jt.numpy_code([bt.shape], [bt.dtype], [at, bt], forward)[0]
        return self.x

    def grad(self, dout):
        import jittor as jt
        a, b = self.a, self.b
        db = _solve_matrix(_T(a), dout)
        # x itself, as a solve of the live a and b: its value is the one the
        # forward computed, so the first-order backward does not factorize a a
        # second time, while every higher order differentiates through it.
        x = _solve_matrix(a, b, known=self.x)
        dA = -jt.matmul(db, _T(x))
        return dA, db


def _solve_triangular(a, b, upper):
    """``solve(a, b)`` for an ``a`` that is triangular -- ``upper`` or lower,
    the other triangle zero -- as the backward of QR and Cholesky has it.

    A 2-D solve is one ``trsm`` rather than an LU and two triangular solves:
    QR's backward solves against R once per call, 1,368 times in one gradient
    of a 40-site MPS, and on CUDA each of those went through a general solve
    and its status reads. The gradient is ``_solve_matrix``'s, unprojected, so
    every order of derivative is what a general solve gives. A batch, or a
    host without a CBLAS ``trsm``, takes the general solve.
    """
    import jittor as jt
    if _is_batched(a) or _is_batched(b) or a.ndim != 2 or b.ndim != 2:
        return jt.linalg.solve(a, b)

    return _SolveTriangular(a, b, upper)(a, b)


def _solve_triangular_forward(upper):
    @_host_lapack
    def forward(np, data):
        a, b = data["inputs"]
        x = data["outputs"][0]
        if _is_cupy(np):
            if a.dtype == b.dtype == x.dtype:
                _cuda_trsm(np, a, b, x, upper)
                return
        elif _host_trsm(a, b, x, upper):
            return
        with _linalg_errors_raise(np):
            np.copyto(x, np.linalg.solve(a, b))
    return forward


_SOLVE_TRIANGULAR_FORWARD = {
    True: _solve_triangular_forward(True),
    False: _solve_triangular_forward(False),
}


class _SolveTriangular(Function):
    # `_Solve`'s backward; A^H is triangular the other way up.
    def __init__(self, a, b, upper):
        self.a, self.b, self.upper = a, b, upper

    def execute(self, at, bt):
        import jittor as jt
        eager = _try_cuda_eager_solve_f32(jt, at, bt, materialize=True)
        if eager is not None:
            self.x = eager
            return self.x
        kernel = select_kernel("linalg_solve_triangular", at, bt, self.upper)
        if kernel is not None:
            self.x = kernel(at, bt, self.upper)
        else:
            self.x = jt.numpy_code([bt.shape], [bt.dtype], [at, bt],
                                   _SOLVE_TRIANGULAR_FORWARD[self.upper])[0]
        return self.x

    def grad(self, dout):
        import jittor as jt
        a, b, upper = self.a, self.b, self.upper
        db = _solve_triangular(_T(a), dout, not upper)
        x = _reconnect(self.x, _solve_triangular(a, b, upper))
        dA = -jt.matmul(db, _T(x))
        return dA, db


def _validate_solve_triangular_dtype(dtype):
    name = _jittor_dtype_name(dtype)
    if name not in ("float32", "float64", "complex64", "complex128"):
        raise RuntimeError(
            "linalg.solve_triangular: expected float32, float64, complex64 or "
            f"complex128 tensors, got {name}"
        )


def solve_triangular(a, b, *, upper, left=True, unitriangular=False):
    r"""Solve a triangular linear system ``A @ X = B`` (``left=True``) or
    ``X @ A = B`` (``left=False``).

    Only the active triangle of ``a`` (upper when ``upper=True``, lower when
    ``upper=False``) is read; entries in the other triangle -- and on the
    diagonal when ``unitriangular=True`` -- are ignored in both forward and
    backward passes.
    """
    import jittor as jt
    from jittor._core.var import device_scope_like

    upper = bool(upper)
    left = bool(left)
    unitriangular = bool(unitriangular)

    if a.ndim < 2:
        raise RuntimeError(
            f"linalg.solve_triangular: A must be at least 2-D, got {a.ndim}-D"
        )
    if b.ndim < 2:
        raise RuntimeError(
            f"linalg.solve_triangular: B must be at least 2-D, got {b.ndim}-D"
        )
    n = int(a.shape[-1])
    if int(a.shape[-2]) != n:
        raise RuntimeError(
            f"linalg.solve_triangular: A must be batches of square matrices, got shape {tuple(a.shape)}"
        )
    if left:
        if int(b.shape[-2]) != n:
            raise RuntimeError(
                f"linalg.solve_triangular: A has shape {tuple(a.shape)} and B has incompatible shape {tuple(b.shape)} for left=True"
            )
    else:
        if int(b.shape[-1]) != n:
            raise RuntimeError(
                f"linalg.solve_triangular: A has shape {tuple(a.shape)} and B has incompatible shape {tuple(b.shape)} for left=False"
            )

    common_dtype = jt.binary_dtype_infer("add", a.dtype, b.dtype)
    common_dname = _jittor_dtype_name(common_dtype)
    _validate_solve_triangular_dtype(common_dtype)
    if _jittor_dtype_name(a.dtype) != common_dname:
        a = a.cast(common_dtype)
    if _jittor_dtype_name(b.dtype) != common_dname:
        b = b.cast(common_dtype)

    batch = list(np.broadcast_shapes(tuple(a.shape[:-2]), tuple(b.shape[:-2])))
    a_full = batch + list(a.shape[-2:])
    b_full = batch + list(b.shape[-2:])
    if 0 in b_full:
        with device_scope_like(b, prefer_reference=True):
            zero = jt.zeros(b_full, dtype=common_dtype)
        if not jt.flags.no_grad and (bool(a.requires_grad) or bool(b.requires_grad)):
            anchor = (a.sum() * 0) + (b.sum() * 0)
            return zero + anchor.cast(common_dtype)
        return zero

    if list(a.shape) != a_full:
        a = a.broadcast(a_full)
    if list(b.shape) != b_full:
        b = b.broadcast(b_full)

    if not left:
        # X @ A = B  <=>  A^T @ X^T = B^T (plain transpose, not conjugate).
        a = a.transpose(-2, -1)
        b = b.transpose(-2, -1)
        upper = not upper

    kernel = select_kernel("linalg.solve_triangular", a, b, upper, unitriangular)
    if kernel is not None:
        result = kernel(a, b, upper, unitriangular)
        if result is not None:
            return result if left else result.transpose(-2, -1)

    # Mask the unused triangle (and the diagonal for unitriangular=True) via
    # triu/tril reindex rather than multiplication so NaNs outside the active
    # triangle never poison forward or backward values and gradients vanish
    # outside the active triangle automatically.
    if unitriangular:
        strict = jt.triu(a, 1) if upper else jt.tril(a, -1)
        with device_scope_like(a, prefer_reference=True):
            real_dtype = "float64" if common_dname in ("float64", "complex128") else "float32"
            eye = jt.init.eye((n, n), dtype=real_dtype)
            if common_dname != real_dtype:
                eye = eye.cast(common_dtype)
        a_eff = strict + eye
    else:
        a_eff = jt.triu(a, 0) if upper else jt.tril(a, 0)

    x = _solve_triangular(a_eff, b, upper)
    if not left:
        x = x.transpose(-2, -1)
    return x
