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
"""Real and native-complex matrix factorizations."""
import numpy as np

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.function import Function
from ._helpers import (
    _cuda_eigh, _cuda_svd_reduced, _cusolver_ops, _dense, _host_lapack, _is_cupy,
    _batching_aware, _conj_T, _conj_transpose, _diag_embed, _diag_of, _eye_like,
    _linalg_errors_raise, _is_native_complex, _reconnect,
)
from .results import SVD
from jittor._runtime.dispatch import select_kernel
from .solving import _solve_triangular, _try_cuda_eager_f32

_CUSOLVER_DISPATCH_COUNTS = {"cholesky_ex": 0, "svd": 0}
_CUSOLVER_DTYPES = ("float32", "float64", "complex64", "complex128")


def _validate_svd_driver(x, driver):
    if driver is None:
        return
    device_type = getattr(getattr(x, "device", None), "type", "cpu")
    if device_type != "cuda":
        raise RuntimeError("torch.linalg.svd: keyword argument `driver=` is only supported on CUDA inputs with cuSOLVER backend.")
    if driver not in ("gesvd", "gesvdj", "gesvda"):
        raise RuntimeError(f"torch.linalg.svd: unknown svd driver {driver} in svd_cusolver computation. Check doc at https://pytorch.org/docs/stable/generated/torch.linalg.svd.html")


def _is_cuda_var(jt, xt):
    dev = getattr(xt, "device", None)
    if dev is not None and getattr(dev, "type", None) is not None:
        return dev.type == "cuda"
    pb = int(getattr(xt, "placement_backend", -1))
    if pb == 1:
        return True
    if pb == 0:
        return False
    return bool(getattr(jt.flags, "use_cuda", 0))


def _frobenius(x):
    """Frobenius norm over the last two axes, kept as (..., 1)."""
    absq = (x * x.conj()).real if _is_native_complex(x) else x * x
    return absq.sum([-2, -1]).sqrt().unsqueeze(-1)


def _resolution(a, left, values, right_h):
    """How close two computed ``values`` (real, along the last axis) of the
    decomposition ``a = left diag(values) right_h`` may be and still be
    copies of one, per matrix: twice the decomposition's own measured error,
    ``||a - left diag(values) right_h|| + max|values| (||left^H left - I||
    + ||right_h right_h^H - I||)`` (Frobenius).

    By Weyl's theorem each computed value is within that error of an exact
    one, so values further apart than twice it are distinct in the exact
    spectrum too, and their gap is a gap: its inverse is kept however small
    it is (``diag(1, 1 + 2^-19)`` in complex64 has a gap of 16 eps, and a
    fixed ``32 * size * eps * max`` used to treat it as a repeated value and
    zero the derivative). A repeated value comes back split by at most 0.3 of
    that error -- measured for CUDA's Jacobi SVD (``gesvdj``), cuSOLVER's and
    LAPACK's eigh and LAPACK's SVD, 2x2 to 128x128, every LAPACK dtype -- so
    its copies are still taken as one. Detached: it picks which terms a
    backward keeps, it is not a quantity to differentiate."""
    import jittor as jt
    a, left, values, right_h = a.detach(), left.detach(), values.detach(), right_h.detach()
    k = values.shape[-1]
    values_c = values * (1 + 0j) if _is_native_complex(left) else values
    rebuilt = jt.matmul(left * values_c.unsqueeze(-2), right_h)
    eye = _eye_like(values, k)
    nonorth = (_frobenius(jt.matmul(_conj_T(left), left) - eye)
               + _frobenius(jt.matmul(right_h, _conj_T(right_h)) - eye))
    err = _frobenius(a - rebuilt) + values.abs().reduce("maximum", -1, keepdims=True) * nonorth
    return err * 2


def _guarded_reciprocal(values, keep):
    """``1 / values`` where ``keep`` is 1, exactly 0 where it is 0.

    ``keep / values`` would give ``0 * inf = NaN`` at a zero ``values``, and
    so would every higher derivative; dividing by 1 there keeps every order
    finite. Where ``keep`` is 1 the result is bit-identical to ``1 / values``.
    """
    return keep / (values * keep + (1 - keep))


def _spectral_gaps(differences, values, tol):
    """``F_ij = 1 / differences_ij`` -- ``lam_j - lam_i``, the factor in the
    eigen/singular vector adjoint -- with ``F_ij = 0`` wherever
    ``|values_j - values_i| <= tol`` (the diagonal included).

    The caller forms the differences: for an SVD, ``s_j^2 - s_i^2`` as
    ``(s_j - s_i)(s_j + s_i)``, since squaring first loses the gap of two
    close large values to the rounding of their squares (1000 and
    1000 + 2^-9 in float32: 1.6% off).

    Equal ``values`` make the vectors that go with them any basis of their
    common subspace. A loss that does not depend on that choice -- the only
    kind with a gradient -- leaves the matching numerator ``0``, and
    ``1 / 0`` turned that into ``0 * inf = NaN`` over the whole gradient, with
    no warning. ``F_ij = 0`` is that gradient: the vectors do not rotate inside
    the subspace. For a loss that does depend on the basis it is the gradient
    with the basis held fixed, not a NaN.
    """
    gap = (values.unsqueeze(-2) - values.unsqueeze(-1)).abs()
    keep = (gap > tol.unsqueeze(-1)).cast(differences.dtype)
    return _guarded_reciprocal(differences, keep)


def _differences(values):
    """``values_j - values_i`` at ``[..., i, j]``."""
    return values.unsqueeze(-2) - values.unsqueeze(-1)


@_host_lapack
def _svd_reduced_forward(np, data):
    a = data["inputs"][0]
    u, s, v = data["outputs"]
    #TODO:remove copyto
    if _is_cupy(np) and a.size:
        tu, ts, tv = _cuda_svd_reduced(np, a)
    else:
        tu, ts, tv = np.linalg.svd(a, full_matrices=0)
    np.copyto(u, tu)
    np.copyto(s, ts)
    np.copyto(v, tv)


class _SVD(Function):
    # The adjoint the numpy callbacks computed (real: `_svd_reduced`'s,
    # complex: `complex_svd`'s). With f_ij = 1/(s_j^2 - s_i^2) off the
    # diagonal:
    #   t  = (f * (U^H gU - h.c.)) S + S (f * (V^H gV - h.c.)) + diag(gS)
    #   gA = U t Vh + (I - U U^H) gU S^-1 Vh [m > k]
    #                + U S^-1 gVh (I - V V^H) [n > k]
    # Complex input adds i*(Im diag(U^H gU) - Im diag(V^H gV))/(2S) to
    # the diagonal of t: U^H dU is only skew-Hermitian, and the per-
    # column phase leaves just that difference determined (derivation in
    # complex.py::complex_svd).
    #
    # f is 0 between singular values equal to rounding and S^-1 is 0 at a
    # zero one (`_spectral_gaps`, with `_resolution` measuring what rounding
    # is for this decomposition): the vectors of a repeated or zero
    # singular value are any basis of their subspace, and dividing by the
    # zero gap returned NaN for the whole gradient even when the loss did
    # not depend on that basis.
    #
    # The class is defined once, and the live input reaches `grad` as an
    # attribute set in `__init__`. A class built inside each call is a
    # reference cycle, which only the cyclic GC frees; its `grad` closed
    # over `x`, and through `x` (C++ graph edges the GC cannot see) over
    # the previous call's context. A chain of n calls then took n full
    # collections to free and accumulated in between.
    def __init__(self, x):
        self.x = x

    def execute(self, xt):
        import jittor as jt
        # Singular values are real for both real and complex inputs.  Keeping
        # them in a complex dtype makes reduction/comparison operators fail.
        input_name = _jittor_dtype_name(xt.dtype)
        s_dtype = "float64" if input_name in ("float64", "complex128") else "float32"
        eager = _try_cuda_eager_f32(jt, "_cuda_eager_svd_f32", xt, materialize=True)
        if eager is not None:
            self.u, self.s, self.v = eager
            if _jittor_dtype_name(self.s.dtype).startswith("complex"):
                self.s = self.s.real
            return self.u, self.s, self.v
        m, n = xt.shape[-2:]
        k = min(m, n)
        batch = list(xt.shape[:-2])
        kernel = select_kernel('linalg.svd_reduced', xt)
        result = kernel(xt) if kernel is not None else None
        if result is not None:
            self.u, self.s, self.v = result
            if _jittor_dtype_name(self.s.dtype).startswith("complex"):
                self.s = self.s.real
            return self.u, self.s, self.v
        on_cuda = _is_cuda_var(jt, xt)
        if on_cuda:
            ops = _cusolver_ops()
            svd_op = getattr(ops, "cusolver_svd", None) if ops is not None else None
            if svd_op is not None and _jittor_dtype_name(xt.dtype) in _CUSOLVER_DTYPES:
                self.u, self.s, self.v = svd_op(_dense(xt), False)
                _CUSOLVER_DISPATCH_COUNTS["svd"] += 1
                if _jittor_dtype_name(self.s.dtype).startswith("complex"):
                    self.s = self.s.real
                return self.u, self.s, self.v
            if not _cholesky_ex_cupy_available():
                target_dev = xt.device
                with jt.flag_scope(use_cuda=0):
                    xt_cpu = xt.cpu()
                    u_cpu, s_cpu, v_cpu = jt.numpy_code(
                        [batch + [m, k], batch + [k], batch + [k, n]],
                        [xt_cpu.dtype, s_dtype, xt_cpu.dtype],
                        [xt_cpu],
                        _svd_reduced_forward,
                    )
                self.u = u_cpu.to(target_dev)
                self.s = s_cpu.to(target_dev)
                self.v = v_cpu.to(target_dev)
                return self.u, self.s, self.v
        self.u, self.s, self.v = jt.numpy_code(
            [batch + [m, k], batch + [k], batch + [k, n]],
            [xt.dtype, s_dtype, xt.dtype], [xt], _svd_reduced_forward)
        return self.u, self.s, self.v

    def grad(self, gu, gs, gvh):
        return _svd_reduced_backward(self.x, self.u, self.s, self.v, gu, gs, gvh)


def _svd_reduced(x):
    r'''
    Reduced (a.k.a. "thin"/"economy") SVD: A = U @ diag(S) @ Vh with
    U:(...,M,K), S:(...,K), Vh:(...,K,N), K=min(M,N). This is torch's
    ``full_matrices=False`` form. Real or native complex (S is then carried
    as complex with a zero imaginary part). Differentiable to any order:
    numpy forward, analytic backward written with differentiable ops and a
    live recursive call (see `inv`/`_Inv` in solving.py). Returns the raw
    ``(u, s, v)`` tuple.
    '''
    import jittor as jt
    eager = _try_cuda_eager_f32(jt, "_cuda_eager_svd_f32", x)
    if eager is not None:
        return eager
    u, s, v = _SVD(x)(x)
    return u, s, v


def _svd_reduced_backward(x, u_saved, s_saved, vh_saved, gu, gs, gvh):
    import jittor as jt
    if not x.numel():
        return jt.zeros_like(x)
    complex_input = _is_native_complex(x)
    m, n = x.shape[-2:]
    k = min(m, n)
    u_live, s_live, vh_live = _svd_reduced(x)
    u = _reconnect(u_saved, u_live)
    s = _reconnect(s_saved, s_live)
    vh = _reconnect(vh_saved, vh_live)
    s = s.real if complex_input else s
    v = _conj_T(vh)
    tol = _resolution(x, u, s, vh)
    f = _spectral_gaps(_differences(s) * (s.unsqueeze(-2) + s.unsqueeze(-1)), s, tol)
    s_inv = _guarded_reciprocal(s, (s.detach() > tol).cast(s.dtype))
    s_i = s.unsqueeze(-1)
    s_j = s.unsqueeze(-2)
    t = None
    def add(term):
        return term if t is None else t + term
    if gu is not None:
        utgu = jt.matmul(_conj_T(u), gu)
        t = add((f * (utgu - _conj_T(utgu))) * s_j)
        if complex_input:
            t = t + _diag_embed(_diag_of(utgu).imag * s_inv / 2, k) * 1j
    if gs is not None:
        t = add(_diag_embed(gs.real if complex_input else gs, k)
                * ((1 + 0j) if complex_input else 1))
    if gvh is not None:
        vtgv = jt.matmul(_conj_T(v), _conj_T(gvh))
        t = add(s_i * (f * (vtgv - _conj_T(vtgv))))
        if complex_input:
            t = t - _diag_embed(_diag_of(vtgv).imag * s_inv / 2, k) * 1j
    if t is None:
        return jt.zeros_like(x)
    dA = jt.matmul(jt.matmul(u, t), vh)
    if gu is not None and m > k:
        projected = gu - jt.matmul(u, jt.matmul(_conj_T(u), gu))
        dA = dA + jt.matmul(projected * s_inv.unsqueeze(-2), vh)
    if gvh is not None and n > k:
        projected = gvh - jt.matmul(jt.matmul(gvh, v), vh)
        dA = dA + jt.matmul(u * s_inv.unsqueeze(-2), projected)
    return dA


class _SVDFull(Function):
    def __init__(self, x):
        self.x = x

    def execute(self, xt):
        import jittor as jt
        input_name = _jittor_dtype_name(xt.dtype)
        s_dtype = "float64" if input_name in ("float64", "complex128") else "float32"
        kernel = select_kernel("linalg.svd_full", xt)
        if kernel is not None:
            self.u, self.s, self.v = kernel(xt)
            if _jittor_dtype_name(self.s.dtype).startswith("complex"):
                self.s = self.s.real
            return self.u, self.s, self.v
        on_cuda = _is_cuda_var(jt, xt)
        if on_cuda:
            ops = _cusolver_ops()
            svd_op = getattr(ops, "cusolver_svd", None) if ops is not None else None
            if svd_op is not None and _jittor_dtype_name(xt.dtype) in _CUSOLVER_DTYPES:
                self.u, self.s, self.v = svd_op(_dense(xt), True)
                _CUSOLVER_DISPATCH_COUNTS["svd"] += 1
                if _jittor_dtype_name(self.s.dtype).startswith("complex"):
                    self.s = self.s.real
                return self.u, self.s, self.v

        @_host_lapack
        def forward_code(np, data):
            a = data["inputs"][0]
            u, s, v = data["outputs"]
            tu, ts, tv = np.linalg.svd(a, full_matrices=1)
            np.copyto(u, tu)
            np.copyto(s, ts)
            np.copyto(v, tv)

        m, n = xt.shape[-2:]
        k = min(m, n)
        su = list(xt.shape[:-2]) + [m, m]
        sv = list(xt.shape[:-2]) + [n, n]
        ss = list(xt.shape[:-2]) + [k]
        self.u, self.s, self.v = jt.numpy_code(
            [su, ss, sv],
            [xt.dtype, s_dtype, xt.dtype],
            [xt],
            forward_code,
        )
        return self.u, self.s, self.v

    def grad(self, gu, gs, gvh):
        m, n = self.x.shape[-2:]
        k = min(m, n)
        u_red = self.u[..., :, :k]
        vh_red = self.v[..., :k, :]
        gu_red = None if gu is None else gu[..., :, :k]
        gvh_red = None if gvh is None else gvh[..., :k, :]
        return _svd_reduced_backward(self.x, u_red, self.s, vh_red, gu_red, gs, gvh_red)


def _svd_full(x):
    r'''
    Full SVD: A = U @ diag(S) @ Vh with U:(...,M,M), S:(...,K), Vh:(...,N,N),
    K=min(M,N). Supports differentiation through S and the leading K singular
    vectors via the reduced backward rule.
    '''
    u, s, v = _SVDFull(x)(x)
    return u, s, v


@_batching_aware("single")
def svd(x, full_matrices=False, *, compute_uv=True, driver=None):
    r'''
    Singular Value Decomposition: ``A = U @ diag(S) @ Vh``. Returns the same
    named ``(U, S, Vh)`` result as ``torch.linalg.svd`` (and it also unpacks as
    a plain 3-tuple ``u, s, v``, preserving every existing jittor caller).

    For ``A`` of shape ``(...,M,N)`` with ``K = min(M, N)``:

    - ``full_matrices=False`` (default, reduced / "thin"): ``U`` is ``(...,M,K)``,
      ``Vh`` is ``(...,K,N)``, ``S`` is ``(...,K)``.
    - ``full_matrices=True``: ``U`` is ``(...,M,M)``, ``Vh`` is ``(...,N,N)``,
      ``S`` is ``(...,K)``.

    .. note::
        ``torch.linalg.svd`` defaults to ``full_matrices=True``; this jittor-
        native entry point keeps the historical reduced default so that the
        differentiable path and all jittor callers (``matrix_rank``/``cond``/
        ``matrix_norm``/the native ``test_linalg`` suite) are unchanged. Pass
        ``full_matrices=True`` explicitly for torch's full shapes. (The torch-
        facing ``torch.linalg.svd`` default is meant to be supplied at the
        torch-compat boundary.)

    ``S`` is sorted in descending order. Both forms differentiate through the
    leading K singular vectors. The extra orthogonal-complement columns or
    rows in the full form have no unique gradient and are ignored.

    Singular values that are equal up to rounding (within
    ``32 * max(M, N) * eps * S.max()``), or zero, have singular vectors that
    are any basis of their subspace. The gradient then treats that basis as
    fixed: for a loss that does not depend on it (``U @ diag(S) @ Vh``, a
    truncation that keeps or drops the whole subspace) this is the exact
    gradient, and for one that does it is finite rather than NaN.

    :param x: ``(...,M,N)`` real matrix (or ``nn.ComplexNumber``).
    :param full_matrices (bool): see above. Default ``False`` (reduced).
    :param compute_uv (bool): if ``False``, only ``S`` is meaningful (``U`` and
        ``Vh`` are still returned for shape compatibility but may be skipped).
    :param driver: accepted for torch signature compatibility (ignored).
    :return: named tuple ``SVD(U, S, Vh)``.
    '''
    from .. import _arg_policy
    from ..nn import ComplexNumber
    from .complex import complex_svd
    if x.ndim < 2:
        raise RuntimeError("linalg.svd: The input tensor A must have at least 2 dimensions.")
    if _jittor_dtype_name(x.dtype) in ("bool", "int8", "uint8", "int16", "int32", "int64"):
        raise RuntimeError("linalg.svd: Expected a floating point or complex tensor as input")
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16"):
        raise NotImplementedError("linalg.svd: low precision dtype is not implemented")
    _validate_svd_driver(x, driver)
    if not compute_uv:
        import jittor as jt
        kernel = select_kernel("linalg.svd_values", x)
        if kernel is not None:
            # The singular-value adjoint needs the leading singular vectors.
            s = kernel(x) if jt.flags.no_grad or x.is_stop_grad() else _svd_reduced(x)[1]
            m, n = x.shape[-2:]
            k = min(m, n)
            batch = tuple(x.shape[:-2])
            return SVD(x.new_zeros(batch + (m, m if full_matrices else k)),
                       s, x.new_zeros(batch + (n if full_matrices else k, n)))
        _arg_policy.ignored(
            "jittor.linalg.svd", "compute_uv", compute_uv,
            "U and Vh are computed and returned anyway, so none of the work the "
            "flag asks to skip is skipped (S is correct either way; use "
            "jt.linalg.svdvals to actually skip it)")
    if _is_native_complex(x):
        m, n = x.shape[-2:]
        if (not full_matrices) or m == n:
            u, s, v = _svd_reduced(x)
        else:
            u, s, v = _svd_full(x)
        return SVD(u, s, v)
    if isinstance(x, ComplexNumber):
        # complex_svd is the reduced form; full_matrices for complex is not
        # supported (would need a complex orthogonal completion).
        u, s, v = complex_svd(x)
        return SVD(u, s, v)
    m, n = x.shape[-2:]
    if (not full_matrices) or m == n:
        u, s, v = _svd_reduced(x)
    else:
        u, s, v = _svd_full(x)
    return SVD(u, s, v)


@_batching_aware("single")
def svdvals(x, *, driver=None):
    r'''
    Singular values only, matching ``torch.linalg.svdvals``. Returns the
    ``(...,K)`` tensor ``S`` (``K = min(M, N)``) in descending order. This uses
    the reduced differentiable path, so ``S`` carries a gradient.

    :param x: ``(...,M,N)`` real matrix.
    :param driver: accepted for torch signature compatibility (ignored).
    :return: singular values ``S`` ``(...,K)``.
    '''
    from .. import _arg_policy
    from ..nn import ComplexNumber
    from .complex import complex_svd
    if x.ndim < 2:
        raise RuntimeError("linalg.svd: The input tensor A must have at least 2 dimensions.")
    if _jittor_dtype_name(x.dtype) in ("bool", "int8", "uint8", "int16", "int32", "int64"):
        raise RuntimeError("linalg.svd: Expected a floating point or complex tensor as input")
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16"):
        raise NotImplementedError("linalg.svd: low precision dtype is not implemented")
    _validate_svd_driver(x, driver)
    if _is_native_complex(x):
        return _svd_reduced(x)[1]
    if isinstance(x, ComplexNumber):
        return complex_svd(x)[1]
    import jittor as jt
    if jt.flags.no_grad or x.is_stop_grad():
        kernel = select_kernel("linalg.svd_values", x)
        if kernel is not None:
            return kernel(x)
    return _svd_reduced(x)[1]


@_host_lapack
def _eig_forward(np, data):
    a = data["inputs"][0]
    w, v = data["outputs"]
    tw, tv = np.linalg.eig(a)
    np.copyto(w, tw)
    np.copyto(v, tv)


class _Eig(Function):
    def __init__(self, x):
        self.x = x

    def execute(self, xt):
        import jittor as jt
        sw = xt.shape[:-2] + xt.shape[-1:]
        self.w, self.v = jt.numpy_code(
            [sw, xt.shape], [xt.dtype, xt.dtype], [xt], _eig_forward)
        return self.w, self.v

    def grad(self, gw, gv):
        import jittor as jt
        x = self.x
        k = x.shape[-1]
        w_live, v_live = eig(x)
        w = _reconnect(self.w, w_live)
        v = _reconnect(self.v, v_live)
        vH = _conj_T(v)
        m_grad = None
        if gw is not None:
            m_grad = _diag_embed(gw, k)
        if gv is not None:
            gv_nonzero = bool(jt.any(jt.abs(gv.detach()) > 0).item()) if gv.numel() > 0 else False
            if gv_nonzero:
                g = jt.matmul(vH, gv)
                diag_g = _diag_of(g)
                # Complex eigenvectors are defined up to a per-column phase e^{i phi};
                # first-order phase invariance requires Im(diag(V^H @ gV)) == 0
                # elementwise against pure absolute tolerance (matching PyTorch).
                dt_name = _jittor_dtype_name(x.dtype)
                atol = 1e-6 if dt_name == "complex128" else 1e-4
                imag_err = jt.abs(diag_g.imag.detach())
                if bool(jt.any(imag_err > atol).item()):
                    raise RuntimeError(
                        "linalg.eig backward: eigenvectors are defined up to a complex phase; "
                        "the loss depends on eigenvector phase and its gradient is ill-defined"
                    )
                vHv = jt.matmul(vH, v)
                diag_g_real = diag_g.real.cast(x.dtype)
                g_adj = g - vHv * diag_g_real.unsqueeze(-2)
                wc = w.conj()
                diff = wc.unsqueeze(-2) - wc.unsqueeze(-1)
                from .._core.var import device_scope_like
                with device_scope_like(x):
                    eye_mask = jt.init.eye(k).bool()
                off_diag = jt.logical_not(eye_mask)
                if len(diff.shape) > 2:
                    off_diag = off_diag.reshape((1,) * (len(diff.shape) - 2) + (k, k)).broadcast(diff.shape)
                if k > 1 and bool(jt.any(jt.logical_and(off_diag, jt.abs(diff.detach()) == 0)).item()):
                    raise RuntimeError(
                        "linalg.eig backward: gradient with respect to eigenvectors is "
                        "ill-defined for degenerate (repeated) eigenvalues"
                    )
                denom = jt.ternary(off_diag, diff, jt.ones_like(diff))
                k_term = jt.ternary(off_diag, g_adj / denom, jt.zeros_like(g_adj))
                m_grad = k_term if m_grad is None else m_grad + k_term
        if m_grad is None:
            return jt.zeros_like(x)
        rhs = jt.matmul(m_grad, vH)
        return jt.linalg.solve(vH, rhs)


def eig(x):
    r"""
    calculate the eigenvalues and eigenvectors of x.
    :param x (...,M,M):
    :return: w, v (native complex when x is native complex, else ComplexNumber).
    w (...,M) : the eigenvalues.
    v (...,M,M) : normalized eigenvectors.
    """
    from ..nn import ComplexNumber
    from .complex import complex_eig
    if _is_native_complex(x):
        if x.shape[-2] != x.shape[-1]:
            raise ValueError("only square matrix is supported for eig")
        w, v = _Eig(x)(x)
        return w, v
    if isinstance(x, ComplexNumber):
        return complex_eig(x)
    return complex_eig(ComplexNumber(x))


@_batching_aware("single")
def eigh(x):
    r"""
    calculate the eigenvalues and eigenvectors of x.
    :param x (...,M,M):
    :return:w, v.
    w (...,M) : the eigenvalues.
    v (...,M,M) : normalized eigenvectors.

    .. note::
        Eigenvectors are only defined up to a per-column sign (and, for repeated
        eigenvalues, up to a rotation within the eigenspace), and this function
        does **not** normalize that choice. It is computed by LAPACK on the host
        and by cuSOLVER under ``jt.flags.use_cuda`` -- ``jt.numpy_code`` hands
        its callback ``cupy`` instead of ``numpy`` when CUDA is on -- and the two
        do not agree on the signs. ``w``, ``v @ diag(w) @ v.T`` and ``v.T @ v``
        are the same on both; individual columns of ``v`` may differ in sign.

        The gradient follows the same rule: it is the correct gradient of the
        ``v`` that *this* device returned, so a loss that is not invariant to the
        sign convention (``(v * seed).sum()``, say) has a device-dependent
        gradient. Prefer a sign-invariant formulation. Same caveat as
        ``torch.linalg.eigh``.

        At repeated eigenvalues (equal within ``32 * M * eps * max|w|``) the
        gradient holds the eigenspace basis fixed, as :func:`svd` does: exact
        for a loss that depends only on the eigenspace, finite otherwise.
    """
    if x.ndim < 2:
        raise RuntimeError("linalg.eigh: The input tensor A must have at least 2 dimensions.")
    if _jittor_dtype_name(x.dtype) in ("bool", "int8", "uint8", "int16", "int32", "int64"):
        raise NotImplementedError("linalg_eigh_cpu not implemented for integer dtype")
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16"):
        raise NotImplementedError("linalg_eigh_cpu not implemented for low precision dtype")
    from ..nn import ComplexNumber
    from .complex import complex_eigh
    if isinstance(x, ComplexNumber):
        # Hermitian eigendecomposition on the legacy ComplexNumber type. (The
        # real path below cannot take a ComplexNumber — previously this raised.)
        return complex_eigh(x)
    # jt.Function returns a list for a multi-output execute(); keep the
    # established (w, v) tuple contract.
    w, v = _Eigh(x)(x)
    return w, v


@_host_lapack
def _eigh_forward(np, data):
    a = data["inputs"][0]
    w, v = data["outputs"]
    if _is_cupy(np) and a.size:
        tw, tv = _cuda_eigh(np, a)
    else:
        tw, tv = np.linalg.eigh(a, UPLO='L')
    np.copyto(w, tw)
    np.copyto(v, tv)


class _Eigh(Function):
    # First-order adjoints unchanged; written with differentiable ops and
    # a live recursive eigh(x) so they differentiate again (see `inv`/
    # `_Inv` in solving.py). With F_ij = 1/(w_j - w_i) off the diagonal:
    #   t = V diag(gw) V^H + V (F * (V^H gV)) V^H.
    # F is 0 between eigenvalues equal to rounding, as in `_SVD`. Real
    # input returns t (it assumes a symmetric perturbation). Native
    # complex input -- eigenvalues carried as complex with a zero
    # imaginary part, only their real part is differentiated -- folds t
    # onto the lower triangle UPLO='L' actually reads: each strict-lower
    # entry also contributes through its conjugate mirror, the real
    # diagonal once, the upper never (the ComplexNumber path's adjoint).
    # Defined once, with the live input set in `__init__`: see `_SVD`.
    def __init__(self, x):
        self.x = x

    def execute(self, xt):
        import jittor as jt
        sw = xt.shape[:-2] + xt.shape[-1:]
        self.w, self.v = jt.numpy_code(
            [sw, xt.shape], [xt.dtype, xt.dtype], [xt], _eigh_forward)
        return self.w, self.v

    def grad(self, gw, gv):
        import jittor as jt
        x = self.x
        complex_input = _is_native_complex(x)
        k = x.shape[-1]
        w_live, v_live = eigh(x)
        w = _reconnect(self.w, w_live)
        v = _reconnect(self.v, v_live)
        vH = _conj_T(v)
        w_r = w.real if complex_input else w
        t = None
        if gw is not None:
            gw = gw.real if complex_input else gw
            t = jt.matmul(v * gw.unsqueeze(-2), vH)
        if gv is not None:
            # The Hermitian matrix eigh decomposed: the lower triangle.
            lower = jt.tril(x, -1)
            diag = _diag_of(x)
            hermitian = lower + _conj_T(lower) + _diag_embed(diag.real if complex_input else diag, k) * (
                (1 + 0j) if complex_input else 1)
            factors = _spectral_gaps(_differences(w_r), w_r, _resolution(hermitian, v, w_r, vH))
            term = jt.matmul(jt.matmul(v, factors * jt.matmul(vH, gv)), vH)
            t = term if t is None else t + term
        if t is None:
            return jt.zeros_like(x)
        if not complex_input:
            return t
        lower = jt.tril(t + _conj_T(t), -1)
        return lower + _diag_embed(_diag_of(t).real, k) * (1 + 0j)


def eigvalsh(x, UPLO='L'):
    r"""
    Eigenvalues of a symmetric / Hermitian matrix, matching
    ``torch.linalg.eigvalsh``. Returns only the eigenvalues ``w`` of shape
    ``(...,M)`` in **ascending** order (the eigenvectors are discarded).

    This reuses the differentiable :func:`eigh`, so ``w`` carries a gradient.
    Like ``torch.linalg.eigvalsh`` / ``numpy.linalg.eigvalsh`` the matrix is
    assumed symmetric/Hermitian and only one triangle is referenced; jittor's
    eigensolver reads the lower (``UPLO='L'``) triangle. For a genuinely
    symmetric input ``UPLO='U'`` yields the same eigenvalues; when ``'U'`` is
    requested the upper triangle is mirrored down so the contract still holds.

    :param x: ``(...,M,M)`` symmetric/Hermitian real matrix.
    :param UPLO ({'L','U'}): which triangle defines the matrix. Default ``'L'``.
    :return: ascending eigenvalues ``w`` ``(...,M)``.
    """
    import jittor as jt
    if UPLO not in ('L', 'U'):
        raise ValueError(f"eigvalsh: UPLO must be 'L' or 'U', got {UPLO!r}")
    if UPLO == 'U':
        # jittor's eigh references the LOWER triangle. To honour UPLO='U', build
        # the full symmetric matrix from x's upper triangle: the upper part
        # (incl. diagonal) plus the strict-upper part reflected below the
        # diagonal. For an already-symmetric input this is a no-op; it only
        # matters when the two triangles disagree.
        up = jt.triu(x, 0)                        # upper triangle incl. diagonal
        x = up + jt.triu(x, 1).transpose(-1, -2)  # mirror strict-upper -> lower
    w, _ = eigh(x)
    return w


def _single_lower_cholesky_with_info(work):
    m = work.shape[0]
    try:
        from scipy.linalg import lapack as _scipy_lapack
        potrf = _scipy_lapack.get_lapack_funcs("potrf", (work,))
        fac, info = potrf(work, lower=1, overwrite_a=False, clean=True)
        return fac.astype(work.dtype, copy=False), int(info)
    except Exception:
        pass
    try:
        fac = np.linalg.cholesky(work)
        return fac.astype(work.dtype, copy=False), 0
    except np.linalg.LinAlgError:
        pass
    L = np.zeros_like(work)
    for j in range(m):
        if j > 0:
            s = work[j, j] - np.dot(L[j, :j], np.conj(L[j, :j]))
        else:
            s = work[j, j]
        diag = float(np.real(s))
        if not np.isfinite(diag) or diag <= 0.0:
            return L, j + 1
        L[j, j] = np.sqrt(diag)
        if j + 1 < m:
            if j > 0:
                rem = work[j + 1 :, j] - L[j + 1 :, :j] @ np.conj(L[j, :j])
            else:
                rem = work[j + 1 :, j]
            L[j + 1 :, j] = rem / L[j, j]
    return L, 0


def _make_cholesky_ex_forward(upper):
    @_host_lapack
    def _cholesky_ex_forward(np, data):
        import numpy as host_np

        a = data["inputs"][0]
        factor_out, info_out = data["outputs"]
        if a.size == 0:
            info_out.fill(0)
            return

        # Both the batched solver and its per-matrix recovery path read only
        # the lower triangle. Convert the selected triangle just once per batch.
        m = a.shape[-1]
        flat = a.reshape((-1, m, m))
        work = _conj_transpose(flat) if upper else flat
        try:
            with _linalg_errors_raise(np):
                factor = np.linalg.cholesky(work)
        except Exception:
            # A failing batched call does not tell us which minors failed.
            host = np.asnumpy(work) if _is_cupy(np) else work
            factors = host_np.empty_like(host)
            info = host_np.empty(len(host), dtype=host_np.int32)
            for i, matrix in enumerate(host):
                factors[i], info[i] = _single_lower_cholesky_with_info(matrix)
            factor = np.asarray(factors)
            np.copyto(info_out, np.asarray(info))
        else:
            info_out.fill(0)
        if upper:
            factor = _conj_transpose(factor)
        np.copyto(factor_out, factor.reshape(a.shape))

    return _cholesky_ex_forward


def _cholesky_ex_cupy_available():
    try:
        import cupy  # noqa: F401
        return True
    except ImportError:
        return False


class _CholeskyEx(Function):
    def __init__(self, x, upper=False):
        self.x = x
        self.upper = bool(upper)

    def execute(self, xt):
        import jittor as jt
        batch_shape = tuple(int(d) for d in xt.shape[:-2])
        batch_n = 1
        for d in batch_shape:
            batch_n *= d
        m = int(xt.shape[-1])
        if m == 0 or batch_n == 0:
            from jittor._core.var import device_scope_like
            with device_scope_like(xt, prefer_reference=True):
                L = jt.zeros(xt.shape, dtype=xt.dtype)
                info = jt.zeros(batch_shape, dtype="int32").stop_grad()
            self.L = L
            return L, info
        on_cuda = _is_cuda_var(jt, xt)
        if on_cuda:
            ops = _cusolver_ops()
            cholesky_ex_op = getattr(ops, "cusolver_cholesky_ex", None) if ops is not None else None
            if cholesky_ex_op is not None and _jittor_dtype_name(xt.dtype) in _CUSOLVER_DTYPES:
                L, info_1d = cholesky_ex_op(_dense(xt), self.upper)
                _CUSOLVER_DISPATCH_COUNTS["cholesky_ex"] += 1
                info = info_1d.reshape(batch_shape).stop_grad()
                self.L = L
                return L, info
            if not _cholesky_ex_cupy_available():
                target_dev = xt.device
                with jt.flag_scope(use_cuda=0):
                    xt_cpu = xt.cpu()
                    L_cpu, info_1d_cpu = jt.numpy_code(
                        [xt_cpu.shape, (batch_n,)],
                        [xt_cpu.dtype, "int32"],
                        [xt_cpu],
                        _make_cholesky_ex_forward(self.upper),
                    )
                L = L_cpu.to(target_dev)
                info = info_1d_cpu.reshape(batch_shape).to(target_dev).stop_grad()
                self.L = L
                return L, info
        L, info_1d = jt.numpy_code(
            [xt.shape, (batch_n,)],
            [xt.dtype, "int32"],
            [xt],
            _make_cholesky_ex_forward(self.upper),
        )
        info = info_1d.reshape(batch_shape).stop_grad()
        self.L = L
        return L, info

    def grad(self, gL, gInfo=None):
        import jittor as jt
        if gL is None:
            return jt.zeros_like(self.x)
        L_live, _ = cholesky_ex(self.x, upper=self.upper, check_errors=False)
        L = _reconnect(self.L, L_live)
        if self.upper:
            L = _conj_T(L)
            gL = _conj_T(gL)
        LH = _conj_T(L)
        eye = _eye_like(L.real if _is_native_complex(L) else L, L.shape[-1])
        phi = jt.tril(jt.matmul(LH, gL)) * (1 - 0.5 * eye)
        left = _solve_triangular(LH, phi, True)
        gA = _conj_T(_solve_triangular(LH, _conj_T(left), True))
        return (gA + _conj_T(gA)) * 0.5


@_batching_aware("single")
def cholesky_ex(x, upper=False, check_errors=False):
    import jittor as jt
    if x.ndim < 2 or int(x.shape[-2]) != int(x.shape[-1]):
        raise RuntimeError(
            f"linalg.cholesky_ex: Expected a square matrix or batch of square matrices, got shape {tuple(x.shape)}"
        )
    L, info = _CholeskyEx(x, upper=upper)(x)
    if check_errors and int(info.numel()) > 0:
        max_info = int(jt.max(info).item())
        if max_info > 0:
            raise RuntimeError(
                f"linalg.cholesky_ex: The factorization could not be completed because the input is not positive-definite (the leading minor of order {max_info} is not positive-definite)."
            )
    return L, info


@_batching_aware("single")
def cholesky(x):
    r"""
    do Cholesky decomposition of x in the form of below formula:
    x = LL^T
    x must be a Hermite and positive-definite matrix. L is a lower-triangular matrix.
    :param x (...,M,M):
    :return: L (...,M,M).
    """
    import jittor as jt
    eager = _try_cuda_eager_f32(jt, "_cuda_eager_cholesky_f32", x)
    if eager is not None:
        return eager
    return _Cholesky(x)(x)


@_host_lapack
def _cholesky_forward(np, data):
    a = data["inputs"][0]
    L = data["outputs"][0]
    with _linalg_errors_raise(np):
        tL = np.linalg.cholesky(a)
    np.copyto(L, tL)


class _Cholesky(Function):
    # gA = sym(L^-H phi(L^H gL) L^-1), phi = lower triangle with a halved
    # diagonal, sym(X) = (X + X^H)/2 -- the Hermitian form of the adjoint
    # (identical to the previous real formula; the real-only transposes it
    # used gave native complex input a wrong gradient). Written with
    # differentiable ops (triangular inverses via solve) and a live
    # recursive cholesky(x), so it differentiates again (see `inv`).
    # Defined once, with the live input set in `__init__`: see `_SVD`.
    def __init__(self, x):
        self.x = x

    def execute(self, xt):
        import jittor as jt
        eager = _try_cuda_eager_f32(jt, "_cuda_eager_cholesky_f32", xt, materialize=True)
        if eager is not None:
            self.L = eager
            return self.L
        self.L = jt.numpy_code([xt.shape], [xt.dtype], [xt], _cholesky_forward)[0]
        return self.L

    def grad(self, gL):
        import jittor as jt
        L = _reconnect(self.L, cholesky(self.x))
        LH = _conj_T(L)
        eye = _eye_like(L.real if _is_native_complex(L) else L, L.shape[-1])
        phi = jt.tril(jt.matmul(LH, gL)) * (1 - 0.5 * eye)
        left = _solve_triangular(LH, phi, True)                  # L^-H phi
        gA = _conj_T(_solve_triangular(LH, _conj_T(left), True)) # ... L^-1
        return (gA + _conj_T(gA)) * 0.5


@_batching_aware("single")
def qr(x, mode="reduced"):
    r"""
    do the qr factorization of x in the below formula:
    x = QR where Q has orthonormal columns and R is upper-triangular.
    :param x (...,M,N): forward and backward both work for any M, N (tall/square M>=N and wide M<N).
    :param mode: reduced, complete, or r. Complete tall and R-only QR are forward-only.
    :return: q (...,M,K), r (...,K,N), K=min(M,N).
    """
    from ..nn import ComplexNumber
    from .complex import complex_qr
    if mode not in ("reduced", "complete", "r"):
        raise ValueError(f"Invalid QR decomposition mode {mode!r}")
    if isinstance(x, ComplexNumber):
        if mode != "reduced":
            raise NotImplementedError("Legacy complex QR supports reduced mode")
        return complex_qr(x)
    # Native complex takes the real path below with conjugate transposes:
    # its gradient then differentiates again, which the ComplexNumber callback
    # bridge's could not.
    # jt.Function returns a plain list (not a tuple) for a multi-output
    # execute(); convert back to a tuple to preserve qr()'s established
    # (q, r) return contract (e.g. `isinstance(..., tuple)` checks and
    # code doing `q, r = qr(x)` both keep working identically).
    if x.ndim < 2:
        raise RuntimeError("linalg.qr: The input tensor A must have at least 2 dimensions.")
    if _jittor_dtype_name(x.dtype) in ("bool", "int8", "uint8", "int16", "int32", "int64"):
        raise RuntimeError("linalg.qr: Expected a floating point or complex tensor as input")
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16"):
        raise NotImplementedError("geqrf_cpu not implemented for low precision dtype")
    import jittor as jt
    mid = 0 if mode == "reduced" else (1 if mode == "complete" else 2)
    eager = _try_cuda_eager_f32(jt, "_cuda_eager_qr_f32", x, mid)
    if eager is not None:
        q, r = eager
        if q is None:
            q = r.reshape((-1,))[:0]
        return q, r
    q, r = _QR(x, mode)(x)
    return q, r


@_host_lapack
def _qr_forward(np, data):
    a = data["inputs"][0]
    outputs = data["outputs"]
    if len(outputs) == 1:
        mode = "r"
    elif a.shape[-2] > a.shape[-1] and outputs[0].shape[-1] == a.shape[-2]:
        mode = "complete"
    else:
        mode = "reduced"
    factors = np.linalg.qr(a, mode=mode)
    if mode == "r":
        factors = (factors,)
    for output, factor in zip(outputs, factors):
        np.copyto(output, factor)


def _copyltu(X):
    # tril(X) + tril(X,-1)^H with the real part of the diagonal: LAPACK's
    # R has a real diagonal, so only Re(diag) is determined. For real X
    # this is tril(X) + tril(X,-1)^T.
    import jittor as jt
    lower = jt.tril(X, -1)
    diag = _diag_embed(_diag_of(X).real if _is_native_complex(X) else _diag_of(X), X.shape[-1])
    return lower + _conj_T(lower) + (diag * (1 + 0j) if _is_native_complex(X) else diag)


def _rinvT(X, r_):
    # X @ r_^{-H} (r_^{-T} for real), expressed via solve so it stays
    # differentiable (this is what makes the whole backward below a real,
    # further-differentiable op graph instead of an opaque numpy_code
    # callback -- see `inv`/`_Inv` in solving.py for the general pattern
    # this and det/solve/qr all share).
    return _conj_T(_solve_triangular(r_, _conj_T(X), True))


class _QR(Function):
    # Reduced-QR backward. A=QR, Q:(...,m,k), R:(...,k,n), k=min(m,n).
    #
    # Tall/square (m>=n, k=n, R square mxn->nxn): standard form (mirrors
    # torch), with M = R gR^T - gQ^T Q:
    #   gA = (gQ + Q copyltu(M)) R^{-T},  copyltu(X)=tril(X)+tril(X,-1)^T.
    #
    # Wide (m<n, k=m, Q is square mxm, R=[R1|R2] with R1 mxm upper
    # triangular and R2 mx(n-m) the rest): A=[A1|A2], A1=Q@R1 is itself a
    # square QR pair, A2=Q@R2. Deriving the adjoint from
    # dR1 = Q^T dA1 - Q^T dQ R1, dR2 = Q^T dA2 - Q^T dQ R2 (and matching
    # coefficients of dA1/dA2 in
    #   dL = tr(gQ^T dQ) + tr(gR1^T dR1) + tr(gR2^T dR2)
    #      = tr(gA1^T dA1) + tr(gA2^T dA2))
    # gives gA2 = Q@gR2 directly, and gA1 = the SAME square-QR formula
    # above applied to the pair (Q, R1) with an effective gQ of
    #   G = gQ - Q @ gR2 @ R2^T
    # (the gR1-only part of the coupling stays inside the square formula
    # unchanged; only the R2/gR2 cross term needs folding into G). This
    # reduces to the m>=n formula exactly when n==m (R2, gR2 are empty).
    #
    # Unlike the original numpy_code `backward_code` (which built a
    # SEPARATE opaque, non-further-differentiable op per output,
    # dispatched on `out_index`), a `jt.Function`'s `grad()` receives
    # BOTH outputs' cotangents (gq, gr) at once, either of which may be
    # None if that output wasn't used downstream -- so the two
    # `out_index` branches collapse into ONE combined formula by
    # linearity of the QR vjp (gQ-only and gR-only are just the special
    # cases gr=0 / gq=0). Expressed with ordinary differentiable jittor
    # ops (solve/matmul/transpose/tril) and a live recursive call to
    # `qr(x)`, so `jt.grad(jt.grad(loss, x), x)` differentiates straight
    # through it -- see `inv`/`_Inv` in solving.py for why the live
    # recursive call (rather than the taped/stop-grad'd `self.q`/
    # `self.r`) is what makes this work.
    #
    # Defined once, with the live input set in `__init__`: see `_SVD`.
    def __init__(self, x, mode):
        self.x = x
        self.mode = mode

    def execute(self, xt):
        import jittor as jt
        mid = 0 if self.mode == "reduced" else (1 if self.mode == "complete" else 2)
        eager = _try_cuda_eager_f32(jt, "_cuda_eager_qr_f32", xt, mid, materialize=True)
        if eager is not None:
            q, r = eager
            self.r = r
            self.q = r.reshape((-1,))[:0] if q is None else q
            return self.q, self.r
        m, n = xt.shape[-2:]
        batch = list(xt.shape[:-2])
        k = min(m, n)
        if self.mode == "r":
            self.r, = jt.numpy_code([batch + [k, n]], [xt.dtype], [xt], _qr_forward)
            self.q = self.r.reshape((-1,))[:0]
            return self.q, self.r
        complete_tall = self.mode == "complete" and m > n
        kernel = None if complete_tall else select_kernel("linalg_qr", xt)
        if kernel is not None:
            self.q, self.r = kernel(xt)
        else:
            if complete_tall:
                k = m
            self.q, self.r = jt.numpy_code(
                [batch + [m, k], batch + [k, n]], [xt.dtype, xt.dtype], [xt], _qr_forward)
        return self.q, self.r

    def grad(self, gq, gr):
        import jittor as jt
        x = self.x
        m, n = x.shape[-2:]
        if self.mode == "r":
            raise RuntimeError("QR gradients require Q. Use mode='reduced'.")
        if self.mode == "complete" and m > n:
            raise RuntimeError("Complete QR is not differentiable when the matrix has more rows than columns")
        q_live, r_live = qr(x)
        q = _reconnect(self.q, q_live)
        r = _reconnect(self.r, r_live)
        if gq is None:
            gq = jt.zeros_like(q)
        if gr is None:
            gr = jt.zeros_like(r)
        if m >= n:
            M = jt.matmul(r, _conj_T(gr)) - jt.matmul(_conj_T(gq), q)
            dA = _rinvT(gq + jt.matmul(q, _copyltu(M)), r)
        else:
            r1 = r[..., :, :m]
            r2 = r[..., :, m:]
            gr1 = gr[..., :, :m]
            gr2 = gr[..., :, m:]
            G = gq - jt.matmul(jt.matmul(q, gr2), _conj_T(r2))
            M = jt.matmul(r1, _conj_T(gr1)) - jt.matmul(_conj_T(G), q)
            a1 = _rinvT(G + jt.matmul(q, _copyltu(M)), r1)
            a2 = jt.matmul(q, gr2)
            dA = jt.concat([a1, a2], dim=-1)
        return dA.reshape(x.shape)
