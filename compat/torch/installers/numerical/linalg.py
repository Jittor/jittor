"""Torch numerical linalg operations."""

from collections import namedtuple


_QRFactors = namedtuple("linalg_qr", ("Q", "R"))
_SlogdetResult = namedtuple("linalg_slogdet", ("sign", "logabsdet"))
_LstsqResult = namedtuple("linalg_lstsq", ("solution", "residuals", "rank", "singular_values"))

def eye(n, m=None, dtype=None, device=None, requires_grad=False, out=None, **kwargs):
    """Create a square or rectangular identity matrix, on ``device``.

    ``device=`` used to be swallowed by ``**kwargs``: this function entered
    ``tensor_frontend(target.Var)`` with no device at all, so
    ``torch.eye(3, device="cuda:1")`` was built on the *ambient* device and
    reported ``cuda:0``. It is the only factory `_wrap_constructors` does not
    reach -- `_bind_missing` installs this one first, so the adapter that
    carries ``device`` into the placement scope sees ``torch.eye`` already
    present and leaves it alone -- which is why it was the last one still
    dropping the argument.
    """
    from . import (
        _dtype_to_str,
    )
    shape = (int(n), int(n)) if m is None else (int(n), int(m))
    import jittor as jt
    import jittor.init as _init
    from ...frontend import tensor_frontend
    from ...nested import _torch_register_leaf
    from ...tensor_state import compatibility_owner
    target = compatibility_owner(jt)
    if out is not None:
        if dtype is not None and _dtype_to_str(dtype) != _dtype_to_str(out.dtype):
            raise RuntimeError("eye: dtype must match out dtype")
        if device is not None and target.device(device) != out.device:
            raise RuntimeError("eye: device must match out device")
        dtype, device = out.dtype, out.device
    with tensor_frontend(target.Var, device=device):
        result = _init.eye(shape, _dtype_to_str(dtype) or "float32")
        result.requires_grad = bool(requires_grad)
    if out is not None:
        if tuple(out.shape) != shape:
            out.assign(result)
        else:
            out.copy_(result)
        if requires_grad:
            out.requires_grad_(True)
        return out
    if requires_grad:
        _torch_register_leaf(result)
    return result


def pairwise_distance(x1, x2, p=2.0, eps=1e-6, keepdim=False):
    """Compute p-norm distances between corresponding rows of two tensors."""
    from . import (
        nn,
    )
    return nn.pairwise_distance(x1, x2, p=p, eps=eps, keepdim=keepdim)


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    """Compute cosine similarity along a tensor dimension."""
    from . import (
        nn,
    )
    return nn.cosine_similarity(x1, x2, dim=dim, eps=eps)


def svd(x, some=True, compute_uv=True, **kwargs):
    """Compute a singular value decomposition via Jittor's native linalg owner."""
    from jittor.linalg._helpers import _conj_T, _is_native_complex

    from . import (
        jt,
    )
    u, s, vh = jt.linalg.svd(x, full_matrices=not bool(some))
    if _is_native_complex(x):
        s = s.real
    v = _conj_T(vh)
    return u, s, v


def svd_lowrank(A, q=6, niter=2, M=None):
    """Return the truncated native SVD with right singular vectors in columns."""
    from operator import index

    from jittor.linalg._helpers import _conj_T, _is_native_complex

    from . import (
        jt,
    )
    q = 6 if q is None else index(q)
    if q < 0:
        raise ValueError("svd_lowrank requires a nonnegative rank")
    if M is not None:
        A = A - M
    u, s, vh = jt.linalg.svd(A)
    if _is_native_complex(A):
        s = s.real
    q = min(q, s.shape[-1])
    return u[..., :q], s[..., :q], _conj_T(vh[..., :q, :])


def pca_lowrank(A, q=6, center=True, niter=2):
    """Compute a low-rank decomposition after optional feature centering."""
    from . import (
        svd_lowrank,
    )
    centered = A - A.mean(-2, keepdims=True) if center else A
    return svd_lowrank(centered, q=q, niter=niter)


def qr(input, mode="reduced"):
    """Return the QR factors with the torch.linalg.qr mode and named outputs."""
    import jittor.linalg as native_linalg

    return _QRFactors(*native_linalg.qr(input, mode=mode))


def det(input):
    """Matrix determinant with torch's shape: ``input.shape[:-2]`` (0-dim for one matrix).

    The native owner keeps a legacy trailing 1 for an unbatched input, which
    turned anything computed from one determinant into a batch of one.
    """
    from . import (
        jt,
    )
    return jt.linalg.det(input).reshape(tuple(input.shape[:-2]))


def slogdet(input):
    """torch.linalg.slogdet: namedtuple(sign, logabsdet), each shaped ``input.shape[:-2]``."""
    import jittor.linalg as native_linalg
    sign, logabsdet = native_linalg.slogdet(input)
    shape = tuple(input.shape[:-2])
    return _SlogdetResult(sign.reshape(shape), logabsdet.reshape(shape))


def logdet(input):
    """torch.logdet: log determinant for positive-det matrices, -inf for 0, nan for <0."""
    from . import jt
    from jittor._core.dtypes import dtype_name
    sign, logabsdet = slogdet(input)
    if dtype_name(input.dtype).startswith("complex"):
        return jt.log(sign) + logabsdet
    neg_inf = jt.full_like(logabsdet, float("-inf"))
    nan_val = jt.full_like(logabsdet, float("nan"))
    return jt.where(sign > 0, logabsdet, jt.where(sign == 0, neg_inf, nan_val))


_CholeskyExResult = None


def _get_cholesky_ex_result():
    global _CholeskyExResult
    if _CholeskyExResult is None:
        from collections import namedtuple
        _CholeskyExResult = namedtuple("linalg_cholesky_ex", ["L", "info"])
    return _CholeskyExResult


def cholesky_ex(input, *, upper=False, check_errors=False, out=None):
    """torch.linalg.cholesky_ex: return ``(L, info)`` with real per-batch potrf info."""
    import jittor as jt
    from jittor.linalg.decompositions import cholesky_ex as _native_cholesky_ex
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    _CholeskyEx = _get_cholesky_ex_result()
    target = compatibility_owner(jt)
    with tensor_frontend(target.Var, like=input):
        try:
            factor, info = _native_cholesky_ex(
                input, upper=bool(upper), check_errors=bool(check_errors)
            )
        except RuntimeError as exc:
            err_cls = getattr(getattr(target, "linalg", None), "LinAlgError", RuntimeError)
            if check_errors and "positive-definite" in str(exc) and err_cls is not RuntimeError:
                raise err_cls(str(exc)) from exc
            raise
    if out is not None:
        out_l, out_info = out
        if out_l.shape != factor.shape:
            out_l.resize_(factor.shape)
        out_l.copy_(factor)
        if out_info.shape != info.shape:
            out_info.resize_(info.shape)
        out_info.copy_(info)
        return _CholeskyEx(out_l, out_info)
    return _CholeskyEx(factor, info)


def _run_in_frontend(fn, *args, **kwargs):
    from . import jt
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    target = compatibility_owner(jt)
    with tensor_frontend(target.Var):
        return fn(*args, **kwargs)


_CUDA_EAGER_DOT = None
_DOT_BOUND = False


def _check_out_autograd(op_name, out, *tensors):
    from . import jt
    if out is None or jt.flags.no_grad:
        return
    if any(getattr(t, "requires_grad", False) for t in (*tensors, out) if t is not None):
        raise RuntimeError(
            "%s(): functions with out=... arguments don't support automatic "
            "differentiation, but one of the arguments requires grad." % op_name
        )


def dot(input, tensor, *, out=None):
    """torch.dot: 1-D inner product returning a 0-D scalar tensor."""
    global _CUDA_EAGER_DOT, _DOT_BOUND
    from . import jt
    _check_out_autograd("dot", out, input, tensor)
    if not _DOT_BOUND:
        _CUDA_EAGER_DOT = getattr(jt.core, "_cuda_eager_dot", None)
        _DOT_BOUND = True
    if input.ndim != 1 or tensor.ndim != 1:
        raise RuntimeError(
            "1D tensors expected, but got %dD and %dD tensors"
            % (input.ndim, tensor.ndim))
    if int(input.shape[0]) != int(tensor.shape[0]):
        raise RuntimeError(
            "inconsistent tensor size, expected tensor [%d] and src [%d] to have the same number of elements"
            % (int(input.shape[0]), int(tensor.shape[0])))
    result = None
    if int(input.shape[0]) > 0:
        from jittor._runtime.dispatch import backend_op
        result = backend_op("dot")(input, tensor)
    if result is None:
        result = _run_in_frontend(lambda a, b: jt.sum(a * b).reshape(()), input, tensor)
    if out is not None:
        out.copy_(result)
        return out
    return result


def _canonical_dtype_name(dtype):
    return str(dtype).replace("torch.", "")


def _same_device(a, b):
    da = getattr(a, "device", None)
    db = getattr(b, "device", None)
    if da is None or db is None:
        return True
    ta = getattr(da, "type", None)
    tb = getattr(db, "type", None)
    if ta is not None and tb is not None:
        return str(ta) == str(tb) and (getattr(da, "index", None) or 0) == (getattr(db, "index", None) or 0)
    return str(da) == str(db)


def inner(input, other, *, out=None):
    """torch.inner: sum product over the last dimension of both inputs."""
    from . import jt
    _check_out_autograd("inner", out, input, other)
    in_dname = _canonical_dtype_name(input.dtype)
    other_dname = _canonical_dtype_name(other.dtype)
    if input.ndim == 0 or other.ndim == 0:
        result = _run_in_frontend(lambda a, b: a * b, input, other)
        target_dtype = result.dtype
    else:
        if in_dname != other_dname:
            raise RuntimeError("both inputs should have same dtype")
        target_dtype = input.dtype
        if int(input.shape[-1]) != int(other.shape[-1]):
            raise RuntimeError(
                "inner: last dimensions must match, got %d and %d"
                % (int(input.shape[-1]), int(other.shape[-1])))
        if (input.ndim == 1 and other.ndim == 1
                and _CUDA_EAGER_DOT is not None):
            result = _CUDA_EAGER_DOT(input, other)
        elif input.ndim == 2 and other.ndim == 2 and input.dtype == other.dtype:
            result = _run_in_frontend(
                lambda a, b: jt.nn.matmul_transpose(a, b), input, other)
        else:
            result = None
        if result is None:
            result = _run_in_frontend(
                lambda a, b: jt.tensordot(a, b, dims=([-1], [-1])), input, other)
    if _canonical_dtype_name(result.dtype) != _canonical_dtype_name(target_dtype):
        result = result.cast(target_dtype)
    if out is not None:
        if not _same_device(out, result):
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, {result.device} and {out.device}!"
            )
        if _canonical_dtype_name(out.dtype) != _canonical_dtype_name(result.dtype):
            raise RuntimeError(
                f"inner: Expected out tensor to have dtype {result.dtype}, but got {out.dtype}"
            )
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        out.copy_(result)
        return out
    return result


def cross(input, other, *, dim=-1, out=None):
    """torch.linalg.cross: 3-element vector cross product along ``dim``."""
    from . import jt
    _check_out_autograd("linalg.cross", out, input, other)
    if input.ndim != other.ndim:
        raise RuntimeError("linalg.cross: inputs must have the same number of dimensions.")
    ndim = input.ndim
    orig_dim = int(dim)
    axis = orig_dim + ndim if orig_dim < 0 else orig_dim
    if axis < 0 or axis >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {orig_dim})"
        )
    if int(input.shape[axis]) != 3 or int(other.shape[axis]) != 3:
        raise RuntimeError(
            f"linalg.cross: inputs dimension {orig_dim} must have length 3. "
            f"Got {int(input.shape[axis])} and {int(other.shape[axis])}"
        )
    if _canonical_dtype_name(input.dtype) != _canonical_dtype_name(other.dtype):
        raise RuntimeError(
            f"expected scalar type {input.dtype} but found {other.dtype}"
        )
    result = _run_in_frontend(jt.cross, input, other, dim=axis)
    if out is not None:
        if not _same_device(out, result):
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, {result.device} and {out.device}!"
            )
        if _canonical_dtype_name(out.dtype) != _canonical_dtype_name(result.dtype):
            raise RuntimeError(
                f"linalg.cross: expected out tensor to have dtype {result.dtype}, got {out.dtype}"
            )
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        out.copy_(result)
        return out
    return result


_CE_UNARY_LINALG = None
_CE_BITWISE_LINALG = None
_CE_LINALG_PROBED = False


def _probe_linalg_eager():
    global _CE_UNARY_LINALG, _CE_BITWISE_LINALG, _CE_LINALG_PROBED
    if not _CE_LINALG_PROBED:
        from . import jt
        _CE_UNARY_LINALG = getattr(jt.core, "_cuda_eager_unary", None)
        _CE_BITWISE_LINALG = getattr(jt.core, "_cuda_eager_bitwise", None)
        _CE_LINALG_PROBED = True


def neg(input, *, out=None):
    """torch.neg: alias for torch.negative with optional ``out=``."""
    if out is None:
        if not _CE_LINALG_PROBED:
            _probe_linalg_eager()
        if _CE_UNARY_LINALG is not None:
            res = _CE_UNARY_LINALG(input, 10)
            if res is not None:
                return res
    from . import jt
    result = _run_in_frontend(jt.negative, input)
    if out is not None:
        out.copy_(result)
        return out
    return result


def bitwise_left_shift(input, other, *, out=None):
    """torch.bitwise_left_shift backed by native ``jt.left_shift``."""
    if out is None:
        if not _CE_LINALG_PROBED:
            _probe_linalg_eager()
        if _CE_BITWISE_LINALG is not None:
            res = _CE_BITWISE_LINALG(input, other, 3)
            if res is not None:
                return res
    from . import jt
    result = _run_in_frontend(jt.left_shift, input, other)
    if out is not None:
        out.copy_(result)
        return out
    return result


def bitwise_right_shift(input, other, *, out=None):
    """torch.bitwise_right_shift backed by native ``jt.right_shift``."""
    if out is None:
        if not _CE_LINALG_PROBED:
            _probe_linalg_eager()
        if _CE_BITWISE_LINALG is not None:
            res = _CE_BITWISE_LINALG(input, other, 4)
            if res is not None:
                return res
    from . import jt
    result = _run_in_frontend(jt.right_shift, input, other)
    if out is not None:
        out.copy_(result)
        return out
    return result


def inverse(input):
    """Compute a matrix inverse via Jittor's native linalg owner."""
    from . import (
        jt,
    )
    return jt.linalg.inv(input)


def vecdot(x, y, *, dim=-1, out=None):
    """``torch.linalg.vecdot``: vector dot product ``sum(conj(x) * y, dim=dim)``."""
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    target = compatibility_owner(jt)
    ndim = max(x.ndim, y.ndim)
    if ndim == 0:
        raise RuntimeError("vecdot expects inputs with at least 1 dimension")
    axis = int(dim)
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {dim})"
        )
    like = x if x.ndim >= y.ndim else y
    with tensor_frontend(target.Var, like=like):
        lhs = x.conj() if dtype_name(x.dtype).startswith("complex") else x
        prod = lhs * y
        result = jt.sum(prod, dim=axis, keepdims=False)
        if prod.ndim == 1:
            result = result.reshape(())
    if out is not None:
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        return out.copy_(result)
    return result


def cholesky_solve(B, L, upper=False, *, out=None):
    """``torch.cholesky_solve``: solve ``A @ X = B`` given Cholesky factor ``L``."""
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    target = compatibility_owner(jt)
    with tensor_frontend(target.Var, like=B):
        l_t = L.conj().transpose(-2, -1) if dtype_name(L.dtype).startswith("complex") else L.transpose(-2, -1)
        if upper:
            y = solve_triangular(l_t, B, upper=False, left=True)
            result = solve_triangular(L, y, upper=True, left=True)
        else:
            y = solve_triangular(L, B, upper=False, left=True)
            result = solve_triangular(l_t, y, upper=True, left=True)
    if out is not None:
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        return out.copy_(result)
    return result


def cov(input, *, correction=1, fweights=None, aweights=None):
    """``torch.cov``: estimate covariance matrix of variables in rows of ``input``."""
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    from ...types import _dtype_to_str

    if input.ndim > 2:
        raise RuntimeError(f"cov(): expected input to have two or fewer dimensions but got an input with {input.ndim} dimensions")
    target = compatibility_owner(jt)
    with tensor_frontend(target.Var, like=input):
        name = dtype_name(input.dtype)
        if name == "bool" or name.startswith(("int", "uint")):
            work_dtype = _dtype_to_str(target.get_default_dtype())
            x = input.cast(work_dtype)
        else:
            work_dtype = name
            x = input
        squeeze_scalar = x.ndim < 2
        if x.ndim == 0:
            x = x.reshape(1, 1)
        elif x.ndim == 1:
            x = x.reshape(1, -1)
        n = int(x.shape[1])

        w = None
        fw = None
        aw = None
        raw_weights = []
        if fweights is not None:
            fw_raw = fweights if isinstance(fweights, jt.Var) else target.as_tensor(fweights, device=x.device)
            if fw_raw.ndim > 1 or int(fw_raw.numel()) != n:
                raise RuntimeError("cov(): expected fweights to be 1D with length equal to input.size(-1)")
            raw_weights.append(fw_raw)
            fw_name = dtype_name(fw_raw.dtype)
            fw = fw_raw.reshape(1, n)
            if fw_name == "bool" or fw_name.startswith(("int", "uint")):
                fw = fw.cast("float64")
            w = fw
        if aweights is not None:
            aw_raw = aweights if isinstance(aweights, jt.Var) else target.as_tensor(aweights, device=x.device)
            if aw_raw.ndim > 1 or int(aw_raw.numel()) != n:
                raise RuntimeError("cov(): expected aweights to be 1D with length equal to input.size(-1)")
            raw_weights.append(aw_raw)
            aw_name = dtype_name(aw_raw.dtype)
            aw = aw_raw.reshape(1, n)
            if aw_name == "bool" or aw_name.startswith(("int", "uint")):
                aw = aw.cast(_dtype_to_str(target.get_default_dtype()))
            if w is None:
                w = aw
            else:
                w_promo = _dtype_to_str(target.result_type(w, aw))
                w = w.cast(w_promo) * aw.cast(w_promo)

        corr = int(correction)
        if w is None:
            is_cplx = str(work_dtype).startswith("complex")
            avg = jt.mean(x, dim=1, keepdims=True)
            xc = x - avg
            fact = float(max(n - corr, 0))
            xc_h = xc.transpose(1, 0).conj() if is_cplx else xc.transpose(1, 0)
            cov_mat = jt.matmul(xc, xc_h) / fact
        else:
            # Follow ATen Correlation.cpp promotion rules on original dtypes:
            # float64 weights with complex64 input promote to complex128 instead
            # of downcasting weights to float32 -> inf, while int64 fweights do
            # not spuriously widen float32/complex64 outputs to 64-bit.
            out_dt = x
            for rw in raw_weights:
                out_dt = target.result_type(out_dt, rw)
            out_dtype = _dtype_to_str(out_dt)
            is_cplx = str(out_dtype).startswith("complex")
            w_real_dtype = _dtype_to_str(w.dtype)
            if is_cplx and out_dtype == "complex128" and w_real_dtype != "float64":
                w_real_dtype = "float64"
            elif not is_cplx and out_dtype == "float64" and w_real_dtype != "float64":
                w_real_dtype = "float64"
            w_r = w.cast(w_real_dtype)
            x_work = x if _dtype_to_str(x.dtype) == out_dtype else x.cast(out_dtype)
            w_sum = jt.sum(w_r)
            w_norm = w_r / w_sum
            avg = jt.sum(x_work * w_norm.cast(out_dtype), dim=1, keepdims=True)
            xc = x_work - avg
            if aw is None:
                fact = jt.maximum(w_sum - corr, 0.0)
            else:
                aw_r = aw.cast(w_real_dtype)
                fact = jt.maximum(w_sum - corr * jt.sum(w_norm * aw_r), 0.0)
            xc_h = xc.transpose(1, 0).conj() if is_cplx else xc.transpose(1, 0)
            cov_mat = jt.matmul(xc * (w_r / fact).cast(out_dtype), xc_h)

        if squeeze_scalar:
            return cov_mat.reshape(())
        return cov_mat


def spmm(input, mat2, *, out=None):
    """``torch.spmm``: matrix multiplication supporting sparse COO or dense 2-D inputs."""
    from . import jt, sparse_mm
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if getattr(input, "is_sparse", False):
        result = sparse_mm(input, mat2)
    else:
        if input.ndim != 2 or mat2.ndim != 2:
            raise RuntimeError(
                f"spmm expects 2D matrices, got {input.ndim}D and {mat2.ndim}D"
            )
        target = compatibility_owner(jt)
        with tensor_frontend(target.Var, like=input):
            in_dtype = dtype_name(input.dtype)
            if in_dtype.startswith(("int", "uint", "bool")):
                # Native matmul kernels target floating types on CUDA/CPU; compute in float64 and cast back.
                result = jt.matmul(input.cast("float64"), mat2.cast("float64")).cast(in_dtype)
            else:
                result = jt.matmul(input, mat2)
    if out is not None:
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        return out.copy_(result)
    return result


def ger(input, vec2, *, out=None):
    """``torch.ger``: outer product alias for ``torch.outer`` with ``out=``."""
    from . import jt
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    target = compatibility_owner(jt)
    with tensor_frontend(target.Var, like=input):
        result = jt.outer(input, vec2)
    if out is not None:
        if tuple(out.shape) != tuple(result.shape):
            out.resize_(result.shape)
        return out.copy_(result)
    return result


dsmm = spmm


def lstsq(A, B, rcond=None, *, driver=None):
    """``torch.linalg.lstsq``: least-squares solution and driver-specific diagnostics."""
    import numpy as np
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if A.ndim < 2:
        raise RuntimeError(f"linalg.lstsq: A must have at least 2 dimensions, got {A.ndim}")
    target = compatibility_owner(jt)
    m, n = int(A.shape[-2]), int(A.shape[-1])
    cuda = A.device.type == "cuda"
    if driver is None:
        driver = "gels" if cuda else "gelsy"
    if driver not in (("gels",) if cuda else ("gels", "gelsy", "gelsd", "gelss")):
        raise RuntimeError(f"linalg.lstsq: unsupported driver {driver!r} for {A.device}")
    b_is_1d = B.ndim == A.ndim - 1
    work_b = B.unsqueeze(-1) if b_is_1d else B
    dt_name = dtype_name(A.dtype)
    if dt_name not in ("float32", "float64", "complex64", "complex128") or B.dtype != A.dtype:
        raise RuntimeError("linalg.lstsq requires matching floating point or complex inputs")
    if B.device != A.device or work_b.ndim < 2 or work_b.shape[-2] != m:
        raise RuntimeError("linalg.lstsq: incompatible right hand side")

    with tensor_frontend(target.Var, like=A):
        real_dtype = "float64" if dt_name in ("float64", "complex128") else "float32"
        if driver == "gels":
            # GELS assumes full rank. QR (or QR of A^H for the minimum-norm
            # wide system) does not discard small singular values via rcond.
            if m >= n:
                q, r = jt.linalg.qr(A)
                rhs = jt.matmul(q.transpose(-2, -1).conj(), work_b)
                sol = jt.linalg.solve_triangular(r, rhs, upper=True)
            else:
                q, r = jt.linalg.qr(A.transpose(-2, -1).conj())
                rhs = jt.linalg.solve_triangular(r.transpose(-2, -1).conj(), work_b, upper=False)
                sol = jt.matmul(q, rhs)
            rank = jt.empty((0,), dtype="int64")
            singular = jt.empty((0,), dtype=real_dtype)
        else:
            u, singular, vh = jt.linalg.svd(A)
            eps = np.finfo(real_dtype).eps
            cutoff = max(m, n) * eps if rcond is None else float(rcond)
            valid = singular > jt.max(singular, dim=-1, keepdims=True) * (eps if cutoff < 0 else cutoff)
            rank = jt.sum(valid.int64(), dim=-1).int64().reshape(tuple(A.shape[:-2]))
            safe_s = jt.where(valid, singular, jt.ones_like(singular))
            s_inv = jt.where(valid, 1.0 / safe_s, jt.zeros_like(singular))
            rhs = jt.matmul(u.transpose(-2, -1).conj(), work_b)
            sol = jt.matmul(vh.transpose(-2, -1).conj(), s_inv.unsqueeze(-1) * rhs)
            if driver == "gelsy":
                singular = jt.empty((0,), dtype=real_dtype)

        if m > n and driver != "gelsy" and (driver == "gels" or bool((rank == n).all().item())):
            diff = work_b - jt.matmul(A, sol)
            sq = diff.abs() ** 2 if dt_name.startswith("complex") else diff * diff
            res = jt.sum(sq, dim=-2)
        else:
            res = jt.empty((0,), dtype=real_dtype)
        if b_is_1d:
            sol = sol.squeeze(-1)
        return _LstsqResult(sol, res, rank, singular)


def solve(A, B, *, left=True, out=None):
    """Solve ``A @ X = B`` or, with ``left=False``, ``X @ A = B``.

    ``X @ A = B`` is ``A^T @ X^T = B^T``, so the right-hand form reuses the
    native left solve on transposed operands.
    """
    from . import (
        jt,
    )
    if left:
        result = jt.linalg.solve(A, B)
    else:
        result = jt.linalg.solve(
            A.transpose(-2, -1), B.transpose(-2, -1)).transpose(-2, -1)
    if out is not None:
        out.assign(result)
        return out
    return result


def solve_triangular(A, B, *, upper, left=True, unitriangular=False, out=None):
    """Solve a triangular linear system ``A @ X = B`` or ``X @ A = B``."""
    from . import jt
    result = _run_in_frontend(
        jt.linalg.solve_triangular,
        A, B, upper=upper, left=left, unitriangular=unitriangular,
    )
    if out is not None:
        out.assign(result)
        return out
    return result


def _trace_impl(input):
    from . import (
        jt,
    )
    size = min(int(input.shape[0]), int(input.shape[1]))
    if size == 0:
        return input.reshape((-1,))[:0].sum()
    if isinstance(input, jt.Var) and input.ndim == 2:
        from jittor._runtime.dispatch import backend_op
        res = backend_op("shape")(input, 0, 0, 4)
        if res is not None:
            return res
    return input.reindex([size], ["i0", "i0"]).sum()


def trace(input):
    """Return the sum of a tensor's main matrix diagonal."""
    from . import (
        _trace_impl,
    )
    return _trace_impl(input)


def _diag_embed_impl(input, offset=0, dim1=-2, dim2=-1):
    from . import (
        jt,
    )
    from jittor._core.var import device_scope_like
    if input.ndim < 1:
        raise RuntimeError("diag_embed: input must have at least 1 dimension")
    out_ndim = input.ndim + 1
    d1 = int(dim1) + out_ndim if int(dim1) < 0 else int(dim1)
    d2 = int(dim2) + out_ndim if int(dim2) < 0 else int(dim2)
    if not (0 <= d1 < out_ndim and 0 <= d2 < out_ndim) or d1 == d2:
        raise IndexError(f"diag_embed: invalid dim1={dim1}, dim2={dim2} for output rank {out_ndim}")
    off = int(offset)
    diag_len = int(input.shape[-1])
    mat_size = diag_len + abs(off)
    n_batch = input.ndim - 1
    out_shape = list(input.shape[:-1]) + [mat_size, mat_size]
    with device_scope_like(input, prefer_reference=True):
        if mat_size == 0 or diag_len == 0 or input.numel() == 0:
            dname = _canonical_dtype_name(input.dtype)
            if dname in ("float16", "bfloat16", "float32", "float64", "complex64", "complex128"):
                zero_anchor = input.reshape((-1,))[:0].sum().cast(input.dtype)
                out = zero_anchor.broadcast(tuple(out_shape))
            else:
                out = jt.zeros(tuple(out_shape), dtype=input.dtype)
        else:
            src_idx = [f"i{k}" for k in range(n_batch)] + [
                f"i{n_batch}" if off >= 0 else f"i{n_batch + 1}"
            ]
            overflow = (
                [f"i{n_batch}+{off}!=i{n_batch + 1}"]
                if off >= 0
                else [f"i{n_batch}!=i{n_batch + 1}+{-off}"]
            )
            out = input.reindex(out_shape, src_idx, overflow_conditions=overflow)
    if (d1, d2) != (out_ndim - 2, out_ndim - 1):
        perm = [None] * out_ndim
        perm[d1] = n_batch
        perm[d2] = n_batch + 1
        bi = 0
        for axis in range(out_ndim):
            if perm[axis] is None:
                perm[axis] = bi
                bi += 1
        out = out.permute(*perm)
    return out


def diag_embed(input, offset=0, dim1=-2, dim2=-1):
    """Embed the final dimension of a tensor along a matrix diagonal."""
    from . import (
        _diag_embed_impl,
    )
    return _diag_embed_impl(input, offset=offset, dim1=dim1, dim2=dim2)


def _diagflat_impl(input, offset=0):
    from . import (
        _diag_embed_impl,
    )
    return _diag_embed_impl(input.reshape((-1,)), offset=offset)


def diagflat(input, offset=0):
    """Flatten an input and embed it along a matrix diagonal."""
    from . import (
        _diagflat_impl,
    )
    return _diagflat_impl(input, offset=offset)


def _mv_impl(input, vec, out=None):
    from . import (
        jt,
    )
    if input.ndim != 2 or vec.ndim != 1:
        raise RuntimeError(
            "mv: expected a 2-D matrix and a 1-D vector, got "
            f"{input.ndim}-D and {vec.ndim}-D tensors")
    if input.shape[1] != vec.shape[0]:
        raise RuntimeError(
            "mv: size mismatch, matrix has %s columns but vector has %s elements"
            % (input.shape[1], vec.shape[0]))
    if isinstance(input, jt.Var) and isinstance(vec, jt.Var) and input.numel() > 0:
        from jittor._runtime.dispatch import backend_op
        result = backend_op("linalg_pair")(input, vec, 0, 2)
        if result is not None:
            if out is not None:
                out.assign(result)
                return out
            return result
    result = jt.matmul(input, vec)
    if out is not None:
        out.assign(result)
        return out
    return result


def mv(input, vec, out=None):
    """Multiply a matrix by a vector, optionally writing into ``out``."""
    from . import (
        _mv_impl,
    )
    return _mv_impl(input, vec, out=out)


def _addmm_impl(input, mat1, mat2, *, beta=1, alpha=1):
    from . import (
        jt,
    )
    if (type(alpha) in (int, float) and type(beta) in (int, float)
            and alpha == beta == 1):
        from jittor._runtime.dispatch import select_kernel
        kernel = select_kernel("addmm_training", mat1, mat2, input)
        if kernel is not None:
            return kernel(mat1, mat2, input)
        kernel = select_kernel("nn.addmm", mat1, mat2, input)
        if kernel is not None:
            return kernel(mat1, mat2, input)
    result = jt.matmul(mat1, mat2)
    if alpha != 1:
        result = result * alpha
    if beta == 0:
        if isinstance(input, jt.Var):
            if input.device != result.device:
                raise RuntimeError(
                    f"Expected all tensors to be on the same device, but found {input.device} and {result.device}"
                )
            if str(input.dtype) != str(result.dtype):
                raise RuntimeError(
                    f"expected scalar type {input.dtype} but found {result.dtype}"
                )
            in_shape = tuple(int(s) for s in input.shape)
            res_shape = tuple(int(s) for s in result.shape)
            if len(in_shape) > len(res_shape) or any(
                a != 1 and a != b
                for a, b in zip(reversed(in_shape), reversed(res_shape))
            ):
                raise RuntimeError(
                    f"The expanded size of the tensor ({res_shape}) must match the existing size ({in_shape})"
                )
        if not jt.flags.no_grad and isinstance(input, jt.Var) and not input.is_stop_grad():
            class _ZeroGradEdge(jt.Function):
                def execute(self, out_val, dep):
                    self.dep_shape = tuple(int(s) for s in dep.shape)
                    self.dep_dtype = dep.dtype
                    out = jt.Var.copy(out_val)
                    out.start_grad()
                    return out
                def grad(self, dout):
                    from jittor._core.var import device_scope_like
                    with device_scope_like(dout, prefer_reference=True):
                        return dout, jt.zeros(self.dep_shape, dtype=self.dep_dtype)
            return _ZeroGradEdge.apply(result, input)
        return result
    if beta == 1:
        return input + result
    return beta * input + result


def addmm(input, mat1, mat2, *, beta=1, alpha=1):
    """Compute ``beta * input + alpha * (mat1 @ mat2)``."""
    from . import (
        _addmm_impl,
    )
    return _addmm_impl(input, mat1, mat2, beta=beta, alpha=alpha)


def _mm_impl(input, mat2, out=None):
    from . import jt
    if out is None:
        return jt.matmul(input, mat2)
    from ...types import _dtype_to_str
    if not isinstance(out, jt.Var):
        raise TypeError("mm: out must be a tensor")
    if input.ndim != 2 or mat2.ndim != 2 or input.shape[1] != mat2.shape[0]:
        raise RuntimeError("mm: inputs must be compatible matrices")
    if input.device != mat2.device or out.device != input.device:
        raise RuntimeError("mm: all tensors must be on the same device")
    if _dtype_to_str(input.dtype) != _dtype_to_str(mat2.dtype):
        raise RuntimeError("mm: input dtypes must be the same")
    if _dtype_to_str(out.dtype) != _dtype_to_str(input.dtype):
        raise RuntimeError("mm: out dtype must match the inputs")
    if not jt.flags.no_grad and any(v.requires_grad for v in (input, mat2, out)):
        raise RuntimeError("mm(): functions with out=... arguments don't support automatic differentiation")
    target_shape = (int(input.shape[0]), int(mat2.shape[1]))
    if tuple(int(s) for s in out.shape) != target_shape:
        base_fn = getattr(out, "_storage_view_base_object", None)
        root = base_fn() if callable(base_fn) else None
        is_view = (root is not None and root is not out) or bool(
            getattr(out, "_has_view_provenance", lambda: False)()
        )
        if int(out.numel()) == 0 and not is_view:
            out.resize_(target_shape)
        else:
            # Resizing the storage of arbitrary Tensor aliases is not implemented.
            # Never silently replace/resize a destination view or broadcast a result.
            raise RuntimeError("mm: out must have the shape of the result (resizing is not supported)")
    # copy_ updates the destination's shared storage and returns the identical
    # holder, including views such as a row slice of a larger output tensor.
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        result = jt.matmul(input, mat2)
    return out.copy_(result)


def _mm_with_out_dtype(input, mat2, out_dtype, out):
    from . import jt
    from ...types import _dtype_to_str, dtype

    if not isinstance(out_dtype, dtype):
        raise TypeError("mm: out_dtype must be a torch.dtype")
    if input.device != mat2.device or (out is not None and out.device != input.device):
        raise RuntimeError("mm: all tensors must be on the same device")
    if input.device.type != "cuda":
        raise NotImplementedError("mm with out_dtype requires CUDA")
    if input.ndim != 2 or mat2.ndim != 2 or input.shape[1] != mat2.shape[0]:
        raise RuntimeError("mm: inputs must be compatible matrices")

    source = _dtype_to_str(input.dtype)
    target = _dtype_to_str(out_dtype)
    if source != _dtype_to_str(mat2.dtype):
        raise RuntimeError("mm: input dtypes must be the same")
    if target != source and (target != "float32" or source not in ("float16", "bfloat16")):
        raise RuntimeError("mm: out_dtype must match the inputs or widen half inputs to float32")
    if out is not None:
        if _dtype_to_str(out.dtype) != target:
            raise RuntimeError("mm: out_dtype must match the provided out tensor")
        if tuple(out.shape) != (input.shape[0], mat2.shape[1]):
            raise RuntimeError("mm: out must have the shape of the result")

    def multiply(left, right):
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            if target != source:
                left = left.cast(target)
                right = right.cast(target)
            return jt.matmul(left, right)

    if not jt.flags.no_grad and (input.requires_grad or mat2.requires_grad):
        from ...autograd import Function

        class ForwardOnly(Function):
            @staticmethod
            def forward(ctx, left, right):
                return multiply(left, right)

            @staticmethod
            def backward(ctx, grad_output):
                raise RuntimeError("derivative for mm with out_dtype is not implemented")

        result = ForwardOnly.apply(input, mat2)
    else:
        result = multiply(input, mat2)
    if out is not None:
        return out.copy_(result)
    return result


def mm(input, mat2, dtype_or_out=None, *, out=None, out_dtype=None):
    """Multiply two matrices, with an optional CUDA output dtype."""
    from . import jt, _mm_impl

    if isinstance(dtype_or_out, jt.Var):
        if out is not None:
            raise TypeError("mm got multiple values for out")
        out = dtype_or_out
    elif dtype_or_out is not None:
        if out_dtype is not None:
            raise TypeError("mm got multiple values for out_dtype")
        out_dtype = dtype_or_out
    if out_dtype is None:
        return _mm_impl(input, mat2, out=out)
    return _mm_with_out_dtype(input, mat2, out_dtype, out)


def kron(a, b):
    """Compute the Kronecker product through broadcasted Jittor views."""
    from . import jt
    if isinstance(a, jt.Var) and isinstance(b, jt.Var) and a.ndim == 2 and b.ndim == 2:
        from jittor._runtime.dispatch import backend_op
        res = backend_op("linalg_pair")(a, b, 0, 1)
        if res is not None:
            return res
    nd = max(a.ndim, b.ndim)
    a2 = a.reshape((1,) * (nd - a.ndim) + tuple(a.shape))
    b2 = b.reshape((1,) * (nd - b.ndim) + tuple(b.shape))
    aex, bex, fin = [], [], []
    for i in range(nd):
        aex += [int(a2.shape[i]), 1]
        bex += [1, int(b2.shape[i])]
        fin.append(int(a2.shape[i]) * int(b2.shape[i]))
    return (a2.reshape(aex) * b2.reshape(bex)).reshape(fin)


def vander(x, N=None, increasing=False):
    """torch.vander: columns are powers of the 1-D ``x``, highest power first.

    Powers come from repeated multiplication, as in Torch's cumulative-product
    implementation, so integer inputs stay integer and gradients stay exact.
    """
    import jittor as jt
    if x.ndim != 1:
        raise RuntimeError("x must be a one-dimensional tensor.")
    n = int(x.shape[0]) if N is None else int(N)
    if n < 0:
        raise RuntimeError("N must be non-negative.")
    if n == 0:
        return jt.zeros((int(x.shape[0]), 0), dtype=x.dtype)
    columns = [jt.ones_like(x)]
    for _ in range(n - 1):
        columns.append(columns[-1] * x)
    if not increasing:
        columns.reverse()
    return jt.stack(columns, dim=1)


def eig(input, *, out=None):
    """torch.linalg.eig: native complex eigenvalues/vectors in the input's precision."""
    import jittor as jt
    import jittor.linalg as native_linalg
    if out is not None:
        raise NotImplementedError("torch.linalg.eig(out=...) is not supported")
    name = jt.core._checked_dtype_name(input.dtype)
    if not name.startswith("complex"):
        input = input.cast("complex128" if name == "float64" else "complex64")
    return native_linalg.eig(input)


def _real_eigenvalues(w):
    import jittor as jt
    return w.real if jt.core._checked_dtype_name(w.dtype).startswith("complex") else w


def _prepare_torch_eigh_input(input, uplo):
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    is_cplx = dtype_name(input.dtype) in ("complex64", "complex128")

    class _TorchEighInput(jt.Function):
        def execute(self, x):
            self.is_cplx = is_cplx
            if uplo == "U":
                strict_up = jt.triu(x, diagonal=1).transpose(-2, -1)
                if is_cplx:
                    strict_up = strict_up.conj()
                mat = jt.triu(x, diagonal=0) + strict_up
            else:
                mat = jt.Var.copy(x)
                if not x.is_stop_grad():
                    mat.start_grad()
            return mat

        def grad(self, dout):
            adj = dout.transpose(-2, -1)
            if self.is_cplx:
                adj = adj.conj()
            return 0.5 * (dout + adj)

    return _TorchEighInput.apply(input)


def eigvalsh(input, UPLO="L", *, out=None):
    """torch.linalg.eigvalsh: real eigenvalues, also for a complex Hermitian input."""
    import jittor.linalg as native_linalg
    if out is not None:
        raise NotImplementedError("torch.linalg.eigvalsh(out=...) is not supported")
    uplo = str(UPLO).upper()
    if uplo not in ("L", "U"):
        raise ValueError(f"torch.linalg.eigvalsh: expected UPLO to be 'L' or 'U', got {UPLO!r}")
    mat = _prepare_torch_eigh_input(input, uplo)
    w, _ = native_linalg.eigh(mat)
    return _real_eigenvalues(w)


def eigh(input, UPLO="L", *, out=None):
    """torch.linalg.eigh: (real eigenvalues, eigenvectors)."""
    import jittor.linalg as native_linalg
    uplo = str(UPLO).upper()
    if uplo not in ("L", "U"):
        raise ValueError(f"torch.linalg.eigh: expected UPLO to be 'L' or 'U', got {UPLO!r}")
    mat = _prepare_torch_eigh_input(input, uplo)
    w, v = native_linalg.eigh(mat)
    w = _real_eigenvalues(w)
    if out is not None:
        out_w, out_v = out
        if tuple(out_w.shape) != tuple(w.shape):
            out_w.resize_(w.shape)
        if tuple(out_v.shape) != tuple(v.shape):
            out_v.resize_(v.shape)
        out_w.copy_(w)
        out_v.copy_(v)
        return out_w, out_v
    return w, v


def _is_cholesky_linalg_error(exc):
    import numpy as np
    if isinstance(exc, np.linalg.LinAlgError):
        return True
    if isinstance(exc, RuntimeError):
        message = str(exc)
        return (
            "LinAlgError" in message
            or "positive definite" in message
            or "positive-definite" in message
        )
    return False


def cholesky(input, *, upper=False, out=None):
    """Torch-compatible eager cholesky with input-time value semantics."""
    import jittor as jt
    from ...tensor_state import compatibility_owner
    import jittor.linalg as native_linalg
    from jittor._core.dtypes import dtype_name

    if out is not None:
        if not isinstance(out, jt.Var):
            raise TypeError("cholesky(): argument 'out' must be Tensor")
        _check_out_autograd("linalg.cholesky", out, input)
        check_inplace = getattr(out, "_check_inplace_autograd", None)
        if callable(check_inplace):
            check_inplace()
        if not _same_device(out, input):
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least two devices, {input.device} and {out.device}!"
            )
        if _canonical_dtype_name(out.dtype) != _canonical_dtype_name(input.dtype):
            raise RuntimeError(
                f"linalg.cholesky: Expected out tensor to have dtype {input.dtype}, but got {out.dtype}"
            )

    linalg_err = compatibility_owner(jt)._C._LinAlgError
    try:
        L = native_linalg.cholesky(input)
        res = L.transpose(-2, -1) if upper else L
        if upper and dtype_name(res.dtype) in ("complex64", "complex128"):
            res = res.conj()
        # Torch's linalg API is eager. Materialize BEFORE touching `out` so a
        # factorization error never mutates `out`, and without detach() so the
        # result's autograd history remains live across later in-place writes.
        res.sync(False, False)
    except linalg_err:
        raise
    except Exception as exc:
        if _is_cholesky_linalg_error(exc):
            raise linalg_err(str(exc)) from exc
        raise

    if out is not None:
        if tuple(out.shape) != tuple(res.shape):
            out.resize_(res.shape)
        out.copy_(res)
        out.sync(False, False)
        return out
    return res


def cholesky_inverse(input, upper=False, *, out=None):
    """``torch.cholesky_inverse(input, upper=False, *, out=None)``."""
    import jittor as jt
    from jittor._core.var import device_scope_like
    n = int(input.shape[-1])
    batch_shape = tuple(input.shape[:-2])
    with device_scope_like(input):
        eye = jt.init.eye(n, dtype=input.dtype)
        if batch_shape:
            eye = eye.reshape((1,) * len(batch_shape) + (n, n)).broadcast(batch_shape + (n, n))
    res = cholesky_solve(eye, input, upper=upper)
    if out is not None:
        if tuple(out.shape) != tuple(res.shape):
            out.resize_(res.shape)
        return out.copy_(res)
    return res


def pinv(input, *, atol=None, rtol=None, hermitian=False, out=None, rcond=None):
    """``torch.linalg.pinv`` with ``atol``, ``rtol``/``rcond``, ``hermitian``, and ``out``."""
    import jittor as jt
    import numpy as np
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    if rcond is not None and rtol is not None:
        raise RuntimeError("torch.linalg.pinv: cannot specify both rcond and rtol")
    dt = dtype_name(input.dtype)
    eps = float(np.finfo(np.float64 if dt in ("float64", "complex128") else np.float32).eps)
    m, n = int(input.shape[-2]), int(input.shape[-1])
    if rtol is None:
        if rcond is not None:
            rtol = rcond
        elif atol is None:
            rtol = max(m, n) * eps
        else:
            rtol = 0.0
    atol_val = 0.0 if atol is None else atol
    with device_scope_like(input):
        is_complex = dt in ("complex64", "complex128")
        if hermitian:
            w, v = eigh(input, UPLO="L")
            abs_w = jt.abs(w)
            max_w = abs_w.max(dim=-1, keepdims=True)
            tol = atol_val + rtol * max_w
            w_inv = jt.ternary(abs_w > tol, 1.0 / jt.ternary(abs_w > tol, w, jt.ones_like(w)), jt.zeros_like(w))
            vh = v.transpose(-2, -1)
            if is_complex:
                vh = vh.conj()
                w_inv = w_inv.cast(dt)
            res = jt.matmul(v * w_inv.unsqueeze(-2), vh)
        else:
            u, s, vh = jt.linalg.svd(input, full_matrices=False)
            s_real = s.real if is_complex else s
            max_s = s_real.max(dim=-1, keepdims=True) if int(s_real.shape[-1]) > 0 else jt.zeros_like(s_real)
            tol = atol_val + rtol * max_s
            safe_s = jt.ternary(s_real > tol, s_real, jt.ones_like(s_real))
            s_inv = jt.ternary(s_real > tol, 1.0 / safe_s, jt.zeros_like(s_real))
            uh = u.transpose(-2, -1)
            v = vh.transpose(-2, -1)
            if is_complex:
                uh = uh.conj()
                v = v.conj()
                s_inv = s_inv.cast(dt)
            res = jt.matmul(v * s_inv.unsqueeze(-2), uh)
    if out is not None:
        if tuple(out.shape) != tuple(res.shape):
            out.resize_(res.shape)
        return out.copy_(res)
    return res


def pinverse(input, rcond=1e-15):
    """Legacy ``torch.pinverse(input, rcond=1e-15)``."""
    return pinv(input, rtol=rcond)


def _convert_weight_to_int4pack_for_cpu(in_tensor, inner_k_tiles=None):
    """Pack int32 weights with values in ``[0, 15]`` of shape ``(N, K)`` into uint8 ``(N, K // 2)``."""
    import jittor as jt
    import numpy as np
    from jittor._core.var import device_scope_like
    if in_tensor.ndim != 2:
        raise ValueError(f"_convert_weight_to_int4pack_for_cpu expects 2D tensor, got {in_tensor.ndim}D")
    n, k = int(in_tensor.shape[0]), int(in_tensor.shape[1])
    if k % 2 != 0:
        raise ValueError(f"_convert_weight_to_int4pack_for_cpu requires even K, got {k}")
    arr = np.asarray(in_tensor.numpy(), dtype=np.int32)
    even = (arr[:, 0::2] & 0xF).astype(np.uint8)
    odd = (arr[:, 1::2] & 0xF).astype(np.uint8)
    packed = even | (odd << 4)
    with device_scope_like(in_tensor):
        return jt.array(packed)


def _weight_int4pack_mm_for_cpu(A, B, qGroupSize, qScaleAndZeros):
    """Dequantize int4-packed weights ``B`` and compute ``A @ W.T``."""
    import jittor as jt
    import numpy as np
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    group_size = int(qGroupSize)
    packed = np.asarray(B.numpy(), dtype=np.uint8)
    n, half_k = packed.shape
    k = half_k * 2
    low = (packed & 0xF).astype(np.float32)
    high = ((packed >> 4) & 0xF).astype(np.float32)
    unpacked = np.empty((n, k), dtype=np.float32)
    unpacked[:, 0::2] = low
    unpacked[:, 1::2] = high
    num_groups = k // group_size
    sz = np.asarray(qScaleAndZeros.float32().numpy(), dtype=np.float32)
    # qScaleAndZeros has shape (K // qGroupSize, N, 2) -> transpose to (N, num_groups, 2)
    sz_t = np.transpose(sz, (1, 0, 2))
    scales = sz_t[:, :, 0:1]
    zeros = sz_t[:, :, 1:2]
    w_deq = (unpacked.reshape(n, num_groups, group_size) - 8.0) * scales + zeros
    w_deq = w_deq.reshape(n, k)
    out_dt = dtype_name(A.dtype)
    with device_scope_like(A):
        w_t = jt.array(w_deq)
        a_f32 = A.float32() if out_dt in ("bfloat16", "float16") else A
        if out_dt not in ("bfloat16", "float16"):
            w_t = w_t.cast(out_dt)
        res = jt.matmul(a_f32, w_t.transpose(0, 1))
        if dtype_name(res.dtype) != out_dt:
            res = res.cast(out_dt)
        return res


def _grouped_mm(mat_a, mat_b, offs=None, bias=None, out_dtype=None):
    """``torch._grouped_mm`` supporting 3D batched and 2D jagged ``offs`` forms."""
    import jittor as jt
    from ...types import _dtype_to_str
    target_dt = _dtype_to_str(out_dtype) if out_dtype is not None else None
    a_ndim, b_ndim = int(mat_a.ndim), int(mat_b.ndim)
    if a_ndim == 3 and b_ndim == 3 and offs is None:
        out = jt.matmul(mat_a, mat_b)
        if bias is not None:
            out = out + bias.unsqueeze(1)
    elif offs is not None:
        ends = [int(v) for v in offs.numpy().reshape(-1).tolist()]
        starts = [0] + ends[:-1]
        if a_ndim == 2 and b_ndim == 3:
            parts = []
            for g, (s, e) in enumerate(zip(starts, ends)):
                chunk = jt.matmul(mat_a[s:e], mat_b[g])
                if bias is not None:
                    chunk = chunk + bias[g]
                parts.append(chunk)
            out = jt.concat(parts, dim=0) if parts else jt.empty((0, int(mat_b.shape[-1])), dtype=mat_a.dtype)
        elif a_ndim == 3 and b_ndim == 2:
            parts = []
            for g, (s, e) in enumerate(zip(starts, ends)):
                chunk = jt.matmul(mat_a[g], mat_b[:, s:e])
                if bias is not None:
                    chunk = chunk + bias[g]
                parts.append(chunk)
            out = jt.concat(parts, dim=-1) if parts else jt.empty((int(mat_a.shape[1]), 0), dtype=mat_a.dtype)
        elif a_ndim == 2 and b_ndim == 2:
            parts = []
            for g, (s, e) in enumerate(zip(starts, ends)):
                chunk = jt.matmul(mat_a[:, s:e], mat_b[s:e, :])
                if bias is not None:
                    chunk = chunk + bias[g]
                parts.append(chunk)
            out = jt.stack(parts, dim=0) if parts else jt.empty((0, int(mat_a.shape[0]), int(mat_b.shape[1])), dtype=mat_a.dtype)
        else:
            raise ValueError(f"_grouped_mm unsupported ranks {a_ndim} and {b_ndim}")
    else:
        raise ValueError(f"_grouped_mm requires 3D inputs or offs, got {a_ndim}D and {b_ndim}D")
    if target_dt is not None:
        out = out.cast(target_dt)
    return out


def _weight_int8pack_mm(A, B, scales):
    """``torch._weight_int8pack_mm(A, B, scales)``: ``(A @ B.T) * scales``."""
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    from jittor._core.var import device_scope_like
    out_dt = dtype_name(A.dtype)
    with device_scope_like(A):
        a_f32 = A.float32()
        b_f32 = B.float32()
        s_f32 = scales.float32()
        res = jt.matmul(a_f32, b_f32.transpose(0, 1)) * s_f32.reshape((1, -1))
        if dtype_name(res.dtype) != out_dt:
            res = res.cast(out_dt)
        return res


_LUFactorResult = None
_LUFactorExResult = None


def _get_lu_factor_types():
    global _LUFactorResult, _LUFactorExResult
    if _LUFactorResult is None:
        from collections import namedtuple
        _LUFactorResult = namedtuple("lu_factor", ["LU", "pivots"])
        _LUFactorExResult = namedtuple("lu_factor_ex", ["LU", "pivots", "info"])
    return _LUFactorResult, _LUFactorExResult


def _swap_lu_rows(matrix, row, pivots):
    # Each batch has its own permutation. Reindex keeps the pivot lookup on
    # the input device and scatters gradients back through the inverse swap.
    return matrix.reindex(matrix.shape, [
        "i0", f"i1 == {row} ? @e0(i0) : (i1 == @e0(i0) ? {row} : i1)", "i2",
    ], extras=[pivots])


def lu_factor_ex(A, *, pivot=True, check_errors=False, out=None):
    """Batched Gaussian elimination with one-based LAPACK pivots."""
    from math import prod
    from . import jt
    from jittor._core.var import device_scope_like
    from ...tensor_state import compatibility_owner

    _, _ExResult = _get_lu_factor_types()
    if A.ndim < 2:
        raise RuntimeError("linalg.lu_factor_ex: expected a matrix or batch of matrices")
    if not (A.dtype.is_floating_point or A.dtype.is_complex):
        raise RuntimeError("linalg.lu_factor_ex requires floating point or complex inputs")
    if not pivot and A.device.type == "cpu":
        raise RuntimeError("linalg.lu_factor_ex: LU without pivoting is not implemented on CPU")
    batch = tuple(A.shape[:-2])
    m, n = A.shape[-2:]
    count, steps = prod(batch), min(m, n)
    torch = compatibility_owner(jt)
    with device_scope_like(A):
        mat = A.reshape((count, m, n))
        info = jt.zeros((count,), dtype="int32")
        pivots = []
        for i in range(steps if count else 0):
            if pivot:
                column = mat[:, i:, i]
                p = torch.argmax(column.abs(), dim=-1).int32().reshape((count,)) + i
                pivots.append(p + 1)
                mat = _swap_lu_rows(mat, i, p)
            diag = mat[:, i:i+1, i:i+1]
            zero = diag == 0
            info = jt.ternary((info == 0) & zero.reshape((count,)), i + 1, info)
            if i + 1 < m:
                factors = mat[:, i+1:, i:i+1] / jt.ternary(zero, jt.ones_like(diag), diag)
                pieces = []
                if i:
                    pieces.append(mat[:, i+1:, :i])
                pieces.append(factors)
                if i + 1 < n:
                    trailing = mat[:, i+1:, i+1:] - factors * mat[:, i:i+1, i+1:]
                    pieces.append(trailing)
                lower = jt.concat(pieces, dim=-1) if len(pieces) > 1 else factors
                mat = jt.concat((mat[:, :i+1], lower), dim=1)
        lu_var = mat.reshape(A.shape)
        pivot_shape = batch + (steps,)
        if not pivot:
            piv_var = (jt.arange(steps, dtype="int32") + 1).broadcast(pivot_shape)
        elif pivots:
            piv_var = jt.stack(pivots, dim=-1).reshape(pivot_shape)
        else:
            piv_var = jt.empty(pivot_shape, dtype="int32")
        info_var = info.reshape(batch)
        if check_errors and count and bool((info != 0).any().item()):
            raise RuntimeError("linalg.lu_factor_ex: U is exactly singular")
    if out is not None:
        out_lu, out_piv, out_info = out
        for dst, src in ((out_lu, lu_var), (out_piv, piv_var), (out_info, info_var)):
            if tuple(dst.shape) != tuple(src.shape):
                dst.assign(src.cast(dst.dtype))
            else:
                dst.copy_(src)
        return _ExResult(out_lu, out_piv, out_info)
    return _ExResult(lu_var, piv_var, info_var)


def lu_factor(A, *, pivot=True, out=None):
    """Batched partial-pivoting LU factorization matching ``torch.linalg.lu_factor``."""
    _Result, _ = _get_lu_factor_types()
    lu_var, piv_var, _ = lu_factor_ex(A, pivot=pivot, check_errors=True)
    if out is not None:
        out_lu, out_piv = out
        for dst, src in ((out_lu, lu_var), (out_piv, piv_var)):
            if tuple(dst.shape) != tuple(src.shape):
                dst.assign(src.cast(dst.dtype))
            else:
                dst.copy_(src)
        return _Result(out_lu, out_piv)
    return _Result(lu_var, piv_var)


def lu_solve(LU, pivots, B, *, left=True, adjoint=False, out=None):
    """Solve using the packed triangular factors and their row permutation."""
    import math
    import numpy as np
    from . import jt
    from jittor._core.var import device_scope_like

    if LU.ndim < 2 or LU.shape[-1] != LU.shape[-2] or B.ndim < 2:
        raise RuntimeError("linalg.lu_solve expects square LU factors and a matrix RHS")
    n = LU.shape[-1]
    if B.shape[-2 if left else -1] != n or tuple(pivots.shape) != tuple(LU.shape[:-1]):
        raise RuntimeError("linalg.lu_solve: incompatible RHS or pivots")
    if LU.dtype != B.dtype or LU.device != B.device or pivots.device != LU.device:
        raise RuntimeError("linalg.lu_solve: incompatible operand dtypes or devices")
    batch = tuple(np.broadcast_shapes(tuple(LU.shape[:-2]), tuple(B.shape[:-2])))
    count = math.prod(batch)
    with device_scope_like(B):
        # X A = B is A^H X^H = B^H. Handle both forms as left solves.
        rhs = B if left else B.transpose(-1, -2).conj()
        k = rhs.shape[-1]
        rhs = rhs.broadcast(batch + (n, k)).reshape((count, n, k))
        lu = LU.broadcast(batch + (n, n)).reshape((count, n, n))
        piv = pivots.broadcast(batch + (n,)).reshape((count, n)) - 1
        if n and count and k:
            if (left and not adjoint) or (not left and adjoint):
                for i in range(n):
                    rhs = _swap_lu_rows(rhs, i, piv[:, i])
                rhs = jt.linalg.solve_triangular(lu, rhs, upper=False, unitriangular=True)
                rhs = jt.linalg.solve_triangular(lu, rhs, upper=True)
            else:
                transposed = lu.transpose(-1, -2).conj()
                rhs = jt.linalg.solve_triangular(transposed, rhs, upper=False)
                rhs = jt.linalg.solve_triangular(transposed, rhs, upper=True, unitriangular=True)
                for i in reversed(range(n)):
                    rhs = _swap_lu_rows(rhs, i, piv[:, i])
        result = rhs.reshape(batch + (n, k))
        if not left:
            result = result.transpose(-1, -2).conj()
    if out is not None:
        out.assign(result)
        return out
    return result
