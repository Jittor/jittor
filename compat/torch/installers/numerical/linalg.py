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
    from jittor.linalg._helpers import _conj_T

    from . import (
        jt,
    )
    u, s, vh = jt.linalg.svd(x, full_matrices=not bool(some))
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
    sign, logabsdet = slogdet(input)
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
    """torch.linalg.cholesky_ex: return ``(L, info)`` with optional error suppression."""
    import jittor as jt
    import jittor.linalg as native_linalg
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    _CholeskyEx = _get_cholesky_ex_result()
    target = compatibility_owner(jt)
    batch_shape = tuple(input.shape[:-2])
    with tensor_frontend(target.Var, like=input):
        try:
            factor = native_linalg.cholesky(input)
            if upper:
                factor = factor.transpose(-2, -1)
            info = jt.zeros(batch_shape, dtype="int32")
        except (RuntimeError, ValueError):
            if check_errors:
                raise
            factor = jt.full_like(input, float("nan"))
            info = jt.ones(batch_shape, dtype="int32")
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


def dot(input, tensor, *, out=None):
    """torch.dot: 1-D inner product returning a 0-D scalar tensor."""
    global _CUDA_EAGER_DOT, _DOT_BOUND
    from . import jt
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


def inner(input, other, *, out=None):
    """torch.inner: sum product over the last dimension of both inputs."""
    from . import jt
    if input.ndim == 0 or other.ndim == 0:
        result = _run_in_frontend(lambda a, b: a * b, input, other)
    else:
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
    if out is not None:
        out.copy_(result)
        return out
    return result


def cross(input, other, *, dim=-1, out=None):
    """torch.linalg.cross: 3-element vector cross product along ``dim``."""
    from . import jt
    result = _run_in_frontend(jt.cross, input, other, dim=dim)
    if out is not None:
        out.copy_(result)
        return out
    return result


def neg(input, *, out=None):
    """torch.neg: alias for torch.negative with optional ``out=``."""
    from . import jt
    result = _run_in_frontend(jt.negative, input)
    if out is not None:
        out.copy_(result)
        return out
    return result


def bitwise_left_shift(input, other, *, out=None):
    """torch.bitwise_left_shift backed by native ``jt.left_shift``."""
    from . import jt
    result = _run_in_frontend(jt.left_shift, input, other)
    if out is not None:
        out.copy_(result)
        return out
    return result


def bitwise_right_shift(input, other, *, out=None):
    """torch.bitwise_right_shift backed by native ``jt.right_shift``."""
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
        if fweights is not None:
            fw = fweights if isinstance(fweights, jt.Var) else target.as_tensor(fweights, device=x.device)
            if fw.ndim > 1 or int(fw.numel()) != n:
                raise RuntimeError("cov(): expected fweights to be 1D with length equal to input.size(-1)")
            fw = fw.reshape(1, n).cast(work_dtype)
            w = fw
        if aweights is not None:
            aw = aweights if isinstance(aweights, jt.Var) else target.as_tensor(aweights, device=x.device)
            if aw.ndim > 1 or int(aw.numel()) != n:
                raise RuntimeError("cov(): expected aweights to be 1D with length equal to input.size(-1)")
            aw = aw.reshape(1, n).cast(work_dtype)
            w = aw if w is None else (w * aw)

        corr = int(correction)
        if w is None:
            avg = jt.mean(x, dim=1, keepdims=True)
            xc = x - avg
            fact = float(max(n - corr, 0))
            cov_mat = jt.matmul(xc, xc.transpose(1, 0)) / fact
        else:
            w_sum = jt.sum(w)
            avg = jt.sum(x * w, dim=1, keepdims=True) / w_sum
            xc = x - avg
            if aw is None:
                fact = jt.maximum(w_sum - corr, 0.0)
            else:
                fact = jt.maximum(w_sum - corr * jt.sum(w * aw) / w_sum, 0.0)
            cov_mat = jt.matmul(xc * w, xc.transpose(1, 0)) / fact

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
    """``torch.linalg.lstsq``: SVD-based minimum-norm least-squares solver."""
    import numpy as np
    from . import jt
    from jittor._core.dtypes import dtype_name
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if A.ndim < 2:
        raise RuntimeError(f"linalg.lstsq: A must have at least 2 dimensions, got {A.ndim}")
    target = compatibility_owner(jt)
    m, n = int(A.shape[-2]), int(A.shape[-1])
    k = min(m, n)
    b_is_1d = B.ndim == A.ndim - 1
    work_b = B.unsqueeze(-1) if b_is_1d else B
    dt_name = dtype_name(A.dtype)
    eps = float(np.finfo(np.float64 if dt_name in ("float64", "complex128") else np.float32).eps)
    cutoff_scale = float(max(m, n)) * eps if rcond is None else float(rcond)
    if cutoff_scale < 0:
        cutoff_scale = eps

    with tensor_frontend(target.Var, like=A):
        u, s, vh = jt.linalg.svd(A)
        # s has shape (*batch, k); compute rank and reciprocal singular values
        s_max = jt.max(s, dim=-1, keepdims=True)
        tol = s_max * cutoff_scale
        valid = s > tol
        rank = jt.sum(valid.cast("int64"), dim=-1)
        if A.ndim == 2:
            rank = rank.reshape(())
        s_inv = jt.where(valid, 1.0 / jt.where(valid, s, jt.ones_like(s)), jt.zeros_like(s))
        u_h = u.conj().transpose(-2, -1) if dt_name.startswith("complex") else u.transpose(-2, -1)
        v = vh.conj().transpose(-2, -1) if dt_name.startswith("complex") else vh.transpose(-2, -1)
        # solution = V @ diag(s_inv) @ U^H @ B
        uh_b = jt.matmul(u_h, work_b)
        scaled = s_inv.unsqueeze(-1) * uh_b
        sol = jt.matmul(v, scaled)

        # Compute residuals for overdetermined full-rank systems (m > n), matching PyTorch
        batch_shape = tuple(A.shape[:-2])
        if m > n:
            diff = work_b - jt.matmul(A, sol)
            sq = (diff.abs() ** 2) if dt_name.startswith("complex") else (diff * diff)
            res = jt.sum(sq, dim=-2)
            if b_is_1d:
                res = res.squeeze(-1)
        else:
            res = jt.empty((0,), dtype=A.dtype)
        if b_is_1d:
            sol = sol.squeeze(-1)
        return _LstsqResult(sol, res, rank, s)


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
    size = int(input.shape[-1])
    return input.unsqueeze(-1) * jt.init.eye(size)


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
    result = jt.matmul(mat1, mat2)
    if alpha != 1:
        result = result * alpha
    if beta == 0:
        return result
    return beta * input + result


def addmm(input, mat1, mat2, *, beta=1, alpha=1):
    """Compute ``beta * input + alpha * (mat1 @ mat2)``."""
    from . import (
        _addmm_impl,
    )
    return _addmm_impl(input, mat1, mat2, beta=beta, alpha=alpha)


def _mm_impl(input, mat2, out=None):
    # Keep the existing compatibility boundary: ``out`` is accepted for API
    # shape compatibility but is not populated by this approximate fallback.
    from . import (
        jt,
    )
    return jt.matmul(input, mat2)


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


def eigvalsh(input, UPLO="L", *, out=None):
    """torch.linalg.eigvalsh: real eigenvalues, also for a complex Hermitian input."""
    import jittor.linalg as native_linalg
    if out is not None:
        raise NotImplementedError("torch.linalg.eigvalsh(out=...) is not supported")
    return _real_eigenvalues(native_linalg.eigvalsh(input, UPLO))


def eigh(input, UPLO="L", *, out=None):
    """torch.linalg.eigh: (real eigenvalues, eigenvectors)."""
    import jittor.linalg as native_linalg
    if out is not None:
        raise NotImplementedError("torch.linalg.eigh(out=...) is not supported")
    if UPLO != "L":
        raise NotImplementedError("torch.linalg.eigh supports UPLO='L' only")
    w, v = native_linalg.eigh(input)
    return _real_eigenvalues(w), v
