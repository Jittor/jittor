"""Bounded optional rocSOLVER forward kernels; analytic AD stays in jt.linalg."""
import numpy as np
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._core.var import device_scope_like
from jittor._runtime.backend_libraries import get_library, get_library_ops


_INT_MAX = (1 << 31) - 1


def _ordinary_rocm(x):
    return (isinstance(x, jt.Var)
            and not getattr(x, '_jittor_torch_force_cpu', False)
            and int(x.placement_backend) in (-1, 3))


def _chunk(x, rhs):
    if (not _ordinary_rocm(x) or x.ndim < 2 or dtype_name(x.dtype) != 'float32'
            or jt.flags.amp_reg or jt.core.graph_capture_active()):
        return 0
    m, n = x.shape[-2:]
    if not (m > 0 and n > 0 and m*n <= _INT_MAX):
        return 0
    batch = x.numel() // (m*n)
    if not 0 < batch <= _INT_MAX:
        return 0
    module = get_library('hipblas')
    query = getattr(module, 'rocsolver_batch_chunk', None)
    if query is None:
        return 0
    backend, device = jt.core.dispatch_context([x])
    if backend != 'rocm' or device < 0:
        return 0
    with device_scope_like(x, prefer_reference=True):
        return query(device,m,n,rhs,batch)


def supports_svd(x):
    return bool(_chunk(x, 0))


def supports_solve(a, b):
    if not (_ordinary_rocm(a) and _ordinary_rocm(b) and a.ndim >= 2
            and dtype_name(b.dtype) == 'float32' and a.shape[-2] == a.shape[-1]
            and b.ndim == a.ndim and a.shape[:-1] == b.shape[:-1]
            and 0 < b.shape[-1] and a.shape[-1]*b.shape[-1] <= _INT_MAX):
        return False
    context = jt.core.dispatch_context([a])
    if context[0] != 'rocm' or context[1] < 0 or context != jt.core.dispatch_context([b]):
        return False
    return bool(_chunk(a, b.shape[-1])) and bool(_chunk(b, 0))


def supports_inv(a):
    return (isinstance(a, jt.Var) and a.ndim >= 2 and a.shape[-2] == a.shape[-1]
            and 0 < a.shape[-1] and a.shape[-1]*a.shape[-1] <= _INT_MAX
            and bool(_chunk(a, a.shape[-1])))


def svd(x):
    # LAPACK and rocSOLVER do not produce the same classification on NaN/Inf.
    # Preserve the existing exceptional-input owner rather than publishing
    # apparently converged vectors for such an input. Only the predicate and
    # the SDK's batch-sized status are read back, never the factorization.
    if not jt.isfinite(x).all().item():
        return None
    u, s, vh, info = get_library_ops('hipblas').rocsolver_svd(x.contiguous())
    status = info.numpy()
    if np.any(status < 0):
        raise RuntimeError('rocSOLVER SVD reported an invalid argument')
    if np.any(status > 0):
        raise np.linalg.LinAlgError('SVD did not converge')
    return u, s, vh


def solve(a, b):
    if not (jt.isfinite(a).all() & jt.isfinite(b).all()).item():
        return None
    at, bt = a.transpose(-2, -1).contiguous(), b.transpose(-2, -1).contiguous()
    xt, info = get_library_ops('hipblas').rocsolver_solve(at, bt)
    status = info.numpy()
    if np.any(status < 0):
        raise RuntimeError('rocSOLVER solve reported an invalid argument')
    if np.any(status > 0):
        raise np.linalg.LinAlgError('Singular matrix')
    return xt.transpose(-2, -1).contiguous()


def inv(a):
    if not jt.isfinite(a).all().item():
        return None
    n = int(a.shape[-1])
    with device_scope_like(a, prefer_reference=True):
        eye = jt.init.eye(n, dtype='float32')
        if a.ndim > 2:
            eye = eye.broadcast(tuple(a.shape))
        return solve(a, eye)
