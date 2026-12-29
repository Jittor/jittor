"""ACL native linear algebra forward kernels (QR, reduced SVD)."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from ._code import acl_emit, acl_program

_QR_PROGRAM = None
_SVD_PROGRAM = None


def _qr_program():
    global _QR_PROGRAM
    if _QR_PROGRAM is None:
        _QR_PROGRAM = acl_program("Qr", 1, 2, attr_code='op.jt_name="linalg_qr";')
    return _QR_PROGRAM


def _svd_program():
    global _SVD_PROGRAM
    if _SVD_PROGRAM is None:
        _SVD_PROGRAM = acl_program("Svd", 1, 3, attr_code='op.jt_name="linalg_svd";')
    return _SVD_PROGRAM


def qr_acl_forward(x):
    m, n = int(x.shape[-2]), int(x.shape[-1])
    k = min(m, n)
    batch = [int(d) for d in x.shape[:-2]]
    q, r = acl_emit(
        _qr_program(),
        [x],
        [x.dtype, x.dtype],
        [batch + [m, k], batch + [k, n]],
    )
    return q, r


def svd_reduced_acl_forward(x):
    m, n = int(x.shape[-2]), int(x.shape[-1])
    k = min(m, n)
    batch = [int(d) for d in x.shape[:-2]]
    u, s, v = acl_emit(
        _svd_program(),
        [x],
        [x.dtype, x.dtype, x.dtype],
        [batch + [m, k], batch + [k], batch + [n, k]],
    )
    ndim = len(v.shape)
    perm = tuple(range(ndim - 2)) + (ndim - 1, ndim - 2)
    vh = v.transpose(perm)
    if _jittor_dtype_name(x.dtype) == "complex64":
        vh = vh.conj()
    return u, s, vh
