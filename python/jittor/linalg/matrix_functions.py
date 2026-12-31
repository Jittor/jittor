"""Matrix functions: exponential and eigenvalues-only queries."""
import math

# exp(A) = (exp(A / 2^s))^(2^s). After scaling the 1-norm to at most 1/2, the
# Taylor series truncated after degree 18 leaves a remainder below
# 0.5^19 / 19! ~ 2e-23 relative to the leading term: under float64 epsilon.
_TAYLOR_DEGREE = 18
_SCALED_NORM = 0.5


def matrix_exp(x):
    r"""Matrix exponential of a square matrix or a batch of them (``(..., n, n)``).

    Differentiable: built from matmul, scaling and additions only, so gradients
    (including complex Wirtinger gradients) flow through the native autograd.
    The scaling exponent is chosen from the largest 1-norm in the batch and is
    a constant of the graph.
    """
    import jittor as jt
    if x.ndim < 2 or x.shape[-1] != x.shape[-2]:
        raise RuntimeError("matrix_exp: expected a tensor of shape (..., n, n), got %s" % (tuple(x.shape),))
    dtype = jt.core._checked_dtype_name(x.dtype)
    if dtype not in ("float16", "bfloat16", "float32", "float64", "complex64", "complex128"):
        raise RuntimeError("matrix_exp: expected a floating point or complex tensor")
    n = x.shape[-1]
    if x.numel() == 0:
        return x.clone()
    if n == 1:
        return jt.exp(x)
    with jt.no_grad():
        norm = float(x.detach().abs().sum(dim=-2).max().item())
    # Isolate extreme batch members: scaling the whole batch by their
    # exponent would round ordinary matrices to the identity.
    precision = 53 if dtype in ("float64", "complex128") else 24
    if x.ndim > 2 and (not math.isfinite(norm) or norm >= 2.0 ** precision):
        matrices = x.reshape((-1, n, n))
        return jt.stack([matrix_exp(matrices[i]) for i in range(matrices.shape[0])]).reshape(x.shape)
    if not math.isfinite(norm):
        return x * float("nan")
    # frexp avoids overflowing norm / 0.5. Keep each power of two normal
    # even when the full scale or its reciprocal is unrepresentable.
    mantissa, exponent = math.frexp(norm)
    squarings = max(0, exponent + int(mantissa > _SCALED_NORM))
    scaled = x
    for start in range(0, squarings, 60):
        scaled = scaled * (2.0 ** -min(60, squarings - start))
    # A constant: the result must require grad only when ``x`` does.
    eye = jt.init.eye(n).cast(x.dtype).stop_grad()
    if x.ndim > 2:
        eye = eye.broadcast(x.shape)
    result = eye
    term = eye
    for k in range(1, _TAYLOR_DEGREE + 1):
        term = jt.matmul(term, scaled) / k
        result = result + term
    for _ in range(squarings):
        result = jt.matmul(result, result)
    return result


def eigvals(x):
    """Eigenvalues of a square matrix (or batch) as a native complex Var.

    A real input is cast to the native complex dtype of its precision first
    (float64 -> complex128): :func:`eig` would otherwise wrap it in a legacy
    complex64 ``ComplexNumber``. Reuse eig's differentiable backward so the
    eigenvectors in V^{-H} diag(gw) V^H stay connected for higher derivatives.
    """
    import jittor as jt
    from ..nn import ComplexNumber
    from .decompositions import eig
    from ._helpers import _is_native_complex
    if not isinstance(x, ComplexNumber) and not _is_native_complex(x):
        x = x.cast("complex128" if jt.core._checked_dtype_name(x.dtype) == "float64" else "complex64")
    return eig(x)[0]
