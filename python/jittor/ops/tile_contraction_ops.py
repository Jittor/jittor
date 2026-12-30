"""Dense and packed block contractions with FP32 accumulation."""
from jittor_core import ops as _ops

__all__ = ("tiled_matmul", "grouped_gemm")
_ACTS = {"none": 0, "relu": 1, "gelu": 2, "silu": 3}


def tiled_matmul(a, b, bias=None, residual=None, trans_a=False, trans_b=True,
                 epilogue="none"):
    """Compute act(op(a) @ op(b) + bias + residual).

    Both inputs are matrices or equally batched stacks of matrices. By
    default b stores one output channel per row. Bias has shape [N] and
    residual has the exact output shape. All floating operands share dtype.
    'residual_add' is the identity activation with a required residual.
    GELU uses the exact Gaussian CDF.
    """
    if epilogue == "residual_add":
        if residual is None:
            raise ValueError("residual_add requires a residual")
        epilogue = "none"
    if epilogue not in _ACTS:
        raise ValueError("expected none, relu, gelu, silu or residual_add")
    tensors = [a, b]
    if bias is not None:
        tensors.append(bias)
    if residual is not None:
        tensors.append(residual)
    return _ops.tile_contraction(tensors, 0, trans_a, trans_b, _ACTS[epilogue],
                                 bias is not None, residual is not None, False)[0]


def grouped_gemm(x, weights, offsets, bias=None, epilogue="none"):
    """Apply E expert matrices [E,N,K] to packed rows [T,K].

    Monotone int32/int64 offsets [E+1] span [0,T]. Adjacent equal offsets
    denote empty experts. Optional bias is [E,N]. The result [T,N] keeps
    the original token order. All floating operands share dtype.
    """
    if epilogue not in _ACTS:
        raise ValueError("expected none, relu, gelu or silu")
    tensors = [x, weights, offsets]
    if bias is not None:
        tensors.append(bias)
    return _ops.tile_contraction(tensors, 1, False, True, _ACTS[epilogue],
                                 bias is not None, False, False)[0]
