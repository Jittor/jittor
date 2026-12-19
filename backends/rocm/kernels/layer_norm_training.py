"""HIP LayerNorm training, including widened residual LayerNorm under AMP."""

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad

from .rms_norm_training import _RowTraining, _affine_contract, _residual_contract, _row_contract


def supports_training(x, normalized_shape, weight, bias, eps):
    if (not _row_contract(x, eps) or tuple(normalized_shape) != (x.shape[-1],)
            or not _output_requires_grad(x, weight, bias)):
        return False
    dtypes = dtype_name(x.dtype), 'float32'
    return ((weight is None or type(weight) in (int, float) and weight == 1
             or _affine_contract(x, weight, dtypes))
            and (bias is None or type(bias) in (int, float) and bias == 0
                 or _affine_contract(x, bias, dtypes)))


def _pending_add(x):
    if (getattr(x, '_backward_hooks', None) or not jt.core._can_replace_pending_var_training(x)
            or x._producer_op() != 'binary.add'):
        return None
    operands = x._inputs()
    if len(operands) != 2 or not all(_residual_contract(x, v) for v in operands):
        return None
    return operands


def _fuse_add(x, weight, bias, eps, output_dtype):
    operands = _pending_add(x)
    if operands is not None:
        a, b = operands
        y, total = _RowTraining(float(eps), centered=True, output_dtype=output_dtype)(a, weight, bias, b)
        if jt.core._replace_pending_var_training(x, total):
            return y
    return None


def training(x, normalized_shape, weight, bias, eps):
    weight = weight if isinstance(weight, jt.Var) else None
    bias = bias if isinstance(bias, jt.Var) else None
    result = _fuse_add(x, weight, bias, eps, None)
    if result is not None:
        return result
    return _RowTraining(float(eps), centered=True)(x, weight, bias, None)


def supports_amp_training(x, normalized_shape, weight, bias, eps):
    return (supports_training(x, normalized_shape, weight, bias, eps)
            and dtype_name(x.dtype) in ('float16', 'bfloat16')
            and isinstance(weight, jt.Var) and isinstance(bias, jt.Var)
            and dtype_name(weight.dtype) == dtype_name(bias.dtype) == 'float32'
            and _pending_add(x) is not None)


def amp_training(x, normalized_shape, weight, bias, eps):
    return _fuse_add(x, weight, bias, eps, 'float32')
