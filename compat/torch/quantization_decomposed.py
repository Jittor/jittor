"""Decomposed affine/symmetric quantization operators (``torch.ops.quantized_decomposed``)."""
from __future__ import annotations

import jittor as jt

from .fidelity import Fidelity, register_api_bindings
from .quantization import (
    _decomposed_dtype_bounds,
    _determine_qparams,
    _torch_ns,
    _validate_qmin_qmax,
    per_tensor_affine,
    per_tensor_symmetric,
)


def _quant_min_max_bounds_check(quant_min: int, quant_max: int, dtype) -> None:
    bounds = _decomposed_dtype_bounds(_torch_ns())
    if dtype not in bounds:
        raise ValueError("Unsupported dtype: %s" % (dtype,))
    lo, hi = bounds[dtype]
    if quant_min < lo:
        raise AssertionError(
            "quant_min out of bound for dtype, quant_min_lower_bound: %s quant_min: %s"
            % (lo, quant_min)
        )
    if quant_max > hi:
        raise AssertionError(
            "quant_max out of bound for dtype, quant_max_upper_bound: %s quant_max: %s"
            % (hi, quant_max)
        )


def _permute_to_axis_zero(x, axis: int):
    ndim = x.dim()
    if axis >= ndim:
        raise AssertionError("Expecting axis to be < %d" % (ndim,))
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise AssertionError("Expecting axis to be in [0, %d), got %d" % (ndim, axis))
    order = list(range(ndim))
    order[axis], order[0] = 0, axis
    return x.permute(tuple(order)), order


def _assert_one_element_qparams(scale, zero_point) -> None:
    if zero_point.numel() != 1:
        raise AssertionError(
            "Expecting zero_point tensor to be one element, but received : %d" % (zero_point.numel(),)
        )
    if scale.numel() != 1:
        raise AssertionError(
            "Expecting scale tensor to be one element, but received : %d" % (scale.numel(),)
        )


def quantize_per_tensor(input, scale, zero_point, quant_min, quant_max, dtype):
    torch = _torch_ns()
    if input.dtype in (torch.float16, torch.bfloat16):
        input = input.to(torch.float32)
    if input.dtype != torch.float32:
        raise AssertionError("Expecting input to have dtype torch.float32, but got dtype: %s" % (input.dtype,))
    _quant_min_max_bounds_check(quant_min, quant_max, dtype)
    if isinstance(scale, jt.Var):
        scale = float(scale.item())
    if isinstance(zero_point, jt.Var):
        zero_point = int(zero_point.item())
    inv_scale = 1.0 / scale
    return torch.clamp(torch.round(input * inv_scale) + zero_point, quant_min, quant_max).to(dtype)


def quantize_per_tensor_tensor(input, scale, zero_point, quant_min, quant_max, dtype):
    _assert_one_element_qparams(scale, zero_point)
    return quantize_per_tensor(input, scale.item(), zero_point.item(), quant_min, quant_max, dtype)


def quantize_per_tensor_tensor2(input, scale, zero_point, quant_min, quant_max, dtype):
    _assert_one_element_qparams(scale, zero_point)
    return quantize_per_tensor(
        input, scale.item(), zero_point.item(), quant_min.item(), quant_max.item(), dtype
    )


def dequantize_per_tensor(input, scale, zero_point, quant_min, quant_max, dtype, *, out_dtype=None):
    torch = _torch_ns()
    if input.dtype != dtype:
        raise AssertionError("Expecting input to have dtype: %s, but got %s" % (dtype, input.dtype))
    if out_dtype is None:
        out_dtype = torch.float32
    if dtype not in _decomposed_dtype_bounds(torch):
        raise ValueError("Unsupported dtype in dequantize_per_tensor: %s" % (dtype,))
    if isinstance(scale, jt.Var):
        scale = float(scale.item())
    if isinstance(zero_point, jt.Var):
        zero_point = int(zero_point.item())
    return (input.to(out_dtype) - zero_point) * scale


def dequantize_per_tensor_tensor(input, scale, zero_point, quant_min, quant_max, dtype, *, out_dtype=None):
    _assert_one_element_qparams(scale, zero_point)
    return dequantize_per_tensor(
        input, scale.item(), zero_point.item(), quant_min, quant_max, dtype, out_dtype=out_dtype
    )


def dequantize_per_tensor_tensor2(input, scale, zero_point, quant_min, quant_max, dtype, *, out_dtype=None):
    _assert_one_element_qparams(scale, zero_point)
    return dequantize_per_tensor(
        input,
        scale.item(),
        zero_point.item(),
        quant_min.item(),
        quant_max.item(),
        dtype,
        out_dtype=out_dtype,
    )


def _reshape_channel_param(param, new_shape, device):
    target_elems = int(new_shape[0])
    if int(param.numel()) != target_elems:
        raise RuntimeError("shape '%s' is invalid for input of size %d" % (new_shape, int(param.numel())))
    return param.to(device=device).reshape(new_shape)


def _check_channel_broadcast(x_channels: int, param_channels: int) -> None:
    if param_channels != 1 and param_channels != x_channels:
        raise RuntimeError(
            "The size of tensor a (%d) must match the size of tensor b (%d) at non-singleton dimension 0"
            % (x_channels, param_channels)
        )


def quantize_per_channel(input, scales, zero_points, axis, quant_min, quant_max, dtype):
    torch = _torch_ns()
    if input.dtype in (torch.float16, torch.bfloat16):
        input = input.to(torch.float32)
    if input.dtype != torch.float32:
        raise AssertionError("Expecting input to have dtype torch.float32, but got dtype: %s" % (input.dtype,))
    _quant_min_max_bounds_check(quant_min, quant_max, dtype)
    x, permute_back = _permute_to_axis_zero(input, int(axis))
    new_shape = [1] * x.dim()
    new_shape[0] = int(scales.shape[0])
    scales_v = _reshape_channel_param(scales, new_shape, x.device)
    zp_v = _reshape_channel_param(zero_points, new_shape, x.device)
    _check_channel_broadcast(int(x.shape[0]), new_shape[0])
    res = torch.clamp(torch.round(x * (1.0 / scales_v)) + zp_v, quant_min, quant_max)
    return res.permute(tuple(permute_back)).to(dtype)


def dequantize_per_channel(input, scales, zero_points, axis, quant_min, quant_max, dtype, *, out_dtype=None):
    torch = _torch_ns()
    if input.dtype != dtype:
        raise AssertionError("Expecting input to have dtype: %s, but got dtype: %s" % (dtype, input.dtype))
    if out_dtype is None:
        out_dtype = torch.float32
    _quant_min_max_bounds_check(quant_min, quant_max, dtype)
    x, permute_back = _permute_to_axis_zero(input, int(axis))
    new_shape = [1] * x.dim()
    new_shape[0] = int(scales.shape[0])
    scales_v = _reshape_channel_param(scales, new_shape, x.device)
    if zero_points is not None:
        zp_v = _reshape_channel_param(zero_points, new_shape, x.device)
        _check_channel_broadcast(int(x.shape[0]), new_shape[0])
        res = (x - zp_v) * scales_v
    else:
        _check_channel_broadcast(int(x.shape[0]), new_shape[0])
        res = x * scales_v
    return res.to(out_dtype).permute(tuple(permute_back))


def quantize_per_channel_group(input, scales, zero_points, quant_min, quant_max, dtype, group_size=128):
    torch = _torch_ns()
    if group_size <= 1:
        raise AssertionError("group_size must be > 1")
    if group_size > input.shape[-1] and scales.shape[-1] == 1:
        group_size = input.shape[-1]
    if input.shape[-1] % group_size != 0:
        raise AssertionError("input.shape[-1] must be divisible by group_size")
    if input.dim() != 2:
        raise AssertionError("input must be 2-dimensional")
    to_quant = input.reshape(-1, group_size)
    if int(torch.isnan(to_quant).sum().item()) != 0:
        raise AssertionError("to_quant must not contain NaNs")
    scales_v = scales.to(device=input.device).reshape(-1, 1)
    zp_v = zero_points.to(device=input.device).reshape(-1, 1)
    return (
        torch.clamp(torch.round(to_quant * (1.0 / scales_v) + zp_v), quant_min, quant_max)
        .to(dtype)
        .reshape(input.shape)
    )


def dequantize_per_channel_group(
    w_int8, scales, zero_points, quant_min, quant_max, dtype, group_size=128, output_dtype=None
):
    torch = _torch_ns()
    if output_dtype is None:
        output_dtype = torch.float32
    if group_size <= 1:
        raise AssertionError("group_size must be > 1")
    if group_size > w_int8.shape[-1] and scales.shape[-1] == 1:
        group_size = w_int8.shape[-1]
    if w_int8.shape[-1] % group_size != 0:
        raise AssertionError("w_int8.shape[-1] must be divisible by group_size")
    if w_int8.dim() != 2:
        raise AssertionError("w_int8 must be 2-dimensional")
    w_grouped = w_int8.reshape(-1, group_size)
    scales_v = scales.to(device=w_int8.device).reshape(-1, 1)
    if zero_points is not None:
        zp_v = zero_points.to(device=w_int8.device).reshape(-1, 1)
    else:
        zp_v = torch.zeros((), dtype=torch.int32, device=w_int8.device)
    w_dq = (w_grouped - zp_v) * scales_v
    return w_dq.reshape(w_int8.shape).to(output_dtype)


_QUANT_GROUP_SCHEMA = (
    "quantize_per_channel_group(Tensor input, Tensor scales, Tensor zero_points, int quant_min, "
    "int quant_max, ScalarType dtype, int group_size) -> Tensor"
)
_DEQUANT_GROUP_SCHEMA = (
    "dequantize_per_channel_group(Tensor input, Tensor scales, Tensor? zero_points, int quant_min, "
    "int quant_max, ScalarType dtype, int group_size, ScalarType output_dtype) -> Tensor"
)


def _bind_required_op_args(op_name: str, decl: str, param_names: tuple[str, ...], args, kwargs):
    if len(args) > len(param_names):
        raise RuntimeError(
            "quantized_decomposed::%s() expected at most %d argument(s) but found %d positional argument(s). "
            "Declaration: quantized_decomposed::%s" % (op_name, len(param_names), len(args), decl)
        )
    bound = {}
    for idx, val in enumerate(args):
        bound[param_names[idx]] = val
    for k, v in kwargs.items():
        if k not in param_names:
            raise RuntimeError(
                "quantized_decomposed::%s() got an unexpected keyword argument '%s'. "
                "Declaration: quantized_decomposed::%s" % (op_name, k, decl)
            )
        if k in bound:
            raise RuntimeError(
                "quantized_decomposed::%s() Argument %s specified both as positional and keyword argument. "
                "Declaration: quantized_decomposed::%s" % (op_name, k, decl)
            )
        bound[k] = v
    for p in param_names:
        if p not in bound:
            raise RuntimeError(
                "quantized_decomposed::%s() is missing value for argument '%s'. "
                "Declaration: quantized_decomposed::%s" % (op_name, p, decl)
            )
    return tuple(bound[p] for p in param_names)


def _op_quantize_per_channel_group(*args, **kwargs):
    vals = _bind_required_op_args(
        "quantize_per_channel_group",
        _QUANT_GROUP_SCHEMA,
        ("input", "scales", "zero_points", "quant_min", "quant_max", "dtype", "group_size"),
        args,
        kwargs,
    )
    return quantize_per_channel_group(*vals)


def _op_dequantize_per_channel_group(*args, **kwargs):
    vals = _bind_required_op_args(
        "dequantize_per_channel_group",
        _DEQUANT_GROUP_SCHEMA,
        ("input", "scales", "zero_points", "quant_min", "quant_max", "dtype", "group_size", "output_dtype"),
        args,
        kwargs,
    )
    return dequantize_per_channel_group(*vals)


def choose_qparams_tensor(input, qmin, qmax, eps, dtype):
    torch = _torch_ns()
    if input.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise AssertionError("Expecting input to have dtype torch.float32/16/b16, but got dtype: %s" % (input.dtype,))
    bounds = _decomposed_dtype_bounds(torch)
    if dtype not in bounds:
        raise AssertionError("Expecting target dtype to be one of %s, but got: %s" % (bounds.keys(), dtype))
    _validate_qmin_qmax(int(qmin), int(qmax))
    min_val, max_val = torch.aminmax(input)
    return _determine_qparams(
        min_val,
        max_val,
        int(qmin),
        int(qmax),
        dtype,
        float(eps),
        has_customized_qrange=False,
        qscheme_val=per_tensor_affine,
        output_float64=True,
    )


def choose_qparams_symmetric_tensor(input, qmin, qmax, eps, dtype):
    torch = _torch_ns()
    if input.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise AssertionError("Expecting input to have dtype torch.float32/16/b16, but got dtype: %s" % (input.dtype,))
    bounds = _decomposed_dtype_bounds(torch)
    if dtype not in bounds:
        raise AssertionError("Expecting target dtype to be one of %s, but got: %s" % (bounds.keys(), dtype))
    _validate_qmin_qmax(int(qmin), int(qmax))
    min_val, max_val = torch.aminmax(input)
    return _determine_qparams(
        min_val,
        max_val,
        int(qmin),
        int(qmax),
        dtype,
        float(eps),
        has_customized_qrange=False,
        qscheme_val=per_tensor_symmetric,
        output_float64=True,
    )


def choose_qparams_per_token_asymmetric(input, dtype):
    torch = _torch_ns()
    qmin, qmax = -128, 127
    min_val = torch.amin(input, dim=-1, keepdim=True)
    max_val = torch.amax(input, dim=-1, keepdim=True)
    min_val_neg = torch.minimum(min_val, torch.zeros_like(min_val))
    max_val_pos = torch.maximum(max_val, torch.zeros_like(max_val))
    eps = float(torch.finfo(torch.float32).eps)
    scale = (max_val_pos - min_val_neg) / float(qmax - qmin)
    scale = torch.clamp(scale, min=eps)
    descaled_min = min_val_neg / scale
    descaled_max = max_val_pos / scale
    zero_point_from_min_error = qmin + descaled_min
    zero_point_from_max_error = qmax + descaled_max
    zero_point = torch.where(
        zero_point_from_min_error + zero_point_from_max_error > 0,
        qmin - descaled_min,
        qmax - descaled_max,
    )
    zero_point = torch.round(torch.clamp(zero_point, qmin, qmax))
    return scale.to(torch.float64), zero_point.to(torch.int64)


_QUANTIZED_DECOMPOSED_OPS = (
    ("quantize_per_tensor", quantize_per_tensor),
    ("quantize_per_tensor.tensor", quantize_per_tensor_tensor),
    ("quantize_per_tensor.tensor2", quantize_per_tensor_tensor2),
    ("dequantize_per_tensor", dequantize_per_tensor),
    ("dequantize_per_tensor.tensor", dequantize_per_tensor_tensor),
    ("dequantize_per_tensor.tensor2", dequantize_per_tensor_tensor2),
    ("quantize_per_channel", quantize_per_channel),
    ("dequantize_per_channel", dequantize_per_channel),
    ("quantize_per_channel_group", _op_quantize_per_channel_group),
    ("dequantize_per_channel_group", _op_dequantize_per_channel_group),
    ("choose_qparams", choose_qparams_tensor),
    ("choose_qparams.tensor", choose_qparams_tensor),
    ("choose_qparams_symmetric", choose_qparams_symmetric_tensor),
    ("choose_qparams_symmetric.tensor", choose_qparams_symmetric_tensor),
    ("choose_qparams_per_token_asymmetric", choose_qparams_per_token_asymmetric),
)

_DECOMPOSED_FUNCTIONS = (
    ("quantize_per_tensor", quantize_per_tensor),
    ("quantize_per_tensor_tensor", quantize_per_tensor_tensor),
    ("quantize_per_tensor_tensor2", quantize_per_tensor_tensor2),
    ("dequantize_per_tensor", dequantize_per_tensor),
    ("dequantize_per_tensor_tensor", dequantize_per_tensor_tensor),
    ("dequantize_per_tensor_tensor2", dequantize_per_tensor_tensor2),
    ("quantize_per_channel", quantize_per_channel),
    ("dequantize_per_channel", dequantize_per_channel),
    ("quantize_per_channel_group", quantize_per_channel_group),
    ("dequantize_per_channel_group", dequantize_per_channel_group),
    ("choose_qparams_tensor", choose_qparams_tensor),
    ("choose_qparams_symmetric_tensor", choose_qparams_symmetric_tensor),
    ("choose_qparams_per_token_asymmetric", choose_qparams_per_token_asymmetric),
)


def install_quantized_decomposed(g, decomposed_mod=None):
    """Register ``torch.ops.quantized_decomposed.*`` and populate ``torch.ao.quantization.fx._decomposed``."""
    ops = getattr(g, "ops", None)
    if ops is not None and hasattr(ops, "get_or_create"):
        for op_name, impl in _QUANTIZED_DECOMPOSED_OPS:
            reg = ops.get_or_create("quantized_decomposed", op_name)
            reg.register_impl("CompositeExplicitAutograd", impl, allow_override=True)
    if decomposed_mod is not None:
        lib_cls = getattr(getattr(g, "library", None), "Library", None)
        decomposed_mod.quantized_decomposed_lib = (
            lib_cls("quantized_decomposed", "FRAGMENT") if lib_cls is not None else None
        )
        for fn_name, fn in _DECOMPOSED_FUNCTIONS:
            setattr(decomposed_mod, fn_name, fn)
        register_api_bindings(
            decomposed_mod,
            "torch.ao.quantization.fx._decomposed",
            tuple(fn_name for fn_name, _ in _DECOMPOSED_FUNCTIONS),
            Fidelity.APPROXIMATE,
            "Decomposed affine quantization ops executed over native Jittor tensor arithmetic.",
        )
