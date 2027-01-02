"""Torch tensor scans ownership."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import flags as _jt_flags
from jittor._core.var import device_scope_like
from jittor._runtime.dispatch import backend_op as _backend_op
from jittor.ops.scan import _no_custom_cuda_scan, _record_unified_cumprod
from jittor_core import Var as _JT_VAR
from .reductions import _get_owner

_BACKEND_SCAN = _backend_op("scan")
_MISSING_DIM = object()


def _assign_out(out, value, op_name=None, inputs=()):
    """Assign through the native view owner, including retained output views."""
    if op_name is not None:
        from ..core import _write_tensor_out
        return _write_tensor_out(out, value, op_name, inputs=inputs)
    out.assign(value)
    return out


def _ensure_contiguous(value):
    if isinstance(value, _JT_VAR) and not value._storage_is_contiguous():
        return value.contiguous()
    return value


def _scan_dtype(name, input, dtype, out):
    """Resolve the public dtype before casting the input or writing out."""
    if dtype is not None:
        from .shape_api import _reduction_dtype
        target = _reduction_dtype(name, dtype)
        if out is not None and target != _jittor_dtype_name(out.dtype):
            raise RuntimeError(f"{name}: dtype must match the out tensor dtype")
    elif out is not None:
        target = _jittor_dtype_name(out.dtype)
    else:
        # Boolean inputs count in int64 by default, including on ACL.
        source = _jittor_dtype_name(input.dtype)
        return "int64" if source == "bool" or source.startswith(("int", "uint")) else None

    # Scalar and empty scans return before dispatching a scan kernel.
    # For nonempty tensors reject explicit/out-implied bool on CPU and NPU
    # (CANN aclnnCumsum does not safely accept ACL_BOOL).
    if target == "bool" and input.ndim and input.numel():
        raise NotImplementedError(
            f"{name} is not implemented for Bool on {input.device.type.upper()}"
        )
    return target


def _cumulative(native, input, dim, dtype, out, name="cumsum"):
    _owner = _get_owner()
    if out is not None:
        from ..core import _check_out_autograd
        _check_out_autograd(name, out, inputs=(input,))
    if isinstance(input, _owner.jt.Var):
        target = _scan_dtype(name, input, dtype, out)
        if target is not None:
            input = input.cast(target)
    result = native(input, dim)
    if out is not None:
        return _owner._assign_out(out, result, name, (input,))
    return _ensure_contiguous(result)


def cumsum(input, dim=_MISSING_DIM, dtype=None, out=None, axis=None, **kwargs):
    """Return a cumulative sum along ``dim`` with Torch's dtype promotion."""
    if dim is _MISSING_DIM and axis is None:
        raise TypeError("cumsum() received an invalid combination of arguments - dim is required")
    d = dim if axis is None else axis
    if (dtype is None and out is None and type(d) is int
            and isinstance(input, _JT_VAR)
            and (_jt_flags.no_grad or input.is_stop_grad())):
        ndim = input.ndim
        if ndim > 0 and -ndim <= d < ndim and input.numel() > 0:
            if _jittor_dtype_name(input.dtype) in ("float32", "float16", "bfloat16"):
                actual_dim = d if d >= 0 else d + ndim
                if _no_custom_cuda_scan("tensor.cumsum", input, actual_dim):
                    res = _BACKEND_SCAN(input, actual_dim, False)
                    if res is not None:
                        return res
    _owner = _get_owner()
    return _owner._cumulative(_owner._NATIVE_CUMSUM, input, d, dtype, out)


def cumprod(input, dim=_MISSING_DIM, dtype=None, out=None, axis=None, **kwargs):
    """Return a cumulative product along ``dim`` with Torch's dtype promotion."""
    if dim is _MISSING_DIM and axis is None:
        raise TypeError("cumprod() received an invalid combination of arguments - dim is required")
    dim = dim if axis is None else axis
    if (dtype is None and out is None and type(dim) is int
            and isinstance(input, _JT_VAR)
            and (_jt_flags.no_grad or input.is_stop_grad())):
        ndim = input.ndim
        if ndim > 0 and -ndim <= dim < ndim and input.numel() > 0:
            if _jittor_dtype_name(input.dtype) in ("float32", "float16", "bfloat16"):
                actual_dim = dim if dim >= 0 else dim + ndim
                if _no_custom_cuda_scan("tensor.cumprod", input, actual_dim):
                    res = _BACKEND_SCAN(input, actual_dim, True)
                    if res is not None:
                        if not res.is_finished:
                            _record_unified_cumprod(res, input, actual_dim)
                        return res
    owner = _get_owner()
    if out is not None:
        from ..core import _check_out_autograd
        _check_out_autograd("cumprod", out, inputs=(input,))
    if not -max(input.ndim, 1) <= dim < max(input.ndim, 1):
        raise IndexError("cumprod dimension out of range")
    target_name = _scan_dtype("cumprod", input, dtype, out)
    if target_name is None:
        result = input
    elif (target_name in ("int8", "uint8", "int16", "uint16", "int32", "uint32")
          and isinstance(input, _JT_VAR)
          and _jittor_dtype_name(input.dtype) in ("float16", "bfloat16", "float32", "float64")):
        # An out-of-range float-to-narrow-integer C++ cast has undefined
        # behavior. Round toward zero in int64 before narrowing.
        result = input.cast("int64").cast(target_name)
    else:
        result = input.cast(target_name)
    with device_scope_like(input):
        if result.ndim == 0 or result.numel() == 0:
            result = result.clone()
        else:
            result = owner._NATIVE_CUMPROD(result, dim)
    return owner._assign_out(out, result, "cumprod", (input,)) if out is not None else _ensure_contiguous(result)
