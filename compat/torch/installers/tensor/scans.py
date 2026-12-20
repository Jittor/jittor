"""Torch tensor scans ownership."""
from importlib import import_module as _import_module
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

_OWNER = None


def _get_owner():
    global _OWNER
    owner = _OWNER
    if owner is None:
        owner = _import_module(__package__)
        _OWNER = owner
    return owner


def _assign_out(out, value):
    """Assign through the native view owner, including retained output views."""
    out.assign(value)
    return out


def _cumulative(native, input, dim, dtype, out):
    # ACL's aclnnCumsum SEGFAULTs on bool input (transformers builds position_ids
    # via mask.cumsum(-1)); Torch promotes bool/uint8 to int64 anyway, so casting
    # first matches Torch and dodges the crash.
    _owner = _get_owner()
    if dtype is not None and out is not None:
        if _owner._dtype_to_str(dtype) != _jittor_dtype_name(out.dtype):
            raise RuntimeError("cumsum: dtype must match the out tensor dtype")
    if isinstance(input, _owner.jt.Var):
        target_dtype = dtype if dtype is not None else (out.dtype if out is not None else None)
        if target_dtype is None and _jittor_dtype_name(input.dtype) in (
                "bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32"):
            target_dtype = "int64"
        if target_dtype is not None:
            input = input.cast(_owner._dtype_to_str(target_dtype))
    result = native(input, dim)
    if out is not None:
        return _owner._assign_out(out, result)
    return result


def cumsum(input, dim=-1, dtype=None, out=None, axis=None, **kwargs):
    """Return a cumulative sum along ``dim`` with Torch's dtype promotion."""
    _owner = _get_owner()
    return _owner._cumulative(
        _owner._NATIVE_CUMSUM, input, dim if axis is None else axis, dtype, out)


def cumprod(input, dim=-1, dtype=None, out=None, axis=None, **kwargs):
    """Return a cumulative product along ``dim`` with Torch's dtype promotion."""
    from jittor._core.var import device_scope_like
    owner = _get_owner()
    dim = dim if axis is None else axis
    if not -max(input.ndim, 1) <= dim < max(input.ndim, 1):
        raise IndexError("cumprod dimension out of range")
    target = dtype if dtype is not None else (out.dtype if out is not None else None)
    if dtype is not None and out is not None and dtype != out.dtype:
        raise RuntimeError("cumprod: dtype must match the out tensor dtype")
    name = _jittor_dtype_name(input.dtype)
    if target is None and (name == "bool" or name.startswith(("int", "uint"))):
        target = "int64"
    result = input if target is None else input.cast(owner._dtype_to_str(target))
    name = _jittor_dtype_name(result.dtype)
    with device_scope_like(input):
        if result.ndim == 0 or result.numel() == 0:
            result = result.clone()
        elif name == "float64" or name.startswith(("int", "uint")):
            # Inclusive doubling scan keeps integer products exact, including
            # wraparound, and keeps double products in the autograd graph.
            dim %= result.ndim
            width = int(result.shape[dim])
            if width == 1:
                # The loop would return the input itself, even under no_grad.
                result = result.clone()
            stride = 1
            while stride < width:
                prefix = result.narrow(dim, 0, stride)
                tail = result.narrow(dim, stride, width - stride)
                earlier = result.narrow(dim, 0, width - stride)
                result = owner.jt.concat((prefix, earlier * tail), dim=dim)
                stride *= 2
        else:
            result = owner._NATIVE_CUMPROD(result, dim)
    return owner._assign_out(out, result) if out is not None else result
