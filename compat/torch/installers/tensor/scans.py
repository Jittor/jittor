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
    import numpy as np
    from jittor._core.var import device_scope_like
    _owner = _get_owner()
    if _owner._NATIVE_CUMPROD is None:
        raise RuntimeError("torch.cumprod has no native Jittor owner here")
    d = dim if axis is None else axis
    if d < 0:
        d = d + input.ndim
    in_dt = _jittor_dtype_name(input.dtype)
    target_dt = _owner._dtype_to_str(dtype) if dtype is not None else None
    int_dtypes = ("bool", "uint8", "int8", "int16", "int32", "int64")
    # Exact integer cumprod (Torch promotes bool/narrow ints to int64 and preserves int64).
    if in_dt in int_dtypes and (target_dt is None or target_dt in int_dtypes):
        out_dt = target_dt or "int64"
        np_dt = np.int64 if out_dt == "int64" else getattr(np, out_dt)
        arr = np.asarray(input.numpy()).astype(np.int64)
        res_np = np.cumprod(arr, axis=d).astype(np_dt)
        with device_scope_like(input):
            result = _owner.jt.array(res_np).cast(out_dt)
        return _owner._assign_out(out, result) if out is not None else result
    if in_dt == "float64" and target_dt in (None, "float64"):
        result = _owner._NATIVE_CUMPROD(input, d)
        if _jittor_dtype_name(result.dtype) != "float64":
            # Native exp/log cumprod can narrow float64 -> float32; preserve float64 precision.
            arr = np.asarray(input.numpy(), dtype=np.float64)
            with device_scope_like(input):
                result = _owner.jt.array(np.cumprod(arr, axis=d))
        return _owner._assign_out(out, result) if out is not None else result
    if isinstance(input, _owner.jt.Var) and in_dt in int_dtypes:
        input = input.cast(target_dt or "float32")
    result = _owner._NATIVE_CUMPROD(input, d)
    if target_dt is not None:
        result = result.cast(target_dt)
    return _owner._assign_out(out, result) if out is not None else result
