"""Torch tensor scans using the installer's original sum and product functions."""
from importlib import import_module

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from .reductions import _reduction_dtype

_owner = import_module(__package__)


def _assign_out(out, value):
    """Assign through the native view owner, including retained output views."""
    out.assign(value)
    return out


def cumsum(input, dim=-1, dtype=None, out=None, axis=None, **kwargs):
    """Return a cumulative sum along dim with Torch's dtype promotion."""
    # Promote before dispatch. On ACL this also keeps boolean position masks
    # out of the unsupported native aclnnCumsum path.
    if isinstance(input, jt.Var):
        target = _reduction_dtype("cumsum", input, dtype, out)
        if target is not None:
            input = input.cast(target)
    result = _owner._NATIVE_CUMSUM(input, dim if axis is None else axis)
    return _assign_out(out, result) if out is not None else result


def cumprod(input, dim=-1, dtype=None, out=None, axis=None, **kwargs):
    """Return a cumulative product along ``dim`` with Torch's dtype promotion."""
    from jittor._core.var import device_scope_like
    dim = dim if axis is None else axis
    if not -max(input.ndim, 1) <= dim < max(input.ndim, 1):
        raise IndexError("cumprod dimension out of range")
    target_name = _reduction_dtype("cumprod", input, dtype, out)
    input_name = _jittor_dtype_name(input.dtype)
    result = input if target_name is None else input.cast(target_name)
    name = _jittor_dtype_name(result.dtype)
    with device_scope_like(input):
        if result.ndim == 0 or result.numel() == 0:
            result = result.clone()
        else:
            from jittor._runtime.dispatch import select_kernel
            actual_dim = dim % result.ndim
            kernel = select_kernel("tensor.cumprod", result, actual_dim)
            if kernel is not None:
                # An out-of-range float-to-narrow-integer C++ cast has undefined
                # behavior. Round toward zero in a wide integer before narrowing;
                # this also preserves the modular values of explicit uint8/int8
                # products on GPUs whose fused conversion mishandles overflow.
                candidate = result
                if (target_name in ("int8", "uint8", "int16", "uint16", "int32", "uint32")
                        and input_name in ("float16", "bfloat16", "float32", "float64")):
                    candidate = input.cast("int64").cast(target_name)
                dispatched = kernel(candidate, actual_dim)
                if dispatched is not None:
                    return _assign_out(out, dispatched) if out is not None else dispatched
            if name == "float64" or name.startswith(("int", "uint")):
                # Inclusive doubling scan keeps integer products exact, including
                # wraparound, and keeps double products in the autograd graph.
                width = int(result.shape[actual_dim])
                if width == 1:
                    # The loop would return the input itself, even under no_grad.
                    result = result.clone()
                stride = 1
                while stride < width:
                    prefix = result.narrow(actual_dim, 0, stride)
                    tail = result.narrow(actual_dim, stride, width - stride)
                    earlier = result.narrow(actual_dim, 0, width - stride)
                    result = jt.concat((prefix, earlier * tail), dim=actual_dim)
                    stride *= 2
            else:
                result = _owner._NATIVE_CUMPROD(result, dim)
    return _assign_out(out, result) if out is not None else result
