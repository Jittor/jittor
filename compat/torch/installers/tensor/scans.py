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
    input_name = _jittor_dtype_name(input.dtype)
    if target is None and (input_name == "bool" or input_name.startswith(("int", "uint"))):
        target = "int64"
    target_name = owner._dtype_to_str(target) if target is not None else None
    result = input if target is None else input.cast(target_name)
    name = _jittor_dtype_name(result.dtype)
    with device_scope_like(input):
        if result.ndim == 0 or result.numel() == 0:
            result = result.clone()
        else:
            from jittor._runtime.dispatch import select_kernel
            actual_dim = dim % result.ndim
            kernel = select_kernel("tensor.cumprod", result, actual_dim)
            # Consolidate ready FP32/FP16/BF16 (and pending FP16/BF16) cumprod onto the single
            # unified scan.py -> _CUDA_EAGER_SCAN / FastScanOp path unless a custom override
            # is registered; pending FP32 stays eligible for cat_exclusive_cumprod fusion.
            # Compare against the stock CUDA function by object identity (without eagerly
            # importing CUDA modules on non-CUDA backends) so functools.wraps overrides win.
            is_stock_cuda_cumprod = False
            if (kernel is not None
                    and getattr(kernel, "__name__", None) == "_cumprod_cuda_fast"
                    and getattr(kernel, "__module__", "") == "jittor.backends.cuda.kernels.misc.tensor_ops"):
                _cuda_mod = _import_module("jittor.backends.cuda.kernels.misc.tensor_ops")
                _stock_fn = getattr(_cuda_mod, "_cumprod_cuda_fast", None)
                is_stock_cuda_cumprod = (_stock_fn is not None and kernel is _stock_fn)
            # Stock _cumprod_cuda_fast runs sequential per-fiber products for contiguous widths
            # > 256 (avoiding intermediate overflow or 0*inf=NaN in parallel prefix scans).
            # Keep that sequential path for inner == 1 and dim_size > 256.
            dim_size = int(result.shape[actual_dim])
            inner = 1
            for _s in result.shape[actual_dim + 1:]:
                inner *= int(_s)
            preserve_sequential_cumprod = (inner == 1 and dim_size > 256)
            use_unified_scan = (
                name in ("float32", "float16", "bfloat16")
                and ((result.is_finished and owner.jt.flags.no_grad) or name != "float32")
                and (kernel is None or is_stock_cuda_cumprod)
                and not (is_stock_cuda_cumprod and preserve_sequential_cumprod)
            )
            if kernel is not None and not use_unified_scan:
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
                    return owner._assign_out(out, dispatched) if out is not None else dispatched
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
                    result = owner.jt.concat((prefix, earlier * tail), dim=actual_dim)
                    stride *= 2
            else:
                result = owner._NATIVE_CUMPROD(result, dim)
    return owner._assign_out(out, result) if out is not None else result
