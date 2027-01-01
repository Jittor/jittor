"""Torch tensor scans ownership."""
from importlib import import_module as _import_module
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import flags as _jt_flags
from jittor._runtime.dispatch import backend_op as _backend_op
from jittor.ops.scan import _scan_cuda_uses_unified
from jittor_core import Var as _JT_VAR
from .reductions import _get_owner

_BACKEND_SCAN = _backend_op("scan")
_MISSING_DIM = object()


def _assign_out(out, value):
    """Assign through the native view owner, including retained output views."""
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


def _cumulative(native, input, dim, dtype, out):
    _owner = _get_owner()
    if isinstance(input, _owner.jt.Var):
        target = _scan_dtype("cumsum", input, dtype, out)
        if target is not None:
            input = input.cast(target)
    result = native(input, dim)
    if out is not None:
        return _owner._assign_out(out, result)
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
                if _scan_cuda_uses_unified("tensor.cumsum", "_cumsum_cuda_fast", input, actual_dim):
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
            in_name = _jittor_dtype_name(input.dtype)
            if in_name in ("float32", "float16", "bfloat16"):
                actual_dim = dim if dim >= 0 else dim + ndim
                if not _scan_cuda_uses_unified("tensor.cumprod", "_cumprod_cuda_fast", input, actual_dim):
                    actual_dim = -1
            else:
                actual_dim = -1
            if actual_dim >= 0:
                need_legacy = False
                if in_name == "float32" and not input.is_finished:
                    dim_size = int(input.shape[actual_dim])
                    if dim_size <= 4096:
                        if dim_size > 256:
                            need_legacy = True
                        elif actual_dim != ndim - 1:
                            inner = 1
                            for _s in input.shape[actual_dim + 1:]:
                                inner *= int(_s)
                            need_legacy = inner > 1
                if not need_legacy:
                    res = _BACKEND_SCAN(input, actual_dim, True)
                    if res is not None:
                        return res
    from jittor._core.var import device_scope_like
    owner = _get_owner()
    if not -max(input.ndim, 1) <= dim < max(input.ndim, 1):
        raise IndexError("cumprod dimension out of range")
    target_name = _scan_dtype("cumprod", input, dtype, out)
    result = input if target_name is None else input.cast(target_name)
    name = _jittor_dtype_name(result.dtype)
    with device_scope_like(input):
        if result.ndim == 0 or result.numel() == 0:
            result = result.clone()
        else:
            from jittor._runtime.dispatch import select_kernel
            actual_dim = dim % result.ndim
            # Consolidate ready FP32 and all FP16/BF16 cumprod onto the single unified
            # scan.py -> backend_op("scan") path unless a custom override is registered;
            # pending FP32 stays eligible for cat_exclusive_cumprod fusion.
            # Both warp and block CUDA scan kernels now use an exact sequential fallback
            # on zero/subnormal/overflow tiles, so all widths route through one path.
            kernel = select_kernel("tensor.cumprod", result, actual_dim)
            is_stock_cuda_cumprod = False
            if (kernel is not None
                    and getattr(kernel, "__name__", None) == "_cumprod_cuda_fast"
                    and getattr(kernel, "__module__", "") == "jittor.backends.cuda.kernels.misc.tensor_ops"):
                _cuda_mod = _import_module("jittor.backends.cuda.kernels.misc.tensor_ops")
                _stock_fn = getattr(_cuda_mod, "_cumprod_cuda_fast", None)
                is_stock_cuda_cumprod = (_stock_fn is not None and kernel is _stock_fn)
            _dim_size = int(result.shape[actual_dim])
            _inner = 1
            for _s in result.shape[actual_dim + 1:]:
                _inner *= int(_s)
            _fp32_needs_legacy_fusion = (
                name == "float32"
                and not (result.is_finished and (owner.jt.flags.no_grad or result.is_stop_grad()))
                and (_inner > 1 or _dim_size > 256)
                and _dim_size <= 4096
            )
            use_unified_scan = (
                name in ("float32", "float16", "bfloat16")
                and (not _fp32_needs_legacy_fusion)
                and (kernel is None or is_stock_cuda_cumprod)
            )
            if kernel is not None and not use_unified_scan:
                # An out-of-range float-to-narrow-integer C++ cast has undefined
                # behavior. Round toward zero in a wide integer before narrowing;
                # this also preserves the modular values of explicit uint8/int8
                # products on GPUs whose fused conversion mishandles overflow.
                candidate = result
                if (target_name in ("int8", "uint8", "int16", "uint16", "int32", "uint32")
                        and _jittor_dtype_name(input.dtype) in ("float16", "bfloat16", "float32", "float64")):
                    candidate = input.cast("int64").cast(target_name)
                dispatched = kernel(candidate, actual_dim)
                if dispatched is not None:
                    return owner._assign_out(out, dispatched) if out is not None else _ensure_contiguous(dispatched)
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
    return owner._assign_out(out, result) if out is not None else _ensure_contiguous(result)
