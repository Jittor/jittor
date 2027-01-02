"""Torch tensor reductions ownership."""

from importlib import import_module as _import_module
from jittor._runtime import dispatch as _dispatch
from jittor._runtime.dispatch import backend_op

_ORIG_SELECT_KERNEL = _dispatch.select_kernel
_ORIG_DISPATCH_CONTEXT = _dispatch.dispatch_context
_ORIG_BACKEND_OF = _dispatch.dispatch_context._backend_of

_BACKEND_ARG_REDUCE = backend_op("arg_reduce")
_BACKEND_REDUCE_EXT = backend_op("reduce_ext")
_OWNER = None


def _get_owner():
    global _OWNER
    owner = _OWNER
    if owner is None:
        owner = _import_module(__package__)
        _OWNER = owner
    return owner

_CUDA_EAGER_VAR_STD_FAST = None
_CUDA_EAGER_RED_PROBED = False
_CUDA_VAR_STD_F64_FN_CLS = None


def _probe_eager_red():
    global _CUDA_EAGER_VAR_STD_FAST, _CUDA_EAGER_RED_PROBED
    import jittor as jt
    _CUDA_EAGER_VAR_STD_FAST = getattr(jt.core, "_cuda_eager_var_std_fast", None)
    _CUDA_EAGER_RED_PROBED = True


def corrcoef(x, *args, **kwargs):
    """Return a CPU NumPy correlation matrix as a Jittor tensor."""
    _owner = _get_owner()
    result = _owner.np.corrcoef(x.float32()._jt_host_numpy())
    return _owner.jt.array(_owner.np.ascontiguousarray(result))


def broadcast_shapes(*shapes):
    """Return Torch-compatible broadcasted shape metadata."""
    _owner = _get_owner()
    norm = []
    for shape in shapes:
        if isinstance(shape, (int, _owner.np.integer)) and not isinstance(shape, bool):
            s = (int(shape),)
        elif isinstance(shape, (tuple, list, _owner.jt.NanoVector)):
            s = tuple(shape)
        else:
            try:
                s = tuple(shape)
            except TypeError:
                raise RuntimeError(
                    f"Input shapes should be of type ints, a tuple of ints, or a list of ints, got {shape}"
                )
        for dim in s:
            if isinstance(dim, (int, _owner.np.integer)) and not isinstance(dim, bool) and int(dim) < 0:
                raise ValueError("Attempting to broadcast a dimension with negative length!")
        norm.append(s)
    if not norm:
        return _owner._TorchSize(())
    import builtins as _builtins
    max_len = _builtins.max(len(s) for s in norm)
    result = [1] * max_len
    for arg_idx, s in enumerate(norm):
        offset = max_len - len(s)
        for i, dim in enumerate(s):
            pos = offset + i
            if result[pos] == 1:
                result[pos] = dim
            elif dim != 1 and dim != result[pos]:
                neg_dim = pos - max_len
                raise RuntimeError(
                    f"Attempting to broadcast a dimension of length {dim} at {neg_dim}! "
                    f"Mismatching argument at index {arg_idx} had {s}; "
                    f"but expected shape should be broadcastable to {result}"
                )
    return _owner._TorchSize(tuple(int(d) for d in result))


def _value_reduce(input, dim, keepdim, keepdims, axis, out, name):
    if type(keepdim) is not bool or (keepdims is not None and type(keepdims) is not bool):
        raise TypeError("%s() keepdim must be a bool" % name)
    selected = dim if axis is None else axis
    if selected is not None:
        values = selected if isinstance(selected, (tuple, list)) else (selected,)
        for value in values:
            if isinstance(value, bool) or type(value) is not int:
                raise TypeError(
                    "%s(): argument 'dim' must be tuple of ints, not %s"
                    % (name, type(value).__name__)
                )
        if isinstance(selected, (tuple, list)):
            normalized = tuple(value % input.ndim for value in values)
            if len(set(normalized)) != len(normalized):
                raise RuntimeError("dim appears multiple times in the list of dims")
    if out is not None:
        from ..core import _check_out_autograd, _write_tensor_out
        _check_out_autograd(name, out, inputs=(input,))
    _owner = _get_owner()
    fn = _owner._NATIVE_AMAX if name == "amax" else _owner._NATIVE_AMIN
    input_name = _owner._jittor_dtype_name(input.dtype)
    if input_name.startswith("complex"):
        raise NotImplementedError(f"{name} does not support complex input")
    if out is not None and _owner._jittor_dtype_name(out.dtype) != input_name:
        raise RuntimeError("Expected the dtype for input and out to match")
    result = fn(input, selected, keepdim=keepdim, keepdims=keepdims)
    if input_name == "bool" and _owner._jittor_dtype_name(result.dtype) != "bool":
        result = result.cast("bool")
    if out is not None:
        return _write_tensor_out(out, result, name, inputs=(input,))
    return result


def amax(input, dim=None, keepdim=False, keepdims=None, axis=None, out=None):
    return _value_reduce(input, dim, keepdim, keepdims, axis, out, "amax")


def amin(input, dim=None, keepdim=False, keepdims=None, axis=None, out=None):
    return _value_reduce(input, dim, keepdim, keepdims, axis, out, "amin")

def count_nonzero(input, dim=None):
    """Count non-zero entries through the native owner."""
    _owner = _get_owner()
    return _owner._NATIVE_COUNT_NONZERO(input, dim)


def _reduce_index(result):
    """Return only the index half of a Jittor arg-reduction, as int64."""
    _owner = _get_owner()
    if isinstance(result, (tuple, list)):
        result = result[0]
    return result.int64()


def _try_fast_arg_reduce(jt, x, dim, keepdim, is_min):
    if not isinstance(x, jt.Var) or x.ndim == 0 or x.numel() == 0:
        return None
    norm_dim = dim + x.ndim if dim < 0 else dim
    if norm_dim != x.ndim - 1 or x.shape[norm_dim] <= 0:
        return None
    rows = x.numel() // x.shape[norm_dim]
    if rows < 8 and x.shape[norm_dim] > 16384:
        return None
    return _BACKEND_ARG_REDUCE(x, bool(is_min), bool(keepdim))


def _pt_cuda_f32_denom(n, corr_val):
    """Match PyTorch 2.11 CUDA FP32 denominator: max(0.0f, float32(n) - float32(corr))."""
    import math
    import struct

    def _to_f32(v):
        if math.isnan(v) or math.isinf(v):
            return v
        if v > 3.4028234663852886e38:
            return float("inf")
        if v < -3.4028234663852886e38:
            return float("-inf")
        return struct.unpack("f", struct.pack("f", v))[0]

    fd = _to_f32(_to_f32(float(n)) - _to_f32(float(corr_val)))
    return fd if fd > 0.0 else 0.0


def _cuda_var_std_f64_forward(jt, x, norm_dim, corr_val, kept, take_sqrt):
    dt = x.dtype
    if norm_dim is None:
        n = x.numel()
        flat = x if x.ndim == 1 else x.reshape(-1)
        xd = flat.float64()
        diff = xd - xd.mean()
        sq = diff.sqr().sum()
        denom = _pt_cuda_f32_denom(n, corr_val)
        var_f64 = sq / denom
        out = jt.sqrt(var_f64).cast(dt) if take_sqrt else var_f64.cast(dt)
        if kept and x.ndim > 0:
            out = out.reshape((1,) * x.ndim)
        return out, n
    n = x.shape[norm_dim]
    xd = x.float64()
    mean = jt.mean(xd, norm_dim, keepdims=True)
    diff = xd - mean
    sq = jt.sum(diff.sqr(), norm_dim, keepdims=kept)
    denom = _pt_cuda_f32_denom(n, corr_val)
    var_f64 = sq / denom
    out = jt.sqrt(var_f64).cast(dt) if take_sqrt else var_f64.cast(dt)
    if x.ndim == 1 and not kept and out.ndim != 0:
        out = out.reshape(())
    return out, n


def _get_cuda_var_std_f64_fn_cls(jt):
    global _CUDA_VAR_STD_F64_FN_CLS
    if _CUDA_VAR_STD_F64_FN_CLS is None:
        class _CudaVarStdF64Fn(jt.Function):
            """CUDA var/std with PT 2.11 forward FP32-denom and exact FP64-denom backward."""

            def __init__(self, norm_dim, corr_val, kept, take_sqrt):
                self.norm_dim = norm_dim
                self.corr_val = float(corr_val)
                self.kept = bool(kept)
                self.take_sqrt = bool(take_sqrt)

            def _run_call(self, x):
                self.saved_x_live = jt.ops.reshape(x, x.shape)
                return super()._run_call(x)

            def execute(self, x):
                out, n = _cuda_var_std_f64_forward(
                    jt, x, self.norm_dim, self.corr_val, self.kept, self.take_sqrt
                )
                self.saved_out = out
                self.saved_n = n
                return out

            def grad(self, dout):
                if dout is None:
                    return None
                x = self.saved_x_live
                n = self.saved_n
                dt = x.dtype
                norm_dim = self.norm_dim
                denom_f64 = float(n) - self.corr_val
                xd = x.float64()
                if norm_dim is None:
                    mean = xd.mean()
                    diff = xd - mean
                    dout64 = dout.float64()
                    if dout64.ndim > 0:
                        dout64 = dout64.reshape(())
                else:
                    mean = jt.mean(xd, norm_dim, keepdims=True)
                    diff = xd - mean
                    dout64 = dout.float64()
                    if not self.kept:
                        dout64 = dout64.unsqueeze(norm_dim)
                if norm_dim is None and denom_f64 <= 0.0:
                    # Match PyTorch 2.11 dim=None backward for correction >= n:
                    # var -> dout * out (+inf/-inf for x != mean, NaN for x == mean or zero var/dout=0);
                    # std -> NaN everywhere.
                    if not self.take_sqrt:
                        out_s = self.saved_out.float64()
                        if out_s.ndim > 0:
                            out_s = out_s.reshape(())
                        val = dout64 * out_s
                        if x.ndim > 0:
                            val = val.broadcast(x.shape)
                        return jt.ternary(diff == 0.0, float("nan"), val).cast(dt)
                    val = dout64 * float("nan")
                    if x.ndim > 0:
                        val = val.broadcast(x.shape)
                    return val.cast(dt)
                if not self.take_sqrt:
                    scale = float("inf") if denom_f64 == 0.0 else (2.0 / denom_f64)
                    return (dout64 * scale * diff).cast(dt)
                # Normalize std backward by the output tensor (reflecting output-dtype
                # overflow such as FP16 > 65504 -> Inf). When grad is enabled (e.g.
                # create_graph=True), re-invoke this Function so 2nd-order backward
                # differentiates 1/y via the custom denom_f64 std backward (matching PT 2.11).
                import math
                if not jt.flags.no_grad:
                    out64 = self.__class__(norm_dim, self.corr_val, self.kept, True)(x).float64()
                else:
                    out64 = self.saved_out.float64()
                if norm_dim is None:
                    if out64.ndim > 0:
                        out64 = out64.reshape(())
                elif not self.kept:
                    out64 = out64.unsqueeze(norm_dim)
                inv_denom = float("inf") if denom_f64 == 0.0 else (1.0 / denom_f64)
                zero_out = out64 == 0.0
                if math.isfinite(inv_denom):
                    # Mask both out==0 (zero-variance convention) and out==inf
                    # (1/inf == 0 with zero 2nd derivative) before dividing so
                    # create_graph=True never differentiates through singular 1/0 or 1/inf.
                    inf_out = jt.isinf(out64)
                    safe_out64 = jt.ternary(jt.logical_or(zero_out, inf_out), 1.0, out64)
                    raw = (dout64 / safe_out64) * (diff * inv_denom)
                    inf_val = (dout64 * 0.0) * (diff * inv_denom)
                    res = jt.ternary(zero_out, 0.0, jt.ternary(inf_out, inf_val, raw))
                else:
                    safe_out64 = jt.ternary(zero_out, 1.0, out64)
                    raw = (dout64 / safe_out64) * (diff * inv_denom)
                    res = jt.ternary(zero_out, 0.0, raw)
                return res.cast(dt)

        _CUDA_VAR_STD_F64_FN_CLS = _CudaVarStdF64Fn
    return _CUDA_VAR_STD_F64_FN_CLS


def _try_fast_var_std_cuda(jt, x, dim, corr_val, kept, take_sqrt):
    # Unified FP64-accumulated var/std for CUDA float32/float16/bfloat16 on
    # full reductions (dim=None/()) and explicit last-dim reductions (width <= 65536).
    # Matches PyTorch 2.11 CUDA FP32 forward denominator policy and FP64-precision
    # backward gradients (including fractional/near-width corrections), applies sqrt
    # in FP64 before narrowing to FP16/BF16/FP32, and agrees with eager Welford across
    # finished, pending, and grad-enabled paths.
    # Note: for empty tuple dim=(), Jittor intentionally computes the finite
    # mathematical full-reduction derivative (matching dim=None) rather than
    # replicating PyTorch 2.11's inf-gradient anomaly at correction=1.
    if not isinstance(x, jt.Var) or getattr(x, "_is_meta", False):
        return None
    pb = x.placement_backend
    if not (pb == 1 or (pb < 0 and jt.flags.use_cuda)):
        return None
    dt = x.dtype
    dt_name = str(dt).replace("torch.", "")
    if dt_name not in ("float32", "float16", "bfloat16"):
        return None
    numel = x.numel()
    if numel == 0:
        return None
    if dim is None:
        if numel > 65536:
            return None
        norm_dim = None
    elif isinstance(dim, int) and not isinstance(dim, bool):
        if x.ndim == 0:
            return None
        norm_dim = dim + x.ndim if dim < 0 else dim
        if norm_dim != x.ndim - 1:
            return None
        width = x.shape[norm_dim]
        if width > 65536 and width > corr_val and numel // width >= 8:
            return _BACKEND_REDUCE_EXT(x, 1 if take_sqrt else 0, float(corr_val), bool(kept))
        if width <= 0 or width > 65536:
            return None
    else:
        return None
    if jt.flags.no_grad or x.is_stop_grad():
        if x.ndim >= 1 and x.is_contiguous():
            if norm_dim is None:
                flat = x if x.ndim == 1 else x.reshape(-1)
                out = _BACKEND_REDUCE_EXT(flat, 1 if take_sqrt else 0, float(corr_val), False)
                if kept and x.ndim > 0:
                    out = out.reshape((1,) * x.ndim)
                return out
            return _BACKEND_REDUCE_EXT(x, 1 if take_sqrt else 0, float(corr_val), bool(kept))
        out, _ = _cuda_var_std_f64_forward(jt, x, norm_dim, corr_val, kept, take_sqrt)
        return out
    fn_cls = _get_cuda_var_std_f64_fn_cls(jt)
    return fn_cls(norm_dim, corr_val, kept, take_sqrt)(x)


def argmax(input, dim=None, keepdim=False, keepdims=None, axis=None):
    """Return the indices of the maxima, as Torch's ``argmax`` does."""
    _owner = _get_owner()
    input_name = _owner._jittor_dtype_name(input.dtype)
    if input_name == "bool":
        raise RuntimeError("argmax(): does not support bool input")
    if input_name.startswith("complex"):
        raise RuntimeError("argmax(): does not support complex input")
    if axis is not None:
        dim = axis
    if keepdims is not None:
        keepdim = keepdims
    if dim is None:
        flat = input.reshape(-1)
        fast = _try_fast_arg_reduce(_owner.jt, flat, 0, False, False)
        out = fast[1] if fast is not None else _owner._reduce_index(_owner._NATIVE_ARGMAX(flat, 0))
        if keepdim and input.ndim > 0:
            out = out.reshape((1,) * input.ndim)
        return out
    if input.ndim == 0:
        if int(dim) not in (0, -1):
            raise IndexError(f"Dimension out of range (expected [-1, 0], got {dim})")
        from jittor._core.var import device_scope_like
        with device_scope_like(input):
            return _owner.jt.zeros((), dtype="int64")
    if isinstance(dim, int):
        if (not isinstance(dim, bool)
                and _dispatch.select_kernel is _ORIG_SELECT_KERNEL
                and _dispatch.dispatch_context is _ORIG_DISPATCH_CONTEXT
                and _dispatch.dispatch_context._backend_of is _ORIG_BACKEND_OF):
            acl_ar = getattr(_owner.jt.core, "_acl_eager_arg_reduce", None)
            if acl_ar is not None:
                acl_res = acl_ar(input, dim, bool(keepdim), False)
                if acl_res is not None:
                    return acl_res
        fast = _try_fast_arg_reduce(_owner.jt, input, dim, keepdim, False)
        if fast is not None:
            return fast[1]
    try:
        result = _owner._NATIVE_ARGMAX(input, dim, keepdims=keepdim)
    except TypeError:
        result = _owner._NATIVE_ARGMAX(input, dim, keepdim=keepdim)
    return _owner._reduce_index(result)


def argmin(input, dim=None, keepdim=False, keepdims=None, axis=None):
    """Return the indices of the minima, as Torch's ``argmin`` does."""
    _owner = _get_owner()
    input_name = _owner._jittor_dtype_name(input.dtype)
    if input_name == "bool":
        raise RuntimeError("argmin(): does not support bool input")
    if input_name.startswith("complex"):
        raise RuntimeError("argmin(): does not support complex input")
    if axis is not None:
        dim = axis
    if keepdims is not None:
        keepdim = keepdims
    if dim is None:
        flat = input.reshape(-1)
        fast = _try_fast_arg_reduce(_owner.jt, flat, 0, False, True)
        out = fast[1] if fast is not None else _owner._reduce_index(_owner._NATIVE_ARGMIN(flat, 0))
        if keepdim and input.ndim > 0:
            out = out.reshape((1,) * input.ndim)
        return out
    if input.ndim == 0:
        if int(dim) not in (0, -1):
            raise IndexError(f"Dimension out of range (expected [-1, 0], got {dim})")
        from jittor._core.var import device_scope_like
        with device_scope_like(input):
            return _owner.jt.zeros((), dtype="int64")
    if isinstance(dim, int):
        if (not isinstance(dim, bool)
                and _dispatch.select_kernel is _ORIG_SELECT_KERNEL
                and _dispatch.dispatch_context is _ORIG_DISPATCH_CONTEXT
                and _dispatch.dispatch_context._backend_of is _ORIG_BACKEND_OF):
            acl_ar = getattr(_owner.jt.core, "_acl_eager_arg_reduce", None)
            if acl_ar is not None:
                acl_res = acl_ar(input, dim, bool(keepdim), True)
                if acl_res is not None:
                    return acl_res
        fast = _try_fast_arg_reduce(_owner.jt, input, dim, keepdim, True)
        if fast is not None:
            return fast[1]
    try:
        result = _owner._NATIVE_ARGMIN(input, dim, keepdims=keepdim)
    except TypeError:
        result = _owner._NATIVE_ARGMIN(input, dim, keepdim=keepdim)
    return _owner._reduce_index(result)


def _maxmin(which, x, *args, **kwargs):
    """Shared body of Torch's ``max``/``min``, which have three shapes."""
    _owner = _get_owner()
    input_name = _owner._jittor_dtype_name(x.dtype)
    if input_name.startswith("complex"):
        raise NotImplementedError(f"{which} does not support complex input")
    # jittor-internal callers use the `keepdims` kwarg (with an 's') and
    # expect values-only semantics; delegate straight to the native op so
    # we don't break jittor's own softmax/layernorm/etc.
    if "keepdims" in kwargs:
        native = _owner._NATIVE_MAX if which == "max" else _owner._NATIVE_MIN
        return native(x, *args, **kwargs)
    if "axis" in kwargs and "dim" not in kwargs:
        kwargs["dim"] = kwargs.pop("axis")
    dim = kwargs.get("dim", None)
    keepdim = kwargs.get("keepdim", False)
    other = kwargs.get("other", None)
    pos = list(args)
    if pos:
        if isinstance(pos[0], _owner.jt.Var):
            other = pos[0]
        else:
            dim = pos[0]
            if len(pos) > 1:
                keepdim = pos[1]
    if other is not None:
        if which == "max":
            return _owner._NATIVE_MAXIMUM(x, other)
        return _owner._NATIVE_MINIMUM(x, other)
    if dim is None:
        # native scalar reduction via the captured METHOD (0-dim scalar);
        # NOT x.max(), which now routes back into this wrapper (recursion).
        out = kwargs.get("out")
        if out is not None:
            from ..core import _check_out_autograd, _write_tensor_out
            _check_out_autograd(which, out, inputs=(x,))
        result = (_owner._NATIVE_MAX_METHOD(x) if which == "max"
                  else _owner._NATIVE_MIN_METHOD(x))
        result = result.cast("bool") if input_name == "bool" else result
        if out is not None:
            out_name = _owner._jittor_dtype_name(out.dtype)
            if (input_name.startswith("float") and not out_name.startswith("float")) or (out_name == "bool" and input_name != "bool"):
                raise RuntimeError("Expected canCast input dtype to out dtype to be true")
            return _write_tensor_out(out, result, which, inputs=(x,))
        return result
    rt_cls = _owner._MaxReturn if which == "max" else _owner._MinReturn
    out_rt_cls = _owner._MaxOutReturn if which == "max" else _owner._MinOutReturn
    out = kwargs.get("out")
    if out is not None:
        from ..core import _check_out_tuple_autograd
        _check_out_tuple_autograd(which, out, inputs=(x,), expected_len=2)
    if x.ndim == 0:
        if int(dim) not in (0, -1):
            raise IndexError(f"Dimension out of range (expected [-1, 0], got {dim})")
        from jittor._core.var import device_scope_like
        with device_scope_like(x):
            idx = _owner.jt.zeros((), dtype="int64")
        val = x.clone()
    elif getattr(_owner.jt.compiler, "has_acl", 0):
        index_of = _owner.argmax if which == "max" else _owner.argmin
        idx = index_of(x, dim=dim, keepdim=keepdim).int64()
        native = _owner._NATIVE_MAX if which == "max" else _owner._NATIVE_MIN
        val = native(x, dim, keepdims=keepdim)
    else:
        fast = _try_fast_arg_reduce(_owner.jt, x, dim, keepdim, which == "min") if isinstance(dim, int) else None
        if fast is not None:
            val, idx = fast[0], fast[1]
        else:
            native_arg = _owner._NATIVE_ARGMAX if which == "max" else _owner._NATIVE_ARGMIN
            try:
                res = native_arg(x, dim, keepdims=keepdim)
            except TypeError:
                res = native_arg(x, dim, keepdim=keepdim)
            if isinstance(res, (tuple, list)) and len(res) == 2:
                idx, val = res[0].int64(), res[1]
            else:
                idx = _owner._reduce_index(res)
                if keepdim:
                    val = _owner._NATIVE_GATHER(x, dim, idx)
                elif x.ndim == 1:
                    val = x[idx]
                else:
                    val = _owner._NATIVE_GATHER(x, dim, idx.unsqueeze(dim)).squeeze(dim)
    if out is not None:
        from .ordering import _write_ordering_out
        return _write_ordering_out(out, val, idx, out_rt_cls, which, inputs=(x,))
    return rt_cls((val, idx))


def max(input, *args, **kwargs):
    """Return Torch's ``max``: a scalar, a ``(values, indices)`` pair, or a
    pairwise maximum, depending on how it was called."""
    _owner = _get_owner()
    return _owner._maxmin("max", input, *args, **kwargs)


def min(input, *args, **kwargs):
    """Return Torch's ``min``, in the same three shapes as ``max``."""
    _owner = _get_owner()
    return _owner._maxmin("min", input, *args, **kwargs)


class _ConflictingVarianceOptions(TypeError, RuntimeError):
    """Torch overload errors are TypeError. Older shim callers catch RuntimeError."""


def _variance_args(dim=None, unbiased=None, keepdim=False, *, keepdims=None,
                   correction=None, axis=None):
    if unbiased is not None:
        if correction is not None:
            raise _ConflictingVarianceOptions("cannot specify both 'unbiased' and 'correction'")
        if not isinstance(unbiased, bool):
            raise TypeError("unbiased must be a bool")
        correction = int(unbiased)
    if isinstance(correction, (str, bytes)):
        raise TypeError("correction must be a number")
    if not isinstance(keepdim, bool):
        raise TypeError("keepdim must be a bool")
    return (axis if axis is not None else dim,
            1.0 if correction is None else float(correction),
            keepdim or bool(keepdims))


def _variance(input, take_sqrt, args, kwargs):
    from jittor._core.var import _std_sqrt
    from jittor._runtime.dispatch import try_dispatch
    from ..numerical.reductions import _reduction_dims
    _owner = _get_owner()
    jt = _owner.jt

    # var(x, False) selects the no-dimension overload. A keyword dim=False
    # is still an invalid dimension, as is a bool inside an axis tuple.
    if len(args) == 1 and isinstance(args[0], bool):
        dim, correction, kept = _variance_args(None, args[0], **kwargs)
    else:
        dim, correction, kept = _variance_args(*args, **kwargs)
    if not isinstance(input, jt.Var):
        raise TypeError("var and std expect a Tensor")
    is_complex = input.dtype.is_complex()
    if not is_complex and not input.dtype.is_float():
        raise RuntimeError("std and var only support floating point and complex dtypes")

    # Variance treats an empty list as all axes. A scalar also accepts the
    # logical axis 0 or -1, but the native reduction must see no physical axes.
    dims = _reduction_dims(input.ndim, dim) if dim is not None else ()
    if not input.ndim or not dims:
        dims = None
    if not is_complex and input.ndim:
        axis = dims[0] if dims and len(dims) == 1 else dims
        if axis is None or isinstance(axis, int):
            # Probe only after parsing the overload and validating its axes.
            # Both routes use CUDA's correction and rounding policy.
            if not _CUDA_EAGER_RED_PROBED:
                _probe_eager_red()
            if _CUDA_EAGER_VAR_STD_FAST is not None:
                fast = _CUDA_EAGER_VAR_STD_FAST(input, axis, correction, kept, take_sqrt)
                if fast is not None:
                    return fast
            fast = _try_fast_var_std_cuda(jt, input, axis, correction, kept, take_sqrt)
            if fast is not None:
                return fast
        if isinstance(axis, int):
            from jittor.backends.cuda.kernels.math import pointwise_cuda  # noqa: F401
            fast = try_dispatch("math.var_std_lastdim", input, axis, correction, kept, take_sqrt)
            if fast is not None:
                return fast
        fast = try_dispatch("math.var_std", input, axis, correction, kept, take_sqrt)
        if fast is not None:
            return fast
    variance = _owner._NATIVE_VAR_METHOD(input, dims=dims, keepdims=kept, correction=correction)
    return _std_sqrt(variance) if take_sqrt else variance


def var(input, *args, **kwargs):
    """Compute variance with a default correction of one."""
    return _variance(input, False, args, kwargs)


def std(input, *args, **kwargs):
    """Compute standard deviation with zero derivative at zero variance."""
    return _variance(input, True, args, kwargs)
