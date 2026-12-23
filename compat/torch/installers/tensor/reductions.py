"""Torch tensor reductions using the installer's captured native callables."""
from importlib import import_module

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from ...types import _dtype_to_str, dtype

# Hold the parent module, not a copy of its attributes. The installer binds
# native operations during import, before the Torch API replaces them.
_owner = import_module(__package__)

_CUDA_EAGER_VAR_STD = None
_CUDA_EAGER_MINMAX = None
_CUDA_EAGER_RED_PROBED = False


def _is_scalar_dtype_alias(value):
    return value is bool or value is int or value is float or value is complex


def _reduction_dtype(name, tensor, requested, out):
    """Resolve a reduction's cast before any device call or output write."""
    target = None
    if requested is not None:
        if not isinstance(requested, dtype) and not _is_scalar_dtype_alias(requested):
            raise TypeError("%s(): argument 'dtype' must be torch.dtype" % name)
        target = "complex128" if requested is complex else _dtype_to_str(requested)

    if name == "mean":
        inferred = target if target is not None else _jittor_dtype_name(tensor.dtype)
        if not inferred.startswith(("float", "bfloat", "complex")):
            role = "Input" if target is None else "Optional"
            raise RuntimeError(
                "mean(): could not infer output dtype. %s dtype must be "
                "either a floating point or complex dtype. Got: %s" % (role, inferred)
            )

    if out is not None:
        output_type = _dtype_to_str(out.dtype)
        if target is not None and target != output_type:
            raise RuntimeError("%s(): dtype must match the dtype of out" % name)
        if name == "mean" and not output_type.startswith(("float", "bfloat", "complex")):
            raise RuntimeError("mean(): cannot cast the result to %s" % output_type)
        target = output_type
    elif target is None and name in ("prod", "cumsum", "cumprod"):
        if _jittor_dtype_name(tensor.dtype) in (
                "bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32"):
            target = "int64"
    return target


def _probe_eager_red():
    global _CUDA_EAGER_VAR_STD, _CUDA_EAGER_MINMAX, _CUDA_EAGER_RED_PROBED
    if not _CUDA_EAGER_RED_PROBED:
        import jittor as jt
        _CUDA_EAGER_VAR_STD = getattr(jt.core, "_cuda_eager_var_std", None)
        _CUDA_EAGER_MINMAX = getattr(jt.core, "_cuda_eager_minmax_dim", None)
        _CUDA_EAGER_RED_PROBED = True


def corrcoef(x, *args, **kwargs):
    """Return a CPU NumPy correlation matrix as a Jittor tensor."""
    result = _owner.np.corrcoef(x.float32().numpy())
    return _owner.jt.array(_owner.np.ascontiguousarray(result))


def broadcast_shapes(*shapes):
    """Return Torch-compatible broadcasted shape metadata."""
    norm = [
        (int(shape),) if isinstance(shape, (int, _owner.np.integer))
        else tuple(int(dim) for dim in shape)
        for shape in shapes
    ]
    return _owner._TorchSize(_owner.np.broadcast_shapes(*norm)) if norm else _owner._TorchSize(())


def amax(input, dim=None, keepdim=False, keepdims=None, axis=None):
    """Return a values-only maximum reduction through the native owner."""
    return _owner._NATIVE_AMAX(
        input, dim if axis is None else axis,
        keepdim=keepdim, keepdims=keepdims)


def amin(input, dim=None, keepdim=False, keepdims=None, axis=None):
    """Return a values-only minimum reduction through the native owner."""
    return _owner._NATIVE_AMIN(
        input, dim if axis is None else axis,
        keepdim=keepdim, keepdims=keepdims)


def count_nonzero(input, dim=None):
    """Count non-zero entries through the native owner."""
    return _owner._NATIVE_COUNT_NONZERO(input, dim)


def _reduce_index(result):
    """Return only the index half of a Jittor arg-reduction, as int64."""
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
    from jittor._runtime.dispatch import backend_op
    return backend_op("arg_reduce")(x, bool(is_min), bool(keepdim))


def _try_fast_var_std(jt, x, dim, corr_val, kept, take_sqrt):
    if not isinstance(x, jt.Var) or x.ndim == 0 or x.numel() == 0:
        return None
    norm_dim = dim + x.ndim if dim < 0 else dim
    if norm_dim != x.ndim - 1 or x.shape[norm_dim] <= corr_val:
        return None
    rows = x.numel() // x.shape[norm_dim]
    if rows < 8 and x.shape[norm_dim] > 65536:
        return None
    from jittor._runtime.dispatch import backend_op
    return backend_op("reduce_ext")(x, 1 if take_sqrt else 0, float(corr_val), bool(kept))


def argmax(input, dim=None, keepdim=False, keepdims=None, axis=None):
    """Return the indices of the maxima, as Torch's ``argmax`` does."""
    if axis is not None:
        dim = axis
    if keepdims is not None:
        keepdim = keepdims
    if dim is None:
        flat = input.reshape(-1)
        fast = _try_fast_arg_reduce(_owner.jt, flat, 0, False, False)
        out = fast[1] if fast is not None else _reduce_index(_owner._NATIVE_ARGMAX(flat, 0))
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
        fast = _try_fast_arg_reduce(_owner.jt, input, dim, keepdim, False)
        if fast is not None:
            return fast[1]
    try:
        result = _owner._NATIVE_ARGMAX(input, dim, keepdims=keepdim)
    except TypeError:
        result = _owner._NATIVE_ARGMAX(input, dim, keepdim=keepdim)
    return _reduce_index(result)


def argmin(input, dim=None, keepdim=False, keepdims=None, axis=None):
    """Return the indices of the minima, as Torch's ``argmin`` does."""
    if axis is not None:
        dim = axis
    if keepdims is not None:
        keepdim = keepdims
    if dim is None:
        flat = input.reshape(-1)
        fast = _try_fast_arg_reduce(_owner.jt, flat, 0, False, True)
        out = fast[1] if fast is not None else _reduce_index(_owner._NATIVE_ARGMIN(flat, 0))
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
        fast = _try_fast_arg_reduce(_owner.jt, input, dim, keepdim, True)
        if fast is not None:
            return fast[1]
    try:
        result = _owner._NATIVE_ARGMIN(input, dim, keepdims=keepdim)
    except TypeError:
        result = _owner._NATIVE_ARGMIN(input, dim, keepdim=keepdim)
    return _reduce_index(result)


def _maxmin(which, x, *args, **kwargs):
    """Shared body of Torch's ``max``/``min``, which have three shapes."""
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
        if which == "max":
            return _owner._NATIVE_MAX_METHOD(x)
        return _owner._NATIVE_MIN_METHOD(x)
    if x.ndim == 0:
        if int(dim) not in (0, -1):
            raise IndexError(f"Dimension out of range (expected [-1, 0], got {dim})")
        from jittor._core.var import device_scope_like
        with device_scope_like(x):
            idx = _owner.jt.zeros((), dtype="int64")
        return _owner._MinMax(x.clone(), idx)
    if getattr(_owner.jt.compiler, "has_acl", 0):
        index_of = _owner.argmax if which == "max" else _owner.argmin
        idx = index_of(x, dim=dim, keepdim=keepdim)
        native = _owner._NATIVE_MAX if which == "max" else _owner._NATIVE_MIN
        val = native(x, dim, keepdims=keepdim)
        return _owner._MinMax(val, idx.int64())
    if isinstance(dim, int):
        fast = _try_fast_arg_reduce(_owner.jt, x, dim, keepdim, which == "min")
        if fast is not None:
            return _owner._MinMax(fast[0], fast[1])
    native_arg = _owner._NATIVE_ARGMAX if which == "max" else _owner._NATIVE_ARGMIN
    try:
        res = native_arg(x, dim, keepdims=keepdim)
    except TypeError:
        res = native_arg(x, dim, keepdim=keepdim)
    if isinstance(res, (tuple, list)) and len(res) == 2:
        idx, val = res
        return _owner._MinMax(val, idx.int64())
    idx = _reduce_index(res)
    if keepdim:
        val = _owner._NATIVE_GATHER(x, dim, idx)
    elif x.ndim == 1:
        val = x[idx]
    else:
        val = _owner._NATIVE_GATHER(x, dim, idx.unsqueeze(dim)).squeeze(dim)
    return _owner._MinMax(val, idx)


def max(input, *args, **kwargs):
    """Return Torch's ``max``: a scalar, a ``(values, indices)`` pair, or a
    pairwise maximum, depending on how it was called."""
    return _maxmin("max", input, *args, **kwargs)


def min(input, *args, **kwargs):
    """Return Torch's ``min``, in the same three shapes as ``max``."""
    return _maxmin("min", input, *args, **kwargs)


def _resolve_correction(unbiased, correction, op_name):
    if correction is not None and unbiased is not None:
        raise RuntimeError(f"{op_name}(): cannot specify both 'unbiased' and 'correction'")
    if correction is not None:
        return float(correction)
    if unbiased is not None:
        return 1.0 if bool(unbiased) else 0.0
    return 1.0


def _multidim_var(input, dims, correction, keepdim):
    """Variance over a LIST/TUPLE of axes, which the native op cannot do.

    jittor's native ``var()`` ``dim=`` slot is scalar-only (a list crashes with
    ``is_type<int64>(oi)``), and its separate ``dims=`` path returns a
    wrong-shaped/valued result for partial multi-axis reductions. Compute
    directly from mean/sum (which DO accept a tuple) so every axis subset
    matches torch exactly, preserving correction/Bessel + keepdim semantics.
    """
    mean = _owner.jt.mean(input, dims, keepdims=True)
    diff = input - mean
    sq = (diff * diff.conj()).real if input.dtype.is_complex() else diff.sqr()
    out = _owner.jt.sum(sq, dims=dims, keepdims=keepdim)
    count = 1
    for d in dims:
        count *= input.shape[d]
    denom = float(count) - correction
    if denom < 0.0:
        denom = 0.0
    return out / denom


def _var_std(input, dim, correction, keepdim, take_sqrt):
    from ..numerical.reductions import _reduction_dims
    from jittor._core.var import _std_sqrt

    if dim is not None:
        dims = _reduction_dims(dim, input.ndim)
        # Unlike all/any, an empty axis list means all axes for variance.
        dim = None if not dims or not input.ndim else dims[0] if len(dims) == 1 else dims

    if not (isinstance(input, _owner.jt.Var) and input.dtype.is_complex()):
        from jittor._runtime.dispatch import try_dispatch
        if isinstance(dim, int):
            fast = _try_fast_var_std(_owner.jt, input, dim, correction, keepdim, take_sqrt)
            if fast is not None:
                return fast
            from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
            fast = try_dispatch("math.var_std_lastdim", input, dim, correction, keepdim, take_sqrt)
            if fast is not None:
                return fast
        fast = try_dispatch("math.var_std", input, dim, correction, keepdim, take_sqrt)
        if fast is not None:
            return fast

    if isinstance(dim, tuple):
        variance = _multidim_var(input, dim, correction, keepdim)
    else:
        variance = _owner._NATIVE_VAR_METHOD(
            input, dim=dim, unbiased=(correction == 1.0), keepdims=keepdim, correction=correction
        )
    return _std_sqrt(variance) if take_sqrt else variance


def var(input, dim=None, unbiased=None, keepdim=False, keepdims=None,
        correction=None, axis=None, **kwargs):
    """Return Torch's variance, unbiased unless told otherwise."""
    corr = _resolve_correction(unbiased, correction, "var")
    return _var_std(input, axis if axis is not None else dim, corr,
                    bool(keepdim) or bool(keepdims), False)


def std(input, dim=None, unbiased=None, keepdim=False, keepdims=None,
        correction=None, axis=None, **kwargs):
    """Use the same correction and axes as var, with a zero-safe square root."""
    corr = _resolve_correction(unbiased, correction, "std")
    return _var_std(input, axis if axis is not None else dim, corr,
                    bool(keepdim) or bool(keepdims), True)
