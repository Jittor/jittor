"""Torch tensor reductions ownership."""

_CUDA_EAGER_VAR_STD = None
_CUDA_EAGER_VAR_STD_FAST = None
_CUDA_EAGER_MINMAX = None
_CUDA_EAGER_RED_PROBED = False
_CUDA_VAR_STD_F64_FN_CLS = None
_OWNER_MOD = None


def _get_owner():
    global _OWNER_MOD
    if _OWNER_MOD is None:
        from importlib import import_module as _import_module
        _OWNER_MOD = _import_module(__package__)
    return _OWNER_MOD


def _probe_eager_red():
    global _CUDA_EAGER_VAR_STD, _CUDA_EAGER_VAR_STD_FAST, _CUDA_EAGER_MINMAX, _CUDA_EAGER_RED_PROBED
    if not _CUDA_EAGER_RED_PROBED:
        import jittor as jt
        _CUDA_EAGER_VAR_STD = getattr(jt.core, "_cuda_eager_var_std", None)
        _CUDA_EAGER_VAR_STD_FAST = getattr(jt.core, "_cuda_eager_var_std_fast", None)
        _CUDA_EAGER_MINMAX = getattr(jt.core, "_cuda_eager_minmax_dim", None)
        _CUDA_EAGER_RED_PROBED = True

def corrcoef(x, *args, **kwargs):
    """Return a CPU NumPy correlation matrix as a Jittor tensor."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    result = _owner.np.corrcoef(x.float32().numpy())
    return _owner.jt.array(_owner.np.ascontiguousarray(result))


def broadcast_shapes(*shapes):
    """Return Torch-compatible broadcasted shape metadata."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    norm = [
        (int(shape),) if isinstance(shape, (int, _owner.np.integer))
        else tuple(int(dim) for dim in shape)
        for shape in shapes
    ]
    return _owner._TorchSize(_owner.np.broadcast_shapes(*norm)) if norm else _owner._TorchSize(())


def amax(input, dim=None, keepdim=False, keepdims=None, axis=None):
    """Return a values-only maximum reduction through the native owner."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    return _owner._NATIVE_AMAX(
        input, dim if axis is None else axis,
        keepdim=keepdim, keepdims=keepdims)


def amin(input, dim=None, keepdim=False, keepdims=None, axis=None):
    """Return a values-only minimum reduction through the native owner."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    return _owner._NATIVE_AMIN(
        input, dim if axis is None else axis,
        keepdim=keepdim, keepdims=keepdims)


def count_nonzero(input, dim=None):
    """Count non-zero entries through the native owner."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    return _owner._NATIVE_COUNT_NONZERO(input, dim)


def _reduce_index(result):
    """Return only the index half of a Jittor arg-reduction, as int64."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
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
        if width <= 0 or width > 65536:
            return None
    else:
        return None
    if jt.flags.no_grad or x.is_stop_grad():
        out, _ = _cuda_var_std_f64_forward(jt, x, norm_dim, corr_val, kept, take_sqrt)
        return out
    fn_cls = _get_cuda_var_std_f64_fn_cls(jt)
    return fn_cls(norm_dim, corr_val, kept, take_sqrt)(x)


def argmax(input, dim=None, keepdim=False, keepdims=None, axis=None):
    """Return the indices of the maxima, as Torch's ``argmax`` does."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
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
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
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
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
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
    idx = _owner._reduce_index(res)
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
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    return _owner._maxmin("max", input, *args, **kwargs)


def min(input, *args, **kwargs):
    """Return Torch's ``min``, in the same three shapes as ``max``."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    return _owner._maxmin("min", input, *args, **kwargs)


def _correction_to_unbiased(unbiased, correction):
    """Collapse Torch's legacy ``unbiased=`` and modern ``correction=``."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    if correction is not None:
        return correction != 0
    if unbiased is not None:
        return bool(unbiased)
    return True                       # torch default


def _resolve_correction(unbiased, correction, op_name):
    if correction is not None and unbiased is not None:
        raise RuntimeError(f"{op_name}(): cannot specify both 'unbiased' and 'correction'")
    if correction is not None:
        return float(correction)
    if unbiased is not None:
        return 1.0 if bool(unbiased) else 0.0
    return 1.0


def _multidim_var(input, dims, unbiased, keepdim, correction=None):
    """Variance over a LIST/TUPLE of axes, which the native op cannot do.

    jittor's native ``var()`` ``dim=`` slot is scalar-only (a list crashes with
    ``is_type<int64>(oi)``), and its separate ``dims=`` path returns a
    wrong-shaped/valued result for partial multi-axis reductions. Compute
    directly from mean/sum (which DO accept a tuple) so every axis subset
    matches torch exactly, preserving correction/Bessel + keepdim semantics.
    """
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    dims = [int(d) % input.ndim for d in dims]
    mean = _owner.jt.mean(input, dims, keepdims=True)
    diff = input - mean
    sq = (diff * diff.conj()).real if input.dtype.is_complex() else diff.sqr()
    out = _owner.jt.sum(sq, dims=dims, keepdims=keepdim)
    count = 1
    for d in dims:
        count *= input.shape[d]
    eff_corr = float(correction) if correction is not None else (1.0 if unbiased else 0.0)
    denom = float(count) - eff_corr
    if denom < 0.0:
        denom = 0.0
    return out / denom


def var(input, dim=None, unbiased=None, keepdim=False, keepdims=None,
        correction=None, axis=None, **kwargs):
    """Return Torch's variance, unbiased unless told otherwise."""
    if axis is not None:
        dim = axis
    corr_val = _resolve_correction(unbiased, correction, "var")
    kept = bool(keepdim) or bool(keepdims)
    if not _CUDA_EAGER_RED_PROBED:
        _probe_eager_red()
    if _CUDA_EAGER_VAR_STD_FAST is not None and not kwargs:
        _ed = None if (isinstance(dim, (tuple, list)) and len(dim) == 0) else dim
        if _ed is None or type(_ed) is int:
            fast_e = _CUDA_EAGER_VAR_STD_FAST(input, _ed, corr_val, kept, False)
            if fast_e is not None:
                return fast_e
    _owner = _get_owner()
    biased = corr_val != 0.0
    is_complex = isinstance(input, _owner.jt.Var) and input.dtype.is_complex()
    if not is_complex:
        if dim is None or (isinstance(dim, (tuple, list)) and len(dim) == 0):
            fast_v = _try_fast_var_std_cuda(_owner.jt, input, None, corr_val, kept, False)
            if fast_v is not None:
                return fast_v
        elif isinstance(dim, int) and not isinstance(dim, bool):
            fast_v = _try_fast_var_std_cuda(_owner.jt, input, dim, corr_val, kept, False)
            if fast_v is not None:
                return fast_v
            from jittor._runtime.dispatch import try_dispatch
            from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
            fast = try_dispatch("math.var_std_lastdim", input, dim, corr_val, kept, False)
            if fast is not None:
                return fast
        from jittor._runtime.dispatch import try_dispatch
        fast = try_dispatch("math.var_std", input, dim, corr_val, kept, False)
        if fast is not None:
            return fast
    if isinstance(dim, (list, tuple)):
        if len(dim) == 0:
            dim = None
        else:
            return _owner._multidim_var(input, dim, biased, kept, correction=corr_val)
    return _owner._NATIVE_VAR_METHOD(
        input, dim=dim, unbiased=(corr_val == 1.0), keepdims=kept, correction=corr_val
    )


def std(input, dim=None, unbiased=None, keepdim=False, keepdims=None,
        correction=None, axis=None, **kwargs):
    """Return Torch's standard deviation, derived from ``var``.

    Apply Torch's configurable correction in ``var`` and share the native
    zero-gradient convention at zero variance.
    """
    eff_dim = axis if axis is not None else dim
    corr_val = _resolve_correction(unbiased, correction, "std")
    kept = bool(keepdim) or bool(keepdims)
    if not _CUDA_EAGER_RED_PROBED:
        _probe_eager_red()
    if _CUDA_EAGER_VAR_STD_FAST is not None and not kwargs:
        _ed = None if (isinstance(eff_dim, (tuple, list)) and len(eff_dim) == 0) else eff_dim
        if _ed is None or type(_ed) is int:
            fast_e = _CUDA_EAGER_VAR_STD_FAST(input, _ed, corr_val, kept, True)
            if fast_e is not None:
                return fast_e
    from jittor._core.var import _std_sqrt
    _owner = _get_owner()
    is_complex = isinstance(input, _owner.jt.Var) and input.dtype.is_complex()
    if not is_complex:
        kept = bool(keepdim) or bool(keepdims)
        if eff_dim is None or (isinstance(eff_dim, (tuple, list)) and len(eff_dim) == 0):
            fast_s = _try_fast_var_std_cuda(_owner.jt, input, None, corr_val, kept, True)
            if fast_s is not None:
                return fast_s
        elif isinstance(eff_dim, int) and not isinstance(eff_dim, bool):
            fast_s = _try_fast_var_std_cuda(_owner.jt, input, eff_dim, corr_val, kept, True)
            if fast_s is not None:
                return fast_s
            from jittor._runtime.dispatch import try_dispatch
            from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
            fast = try_dispatch("math.var_std_lastdim", input, eff_dim, corr_val, kept, True)
            if fast is not None:
                return fast
        from jittor._runtime.dispatch import try_dispatch
        fast = try_dispatch("math.var_std", input, eff_dim, corr_val, kept, True)
        if fast is not None:
            return fast
    variance = _owner.var(
        input, dim=dim, unbiased=unbiased, keepdim=keepdim,
        keepdims=keepdims, correction=correction, axis=axis,
    )
    return _std_sqrt(variance)
