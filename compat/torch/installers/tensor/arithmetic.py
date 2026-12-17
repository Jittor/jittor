"""Torch tensor arithmetic ownership."""

def foreach_zero_(tensors):
    """Clear detached/no-grad tensor lists through the existing zero_ owner."""
    from importlib import import_module
    owner = import_module(__package__)
    if not isinstance(tensors, (list, tuple)):
        raise TypeError("_foreach_zero_ requires a list or tuple of Tensors")
    if not tensors:
        raise RuntimeError("Tensor list must have at least one tensor.")
    # Validate the whole list before any write. The native zero_ owner does not
    # provide Torch's ZeroBackward edge, so do not silently detach that path.
    for index, tensor in enumerate(tensors):
        if not isinstance(tensor, owner.jt.Var):
            raise TypeError("expected Tensor as element %d" % index)
        if tensor._has_view_provenance() and not tensor._storage_view_is_physical():
            raise NotImplementedError("_foreach_zero_ view tensor lists are unsupported")
        if not tensor._storage_is_contiguous():
            raise NotImplementedError("_foreach_zero_ non-contiguous tensor lists are unsupported")
        if tensor.requires_grad and not owner.jt.flags.no_grad:
            if tensor.is_leaf:
                raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
            raise NotImplementedError("_foreach_zero_ differentiable tensor lists are unsupported")
    with owner.jt.no_grad():
        for tensor in tensors:
            tensor.zero_()
    return tensors


def nan_to_num(input, nan=0.0, posinf=None, neginf=None):
    """Replace NaN, +inf, and -inf without altering finite values."""
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    jt = _owner.jt
    dname = str(input.dtype).replace("torch.", "")
    if dname in ("complex64", "complex128"):
        as_real = jt.nn.view_as_real(input)
        cleaned = nan_to_num(as_real, nan=nan, posinf=posinf, neginf=neginf)
        return jt.nn.view_as_complex(cleaned)
    if dname not in ("float16", "bfloat16", "float32", "float64"):
        return input.clone()
    if posinf is None or neginf is None:
        if dname == "float64":
            fmax = 1.7976931348623157e+308
        elif dname == "float16":
            fmax = 65504.0
        elif dname == "bfloat16":
            fmax = 3.3895313892515355e+38
        else:
            fmax = _owner._FLOAT32_MAX
        upper = fmax if posinf is None else posinf
        lower = -fmax if neginf is None else neginf
    else:
        upper = posinf
        lower = neginf
    nan_val = 0.0 if nan is None else float(nan)
    upper_f = float(upper)
    lower_f = float(lower)
    if (dname in ("float16", "bfloat16", "float32")
            and getattr(input, "placement_backend", 0) == 2
            and int(input.numel()) > 0):
        import math
        if math.isfinite(nan_val) and math.isfinite(upper_f) and math.isfinite(lower_f):
            from jittor.backends.acl.kernels.ops.nantonum_op import nan_to_num_acl
            acl_out = nan_to_num_acl(input, nan_val, upper_f, lower_f)
            if acl_out is not None:
                return acl_out
    from jittor._core.var import device_scope_like
    with device_scope_like(input, prefer_reference=True):
        is_nan = jt.isnan(input)
        is_posinf = input == float("inf")
        is_neginf = input == float("-inf")
        out = jt.ternary(is_nan, jt.full_like(input, nan_val).stop_grad(), input)
        out = jt.ternary(is_posinf, jt.full_like(input, upper_f).stop_grad(), out)
        out = jt.ternary(is_neginf, jt.full_like(input, lower_f).stop_grad(), out)
    return out


def logaddexp(input, other):
    """Return ``log(exp(input) + exp(other))`` without overflowing exp()."""
    from importlib import import_module as _import_module
    from jittor._runtime.dispatch import backend_op
    from ..core import _promote_to_float_dtype
    _owner = _import_module(__package__)
    jt = _owner.jt
    common_name = _promote_to_float_dtype(input, other)
    if not isinstance(input, jt.Var):
        input = jt.array(input, dtype=common_name)
    if not isinstance(other, jt.Var):
        from jittor._core.var import device_scope_like
        with device_scope_like(input, prefer_reference=True):
            other = jt.array(other, dtype=common_name)
    if str(input.dtype).replace("torch.", "") != common_name:
        input = input.cast(common_name)
    if str(other.dtype).replace("torch.", "") != common_name:
        other = other.cast(common_name)
    res = backend_op("binary_ext")(input, other, 9)
    if res is not None:
        return res

    compute_name = "float32" if common_name in ("float16", "bfloat16") else common_name

    class _LogAddExp(jt.Function):
        def execute(self, a, b):
            from jittor._core.var import device_scope_like
            self.a = a
            self.b = b
            with device_scope_like(a, prefer_reference=True):
                ac = a.cast(compute_name) if str(a.dtype).replace("torch.", "") != compute_name else a
                bc = b.cast(compute_name) if str(b.dtype).replace("torch.", "") != compute_name else b
                shift = jt.maximum(ac, bc)
                same_inf = (ac == bc) & jt.isinf(ac)
                safe_diff = jt.ternary(same_inf, jt.zeros_like(shift).stop_grad(), jt.abs(ac - bc))
                out = jt.ternary(same_inf, shift, shift + jt.log1p(jt.exp(-safe_diff)))
                if str(out.dtype).replace("torch.", "") != common_name:
                    out = out.cast(common_name)
                return out

        def grad(self, grad_output):
            from jittor.ops.numerical import _reduce_broadcast_num
            a, b = self.a, self.b
            ac = a.cast(compute_name) if str(a.dtype).replace("torch.", "") != compute_name else a
            bc = b.cast(compute_name) if str(b.dtype).replace("torch.", "") != compute_name else b
            gc = grad_output.cast(compute_name) if str(grad_output.dtype).replace("torch.", "") != compute_name else grad_output
            da = _reduce_broadcast_num(gc * jt.sigmoid(ac - bc), a.shape)
            db = _reduce_broadcast_num(gc * jt.sigmoid(bc - ac), b.shape)
            if str(da.dtype).replace("torch.", "") != str(a.dtype).replace("torch.", ""):
                da = da.cast(a.dtype)
            if str(db.dtype).replace("torch.", "") != str(b.dtype).replace("torch.", ""):
                db = db.cast(b.dtype)
            return da, db

    return _LogAddExp.apply(input, other)
