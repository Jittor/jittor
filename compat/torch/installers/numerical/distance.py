"""Torch numerical distance operations."""

def _cdist_impl(x1, x2, p=2.0, compute_mode=None, **kwargs):
    from . import (
        jt,
    )
    from ...types import _dtype_to_str
    if p == 2:
        from jittor._runtime.dispatch import try_dispatch
        fused = try_dispatch("tensor.cdist", x1, x2, p=p)
        if fused is not None:
            return fused
        # The direct inference provider contracts the feature axis inside the
        # device kernel. Explicit GEMM and differentiable calls retain their owner.
        if compute_mode in (None, 'donot_use_mm_for_euclid_dist',
                            'use_mm_for_euclid_dist_if_necessary') and not kwargs:
            out = try_dispatch('linalg.cdist_l2.inference', x1, x2)
            if out is not None:
                return out
    diff = x1.unsqueeze(-2) - x2.unsqueeze(-3)
    if p == 0 or p == float("inf"):
        class BoundaryDistance(jt.Function):
            def execute(self, delta):
                self.delta = delta
                self.zero_gradient = p == 0 or delta.shape[-1] == 0
                if delta.shape[-1] == 0:
                    # Empty feature vectors have distance zero for either order.
                    return jt.sum(delta, dim=-1)
                if p == 0:
                    result = jt.sum((delta != 0).int32(), dim=-1).cast(
                        _dtype_to_str(x1.dtype))
                    if not delta.is_stop_grad():
                        result.start_grad()
                    return result
                self.distance = jt.amax(jt.abs(delta), dim=-1)
                return self.distance

            def grad(self, grad_output):
                if self.zero_gradient:
                    # Keep p=0 attached to its inputs, with a defined zero VJP.
                    return jt.zeros_like(self.delta)
                # cdist gives every tied maximum its full derivative; amax
                # instead divides the incoming gradient between tied entries.
                selected = (jt.abs(self.delta) == self.distance.unsqueeze(-1))
                dtype = _dtype_to_str(x1.dtype)
                sign = (self.delta > 0).cast(dtype) - (self.delta < 0).cast(dtype)
                return grad_output.unsqueeze(-1) * selected * sign

        return BoundaryDistance.apply(diff)
    if p == 2:
        squared = (diff * diff).sum(-1)
        coincident = squared == 0
        # sqrt has a singular derivative at zero. Move coincident pairs away
        # from that point before masking their distance and gradient to zero.
        safe_squared = jt.ternary(coincident, jt.ones_like(squared), squared)
        return jt.ternary(coincident, jt.zeros_like(squared), jt.sqrt(safe_squared))
    if p == 1:
        return jt.abs(diff).sum(-1)
    return (jt.abs(diff) ** p).sum(-1) ** (1.0 / p)


def cdist(x1, x2, p=2.0, compute_mode=None, **kwargs):
    """Return pairwise distances between the rows of two tensors."""
    from . import (
        _cdist_impl,
    )
    return _cdist_impl(
        x1, x2, p=p, compute_mode=compute_mode, **kwargs)


_SEARCHSORTED_EXPECTED = (
    " * (Tensor sorted_sequence, Tensor input, *, bool out_int32 = False, "
    "bool right = False, str side = None, Tensor sorter = None, Tensor out = None)\n"
    " * (Tensor sorted_sequence, Number self, *, bool out_int32 = False, "
    "bool right = False, str side = None, Tensor sorter = None, Tensor out = None)"
)

_BUCKETIZE_EXPECTED = (
    " * (Tensor input, Tensor boundaries, *, bool out_int32 = False, "
    "bool right = False, Tensor out = None)\n"
    " * (Number self, Tensor boundaries, *, bool out_int32 = False, "
    "bool right = False, Tensor out = None)"
)


def _search_arg_type_name(val):
    import numpy as np
    from . import jt
    if isinstance(val, jt.Var):
        return "Tensor"
    if isinstance(val, np.ndarray):
        return "numpy.ndarray"
    return type(val).__name__


def _is_search_number(val):
    import numpy as np
    return isinstance(val, (bool, int, float, complex, np.bool_, np.number))


def _raise_invalid_search_args(op_name, args, kwargs, expected):
    parts = [_search_arg_type_name(a) for a in args]
    for k, v in kwargs.items():
        parts.append(f"{k}={_search_arg_type_name(v)}")
    got = ", ".join(parts)
    raise TypeError(
        f"{op_name}() received an invalid combination of arguments - "
        f"got ({got}), but expected one of:\n{expected}"
    )


def _promote_search_operands(sorted_seq, values):
    from . import jt
    from ..core import _result_type_many
    from jittor._core.dtypes import dtype_name as _dtype_name
    from jittor._core.var import device_scope_like
    if not isinstance(sorted_seq, jt.Var):
        sorted_seq = jt.array(sorted_seq)
    if getattr(sorted_seq, "_is_meta", False) and not isinstance(values, jt.Var):
        return sorted_seq, values
    target_dn = _result_type_many(sorted_seq, values)
    if _dtype_name(sorted_seq.dtype) != target_dn:
        sorted_seq = sorted_seq.cast(target_dn)
    if isinstance(values, jt.Var):
        if _dtype_name(values.dtype) != target_dn:
            values = values.cast(target_dn)
    else:
        with device_scope_like(sorted_seq, prefer_reference=True):
            token = (
                jt.core._set_tensor_frontend_type(type(sorted_seq))
                if type(sorted_seq) is not jt.Var
                else None
            )
            try:
                values = jt.array(values, dtype=target_dn).reshape(())
            finally:
                if token is not None:
                    jt.core._reset_tensor_frontend_type(token)
    return sorted_seq, values


def _searchsorted_compat_impl(public_fn, *args, **kwargs):
    from . import jt
    from jittor.ops.search import (
        _var_device_key,
        _var_device_label,
        searchsorted as _native_searchsorted,
    )
    from ..cuda.api import _handle_torch_function, _has_torch_function_variadic

    rel = tuple(a for a in args if a is not None) + tuple(
        v for v in kwargs.values() if v is not None
    )
    if rel and _has_torch_function_variadic(*rel):
        return _handle_torch_function(public_fn, rel, *args, **kwargs)

    if len(args) > 2:
        _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)
    allowed_kw = {
        "sorted_sequence", "input", "self", "out_int32", "right", "side", "sorter", "out",
    }
    if any(k not in allowed_kw for k in kwargs):
        _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)

    if len(args) >= 1:
        if "sorted_sequence" in kwargs:
            _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)
        sorted_sequence = args[0]
    else:
        if "sorted_sequence" not in kwargs:
            _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)
        sorted_sequence = kwargs["sorted_sequence"]

    if not isinstance(sorted_sequence, jt.Var):
        _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)

    if "input" in kwargs and "self" in kwargs:
        _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)

    if len(args) == 2:
        if "input" in kwargs or "self" in kwargs:
            _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)
        values = args[1]
        if not (isinstance(values, jt.Var) or _is_search_number(values)):
            _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)
    elif "input" in kwargs:
        values = kwargs["input"]
        if not isinstance(values, jt.Var):
            _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)
    elif "self" in kwargs:
        values = kwargs["self"]
        if not _is_search_number(values):
            _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)
    else:
        _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)

    out_int32 = kwargs.get("out_int32", False)
    right = kwargs.get("right", False)
    side = kwargs.get("side", None)
    sorter = kwargs.get("sorter", None)
    out = kwargs.get("out", None)

    if (type(out_int32) is not bool
            or type(right) is not bool
            or (side is not None and not isinstance(side, str))
            or (sorter is not None and not isinstance(sorter, jt.Var))
            or (out is not None and not isinstance(out, jt.Var))):
        _raise_invalid_search_args("searchsorted", args, kwargs, _SEARCHSORTED_EXPECTED)

    if isinstance(values, jt.Var) and _var_device_key(sorted_sequence) != _var_device_key(values):
        raise RuntimeError(
            "Expected all tensors to be on the same device, but got "
            f"self is on {_var_device_label(values)}, different from other "
            f"tensors on {_var_device_label(sorted_sequence)}"
        )

    sorted_sequence, values = _promote_search_operands(sorted_sequence, values)
    return _native_searchsorted(
        sorted_sequence, values, right=right, out_int32=out_int32,
        side=side, sorter=sorter, out=out,
    )


def _bucketize_impl(*args, **kwargs):
    from . import jt
    from jittor.ops.search import _var_device_key, _var_device_label

    if len(args) > 2:
        _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)
    allowed_kw = {"input", "self", "boundaries", "out_int32", "right", "out"}
    if any(k not in allowed_kw for k in kwargs):
        _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)

    if "input" in kwargs and "self" in kwargs:
        _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)

    if len(args) >= 1:
        if "input" in kwargs or "self" in kwargs:
            _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)
        input_val = args[0]
        if not (isinstance(input_val, jt.Var) or _is_search_number(input_val)):
            _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)
    elif "input" in kwargs:
        input_val = kwargs["input"]
        if not isinstance(input_val, jt.Var):
            _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)
    elif "self" in kwargs:
        input_val = kwargs["self"]
        if not _is_search_number(input_val):
            _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)
    else:
        _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)

    if len(args) == 2:
        if "boundaries" in kwargs:
            _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)
        boundaries = args[1]
    elif "boundaries" in kwargs:
        boundaries = kwargs["boundaries"]
    else:
        _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)

    if not isinstance(boundaries, jt.Var):
        _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)

    out_int32 = kwargs.get("out_int32", False)
    right = kwargs.get("right", False)
    out = kwargs.get("out", None)
    if (type(out_int32) is not bool
            or type(right) is not bool
            or (out is not None and not isinstance(out, jt.Var))):
        _raise_invalid_search_args("bucketize", args, kwargs, _BUCKETIZE_EXPECTED)

    if getattr(boundaries, "_is_meta", False):
        if boundaries.ndim != 1:
            boundaries = boundaries.reshape((-1,))
    elif boundaries.ndim != 1:
        raise RuntimeError(
            f"boundaries tensor must be 1 dimension, but got dim({boundaries.ndim})"
        )
    if isinstance(input_val, jt.Var) and _var_device_key(input_val) != _var_device_key(boundaries):
        raise RuntimeError(
            "Expected all tensors to be on the same device, but got "
            f"boundaries is on {_var_device_label(boundaries)}, different from other "
            f"tensors on {_var_device_label(input_val)}"
        )
    if out is not None and _var_device_key(out) != _var_device_key(boundaries):
        raise RuntimeError(
            "Expected all tensors to be on the same device, but got "
            f"boundaries is on {_var_device_label(boundaries)}, different from other "
            f"tensors on {_var_device_label(out)}"
        )
    boundaries, input_val = _promote_search_operands(boundaries, input_val)
    return jt.searchsorted(
        boundaries, input_val, right=right, out_int32=out_int32, out=out
    )


def bucketize(*args, **kwargs):
    """Return insertion indices for values in sorted boundaries."""
    from ..cuda.api import _handle_torch_function, _has_torch_function_variadic
    rel = tuple(a for a in args if a is not None) + tuple(
        v for v in kwargs.values() if v is not None
    )
    if rel and _has_torch_function_variadic(*rel):
        return _handle_torch_function(bucketize, rel, *args, **kwargs)
    from . import _bucketize_impl
    return _bucketize_impl(*args, **kwargs)


def _pdist_impl(input, p=2.0):
    from . import (
        jt,
    )
    from ...types import _dtype_to_str
    from jittor._core.var import device_scope_like
    if input.ndim != 2:
        raise RuntimeError(f"pdist only supports 2D tensors, got: {input.ndim}D")
    p_val = float(p)
    if not (p_val >= 0):
        raise RuntimeError(f"pdist only supports non-negative p values, got {p_val}")
    size = int(input.shape[0])
    if size < 2:
        return input.reshape((-1,))[:0]
    rows = [i for i in range(size) for _ in range(i + 1, size)]
    cols = [j for i in range(size) for j in range(i + 1, size)]
    with device_scope_like(input, prefer_reference=True):
        r_idx = jt.array(rows, dtype="int64")
        c_idx = jt.array(cols, dtype="int64")
    delta = input[r_idx] - input[c_idx]
    if int(input.shape[1]) == 0:
        return jt.sum(delta, dim=-1)
    if p_val == 0.0 or p_val == float("inf"):
        dtype = _dtype_to_str(input.dtype)

        class _PdistBoundary(jt.Function):
            def execute(self, d):
                self.d = d
                if p_val == 0.0:
                    result = jt.sum((d != 0).int32(), dim=-1).cast(dtype)
                    if not d.is_stop_grad():
                        result.start_grad()
                    return result
                self.distance = jt.amax(jt.abs(d), dim=-1)
                return self.distance

            def grad(self, grad_output):
                if p_val == 0.0:
                    return jt.zeros_like(self.d)
                selected = (jt.abs(self.d) == self.distance.unsqueeze(-1))
                sign = (self.d > 0).cast(dtype) - (self.d < 0).cast(dtype)
                return grad_output.unsqueeze(-1) * selected * sign

        return _PdistBoundary.apply(delta)
    if p_val == 1.0:
        return jt.abs(delta).sum(-1)
    if p_val == 2.0:
        squared = (delta * delta).sum(-1)
        coincident = squared == 0
        safe_squared = jt.ternary(coincident, jt.ones_like(squared).stop_grad(), squared)
        return jt.ternary(coincident, jt.zeros_like(squared).stop_grad(), jt.sqrt(safe_squared))
    abs_d = jt.abs(delta)
    zero_d = abs_d == 0
    safe_d = jt.ternary(zero_d, jt.ones_like(abs_d).stop_grad(), abs_d)
    powered = jt.ternary(zero_d, jt.zeros_like(abs_d).stop_grad(), safe_d ** p_val).sum(-1)
    zero_s = powered == 0
    safe_s = jt.ternary(zero_s, jt.ones_like(powered).stop_grad(), powered)
    return jt.ternary(zero_s, jt.zeros_like(powered).stop_grad(), safe_s ** (1.0 / p_val))


def pdist(input, p=2.0):
    """Return pairwise p-norm distances between rows of a tensor."""
    from . import (
        _pdist_impl,
    )
    return _pdist_impl(input, p=p)


def _dist_impl(input, other, p=2):
    from . import jt
    from ...types import _dtype_to_str
    from jittor._core.var import placement_scope_like

    diff = input - other
    dtype = _dtype_to_str(diff.dtype)
    if dtype not in ("float16", "bfloat16", "float32", "float64", "complex64", "complex128"):
        raise RuntimeError(f"dist: expected floating-point or complex tensors, got {dtype}")
    out_dtype = ("float64" if dtype == "complex128"
                 else "float32" if dtype == "complex64"
                 else dtype)
    p_val = float(p)
    if diff.numel() == 0:
        with placement_scope_like(diff):
            val = float("inf") if p_val == float("-inf") else 0.0
            res = jt.full((), val, dtype=out_dtype)
        return res
    flat = diff.reshape((-1,))
    if p_val == 0.0:
        res = (flat != 0).cast(out_dtype).sum()
    elif p_val == float("inf"):
        res = jt.amax(jt.abs(flat))
    elif p_val == float("-inf"):
        res = jt.amin(jt.abs(flat))
    elif p_val == 1.0:
        res = jt.abs(flat).sum()
    elif p_val == 2.0:
        if dtype.startswith("complex"):
            mag = jt.abs(flat)
            squared = (mag * mag).sum()
        else:
            squared = (flat * flat).sum()
        coincident = squared == 0
        safe_squared = jt.ternary(coincident, jt.ones_like(squared), squared)
        res = jt.ternary(coincident, jt.zeros_like(squared), jt.sqrt(safe_squared))
    else:
        res = (jt.abs(flat) ** p_val).sum() ** (1.0 / p_val)
    return res.reshape(())


def dist(input, other, p=2):
    """Return the p-norm of ``input - other``."""
    from . import _dist_impl
    return _dist_impl(input, other, p=p)
