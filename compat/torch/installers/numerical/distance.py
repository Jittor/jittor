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


def _promote_search_operands(sorted_seq, values):
    from . import jt
    from ..core import _result_type_many
    from jittor._core.dtypes import dtype_name as _dtype_name
    from jittor._core.var import device_scope_like
    if not isinstance(sorted_seq, jt.Var):
        sorted_seq = jt.array(sorted_seq)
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


def _bucketize_impl(
        input, boundaries, out_int32=False, right=False, *, out=None, **kwargs):
    from . import jt
    from jittor._core.var import device_scope_like
    if not isinstance(boundaries, jt.Var):
        ref = input if isinstance(input, jt.Var) else None
        if ref is not None:
            with device_scope_like(ref, prefer_reference=True):
                boundaries = jt.array(boundaries)
        else:
            boundaries = jt.array(boundaries)
    if boundaries.ndim != 1:
        boundaries = boundaries.reshape((-1,))
    # Torch permits the boundary vector to originate on the default device;
    # compare on the input placement so CUDA multimodal position grids do not
    # mix backends during the broadcasted comparison.
    if isinstance(input, jt.Var) and hasattr(input, "is_cuda") and hasattr(boundaries, "is_cuda"):
        if bool(input.is_cuda) != bool(boundaries.is_cuda):
            boundaries = boundaries.to("cuda" if input.is_cuda else "cpu")
    boundaries, input = _promote_search_operands(boundaries, input)
    return jt.searchsorted(
        boundaries, input, right=right, out_int32=out_int32, out=out
    )


def bucketize(input, boundaries, out_int32=False, right=False, *, out=None, **kwargs):
    """Return insertion indices for values in sorted boundaries."""
    from . import (
        _bucketize_impl,
    )
    return _bucketize_impl(
        input, boundaries, out_int32=out_int32, right=right, out=out, **kwargs)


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
