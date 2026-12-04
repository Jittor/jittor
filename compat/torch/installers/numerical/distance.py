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


def _bucketize_impl(
        input, boundaries, out_int32=False, right=False, **kwargs):
    # Torch permits the boundary vector to originate on the default device;
    # compare on the input placement so CUDA multimodal position grids do not
    # mix backends during the broadcasted comparison.
    if hasattr(input, "is_cuda") and hasattr(boundaries, "is_cuda"):
        if bool(input.is_cuda) != bool(boundaries.is_cuda):
            boundaries = boundaries.to("cuda" if input.is_cuda else "cpu")
    flattened = boundaries.reshape((-1,))
    comparison = ((input.unsqueeze(-1) >= flattened)
                  if right else (input.unsqueeze(-1) > flattened))
    result = comparison.int32().sum(-1)
    # Integer sums follow Torch's int64 accumulation default. Select the
    # requested index width after that reduction, including out_int32=True.
    return result.int32() if out_int32 else result.int64()


def bucketize(input, boundaries, out_int32=False, right=False, **kwargs):
    """Return insertion indices for values in sorted boundaries."""
    from . import (
        _bucketize_impl,
    )
    return _bucketize_impl(
        input, boundaries, out_int32=out_int32, right=right, **kwargs)


def _pdist_impl(input, p=2.0):
    from . import (
        jt,
    )
    size = int(input.shape[0])
    differences = input.unsqueeze(1) - input.unsqueeze(0)
    distances = ((jt.abs(differences) ** p).sum(-1)) ** (1.0 / p)
    rows = [i for i in range(size) for _ in range(i + 1, size)]
    cols = [j for i in range(size) for j in range(i + 1, size)]
    return distances[jt.array(rows), jt.array(cols)]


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
