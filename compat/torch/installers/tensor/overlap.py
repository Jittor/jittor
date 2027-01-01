"""CPU writes to physical Torch views with repeated storage offsets."""
import numpy as np

import jittor as jt
from jittor._core.var import device_scope_like


class _OverlapInput(jt.Function):
    """CopySlices writes the input gradient back in view order, without adding aliases."""

    def execute(self, flat, indices, saved):
        self.indices = indices
        self.span = flat.numel()
        return saved[indices].start_grad()

    def grad(self, gradient):
        zeros = jt.zeros((self.span,), dtype=gradient.dtype).stop_grad()
        return zeros.setitem(self.indices, gradient), None, None


class _OverlapResult(jt.Function):
    """Use the sequential forward bytes with one logical operation's backward."""

    def execute(self, logical, updated):
        return updated.copy().start_grad()

    def grad(self, gradient):
        return gradient, None


class _OverlapPowerResult(jt.Function):
    """The exponent derivative reads the final output and the original base."""

    def execute(self, logical, exponent, base, updated):
        self.base, self.updated = base, updated
        self.exponent = exponent
        return updated.copy().start_grad()

    def grad(self, gradient):
        derivative = self.updated * jt.log(self.base)
        if not self.base.is_complex():
            derivative = jt.ternary((self.base == 0) & (self.exponent >= 0), 0., derivative)
        else:
            derivative = derivative.conj()
        grad = gradient * derivative
        if not self.exponent.ndim:
            grad = grad.sum()
        return gradient, grad.cast(self.exponent.dtype), None, None


def _ordered_view_update(self, operation, *operands):
    """Batch independent CPU destinations while preserving visit order per address."""
    from . import method_api as methods
    self._check_inplace_autograd()
    shape = tuple(self.shape)
    if self.device.type != "cpu" or any(n > 1 and st == 0 for n, st in zip(shape, self.stride())):
        methods._expanded_write_error()
    with device_scope_like(self, prefer_reference=True):
        flat, indices = methods._overlap_span(self)
        # Sort offsets only. All arithmetic and the final write are tensor ops,
        # so readers see one version change and gradients stay on the graph.
        offsets = indices.numpy()
        order = np.argsort(offsets, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(offsets[order])) + 1]
        ends = np.r_[starts[1:], len(order)]
        args = []
        for x in operands:
            if isinstance(x, jt.Var) and x.ndim and x is not self:
                if not methods._shape_broadcasts_into(shape, x.shape):
                    raise RuntimeError("in-place result shape does not match destination shape")
                x = x.broadcast(shape).reshape(-1)
            args.append(x)
        track = not jt.flags.no_grad and (flat.requires_grad or any(
            isinstance(x, jt.Var) and x.requires_grad for x in args))
        # For unary derivatives expressed in terms of the output, leave the
        # last visit for the differentiable operation below.
        save_output = track and operation in (
            methods._api_sigmoid_, methods._api_tanh_, methods._api_sqrt_,
            methods._api_exp_, methods._api_rsqrt_, methods._api_reciprocal_)
        if save_output:
            ends -= 1
        updated = flat
        with jt.no_grad():
            while starts.size:
                active = starts < ends
                starts, ends = starts[active], ends[active]
                if not starts.size:
                    break
                positions = jt.array(order[starts], dtype="int64").stop_grad()
                destinations = indices[positions]
                current = updated[destinations]
                values = []
                for x in args:
                    if x is self:
                        x = current
                    elif isinstance(x, jt.Var) and x.ndim:
                        x = x[positions]
                    values.append(x)
                updated = updated.setitem(destinations, operation(current, *values))
                starts += 1
        if track:
            # Backward sees one dense operation, even when forward visited an
            # address repeatedly. Each RHS element receives its own gradient.
            saved = updated if save_output else flat
            dense = _OverlapInput()(flat, indices, saved.detach())
            if (operation is methods._api_pow_ and isinstance(args[0], jt.Var)
                    and args[0].requires_grad):
                exponent = dense if args[0] is self else args[0]
                logical = _OverlapPowerResult()(
                    dense.pow(exponent.detach()), exponent, dense.detach(), updated[indices].detach())
            else:
                logical = operation(dense, *(dense if x is self else x for x in args))
                if not save_output:
                    logical = _OverlapResult()(logical, updated[indices].detach())
            updated = flat.setitem(indices, logical)
        flat.copy_(updated)
    return self


def _assign_overlap_indices(self, slices, value):
    from .method_api import _overlap_span, _strip_assignment_leading_axes
    with device_scope_like(self, prefer_reference=True):
        flat, offsets = _overlap_span(self)
        selected = offsets.reshape(self.shape)[slices]
        if isinstance(value, jt.Var) and value.ndim:
            value = _strip_assignment_leading_axes(value, selected.ndim)
            value = value.broadcast(selected.shape).reshape(-1)
        flat[selected.reshape(-1)] = value
    return self
