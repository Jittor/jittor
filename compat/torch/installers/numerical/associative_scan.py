"""Inclusive associative folds for the Torch compatibility frontend."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.dispatch import dispatch_context as _dispatch_context

from ...context import get_install_context
from ...fidelity import Fidelity, register_fidelity
from .scan_batching import (
    batched_prefixes, can_batch, is_affine_composition, is_binary_addition,
    uses_bound_arithmetic,
)

_NATIVE_ADD_SCAN_DTYPES = frozenset(("float32", "float64", "int32", "int64"))


def _can_use_native_add_scan(tensor, device_type):
    if _jittor_dtype_name(tensor.dtype) not in _NATIVE_ADD_SCAN_DTYPES:
        return False
    if device_type == "cpu":
        return True
    if device_type == "cuda":
        return (
            not getattr(jt.compiler, "has_rocm", False)
            and not getattr(jt.compiler, "has_corex", False)
            and _dispatch_context(tensor).backend == "cuda"
        )
    return False


def _prefixes(items, combine):
    """Scan adjacent pairs, then fill the prefixes between pair boundaries."""
    if len(items) < 2:
        return items
    pairs = [combine(left, right) for left, right in zip(items[::2], items[1::2])]
    result = [items[0]]
    for index, prefix in enumerate(_prefixes(pairs, combine), 1):
        result.append(prefix)
        next_item = 2 * index
        if next_item < len(items):
            result.append(combine(prefix, items[next_item]))
    return result


def associative_scan(combine_fn, xs, dim, reverse=False, combine_mode="pointwise"):
    """Apply a pure associative callable to successive tensor pytree elements.

    The fold differentiates through ordinary tensor operations. Pointwise
    tensor arithmetic over uniform leaves can share batches of prefix pairs.
    Other callbacks receive one concrete scan element at a time.
    """
    if not callable(combine_fn):
        raise ValueError("combine_fn must be callable")
    if not isinstance(dim, int):
        raise ValueError("dim must be an int")
    if not isinstance(reverse, bool):
        raise RuntimeError("reverse must be a bool")
    if combine_mode not in ("generic", "pointwise"):
        raise ValueError("combine_mode must be 'generic' or 'pointwise'")

    ctx = get_install_context(jt)
    torch = ctx.target_namespace
    pytree = ctx.registry.get("torch.utils._pytree")
    leaves, spec = pytree.tree_flatten(xs)
    if not leaves or any(not isinstance(leaf, torch.Tensor) or leaf.is_sparse for leaf in leaves):
        raise ValueError("xs must contain at least one leaf and all leaves must be dense tensors")
    rank = leaves[0].ndim
    dim = dim + rank if dim < 0 else dim
    if dim < 0 or any(dim >= leaf.ndim for leaf in leaves):
        raise ValueError("dim must refer to a dimension of every xs leaf")
    length = leaves[0].shape[dim]
    if any(leaf.shape[dim] != length for leaf in leaves):
        raise ValueError("xs leaves must have the same size along dim")
    if length < 2:
        return xs

    def combine(left, right):
        value = combine_fn(pytree.tree_unflatten(left, spec), pytree.tree_unflatten(right, spec))
        outputs, output_spec = pytree.tree_flatten(value)
        if output_spec != spec:
            raise ValueError("combine_fn must return the same pytree structure as xs")
        for output, element in zip(outputs, left):
            if (not isinstance(output, torch.Tensor) or output.is_sparse
                    or output.shape != element.shape or output.device != element.device
                    or (combine_mode == "pointwise" and output.dtype != element.dtype)):
                raise ValueError("combine_fn must preserve tensor leaf shape and device, and dtype in pointwise mode")
        return outputs

    device_type = leaves[0].device.type
    if (combine_mode == "pointwise"
            and device_type in ("cpu", "cuda")
            and uses_bound_arithmetic(ctx)):
        if (type(xs) is torch.Tensor
                and _can_use_native_add_scan(xs, device_type)
                and is_binary_addition(combine_fn, ctx)):
            return jt.associative_scan(xs, dim=dim, op="add", reverse=reverse, exclusive=False)
        if can_batch(combine_fn, xs, torch, leaves, context=ctx):
            if (device_type == "cuda" and jt.compiler.has_rocm
                    and not reverse and is_affine_composition(combine_fn)):
                from jittor.backends.rocm.kernels.affine_scan import affine_scan

                outputs = affine_scan(*leaves, dim)
                if outputs is not None:
                    return pytree.tree_unflatten(outputs, spec)
            values = [torch.movedim(leaf, dim, 0) for leaf in leaves]
            if reverse:
                values = [leaf.flip((0,)) for leaf in values]
            result = batched_prefixes(values, combine, torch)
            if reverse:
                result = [leaf.flip((0,)) for leaf in result]
            return pytree.tree_unflatten([torch.movedim(leaf, 0, dim) for leaf in result], spec)

    indices = range(length - 1, -1, -1) if reverse else range(length)
    items = [tuple(leaf[(slice(None),) * dim + (index,)] for leaf in leaves) for index in indices]
    result = _prefixes(items, combine)
    if reverse:
        result.reverse()
    return pytree.tree_unflatten([torch.stack(values, dim=dim) for values in zip(*result)], spec)


register_fidelity(
    "torch._higher_order_ops.associative_scan", associative_scan, Fidelity.APPROXIMATE,
    "inclusive scan on dense tensor pytrees with concrete lengths, CPU/CUDA batching "
    "for straight-line pointwise arithmetic, and native ScanOp lowering for recognized "
    "float32/float64/int32/int64 binary addition (approximate FP reassociation), "
    "without general fused code generation or HOP tracing",
)
