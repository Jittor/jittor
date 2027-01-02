"""Argument normalization and error contracts for ``torch.autograd.grad`` and ``backward``."""

import jittor as jt


UNUSED_TENSOR_ERR = (
    "One of the differentiated Tensors appears to not have been used in the graph. "
    "Set allow_unused=True if this is the desired behavior."
)


def as_tensor_list(value):
    if isinstance(value, jt.Var):
        return [value]
    return list(value)


def validate_outputs(outs):
    for item in outs:
        if not isinstance(item, jt.Var):
            raise AssertionError("Expected output to be a torch.Tensor")


def check_output_grad_edges(outs, *, require_requires_grad=False):
    for idx, item in enumerate(outs):
        if (require_requires_grad and not item.requires_grad) or not item._has_gradient_edge():
            raise RuntimeError(
                f"element {idx} of tensors does not require grad and does not have a grad_fn"
            )


def validate_grad_inputs(ins):
    if not ins:
        raise ValueError("grad requires non-empty inputs.")
    for inp in ins:
        if not isinstance(inp, jt.Var):
            raise RuntimeError(
                f"all inputs have to be Tensors or GradientEdges, but got {type(inp).__name__}"
            )
        if not getattr(inp, "requires_grad", False):
            raise RuntimeError("One of the differentiated Tensors does not require grad")


def validate_backward_inputs(inputs):
    if inputs is None:
        return None
    req_inputs = [inputs] if isinstance(inputs, jt.Var) else list(inputs)
    if not req_inputs:
        raise RuntimeError("`inputs` argument to `backward()` cannot be empty.")
    for target in req_inputs:
        if not isinstance(target, jt.Var):
            raise RuntimeError(
                f"all inputs have to be Tensors or GradientEdges, but got {type(target).__name__}"
            )
        if not getattr(target, "requires_grad", False):
            raise RuntimeError("can't retain_grad on Tensor that has requires_grad=False")
    return req_inputs


def pair_grad_outputs(outs, grad_outputs):
    if grad_outputs is None:
        return None
    gos = as_tensor_list(grad_outputs)
    if len(gos) < len(outs):
        raise RuntimeError(f"got {len(outs)} tensors and {len(gos)} gradients")
    return gos[:len(outs)]


def validate_batched_grad_outputs(outs, grad_outputs, is_complex_var):
    paired = [None] * len(outs) if grad_outputs is None else pair_grad_outputs(outs, grad_outputs)
    if not outs:
        raise IndexError("list index out of range")
    norm_gos = []
    sizes = []
    for out, weight in zip(outs, paired):
        if weight is None:
            if out.numel() != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            if is_complex_var(out):
                raise RuntimeError(
                    "grad can be implicitly created only for real scalar outputs, "
                    f"got {out.dtype}"
                )
            raise ValueError(
                "vmap(vjp, in_dims=0, ...)(<inputs>): Got in_dim=0 for some input, "
                "but that input is a Tensor of dimensionality 0 so expected in_dim to "
                "satisfy 0 <= in_dim < 0."
            )
        if not isinstance(weight, jt.Var):
            raise TypeError(
                f"gradients can be either Tensors or None, but got {type(weight).__name__}"
            )
        if weight.ndim < 1:
            raise IndexError(
                "invalid index of a 0-dim tensor. Use `tensor.item()` in Python or "
                "`tensor.item<T>()` in C++ to convert a 0-dim tensor to a number"
            )
        if tuple(weight.shape[1:]) != tuple(out.shape):
            raise RuntimeError(
                "Mismatch in batched grad_output shape %s for output shape %s"
                % (tuple(weight.shape), tuple(out.shape))
            )
        sizes.append(int(weight.shape[0]))
        norm_gos.append(weight)
    if any(size != sizes[0] for size in sizes[1:]):
        raise ValueError(
            "vmap: Expected all tensors to have the same size in the mapped dimension, "
            f"got sizes {sizes} for the mapped dimension"
        )
    return sizes[0], norm_gos
