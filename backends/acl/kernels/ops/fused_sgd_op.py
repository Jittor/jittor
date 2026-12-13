"""One FusedSgdOp for a whole parameter list, however the backend runs it."""

import jittor as jt

from jittor._core.dtypes import dtype_name as _jittor_dtype_name


def _with_storage(tensor):
    """Give the tensor real, contiguous storage if it has none.

    A parameter can start life as a broadcast: `nn.LayerNorm`'s weight is
    `jt.ones(shape)`, which carries no storage of its own, and the in-place
    kernels reject that. The optimizer assigns every output of this op back
    onto the tensor it came from, so materialising here is invisible to the
    caller and happens once -- the assignment leaves real storage behind.
    """
    return tensor if tensor._storage_is_contiguous() else tensor.contiguous()


def fused_sgd_acl(parameters, velocities, gradients, lr, momentum,
                  weight_decay, dampening, nesterov, step=1):
    count = len(parameters)
    if count == 0 or len(velocities) != count or len(gradients) != count:
        raise ValueError("fused SGD TensorLists must have one or more entries")
    f32 = jt.float32
    for parameter, velocity, gradient in zip(parameters, velocities, gradients):
        p_shape = parameter.shape
        if velocity.shape != p_shape or gradient.shape != p_shape:
            raise ValueError("fused SGD tensors must have identical shapes")
        p_dtype = parameter.dtype
        if velocity.dtype != p_dtype or gradient.dtype != p_dtype:
            p_name = _jittor_dtype_name(p_dtype)
            if (_jittor_dtype_name(velocity.dtype) != p_name
                    or _jittor_dtype_name(gradient.dtype) != p_name):
                raise TypeError("fused SGD tensors must have identical dtypes")
        if p_dtype != f32 and _jittor_dtype_name(p_dtype) != "float32":
            raise TypeError("fused SGD on ACL requires float32 tensors")
    if not jt.flags.use_acl:
        raise RuntimeError("fused SGD ACL op requires the ACL backend")
    result = jt.fused_sgd(
        [_with_storage(value) for value in parameters],
        [_with_storage(value) for value in velocities],
        [_with_storage(value) for value in gradients],
        float(lr), float(momentum), float(weight_decay), float(dampening),
        bool(nesterov), False, bool(step <= 1),
    )
    if momentum == 0:
        # The kernel leaves the velocities alone; hand them back as they are,
        # as the CUDA kernel does, so nothing rebinds them.
        return result[:count], list(velocities)
    return result[:count], result[count:]


__all__ = ["fused_sgd_acl"]
