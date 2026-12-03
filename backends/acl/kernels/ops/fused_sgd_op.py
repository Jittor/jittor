"""One FusedSgdOp for a whole parameter list, however the backend runs it."""

import jittor as jt
from jittor._core.dtypes import var_dtype_name


# Device casts from these real types round the same way as converting the
# scalar to a Python float and then to the optimizer's FP32 coefficient.
_DEVICE_RATE_DTYPES = frozenset((
    "float32", "float16", "bfloat16", "int32", "uint32", "int16", "uint16",
    "int8", "uint8", "bool",
))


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
    if not count or len(velocities) != count or len(gradients) != count:
        raise ValueError("fused SGD TensorLists must have one or more entries")
    layout = jt.core._fused_sgd_layout(parameters, velocities, gradients)
    if layout == "shape":
        raise ValueError("fused SGD tensors must have identical shapes")
    if layout == "dtype":
        raise TypeError("fused SGD tensors must have identical dtypes")
    if layout == "precision":
        raise TypeError("fused SGD on ACL requires float32 tensors")
    if not jt.flags.use_cuda:
        raise RuntimeError("fused SGD ACL op requires the ACL backend")
    original_velocities = velocities
    if layout == "strided":
        parameters = [_with_storage(value) for value in parameters]
        velocities = [_with_storage(value) for value in velocities]
        gradients = [_with_storage(value) for value in gradients]
    # Wider scalars keep their original conversion and capture's readback guard.
    rate = [lr.float32()] if isinstance(lr, jt.Var) and var_dtype_name(lr) in _DEVICE_RATE_DTYPES else []
    result = jt.fused_sgd(
        parameters, velocities, gradients,
        0.0 if rate else float(lr), float(momentum), float(weight_decay), float(dampening),
        bool(nesterov), False, bool(step <= 1), rate,
    )
    if momentum == 0:
        # The kernel leaves the velocities alone; hand them back as they are,
        # as the CUDA kernel does, so nothing rebinds them.
        return result[:count], list(original_velocities)
    return result[:count], result[count:]


__all__ = ["fused_sgd_acl"]
