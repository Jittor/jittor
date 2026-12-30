"""ACL fused AdamW TensorList update."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.dispatch import dispatch_context

import jittor as jt


_FUSED_ADAMW_DTYPES = (
    jt.core.NanoString("bfloat16"),
    jt.core.NanoString("float16"),
    jt.core.NanoString("float32"),
)


def fused_adamw_acl(parameters, moments, variances, gradients, step, lr,
                    beta1, beta2, weight_decay, eps):
    count = len(parameters)
    if (count == 0 or len(moments) != count or len(variances) != count
            or len(gradients) != count):
        raise ValueError("fused AdamW TensorLists must have one or more entries")
    dt_bf16, dt_f16, dt_f32 = _FUSED_ADAMW_DTYPES
    for parameter, moment, variance, gradient in zip(
            parameters, moments, variances, gradients):
        p_shape = parameter.shape
        if (moment.shape != p_shape or variance.shape != p_shape
                or gradient.shape != p_shape):
            raise ValueError("fused AdamW tensors must have identical shapes")
        p_dt = parameter.dtype
        if moment.dtype != p_dt or variance.dtype != p_dt or gradient.dtype != p_dt:
            raise TypeError("fused AdamW tensors must have identical dtypes")
        if p_dt != dt_f32 and p_dt != dt_bf16 and p_dt != dt_f16:
            if _jittor_dtype_name(p_dt) not in ("bfloat16", "float16", "float32"):
                raise TypeError("fused AdamW requires bfloat16, float16, or float32")
    step_dt = _jittor_dtype_name(step.dtype)
    step_n = int(step.numel())
    if step_dt == "int64" and step_n == 1:
        # FusedAdamwOp requires float32/float64 step metadata; normalize scalar int64 consistently.
        step = step.float32()
    elif not (step_dt == "float32" and step_n in (1, 2, 3, 7)):
        raise TypeError("fused AdamW step must be a float32 scalar/live header (1, 2, 3, or 7 elems) or int64 scalar")

    if dispatch_context(parameters[0]).backend != "acl":
        raise RuntimeError("fused AdamW ACL op requires the ACL backend")
    result = jt.fused_adamw(
        list(parameters), list(moments), list(variances), list(gradients),
        step, float(lr), float(beta1), float(beta2),
        float(weight_decay), float(eps),
    )
    return result[:count], result[count:2 * count], result[2 * count:]


__all__ = ["fused_adamw_acl"]
