"""ACL neural-network kernels without Module or facade replacement."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from math import prod
from numbers import Integral, Real

import jittor as jt
from .ops._code import ACL_FLOAT_DTYPES
from .ops.conv_op import ConvACL, ConvTranspose2dACL
from .ops.bmm_op import BmmACL
from .ops.cross_entropy_loss_op import CrossEntropyLossACL
from .ops.gelu_op import GeluACL
from .ops.matmul_op import MatmulACL, linear_bias
from .ops.upsample_op import UpsampleNearest2dACL, UpsampleBicubic2dACL, UpsampleBilinear2dACL
from .ops.relu_op import ReLUACL, LeakyReLUACL
from .ops.silu_op import SiLUACL, SwishACL, SwiGluACL
from .ops.softmax_op import SoftmaxACL
from .ops.pool_op import PoolACL, AdaptiveAvgPool2dACL
from .ops.rope_op import RotaryPositionEmbeddingACL
from ._soc import soc_name, allow_reduced_precision


#: Dtype sets the decline guards below test membership in. A Var's dtype is a
#: native NanoString that prints its canonical name, so the raw spelling
#: answers first and only an unusual one reaches `dtype_name`; the guards ran
#: two or three `dtype_name` calls each, on every activation, product and
#: norm. Spelled out here rather than imported from `ops._code`: the ACL
#: structure fixture replaces everything these modules import from `ops.` with
#: a recorder, and a decline must not depend on one.
_ACL_FLOATS = frozenset(ACL_FLOAT_DTYPES)
_F32_BF16 = frozenset(("float32", "bfloat16"))
_F16_F32_BF16 = frozenset(("float16", "float32", "bfloat16"))
_INT32_INT64 = frozenset(("int32", "int64"))


def _dtype_in(value, names):
    """Whether ``value``'s dtype is one of ``names``, a set of canonical names."""
    dtype = value.dtype
    return str(dtype) in names or _jittor_dtype_name(dtype) in names


def conv_acl(
    x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, _depthwise_fast_path=True
):
    return ConvACL()(x, weight, bias, stride, padding, dilation, groups)


def conv3d_acl(x, weight, stride=1, padding=0, dilation=1, groups=1):
    # nn.functional.conv3d owns its separately rounded bias addition, and its
    # selected kernel receives no bias argument. Both dimensions use the same
    # aclnnConvolution runner with rank-sized spatial attributes.
    if (not jt.flags.no_grad
            and (not x.is_stop_grad() or not weight.is_stop_grad())
            and soc_name().startswith("Ascend310P")):
        # On 310P the forward is supported, but this SDK's 3-D
        # aclnnConvolutionBackward rejects the architecture with error 161002.
        # The 2-D backward and a separately added bias are unaffected.
        raise NotImplementedError(
            "ACL Conv3d gradients are unavailable on Ascend310P via "
            "aclnnConvolutionBackward; this path supports inference only "
            "(use no_grad or stop gradients on both input and weight)")
    return ConvACL()(x, weight, None, stride, padding, dilation, groups)


def conv_transpose2d_supported(x, weight, bias, stride, padding, output_padding,
                               dilation, groups):
    legacy = soc_name().startswith("Ascend310P")
    if ((not legacy and not soc_name().startswith("Ascend910B"))
            or (legacy and not jt.flags.no_grad) or (not legacy and jt.flags.amp_reg)
            or x.ndim != 4 or weight.ndim != 4
            or not _dtype_in(x, ("float16", "float32"))
            or str(weight.dtype) != str(x.dtype)
            or ((not x._storage_is_contiguous() or not weight._storage_is_contiguous()) and legacy)
            or (legacy and not x.shape[0])
            or any(int(size) <= 0 for size in tuple(x.shape[1:]) + tuple(weight.shape))
            or not isinstance(groups, Integral) or isinstance(groups, bool)
            or groups <= 0 or x.shape[1] != weight.shape[0] or x.shape[1] % groups):
        return False
    if legacy and _dtype_in(x, ("float32",)) and not allow_reduced_precision():
        return False
    for values in (stride, padding, output_padding, dilation):
        if (not isinstance(values, (tuple, list)) or len(values) != 2
                or any(not isinstance(value, Integral) or isinstance(value, bool) for value in values)):
            return False
    for size, kernel, step, pad, out_pad, dil in zip(
            x.shape[2:], weight.shape[2:], stride, padding, output_padding, dilation):
        if (step <= 0 or dil <= 0 or pad < 0 or out_pad < 0
                or out_pad >= max(step, dil)
                or (size - 1) * step - 2 * pad + dil * (kernel - 1) + out_pad + 1 <= 0):
            return False
    return bias is None or (
        bias.ndim == 1 and bias.shape[0] == weight.shape[1] * groups
        and str(bias.dtype) == str(x.dtype) and (bias._storage_is_contiguous() or not legacy))


def conv_transpose2d_acl(x, weight, bias, stride, padding, output_padding,
                         dilation, groups):
    return ConvTranspose2dACL()(x, weight, bias, stride, padding,
                                output_padding, dilation, groups)


def bmm_acl(x1, x2, trans_a=False, trans_b=False):
    return BmmACL(trans_b, trans_a)(x1, x2)


def grid_sample_supported(input, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    return ((soc_name().startswith("Ascend910B") or
             (soc_name().startswith("Ascend310P") and bool(jt.flags.no_grad)))
            and mode == "bilinear" and padding_mode == "zeros" and align_corners is False
            and input.ndim == 4 and grid.ndim == 4
            and input.shape[0] == grid.shape[0] and grid.shape[-1] == 2
            and _dtype_in(input, ("float16", "float32"))
            and str(input.dtype) == str(grid.dtype)
            and all(int(size) > 0 for size in tuple(input.shape) + tuple(grid.shape)))


def grid_sample_acl(input, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    from .ops.grid_sample_op import GridSampler2DACL

    return GridSampler2DACL()(input, grid, with_grad=not jt.flags.no_grad)


def linear_bias_supported(x, weight, bias):
    return (not jt.flags.amp_reg and soc_name().startswith("Ascend910B")
            and isinstance(x, jt.Var) and isinstance(weight, jt.Var) and isinstance(bias, jt.Var)
            and jt.core._dense_fp32_linear_layout(x, weight, bias))


def linear_bias_acl(x, weight, bias):
    return linear_bias(x, weight, bias)


def matmul_acl(x1, x2, trans_a=False, trans_b=False):
    if x1.ndim >= 2 and x2.ndim >= 2:
        return MatmulACL(trans_b, trans_a)(x1, x2)
    if x1.ndim == 1 and x2.ndim == 1:
        return MatmulACL()(x1.reshape((1, -1)), x2.reshape((-1, 1))).reshape((1,))
    if x1.ndim == 1:
        output_shape = list(x2.shape[:-2]) + [x2.shape[-2 if trans_b else -1]]
        return MatmulACL(trans_x2=trans_b)(x1.reshape((1, -1)), x2).reshape(output_shape)
    output_shape = list(x1.shape[:-2]) + [x1.shape[-1 if trans_a else -2]]
    return MatmulACL(trans_a=trans_a)(x1, x2.reshape((-1, 1))).reshape(output_shape)


def resize_acl(input, size, mode="nearest", align_corners=False, tf_mode=False):
    if (mode == "bilinear" and (soc_name().startswith("Ascend910B") or
            (soc_name().startswith("Ascend310P") and getattr(jt.flags, "no_grad", 0)))
            and input.ndim == 4 and _dtype_in(input, ("float16", "float32"))
            and not tf_mode
            and all(int(value) > 0 for value in input.shape)):
        if isinstance(size, int):
            size = (size, size)
        return UpsampleBilinear2dACL()(input, size, align_corners)
    if mode == "nearest-exact":
        if (input.ndim != 4 or not getattr(jt.flags, "no_grad", 0)
                or not _dtype_in(input, ("float16", "float32"))):
            return None
        if isinstance(size, int):
            size = (size, size)
        if len(size) != 2 or any(int(source) <= 0 or int(target) % int(source)
                                 for source, target in zip(input.shape[-2:], size)):
            return None
        # For integer upsampling, floor((i+0.5)/scale)==floor(i/scale),
        # so the existing nearest SDK runner implements nearest-exact too.
        mode = "nearest"
    if (mode == "bicubic" and input.ndim == 4
            and _dtype_in(input, ("float16", "float32"))
            and getattr(jt.flags, "no_grad", 0)
            and not align_corners and not tf_mode
            and all(int(value) > 0 for value in input.shape)):
        if isinstance(size, int):
            size = (size, size)
        return UpsampleBicubic2dACL()(input, size)
    if (
        mode == "nearest"
        and input.ndim == 4
        and _dtype_in(input, _F16_F32_BF16)
        and (not align_corners)
        and (not tf_mode)
        and all((int(value) > 0 for value in input.shape))
    ):
        if isinstance(size, int):
            size = (size, size)
        return UpsampleNearest2dACL()(input, size)
    return None


def relu(x, inplace=False):
    return ReLUACL()(x)


def leaky_relu(x, scale=0.01, inplace=False):
    return LeakyReLUACL()(x, scale)


def gelu_acl(x, approximate="none"):
    """CANN V2 preserves the requested exact or tanh algorithm and its gradient."""
    if approximate not in ("none", "tanh"):
        return None
    if isinstance(x, jt.Var) and _dtype_in(x, _F16_F32_BF16):
        # Exact BF16 retains its existing path. New tanh admission is bounded
        # to the FP16/FP32 algorithms verified on the real ACL device.
        if approximate == "tanh" and _dtype_in(x, ("bfloat16",)):
            return None
        return GeluACL()(x, approximate)
    return None


def cross_entropy_loss_acl(output, target, weight=None, ignore_index=None,
                           reduction="mean"):
    """One aclnn launch for the loss and one for its gradient.

    Everything this declines falls back to the portable definition: a class
    weight vector (CANN applies it inside the reduction this function keeps in
    Python), a non-float32 logit tensor, and any rank the portable code does
    not itself flatten to ``[N, C]``.
    """
    if weight is not None or reduction not in ("none", "mean", "sum"):
        return None
    if not isinstance(output, jt.Var) or not isinstance(target, jt.Var):
        return None
    if str(output.dtype) != "float32" and _jittor_dtype_name(output.dtype) != "float32":
        return None
    if not _dtype_in(target, _INT32_INT64):
        return None
    target_shape = target.shape
    if output.ndim == 4:
        classes = int(output.shape[1])
        output = output.transpose((0, 2, 3, 1)).reshape((-1, classes))
    elif output.ndim != 2:
        return None
    classes = int(output.shape[1])
    if classes <= 0 or int(output.shape[0]) <= 0:
        return None
    target = target.reshape((-1,))
    if int(target.shape[0]) != int(output.shape[0]):
        return None

    # jittor gives an out-of-range label -- and one equal to ignore_index --
    # weight zero and keeps it out of the mean's denominator. aclnnCrossEntropy
    # Loss instead gathers with the raw label and faults the AI Core outside
    # [0, C), ignoreIndex included, so the label reaching it is masked to 0 and
    # the weighting is applied to the per-sample loss it returns.
    valid = jt.logical_and(target >= 0, target < classes)
    # Outside [0, classes), the range check already excludes the ignored
    # integer. Keep dynamic indices on the device comparison path.
    if ignore_index is not None and (not isinstance(ignore_index, Integral)
                                     or 0 <= ignore_index < classes):
        valid = jt.logical_and(valid, target != ignore_index)
    # jittor's frontend accepts either label width, but aclnn's
    # CrossEntropyLoss takes DT_INT64 only: CANN 9.0.0 rejects a DT_INT32
    # target with AclNN_Parameter_Error. The mask is applied in the target's
    # own width and the result is widened before it reaches the aclnn op.
    in_range = (target * valid.cast(target.dtype)).cast("int64")
    target_weight = valid.float32()
    loss = CrossEntropyLossACL()(output, in_range) * target_weight
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.sum() / target_weight.sum()
    return loss.reshape(target_shape)


def _silu_acl(x, inplace=False):
    mapped = _pointwise_activation(x, "silu") if isinstance(x, jt.Var) else None
    if mapped is not None:
        return mapped
    if isinstance(x, jt.Var) and _dtype_in(x, _F16_F32_BF16):
        if _jittor_dtype_name(x.dtype) == "bfloat16":
            return SwishACL()(x)
        return SiLUACL()(x)
    return None


def _silu_and_mul_acl(x):
    if (
        getattr(jt.flags, "no_grad", 0)
        and isinstance(x, jt.Var)
        and _dtype_in(x, _F16_F32_BF16)
        and (x.ndim > 0)
        and (int(x.shape[-1]) > 0)
        and (int(x.shape[-1]) % 2 == 0)
    ):
        return SwiGluACL()(x, -1)
    return None


def _pointwise_activation(x, kind, first=0., second=0.):
    if (soc_name().startswith("Ascend910B") and _dtype_in(x, _ACL_FLOATS)
            and isinstance(first, Real) and isinstance(second, Real)):
        if x.ndim > 8:
            flat = jt.core.ops.mapped_activation([x.reshape((x.numel(),))], kind, 0, False, first, second)
            return flat.reshape(x.shape)
        return jt.core.ops.mapped_activation([x], kind, 0, False, first, second)


def _pool1d(x, kernel, stride, padding, ceil_mode, include_pad, maximum, indices):
    if not soc_name().startswith("Ascend910B") or not _dtype_in(x, _ACL_FLOATS):
        return None
    from jittor.nn.functional.pooling.average import _pool_output_size
    n, c, length = x.shape
    output = _pool_output_size(length, kernel, stride, padding, ceil_mode) if stride > 0 else 0
    if kernel <= 0 or stride <= 0 or not 0 <= padding <= kernel//2 or output <= 0 or not c or not length:
        raise RuntimeError("invalid pool1d window or input dimensions")
    if maximum and prod(x.shape[2:]) > (1 << 31):
        raise RuntimeError("CANN max pooling requires spatial indices to fit int32")
    if maximum and not x._storage_is_contiguous():
        x = x.contiguous()
    shape = (n, c, 1, output)
    result = jt.core.ops.mapped_pool([x.unsqueeze(2)], (1, kernel), (1, stride), (0, padding),
                                     shape, maximum, ceil_mode, include_pad, False, maximum)
    values = result[0].reshape((n, c, output))
    return (values, result[1].reshape(values.shape).int64()) if indices else values


def avg_pool1d_acl(x, kernel, stride, padding, ceil_mode, count_include_pad):
    return _pool1d(x, kernel, stride, padding, ceil_mode, count_include_pad, False, False)


def max_pool1d_acl(x, kernel, stride, padding, ceil_mode, indices):
    return _pool1d(x, kernel, stride, padding, ceil_mode, False, True, indices)


def _pool3d(x, kernel, strides, pads, ceil_mode, include_pad, maximum, indices):
    if not soc_name().startswith("Ascend910B") or not _dtype_in(x, _ACL_FLOATS):
        return None
    from jittor.nn.functional.pooling.average import _pool_output_size
    if any(k <= 0 or s <= 0 or not 0 <= p <= k//2 for k, s, p in zip(kernel, strides, pads)):
        raise RuntimeError("invalid pool3d window")
    shape = [*x.shape[:2], *(_pool_output_size(n, k, s, p, ceil_mode)
                              for n, k, s, p in zip(x.shape[2:], kernel, strides, pads))]
    if min(shape[1:]) <= 0 or min(x.shape[1:]) <= 0:
        raise RuntimeError("invalid pool3d input or output dimensions")
    if maximum and prod(x.shape[2:]) > (1 << 31):
        raise RuntimeError("CANN max pooling requires spatial indices to fit int32")
    if maximum and not x._storage_is_contiguous():
        x = x.contiguous()
    result = jt.core.ops.mapped_pool([x], kernel, strides, pads, shape, maximum,
                                     ceil_mode, include_pad, False, maximum)
    return (result[0], result[1].int64()) if indices else result[0]


def avg_pool3d_acl(x, kernel, strides, pads, ceil_mode, count_include_pad):
    return _pool3d(x, kernel, strides, pads, ceil_mode, count_include_pad, False, False)


def max_pool3d_acl(x, kernel, strides, pads, ceil_mode, indices):
    return _pool3d(x, kernel, strides, pads, ceil_mode, False, True, indices)


def hardswish_acl(x):
    return _pointwise_activation(x, "hardswish")


def hardsigmoid_acl(x):
    return _pointwise_activation(x, "hardsigmoid")


def hardtanh_acl(x, min_val=-1., max_val=1.):
    return _pointwise_activation(x, "hardtanh", min_val, max_val)


def softmax_supported(x, log=False, zero_all_neg_inf=False, dim=None):
    return not zero_all_neg_inf


def softmax_acl(x, log=False, zero_all_neg_inf=False, dim=None):
    if zero_all_neg_inf:
        return None
    if dim is None:
        dim = 0 if x.ndim in (0, 1, 3) else 1
    if log:
        if soc_name().startswith("Ascend910B") and _dtype_in(x, _ACL_FLOATS):
            if x.ndim > 8:
                axis = dim % x.ndim
                flat = x.reshape((prod(x.shape[:axis]), x.shape[axis], prod(x.shape[axis+1:])))
                return jt.core.ops.mapped_activation([flat], "log_softmax", 1).reshape(x.shape)
            return jt.core.ops.mapped_activation([x], "log_softmax", dim)
        x = x.float32()
        m = jt.max(x, dim, keepdims=True)
        shifted = x - m
        return shifted - jt.log(jt.exp(shifted).sum(dim, keepdims=True))
    return SoftmaxACL()(x, dim)


def _pool_pair(value):
    if type(value) is int:
        return value, value
    if type(value) is tuple and len(value) == 2 and type(value[0]) is int and type(value[1]) is int:
        return value
    if isinstance(value, Integral):
        return int(value), int(value)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        if all(isinstance(part, Integral) for part in value):
            return tuple(int(part) for part in value)
    return None


def pool_acl(
    input,
    kernel_size,
    stride=None,
    padding=0,
    dilation=None,
    return_indices=None,
    ceil_mode=False,
    count_include_pad=True,
    op="maximum",
):
    if (
        op not in ("maximum", "mean")
        or not isinstance(input, jt.Var)
        or not _dtype_in(input, _ACL_FLOATS)
        or input.ndim != 4
        or any(int(size) <= 0 for size in input.shape)
        or (return_indices and op != "maximum")
    ):
        return None
    kernel = _pool_pair(kernel_size)
    strides = kernel if stride is None else _pool_pair(stride)
    pads = _pool_pair(padding)
    dilations = (1, 1) if dilation is None else _pool_pair(dilation)
    if any(value is None for value in (kernel, strides, pads, dilations)):
        return None
    if (
        dilations != (1, 1)
        or any(size <= 0 for size in kernel + strides)
        or any(pad < 0 or 2 * pad > size for pad, size in zip(pads, kernel))
    ):
        return None
    result = PoolACL(kernel, strides, pads, 1, return_indices, ceil_mode, count_include_pad, op)(
        input
    )
    if return_indices:
        value, indices = result
        return value, indices.int64()
    return result


def _rotary_supported(x, freq_cos, freq_sin):
    try:
        x_shape = tuple(int(size) for size in x.shape)
        cos_shape = tuple(int(size) for size in freq_cos.shape)
        sin_shape = tuple(int(size) for size in freq_sin.shape)
    except (TypeError, ValueError):
        return False
    if len(x_shape) != 4 or len(cos_shape) != 4 or cos_shape != sin_shape:
        return False
    if any(size <= 0 for size in x_shape + cos_shape):
        return False
    if x_shape[-1] % 64 or x_shape[-1] > 1024:
        return False
    if any(scale not in (1, size) for scale, size in zip(cos_shape, x_shape)):
        return False
    return _jittor_dtype_name(x.dtype) == _jittor_dtype_name(freq_cos.dtype) == _jittor_dtype_name(freq_sin.dtype) and _jittor_dtype_name(x.dtype) in (
        "float16",
        "float32",
        "bfloat16",
    )


def rope_acl(xq, xk, freqs_cis=None, freq_sin=None, freq_cos=None):
    if freqs_cis is not None:
        freq_cos, freq_sin = freqs_cis[..., 0], freqs_cis[..., 1]
    if freq_cos is None or freq_sin is None:
        return None
    if not getattr(jt.flags, "no_grad", 0) and (
        _jittor_dtype_name(xq.dtype) not in ("float32", "bfloat16") or _jittor_dtype_name(xk.dtype) not in ("float32", "bfloat16")
    ):
        return None
    if not (
        _rotary_supported(xq, freq_cos, freq_sin) and _rotary_supported(xk, freq_cos, freq_sin)
    ):
        return None
    return (
        RotaryPositionEmbeddingACL()(xq, freq_cos, freq_sin),
        RotaryPositionEmbeddingACL()(xk, freq_cos, freq_sin),
    )


def adaptive_avg_pool2d_acl(x, output_size):
    return AdaptiveAvgPool2dACL()(x, output_size)
