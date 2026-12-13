"""ACL neural-network kernels without Module or facade replacement."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import ctypes
import os
from numbers import Integral

import jittor as jt
from .ops._code import ACL_FLOAT_DTYPES
from .ops.conv_op import ConvACL, ConvTranspose2dACL
from .ops.bmm_op import BmmACL
from .ops.cross_entropy_loss_op import CrossEntropyLossACL
from .ops.gelu_op import GeluACL
from .ops.grid_sample_op import GridSampler2DACL
from .ops.matmul_op import LinearBiasACL, MatmulACL
from .ops.upsample_op import UpsampleNearest2dACL, UpsampleBicubic2dACL, UpsampleBilinear2dACL
from .ops.relu_op import ReLUACL, LeakyReLUACL
from .ops.silu_op import SiLUACL, SwishACL, SwiGluACL
from .ops.softmax_op import SoftmaxACL
from .ops.pool_op import PoolACL, AdaptiveAvgPool2dACL
from .ops.rope_op import RotaryPositionEmbeddingACL
from ._soc import soc_name, allow_reduced_precision, supports_bfloat16, supports_fp32_cube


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


_CE_SANITIZE_AVAILABLE = None


def _ce_sanitize_available():
    """Probe and pre-warm the C++ AscendC CE target sanitizer on the caller thread.

    Returns False cleanly if ccec/toolchain/dlopen is unavailable or when
    ACL_CE_SANITIZE_ASCENDC=0 is set, so cross_entropy_loss_acl falls back to
    the pure-ACLNN path instead of aborting inside CrossEntropyLossOpRunner.
    """
    global _CE_SANITIZE_AVAILABLE
    if os.environ.get("ACL_CE_SANITIZE_ASCENDC") == "0":
        return False
    if _CE_SANITIZE_AVAILABLE is not None:
        return _CE_SANITIZE_AVAILABLE
    ok = False
    try:
        core_path = getattr(getattr(jt, "core", None), "__file__", None)
        if core_path:
            fn = getattr(ctypes.CDLL(core_path), "jt_acl_ce_sanitize_available", None)
            if fn is not None:
                fn.restype = ctypes.c_int
                ok = bool(fn())
    except Exception:
        ok = False
    _CE_SANITIZE_AVAILABLE = ok
    return ok


def _is_real_runner(cls, suffix):
    return isinstance(cls, type) and getattr(cls, "__module__", "").endswith(suffix)


_ORIG_MATMUL_ACL = MatmulACL if _is_real_runner(MatmulACL, ".matmul_op") else None
_MATMUL_ACL_FALSE = None
_MATMUL_ACL_TRUE = None
_MATMUL_ACL_TRANS_A = None
_ORIG_LINEAR_BIAS_ACL = LinearBiasACL if _is_real_runner(LinearBiasACL, ".matmul_op") else None
_LINEAR_BIAS_ACL = None
_ORIG_CONV_ACL = ConvACL if _is_real_runner(ConvACL, ".conv_op") else None
_CONV_ACL = None
_ORIG_RELU_ACL = ReLUACL if _is_real_runner(ReLUACL, ".relu_op") else None
_RELU_ACL = None
_ORIG_GELU_ACL = GeluACL if _is_real_runner(GeluACL, ".gelu_op") else None
_GELU_ACL = None
_ORIG_SOFTMAX_ACL = SoftmaxACL if _is_real_runner(SoftmaxACL, ".softmax_op") else None
_SOFTMAX_TRY_FAST = getattr(_ORIG_SOFTMAX_ACL, "_try_fast", None)
_ORIG_CROSS_ENTROPY_ACL = CrossEntropyLossACL if _is_real_runner(CrossEntropyLossACL, ".cross_entropy_loss_op") else None
_CROSS_ENTROPY_ACL = None
_ORIG_POOL_ACL = PoolACL if _is_real_runner(PoolACL, ".pool_op") else None


def conv_acl(
    x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, _depthwise_fast_path=True
):
    global _CONV_ACL
    if ConvACL is _ORIG_CONV_ACL:
        runner = _CONV_ACL
        if runner is None:
            runner = _CONV_ACL = ConvACL()
    else:
        runner = ConvACL()
    return runner(x, weight, bias, stride, padding, dilation, groups)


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
    # Validated on 310P only. A 910B keeps its existing path until its SDK
    # transpose forward/precision contract has independent device evidence.
    if (not soc_name().startswith("Ascend310P") or not jt.flags.no_grad
            or x.ndim != 4 or weight.ndim != 4
            or not _dtype_in(x, ("float16", "float32"))
            or str(weight.dtype) != str(x.dtype)
            or not x._storage_is_contiguous() or not weight._storage_is_contiguous()
            or any(int(size) <= 0 for size in tuple(x.shape) + tuple(weight.shape))
            or not isinstance(groups, Integral) or isinstance(groups, bool)
            or groups <= 0 or x.shape[1] != weight.shape[0] or x.shape[1] % groups):
        return False
    if _dtype_in(x, ("float32",)) and not allow_reduced_precision():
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
        and str(bias.dtype) == str(x.dtype) and bias._storage_is_contiguous())


def conv_transpose2d_acl(x, weight, bias, stride, padding, output_padding,
                         dilation, groups):
    return ConvTranspose2dACL()(x, weight, bias, stride, padding,
                                output_padding, dilation, groups)


def bmm_acl(x1, x2, trans_a=False, trans_b=False):
    if trans_a and trans_b:
        x1 = _transpose_last_two(x1)
        return BmmACL(True)(x1, x2)
    if trans_a:
        return BmmACL(False, True)(x1, x2)
    return BmmACL(trans_b)(x1, x2)


def linear_bias_supported(x, weight, bias):
    if (
        not isinstance(x, jt.Var)
        or not isinstance(weight, jt.Var)
        or not isinstance(bias, jt.Var)
        or getattr(jt.flags, "amp_reg", 0)
    ):
        return False
    x_shape = x.shape
    w_shape = weight.shape
    b_shape = bias.shape
    if (
        len(x_shape) < 1
        or len(w_shape) != 2
        or len(b_shape) != 1
        or b_shape[0] != w_shape[0]
        or x_shape[-1] != w_shape[1]
        or w_shape[0] <= 0
        or w_shape[1] <= 0
    ):
        return False
    for size in x_shape:
        if size <= 0:
            return False
    dt = str(x.dtype)
    if dt not in _F16_F32_BF16:
        dt = _jittor_dtype_name(x.dtype)
        if dt not in _F16_F32_BF16:
            return False
    if str(weight.dtype) != dt and _jittor_dtype_name(weight.dtype) != dt:
        return False
    if str(bias.dtype) != dt and _jittor_dtype_name(bias.dtype) != dt:
        return False
    if dt == "bfloat16" and not supports_bfloat16():
        return False
    if dt == "float32" and not (supports_fp32_cube() or allow_reduced_precision()):
        return False
    return (
        x._storage_is_contiguous()
        and weight._storage_is_contiguous()
        and bias._storage_is_contiguous()
    )


def linear_bias_acl(x, weight, bias):
    global _LINEAR_BIAS_ACL
    if LinearBiasACL is _ORIG_LINEAR_BIAS_ACL:
        runner = _LINEAR_BIAS_ACL
        if runner is None:
            runner = _LINEAR_BIAS_ACL = LinearBiasACL()
    else:
        runner = LinearBiasACL()
    return runner(x, weight, bias)


def grid_sample_supported(input, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    return (soc_name().startswith("Ascend310P") and bool(jt.flags.no_grad)
            and mode == "bilinear" and padding_mode == "zeros" and align_corners is False
            and input.ndim == 4 and grid.ndim == 4
            and input.shape[0] == grid.shape[0] and grid.shape[-1] == 2
            and _dtype_in(input, ("float16", "float32"))
            and str(input.dtype) == str(grid.dtype)
            and all(int(size) > 0 for size in tuple(input.shape) + tuple(grid.shape)))


def grid_sample_acl(input, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    return GridSampler2DACL()(input, grid)


def matmul_acl(x1, x2, trans_a=False, trans_b=False):
    global _MATMUL_ACL_FALSE, _MATMUL_ACL_TRUE, _MATMUL_ACL_TRANS_A
    if trans_a and not trans_b and x1.ndim >= 2 and x2.ndim >= 2:
        if MatmulACL is _ORIG_MATMUL_ACL:
            runner = _MATMUL_ACL_TRANS_A
            if runner is None:
                runner = _MATMUL_ACL_TRANS_A = MatmulACL(False, True)
        else:
            runner = MatmulACL(False, True)
        return runner(x1, x2)
    if trans_a:
        x1 = _transpose_last_two(x1)
    if trans_b:
        if MatmulACL is _ORIG_MATMUL_ACL:
            runner = _MATMUL_ACL_TRUE
            if runner is None:
                runner = _MATMUL_ACL_TRUE = MatmulACL(True)
        else:
            runner = MatmulACL(True)
        return runner(x1, x2)
    if MatmulACL is _ORIG_MATMUL_ACL:
        runner = _MATMUL_ACL_FALSE
        if runner is None:
            runner = _MATMUL_ACL_FALSE = MatmulACL()
    else:
        runner = MatmulACL()
    if x1.ndim == 1 and x2.ndim == 1:
        return runner(x1.reshape((1, -1)), x2.reshape((-1, 1))).reshape((1,))
    if x1.ndim == 1:
        output_shape = x2.shape[:-2] + x2.shape[-1:]
        return runner(x1.reshape((1, -1)), x2).reshape(output_shape)
    if x2.ndim == 1:
        output_shape = x1.shape[:-1]
        return runner(x1, x2.reshape((-1, 1))).reshape(output_shape)
    return runner(x1, x2)


def _transpose_last_two(x):
    #: The core transpose op is a single aclnnPermute on this backend
    #: (the `transpose` row of `acl_ops` in `backends/acl/src/acl_op_exec.cc`),
    #: so there is nothing left for a CodeOp override to add here.
    axes = list(range(x.ndim))
    axes[-2], axes[-1] = axes[-1], axes[-2]
    return x.transpose(axes)


def resize_acl(input, size, mode="nearest", align_corners=False, tf_mode=False):
    if (mode == "bilinear" and soc_name().startswith("Ascend310P")
            and input.ndim == 4 and _dtype_in(input, ("float16", "float32"))
            and getattr(jt.flags, "no_grad", 0) and not tf_mode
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
    global _RELU_ACL
    if ReLUACL is _ORIG_RELU_ACL:
        runner = _RELU_ACL
        if runner is None:
            runner = _RELU_ACL = ReLUACL()
    else:
        runner = ReLUACL()
    return runner(x)


def leaky_relu(x, scale=0.01, inplace=False):
    return LeakyReLUACL()(x, scale)


def gelu_acl(x, approximate="none"):
    """CANN V2 preserves the requested exact or tanh algorithm and its gradient."""
    global _GELU_ACL
    if approximate not in ("none", "tanh"):
        return None
    if isinstance(x, jt.Var) and _dtype_in(x, _F16_F32_BF16):
        # Exact BF16 retains its existing path. New tanh admission is bounded
        # to the FP16/FP32 algorithms verified on the real ACL device.
        if approximate == "tanh" and _dtype_in(x, ("bfloat16",)):
            return None
        if GeluACL is _ORIG_GELU_ACL:
            runner = _GELU_ACL
            if runner is None:
                runner = _GELU_ACL = GeluACL()
        else:
            runner = GeluACL()
        return runner(x, approximate)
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

    global _CROSS_ENTROPY_ACL
    if (
        CrossEntropyLossACL is _ORIG_CROSS_ENTROPY_ACL
        and _ce_sanitize_available()
        and (ignore_index is None or isinstance(ignore_index, Integral))
        and int(output.shape[0]) <= 0x7FFFFFFF
    ):
        ignore_val = -1
        if ignore_index is not None:
            ign = int(ignore_index)
            if 0 <= ign < classes:
                ignore_val = ign
        runner = _CROSS_ENTROPY_ACL
        if runner is None:
            runner = _CROSS_ENTROPY_ACL = CrossEntropyLossACL()
        raw_loss, target_weight, denom = runner.sanitized(output, target, ignore_val)
        loss = raw_loss * target_weight
        if reduction == "sum":
            return loss.sum()
        if reduction == "mean":
            loss_sum = loss.sum()
            if denom.shape != loss_sum.shape:
                denom = denom.reshape(loss_sum.shape)
            return loss_sum / denom
        return loss.reshape(target_shape)

    # jittor gives an out-of-range label -- and one equal to ignore_index --
    # weight zero and keeps it out of the mean's denominator. aclnnCrossEntropy
    # Loss instead gathers with the raw label and faults the AI Core outside
    # [0, C), ignoreIndex included, so the label reaching it is masked to 0 and
    # the weighting is applied to the per-sample loss it returns.
    valid = jt.logical_and(target >= 0, target < classes)
    if ignore_index is not None:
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


def softmax_supported(x, log=False, zero_all_neg_inf=False, dim=None):
    return not zero_all_neg_inf


def softmax_acl(x, log=False, zero_all_neg_inf=False, dim=None):
    if zero_all_neg_inf:
        return None
    if dim is None:
        dim = 0 if x.ndim in (0, 1, 3) else 1
    if log:
        x = x.float32()
        m = jt.max(x, dim, keepdims=True)
        shifted = x - m
        return shifted - jt.log(jt.exp(shifted).sum(dim, keepdims=True))
    if SoftmaxACL is _ORIG_SOFTMAX_ACL and _SOFTMAX_TRY_FAST is not None:
        fast = _SOFTMAX_TRY_FAST(x, dim)
        if fast is not None:
            return fast
    return SoftmaxACL()(x, dim)


def _pool_pair(value):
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
