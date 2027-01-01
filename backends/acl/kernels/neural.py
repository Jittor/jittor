"""ACL neural-network kernels without Module or facade replacement."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import sys
from numbers import Integral

import jittor as jt
from .ops._code import ACL_FLOAT_DTYPES
from .ops.conv_op import ConvACL, ConvTranspose2dACL as _ConvTransposeACL
from .ops.bmm_op import BmmACL
import os
from ._soc import _LAZY_OPS, _lazy_op
from .ops.cross_entropy_loss_op import CrossEntropyLossACL
from .ops.gelu_op import GeluACL
from .ops.matmul_op import LinearBiasACL, MatmulACL, mapped_matmul
from .ops.upsample_op import UpsampleNearest2dACL, UpsampleBicubic2dACL, UpsampleBilinear2dACL
from .ops.relu_op import ReLUACL, LeakyReLUACL
from .ops.silu_op import SiLUACL, SwishACL, SwiGluACL
from .ops.softmax_op import LogSoftmaxACL, SoftmaxACL, ScaledMaskedSoftmaxACL
from .ops.pool_op import PoolACL, AdaptiveAvgPool2dACL, Avgpool3dACL, Maxpool3dACL
from .ops.rope_op import RotaryPositionEmbeddingACL

from ._soc import (
    soc_name,
    acl_float_ok,
    allow_reduced_precision,
    kernel_available,
    supports_bfloat16,
    supports_fp32_cube,
)

_ORIG_ROPE_ACL = (
    RotaryPositionEmbeddingACL
    if isinstance(RotaryPositionEmbeddingACL, type)
    and getattr(RotaryPositionEmbeddingACL, "__module__", "").endswith(".rope_op")
    else None
)
_ROPE_FAST = getattr(_ORIG_ROPE_ACL, "_fast_call", None)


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


def _parse_int_pair(v):
    if isinstance(v, Integral) and not isinstance(v, bool):
        iv = int(v)
        return iv, iv
    if (
        isinstance(v, (tuple, list))
        and len(v) == 2
        and all(isinstance(elem, Integral) and not isinstance(elem, bool) for elem in v)
    ):
        return int(v[0]), int(v[1])
    return None


def _try_patchify_conv2d_matmul(x, weight, bias, stride, padding, dilation, groups):
    """Exact matmul lowering for non-overlapping patchify Conv2d (kH*kW >= 16).

    CANN aclnnConvolutionBackward hits a severe (>1.4s) pathology on FP32
    non-overlapping large-stride patchify convolutions such as ViT Conv2d(3,
    768, k=16, s=16). When stride == kernel_size, padding == 0, dilation == 1,
    groups == 1, and H/W are exact multiples of kH/kW, the 2-D convolution is
    mathematically identical to reshaping patches into rows and calling a
    single GEMM, with bit-exact forward and backward gradients.
    """
    if (
        groups != 1
        or not isinstance(x, jt.Var)
        or not isinstance(weight, jt.Var)
        or x.ndim != 4
        or weight.ndim != 4
    ):
        return None
    s_pair = _parse_int_pair(stride)
    p_pair = _parse_int_pair(padding)
    d_pair = _parse_int_pair(dilation)
    if s_pair is None or p_pair is None or d_pair is None:
        return None
    sH, sW = s_pair
    pH, pW = p_pair
    dH, dW = d_pair
    if pH != 0 or pW != 0 or dH != 1 or dW != 1:
        return None
    C_out, C_in_w, kH, kW = (int(s) for s in weight.shape)
    if sH != kH or sW != kW or kH * kW < 16:
        return None
    N, C_in, H, W = (int(s) for s in x.shape)
    if C_in != C_in_w or N <= 0 or C_in <= 0 or C_out <= 0 or H <= 0 or W <= 0:
        return None
    if (H % kH) != 0 or (W % kW) != 0:
        return None
    dt = _jittor_dtype_name(x.dtype)
    if dt not in _F16_F32_BF16 or _jittor_dtype_name(weight.dtype) != dt:
        return None
    if dt == "bfloat16" and not supports_bfloat16():
        return None
    if dt == "float32" and not (supports_fp32_cube() or allow_reduced_precision()):
        return None
    if bias is not None:
        if (
            not isinstance(bias, jt.Var)
            or bias.ndim != 1
            or int(bias.shape[0]) != C_out
            or _jittor_dtype_name(bias.dtype) != dt
        ):
            return None
    oH, oW = H // kH, W // kW
    x_c = x if x._storage_is_contiguous() else x.contiguous()
    w_c = weight if weight._storage_is_contiguous() else weight.contiguous()
    x_patches = (
        x_c.reshape((N, C_in, oH, kH, oW, kW))
        .permute((0, 2, 4, 1, 3, 5))
        .reshape((N * oH * oW, C_in * kH * kW))
    )
    w_mat = w_c.reshape((C_out, C_in * kH * kW))
    if bias is not None:
        b_c = bias if bias._storage_is_contiguous() else bias.contiguous()
        y_mat = jt.nn.linear(x_patches, w_mat, b_c)
    else:
        y_mat = jt.nn.matmul_transpose(x_patches, w_mat)
    return y_mat.reshape((N, oH, oW, C_out)).permute((0, 3, 1, 2))


def conv_acl(
    x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, _depthwise_fast_path=True
):
    global _CONV_ACL
    if ConvACL is _ORIG_CONV_ACL:
        fast = _try_patchify_conv2d_matmul(x, weight, bias, stride, padding, dilation, groups)
        if fast is not None:
            return fast
        runner = _CONV_ACL
        if runner is None:
            runner = _CONV_ACL = ConvACL()
    else:
        runner = ConvACL()
    return runner(x, weight, bias, stride, padding, dilation, groups)


def _conv3d_single_patch_gemm_acl(x, weight, stride, padding, dilation, groups):
    """Reduce single-patch non-overlapping 3D patch-embedding conv to 2D GEMM on 910B.

    Matches ViT patch embeddings where ``x`` has shape ``[N, C, kd, kh, kw]``
    and ``weight`` has shape ``[OC, C, kd, kh, kw]`` with ``stride == kernel``,
    zero padding, unit dilation, and ``groups == 1``.
    """
    if (
        not soc_name().startswith("Ascend910B")
        or not jt.flags.no_grad
        or jt.flags.amp_reg
        or groups != 1
        or x.ndim != 5
        or weight.ndim != 5
    ):
        return None
    x_dt = _jittor_dtype_name(x.dtype)
    if x_dt not in ("float16", "bfloat16") or x_dt != _jittor_dtype_name(weight.dtype):
        return None
    if x_dt == "bfloat16" and not supports_bfloat16():
        return None
    stride_t = (int(stride), int(stride), int(stride)) if isinstance(stride, Integral) else tuple(int(v) for v in stride)
    pad_t = (int(padding), int(padding), int(padding)) if isinstance(padding, Integral) else tuple(int(v) for v in padding)
    dil_t = (int(dilation), int(dilation), int(dilation)) if isinstance(dilation, Integral) else tuple(int(v) for v in dilation)
    if pad_t != (0, 0, 0) or dil_t != (1, 1, 1):
        return None
    x_shape = tuple(int(d) for d in x.shape)
    w_shape = tuple(int(d) for d in weight.shape)
    if min(*x_shape, *w_shape) <= 0:
        return None
    if x_shape[1] != w_shape[1] or x_shape[2:] != w_shape[2:] or stride_t != w_shape[2:]:
        return None
    if not (x._storage_is_contiguous() and weight._storage_is_contiguous()):
        return None
    from jittor._runtime.dispatch import dispatch_context
    if dispatch_context(x).backend != "acl" or dispatch_context(weight).backend != "acl":
        return None
    x_dev = getattr(x, "device_id", None)
    w_dev = getattr(weight, "device_id", None)
    if x_dev is not None and w_dev is not None and int(x_dev) >= 0 and int(w_dev) >= 0 and int(x_dev) != int(w_dev):
        return None
    n, oc = x_shape[0], w_shape[0]
    k_dim = x_shape[1] * x_shape[2] * x_shape[3] * x_shape[4]
    y = jt.nn.matmul_transpose(x.reshape((n, k_dim)), weight.reshape((oc, k_dim)))
    return y.reshape((n, oc, 1, 1, 1))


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
    fast = _conv3d_single_patch_gemm_acl(x, weight, stride, padding, dilation, groups)
    if fast is not None:
        return fast
    return ConvACL()(x, weight, None, stride, padding, dilation, groups)


def _conv_transpose_supported(x, weight, bias, stride, padding, output_padding,
                              dilation, groups, dims):
    soc = soc_name()
    is_310p = soc.startswith("Ascend310P")
    is_910b = soc.startswith("Ascend910B")
    if (not (is_310p or is_910b)
            or (is_310p and (dims == 3 or not jt.flags.no_grad))
            or (not jt.flags.no_grad and not kernel_available("ConvTranspose2dBackward"))
            or x.ndim != dims + 2 or weight.ndim != dims + 2
            or not _dtype_in(x, _F16_F32_BF16)
            or (_dtype_in(x, ("bfloat16",)) and not supports_bfloat16())
            or str(weight.dtype) != str(x.dtype)
            or any(int(size) <= 0 for size in tuple(x.shape) + tuple(weight.shape))
            or not isinstance(groups, Integral) or isinstance(groups, bool)
            or groups <= 0 or x.shape[1] != weight.shape[0] or x.shape[1] % groups):
        return False
    if _dtype_in(x, ("float32",)) and not (supports_fp32_cube() or allow_reduced_precision()):
        return False
    for values in (stride, padding, output_padding, dilation):
        if (not isinstance(values, (tuple, list)) or len(values) != dims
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
        and str(bias.dtype) == str(x.dtype))


def conv_transpose2d_supported(x, weight, bias, stride, padding, output_padding,
                               dilation, groups):
    return _conv_transpose_supported(
        x, weight, bias, stride, padding, output_padding, dilation, groups, 2)


def _volume_output_padding(x, weight, output_shape, stride, padding, dilation):
    # The shared 3-D frontend passes the requested spatial shape so backends
    # implementing the input gradient of a convolution can use it directly.
    if x.ndim != 5 or weight.ndim != 5:
        return None
    for values in (output_shape, stride, padding, dilation):
        if (not isinstance(values, (tuple, list)) or len(values) != 3
                or any(not isinstance(v, Integral) or isinstance(v, bool) for v in values)):
            return None
    return tuple(
        out - ((size - 1) * step - 2 * pad + dil * (kernel - 1) + 1)
        for out, size, kernel, step, pad, dil in zip(
            output_shape, x.shape[2:], weight.shape[2:], stride, padding, dilation)
    )


def conv_transpose3d_supported(x, weight, output_shape, stride, padding, dilation, groups):
    out_pad = _volume_output_padding(x, weight, output_shape, stride, padding, dilation)
    return out_pad is not None and _conv_transpose_supported(
        x, weight, None, stride, padding, out_pad, dilation, groups, 3)


def _conv_transpose_acl(x, weight, bias, stride, padding, output_padding,
                         dilation, groups):
    x_c = x if x._storage_is_contiguous() else x.contiguous()
    w_c = weight if weight._storage_is_contiguous() else weight.contiguous()
    b_c = None if bias is None else (bias if bias._storage_is_contiguous() else bias.contiguous())
    # The native Conv2d/ConvTranspose2dBackward runners accept NCHW and
    # NCDHW. Both directions use the length of the spatial attributes.
    return _ConvTransposeACL()(x_c, w_c, b_c, stride, padding,
                               output_padding, dilation, groups)


def conv_transpose2d_acl(x, weight, bias, stride, padding, output_padding,
                         dilation, groups):
    return _conv_transpose_acl(x, weight, bias, stride, padding, output_padding,
                               dilation, groups)


def conv_transpose3d_acl(x, weight, output_shape, stride, padding, dilation, groups):
    # Bias and its rounding belong to nn.functional.conv_transpose3d.
    out_pad = _volume_output_padding(x, weight, output_shape, stride, padding, dilation)
    if out_pad is None:
        raise ValueError("ACL conv_transpose3d requires three spatial dimensions")
    return _conv_transpose_acl(x, weight, None, stride, padding, out_pad, dilation, groups)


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
    return True


def linear_bias_acl(x, weight, bias):
    global _LINEAR_BIAS_ACL
    if LinearBiasACL is _ORIG_LINEAR_BIAS_ACL:
        runner = _LINEAR_BIAS_ACL
        if runner is None:
            runner = _LINEAR_BIAS_ACL = LinearBiasACL()
    else:
        runner = LinearBiasACL()
    return runner(x, weight, bias)


def addmm_supported(mat1, mat2, bias):
    if (
        not isinstance(mat1, jt.Var)
        or not isinstance(mat2, jt.Var)
        or not isinstance(bias, jt.Var)
        or getattr(jt.flags, "amp_reg", 0)
    ):
        return False
    m1_shape = mat1.shape
    m2_shape = mat2.shape
    b_shape = bias.shape
    if (
        len(m1_shape) != 2
        or len(m2_shape) != 2
        or len(b_shape) != 1
        or m1_shape[1] != m2_shape[0]
        or b_shape[0] != m2_shape[1]
        or m1_shape[0] <= 0
        or m1_shape[1] <= 0
        or m2_shape[1] <= 0
    ):
        return False
    dt = str(mat1.dtype)
    if dt not in _F16_F32_BF16:
        dt = _jittor_dtype_name(mat1.dtype)
        if dt not in _F16_F32_BF16:
            return False
    if str(mat2.dtype) != dt and _jittor_dtype_name(mat2.dtype) != dt:
        return False
    if str(bias.dtype) != dt and _jittor_dtype_name(bias.dtype) != dt:
        return False
    if dt == "bfloat16" and not supports_bfloat16():
        return False
    if dt == "float32" and not (supports_fp32_cube() or allow_reduced_precision()):
        return False
    return True


def addmm_acl(mat1, mat2, bias):
    return mapped_matmul(mat1, mat2, False, False, bias=bias)


def grid_sample_supported(input, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    soc = soc_name()
    is_310p = soc.startswith("Ascend310P")
    is_910b = soc.startswith("Ascend910B")
    if not (is_310p or is_910b):
        return False
    if is_310p and (not bool(jt.flags.no_grad) or mode != "bilinear"
                    or padding_mode != "zeros" or align_corners is not False
                    or _dtype_in(input, ("bfloat16",))):
        return False
    return (mode in ("bilinear", "nearest")
            and padding_mode in ("zeros", "border", "reflection")
            and isinstance(align_corners, bool)
            and input.ndim == 4 and grid.ndim == 4
            and input.shape[0] == grid.shape[0] and grid.shape[-1] == 2
            and _dtype_in(input, _F16_F32_BF16)
            and str(input.dtype) == str(grid.dtype)
            and all(int(size) > 0 for size in tuple(input.shape) + tuple(grid.shape)))


def grid_sample_acl(input, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    return _lazy_op('grid_sample_op', 'GridSampler2DACL')()(input, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)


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
    soc = soc_name()
    if (mode == "bilinear" and (soc.startswith("Ascend310P") or soc.startswith("Ascend910B"))
            and input.ndim == 4 and _dtype_in(input, _F16_F32_BF16)
            and (not _dtype_in(input, ("bfloat16",)) or supports_bfloat16())
            and (soc.startswith("Ascend910B") or getattr(jt.flags, "no_grad", 0))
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
        if _dtype_in(x, ("bfloat16",)) and not supports_bfloat16():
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
    out_dt = _jittor_dtype_name(output.dtype)
    if out_dt not in _F16_F32_BF16 or (out_dt == "bfloat16" and not supports_bfloat16()):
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
    if target.ndim != 1:
        target = target.reshape((-1,))
    if int(target.shape[0]) != int(output.shape[0]):
        return None

    rows = int(output.shape[0])
    # Implicitly replacing `cross_entropy(linear(x, w), target)` would bypass
    # the intermediate `logits` Var and break `jt.grad(loss, logits)` /
    # `torch.autograd.grad(loss, logits)` or post-call `logits.retain_grad()` /
    # hooks. Require explicit opt-in via `JT_ACL_FUSED_LINEAR_CE=1` or the
    # explicit `jittor.kernels.fused_linear_cross_entropy` API.
    if (rows >= 4096 and classes >= 65536
            and not getattr(jt.flags, "no_grad", 0)
            and os.environ.get("JT_ACL_FUSED_LINEAR_CE", "0") == "1"
            and not jt.core.graph_capture_active()
            and not jt.core._state_capture_active()
            and not getattr(output, "_torch_retains_grad", False)
            and not getattr(output, "_retains_grad", False)
            and not getattr(output, "_jittor_gradient_hooks", None)
            and not getattr(output, "_torch_hooks", None)
            and not getattr(output, "_hooks", None)):
        extract = getattr(jt.core, "_try_extract_acl_linear_ce_inputs", None)
        if extract is not None:
            extracted = extract(output)
            if extracted is not None:
                h_lin, w_lin, trans_b = extracted
                return _lazy_op('fused_linear_ce', 'fused_chunked_linear_ce')(
                    h_lin, w_lin, trans_b, target, target_shape,
                    ignore_index, reduction, out_dt, chunk_size=1024,
                )

    # jittor gives an out-of-range label -- and one equal to ignore_index --
    # weight zero and keeps it out of the mean's denominator. aclnnCrossEntropy
    # Loss instead gathers with the raw label and faults the AI Core outside
    # [0, C), ignoreIndex included, so the label reaching it is masked to 0 and
    # the weighting is applied to the per-sample loss it returns.
    valid = jt.logical_and(target >= 0, target < classes)
    # Out-of-range integer sentinels are already excluded. In particular,
    # comparing an int64 target to a negative scalar also stages a cast.
    if ignore_index is not None and (
            not isinstance(ignore_index, int) or 0 <= ignore_index < classes):
        valid = jt.logical_and(valid, target != ignore_index)
    # jittor's frontend accepts either label width, but aclnn's
    # CrossEntropyLoss takes DT_INT64 only: CANN 9.0.0 rejects a DT_INT32
    # target with AclNN_Parameter_Error. The mask is applied in the target's
    # own width and the result is widened before it reaches the aclnn op.
    in_range = (target * valid.cast(target.dtype)).cast("int64")
    target_weight = valid.float32()
    raw_loss = CrossEntropyLossACL()(output, in_range)
    if out_dt != "float32":
        raw_loss = raw_loss.float32()
    loss = raw_loss * target_weight
    if reduction == "sum":
        res = jt.ops.reduce(loss, "add", (0,), False)
    elif reduction == "mean":
        res = jt.ops.reduce(loss, "add", (0,), False) / jt.ops.reduce(target_weight, "add", (0,), False)
    else:
        res = loss.reshape(target_shape)
    return res.cast(out_dt) if out_dt != "float32" else res


def _silu_acl(x, inplace=False):
    if isinstance(x, jt.Var) and _dtype_in(x, _F16_F32_BF16):
        if _jittor_dtype_name(x.dtype) == "bfloat16":
            return SwishACL()(x)
        return SiLUACL()(x)
    return None


def _silu_and_mul_acl(x):
    if (
        (getattr(jt.flags, "no_grad", 0) or kernel_available("SwiGluBackward"))
        and isinstance(x, jt.Var)
        and _dtype_in(x, _F16_F32_BF16)
        and (x.ndim > 0)
        and (int(x.shape[-1]) > 0)
        and (int(x.shape[-1]) % 2 == 0)
    ):
        return SwiGluACL()(x, -1)
    return None


def _silu_and_mul_split_acl(gate, value):
    """Fuse ``silu(gate) * value`` into ``aclnnSwiGlu`` when they are the two halves of a last-dim split."""
    no_grad = bool(getattr(jt.flags, "no_grad", 0))
    if not (no_grad or kernel_available("SwiGluBackward")):
        return None
    if getattr(jt.flags, "amp_reg", 0):
        return None
    if not (isinstance(gate, jt.Var) and isinstance(value, jt.Var)):
        return None
    if gate.placement_backend != 2 or value.placement_backend != 2:
        return None
    if gate.dtype != value.dtype or not _dtype_in(gate, _F16_F32_BF16):
        return None
    shape = tuple(int(s) for s in gate.shape)
    if len(shape) < 2 or shape != tuple(int(s) for s in value.shape) or any(s <= 0 for s in shape):
        return None
    if not no_grad:
        if getattr(gate, "retains_grad", False) or getattr(value, "retains_grad", False):
            return None
        if gate.is_stop_grad() != value.is_stop_grad():
            return None
    width = shape[-1]
    expected_base_shape = shape[:-1] + (2 * width,)

    pair = getattr(gate, "_jt_chunk2_pair", None)
    if pair is not None:
        base, base_ptr, base_ver, gate_ptr, val_ptr, val_ver, axis = pair
        if (axis == len(shape) - 1
                and gate.var_ptr == gate_ptr
                and base.var_ptr == base_ptr
                and base._saved_storage_version() == base_ver
                and value.var_ptr == val_ptr
                and value._saved_storage_version() == val_ver
                and base.dtype == gate.dtype
                and tuple(int(s) for s in base.shape) == expected_base_shape):
            if not no_grad and base.is_stop_grad() != gate.is_stop_grad():
                return None
            return SwiGluACL()(base, -1)

    if not gate._storage_is_contiguous() and not value._storage_is_contiguous():
        owner = gate._view_base_object()
        other = value._view_base_object()
        if (owner is not None and other is not None
                and owner.var_ptr == other.var_ptr
                and owner.dtype == gate.dtype
                and owner._storage_is_contiguous()
                and tuple(int(s) for s in owner.shape) == expected_base_shape
                and gate._storage_offset() == 0
                and value._storage_offset() == width):
            strides = tuple(gate._storage_strides())
            if strides == tuple(value._storage_strides()) and strides[-1] == 1:
                expected = 2 * width
                ok = True
                for dim_sz, st in reversed(tuple(zip(shape[:-1], strides[:-1]))):
                    if dim_sz > 1 and st != expected:
                        ok = False
                        break
                    expected *= dim_sz
                if ok:
                    if not no_grad and owner.is_stop_grad() != gate.is_stop_grad():
                        return None
                    return SwiGluACL()(owner, -1)
    return None


def dropout_acl(x, p=0.5, is_train=False):
    if not is_train or not isinstance(x, jt.Var):
        return None
    prob = float(p)
    if not (0.0 < prob < 1.0):
        return None
    if x.ndim <= 0 or int(x.numel()) <= 0 or not _dtype_in(x, _F16_F32_BF16):
        return None
    slot = None
    step_capture = sys.modules.get("jittor._runtime.step_capture")
    if step_capture is not None and step_capture.active():
        if (not step_capture.can_use_live_rng()
                or not _lazy_op('dropout_op', 'ascendc_live_rng_supported')(x, prob, True)):
            return None
        slot = step_capture.live_rng_slot()
        if slot is None:
            return None
    return _lazy_op('dropout_op', 'DropoutACL')()(x, prob, True, _live_rng_slot=slot)


def softmax_supported(x, log=False, zero_all_neg_inf=False, dim=None):
    return not zero_all_neg_inf


def softmax_acl(x, log=False, zero_all_neg_inf=False, dim=None):
    if zero_all_neg_inf:
        return None
    if dim is None:
        dim = 0 if x.ndim in (0, 1, 3) else 1
    if log:
        dt = _jittor_dtype_name(x.dtype)
        if (
            dt in ("float32", "float16", "bfloat16")
            and x.ndim > 0
            and int(x.numel()) > 0
            and kernel_available("LogSoftmax")
            and (getattr(jt.flags, "no_grad", 0) or kernel_available("LogSoftmaxBackward"))
        ):
            if dt == "bfloat16" and soc_name().startswith("Ascend310P"):
                return LogSoftmaxACL()(x.float32(), int(dim)).cast(dt)
            return LogSoftmaxACL()(x, int(dim))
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
    dtype_name = _jittor_dtype_name(x.dtype)
    if dtype_name not in ("float16", "float32", "bfloat16"):
        return False
    if _jittor_dtype_name(freq_cos.dtype) != dtype_name or _jittor_dtype_name(freq_sin.dtype) != dtype_name:
        return False
    width = x_shape[-1]
    align = 64 if soc_name().startswith("Ascend310P") else (16 if dtype_name == "float32" else 32)
    if width > 1024 or (width % align) != 0:
        return False
    if cos_shape[3] != width:
        return False
    # CANN RotaryPositionEmbedding requires BNSD (B,1,S,D), BSND/SBND (B,S,1,D),
    # or exact full-shape (B,N,S,D) cos/sin; broadcasting S crashes CANN.
    # When cos/sin has batch==1 while x has batch==B > 1 (shared broadcast
    # rotary tables), expand the tiny (1,1,S,D)/(1,S,1,D) table to B once
    # (cached across layers) so all Q/K heads hit the fused CANN RoPE kernel.
    batch_ok = cos_shape[0] == x_shape[0] or cos_shape[0] == 1
    is_bnsd = batch_ok and cos_shape[1] == 1 and cos_shape[2] == x_shape[2]
    is_bsnd = batch_ok and cos_shape[1] == x_shape[1] and cos_shape[2] == 1
    is_full = cos_shape == x_shape
    if not (is_bnsd or is_bsnd or is_full):
        return False
    if not getattr(jt.flags, "no_grad", 0):
        # CANN 8.5 RotaryPositionEmbeddingGrad (RopeHalfGradSelectLayout) rejects
        # BNSD when 1 < S <= B (and full-shape with 1 < S <= B if N == 1).
        if is_bnsd and x_shape[2] > 1 and x_shape[2] <= x_shape[0]:
            return False
        if is_full and not is_bsnd and x_shape[2] > 1 and x_shape[2] <= x_shape[0]:
            return False
    return True


def _prepare_rope_table_bsnd(t, batch_size):
    """Convert BNSD (1/B, 1, S, D) rotary table to contiguous BSND (B, S, 1, D)."""
    shape = tuple(t.shape)
    eff_batch = 1 if (shape[0] == 1 and getattr(jt.flags, "no_grad", 0) and not soc_name().startswith("Ascend310P")) else batch_size
    target = (eff_batch, shape[2], 1, shape[3])
    bsnd = t.transpose(1, 2)
    if int(bsnd.shape[0]) != eff_batch:
        bsnd = bsnd.broadcast(target)
    return bsnd.contiguous()


def _expand_rope_batch(t, batch_size):
    shape = tuple(t.shape)
    if shape[0] == batch_size:
        return t
    # Ascend 910B aclnnRotaryPositionEmbedding broadcasts batch=1 cos/sin natively
    # in inference with exact 0.0 diff, avoiding any contiguous copy.
    if shape[0] == 1 and getattr(jt.flags, "no_grad", 0) and not soc_name().startswith("Ascend310P"):
        return t
    target = (batch_size, shape[1], shape[2], shape[3])
    return t.broadcast(target).contiguous()


def _run_rope_acl(x, cos, sin):
    if (
        RotaryPositionEmbeddingACL is _ORIG_ROPE_ACL
        and _ROPE_FAST is not None
        and not soc_name().startswith("Ascend310P")
        and (getattr(jt.flags, "no_grad", 0) or kernel_available("RotaryPositionEmbeddingGrad"))
    ):
        return _ROPE_FAST(x, cos, sin)
    return RotaryPositionEmbeddingACL()(x, cos, sin)


def rope_acl(xq, xk, freqs_cis=None, freq_sin=None, freq_cos=None):
    if freqs_cis is not None:
        freq_cos, freq_sin = freqs_cis[..., 0], freqs_cis[..., 1]
    if freq_cos is None or freq_sin is None:
        return None
    if (
        not getattr(jt.flags, "no_grad", 0)
        and soc_name().startswith("Ascend310P")
        and (
            _jittor_dtype_name(xq.dtype) not in ("float32", "bfloat16")
            or _jittor_dtype_name(xk.dtype) not in ("float32", "bfloat16")
        )
    ):
        return None
    if not (
        _rotary_supported(xq, freq_cos, freq_sin) and _rotary_supported(xk, freq_cos, freq_sin)
    ):
        return None
    batch_size = int(xq.shape[0])
    cos_q = _expand_rope_batch(freq_cos, batch_size)
    sin_q = _expand_rope_batch(freq_sin, batch_size)
    if int(xk.shape[0]) == batch_size:
        cos_k, sin_k = cos_q, sin_q
    else:
        cos_k = _expand_rope_batch(freq_cos, int(xk.shape[0]))
        sin_k = _expand_rope_batch(freq_sin, int(xk.shape[0]))
    return (
        _run_rope_acl(xq, cos_q, sin_q),
        _run_rope_acl(xk, cos_k, sin_k),
    )


def neox_rope_acl(x, cos, sin):
    if not (isinstance(x, jt.Var) and isinstance(cos, jt.Var) and isinstance(sin, jt.Var)):
        return None
    if x.ndim != 4 or cos.ndim > 4 or sin.ndim > 4:
        return None
    if cos.ndim < 4:
        cos = cos.reshape((1,) * (4 - cos.ndim) + tuple(cos.shape))
    if sin.ndim < 4:
        sin = sin.reshape((1,) * (4 - sin.ndim) + tuple(sin.shape))
    if (
        not getattr(jt.flags, "no_grad", 0)
        and soc_name().startswith("Ascend310P")
        and _jittor_dtype_name(x.dtype) not in ("float32", "bfloat16")
    ):
        return None
    # Zero-copy BSND fast path: transformer layers pass x = q_bsnd.transpose(1, 2)
    # (non-contiguous BNSD view of contiguous BSND) with cos/sin (1/B, 1, S, D).
    # Running RotaryPositionEmbedding natively in BSND eliminates 2x contiguous
    # copies per layer in forward and backward and chains directly into BSND FA.
    if (
        tuple(cos.shape)[1] == 1
        and tuple(cos.shape)[2] == int(x.shape[2])
        and tuple(sin.shape) == tuple(cos.shape)
        and not soc_name().startswith("Ascend310P")
    ):
        axes = x._transpose_view_axes()
        if len(axes) == 4 and axes[0] == 0 and axes[1] == 2 and axes[2] == 1 and axes[3] == 3:
            cand = x.transpose(1, 2)
            x_bsnd = cand if cand._storage_is_contiguous() else None
            if x_bsnd is not None:
                batch_size = int(x_bsnd.shape[0])
                cos_bsnd = _prepare_rope_table_bsnd(cos, batch_size)
                sin_bsnd = _prepare_rope_table_bsnd(sin, batch_size)
                if _rotary_supported(x_bsnd, cos_bsnd, sin_bsnd):
                    return _run_rope_acl(x_bsnd, cos_bsnd, sin_bsnd).transpose(1, 2)
    if not _rotary_supported(x, cos, sin):
        return None
    batch_size = int(x.shape[0])
    cos = _expand_rope_batch(cos, batch_size)
    sin = _expand_rope_batch(sin, batch_size)
    return _run_rope_acl(x, cos, sin)


def avg_pool3d_acl(x, kernel_size, stride, padding, ceil_mode, count_include_pad):
    if (x.ndim != 5 or not kernel_available("Avgpool3d")
            or (not getattr(jt.flags, "no_grad", 0) and not kernel_available("Avgpool3dBackward"))
            or not _dtype_in(x, _F16_F32_BF16)
            or (_dtype_in(x, ("bfloat16",)) and not supports_bfloat16())):
        return None
    return Avgpool3dACL.apply(x, kernel_size, stride, padding, ceil_mode, count_include_pad)


def max_pool3d_acl(x, kernel_size, stride, padding, dilation, return_indices, ceil_mode):
    if (x.ndim != 5 or not kernel_available("Maxpool3d")
            or (not getattr(jt.flags, "no_grad", 0) and not kernel_available("Maxpool3dBackward"))
            or not _dtype_in(x, _F16_F32_BF16)
            or (_dtype_in(x, ("bfloat16",)) and not supports_bfloat16())):
        return None
    return Maxpool3dACL.apply(x, kernel_size, stride, padding, dilation, ceil_mode, return_indices)


def adaptive_avg_pool2d_acl(x, output_size):
    return AdaptiveAvgPool2dACL()(x, output_size)


def _acl_act_ok(x):
    return acl_float_ok(x, jt.Var, _jittor_dtype_name)


def mish_acl(x):
    if _acl_act_ok(x):
        return _lazy_op('activation_op', 'MishACL')()(x)
    return None


def logsigmoid_acl(x):
    if _acl_act_ok(x):
        return _lazy_op('activation_op', 'LogSigmoidACL')()(x)
    return None


def softplus_acl(x, beta=1.0, threshold=20.0):
    if _acl_act_ok(x):
        return _lazy_op('activation_op', 'SoftplusACL')()(x, beta=beta, threshold=threshold)
    return None


def selu_acl(x):
    if _acl_act_ok(x):
        return _lazy_op('activation_op', 'SeluACL')()(x)
    return None


def elu_acl(x, alpha=1.0):
    if _acl_act_ok(x):
        return _lazy_op('activation_op', 'EluACL')()(x, alpha=alpha)
    return None


def celu_acl(x, alpha=1.0):
    if _acl_act_ok(x) and float(alpha) != 0.0:
        return _lazy_op('activation_op', 'CeluACL')()(x, alpha=alpha)
    return None


def hardswish_acl(x):
    if _acl_act_ok(x):
        return _lazy_op('activation_op', 'HardswishACL')()(x)
    return None


def hardsigmoid_acl(x):
    if _acl_act_ok(x):
        return _lazy_op('activation_op', 'HardsigmoidACL')()(x)
    return None


def hardtanh_acl(x, min_val=-1.0, max_val=1.0):
    if _acl_act_ok(x):
        lo = float(min_val)
        hi = float(max_val)
        if lo == lo and hi == hi and lo <= hi:
            return _lazy_op('activation_op', 'HardtanhACL')()(x, min_val=lo, max_val=hi)
    return None


def prelu_acl(x, weight):
    if (
        _acl_act_ok(x)
        and isinstance(weight, jt.Var)
        and weight.ndim <= 1
        and _jittor_dtype_name(weight.dtype) == _jittor_dtype_name(x.dtype)
        and (weight.numel() == 1 or (x.ndim >= 2 and weight.numel() == int(x.shape[1])))
    ):
        return _lazy_op('activation_op', 'PreluACL').apply(x, weight)
    return None


def glu_acl(x, dim=-1):
    if _acl_act_ok(x) and x.ndim >= 1:
        axis = int(dim)
        if axis < 0:
            axis += int(x.ndim)
        if 0 <= axis < int(x.ndim) and int(x.shape[axis]) % 2 == 0:
            return _lazy_op('activation_op', 'GluACL')()(x, dim=axis)
    return None


def binary_cross_entropy_acl(input, target, weight=None, reduction="mean"):
    if (
        _acl_act_ok(input)
        and isinstance(target, jt.Var)
        and tuple(int(s) for s in input.shape) == tuple(int(s) for s in target.shape)
        and _jittor_dtype_name(input.dtype) == _jittor_dtype_name(target.dtype)
        and reduction in ("none", "mean", "sum")
        and target.is_stop_grad()
    ):
        if weight is not None:
            if (
                not isinstance(weight, jt.Var)
                or not weight.is_stop_grad()
                or _jittor_dtype_name(weight.dtype) != _jittor_dtype_name(input.dtype)
                or tuple(int(s) for s in weight.shape) != tuple(int(s) for s in input.shape)
            ):
                return None
        return _lazy_op('loss_op', 'BinaryCrossEntropyACL').apply(input, target, weight, reduction)
    return None


def bce_with_logits_acl(output, target, weight=None, pos_weight=None, reduction="mean"):
    if (
        _acl_act_ok(output)
        and isinstance(target, jt.Var)
        and tuple(int(s) for s in output.shape) == tuple(int(s) for s in target.shape)
        and _jittor_dtype_name(output.dtype) == _jittor_dtype_name(target.dtype)
        and reduction in ("none", "mean", "sum")
        and target.is_stop_grad()
    ):
        if weight is not None:
            if (
                not isinstance(weight, jt.Var)
                or not weight.is_stop_grad()
                or _jittor_dtype_name(weight.dtype) != _jittor_dtype_name(output.dtype)
            ):
                return None
        if pos_weight is not None:
            if (
                not isinstance(pos_weight, jt.Var)
                or not pos_weight.is_stop_grad()
                or _jittor_dtype_name(pos_weight.dtype) != _jittor_dtype_name(output.dtype)
            ):
                return None
        return _lazy_op('loss_op', 'BCEWithLogitsACL').apply(output, target, weight, pos_weight, reduction)
    return None


def smooth_l1_loss_acl(y_true, y_pred, reduction="mean", beta=1.0):
    if (
        _acl_act_ok(y_true)
        and isinstance(y_pred, jt.Var)
        and tuple(int(s) for s in y_true.shape) == tuple(int(s) for s in y_pred.shape)
        and _jittor_dtype_name(y_true.dtype) == _jittor_dtype_name(y_pred.dtype)
        and reduction in ("none", "mean", "sum")
        and float(beta) > 0.0
    ):
        return _lazy_op('loss_op', 'SmoothL1LossACL').apply(y_true, y_pred, reduction, float(beta))
    return None


def nll_loss_acl(output, target, weight=None, ignore_index=-100, reduction="mean"):
    if (
        _acl_act_ok(output)
        and isinstance(target, jt.Var)
        and output.ndim == 2
        and target.ndim == 1
        and int(output.shape[0]) == int(target.shape[0])
        and int(output.shape[1]) > 0
        and _dtype_in(target, _INT32_INT64)
        and reduction in ("none", "mean", "sum")
    ):
        if weight is not None:
            if (
                not isinstance(weight, jt.Var)
                or not weight.is_stop_grad()
                or weight.ndim != 1
                or int(weight.shape[0]) != int(output.shape[1])
                or _jittor_dtype_name(weight.dtype) != _jittor_dtype_name(output.dtype)
            ):
                return None
        nll_cls = _lazy_op('loss_op', 'NLLLossACL')
        fast = getattr(nll_cls, "_acl_fast_emit", None)
        if fast is not None and (getattr(jt.flags, "no_grad", 0) or output.is_stop_grad()):
            return fast(output, target, weight, int(ignore_index), reduction)
        return nll_cls.apply(output, target, weight, int(ignore_index), reduction)
    return None


def torch_cross_entropy_acl(output, target, weight=None, ignore_index=-100, reduction="mean"):
    """Single-op ACL cross_entropy via LogSoftmax + NLLLoss (PyTorch ignore_index semantics)."""
    if (
        not _acl_act_ok(output)
        or not isinstance(target, jt.Var)
        or output.ndim != 2
        or target.ndim != 1
        or int(output.shape[0]) != int(target.shape[0])
        or int(output.shape[0]) <= 0
        or int(output.shape[1]) <= 0
        or not _dtype_in(target, _INT32_INT64)
        or reduction not in ("none", "mean", "sum")
    ):
        return None
    if weight is not None:
        if (
            not isinstance(weight, jt.Var)
            or not weight.is_stop_grad()
            or weight.ndim != 1
            or int(weight.shape[0]) != int(output.shape[1])
            or _jittor_dtype_name(weight.dtype) != _jittor_dtype_name(output.dtype)
        ):
            return None
    from .ops.loss_op import CrossEntropyNLLACL
    fast = getattr(CrossEntropyNLLACL, "_acl_fast_emit", None)
    if fast is not None and (getattr(jt.flags, "no_grad", 0) or output.is_stop_grad()):
        return fast(output, target, weight, int(ignore_index), reduction)
    # For large unweighted training logits (>8M elements, e.g. large-vocab LLM
    # heads), defer to cross_entropy_loss_acl (aclnnCrossEntropyLoss) whose fused
    # backward avoids materializing an extra [N, C] d_log_prob HBM buffer.
    if weight is None and int(output.shape[0]) * int(output.shape[1]) > 8_000_000:
        return None
    return CrossEntropyNLLACL.apply(output, target, weight, int(ignore_index), reduction)


def logsumexp_acl(x, dim, keepdim=False):
    if not _acl_act_ok(x) or x.ndim < 1:
        return None
    dims_raw = [dim] if isinstance(dim, int) else list(dim)
    if not dims_raw:
        return None
    nd = int(x.ndim)
    norm_dims = []
    seen = set()
    for d in dims_raw:
        di = int(d)
        if di < 0:
            di += nd
        if di < 0 or di >= nd or di in seen:
            return None
        seen.add(di)
        norm_dims.append(di)
    return _lazy_op('pointwise_op', 'LogSumExpACL').apply(x, norm_dims, bool(keepdim))


def scaled_masked_softmax_acl(x, mask=None, scale=1.0, fixed_triu_mask=False):
    """Native CANN aclnnScaledMaskedSoftmax for 4D attention scores [B, H, S, S]."""
    if (
        not isinstance(x, jt.Var)
        or x.ndim != 4
        or not _dtype_in(x, _F16_F32_BF16)
        or (_dtype_in(x, ("bfloat16",)) and not supports_bfloat16())
    ):
        return None
    if mask is not None and (not isinstance(mask, jt.Var) or _jittor_dtype_name(mask.dtype) != "bool"):
        return None
    if getattr(jt.flags, "no_grad", 0):
        return ScaledMaskedSoftmaxACL._fwd(x, mask, float(scale), bool(fixed_triu_mask))
    return ScaledMaskedSoftmaxACL()(x, mask, float(scale), bool(fixed_triu_mask))
