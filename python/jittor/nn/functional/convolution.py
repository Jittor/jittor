"""One-, two-, and three-dimensional convolution functionals."""

from operator import index

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor.backends.cuda.kernels.nn.pointwise_pixel_cuda import pointwise_pixel_cuda  # noqa: F401
from jittor.misc import _pair, _triple
from jittor._runtime import dispatch
from jittor._runtime.dispatch import _query_backend, dispatch_context, optional_kernel, select_kernel

from ._amp import align_mixed_float_operands, bias_for_compute_dtype, prefers_half
from . import _convolution_reference
from ._convolution_dispatch import allow_composite, check_volume_bias, empty_channel_conv

_ORIG_SELECT_KERNEL = select_kernel
_ACL_FAST_CONV2D = getattr(jt.core, "_acl_fast_conv2d", None)

def same_padding_pairs(kernel_size, dilation):
    """Torch's per-dimension ``(before, after)`` split for ``padding='same'``.

    The total is ``dilation * (kernel - 1)``; when it is odd (an even kernel
    with odd dilation) the extra element goes after, as in torch's
    ``_reversed_padding_repeated_twice`` and ``F.conv*d(padding='same')``.
    """
    pairs = []
    for size, step in zip(kernel_size, dilation):
        total = int(step) * (int(size) - 1)
        pairs.append((total // 2, total - total // 2))
    return pairs


def _resolve_string_padding(x, padding, kernel_size, stride, dilation):
    """``(x, padding)`` with torch's ``'valid'``/``'same'`` made explicit.

    The kernels take one symmetric amount per dimension. An asymmetric
    ``'same'`` keeps the smaller side there and zero-pads the input by the
    difference on the after side first -- what torch's convolution does for
    the same case.
    """
    rank = len(kernel_size)
    if padding == "valid":
        return x, (0,) * rank
    if padding != "same":
        raise RuntimeError("Invalid padding string: %r" % (padding,))
    if any(int(value) != 1 for value in stride):
        raise RuntimeError("padding='same' is not supported for strided convolutions")
    pairs = same_padding_pairs(kernel_size, dilation)
    extra = []
    for before, after in reversed(pairs):
        extra.extend((0, after - before))
    if any(extra):
        x = jt.nn.pad(x, extra)
    return x, tuple(before for before, _after in pairs)


def _check_conv2d_output_size(x, oh, ow, kernel_size, stride, padding, dilation):
    """Reject a geometry whose output has no elements, with the numbers in it."""
    if oh <= 0 or ow <= 0:
        raise jt.JittorShapeError(
            f"Conv2d output size is non-positive (oh={oh}, ow={ow}): input "
            f"{list(x.shape)} is too small for kernel {tuple(kernel_size)}, "
            f"stride {tuple(stride)}, padding {tuple(padding)}, "
            f"dilation {tuple(dilation)}.")


def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1,
           *, _depthwise_fast_path=True):
    ''' Applies a 2D convolution over an input signal composed of several input planes.

    This is the only 2-D convolution in the package: ``nn.Conv2d.execute`` and
    ``nn.Conv._conv_forward`` both call it, so a layer computes the same thing
    however it is invoked.  It used to be transcribed twice, and the two copies
    had drifted: the module set ``{"G": G, "C": C}`` compile options on both operands
    while this one set ``{"G"}`` on one, the module validated the input rank,
    the channel count and the output size while this one validated nothing, and
    the module took a CUDA depthwise fast path that this one did not.

    ``_depthwise_fast_path`` is private: it exists so the depthwise CUDA kernel
    can be cross-checked against the generic grouped path
    (``tests/nn/test_depthwise_conv.py``).  Nothing else should pass it.

    :param x: the input image
    :type x: jt.Var

    :param weight: the convolution kernel
    :type weight: jt.Var

    :param bias: the bias after convolution
    :type bias: jt,Var, optional

    :param stride: Stride of the convolution. Default: 1
    :type stride: int or tuple, optional

    :param padding: Padding added to all four sides of the input, or torch's
        ``'valid'`` / ``'same'`` (stride 1 only). Default: 0
    :type padding: int, tuple or str, optional

    :param dilation: Spacing between kernel elements. Default: 1
    :type dilation: int or tuple, optional

    :param groups: Number of blocked connections from input channels to output channels. Default: 1
    :type groups: int, optional

    Example:

    >>> x = jt.randn(4, 24, 100, 100)
    >>> w = jt.randn(32, 24, 3, 3)
    >>> y = nn.conv2d(x, w)
    '''
    try:
        if (
            _ACL_FAST_CONV2D is not None
            and _depthwise_fast_path
            and select_kernel is _ORIG_SELECT_KERNEL
            and type(groups) is int
        ):
            fast = _ACL_FAST_CONV2D(x, weight, bias, stride, padding, dilation, groups)
            if fast is not None:
                return fast
    except NameError:
        pass
    if type(stride) is int:
        stride = (stride, stride)
    elif not (type(stride) is tuple and len(stride) == 2
              and type(stride[0]) is int and type(stride[1]) is int):
        stride = tuple(map(index, _pair(stride)))
    if type(dilation) is int:
        dilation = (dilation, dilation)
    elif not (type(dilation) is tuple and len(dilation) == 2
              and type(dilation[0]) is int and type(dilation[1]) is int):
        dilation = tuple(map(index, _pair(dilation)))
    if weight.ndim != 4:
        raise jt.JittorShapeError("Conv2d expected a 4-D weight, got shape {}".format(list(weight.shape)))
    weight_shape = weight.shape
    if isinstance(padding, str):
        x, padding = _resolve_string_padding(x, padding, weight_shape[-2:], stride, dilation)
    if type(padding) is int:
        padding = (padding, padding)
    elif not (type(padding) is tuple and len(padding) == 2
              and type(padding[0]) is int and type(padding[1]) is int):
        padding = tuple(map(index, _pair(padding)))
    if len(padding) != 2 or len(stride) != 2 or len(dilation) != 2:
        raise ValueError("Conv2d stride, padding and dilation must each have two entries")
    sh, sw = stride
    dh, dw = dilation
    ph, pw = padding
    if sh <= 0 or sw <= 0 or dh <= 0 or dw <= 0 or ph < 0 or pw < 0:
        raise ValueError("Conv2d stride and dilation must be positive and padding non-negative")
    out_channels, channels_per_group, Kh, Kw = weight_shape
    if type(groups) is not int:
        groups = index(groups)
    if groups <= 0:
        raise ValueError("groups must be a positive integer")
    if out_channels % groups:
        raise ValueError("Conv2d output channels must be divisible by groups")
    # Clear, torch-grade errors for the two most common Conv2d misuses, instead
    # of an empty `AssertionError:` (channel mismatch) or a cryptic "not enough
    # values to unpack" (wrong ndim). These used to live only in the module.
    if x.ndim == 3:
        return conv2d(
            x.unsqueeze(0), weight, bias, stride, padding, dilation, groups,
            _depthwise_fast_path=_depthwise_fast_path,
        ).squeeze(0)
    if x.ndim != 4:
        raise jt.JittorShapeError(
            f"Conv2d expected a 3-D or 4-D input, but got a {x.ndim}-D input "
            f"of shape {list(x.shape)}.")
    in_channels = channels_per_group * groups
    batch, channels, height, width = x.shape
    if channels != in_channels:
        raise jt.JittorShapeError(
            f"Conv2d expected input with {in_channels} channels (in_channels), "
            f"but got {channels} channels; input shape {list(x.shape)}.")
    out_height = (height + ph*2 - Kh*dh + dh - 1)//sh + 1
    out_width = (width + pw*2 - Kw*dw + dw - 1)//sw + 1
    if out_height <= 0 or out_width <= 0:
        _check_conv2d_output_size(x, out_height, out_width, (Kh, Kw), stride, padding, dilation)
    if channels == 0 or out_channels == 0:
        return empty_channel_conv(x, weight, bias, (batch, 0, out_height, out_width), groups)
    pointwise_inference = (Kh == 1 and Kw == 1 and groups == 1
                           and sh == 1 and sw == 1 and ph == 0 and pw == 0
                           and jt.flags.no_grad and not jt.flags.amp_reg)
    if (pointwise_inference and batch == 1 and out_height * out_width > 1
            and dtype_name(x.dtype) == "float32" and dtype_name(weight.dtype) == "float32"
            and x._storage_is_contiguous() and weight._storage_is_contiguous()
            and _query_backend(dispatch_context, x, weight) == "cuda"):
        # For N=1 dense FP32 1x1 convolutions, W @ X computes the exact NCHW
        # output in one cuBLAS SGEMM with zero transpose or workspace overhead,
        # avoiding slow cuDNN heuristic implicit_convolve_sgemm/FFT selections.
        y = jt.nn.matmul(
            weight.reshape((out_channels, in_channels)),
            x.reshape((in_channels, out_height * out_width)),
        ).reshape((1, out_channels, out_height, out_width))
        if bias is not None:
            b = bias_for_compute_dtype(y, bias).broadcast(y.shape, [0, 2, 3])
            y = y + b
        return y
    if (pointwise_inference and out_channels % 8 != 0 and in_channels % 8 == 0
            and out_height * out_width >= 256
            and dtype_name(x.dtype) in ("float16", "bfloat16")
            and x.dtype == weight.dtype
            and weight._storage_is_contiguous()
            and _query_backend(dispatch_context, x, weight) == "cuda"):
        from ._layout import channels_last_source
        src = channels_last_source(x)
        if src is not None:
            b_var = bias_for_compute_dtype(src, bias) if bias is not None else None
            y2d = jt.nn.linear(
                src.reshape((-1, in_channels)),
                weight.reshape((out_channels, in_channels)),
                b_var,
            )
            # Non-8-aligned output channels (e.g. prediction/segmentation heads)
            # do not benefit from Tensor Core NHWC downstream and are typically
            # upsampled or returned as contiguous NCHW logits; transposing the
            # compact pre-upsample tensor here avoids a much larger copy later.
            return (
                y2d.reshape((int(x.shape[0]), out_height, out_width, out_channels))
                .transpose(0, 3, 1, 2)
                .contiguous()
                .stop_grad()
            )
    # Equal dtypes already agree, including under autocast. The operator
    # itself interprets the AMP register in that case.
    if x.dtype != weight.dtype:
        x, weight, _ = align_mixed_float_operands(x, weight)
    if (_depthwise_fast_path and groups == in_channels == out_channels and prefers_half()
            and _query_backend(dispatch_context, x, weight) == "cuda"):
        dtype = dtype_name(x.dtype)
        eligible = ("float32", "float16", "bfloat16")
        if (groups > 1 and jt.flags.amp_reg & jt.amp_flags.prefer_bfloat16
                and dtype in eligible and (bias is None or dtype_name(bias.dtype) in eligible)):
            # Dispatch as explicit BF16 so the spatial kernel accumulates
            # with bias before rounding. Keep the casts in the gradient graph.
            with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
                if dtype != "bfloat16":
                    x, weight = x.bfloat16(), weight.bfloat16()
                if bias is not None and dtype_name(bias.dtype) != "bfloat16":
                    bias = bias.bfloat16()
                return conv2d(x, weight, bias, stride, padding, dilation, groups)
        if dtype == "float32":
            # cuDNN handles single-channel and FP16 autocast products.
            _depthwise_fast_path = False
    select = dispatch.select_kernel if select_kernel is _ORIG_SELECT_KERNEL else select_kernel
    kernel = select("conv2d", x, weight, bias, stride, padding, dilation, groups,
                    _depthwise_fast_path=_depthwise_fast_path)
    if kernel is not None:
        result = kernel(x, weight, bias, stride, padding, dilation, groups,
                        _depthwise_fast_path=_depthwise_fast_path)
        # A library may only discover that no bounded execution plan exists
        # after it has checked the concrete geometry.
        if result is not None:
            return result
    allow_composite("conv2d", x, weight, bias, stride, padding, dilation, groups)
    return _convolution_reference.conv2d(x, weight, bias, stride, padding, dilation,
                                         groups, out_height, out_width)


def conv3d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    ''' Applies a 3D convolution over an input signal composed of several input planes.

    :param x: the input volume
    :type x: jt.Var

    :param weight: the convolution kernel
    :type weight: jt.Var

    :param bias: the bias after convolution
    :type bias: jt,Var, optional

    :param stride: Stride of the convolution. Default: 1
    :type stride: int or tuple, optional

    :param padding: Padding added to all four sides of the input. Default: 0
    :type padding: int or tuple, optional

    :param dilation: Spacing between kernel elements. Default: 1
    :type dilation: int or tuple, optional

    :param groups: Number of blocked connections from input channels to output channels. Default: 1
    :type groups: int, optional

    Example:

    >>> x = jt.randn(4, 24, 50, 50, 50)
    >>> w = jt.randn(32, 24, 3, 3, 3)
    >>> y = nn.conv2d(x, w)
    '''
    x_shape = x.shape
    if len(x_shape) == 4:
        return conv3d(x.unsqueeze(0), weight, bias, stride, padding, dilation, groups).squeeze(0)
    if type(stride) is int:
        stride = (stride, stride, stride)
    elif not (type(stride) is tuple and len(stride) == 3
              and type(stride[0]) is int and type(stride[1]) is int and type(stride[2]) is int):
        stride = tuple(map(index, _triple(stride)))
    if type(dilation) is int:
        dilation = (dilation, dilation, dilation)
    elif not (type(dilation) is tuple and len(dilation) == 3
              and type(dilation[0]) is int and type(dilation[1]) is int and type(dilation[2]) is int):
        dilation = tuple(map(index, _triple(dilation)))
    w_shape = weight.shape
    if isinstance(padding, str):
        x, padding = _resolve_string_padding(x, padding, w_shape[-3:], stride, dilation)
        x_shape = x.shape
    if type(padding) is int:
        padding = (padding, padding, padding)
    elif not (type(padding) is tuple and len(padding) == 3
              and type(padding[0]) is int and type(padding[1]) is int and type(padding[2]) is int):
        padding = tuple(map(index, _triple(padding)))
    if len(x_shape) != 5 or len(w_shape) != 5:
        raise jt.JittorShapeError(f"conv3d requires 5-D input and weight, got {x_shape} and {w_shape}")
    out_channels, w_in_c, kd, kh, kw = w_shape
    if type(groups) is not int:
        groups = index(groups)
    if groups <= 0:
        raise ValueError("groups must be a positive integer")
    if out_channels % groups or x_shape[1] != w_in_c * groups:
        raise jt.JittorShapeError(f"conv3d channel mismatch for input={x_shape}, weight={w_shape}, groups={groups}")
    if len(stride) != 3 or len(padding) != 3 or len(dilation) != 3:
        raise ValueError("conv3d requires positive kernel, stride and dilation and nonnegative padding")
    sd, sh, sw = stride
    pd, ph, pw = padding
    dd, dh, dw = dilation
    if (sd <= 0 or sh <= 0 or sw <= 0 or dd <= 0 or dh <= 0 or dw <= 0
            or pd < 0 or ph < 0 or pw < 0 or kd <= 0 or kh <= 0 or kw <= 0):
        raise ValueError("conv3d requires positive kernel, stride and dilation and nonnegative padding")
    if (x_shape[2] + 2 * pd < dd * (kd - 1) + 1
            or x_shape[3] + 2 * ph < dh * (kh - 1) + 1
            or x_shape[4] + 2 * pw < dw * (kw - 1) + 1):
        raise jt.JittorShapeError(f"conv3d output is non-positive for input={x_shape}, weight={w_shape}, "
                                  f"stride={stride}, padding={padding}, dilation={dilation}")
    if w_in_c == 0 or out_channels == 0:
        spatial = tuple((size + 2 * p - d * (k - 1) - 1) // s + 1
                        for size, p, d, k, s in zip(x_shape[2:], padding, dilation, w_shape[2:], stride))
        return empty_channel_conv(x, weight, bias, (x_shape[0], 0, *spatial), groups)
    if bias is not None:
        check_volume_bias("conv3d", x, weight, bias, out_channels)
    if x.dtype != weight.dtype:
        x, weight, _ = align_mixed_float_operands(x, weight)
    select = dispatch.select_kernel if select_kernel is _ORIG_SELECT_KERNEL else select_kernel
    kernel = select("conv3d", x, weight, stride, padding, dilation, groups)
    y = kernel(x, weight, stride, padding, dilation, groups) if kernel is not None else None
    if y is None:
        allow_composite("conv3d", x, weight, bias, stride, padding, dilation, groups)
        y = _convolution_reference.conv3d(x, weight, stride, padding, dilation, groups)

    if bias is not None:
        b = bias_for_compute_dtype(y, bias).broadcast(y.shape, [0,2,3,4])
        y = y + b
    return y


def _try_grouped_conv1d_im2col(input, weight, bias, stride, padding, dilation, groups):
    """Run large-kernel grouped 1-D convolution via im2col + batched GEMM on CUDA.

    For non-depthwise grouped 1-D convolutions with large kernels and small
    per-group output tiles (e.g. positional conv embeddings with groups=16,
    kW=128), cuDNN launches one tiny implicit_convolve_sgemm kernel per group
    that severely underutilizes SMs. Expressing the convolution as one im2col
    reindex plus one cuBLAS batched GEMM runs all groups in parallel.
    """
    if (groups < 4 or jt.flags.amp_reg
            or dispatch_context(input, weight).backend != "cuda"):
        return None
    dtype = dtype_name(input.dtype)
    if dtype not in ("float32", "float16", "bfloat16") or dtype_name(weight.dtype) != dtype:
        return None
    n, c_in, l_in = (int(v) for v in input.shape)
    c_out, cpg, kw = (int(v) for v in weight.shape)
    if kw < 16 or cpg <= 1 or c_out % groups != 0 or c_in != cpg * groups:
        return None
    opg = c_out // groups
    if opg <= 1:
        return None
    l_out = (l_in + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
    if l_out <= 0 or l_out * opg > 8192:
        return None
    elem_bytes = 4 if dtype == "float32" else 2
    if n * groups * cpg * kw * l_out * elem_bytes > (64 << 20):
        return None
    # Split the reduction along input channels per group so small group counts
    # expose enough batched GEMM tiles to saturate the GPU's SMs.
    base_batches = n * groups
    target_splits = max(1, (128 + base_batches - 1) // base_batches)
    splits = 1
    for cand in range(min(target_splits, cpg), 1, -1):
        if cpg % cand == 0 and (cpg // cand) * kw >= 256:
            splits = cand
            break
    if base_batches * splits < 64:
        return None
    cpg_s = cpg // splits
    x_g = input.reshape((n, groups, cpg, l_in))
    col = x_g.reindex(
        [n, groups, cpg, kw, l_out],
        ["i0", "i1", "i2", f"i4*{stride}-({padding})+i3*{dilation}"],
        overflow_value=0.0,
    ).reshape((n * groups * splits, cpg_s * kw, l_out))
    if splits > 1:
        w_g = (weight.reshape((groups, opg, splits, cpg_s * kw))
               .transpose(0, 2, 1, 3)
               .contiguous()
               .reshape((groups * splits, opg, cpg_s * kw)))
    else:
        w_g = weight.reshape((groups, opg, cpg * kw))
    if n > 1:
        w_g = (w_g.reshape((1, groups * splits, opg, cpg_s * kw))
               .broadcast((n, groups * splits, opg, cpg_s * kw))
               .reshape((n * groups * splits, opg, cpg_s * kw)))
    if dtype == "float16" and splits > 1:
        # Keep split-K partial sums in FP32 so opposing chunks cannot overflow
        # FP16 to +/-inf and cancel to NaN during the split reduction.
        y = jt.nn.matmul(w_g.float32(), col.float32())
        y = y.reshape((n, groups, splits, opg, l_out)).sum(2).cast(dtype)
    else:
        y = jt.nn.matmul(w_g, col)
        if splits > 1:
            y = y.reshape((n, groups, splits, opg, l_out)).sum(2)
    y = y.reshape((n, c_out, l_out))
    if bias is not None:
        y = y + bias_for_compute_dtype(y, bias).reshape((1, c_out, 1))
    return y


@optional_kernel("conv1d_width", "cuda", dtypes={"float32"})
def _conv1d_width(input, weight, bias, stride, padding, dilation, groups):
    if groups >= 4:
        fast_grouped = _try_grouped_conv1d_im2col(input, weight, bias, stride, padding, dilation, groups)
        if fast_grouped is not None:
            return fast_grouped
    # Keep the same cuDNN geometry in eager and captured execution. Matching
    # the width axis used by Torch also avoids changes in accumulation order
    # from selecting a different implicit convolution for the height axis.
    result = jt.nn.conv2d(input.unsqueeze(2), weight.unsqueeze(2), bias,
                         (1, stride), (0, padding), (1, dilation), groups)
    return result.squeeze(2)


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    ''' Applies a 1D convolution over an input signal composed of several input
    planes. Torch-compatible functional interface.

    :param input: the input var of shape ``(N, C_in, L)``
    :type input: jt.Var

    :param weight: the convolution kernel of shape ``(C_out, C_in//groups, kW)``
    :type weight: jt.Var

    :param bias: the optional bias of shape ``(C_out,)``. Default: None
    :type bias: jt.Var, optional

    :param stride: stride of the convolution. Default: 1
    :param padding: zero-padding added to both sides of the input. Default: 0
    :param dilation: spacing between kernel elements. Default: 1
    :param groups: number of blocked connections. Default: 1

    Example:
        >>> x = jt.randn(4, 8, 100)
        >>> w = jt.randn(16, 8, 3)
        >>> y = nn.conv1d(x, w, stride=2, padding=1)
    '''
    if input.ndim == 2:
        return conv1d(input.unsqueeze(0), weight, bias, stride, padding, dilation, groups).squeeze(0)
    if input.ndim != 3:
        raise jt.JittorShapeError(f'Expected 2D or 3D input to conv1d, but got input of size: {list(input.shape)}')
    if weight.ndim != 3:
        raise jt.JittorShapeError(f'Expected 3D weight to conv1d, but got weight of size: {list(weight.shape)}')
    if type(stride) is not int and isinstance(stride, (tuple, list)):
        stride = stride[0]
    if type(dilation) is not int and isinstance(dilation, (tuple, list)):
        dilation = dilation[0]
    if type(padding) is not int:
        if isinstance(padding, (tuple, list)):
            padding = padding[0]
        if isinstance(padding, str):
            input, (padding,) = _resolve_string_padding(
                input, padding, weight.shape[-1:], (stride,), (dilation,))
    g = groups if type(groups) is int else int(groups)
    if g == input.shape[1] and weight.shape[0] == g and weight.shape[1] == 1:
        _amp = getattr(jt.flags, "amp_reg", 0)
        if (_amp and (_amp & (jt.amp_flags.prefer16 | jt.amp_flags.prefer_bfloat16))
                and dispatch_context(input, weight).backend == "cuda"):
            _ac_target = "float16" if (_amp & jt.amp_flags.prefer16) else "bfloat16"
            _eligible = ("float32", "float16", "bfloat16")
            if (dtype_name(input.dtype) in _eligible
                    and dtype_name(weight.dtype) in _eligible
                    and (bias is None or dtype_name(bias.dtype) in _eligible)):
                if dtype_name(input.dtype) != _ac_target:
                    input = input.cast(_ac_target)
                if dtype_name(weight.dtype) != _ac_target:
                    weight = weight.cast(_ac_target)
                if bias is not None and dtype_name(bias.dtype) != _ac_target:
                    bias = bias.cast(_ac_target)
        dw_kernel = select_kernel(
            "nn.depthwise_conv1d", input, weight, bias, stride, padding, dilation, groups)
        if dw_kernel is not None:
            dw_res = dw_kernel(input, weight, bias, stride, padding, dilation, groups)
            if dw_res is not None:
                return dw_res
    if g >= 4:
        fast_grouped = _try_grouped_conv1d_im2col(input, weight, bias, stride, padding, dilation, groups)
        if fast_grouped is not None:
            return fast_grouped
    result = _conv1d_width(input, weight, bias, stride, padding, dilation, groups)
    if result is not None:
        return result
    # reuse the 2D conv by adding a singleton width dimension
    x = input.unsqueeze(-1)
    w = weight.unsqueeze(-1)
    y = jt.nn.conv2d(x, w, bias, (stride, 1), (padding, 0), (dilation, 1), groups)
    return y.squeeze(-1)
