"""One-, two-, and three-dimensional convolution functionals."""

from operator import index

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor.backends.cuda.kernels.nn.pointwise_pixel_cuda import pointwise_pixel_cuda  # noqa: F401
from jittor.misc import _pair, _triple
from jittor._runtime.dispatch import dispatch_context, optional_kernel, select_kernel

from ._amp import align_mixed_float_operands, bias_for_compute_dtype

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
    stride = tuple(map(index, _pair(stride)))
    dilation = tuple(map(index, _pair(dilation)))
    if weight.ndim != 4:
        raise jt.JittorShapeError("Conv2d expected a 4-D weight, got shape {}".format(list(weight.shape)))
    if isinstance(padding, str):
        x, padding = _resolve_string_padding(x, padding, weight.shape[-2:], stride, dilation)
    padding = tuple(map(index, _pair(padding)))
    if any(len(values) != 2 for values in (padding, stride, dilation)):
        raise ValueError("Conv2d stride, padding and dilation must each have two entries")
    if (any(value <= 0 for values in (stride, dilation) for value in values)
            or any(value < 0 for value in padding)):
        raise ValueError("Conv2d stride and dilation must be positive and padding non-negative")
    out_channels = weight.shape[0]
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
    in_channels = weight.shape[1] * groups
    if x.shape[1] != in_channels:
        raise jt.JittorShapeError(
            f"Conv2d expected input with {in_channels} channels (in_channels), "
            f"but got {x.shape[1]} channels; input shape {list(x.shape)}.")
    Kh, Kw = weight.shape[-2:]
    out_height = (x.shape[2]+padding[0]*2-Kh*dilation[0]+dilation[0]-1)//stride[0]+1
    out_width = (x.shape[3]+padding[1]*2-Kw*dilation[1]+dilation[1]-1)//stride[1]+1
    # Before any fast path: cuDNN and the depthwise kernel do not check this,
    # so validating inside the reindex branches only would leave CUDA silent.
    _check_conv2d_output_size(x, out_height, out_width, (Kh, Kw), stride,
                              padding, dilation)
    if (groups == 1 and Kh == 1 and Kw == 1
            and stride == (1, 1) and padding == (0, 0)
            and x.shape[0] == 1 and out_height * out_width > 1
            and jt.flags.no_grad and not jt.flags.amp_reg
            and dtype_name(x.dtype) == "float32" and dtype_name(weight.dtype) == "float32"
            and x._storage_is_contiguous() and weight._storage_is_contiguous()
            and dispatch_context(x, weight).backend == "cuda"):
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
    if (groups == 1 and Kh == 1 and Kw == 1
            and stride == (1, 1) and padding == (0, 0)
            and jt.flags.no_grad and not jt.flags.amp_reg
            and out_channels % 8 != 0 and in_channels % 8 == 0
            and out_height * out_width >= 256
            and dtype_name(x.dtype) in ("float16", "bfloat16")
            and x.dtype == weight.dtype
            and weight._storage_is_contiguous()
            and dispatch_context(x, weight).backend == "cuda"):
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
    x, weight, _ = align_mixed_float_operands(x, weight)
    kernel = select_kernel("conv2d", x, weight, bias, stride, padding, dilation, groups,
                           _depthwise_fast_path=_depthwise_fast_path)
    if kernel is not None:
        return kernel(x, weight, bias, stride, padding, dilation, groups,
                      _depthwise_fast_path=_depthwise_fast_path)
    if groups == 1:
        N,C,H,W = x.shape
        oh, ow = out_height, out_width
        # `keep_reduce` alone: the reduce below keeps the input's dtype, but it
        # still takes the float32 intermediate that `ReduceOp` inserts for a
        # half input. `reduce16_no_fp32_acc` sat here too and switched that
        # intermediate off, so this fallback summed C*Kh*Kw float16 products in
        # float16 -- 4608 terms for a plain 3x3 conv with 512 input channels --
        # while cuDNN and the cuBLAS relays for the same convolution accumulate
        # in float32 (`cublas_compute_type.h`, `float32_precision.h`). See
        # `nn/functional/matrix.py::_contraction_scope`, which is the same bit
        # for the same reason.
        with jt.flag_scope(amp_reg=jt.flags.amp_reg | jt.amp_flags.keep_reduce):
            xx = x.reindex([N,out_channels,C,oh,ow,Kh,Kw], [
                    'i0', # Nid
                    'i2', # Cid
                    f'i3*{stride[0]}-{padding[0]}+i5*{dilation[0]}', # Hid+Khid
                    f'i4*{stride[1]}-{padding[1]}+i6*{dilation[1]}', # Wid+KWid
                ])
            ww = weight.broadcast(xx.shape, [0,3,4])
            yy = xx*ww
            y = yy.sum([2,5,6]) # Kc, Kh, Kw
        if bias is not None:
            b = bias_for_compute_dtype(y, bias).broadcast(y.shape, [0,2,3])
            y = y + b
        return y
    else:
        N,C,H,W = x.shape
        G = groups
        CpG = C // G # channels per group
        oc = out_channels
        oh, ow = out_height, out_width
        xx = x.reindex([N,G,oc//G,CpG,oh,ow,Kh,Kw], [
                'i0', # Nid
                f'i1*{CpG}+i3', # Gid
                f'i4*{stride[0]}-{padding[0]}+i6*{dilation[0]}', # Hid+Khid
                f'i5*{stride[1]}-{padding[1]}+i7*{dilation[1]}', # Wid+KWid
            ])
        # w: [oc, CpG, Kh, Kw]
        ww = weight.reindex([N, G, oc//G, CpG, oh, ow, Kh, Kw], [
                f'i1*{oc//G}+i2',
                'i3',
                'i6',
                'i7'
            ])
        # Both operands, and both keys: the module set {"G": G, "C": C} on xx
        # and ww, this one set {"G": G} on xx alone, so the same layer produced
        # two different fused-op keys depending on how it was called.
        ww.compile_options = xx.compile_options = {"G":G,"C":C}
        yy = xx*ww
        y = yy.reindex_reduce('add', [N, oc, oh, ow], [
                'i0',
                f'i1*{oc//G}+i2',
                'i4',
                'i5'
            ])
        if bias is not None:
            b = bias_for_compute_dtype(y, bias).broadcast(y.shape, [0,2,3])
            y = y + b
        return y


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
    if x.ndim == 4:
        return conv3d(x.unsqueeze(0), weight, bias, stride, padding, dilation, groups).squeeze(0)
    stride = tuple(map(index, _triple(stride)))
    dilation = tuple(map(index, _triple(dilation)))
    if isinstance(padding, str):
        x, padding = _resolve_string_padding(x, padding, weight.shape[-3:], stride, dilation)
    padding = tuple(map(index, _triple(padding)))
    out_channels = weight.shape[0]
    groups = index(groups)
    if groups <= 0:
        raise ValueError("groups must be a positive integer")
    x, weight, _ = align_mixed_float_operands(x, weight)
    kernel = select_kernel("conv3d", x, weight, stride, padding, dilation, groups)
    if kernel is not None:
        y = kernel(x, weight, stride, padding, dilation, groups)
    elif groups == 1:
        N,C,D,H,W = x.shape
        Kd, Kh, Kw = weight.shape[-3:]
        od = (D+padding[0]*2-Kd*dilation[0]+dilation[0]-1)//stride[0]+1
        oh = (H+padding[1]*2-Kh*dilation[1]+dilation[1]-1)//stride[1]+1
        ow = (W+padding[2]*2-Kw*dilation[2]+dilation[2]-1)//stride[2]+1
        # The same register scope conv2d uses, for the same reasons: without
        # `keep_reduce` the reduction widens the fp16 product back to float32
        # under `amp_prefer16`, so this generic path ignored the register the
        # cuDNN path honours -- and `reduce16_no_fp32_acc` is not the answer to
        # that, because it also switches off the float32 accumulator. See the
        # conv2d scope above and `nn/functional/matrix.py::_contraction_scope`.
        with jt.flag_scope(amp_reg=jt.flags.amp_reg | jt.amp_flags.keep_reduce):
            xx = x.reindex([N,out_channels,C,od,oh,ow,Kd,Kh,Kw], [
                    'i0', # Nid
                    'i2', # Cid
                    f'i3*{stride[0]}-{padding[0]}+i6*{dilation[0]}', # Hid+Khid
                    f'i4*{stride[1]}-{padding[1]}+i7*{dilation[1]}', # Wid+KWid
                    f'i5*{stride[2]}-{padding[2]}+i8*{dilation[2]}', # Did+KDid
                ])
            ww = weight.broadcast(xx.shape, [0,3,4,5])
            yy = xx*ww
            y = yy.sum([2,6,7,8]) # Kc, Kh, Kw,Kd
    else:
        N,C,D,H,W = x.shape
        Kd, Kh, Kw = weight.shape[-3:]
        G = groups
        CpG = C // G # channels per group
        oc = out_channels
        od = (D+padding[0]*2-Kd*dilation[0]+dilation[0]-1)//stride[0]+1
        oh = (H+padding[1]*2-Kh*dilation[1]+dilation[1]-1)//stride[1]+1
        ow = (W+padding[2]*2-Kw*dilation[2]+dilation[2]-1)//stride[2]+1
        xx = x.reindex([N,G,oc//G,CpG,od,oh,ow,Kd,Kh,Kw], [
                'i0', # Nid
                f'i1*{CpG}+i3', # Gid
                f'i4*{stride[0]}-{padding[0]}+i7*{dilation[0]}', # Hid+Khid
                f'i5*{stride[1]}-{padding[1]}+i8*{dilation[1]}', # Wid+KWid
                f'i6*{stride[2]}-{padding[2]}+i9*{dilation[2]}', # Did+KDid
            ])
        xx.compile_options = {"G":G}
        # w: [oc, CpG, Kd, Kh, Kw]; the broadcast shape must match xx's axis
        # order [N,G,oc//G,CpG,od,oh,ow,Kd,Kh,Kw], so i7/i8/i9 are Kd/Kh/Kw.
        ww = weight.reindex([N, G, oc//G, CpG, od, oh, ow, Kd, Kh, Kw], [
                f'i1*{oc//G}+i2',
                'i3',
                'i7',
                'i8',
                'i9'
            ])
        yy = xx*ww
        y = yy.reindex_reduce('add', [N, oc, od, oh, ow], [
                'i0',
                f'i1*{oc//G}+i2',
                'i4',
                'i5',
                'i6'
            ])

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
    if input.dim() == 2:
        return conv1d(input.unsqueeze(0), weight, bias, stride, padding, dilation, groups).squeeze(0)
    if input.dim() != 3:
        raise jt.JittorShapeError(f'Expected 2D or 3D input to conv1d, but got input of size: {list(input.shape)}')
    if weight.dim() != 3:
        raise jt.JittorShapeError(f'Expected 3D weight to conv1d, but got weight of size: {list(weight.shape)}')
    stride = stride[0] if isinstance(stride, (tuple, list)) else stride
    padding = padding[0] if isinstance(padding, (tuple, list)) else padding
    dilation = dilation[0] if isinstance(dilation, (tuple, list)) else dilation
    if isinstance(padding, str):
        input, (padding,) = _resolve_string_padding(
            input, padding, weight.shape[-1:], (stride,), (dilation,))
    if (int(groups) == int(input.shape[1]) and int(weight.shape[0]) == int(groups)
            and int(weight.shape[1]) == 1):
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
