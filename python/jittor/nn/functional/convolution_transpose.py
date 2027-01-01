"""Transposed convolution functional implementations."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.backend_libraries import get_library as _get_library
from jittor._runtime.dispatch import dispatch_context, select_kernel
from jittor._runtime import dispatch as _jt_dispatch

_ORIG_SELECT_KERNEL = select_kernel
_ORIG_DISPATCH_CONTEXT = dispatch_context
_ORIG_BACKEND_OF = dispatch_context._backend_of
_ACL_EAGER_CONV_TRANSPOSE2D = getattr(jt.core, "_acl_eager_conv_transpose2d", None)
_CUDA_CT2D_SOLE_CACHE = [-1, False]
_CUDA_CT2D_STOCK_REF = [False, None, None]  # [loaded, stock_impl, stock_supports]
_CUDA_CT2D_STOCK_DTYPES = frozenset(("float16", "float32", "bfloat16"))


from numbers import Integral as _Integral


def _exact_int32(value):
    if type(value) is int:
        return value if -2147483648 <= value <= 2147483647 else None
    if not isinstance(value, _Integral) or isinstance(value, bool):
        return None
    iv = int(value)
    if iv < -2147483648 or iv > 2147483647:
        return None
    return iv


def _exact_int32_pair(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return None
    a = _exact_int32(value[0])
    b = _exact_int32(value[1])
    return None if (a is None or b is None) else (a, b)


def _cuda_conv_transpose2d_sole_stock():
    gen = _jt_dispatch.generation
    if _CUDA_CT2D_SOLE_CACHE[0] == gen:
        return _CUDA_CT2D_SOLE_CACHE[1]
    if not _CUDA_CT2D_STOCK_REF[0]:
        _CUDA_CT2D_STOCK_REF[0] = True
        try:
            from jittor.nn.backends import cudnn as _cudnn_nn
            _impl = getattr(_cudnn_nn, "_try_cudnn_conv_transpose2d", None)
            _impl = getattr(_impl, "__wrapped__", _impl)
            _sup = getattr(_cudnn_nn, "_supports_conv_transpose2d", None)
            _CUDA_CT2D_STOCK_REF[1] = _impl
            _CUDA_CT2D_STOCK_REF[2] = _sup
        except ImportError:
            _CUDA_CT2D_STOCK_REF[1] = None
            _CUDA_CT2D_STOCK_REF[2] = None
    stock_impl = _CUDA_CT2D_STOCK_REF[1]
    stock_sup = _CUDA_CT2D_STOCK_REF[2]
    if stock_impl is None or stock_sup is None:
        return False
    cands = _jt_dispatch._candidates("conv_transpose2d", "cuda")
    if _jt_dispatch.generation != gen:
        return False
    ok = (
        len(cands) == 1
        and cands[0].implementation is stock_impl
        and cands[0].supports is stock_sup
        and cands[0].dtypes == _CUDA_CT2D_STOCK_DTYPES
        and cands[0].runtime_modes is None
    )
    _CUDA_CT2D_SOLE_CACHE[0] = gen
    _CUDA_CT2D_SOLE_CACHE[1] = ok
    return ok


def _try_eager_conv_transpose2d(x, weight, bias, stride, padding, output_padding, dilation, groups):
    if (
        (_ACL_EAGER_CONV_TRANSPOSE2D is None and (not isinstance(x, jt.Var) or x.placement_backend != 1))
        or select_kernel is not _ORIG_SELECT_KERNEL
        or _jt_dispatch.select_kernel is not _ORIG_SELECT_KERNEL
        or dispatch_context is not _ORIG_DISPATCH_CONTEXT
        or _jt_dispatch.dispatch_context is not _ORIG_DISPATCH_CONTEXT
        or _jt_dispatch.dispatch_context._backend_of is not _ORIG_BACKEND_OF
        or _jt_dispatch.try_dispatch is not _jt_dispatch._NATIVE_TRY_DISPATCH_OWNER
        or _jt_dispatch._NATIVE_SELECT is False
        or (_jt_dispatch._NATIVE_SELECT is not None
            and _jt_dispatch._NATIVE_SELECT is not _jt_dispatch._NATIVE_SELECT_FN)
        or not isinstance(x, jt.Var)
        or not isinstance(weight, jt.Var)
        or (bias is not None and not isinstance(bias, jt.Var))
        or getattr(x, "_jt_op_dispatch", None) is not None
        or getattr(weight, "_jt_op_dispatch", None) is not None
        or (bias is not None and getattr(bias, "_jt_op_dispatch", None) is not None)
    ):
        return None
    s_pair = _exact_int32_pair(stride)
    p_pair = _exact_int32_pair(padding)
    op_pair = _exact_int32_pair(output_padding)
    d_pair = _exact_int32_pair(dilation)
    g_val = _exact_int32(groups)
    if s_pair is None or p_pair is None or op_pair is None or d_pair is None or g_val is None or g_val <= 0:
        return None
    if _ACL_EAGER_CONV_TRANSPOSE2D is not None:
        from jittor.backends.acl.kernels._soc import allow_reduced_precision
        allow_hf32 = allow_reduced_precision()
        res = _ACL_EAGER_CONV_TRANSPOSE2D(
            x, weight, bias,
            s_pair[0], s_pair[1],
            p_pair[0], p_pair[1],
            op_pair[0], op_pair[1],
            d_pair[0], d_pair[1],
            g_val, allow_hf32,
        )
        if res is not None:
            return res
    if (
        bias is None
        and g_val == 1
        and op_pair[0] < s_pair[0]
        and op_pair[1] < s_pair[1]
        and x.placement_backend == 1
        and weight.placement_backend == 1
        and _cuda_conv_transpose2d_sole_stock()
    ):
        cudnn_lib = _get_library("cudnn")
        eager_fn = getattr(cudnn_lib, "cudnn_eager_conv_transpose2d", None) if cudnn_lib is not None else None
        if eager_fn is not None:
            return eager_fn(
                x, weight, bias,
                s_pair[0], s_pair[1],
                p_pair[0], p_pair[1],
                op_pair[0], op_pair[1],
                d_pair[0], d_pair[1],
                g_val,
            )
    return None


_try_acl_eager_conv_transpose2d = _try_eager_conv_transpose2d

from ._amp import align_mixed_float_operands, bias_for_compute_dtype
from . import _convolution_reference
from ._convolution_dispatch import allow_composite, check_volume_bias, empty_channel_conv
from ._layout import channels_last_source


def _peel_pending_nhwc_to_nchw(x):
    """If ``x`` is a pending contiguous copy of an NHWC->NCHW permute, return the dense NHWC source."""
    if not x._is_pending_contiguous():
        return None
    inner = x._input(0)
    while isinstance(inner, jt.Var) and not inner.is_finished and inner._producer_name() == "clone":
        ins = inner._inputs()
        if not ins:
            break
        inner = ins[0]
    cl = channels_last_source(inner)
    if cl is not None:
        return cl
    if inner.is_finished:
        return None
    if tuple(int(a) for a in inner._producer_transpose_axes()) != (0, 3, 1, 2):
        return None
    src = inner._input(0)
    while isinstance(src, jt.Var) and not src.is_finished and src._producer_name() == "clone":
        ins = src._inputs()
        if not ins:
            break
        src = ins[0]
    if not src._storage_is_contiguous() or src.ndim != 4:
        return None
    n, c, h, w = (int(v) for v in x.shape)
    if tuple(int(v) for v in src.shape) != (n, h, w, c):
        return None
    return src

def _compute_output_padding(input_spatial, output_size, stride, padding, kernel_size, num_spatial_dims, dilation):
    """Compute effective output_padding from PyTorch's ``output_size`` argument."""
    if output_size is None:
        return None
    output_size = tuple(int(v) for v in output_size)
    if len(output_size) == num_spatial_dims + 2:
        output_size = output_size[2:]
    elif len(output_size) == num_spatial_dims + 1:
        output_size = output_size[1:]
    elif len(output_size) != num_spatial_dims:
        raise ValueError(
            f"requested an output size with {len(output_size)} dimensions, "
            f"but expected {num_spatial_dims}, {num_spatial_dims + 1}, or {num_spatial_dims + 2}"
        )
    min_sizes = []
    max_sizes = []
    for d in range(num_spatial_dims):
        dim_size = (
            (int(input_spatial[d]) - 1) * int(stride[d])
            - 2 * int(padding[d])
            + int(dilation[d]) * (int(kernel_size[d]) - 1)
            + 1
        )
        min_sizes.append(dim_size)
        max_sizes.append(dim_size + int(stride[d]) - 1)
    for d in range(num_spatial_dims):
        size = output_size[d]
        if size < min_sizes[d] or size > max_sizes[d]:
            raise ValueError(
                f"requested an output size of {list(output_size)}, but valid sizes range "
                f"from {min_sizes} to {max_sizes} (for an input of {list(input_spatial)})"
            )
    return tuple(output_size[d] - min_sizes[d] for d in range(num_spatial_dims))


def conv_transpose(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    if bias is False:
        bias = None
    x_shape = input.shape
    if len(x_shape) == 3:
        return conv_transpose(
            input.unsqueeze(0), weight, bias, stride, padding, output_padding, groups, dilation
        ).squeeze(0)
    if groups == 1:
        x = input
        if len(x_shape) != 4:
            raise jt.JittorShapeError(f'Expected 4D input to conv_transpose, but got input of size: {list(x_shape)}')
        N, C, H, W = x_shape
        w_shape = weight.shape
        if len(w_shape) != 4:
            raise jt.JittorShapeError(f'Expected 4D weight to conv_transpose, but got weight of size: {list(w_shape)}')
        i, o, h, w = w_shape
        if C != i:
            raise jt.JittorShapeError(
                f"conv_transpose: expected input with {i} channels (matching weight shape {list(w_shape)}), but got {C} channels (input shape {list(x_shape)})"
            )
        if type(stride) is int:
            stride = (stride, stride)
        elif type(stride) is not tuple:
            stride = tuple(stride) if isinstance(stride, (tuple, list)) else (stride, stride)
        if stride[0] <= 0 or stride[1] <= 0:
            raise jt.JittorValueError(f"conv_transpose: non-positive stride is not supported, got stride={stride}")
        if type(dilation) is int:
            dilation = (dilation, dilation)
        elif type(dilation) is not tuple:
            dilation = tuple(dilation) if isinstance(dilation, (tuple, list)) else (dilation, dilation)
        if type(padding) is int:
            padding = (padding, padding)
        elif type(padding) is not tuple:
            padding = tuple(padding) if isinstance(padding, (tuple, list)) else (padding, padding)
        if type(output_padding) is int:
            output_padding = (output_padding, output_padding)
        elif type(output_padding) is not tuple:
            output_padding = tuple(output_padding) if isinstance(output_padding, (tuple, list)) else (output_padding, output_padding)
        if not (output_padding[0] < max(stride[0], dilation[0]) and output_padding[1] < max(stride[1], dilation[1])):
            raise jt.JittorValueError(
                f"conv_transpose: output_padding {output_padding} must be smaller than max(stride, dilation) "
                f"(stride={stride}, dilation={dilation})"
            )

        stride_h, stride_w = stride
        padding_h, padding_w = padding
        dilation_h, dilation_w = dilation

        h_out = (H-1) * stride_h + output_padding[0] - 2*padding_h + 1 + (h-1)*dilation_h
        w_out = (W-1) * stride_w + output_padding[1] - 2*padding_w + 1 + (w-1)*dilation_w
        out_shape = (N, o, h_out, w_out)
        if i == 0 or o == 0:
            return empty_channel_conv(input, weight, bias, out_shape, groups, transposed=True)
        if (jt.flags.no_grad and not jt.flags.amp_reg
                and stride == (h, w) and padding == (0, 0)
                and output_padding == (0, 0) and dilation == (1, 1)
                and (h > 1 or w > 1)
                and _jittor_dtype_name(x.dtype) in ("float16", "bfloat16")
                and x.dtype == weight.dtype and weight._storage_is_contiguous()
                and dispatch_context(x, weight).backend == "cuda"):
            x_nhwc = _peel_pending_nhwc_to_nchw(x)
            if x_nhwc is not None:
                # Non-overlapping patch upsampling (k == stride, pad == 0) is a
                # per-pixel linear projection followed by pixel shuffle, avoiding
                # both the NHWC->NCHW copy and cuDNN's internal layout reorders.
                y_flat = jt.nn.matmul(
                    x_nhwc.reshape((N * H * W, C)),
                    weight.reshape((C, o * h * w)),
                )
                y = (y_flat.reshape((N, H, W, o, h, w))
                     .permute(0, 3, 1, 4, 2, 5)
                     .reshape(out_shape))
                if isinstance(bias, jt.Var):
                    b = bias_for_compute_dtype(y, bias).broadcast(y.shape, [0, 2, 3])
                    y = y + b
                else:
                    if bias:
                        raise jt.JittorTypeError(f"conv_transpose: bias must be None or jt.Var, got {type(bias).__name__}")
                return y
        if x.dtype != weight.dtype:
            x, weight, _ = align_mixed_float_operands(x, weight)
        fast = _try_acl_eager_conv_transpose2d(
            x, weight, bias, stride, padding, output_padding, dilation, 1)
        if fast is not None:
            return fast
        kernel = select_kernel("conv_transpose2d", x, weight, bias, stride,
                               padding, output_padding, dilation, 1)
        if kernel is not None:
            y = kernel(x, weight, bias, stride, padding, output_padding, dilation, 1)
            if y is not None:
                return y
        allow_composite("conv_transpose2d", x, weight, bias, stride, padding, dilation, 1, output_padding)
        if bias is not None and not isinstance(bias, jt.Var):
            raise jt.JittorTypeError(f"conv_transpose: bias must be None or jt.Var, got {type(bias).__name__}")
        return _convolution_reference.conv_transpose2d(x, weight, bias, stride, padding, dilation, 1, out_shape)
    else:
        if input.dim() != 4:
            raise jt.JittorShapeError(f'Expected 4D input to conv_transpose, but got input of size: {list(input.shape)}')
        if weight.dim() != 4:
            raise jt.JittorShapeError(f'Expected 4D weight to conv_transpose, but got weight of size: {list(weight.shape)}')
        N,C,H,W = input.shape
        i,o,h,w = weight.shape
        G = groups
        if G <= 0:
            raise jt.JittorValueError(f"conv_transpose: groups must be a positive integer, got {G}")
        oc = o * G
        CpG = C // G # channels per group
        if C % G != 0:
            raise jt.JittorValueError(
                f"conv_transpose: input channels ({C}) must be divisible by groups ({G})"
            )
        if C != i:
            raise jt.JittorShapeError(
                f"conv_transpose: expected input with {i} channels (matching weight shape {list(weight.shape)}), but got {C} channels (input shape {list(input.shape)})"
            )
        stride = tuple(stride) if isinstance(stride, (tuple, list)) else (stride, stride)
        if stride[0] <= 0 or stride[1] <= 0:
            raise jt.JittorValueError(f"conv_transpose: non-positive stride is not supported, got stride={stride}")
        dilation = tuple(dilation) if isinstance(dilation, (tuple, list)) else (dilation, dilation)
        # added
        padding = tuple(padding) if isinstance(padding, (tuple, list)) else (padding, padding)
        output_padding = tuple(output_padding) if isinstance(output_padding, (tuple, list)) else (output_padding, output_padding)
        if not (output_padding[0] < max(stride[0], dilation[0]) and output_padding[1] < max(stride[1], dilation[1])):
            raise jt.JittorValueError(
                f"conv_transpose: output_padding {output_padding} must be smaller than max(stride, dilation) "
                f"(stride={stride}, dilation={dilation})"
            )

        stride_h, stride_w = stride
        padding_h, padding_w = padding
        dilation_h, dilation_w = dilation

        oh = (H-1) * stride_h + output_padding[0] - 2*padding_h + 1 + (h-1)*dilation_h
        ow = (W-1) * stride_w + output_padding[1] - 2*padding_w + 1 + (w-1)*dilation_w
        out_shape = (N, oc, oh, ow)
        if i == 0 or o == 0:
            return empty_channel_conv(input, weight, bias, out_shape, groups, transposed=True)
        # The grouped branch never asked for an accelerated kernel, so a
        # depthwise transposed convolution always took the eight-dimensional
        # lowering below -- while the `groups == 1` branch above has asked
        # since it was written, and cuDNN's adapter takes a `groups` argument
        # and passes it to `cudnn_conv_backward_x`. The capability was there;
        # nothing consulted it.
        #
        # Measured on the H3 audio VAE, whose alias-free resampler upsamples
        # with `conv_transpose1d(..., groups=C)`: one fused
        # `reindex * -> reindex_reduce` was 79.8% of the whole decode, moving
        # 344 MB/s on a card that does ~3 TB/s, and the decode was 20.1x
        # torch's. That single call is why.
        if input.dtype != weight.dtype:
            input, weight, _ = align_mixed_float_operands(input, weight)
        fast = _try_acl_eager_conv_transpose2d(
            input, weight, bias, stride, padding, output_padding, dilation, groups)
        if fast is not None:
            return fast
        kernel = select_kernel("conv_transpose2d", input, weight, bias, stride,
                               padding, output_padding, dilation, groups)
        if kernel is not None:
            y = kernel(input, weight, bias, stride, padding, output_padding,
                       dilation, groups)
            if y is not None:
                return y
        allow_composite("conv_transpose2d", input, weight, bias, stride, padding, dilation, groups, output_padding)
        return _convolution_reference.conv_transpose2d(input, weight, bias, stride, padding, dilation, groups, out_shape)


def conv_transpose3d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    if input.dim() == 4:
        return conv_transpose3d(
            input.unsqueeze(0), weight, bias, stride, padding, output_padding, groups, dilation
        ).squeeze(0)
    x = input
    if x.dim() != 5:
        raise jt.JittorShapeError(f'Expected 5D input to conv_transpose3d, but got input of size: {list(x.shape)}')
    if weight.dim() != 5:
        raise jt.JittorShapeError(f'Expected 5D weight to conv_transpose3d, but got weight of size: {list(weight.shape)}')
    N,C,D,H,W = x.shape
    i,o,d,h,w = weight.shape
    if groups <= 0:
        raise jt.JittorValueError(f"conv_transpose3d: groups must be a positive integer, got {groups}")
    if C != i:
        raise jt.JittorShapeError(
            f"conv_transpose3d: input channels ({C}) must match weight in_channels ({i}) "
            f"(input shape {list(x.shape)}, weight shape {list(weight.shape)})"
        )
    if C % groups != 0:
        raise jt.JittorValueError(f"conv_transpose3d: in_channels ({C}) must be divisible by groups ({groups})")
    stride = tuple(stride) if isinstance(stride, (tuple, list)) else (stride, stride, stride)
    if stride[0] <= 0 or stride[1] <= 0 or stride[2] <= 0:
        raise jt.JittorValueError(f"conv_transpose3d: non-positive stride is not supported, got stride={stride}")
    dilation = tuple(dilation) if isinstance(dilation, (tuple, list)) else (dilation, dilation, dilation)
    # added
    padding = tuple(padding) if isinstance(padding, (tuple, list)) else (padding, padding, padding)
    output_padding = tuple(output_padding) if isinstance(output_padding, (tuple, list)) else (output_padding, output_padding, output_padding)
    if not (output_padding[0] < max(stride[0], dilation[0])
            and output_padding[1] < max(stride[1], dilation[1])
            and output_padding[2] < max(stride[2], dilation[2])):
        raise jt.JittorValueError(
            f"conv_transpose3d: output_padding {output_padding} must be smaller than max(stride, dilation) "
            f"(stride={stride}, dilation={dilation})"
        )

    stride_d, stride_h, stride_w = stride
    padding_d, padding_h, padding_w = padding
    dilation_d, dilation_h, dilation_w = dilation

    d_out = (D-1) * stride_d + output_padding[0] - 2*padding_d + 1 + (d-1)*dilation_d
    h_out = (H-1) * stride_h + output_padding[1] - 2*padding_h + 1 + (h-1)*dilation_h
    w_out = (W-1) * stride_w + output_padding[2] - 2*padding_w + 1 + (w-1)*dilation_w
    out_channels = o * groups
    out_shape = (N, out_channels, d_out, h_out, w_out)
    if bias is False:
        bias = None
    if i == 0 or o == 0:
        return empty_channel_conv(input, weight, bias, out_shape, groups, transposed=True)
    if bias is not None and not isinstance(bias, jt.Var):
        raise jt.JittorTypeError(f"conv_transpose3d: bias must be None or jt.Var, got {type(bias).__name__}")
    if bias is not None:
        check_volume_bias("conv_transpose3d", x, weight, bias, out_channels)
    if x.dtype != weight.dtype:
        x, weight, _ = align_mixed_float_operands(x, weight)
    kernel = select_kernel("conv_transpose3d", x, weight, out_shape[2:], stride,
                           padding, dilation, groups)
    y = kernel(x, weight, out_shape[2:], stride, padding, dilation, groups) if kernel is not None else None
    if y is None:
        allow_composite("conv_transpose3d", x, weight, bias, stride, padding, dilation, groups, output_padding)
        y = _convolution_reference.conv_transpose3d(x, weight, stride, padding, dilation, out_shape, groups)
    if bias is not None:
        b = bias_for_compute_dtype(y, bias).broadcast(y.shape, [0, 2, 3, 4])
        y = y + b
    return y


def conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    ''' Applies a 1D transposed convolution operator over an input signal.
    Torch-compatible functional interface.

    :param input: the input var of shape ``(N, C_in, L)``
    :type input: jt.Var

    :param weight: the kernel of shape ``(C_in, C_out//groups, kW)``
    :type weight: jt.Var

    :param bias: the optional bias of shape ``(C_out,)``. Default: None
    :type bias: jt.Var, optional

    :param stride: stride of the convolution. Default: 1
    :param padding: ``dilation * (kW - 1) - padding`` zero-padding. Default: 0
    :param output_padding: additional size added to the output. Default: 0
    :param groups: number of blocked connections. Default: 1
    :param dilation: spacing between kernel elements. Default: 1

    Example:
        >>> x = jt.randn(4, 8, 50)
        >>> w = jt.randn(8, 16, 3)
        >>> y = nn.conv_transpose1d(x, w, stride=2)
    '''
    if input.dim() == 2:
        return conv_transpose1d(
            input.unsqueeze(0), weight, bias, stride, padding, output_padding, groups, dilation
        ).squeeze(0)
    if input.dim() != 3:
        raise jt.JittorShapeError(f'Expected 3D input to conv_transpose1d, but got input of size: {list(input.shape)}')
    if weight.dim() != 3:
        raise jt.JittorShapeError(f'Expected 3D weight to conv_transpose1d, but got weight of size: {list(weight.shape)}')
    stride = stride[0] if isinstance(stride, (tuple, list)) else stride
    padding = padding[0] if isinstance(padding, (tuple, list)) else padding
    output_padding = output_padding[0] if isinstance(output_padding, (tuple, list)) else output_padding
    dilation = dilation[0] if isinstance(dilation, (tuple, list)) else dilation
    if (int(groups) == int(input.shape[1]) and int(weight.shape[0]) == int(groups)
            and int(weight.shape[1]) == 1):
        dw_kernel = select_kernel(
            "nn.depthwise_conv_transpose1d", input, weight, bias, stride, padding,
            output_padding, groups, dilation)
        if dw_kernel is not None:
            dw_res = dw_kernel(
                input, weight, bias, stride, padding, output_padding, groups, dilation)
            if dw_res is not None:
                return dw_res
    x = input.unsqueeze(-1)
    w = weight.unsqueeze(-1)
    y = jt.nn.conv_transpose(x, w, bias, (stride, 1), (padding, 0), (output_padding, 0), groups, (dilation, 1))
    return y.squeeze(-1)
