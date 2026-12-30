"""cuDNN adapters shared by convolution functional implementations."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from functools import partial, wraps
import math
import os

import jittor as jt
from jittor._runtime.dispatch import (
    _query_backend, dispatch_context, native_rule, optional_kernel, register_kernel, select_kernel,
)
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.core_api import _output_requires_grad
from jittor.nn.functional._amp import bias_for_compute_dtype
from jittor.nn.functional._layout import channels_last_source, channels_last_view, offer_channels_last



# Why cuDNN at all: jittor's default conv (reindex + broadcast + reduce) fuses
# the *forward* fine, but its *backward* materializes a dense
# ``[N,Cout,Cin,oh,ow,Kh,Kw]`` intermediate (~30 GB for a 256->256 3x3 conv on
# a 2x80x80 batch), OOMing two-stage detectors at batch>=2. cuDNN computes both
# directions in bounded memory.
#
# The backward is the C++ op's (``CudnnConvOp::grad``), not this layer's. It
# used to be written out again here in a ``jt.Function``, because autodiff
# through the raw op returned a wrongly shaped gradient -- the op's ``grad``
# compared against a layout name it never receives and handed the backward ops
# NHWC positions for an NCHW input. That was fixed in the op; the copy here
# stayed, and being a copy it kept winning, so the fix had no effect on
# anything that went through ``conv2d``. One definition now.

#: Where `_inference_filter` keeps, for the weight version it moved, the dense
#: OHWI tensor the weight is now a view of: (weight version, OHWI tensor). The
#: same storage, not a copy.
_FILTER_OHWI = "_jittor_conv_filter"

#: Whether a half-precision convolution without a backward moves its weight
#: into OHWI storage (see `_inference_filter`). The values do not change and
#: nothing is duplicated; only the weight's strides do.
channels_last_filters = True
_epilogue_loaded = False


def _is_ohwi_storage(weight):
    """Whether an OIHW-shaped weight is a view of dense OHWI storage."""
    if weight._storage_is_contiguous() or weight._storage_offset():
        return False
    _, i, kh, kw = weight.shape
    i, kh, kw = int(i), int(kh), int(kw)
    return tuple(weight._storage_strides()) == (kh * kw * i, 1, kw * i, i)


def _inference_filter(x, weight, groups):
    """The filter and its layout for a convolution with no backward.

    For half precision cuDNN runs NHWC kernels, and handed an OIHW filter it
    converts it on every call -- 51 of the 54 ms of layout conversions in a
    20-step SD1.5 sample, for weights that never change there. So the weight
    itself moves into OHWI storage: its values, shape and every reader's
    answer stay what they were (it is read through OIHW strides), and cuDNN
    is handed the same bytes as OHWI. A copy kept beside the weight did the
    same at the price of the convolution weights twice over, 1.1 GB for the
    UNet.

    Only a materialized weight moves. During step capture, express the reorder
    explicitly so constant folding can hoist it and guard its source. Computed
    filters stay on the cuDNN path when their reorder cannot be hoisted.
    """
    if (groups != 1 or _jittor_dtype_name(weight.dtype) not in _HALF
            or (not jt.flags.no_grad and _output_requires_grad(x, weight))):
        return weight, "oihw"
    out_channels, in_channels, kh, kw = map(int, weight.shape)
    if kh == 1 and kw == 1 and weight._storage_is_contiguous():
        return weight.reshape((out_channels, 1, 1, in_channels)), "ohwi"
    state = getattr(weight, "__dict__", None)
    if state is None:
        return weight, "oihw"
    moved = state.get(_FILTER_OHWI)
    if moved is not None and moved[0] == weight.var_ptr:
        return moved[1], "ohwi"
    if _is_ohwi_storage(weight):
        return weight._storage_permute((0, 2, 3, 1)), "ohwi"
    from jittor.autograd.checkpoint import _rematerializing
    from jittor._runtime import step_capture
    if channels_last_filters and step_capture.tracing() and not _rematerializing.get():
        # Conv1d supplies a view of its filter. Follow views only, so filters
        # computed as part of the captured step keep their usual layout.
        source = weight
        while not source.is_finished and source._producer_is_view():
            source = source._input(0)
        if source.is_finished:
            return jt.contiguous(weight._storage_permute((0, 2, 3, 1))), "ohwi"
    # The checkpoint forward also runs under no_grad, but it must leave the
    # captured weight and its version intact until backward.
    if (not channels_last_filters or not weight.is_finished
            or step_capture.tracing() or jt.flags.keep_graph or _rematerializing.get()):
        return weight, "oihw"
    # Materialize dense OHWI explicitly: under the Torch frontend `Tensor.clone`
    # defaults to `preserve_format`, which would keep the transposed view's OIHW
    # strides and force cuDNN's op entry to run a contiguous copy on every call.
    dense = jt.contiguous(weight.transpose(0, 2, 3, 1))
    with jt.flag_scope(transpose_storage_view=1):
        view = dense.transpose(0, 3, 1, 2)
    # Made under `no_grad`, the view is born stopped; a parameter that takes a
    # gradient has to go on taking one.
    view = view.stop_grad() if weight.is_stop_grad() else view.start_grad()
    # Settled now, so the weight answers for its strides; a view moves no data.
    jt.sync([view, dense], False, False)
    weight.update(view)
    state[_FILTER_OHWI] = (weight.var_ptr, dense.stop_grad())
    return dense, "ohwi"


#: Whether a half-precision convolution that records no gradient hands out its
#: result in channels-last storage, as an NCHW view of NHWC memory. Tensor-core
#: kernels compute in NHWC, so with NCHW activations cuDNN converts every input
#: on the way in and every output on the way out, through a workspace -- 147 MB
#: for one ResNet-50 layer at batch 64. The elementwise ops in between keep a
#: view's layout (`propagate_storage_layout`), so the next convolution receives
#: NHWC memory again and reads it as it is. Anything that needs dense NCHW gets
#: it by the ordinary contiguous copy, so values never depend on this.
channels_last_activations = True

_HALF = ("float16", "bfloat16")

#: Ungrouped training convolutions can keep a channels-last input's layout.
#: With tensor-op math, they can also offer that layout to a consumer such as
#: BatchNorm. For strict float32 cuDNN can select NCHW engines even when the
#: descriptors say NHWC, especially for the gradients. Starting an NHWC
#: chain from NCHW in that mode adds activation reorders inside cuDNN.
channels_last_training = True


def _run_channels_last(source, x, filter_, bias, sh, sw, ph, pw, dh, dw, groups, layout, cudnn, dtype):
    x_in = x if source is None else source
    x_nchw = source is None
    w_oihw = (layout == "oihw")
    can_epilogue = (jt.flags.no_grad and not jt.flags.amp_reg and groups == 1
                    and dtype in _HALF
                    and x_in._storage_is_contiguous() and filter_._storage_is_contiguous())
    b_var = bias_for_compute_dtype(x_in, bias) if (can_epilogue and bias is not None) else None
    fused_bias = None
    if can_epilogue:
        x_ver = x_in._saved_storage_version()
        w_ver = filter_._saved_storage_version()
        b_ver = b_var._saved_storage_version() if isinstance(b_var, jt.Var) else None

        def _build_epilogue(scale=None, shift=None, residual=None, act=""):
            if (not jt.flags.no_grad or jt.flags.amp_reg
                    or x_in._saved_storage_version() != x_ver
                    or filter_._saved_storage_version() != w_ver):
                return None
            if b_var is not None:
                if b_var._saved_storage_version() != b_ver or scale is not None or shift is not None:
                    return None
                eff_bias = b_var
            else:
                eff_bias = shift
            epilogue = select_kernel("conv2d.epilogue", x_in)
            if epilogue is None:
                global _epilogue_loaded
                if not _epilogue_loaded:
                    _epilogue_loaded = True
                    try:
                        from jittor.backends.cuda.kernels.nn import cudnn_conv_epilogue_cuda as _  # noqa: F401
                    except ImportError:
                        pass
                    epilogue = select_kernel("conv2d.epilogue", x_in)
                if epilogue is None:
                    return None
            return epilogue(
                x_in, filter_,
                x_nchw=x_nchw, w_oihw=w_oihw,
                stride=(sh, sw), padding=(ph, pw), dilation=(dh, dw),
                scale=scale, bias=eff_bias, residual=residual, act=act,
            )

        if not w_oihw and b_var is not None:
            fused_bias = _build_epilogue()

    if fused_bias is not None:
        view, y_out = fused_bias
    else:
        y = cudnn.cudnn_conv(
            x_in, filter_, sh, sw, ph, pw, dh, dw, groups,
            "abcd" if x_nchw else "acdb", layout, "acdb")
        if bias is not None:
            y_out = y + bias_for_compute_dtype(y, bias)
        else:
            y_out = y
        view = channels_last_view(y_out)

    if can_epilogue:
        from jittor.nn.functional.activation import offer_activation

        def _activate(kind):
            if kind not in ("relu", "silu", "gelu_tanh", "sigmoid"):
                return None
            res = _build_epilogue(act=kind)
            return None if res is None else res[0]

        def _residual(kind, r, storage=False):
            if kind not in ("relu", "silu", "gelu_tanh", "sigmoid"):
                return None
            r_nhwc = r if storage else channels_last_source(r)
            if r_nhwc is None:
                return None
            res = _build_epilogue(residual=r_nhwc, act=kind)
            return None if res is None else res[0]

        if b_var is None:
            view.__dict__["_jt_conv_affine"] = (view.id, _build_epilogue)
        offer_activation(view, _activate, residual=_residual, storage=y_out)
    return view


@native_rule("same_float:cudnn_conv")
def _supports_conv2d(x, weight, bias, stride, padding, dilation, groups,
                     *, _depthwise_fast_path=True):
    return x.dtype == weight.dtype and get_library_ops("cudnn") is not None


def _pair_direct_conv2d_args(optional):
    # Direct callers of the optional entry also pass scalars. Normalize
    # before selection, since other candidates inspect pairs. The registered
    # implementation (and its identity for native selection) stays unchanged.
    @wraps(optional.__wrapped__)
    def direct(x, weight, bias, stride, padding, dilation, groups, **kwargs):
        if type(stride) is int:
            stride = (stride, stride)
        if type(padding) is int:
            padding = (padding, padding)
        if type(dilation) is int:
            dilation = (dilation, dilation)
        return optional(x, weight, bias, stride, padding, dilation, groups, **kwargs)
    return direct


@_pair_direct_conv2d_args
@optional_kernel("conv2d", "cuda", dtypes={"float16", "float32", "bfloat16"},
                 supports=_supports_conv2d, priority=10)
def _try_cudnn_conv2d(x, weight, bias, stride, padding, dilation, groups,
                      *, _depthwise_fast_path=True):
    ''' Return a cuDNN-backed conv2d result, or None if cuDNN isn't applicable
    so the caller falls back to the reindex path. '''
    sh, sw = stride   if isinstance(stride, tuple)   else (stride, stride)
    ph, pw = padding  if isinstance(padding, tuple)  else (padding, padding)
    dh, dw = dilation if isinstance(dilation, tuple) else (dilation, dilation)
    # Native same_float selection normally skips the Python predicate.
    # Read live ops before touching storage, even if the library was reset.
    cudnn = get_library_ops("cudnn")
    if cudnn is None:
        return None
    dtype = _jittor_dtype_name(x.dtype)
    needs_grad = not jt.flags.no_grad and _output_requires_grad(x, weight, bias)
    filter_, layout = weight, "oihw"
    # A trainable bias alone needs a differentiable output but still
    # permits packing. Keep the three-argument filter hook for capture.
    if (groups == 1 and dtype in _HALF
            and (not needs_grad or (bias is not None and not weight.requires_grad
                                    and not x.requires_grad))):
        filter_, layout = _inference_filter(x, weight, groups)

    # Preserve an existing FP32 channels-last chain without changing the
    # layout of ordinary NCHW inference. Pack the filter as a graph operation:
    # unlike the half-precision cache above, it must observe later writes too.
    if (not needs_grad and channels_last_activations and groups == 1
            and dtype == "float32" and not jt.flags.amp_reg):
        source = channels_last_source(x)
        if source is not None:
            filter_, layout = weight._storage_permute((0, 2, 3, 1)).contiguous(), "ohwi"
            return _run_channels_last(source, x, filter_, bias, sh, sw, ph, pw, dh, dw,
                                      groups, layout, cudnn, dtype).stop_grad()

    training = (needs_grad and channels_last_training and groups == 1
                and (dtype in _HALF or dtype == "float32"))
    if training or (channels_last_activations and dtype in _HALF and not needs_grad):
        source = channels_last_source(x)
        if source is None:
            # A dense copy still to be made of a channels-last activation --
            # Diffusers takes `.contiguous()` before every shortcut convolution
            # -- read where it lies instead: the copy, a transpose of the whole
            # activation (823 us for an SD1.5 VAE one), is then never made.
            if x._is_pending_contiguous():
                source = channels_last_source(x._input(0))
        if source is not None or not training:
            return _run_channels_last(source, x, filter_, bias, sh, sw, ph, pw, dh, dw,
                                      groups, layout, cudnn, dtype)
    y = cudnn.cudnn_conv(x, filter_, sh, sw, ph, pw, dh, dw, groups, "abcd", layout)
    if bias is not None:
        y = y + bias_for_compute_dtype(y, bias).broadcast(y.shape, [0, 2, 3])
    if training and (dtype in _HALF or _query_backend(dispatch_context, x, weight) != "cuda"
                     or jt.core.float32_precision_state()[1] != "highest"):
        offer_channels_last(y, partial(_run_channels_last, None, x, filter_, bias, sh, sw,
                                       ph, pw, dh, dw, groups, layout, cudnn, dtype))
    return y

# Same story for the transpose: the forward *is* the conv-backward-x op, and
# ``CudnnConvBackwardXOp::grad`` defines its backward. This layer only has to
# work out the output size cuDNN needs told.

_FLOATS = ("float16", "bfloat16", "float32", "float64")
_ORIG_ENVIRON = os.environ
_ENVIRON_DATA = (
    getattr(os.environ, "_data", None)
    if os.supports_bytes_environ else None
)
_ENV_CUDNN3D_KEY_B = b"JITTOR_CUDNN3D_HALF_NATIVE"


def _cudnn3d_half_fallback_enabled():
    if os.environ is _ORIG_ENVIRON and _ENVIRON_DATA is not None:
        return _ENVIRON_DATA.get(_ENV_CUDNN3D_KEY_B) == b"0"
    return os.environ.get("JITTOR_CUDNN3D_HALF_NATIVE", "1") == "0"


def _pair_int(value):
    return (value[0], value[1]) if isinstance(value, (tuple, list)) else (value, value)


def _conv_transpose2d_output_padding_fits_stride(stride, output_padding):
    sh, sw = _pair_int(stride)
    oph, opw = _pair_int(output_padding)
    return oph < sh and opw < sw


def _supports_conv_transpose2d(x, weight, bias, stride, padding, output_padding, dilation, groups):
    # cuDNN's backward-data primitive represents the forward-convolution inverse,
    # which only maps back to the input spatial extent when output_padding < stride.
    # Valid dilated geometries with stride <= output_padding < dilation use the composite path.
    if not _conv_transpose2d_output_padding_fits_stride(stride, output_padding):
        return False
    return x.dtype == weight.dtype and get_library_ops("cudnn") is not None


@optional_kernel("conv_transpose2d", "cuda", dtypes={"float16", "float32", "bfloat16"},
                 supports=_supports_conv_transpose2d)
def _try_cudnn_conv_transpose2d(x, weight, bias, stride, padding, output_padding, dilation, groups):
    ''' cuDNN-backed conv_transpose2d, or None to fall back to the reindex path. '''
    cudnn = get_library_ops("cudnn")
    if cudnn is None:
        return None
    sh, sw = _pair_int(stride)
    ph, pw = _pair_int(padding)
    oph, opw = _pair_int(output_padding)
    dh, dw = _pair_int(dilation)
    if oph >= sh or opw >= sw:
        return None
    _, _, H, W = x.shape
    _, _, Kh, Kw = weight.shape
    oH = (H - 1) * sh - 2 * ph + dh * (Kh - 1) + oph + 1
    oW = (W - 1) * sw - 2 * pw + dw * (Kw - 1) + opw + 1
    y = cudnn.cudnn_conv_backward_x(
        weight, x, oH, oW, sh, sw, ph, pw, dh, dw, groups)
    if bias is not None and isinstance(bias, jt.Var):
        y = y + bias_for_compute_dtype(y, bias).broadcast(y.shape, [0, 2, 3])
    return y

# cuDNN 3D convolution needs fp32 accumulation and tensor-op math enabled for
# fp16/bf16 descriptors on some CUDA/cuDNN combinations. The C++ op configures
# that path by default; keep a fallback switch for isolating driver regressions.
_CUDNN_3D_HALF_DTYPES = ("float16", "bfloat16")

def _cudnn_conv3d_fp16_safe(op, x, weight, *args):
    if not _cudnn3d_half_fallback_enabled():
        return op(x, weight, *args)
    xd, wd = _jittor_dtype_name(x.dtype), _jittor_dtype_name(weight.dtype)
    half = xd if xd in _CUDNN_3D_HALF_DTYPES else (wd if wd in _CUDNN_3D_HALF_DTYPES else None)
    if half is None:
        return op(x, weight, *args)
    # Run in fp32 (cuDNN has a working fp32 3D-conv algo), then cast back.
    y = op(x.float32(), weight.float32(), *args)
    return y.cast(half)


@native_rule("same_float:cudnn_conv3d")
def _supports_conv3d(x, weight, stride, padding, dilation, groups):
    return (x.dtype == weight.dtype
            and _jittor_dtype_name(x.dtype) in _FLOATS
            and get_library_ops("cudnn") is not None)


def _conv3d_nonoverlapping_patches(x, weight, stride, padding, dilation, groups, *, cudnn=None):
    # With an exact non-overlapping tiling, each input is consumed once by
    # the patch gather. A channels-last 1x1 convolution can then operate on
    # whole patches with Tensor Cores and keep cuDNN's FP32 accumulation.
    # Reject non-matching geometries first so common padded/strided 3D convs
    # avoid dtype/autograd/dispatch_context overhead.
    if (groups != 1 or any(padding) or tuple(dilation) != (1, 1, 1)
            or x.ndim != 5 or weight.ndim != 5):
        return None
    out_channels, weight_channels, kd, kh, kw = weight.shape
    if (kd, kh, kw) != stride:
        return None
    dtype = _jittor_dtype_name(x.dtype)
    if (dtype not in _HALF or x.dtype != weight.dtype
            or jt.flags.amp_reg or _output_requires_grad(x, weight)
            or _cudnn3d_half_fallback_enabled()
            or dispatch_context(x, weight).backend != "cuda"):
        return None
    batch, channels, sd_in, sh_in, sw_in = x.shape
    if (channels != weight_channels
            or min(batch, channels, out_channels, sd_in, sh_in, sw_in, kd, kh, kw) <= 0
            or sd_in % kd or sh_in % kh or sw_in % kw):
        return None
    patch_size = channels * kd * kh * kw
    if patch_size % 8 or out_channels % 8:
        return None
    if cudnn is None:
        cudnn = get_library_ops("cudnn")
        if cudnn is None:
            return None
    depth, height, width = sd_in // kd, sh_in // kh, sw_in // kw
    patches = x.reindex(
        (batch, depth, height, width, patch_size),
        ["i0", f"i4/{kd * kh * kw}", f"i1*{kd}+i4/{kh * kw}%{kd}",
         f"i2*{kh}+i4/{kw}%{kh}", f"i3*{kw}+i4%{kw}"],
    )
    y = cudnn.cudnn_conv(
        patches.reshape((batch, depth * height, width, patch_size)),
        weight.reshape((out_channels, 1, 1, patch_size)),
        1, 1, 0, 0, 1, 1, 1, "acdb", "ohwi", "acdb",
    )
    return y.reshape((batch, depth, height, width, out_channels))._storage_permute((0, 4, 1, 2, 3))


@optional_kernel("conv3d", "cuda", supports=_supports_conv3d)
def _try_cudnn_conv3d(x, weight, stride, padding, dilation, groups):
    cudnn = get_library_ops("cudnn")
    if cudnn is None:
        return None
    if groups == 1 and not (padding[0] or padding[1] or padding[2]) and dilation == (1, 1, 1):
        y = _conv3d_nonoverlapping_patches(
            x, weight, stride, padding, dilation, groups, cudnn=cudnn)
        if y is not None:
            return y
    if not _cudnn3d_half_fallback_enabled():
        return cudnn.cudnn_conv3d(
            x, weight,
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            dilation[0], dilation[1], dilation[2],
            groups,
        )
    return _cudnn_conv3d_fp16_safe(cudnn.cudnn_conv3d,
                                  x, weight, *stride, *padding, *dilation, groups)


@native_rule("same_float:cudnn_conv3d_backward_x")
def _supports_conv_transpose3d(x, weight, output_shape, stride, padding, dilation, groups):
    return (x.dtype == weight.dtype
            and _jittor_dtype_name(x.dtype) in _FLOATS
            and get_library_ops("cudnn") is not None)


@optional_kernel("conv_transpose3d", "cuda", supports=_supports_conv_transpose3d)
def _try_cudnn_conv_transpose3d(x, weight, output_shape, stride, padding, dilation, groups):
    cudnn = get_library_ops("cudnn")
    if cudnn is None:
        return None
    if not _cudnn3d_half_fallback_enabled():
        return cudnn.cudnn_conv3d_backward_x(
            weight, x,
            output_shape[0], output_shape[1], output_shape[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            dilation[0], dilation[1], dilation[2],
            groups,
        )
    return _cudnn_conv3d_fp16_safe(cudnn.cudnn_conv3d_backward_x,
                                  weight, x, *output_shape, *stride, *padding, *dilation, groups)


for _backend in ("rocm_legacy", "corex_legacy"):
    register_kernel("conv2d", _backend, _try_cudnn_conv2d.__wrapped__,
                    dtypes={"float16", "float32", "bfloat16"},
                    supports=_supports_conv2d, priority=10)
    register_kernel("conv_transpose2d", _backend, _try_cudnn_conv_transpose2d.__wrapped__,
                    dtypes={"float16", "float32", "bfloat16"}, supports=_supports_conv_transpose2d)
    register_kernel("conv3d", _backend, _try_cudnn_conv3d.__wrapped__,
                    supports=_supports_conv3d)
    register_kernel("conv_transpose3d", _backend, _try_cudnn_conv_transpose3d.__wrapped__,
                    supports=_supports_conv_transpose3d)
del _backend
