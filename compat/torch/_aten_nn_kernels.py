"""ATen signatures and eager kernels for activations, pooling, padding, and upsampling."""
import jittor as jt


_SELU_ALPHA = 1.6732632423543772848170429916717
_SELU_SCALE = 1.0507009873554804934193349852946

ATEN_NN_KERNEL_NAMES = frozenset((
    "hardtanh", "hardtanh_",
    "leaky_relu", "leaky_relu_",
    "elu", "elu_",
    "celu", "celu_",
    "selu", "selu_",
    "mish", "mish_",
    "hardswish", "hardswish_",
    "hardsigmoid", "hardsigmoid_",
    "max_pool2d_with_indices",
    "avg_pool2d",
    "adaptive_avg_pool2d",
    "_adaptive_avg_pool2d",
    "constant_pad_nd",
    "reflection_pad2d",
    "replication_pad2d",
    "upsample_nearest2d",
    "upsample_bilinear2d",
))


def register_signatures(_ops):
    """Register PyTorch 2.11 ATen signatures for forward NN kernels."""
    _ops("hardtanh", "default out",
         default="Tensor self, Scalar min_val=-1, Scalar max_val=1",
         out="Tensor self, Scalar min_val=-1, Scalar max_val=1, *, Tensor out",
    )
    _ops("hardtanh_", "default",
         default="Tensor self, Scalar min_val=-1, Scalar max_val=1",
    )
    _ops("leaky_relu", "default out",
         default="Tensor self, Scalar negative_slope=0.01",
         out="Tensor self, Scalar negative_slope=0.01, *, Tensor out",
    )
    _ops("leaky_relu_", "default",
         default="Tensor self, Scalar negative_slope=0.01",
    )
    _ops("elu", "default out",
         default="Tensor self, Scalar alpha=1, Scalar scale=1, Scalar input_scale=1",
         out="Tensor self, Scalar alpha=1, Scalar scale=1, Scalar input_scale=1, *, Tensor out",
    )
    _ops("elu_", "default",
         default="Tensor self, Scalar alpha=1, Scalar scale=1, Scalar input_scale=1",
    )
    _ops("celu", "",
         default="Tensor self, Scalar alpha=1.",
         out="Tensor self, Scalar alpha=1., *, Tensor out",
    )
    _ops("celu_", "",
         default="Tensor self, Scalar alpha=1.",
    )
    _ops("mish", "default out",
         default="Tensor self",
         out="Tensor self, *, Tensor out",
    )
    _ops("mish_", "default",
         default="Tensor self",
    )
    _ops("hardswish", "default out",
         default="Tensor self",
         out="Tensor self, *, Tensor out",
    )
    _ops("hardsigmoid", "default out",
         default="Tensor self",
         out="Tensor self, *, Tensor out",
    )
    _ops("max_pool2d_with_indices", "default out",
         default="Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0, int[2] dilation=1, bool ceil_mode=False",
         out="Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0, int[2] dilation=1, bool ceil_mode=False, *, Tensor out, Tensor indices",
    )
    _ops("avg_pool2d", "default out",
         default="Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0, bool ceil_mode=False, bool count_include_pad=True, int? divisor_override=None",
         out="Tensor self, int[2] kernel_size, int[2] stride=[], int[2] padding=0, bool ceil_mode=False, bool count_include_pad=True, int? divisor_override=None, *, Tensor out",
    )
    _ops("adaptive_avg_pool2d", "out",
         default="Tensor self, SymInt[2] output_size",
         out="Tensor self, SymInt[2] output_size, *, Tensor out",
    )
    _ops("_adaptive_avg_pool2d", "default",
         default="Tensor self, SymInt[2] output_size",
    )
    _ops("constant_pad_nd", "",
         default="Tensor self, SymInt[] pad, Scalar value=0",
         out="Tensor self, SymInt[] pad, Scalar value=0, *, Tensor out",
    )
    _ops("reflection_pad2d", "default out",
         default="Tensor self, SymInt[4] padding",
         out="Tensor self, SymInt[4] padding, *, Tensor out",
    )
    _ops("replication_pad2d", "default out",
         default="Tensor self, SymInt[4] padding",
         out="Tensor self, SymInt[4] padding, *, Tensor out",
    )
    _ops("upsample_nearest2d", "default out",
         default="Tensor self, SymInt[2] output_size, float? scales_h=None, float? scales_w=None",
         vec="Tensor input, SymInt[]? output_size, float[]? scale_factors",
         out="Tensor self, SymInt[2] output_size, float? scales_h=None, float? scales_w=None, *, Tensor out",
    )
    _ops("upsample_bilinear2d", "default out",
         default="Tensor self, SymInt[2] output_size, bool align_corners, float? scales_h=None, float? scales_w=None",
         vec="Tensor input, SymInt[]? output_size, bool align_corners, float[]? scale_factors",
         out="Tensor self, SymInt[2] output_size, bool align_corners, float? scales_h=None, float? scales_w=None, *, Tensor out",
    )


def dispatch_nn_aten(op_name, args, kwargs=None, *, inplace_target=None):
    """Dispatch a forward NN operator through ``TorchDispatchMode`` when active."""
    from .context import get_install_context
    from .wrapper_subclass import dispatch_torch_dispatch

    aten = get_install_context(jt).target_namespace.ops.aten
    op = getattr(getattr(aten, op_name), "default")
    version = None
    if inplace_target is not None:
        inplace_target._check_inplace_autograd()
        version = inplace_target.inplace_version
    handled, result = dispatch_torch_dispatch(op, args, kwargs or {})
    if handled and inplace_target is not None and inplace_target.inplace_version == version:
        inplace_target._record_inplace_write()
    return handled, result


def _as_pair_arg(value):
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    v = int(value)
    return [v, v]


def _trim_defaults(values, defaults):
    end = len(values)
    while end > 0 and values[end - 1] == defaults[end - 1]:
        end -= 1
    return tuple(values[:end])


def build_max_pool2d_args(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False):
    ks = _as_pair_arg(kernel_size)
    st = [] if stride is None else _as_pair_arg(stride)
    pd = _as_pair_arg(padding)
    dl = _as_pair_arg(1 if dilation is None else dilation)
    tail = _trim_defaults(
        (st, pd, dl, bool(ceil_mode)),
        ([], [0, 0], [1, 1], False),
    )
    return (input, ks, *tail)


def build_avg_pool2d_args(input, kernel_size, stride=None, padding=0,
                          ceil_mode=False, count_include_pad=True, divisor_override=None):
    ks = _as_pair_arg(kernel_size)
    st = [] if stride is None else _as_pair_arg(stride)
    pd = _as_pair_arg(padding)
    tail = _trim_defaults(
        (st, pd, bool(ceil_mode), bool(count_include_pad), divisor_override),
        ([], [0, 0], False, True, None),
    )
    return (input, ks, *tail)


def _normalize_stride_arg(stride):
    if stride is None:
        return None
    if isinstance(stride, (list, tuple)) and len(stride) == 0:
        return None
    return tuple(stride) if isinstance(stride, list) else stride


def _call_elu_scaled(F, x, alpha, scale, input_scale, inplace):
    if scale == 1 and input_scale == 1:
        return F.elu(x, alpha=alpha, inplace=inplace)
    if (input_scale == 1
            and abs(float(alpha) - _SELU_ALPHA) < 1e-6
            and abs(float(scale) - _SELU_SCALE) < 1e-6):
        return F.selu(x, inplace=inplace)
    from .installers.nn.functional import _activation_result, _check_activation_input, _check_inplace_trainable, _inplace_view_src
    _check_activation_input(x, "elu")
    if inplace and not jt.flags.no_grad and x.requires_grad:
        _check_inplace_trainable(x)
    src = _inplace_view_src(x, inplace)
    le_zero = src <= 0
    neg_in = jt.ternary(le_zero, src * input_scale, 0.0)
    out = jt.ternary(le_zero, scale * alpha * jt.expm1(neg_in), scale * src)
    return _activation_result(x, out, inplace)


def _upsample_2d_with_scales(F, x, out_size, mode, align_corners, scales_h, scales_w):
    if scales_h is None and scales_w is None:
        kw = {"mode": mode} if mode == "nearest" else {"mode": mode, "align_corners": align_corners}
        return F.interpolate(x, size=out_size, **kw)
    if align_corners:
        return F.interpolate(x, size=out_size, mode=mode, align_corners=True)
    n, c, h, w = (int(d) for d in x.shape)
    out_h, out_w = out_size
    if out_h <= 0 or out_w <= 0:
        raise RuntimeError(f"Output size ({out_h}, {out_w}) must be positive")
    if mode == "bilinear" and out_h == h and out_w == w:
        return x.clone()
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    from jittor.nn.functional.interpolation import _interpolate as _interp_coords
    nid, cid, hid, wid = jt.index((n, c, out_h, out_w))
    in_dtype = _jittor_dtype_name(x.dtype)
    if in_dtype == "float64":
        hid, wid = hid.float64(), wid.float64()
    cpu_input = getattr(x, "is_cuda", False) is False
    if scales_h is None:
        scale_h = h / out_h
    elif (mode == "nearest" or (cpu_input and mode == "bilinear")) and out_h == h:
        scale_h = 1.0
    else:
        scale_h = 1.0 / float(scales_h)
    if scales_w is None:
        scale_w = w / out_w
    elif (mode == "nearest" or (cpu_input and mode == "bilinear")) and out_w == w:
        scale_w = 1.0
    else:
        scale_w = 1.0 / float(scales_w)
    if mode == "nearest":
        xh = jt.floor(hid * scale_h).clamp(0, h - 1)
        yw = jt.floor(wid * scale_w).clamp(0, w - 1)
    else:
        xh = ((hid + 0.5) * scale_h - 0.5).clamp(0, h - 1)
        yw = ((wid + 0.5) * scale_w - 0.5).clamp(0, w - 1)
    res = _interp_coords(x, xh, yw, (nid, cid), mode)
    if mode == "bilinear" and _jittor_dtype_name(res.dtype) != in_dtype:
        res = res.cast(x.dtype)
    return res


def call_aten_nn_kernel(torch_mod, name, args, kwargs, overload="default"):
    """Execute one of ``ATEN_NN_KERNEL_NAMES`` eagerly on Jittor tensors."""
    F = torch_mod.nn.functional
    if name in ("hardtanh", "hardtanh_"):
        x = args[0]
        min_val = args[1] if len(args) > 1 else kwargs.get("min_val", -1.0)
        max_val = args[2] if len(args) > 2 else kwargs.get("max_val", 1.0)
        return F.hardtanh(x, min_val=min_val, max_val=max_val, inplace=name.endswith("_"))
    if name in ("leaky_relu", "leaky_relu_"):
        x = args[0]
        slope = args[1] if len(args) > 1 else kwargs.get("negative_slope", 0.01)
        return F.leaky_relu(x, negative_slope=slope, inplace=name.endswith("_"))
    if name in ("elu", "elu_"):
        x = args[0]
        alpha = args[1] if len(args) > 1 else kwargs.get("alpha", 1.0)
        scale = args[2] if len(args) > 2 else kwargs.get("scale", 1.0)
        input_scale = args[3] if len(args) > 3 else kwargs.get("input_scale", 1.0)
        return _call_elu_scaled(F, x, alpha, scale, input_scale, name.endswith("_"))
    if name in ("celu", "celu_"):
        x = args[0]
        alpha = args[1] if len(args) > 1 else kwargs.get("alpha", 1.0)
        return F.celu(x, alpha=alpha, inplace=name.endswith("_"))
    if name in ("selu", "selu_"):
        return F.selu(args[0], inplace=name.endswith("_"))
    if name in ("mish", "mish_"):
        return F.mish(args[0], inplace=name.endswith("_"))
    if name in ("hardswish", "hardswish_"):
        return F.hardswish(args[0], inplace=name.endswith("_"))
    if name in ("hardsigmoid", "hardsigmoid_"):
        return F.hardsigmoid(args[0], inplace=name.endswith("_"))
    if name == "max_pool2d_with_indices":
        x = args[0]
        ks = args[1]
        stride = _normalize_stride_arg(args[2] if len(args) > 2 else kwargs.get("stride", []))
        padding = args[3] if len(args) > 3 else kwargs.get("padding", 0)
        dilation = args[4] if len(args) > 4 else kwargs.get("dilation", 1)
        ceil_mode = bool(args[5] if len(args) > 5 else kwargs.get("ceil_mode", False))
        return F.max_pool2d(
            x, ks, stride=stride, padding=padding, dilation=dilation,
            ceil_mode=ceil_mode, return_indices=True,
        )
    if name == "avg_pool2d":
        x = args[0]
        ks = args[1]
        stride = _normalize_stride_arg(args[2] if len(args) > 2 else kwargs.get("stride", []))
        padding = args[3] if len(args) > 3 else kwargs.get("padding", 0)
        ceil_mode = bool(args[4] if len(args) > 4 else kwargs.get("ceil_mode", False))
        count_include_pad = bool(args[5] if len(args) > 5 else kwargs.get("count_include_pad", True))
        divisor_override = args[6] if len(args) > 6 else kwargs.get("divisor_override", None)
        return F.avg_pool2d(
            x, ks, stride=stride, padding=padding, ceil_mode=ceil_mode,
            count_include_pad=count_include_pad, divisor_override=divisor_override,
        )
    if name in ("adaptive_avg_pool2d", "_adaptive_avg_pool2d"):
        x = args[0]
        out_size = tuple(int(v) for v in args[1])
        return F.adaptive_avg_pool2d(x, out_size)
    if name == "constant_pad_nd":
        x = args[0]
        pad = tuple(int(v) for v in args[1])
        val = args[2] if len(args) > 2 else kwargs.get("value", 0)
        return F.pad(x, pad, mode="constant", value=val)
    if name == "reflection_pad2d":
        return F.pad(args[0], tuple(int(v) for v in args[1]), mode="reflect")
    if name == "replication_pad2d":
        return F.pad(args[0], tuple(int(v) for v in args[1]), mode="replicate")
    if name == "upsample_nearest2d":
        x = args[0]
        if overload == "vec":
            out_size = args[1]
            scale_factors = args[2]
            return F.interpolate(x, size=out_size, scale_factor=scale_factors, mode="nearest")
        out_size = tuple(int(v) for v in args[1])
        scales_h = args[2] if len(args) > 2 else kwargs.get("scales_h", None)
        scales_w = args[3] if len(args) > 3 else kwargs.get("scales_w", None)
        return _upsample_2d_with_scales(F, x, out_size, "nearest", False, scales_h, scales_w)
    if name == "upsample_bilinear2d":
        x = args[0]
        if overload == "vec":
            out_size = args[1]
            align_corners = bool(args[2])
            scale_factors = args[3]
            return F.interpolate(
                x, size=out_size, scale_factor=scale_factors,
                mode="bilinear", align_corners=align_corners,
            )
        out_size = tuple(int(v) for v in args[1])
        align_corners = bool(args[2])
        scales_h = args[3] if len(args) > 3 else kwargs.get("scales_h", None)
        scales_w = args[4] if len(args) > 4 else kwargs.get("scales_w", None)
        return _upsample_2d_with_scales(F, x, out_size, "bilinear", align_corners, scales_h, scales_w)
    raise AttributeError(f"torch.ops.aten.{name} has no eager kernel")
