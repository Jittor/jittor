"""Tensor operations shared with the TorchVision compatibility facade."""

from operator import index
import sys

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.dispatch import try_dispatch

from .frontend import tensor_frontend
from .tensor_state import compatibility_owner


_VISION_FLOAT_DTYPES = ("float16", "bfloat16", "float32", "float64")
_VISION_AUTOCAST_DTYPES = ("float16", "bfloat16", "float32")


def _vision_device_type(var):
    if getattr(var, "_is_meta", False):
        return "meta"
    backend = int(getattr(var, "placement_backend", -1))
    if backend == 0:
        return "cpu"
    if backend > 0:
        return "npu" if getattr(jt.compiler, "has_acl", 0) else "cuda"
    dev = getattr(var, "device", None)
    if dev is not None:
        return getattr(dev, "type", None) or str(dev).split(":")[0]
    return ("npu" if getattr(jt.compiler, "has_acl", 0) else "cuda") if jt.flags.use_cuda else "cpu"


def _autocast_allows_vision_mixed_floats(primary, *others):
    from .amp import autocast_dtype
    dev = _vision_device_type(primary)
    if autocast_dtype(None if dev == "meta" else dev) is None:
        return False
    if dtype_name(primary.dtype) not in _VISION_AUTOCAST_DTYPES:
        return False
    for tensor in others:
        if tensor is None:
            continue
        if _vision_device_type(tensor) != dev:
            return False
        if dtype_name(tensor.dtype) not in _VISION_AUTOCAST_DTYPES:
            return False
    return True


def _pair(value):
    if isinstance(value, (list, tuple)):
        h, w = value
        return index(h), index(w)
    return index(value), index(value)


def deform_conv2d(input, offset, weight, bias=None, stride=(1, 1), padding=(0, 0),
                  dilation=(1, 1), mask=None):
    """Deformable convolution with interleaved (dy, dx) and optional modulation."""
    if input.ndim != 4 or weight.ndim != 4 or offset.ndim != 4:
        raise ValueError("deform_conv2d expects rank-four input, weight and offset")
    n, channels, height, width = input.shape
    out_channels, per_group, kh, kw = weight.shape
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    if min(channels, out_channels, per_group, kh, kw, sh, sw, dh, dw) <= 0 or min(ph, pw) < 0:
        raise ValueError("invalid deform_conv2d channels or convolution geometry")
    oh = (height + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (width + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    k = kh * kw
    groups, rem = divmod(channels, per_group)
    if rem or out_channels % groups:
        raise ValueError("incompatible deform_conv2d weight groups")
    og, rem = divmod(offset.shape[1], 2 * k)
    if not og or rem or channels % og:
        raise ValueError("incompatible deform_conv2d offset groups")
    if min(oh, ow) <= 0 or tuple(offset.shape) != (n, 2 * og * k, oh, ow):
        raise ValueError("offset shape does not match deform_conv2d output")
    if mask is not None and tuple(mask.shape) != (n, og * k, oh, ow):
        raise ValueError("mask shape does not match offset groups and output")
    if bias is not None and tuple(bias.shape) != (out_channels,):
        raise ValueError("bias must have one entry per output channel")
    dtype = dtype_name(input.dtype)
    if dtype not in _VISION_FLOAT_DTYPES:
        raise TypeError("deform_conv2d expects a common floating-point dtype")
    if any(v is not None and dtype_name(v.dtype) != dtype for v in (weight, offset, mask, bias)):
        if not _autocast_allows_vision_mixed_floats(input, weight, offset, mask, bias):
            raise TypeError("deform_conv2d expects a common floating-point dtype")
    acc = "float64" if dtype == "float64" else "float32"
    with tensor_frontend(type(input), like=input), jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        # Coordinates are shared within offset groups. Gather the four neighbours
        # with zero extension, leaving interpolation and modulation on the AD graph.
        coords = offset.cast(acc).reshape((n, og, k, 2, oh, ow))
        grid = (1, 1, k, oh, ow)
        tap = jt.index(grid, 2)
        y = coords[:, :, :, 0] + (jt.index(grid, 3) * sh - ph + (tap // kw) * dh).cast(acc)
        x = coords[:, :, :, 1] + (jt.index(grid, 4) * sw - pw + (tap % kw) * dw).cast(acc)
        iy, ix = y.floor().int32(), x.floor().int32()
        shared = (n, og, 1, k, oh, ow)
        dy = (y - iy.cast(acc)).reshape(shared)
        dx = (x - ix.cast(acc)).reshape(shared)
        features = input.cast(acc).reshape((n, og, channels // og, height, width))
        shape = (n, og, channels // og, k, oh, ow)

        def sample(row, col):
            return features.reindex(shape, ("i0", "i1", "i2", "@e0(i0,i1,i3,i4,i5)",
                                            "@e1(i0,i1,i3,i4,i5)"), extras=[row, col])

        columns = ((1 - dy) * ((1 - dx) * sample(iy, ix) + dx * sample(iy, ix + 1))
                   + dy * ((1 - dx) * sample(iy + 1, ix) + dx * sample(iy + 1, ix + 1)))
        if mask is not None:
            columns = columns * mask.cast(acc).reshape(shared)
        # Convolution groups partition channels independently of offset groups.
        columns = columns.reshape((n, groups, per_group * k, oh * ow))
        # Equal ranks let matmul dispatch to batched GEMM. Only the kernels
        # broadcast across images, never the product over the reduction axis.
        kernels = weight.cast(acc).reshape((1, groups, out_channels // groups, per_group * k))
        kernels = kernels.expand((n, groups, out_channels // groups, per_group * k))
        result = jt.matmul(kernels, columns).reshape((n, out_channels, oh, ow))
        if bias is not None:
            result = result + bias.cast(acc).reshape((1, out_channels, 1, 1))
        return result.cast(dtype)


class DeformConv2d(compatibility_owner(jt).nn.Module):
    """Learnable weights and bias for :func:`deform_conv2d`."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True):
        super().__init__()
        if groups <= 0 or in_channels % groups or out_channels % groups:
            raise ValueError("groups must be positive and divide both channel counts")
        self.in_channels, self.out_channels, self.groups = in_channels, out_channels, groups
        self.kernel_size, self.stride = _pair(kernel_size), _pair(stride)
        self.padding, self.dilation = _pair(padding), _pair(dilation)
        torch = compatibility_owner(jt)
        self.weight = torch.nn.Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))
        self.bias = torch.nn.Parameter(torch.empty(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        torch = compatibility_owner(jt)
        bound = (self.weight.shape[1] * self.kernel_size[0] * self.kernel_size[1]) ** -0.5
        torch.nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input, offset, mask=None):
        return deform_conv2d(input, offset, self.weight, self.bias, self.stride,
                             self.padding, self.dilation, mask)


class FrozenBatchNorm2d(compatibility_owner(jt).nn.Module):
    """BatchNorm2d where batch statistics and affine parameters are fixed."""

    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        torch = compatibility_owner(jt)
        self.eps = eps
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        num_batches_tracked_key = prefix + "num_batches_tracked"
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        scale = w * (rv + self.eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias

    def __repr__(self):
        return f"{self.__class__.__name__}({self.weight.shape[0]}, eps={self.eps})"


def _pack_rois(features, boxes):
    if isinstance(boxes, (list, tuple)):
        rows = []
        for image, coordinates in enumerate(boxes):
            if coordinates.ndim != 2 or coordinates.shape[1] != 4:
                raise ValueError("roi_align expects a list of [K, 4] boxes")
            if coordinates.shape[0]:
                batch = jt.full((coordinates.shape[0], 1), image, dtype=coordinates.dtype)
                rows.append(jt.concat((batch, coordinates), dim=1))
        return jt.concat(rows, dim=0) if rows else features.new_empty((0, 5))
    if boxes.ndim != 2 or boxes.shape[1] != 5:
        raise ValueError("roi_align expects [K, 5] boxes")
    return boxes


def _roi_samples(start, extent, bins, ratio, size):
    bin_size = extent / bins
    if ratio > 0:
        grid, grid_size = ratio, ratio
    else:
        grid = bin_size.ceil().int32().maximum(0)
        grid_size = max(1, int(grid.max().item()))
        grid = grid.reshape((-1, 1, 1))
    dtype = start.dtype
    bin_index = jt.index((1, bins, 1), 1, dtype=dtype)
    samples = jt.index((1, 1, grid_size), 2, dtype=dtype)
    bin_size = bin_size.reshape((-1, 1, 1))
    coord = start.reshape((-1, 1, 1)) + bin_index * bin_size
    denom = grid if ratio > 0 else grid.maximum(1).cast(dtype)
    coord = coord + (samples + 0.5) * bin_size / denom
    valid = (coord >= -1) & (coord <= size) & (samples < grid)
    coord = coord.clamp(0, size - 1)
    low = coord.int32()
    return low, (low + 1).minimum(size - 1), coord - low.cast(dtype), valid, grid


def _roi_align_composite(features, boxes, output_size, scale, ratio, aligned):
    count, channels = boxes.shape[0], features.shape[1]
    height, width = features.shape[-2:]
    pooled_h, pooled_w = output_size
    # Accumulate low-precision feature maps in float32 on the portable path.
    dtype = "float64" if dtype_name(features.dtype) == "float64" else "float32"
    batch = boxes[:, 0].int32()
    coords = boxes[:, 1:].cast(dtype) * scale - (0.5 if aligned else 0)
    x0, y0, x1, y1 = (coords[:, i] for i in range(4))
    extent_y, extent_x = y1 - y0, x1 - x0
    if not aligned:
        extent_y, extent_x = extent_y.maximum(1), extent_x.maximum(1)
    iy0, iy1, dy, valid_y, ny = _roi_samples(y0, extent_y, pooled_h, ratio, height)
    ix0, ix1, dx, valid_x, nx = _roi_samples(x0, extent_x, pooled_w, ratio, width)
    samples_shape = (count, channels, pooled_h, pooled_w, dy.shape[-1], dx.shape[-1])

    def sample(iy, ix):
        return features.reindex(samples_shape, ("@e0(i0)", "i1", "@e1(i0,i2,i4)", "@e2(i0,i3,i5)"),
                                extras=[batch, iy, ix]).cast(dtype)

    y_shape = (count, 1, pooled_h, 1, dy.shape[-1], 1)
    x_shape = (count, 1, 1, pooled_w, 1, dx.shape[-1])
    dy, dx = dy.reshape(y_shape), dx.reshape(x_shape)
    hy, hx = 1 - dy, 1 - dx
    samples = ((hy * hx) * sample(iy0, ix0) + (hy * dx) * sample(iy0, ix1)
               + (dy * hx) * sample(iy1, ix0) + (dy * dx) * sample(iy1, ix1))
    samples = jt.ternary(valid_y.reshape(y_shape) & valid_x.reshape(x_shape), samples, 0)
    divisor = ratio * ratio if ratio > 0 else (ny * nx).reshape((count, 1, 1, 1)).maximum(1)
    return (samples.sum((-2, -1)) / divisor).cast(features.dtype)


def roi_align(input, boxes, output_size, spatial_scale=1.0, sampling_ratio=-1, aligned=False):
    """Average bilinear samples over each output bin of each RoI."""
    if input.ndim != 4:
        raise ValueError("roi_align expects an [N, C, H, W] input")
    if isinstance(output_size, (tuple, list)):
        pooled_h, pooled_w = map(index, output_size)
    else:
        pooled_h = pooled_w = index(output_size)
    if min(pooled_h, pooled_w) < 0:
        raise ValueError("roi_align output dimensions must be nonnegative")
    with tensor_frontend(type(input), like=input):
        # TorchVision differentiates with respect to the input feature map.
        rois = _pack_rois(input, boxes)
        orig_dtype = dtype_name(input.dtype)
        cast_back = False
        if orig_dtype != dtype_name(rois.dtype):
            if not _autocast_allows_vision_mixed_floats(input, rois):
                raise TypeError("roi_align input and boxes must have the same dtype")
            input = input.cast("float32")
            rois = rois.cast("float32")
            cast_back = True
        rois = rois.detach()
        shape = (rois.shape[0], input.shape[1], pooled_h, pooled_w)
        if not all(shape) or not all(input.shape):
            return (input.sum() * 0).broadcast(shape).cast(orig_dtype)
        from jittor.backends.cuda.kernels.nn import roi_align_cuda  # noqa: F401

        args = ((pooled_h, pooled_w), float(spatial_scale), index(sampling_ratio), bool(aligned))
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            result = try_dispatch("vision.roi_align", input, rois, *args)
            if result is None:
                result = _roi_align_composite(input, rois, *args)
        return result.cast(orig_dtype) if cast_back else result


def nms(boxes, scores, iou_threshold):
    """Keep non-overlapping boxes in decreasing score order."""
    return batched_nms(boxes, scores, None, iou_threshold)


def batched_nms(boxes, scores, idxs, iou_threshold):
    """Apply greedy NMS independently to each category."""
    if boxes.ndim != 2 or boxes.shape[1] != 4 or tuple(scores.shape) != (boxes.shape[0],):
        raise ValueError("NMS expects boxes with shape [N, 4] and scores with shape [N]")
    box_dt = dtype_name(boxes.dtype)
    score_dt = dtype_name(scores.dtype)
    if box_dt not in _VISION_FLOAT_DTYPES or score_dt not in _VISION_FLOAT_DTYPES:
        raise TypeError("NMS boxes and scores must be floating-point tensors")
    if idxs is not None and (tuple(idxs.shape) != tuple(scores.shape)
                             or dtype_name(idxs.dtype) not in ("int32", "int64")):
        raise ValueError("batched_nms expects integer categories with shape [N]")
    with tensor_frontend(type(boxes), like=boxes), jt.no_grad(), jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        if not boxes.shape[0]:
            return boxes.new_empty((0,), dtype=compatibility_owner(jt).int64)
        if box_dt == "bfloat16":
            boxes = boxes.cast("float32")
        if score_dt == "bfloat16":
            scores = scores.cast("float32")
        if idxs is None:
            idxs = jt.zeros_like(scores, dtype="int32")
        threshold = float(iou_threshold)
        from jittor.backends.cuda.kernels.misc import batched_nms_cuda  # noqa: F401

        result = try_dispatch("vision.batched_nms", boxes, scores, idxs, threshold)
        if result is not None:
            return result
        if dtype_name(boxes.dtype) == "float16":
            boxes = boxes.cast("float32")
        order, _ = jt.argsort(scores, descending=True, stable=True)
        # Use a separate integer group key so large category IDs stay exact.
        sorted_classes = idxs[order]
        sorted_boxes = boxes[order]
        width = "max((Tx)0, min(@x(i,2), @x(j,2)) - max(@x(i,0), @x(j,0)))"
        height = "max((Tx)0, min(@x(i,3), @x(j,3)) - max(@x(i,1), @x(j,1)))"
        area = "(@x({i},2)-@x({i},0))*(@x({i},3)-@x({i},1))"
        inter = f"({width}*{height})"
        overlap = f"{inter}/({area.format(i='i')}+{area.format(i='j')}-{inter})"
        # Each category compacts in score order and the final sort restores the
        # global score order, including stable ties.
        keep_ranks = []
        for category in jt.unique(sorted_classes):
            rows = jt.where(sorted_classes == category)[0]
            selected = jt.candidate(sorted_boxes[rows], f"{overlap}>{threshold!r}")
            keep_ranks.append(rows[selected])
        _, ranks = jt.argsort(jt.concat(keep_ranks), stable=True)
        return order[ranks].int64()


def resize_regions(input, regions, output_size):
    """Resize each [C, H, W] input into its rectangle on a zero-filled canvas.

    Regions contain integer [left, top, right, bottom] coordinates, with
    exclusive right and bottom edges. Resize uses bilinear half-pixel
    coordinates. The canvas clips each rectangle without changing its scale.
    """
    if input.ndim != 4 or tuple(regions.shape) != (input.shape[0], 4):
        raise ValueError("resize_regions expects [N, C, H, W] input and [N, 4] regions")
    if dtype_name(regions.dtype) not in ("int32", "int64"):
        raise TypeError("resize_regions expects integer region coordinates")
    height, width = output_size = tuple(map(index, output_size))
    if min(height, width) < 0:
        raise ValueError("resize_regions output dimensions must be nonnegative")
    with tensor_frontend(type(input), like=input):
        shape = (*input.shape[:2], height, width)
        if not all(shape) or not all(input.shape):
            return (input.sum() * 0).broadcast(shape)
        from jittor.backends.cuda.kernels.nn import resize_regions_cuda  # noqa: F401

        result = try_dispatch("vision.resize_regions", input, regions, output_size)
        if result is not None:
            return result
        dtype = "float64" if dtype_name(input.dtype) == "float64" else "float32"
        x = jt.index((1, 1, width), 2, dtype=dtype)
        y = jt.index((1, height, 1), 1, dtype=dtype)
        left, top, right, bottom = (regions[:, i].cast(dtype).reshape((-1, 1, 1)) for i in range(4))
        x_valid, y_valid = (x >= left) & (x < right), (y >= top) & (y < bottom)
        x_grid = (x - left + 0.5) * 2 / (right - left).maximum(1) - 1
        y_grid = (y - top + 0.5) * 2 / (bottom - top).maximum(1) - 1
        grid_shape = (input.shape[0], height, width)
        grid = jt.stack((x_grid.broadcast(grid_shape), y_grid.broadcast(grid_shape)), dim=-1)
        output = jt.nn.grid_sample(input.cast(dtype), grid, padding_mode="border", align_corners=False)
        return jt.ternary((x_valid & y_valid).unsqueeze(1), output, 0).cast(input.dtype)


def _unsupported_qnms(*args, **kwargs):
    raise NotImplementedError("torch.ops.torchvision.qnms is not supported by jittor-compat")


def _unsupported_qroi_align(*args, **kwargs):
    raise NotImplementedError("torch.ops.torchvision.qroi_align is not supported by jittor-compat")


def _op_roi_align(input, rois, spatial_scale, pooled_height, pooled_width,
                  sampling_ratio, aligned):
    return roi_align(
        input,
        rois,
        (pooled_height, pooled_width),
        spatial_scale=spatial_scale,
        sampling_ratio=sampling_ratio,
        aligned=aligned,
    )


def _op_deform_conv2d(input, weight, offset, mask, bias, stride_h, stride_w,
                      pad_h, pad_w, dil_h, dil_w, n_weight_grps,
                      n_offset_grps, use_mask):
    kh, kw = weight.shape[-2:]
    expected_w_grps = input.shape[1] // weight.shape[1]
    expected_o_grps = offset.shape[1] // (2 * kh * kw)
    if index(n_weight_grps) != expected_w_grps:
        raise ValueError("incompatible deform_conv2d weight groups")
    if index(n_offset_grps) != expected_o_grps:
        raise ValueError("incompatible deform_conv2d offset groups")
    return deform_conv2d(
        input,
        offset,
        weight,
        bias=bias,
        stride=(stride_h, stride_w),
        padding=(pad_h, pad_w),
        dilation=(dil_h, dil_w),
        mask=mask if use_mask else None,
    )


def _needs_torchvision_op_patch():
    ext = sys.modules.get("torchvision.extension")
    has_ops = getattr(ext, "_has_ops", None)
    return bool(callable(has_ops) and not has_ops())


def _tv_nms(boxes, scores, iou_threshold):
    torch = compatibility_owner(jt)
    if getattr(boxes, "is_quantized", False):
        return torch.ops.torchvision.qnms(boxes.int_repr(), scores.int_repr(), iou_threshold)
    return torch.ops.torchvision.nms(boxes, scores, iou_threshold)


def _tv_batched_nms(boxes, scores, idxs, iou_threshold):
    torch = compatibility_owner(jt)
    if boxes.numel() == 0:
        return boxes.new_empty((0,), dtype=torch.int64)
    if getattr(boxes, "is_quantized", False):
        return torch.ops.torchvision.qnms(boxes.int_repr(), scores.int_repr(), iou_threshold)
    if dtype_name(idxs.dtype) in ("bool", "int8", "uint8", "int16", "uint16"):
        idxs = idxs.cast("int64")
    return batched_nms(boxes, scores, idxs, iou_threshold)


def _tv_roi_align(input, boxes, output_size, spatial_scale=1.0, sampling_ratio=-1, aligned=False):
    torch = compatibility_owner(jt)
    if getattr(input, "is_quantized", False):
        return torch.ops.torchvision.qroi_align(
            input.int_repr(),
            boxes.int_repr() if hasattr(boxes, "int_repr") else boxes,
            spatial_scale,
            *_pair(output_size),
            sampling_ratio,
            aligned,
        )
    return roi_align(
        input,
        boxes,
        output_size,
        spatial_scale=spatial_scale,
        sampling_ratio=sampling_ratio,
        aligned=aligned,
    )


def _tv_deform_conv2d(input, offset, weight, bias=None, stride=(1, 1),
                      padding=(0, 0), dilation=(1, 1), mask=None):
    return deform_conv2d(
        input,
        offset,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        mask=mask,
    )


def _patch_torchvision_boxes(module):
    if not _needs_torchvision_op_patch():
        return False
    from ..module_patcher import patch_method

    patch_method(module, "nms", _tv_nms)
    patch_method(module, "batched_nms", _tv_batched_nms)
    return True


def _patch_torchvision_roi_align(module):
    if not _needs_torchvision_op_patch():
        return False
    from ..module_patcher import patch_method

    patch_method(module, "roi_align", _tv_roi_align)
    return True


def _patch_torchvision_deform_conv(module):
    if not _needs_torchvision_op_patch():
        return False
    from ..module_patcher import patch_method

    patch_method(module, "deform_conv2d", _tv_deform_conv2d)
    return True


def _patch_torchvision_ops_package(module):
    if not _needs_torchvision_op_patch():
        return False
    from ..module_patcher import patch_method

    for name, impl in (
        ("nms", _tv_nms),
        ("batched_nms", _tv_batched_nms),
        ("roi_align", _tv_roi_align),
        ("deform_conv2d", _tv_deform_conv2d),
    ):
        if hasattr(module, name):
            patch_method(module, name, impl)
    return True


def install_dispatcher(dispatcher):
    """Publish Jittor-backed torchvision ops on the torch.ops dispatcher.

    Upstream torchvision registers fake kernels for ``torchvision::nms`` and
    ``torchvision::qnms`` unconditionally at import time even when its compiled
    C++ extension is absent, and calls ``_assert_has_ops()`` inside pure-Python
    ``torchvision.ops`` entry points when ``_C_stable`` is unavailable.
    Publishing Jittor's native CPU/CUDA vision implementations on
    ``torch.ops.torchvision`` and registering import-time module patches for
    the implemented ``torchvision.ops`` modules keeps real upstream torchvision
    models (e.g. Faster/Mask R-CNN, DeformConv2d) runnable without falsely
    marking unimplemented C++ ops as available.
    """
    for name, implementation in (
        ("nms", nms),
        ("qnms", _unsupported_qnms),
        ("roi_align", _op_roi_align),
        ("qroi_align", _unsupported_qroi_align),
        ("deform_conv2d", _op_deform_conv2d),
    ):
        dispatcher.get_or_create("torchvision", name).register_impl(
            "CompositeExplicitAutograd", implementation, allow_override=True
        )
    from ..module_patcher import register_module_patch

    register_module_patch("torchvision.ops.boxes", _patch_torchvision_boxes)
    register_module_patch("torchvision.ops.roi_align", _patch_torchvision_roi_align)
    register_module_patch("torchvision.ops.deform_conv", _patch_torchvision_deform_conv)
    register_module_patch("torchvision.ops", _patch_torchvision_ops_package)

    from .vision_image import install_image_dispatcher

    install_image_dispatcher(dispatcher)
