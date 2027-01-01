"""Stateless unpool pooling implementation."""

from ._checks import expect_rank
from .core_3d import _triple


def _max_unpool2d_parameters(kernel_size, stride=None):
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    if isinstance(stride, int):
        stride = (stride, stride)
    if stride is None: stride = kernel_size
    p_kernel_size = kernel_size
    p_stride = stride
    if p_kernel_size[0] <= 0 or p_kernel_size[1] <= 0:
        raise RuntimeError(f"kernel_size must be greater than zero, but got {kernel_size}")
    if p_stride[0] <= 0 or p_stride[1] <= 0:
        raise RuntimeError(f"stride must be greater than zero, but got {stride}")
    return {
        "kernel_size": p_kernel_size,
        "stride": p_stride,
    }


def _max_unpool2d(x, id, output_size=None, *, kernel_size, stride, padding=(0, 0)):
    expect_rank(x, 4, "max_unpool2d")
    b, c, ph, pw = x.shape
    if str(id.dtype).replace("torch.", "") != "int64":
        raise RuntimeError("elements in indices should be type int64")
    kh, kw = kernel_size
    sh, sw = stride
    default_h, default_w = (ph - 1) * sh - 2 * padding[0] + kh, (pw - 1) * sw - 2 * padding[1] + kw
    if output_size:
        h, w = output_size[-2:]
    else:
        h, w = default_h, default_w
    if output_size is not None and not (default_h - sh <= h <= default_h + sh and default_w - sw <= w <= default_w + sw):
        raise ValueError("invalid output_size")
    if getattr(x, "is_cuda", False) is False and (bool((id < 0).any()) or bool((id >= h * w).any())):
        raise RuntimeError(f"Found an invalid max index (output volumes are of size {h}x{w})")
    x = x.reindex_reduce(
        op="add",
        shape=[b, c, h, w],
        indexes=['i0', 'i1',
            f'@e0(i0,i1,i2,i3)/xshape3',
            f'@e0(i0,i1,i2,i3)%xshape3'],
        extras=[id],
    )
    return x


def _max_unpool3d_parameters(kernel_size, stride=None):
    if stride is None: stride = kernel_size
    kernel_size = _triple(kernel_size)
    stride = _triple(stride)
    p_kernel_size = kernel_size
    p_stride = stride
    if p_kernel_size[0] <= 0 or p_kernel_size[1] <= 0 or p_kernel_size[2] <= 0:
        raise RuntimeError(f"kernel_size must be greater than zero, but got {kernel_size}")
    if p_stride[0] <= 0 or p_stride[1] <= 0 or p_stride[2] <= 0:
        raise RuntimeError(f"stride must be greater than zero, but got {stride}")
    return {
        "kernel_size": p_kernel_size,
        "stride": p_stride,
    }


def _max_unpool3d(x, id, output_size=None, *, kernel_size, stride, padding=(0, 0, 0)):
    expect_rank(x, 5, "max_unpool3d")
    b, c, pd, ph, pw = x.shape
    if str(id.dtype).replace("torch.", "") != "int64":
        raise RuntimeError("elements in indices should be type int64")
    kd, kh, kw = kernel_size
    sd, sh, sw = stride
    default_d, default_h, default_w = ((pd - 1) * sd - 2 * padding[0] + kd,
                                       (ph - 1) * sh - 2 * padding[1] + kh,
                                       (pw - 1) * sw - 2 * padding[2] + kw)
    if output_size:
        d, h, w = output_size[-3:]
    else:
        d, h, w = default_d, default_h, default_w
    if output_size is not None and not (default_d - sd <= d <= default_d + sd and default_h - sh <= h <= default_h + sh and default_w - sw <= w <= default_w + sw):
        raise ValueError("invalid output_size")
    if getattr(x, "is_cuda", False) is False and (bool((id < 0).any()) or bool((id >= d * h * w).any())):
        raise RuntimeError(f"Found an invalid max index (output volumes are of size {d}x{h}x{w})")
    x = x.reindex_reduce(
        op="add",
        shape=[b, c, d, h, w],
        indexes=['i0', 'i1',
            '@e0(i0,i1,i2,i3,i4)/(xshape4*xshape3)',
            '@e0(i0,i1,i2,i3,i4)/xshape4%xshape3',
            '@e0(i0,i1,i2,i3,i4)%xshape4'],
        extras=[id],
    )
    return x
