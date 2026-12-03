"""Fold and unfold operations exposed through :mod:`jittor.nn`."""

import jittor as jt  # noqa: F401


def unfold(X, kernel_size, dilation=1, padding=0, stride=1):
    if X.ndim != 4:
        raise jt.JittorShapeError(f"unfold expects a 4-D input, got shape {list(X.shape)}")
    # Accept int OR (tuple/list) pairs -- torch passes lists, e.g. convbert's
    # nn.functional.unfold(kernel_size=[k, 1], padding=[(k-1)//2, 0]).
    _pair = lambda v: tuple(v) if isinstance(v, (tuple, list)) else (v, v)  # noqa: E731
    kernel_size = _pair(kernel_size)
    if not (kernel_size[0] > 0 and kernel_size[1] > 0):
        raise jt.JittorValueError(f"unfold: kernel_size must be positive, got {kernel_size}")
    dilation = _pair(dilation)
    if not (dilation[0] > 0 and dilation[1] > 0):
        raise jt.JittorValueError(f"unfold: dilation must be positive, got {dilation}")
    padding = _pair(padding)
    if not (padding[0] >= 0 and padding[1] >= 0):
        raise jt.JittorValueError(f"unfold: padding must be non-negative, got {padding}")
    stride = _pair(stride)
    if not (stride[0] > 0 and stride[1] > 0):
        raise jt.JittorValueError(f"unfold: stride must be positive, got {stride}")
    n, c, h, w = X.shape
    shape = X.shape
    area = kernel_size[0] * kernel_size[1]
    block_nums = []
    for i in range(2, 4):
        block_nums.append(
            (shape[i] + 2 * padding[i - 2] - dilation[i - 2] * (kernel_size[i - 2] - 1) - 1)
            // stride[i - 2]
            + 1
        )
    if padding[0] != 0 or padding[1] != 0:
        X = X.reindex(
            [n, c, h + padding[0] * 2, w + padding[1] * 2],
            ["i0", "i1", f"i2-{padding[0]}", f"i3-{padding[1]}"],
        )
    return X.reindex(
        [n, c * area, block_nums[0] * block_nums[1]],
        [
            "i0",
            f"i1/{area}",
            f"i2/{block_nums[1]}*{stride[0]}+(i1%{area})/{kernel_size[1]}*{dilation[0]}",
            f"i2%{block_nums[1]}*{stride[1]}+(i1%{area})%{kernel_size[1]}*{dilation[1]}",
        ],
    )


def fold(X, output_size, kernel_size, dilation=1, padding=0, stride=1):
    if X.ndim != 3:
        raise jt.JittorShapeError(f"fold expects a 3-D input, got shape {list(X.shape)}")
    _pair = lambda v: tuple(v) if isinstance(v, (tuple, list)) else (v, v)  # noqa: E731
    output_size = _pair(output_size)
    if not (output_size[0] > 0 and output_size[1] > 0):
        raise jt.JittorValueError(f"fold: output_size must be positive, got {output_size}")
    kernel_size = _pair(kernel_size)
    if not (kernel_size[0] > 0 and kernel_size[1] > 0):
        raise jt.JittorValueError(f"fold: kernel_size must be positive, got {kernel_size}")
    dilation = _pair(dilation)
    if not (dilation[0] > 0 and dilation[1] > 0):
        raise jt.JittorValueError(f"fold: dilation must be positive, got {dilation}")
    padding = _pair(padding)
    if not (padding[0] >= 0 and padding[1] >= 0):
        raise jt.JittorValueError(f"fold: padding must be non-negative, got {padding}")
    stride = _pair(stride)
    if not (stride[0] > 0 and stride[1] > 0):
        raise jt.JittorValueError(f"fold: stride must be positive, got {stride}")
    n, cl, num = X.shape
    area = kernel_size[0] * kernel_size[1]
    block_nums = []
    for i in range(2, 4):
        block_nums.append(
            (
                output_size[i - 2]
                + 2 * padding[i - 2]
                - dilation[i - 2] * (kernel_size[i - 2] - 1)
                - 1
            )
            // stride[i - 2]
            + 1
        )
    output = X.reindex_reduce(
        "add",
        [
            n,
            cl // area,
            output_size[0] + 2 * padding[0],
            output_size[1] + 2 * padding[1],
        ],
        [
            "i0",
            f"i1/{area}",
            f"i2/{block_nums[1]}*{stride[0]}+(i1%{area})/{kernel_size[1]}*{dilation[0]}",
            f"i2%{block_nums[1]}*{stride[1]}+(i1%{area})%{kernel_size[1]}*{dilation[1]}",
        ],
    )
    return output[
        :,
        :,
        padding[0] : padding[0] + output_size[0],
        padding[1] : padding[1] + output_size[1],
    ]


__all__ = ["fold", "unfold"]
