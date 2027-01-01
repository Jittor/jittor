"""Fold and unfold operations exposed through :mod:`jittor.nn`."""

import jittor as jt  # noqa: F401


from jittor._core.dtypes import dtype_name as _jittor_dtype_name


def unfold(X, kernel_size, dilation=1, padding=0, stride=1):
    if X.ndim not in (3, 4):
        raise jt.JittorShapeError(f"unfold expects a 3-D or 4-D input, got shape {list(X.shape)}")
    unbatched = X.ndim == 3
    if unbatched:
        X = X.unsqueeze(0)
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
    if block_nums[0] <= 0 or block_nums[1] <= 0:
        raise RuntimeError(
            "Given input with spatial size (%d, %d), kernel_size=%s, dilation=%s, "
            "padding=%s, calculated shape of the array of sliding blocks as (%d, %d), "
            "but its components must be at least 1"
            % (h, w, kernel_size, dilation, padding, block_nums[0], block_nums[1])
        )
    if padding[0] != 0 or padding[1] != 0:
        X = X.reindex(
            [n, c, h + padding[0] * 2, w + padding[1] * 2],
            ["i0", "i1", f"i2-{padding[0]}", f"i3-{padding[1]}"],
        )
    out = X.reindex(
        [n, c * area, block_nums[0] * block_nums[1]],
        [
            "i0",
            f"i1/{area}",
            f"i2/{block_nums[1]}*{stride[0]}+(i1%{area})/{kernel_size[1]}*{dilation[0]}",
            f"i2%{block_nums[1]}*{stride[1]}+(i1%{area})%{kernel_size[1]}*{dilation[1]}",
        ],
    )
    return out.squeeze(0) if unbatched else out


def fold(X, output_size, kernel_size, dilation=1, padding=0, stride=1):
    if X.ndim not in (2, 3):
        raise jt.JittorShapeError(f"fold expects a 2-D or 3-D input, got shape {list(X.shape)}")
    unbatched = X.ndim == 2
    if unbatched:
        X = X.unsqueeze(0)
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
    if block_nums[0] <= 0 or block_nums[1] <= 0:
        raise RuntimeError(
            "Given output_size=%s, kernel_size=%s, dilation=%s, padding=%s, stride=%s, "
            "calculated sliding blocks as (%d, %d), but the components must be at least 1"
            % (output_size, kernel_size, dilation, padding, stride, block_nums[0], block_nums[1])
        )
    expected_num = block_nums[0] * block_nums[1]
    if num != expected_num:
        raise RuntimeError(
            "Given output_size=%s, kernel_size=%s, dilation=%s, padding=%s, stride=%s, "
            "expected size of input's dimension 2 to match the calculated number of "
            "sliding blocks %d, but got input.size(2)=%d"
            % (output_size, kernel_size, dilation, padding, stride, expected_num, num)
        )
    if cl % area != 0:
        raise RuntimeError(
            "Expected size of input's dimension 1 to be divisible by the product of "
            "kernel_size, but got input.size(1)=%d and kernel_size=%s"
            % (cl, kernel_size)
        )
    is_bool = _jittor_dtype_name(X.dtype) == "bool"
    src = X.int32() if is_bool else X
    output = src.reindex_reduce(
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
    if is_bool:
        output = output != 0
    output = output[
        :,
        :,
        padding[0] : padding[0] + output_size[0],
        padding[1] : padding[1] + output_size[1],
    ]
    return output.squeeze(0) if unbatched else output


__all__ = ["fold", "unfold"]
