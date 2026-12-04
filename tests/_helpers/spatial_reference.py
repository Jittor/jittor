"""NumPy float64 references for bilinear resize and transposed convolution."""
import numpy as np


def bilinear_resize(values, size, align_corners):
    def coordinates(source, target):
        if align_corners:
            point = np.arange(target, dtype=np.float64) * ((source - 1) / (target - 1) if target > 1 else 0.)
        else:
            point = np.maximum((np.arange(target, dtype=np.float64) + .5) * source / target - .5, 0.)
        left = np.floor(point).astype(np.int64)
        return left.clip(0, source - 1), (left + 1).clip(0, source - 1), point - left
    y0, y1, fy = coordinates(values.shape[2], size[0])
    x0, x1, fx = coordinates(values.shape[3], size[1])
    values = values.astype(np.float64)
    rows = values[:, :, y0, :] * (1 - fy)[None, None, :, None] + values[:, :, y1, :] * fy[None, None, :, None]
    return rows[:, :, :, x0] * (1 - fx)[None, None, None, :] + rows[:, :, :, x1] * fx[None, None, None, :]


def conv_transpose2d(source, weight, bias, stride, padding, output_padding, dilation, groups):
    spatial = tuple((size - 1) * step - 2 * pad + dil * (kernel - 1) + op + 1
                    for size, kernel, step, pad, op, dil in zip(
                        source.shape[2:], weight.shape[2:], stride, padding, output_padding, dilation))
    result = np.zeros((source.shape[0], weight.shape[1] * groups) + spatial, dtype=np.float64)
    in_group, out_group = source.shape[1] // groups, weight.shape[1]
    for row, col, kh, kw in np.ndindex(source.shape[2], source.shape[3], weight.shape[2], weight.shape[3]):
        oy, ox = row * stride[0] - padding[0] + kh * dilation[0], col * stride[1] - padding[1] + kw * dilation[1]
        if not (0 <= oy < spatial[0] and 0 <= ox < spatial[1]):
            continue
        for group in range(groups):
            ci, co = slice(group * in_group, (group + 1) * in_group), slice(group * out_group, (group + 1) * out_group)
            result[:, co, oy, ox] += source[:, ci, row, col].astype(np.float64) @ weight[ci, :, kh, kw].astype(np.float64)
    if bias is not None:
        result += bias.astype(np.float64)[None, :, None, None]
    return result
