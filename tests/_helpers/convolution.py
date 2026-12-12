"""Independent NumPy stencils for convolution tests."""
import numpy as np


def transposed_convolution_reference(x, weight, stride, padding, extra, dilation, groups, dy=None):
    batch, channels = x.shape[:2]
    spatial = x.shape[2:]
    out_per_group = weight.shape[1]
    kernel = weight.shape[2:]
    out_spatial = tuple((n - 1) * s - 2 * p + (k - 1) * d + o + 1
                        for n, s, p, k, d, o in zip(spatial, stride, padding, kernel, dilation, extra))
    y = np.zeros((batch, groups * out_per_group, *out_spatial), dtype=np.float64)
    dx = np.zeros_like(x, dtype=np.float64)
    dw = np.zeros_like(weight, dtype=np.float64)
    for pos in np.ndindex(*spatial):
        for offset in np.ndindex(*kernel):
            out = tuple(i*s - p + k*d for i, s, p, k, d in zip(pos, stride, padding, offset, dilation))
            if any(i < 0 or i >= n for i, n in zip(out, out_spatial)):
                continue
            for g in range(groups):
                ci = slice(g * channels // groups, (g+1) * channels // groups)
                co = slice(g * out_per_group, (g+1) * out_per_group)
                input_index = (slice(None), ci, *pos)
                weight_index = (ci, slice(None), *offset)
                output_index = (slice(None), co, *out)
                a, b = x[input_index], weight[weight_index]
                y[output_index] += a @ b
                if dy is not None:
                    v = dy[output_index]
                    dx[input_index] += v @ b.T
                    dw[weight_index] += a.T @ v
    return y, dx, dw
